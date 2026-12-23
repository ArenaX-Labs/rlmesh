use super::*;
use crate::recorder::artifacts::schema::TrajectoryStream;
use rlmesh_spaces::{BoxSpec, DictSpec};
use std::collections::BTreeMap;

fn box_spec(dtype: DType, shape: Vec<i64>) -> SpaceSpec {
    SpaceSpec {
        shape,
        dtype,
        spec: Some(SpaceKind::Box(BoxSpec { bounds: None })),
    }
}

fn image_and_state_observation() -> (SpaceSpec, SpaceValue, Vec<u8>) {
    let dict_space = SpaceSpec {
        shape: vec![],
        dtype: DType::Unspecified,
        spec: Some(SpaceKind::Dict(DictSpec {
            keys: vec!["agentview_image".into(), "robot0_eef_pos".into()],
            spaces: vec![
                box_spec(DType::Uint8, vec![64, 64, 3]),
                box_spec(DType::Float32, vec![3]),
            ],
        })),
    };
    let pixels = (0..64 * 64 * 3).map(|i| i as u8).collect::<Vec<_>>();
    let image_value =
        SpaceValue::Box(Tensor::from_vec(pixels.clone(), vec![64, 64, 3], DType::Uint8).unwrap());
    let state_bytes: Vec<u8> = [1.0f32, 2.0, 3.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let state_value =
        SpaceValue::Box(Tensor::from_vec(state_bytes, vec![3], DType::Float32).unwrap());
    let mut dict = BTreeMap::new();
    dict.insert("agentview_image".to_string(), image_value);
    dict.insert("robot0_eef_pos".to_string(), state_value);
    (dict_space, SpaceValue::Dict(dict), pixels)
}

#[test]
fn image_leaves_go_to_the_blob_and_state_leaves_stay_inline() {
    let (dict_space, value, pixels) = image_and_state_observation();

    let row = step_value(&value, &dict_space, true);
    let json: Value = serde_json::from_slice(&row.json).expect("row json must parse");
    let obj = json
        .as_object()
        .expect("dict leaf must serialize to an object");
    let image = &obj["agentview_image"];
    assert_eq!(image["shape"], json!([64, 64, 3]));
    assert_eq!(image["dtype"], json!("uint8"));
    assert_eq!(image["offset"], json!(0));
    assert_eq!(image["len"], json!(pixels.len()));
    let start = image["offset"].as_u64().unwrap() as usize;
    let len = image["len"].as_u64().unwrap() as usize;
    assert_eq!(&row.images[start..start + len], pixels.as_slice());
    assert_eq!(obj["robot0_eef_pos"]["shape"], json!([3]));
    assert_eq!(obj["robot0_eef_pos"]["data"], json!([1.0, 2.0, 3.0]));
}

#[test]
fn state_leaves_survive_when_image_pixels_are_off() {
    let (dict_space, value, _) = image_and_state_observation();

    let row = step_value(&value, &dict_space, false);
    assert!(row.images.is_empty());
    let json: Value = serde_json::from_slice(&row.json).expect("row json must parse");
    assert_eq!(
        json["agentview_image"],
        json!({"shape": [64, 64, 3], "dtype": "uint8"})
    );
    assert_eq!(json["robot0_eef_pos"]["data"], json!([1.0, 2.0, 3.0]));
}

#[test]
fn images_blob_column_appears_only_when_a_row_carries_pixels() {
    let spec = TrajectoryRecordSpec {
        obs: TrajectoryStream::Both,
        reward: false,
        info: false,
        step_timing: false,
        ..TrajectoryRecordSpec::default()
    };
    let row = |images: Vec<u8>| StepRow {
        obs_raw: Some(StepValue {
            json: b"{}".to_vec(),
            images: images.into(),
        }),
        obs_perturbed: Some(StepValue::default()),
        ..StepRow::default()
    };
    let dir = tempfile::tempdir().unwrap();
    let columns = |name: &str, rows: &[StepRow]| {
        let path = dir.path().join(name);
        let mut writer = TrajectoryWriter::new(path.clone(), spec.clone());
        for row in rows {
            writer.push(row.clone());
        }
        writer.finish(true).unwrap();
        let reader = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(
            std::fs::File::open(&path).unwrap(),
        )
        .unwrap();
        for column in reader.metadata().row_group(0).columns() {
            assert!(matches!(column.compression(), Compression::ZSTD(_)));
        }
        reader
            .schema()
            .fields()
            .iter()
            .map(|field| field.name().clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        columns("with.parquet", &[row(Vec::new()), row(vec![7, 8])]),
        [
            "step",
            "t_ns",
            "obs_raw",
            "obs_raw_images",
            "obs_perturbed",
            "final_obs",
            "final_obs_images"
        ]
    );
    assert_eq!(
        columns("without.parquet", &[row(Vec::new())]),
        ["step", "t_ns", "obs_raw", "obs_perturbed", "final_obs"]
    );
}

#[test]
fn final_observation_pixels_survive_a_flush_before_the_last_row() {
    use arrow_array::Array;

    let spec = TrajectoryRecordSpec {
        obs: TrajectoryStream::Raw,
        reward: false,
        info: false,
        step_timing: false,
        ..TrajectoryRecordSpec::default()
    };
    let pixels = |byte: u8| StepValue {
        json: b"{}".to_vec(),
        images: vec![byte; 4].into(),
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("episode.parquet");
    let mut writer = TrajectoryWriter::new(path.clone(), spec);
    writer.push(StepRow {
        obs_raw: Some(pixels(1)),
        ..StepRow::default()
    });
    writer.flush().unwrap();
    writer.push(StepRow {
        step: 1,
        obs_raw: Some(pixels(2)),
        final_obs: Some(pixels(3)),
        ..StepRow::default()
    });
    writer.finish(true).unwrap();
    let batches: Vec<_> = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(
        std::fs::File::open(&path).unwrap(),
    )
    .unwrap()
    .build()
    .unwrap()
    .collect::<std::result::Result<_, _>>()
    .unwrap();
    let finals: Vec<Option<Vec<u8>>> = batches
        .iter()
        .flat_map(|batch| {
            let column = batch
                .column_by_name("final_obs_images")
                .expect("final_obs_images column")
                .as_any()
                .downcast_ref::<arrow_array::BinaryArray>()
                .unwrap()
                .clone();
            (0..column.len())
                .map(move |row| (!column.is_null(row)).then(|| column.value(row).to_vec()))
        })
        .collect();
    assert_eq!(finals, [None, Some(vec![3; 4])]);
}

#[test]
fn discrete_and_text_leaves_serialize_directly() {
    let bare = |dtype| SpaceSpec {
        shape: vec![],
        dtype,
        spec: None,
    };
    let mut images = Some(Vec::new());
    assert_eq!(
        leaves_to_json(&SpaceValue::Discrete(3), &bare(DType::Int64), &mut images),
        json!(3)
    );
    assert_eq!(
        leaves_to_json(
            &SpaceValue::Text("pick up the cup".into()),
            &bare(DType::Unspecified),
            &mut images,
        ),
        json!("pick up the cup")
    );
    assert!(images.expect("buffer stays available").is_empty());
}

#[test]
fn a_tensor_of_any_dtype_is_written_as_the_same_numbers() {
    fn bytes<const N: usize>(values: &[[u8; N]]) -> Vec<u8> {
        values.concat()
    }
    let half = |value: f32| half::f16::from_f32(value).to_le_bytes();
    for (dtype, data, text) in [
        (DType::Bool, vec![0, 1], "[false,true]"),
        (DType::Uint8, vec![0, 255], "[0,255]"),
        (DType::Int8, vec![0x80, 0x7f], "[-128,127]"),
        (
            DType::Uint16,
            bytes(&[0u16.to_le_bytes(), u16::MAX.to_le_bytes()]),
            "[0,65535]",
        ),
        (
            DType::Int16,
            bytes(&[i16::MIN.to_le_bytes(), i16::MAX.to_le_bytes()]),
            "[-32768,32767]",
        ),
        (
            DType::Uint32,
            bytes(&[0u32.to_le_bytes(), u32::MAX.to_le_bytes()]),
            "[0,4294967295]",
        ),
        (
            DType::Int32,
            bytes(&[i32::MIN.to_le_bytes(), i32::MAX.to_le_bytes()]),
            "[-2147483648,2147483647]",
        ),
        (
            DType::Uint64,
            bytes(&[1u64.to_le_bytes(), u64::MAX.to_le_bytes()]),
            "[1,18446744073709551615]",
        ),
        (
            DType::Int64,
            bytes(&[i64::MIN.to_le_bytes(), i64::MAX.to_le_bytes()]),
            "[-9223372036854775808,9223372036854775807]",
        ),
        (
            DType::Float16,
            bytes(&[half(0.1), half(f32::NAN), half(-0.0)]),
            "[0.0999755859375,null,-0.0]",
        ),
        (
            DType::Float32,
            bytes(&[
                0.1f32.to_le_bytes(),
                f32::INFINITY.to_le_bytes(),
                1e30f32.to_le_bytes(),
            ]),
            "[0.10000000149011612,null,1.0000000150474662e+30]",
        ),
        (
            DType::Float64,
            bytes(&[
                0.1f64.to_le_bytes(),
                f64::NAN.to_le_bytes(),
                2.0f64.to_le_bytes(),
            ]),
            "[0.1,null,2.0]",
        ),
    ] {
        let items = (data.len() / rlmesh_spaces::dtype_size(dtype)) as i64;
        let value = SpaceValue::Box(Tensor::from_vec(data, vec![items], dtype).unwrap());
        let row = step_value(&value, &box_spec(dtype, vec![items]), false);
        assert_eq!(
            String::from_utf8(row.json).unwrap(),
            format!(r#"{{"data":{text},"shape":[{items}]}}"#),
            "{dtype:?}"
        );
    }
}
