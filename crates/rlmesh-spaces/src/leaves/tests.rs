use super::*;
use crate::{DType, DictSpec, DiscreteSpec, MultiDiscreteSpec, TextSpec, TupleSpec};
use std::collections::BTreeMap;

fn discrete(dtype: DType) -> SpaceSpec {
    SpaceSpec {
        dtype,
        spec: Some(SpaceKind::Discrete(DiscreteSpec { n: 1000, start: 0 })),
        ..Default::default()
    }
}
fn text() -> SpaceSpec {
    SpaceSpec {
        spec: Some(SpaceKind::Text(TextSpec::default())),
        ..Default::default()
    }
}
fn multidiscrete(dtype: DType) -> SpaceSpec {
    SpaceSpec {
        shape: vec![2],
        dtype,
        spec: Some(SpaceKind::MultiDiscrete(MultiDiscreteSpec {
            nvec: vec![4, 4],
            ..Default::default()
        })),
    }
}

fn nested() -> SpaceSpec {
    SpaceSpec {
        spec: Some(SpaceKind::Dict(DictSpec {
            keys: vec!["z".into(), "a".into()],
            spaces: vec![
                discrete(DType::Int32),
                SpaceSpec {
                    spec: Some(SpaceKind::Tuple(TupleSpec {
                        spaces: vec![multidiscrete(DType::Int32), text()],
                    })),
                    ..Default::default()
                },
            ],
        })),
        ..Default::default()
    }
}

fn nested_value(d: i64, m: (i64, i64), s: &str) -> SpaceValue {
    let mut map = BTreeMap::new();
    map.insert("z".to_string(), SpaceValue::Discrete(d));
    map.insert(
        "a".to_string(),
        SpaceValue::Tuple(vec![
            SpaceValue::MultiDiscrete(vec![m.0, m.1]),
            SpaceValue::Text(s.into()),
        ]),
    );
    SpaceValue::Dict(map)
}

#[test]
fn one_lane_roundtrip_declared_order_and_dtype_width() {
    let spec = nested();
    let value = nested_value(300, (1, 2), "hi");
    let leaves = encode_leaf_slab(std::slice::from_ref(&value), &spec).unwrap();
    assert_eq!(
        leaves[0].len(),
        4,
        "Discrete encodes at declared dtype width"
    );
    assert_eq!(decode_leaf_slab(&leaves, &spec, 1).unwrap(), [value]);
}

#[test]
fn batch_slab_roundtrip_and_n_is_authoritative() {
    let spec = nested();
    let lanes = vec![
        nested_value(1, (0, 1), "a"),
        nested_value(2, (3, 3), "bb"),
        nested_value(3, (1, 1), ""),
    ];
    let slab = encode_leaf_slab(&lanes, &spec).unwrap();
    assert_eq!(decode_leaf_slab(&slab, &spec, 3).unwrap(), lanes);
    assert!(decode_leaf_slab(&slab, &spec, 2).is_err());
}

#[test]
fn box_and_multibinary_leaves_roundtrip_as_raw_bytes() {
    let spec = SpaceSpec {
        spec: Some(SpaceKind::Tuple(TupleSpec {
            spaces: vec![
                crate::spaces::BoxSpaceBuilder::unbounded(vec![2])
                    .dtype(DType::Int16)
                    .build()
                    .unwrap(),
                crate::spaces::MultiBinaryBuilder::shape(vec![3])
                    .build()
                    .unwrap(),
            ],
        })),
        ..Default::default()
    };
    let lane = |x: i16, flags: [bool; 3]| {
        let data = [x.to_le_bytes(), (-x).to_le_bytes()].concat();
        SpaceValue::Tuple(vec![
            SpaceValue::Box(crate::Tensor::from_vec(data, vec![2], DType::Int16).unwrap()),
            SpaceValue::MultiBinary(flags.to_vec()),
        ])
    };
    let value = lane(300, [true, false, true]);
    let leaves = encode_leaf_slab(std::slice::from_ref(&value), &spec).unwrap();
    assert_eq!(leaves, [&[0x2C, 0x01, 0xD4, 0xFE][..], &[1, 0, 1][..]]);
    assert_eq!(
        decode_leaf_slab(&leaves, &spec, 1).unwrap(),
        std::slice::from_ref(&value)
    );

    let lanes = vec![value, lane(-1, [false, false, true])];
    let slab = encode_leaf_slab(&lanes, &spec).unwrap();
    assert_eq!(
        slab[0],
        &[0x2C, 0x01, 0xD4, 0xFE, 0xFF, 0xFF, 0x01, 0x00][..]
    );
    assert_eq!(decode_leaf_slab(&slab, &spec, 2).unwrap(), lanes);
}

#[test]
fn batch_encode_rejects_wrong_arity_lane() {
    let spec = multidiscrete(DType::Uint8);
    let lanes = vec![
        SpaceValue::MultiDiscrete(vec![1, 2, 3]),
        SpaceValue::MultiDiscrete(vec![0]),
    ];
    assert!(matches!(
        encode_leaf_slab(&lanes, &spec),
        Err(LeafError::LengthMismatch(_))
    ));
}

#[test]
fn encode_rejects_out_of_dtype_range() {
    let spec = multidiscrete(DType::Uint8);
    let value = SpaceValue::MultiDiscrete(vec![300, 0]);
    assert!(matches!(
        encode_leaf_slab(std::slice::from_ref(&value), &spec),
        Err(LeafError::OutOfRange(_))
    ));
}

#[test]
fn encode_rejects_box_shape_mismatch() {
    let spec = crate::spaces::BoxSpaceBuilder::scalar(0.0, 255.0, vec![2, 1])
        .dtype(DType::Uint8)
        .build()
        .unwrap();
    let value =
        SpaceValue::Box(crate::Tensor::from_vec(vec![0u8, 0u8], vec![1, 2], DType::Uint8).unwrap());
    assert!(matches!(
        encode_leaf_slab(std::slice::from_ref(&value), &spec),
        Err(LeafError::Encode(_))
    ));
}

#[test]
fn decode_rejects_wrong_leaf_length() {
    let spec = discrete(DType::Int32);
    assert!(matches!(
        decode_leaf_slab(&[Bytes::from_static(&[0u8; 3])], &spec, 1),
        Err(LeafError::LengthMismatch(_))
    ));
    let mb = SpaceSpec {
        shape: vec![3],
        spec: Some(SpaceKind::MultiBinary(Default::default())),
        ..Default::default()
    };
    assert!(decode_leaf_slab(&[Bytes::from_static(&[1u8, 0, 1, 1])], &mb, 1).is_err());
    assert!(matches!(
        decode_leaf_slab(&[Bytes::from_static(&[1u8, 2, 0])], &mb, 1),
        Err(LeafError::Decode(_))
    ));

    let md = multidiscrete(DType::Int16);
    assert!(matches!(
        decode_leaf_slab(&[Bytes::from_static(&[0u8; 6])], &md, 1),
        Err(LeafError::LengthMismatch(_))
    ));
    assert!(decode_leaf_slab(&[Bytes::from_static(&[0u8; 2])], &md, 1).is_err());
}

#[test]
fn float_to_int_rejects_two_pow_63_boundary() {
    let two_pow_63 = (i64::MAX as f64) + 1.0 - 1.0;
    assert_eq!(two_pow_63, 9223372036854775808.0);
    let err = float_to_int(two_pow_63).expect_err("2^63 is out of i64 range");
    assert!(err.to_string().contains("out of range"));

    let below = f64::from_bits(two_pow_63.to_bits() - 1);
    assert_eq!(float_to_int(below).unwrap(), below as i64);
    assert_eq!(float_to_int(i64::MIN as f64).unwrap(), i64::MIN);
}

fn image(lanes: usize) -> (SpaceSpec, Vec<SpaceValue>) {
    let spec = crate::spaces::BoxSpaceBuilder::scalar(0.0, 255.0, vec![8, 8, 2])
        .dtype(DType::Uint8)
        .build()
        .unwrap();
    let values = (0..lanes)
        .map(|lane| {
            let pixels: Vec<u8> = (0..128).map(|i| (i + lane) as u8).collect();
            SpaceValue::Box(crate::Tensor::from_slice(&pixels, &[8, 8, 2], DType::Uint8).unwrap())
        })
        .collect();
    (spec, values)
}

fn pointer(value: &SpaceValue) -> *const u8 {
    match value {
        SpaceValue::Box(tensor) => tensor.storage().as_slice().as_ptr(),
        other => panic!("{other:?} is not a box"),
    }
}

#[test]
fn a_single_lane_slab_is_the_tensor_s_own_buffer() {
    let (spec, values) = image(1);
    let slab = encode_leaf_slab(&values, &spec).unwrap();
    assert_eq!(slab[0].as_ptr(), pointer(&values[0]));
}

#[test]
fn several_lanes_are_copied_into_one_slab() {
    let (spec, values) = image(3);
    let slab = encode_leaf_slab(&values, &spec).unwrap();
    assert_eq!(slab[0].len(), 3 * 128);
    let lanes: Vec<Bytes> = values
        .iter()
        .map(|value| {
            encode_leaf_slab(std::slice::from_ref(value), &spec)
                .unwrap()
                .remove(0)
        })
        .collect();
    assert_eq!(slab[0], lanes.concat());
    assert_eq!(decode_leaf_slab(&slab, &spec, 3).unwrap(), values);
}

fn aligned(bytes: &[u8], lead: usize) -> Bytes {
    let backing = vec![0u8; bytes.len() + 64 + lead];
    let start = backing.as_ptr().addr().wrapping_neg() % 64 + lead;
    let mut backing = backing;
    backing[start..start + bytes.len()].copy_from_slice(bytes);
    Bytes::from(backing).slice(start..start + bytes.len())
}

#[test]
fn a_lone_lane_shares_an_aligned_slab() {
    let (spec, values) = image(1);
    let slab = aligned(&encode_leaf_slab(&values, &spec).unwrap()[0], 0);
    assert_eq!(slab.as_ptr().addr() % 64, 0);

    let decoded = decode_leaf_slab(std::slice::from_ref(&slab), &spec, 1).unwrap();
    assert_eq!(decoded, values);
    assert_eq!(pointer(&decoded[0]), slab.as_ptr());
}

#[test]
fn each_of_several_lanes_gets_an_aligned_copy_of_its_own() {
    let (spec, values) = image(3);
    let slab = aligned(&encode_leaf_slab(&values, &spec).unwrap()[0], 0);
    assert_eq!(slab.as_ptr().addr() % 64, 0);

    let decoded = decode_leaf_slab(std::slice::from_ref(&slab), &spec, 3).unwrap();
    assert_eq!(decoded, values);
    for lane in &decoded {
        assert!(!slab.as_ptr_range().contains(&pointer(lane)));
        assert_eq!(pointer(lane).addr() % 64, 0);
    }
}

#[test]
fn lanes_decoded_as_views_stack_and_encode_back_into_the_same_slab() {
    let (spec, values) = image(3);
    let slabs = encode_leaf_slab(&values, &spec).unwrap();
    let lanes = decode_leaf_slab_views(&slabs, &spec, 3).unwrap();
    assert_eq!(lanes, values);
    assert_eq!(lanes, decode_leaf_slab(&slabs, &spec, 3).unwrap());
    let tensors: Vec<crate::Tensor> = lanes
        .iter()
        .map(|lane| match lane {
            SpaceValue::Box(tensor) => tensor.clone(),
            other => panic!("{other:?}"),
        })
        .collect();
    let batch = crate::Tensor::stack(&tensors).unwrap();
    assert_eq!(batch.storage().as_slice().as_ptr(), slabs[0].as_ptr());
    let again = encode_leaf_slab(&lanes, &spec).unwrap();
    assert_eq!(again, slabs);
    assert_eq!(again[0].as_ptr(), slabs[0].as_ptr());
}

#[test]
fn an_unaligned_slab_decodes_into_an_aligned_copy() {
    let (spec, values) = image(1);
    let slab = aligned(&encode_leaf_slab(&values, &spec).unwrap()[0], 1);
    assert_eq!(slab.as_ptr().addr() % 64, 1);

    let decoded = decode_leaf_slab(std::slice::from_ref(&slab), &spec, 1).unwrap();
    assert_eq!(decoded, values);
    assert!(!slab.as_ptr_range().contains(&pointer(&decoded[0])));
    assert_eq!(pointer(&decoded[0]).addr() % 64, 0);
}
