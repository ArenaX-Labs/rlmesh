//! `trajectory.parquet`: one row per step, written a row group at a time.

use std::fs::File;
use std::path::PathBuf;
use std::sync::Arc;

use arrow_array::{ArrayRef, BinaryArray, Float64Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use bytes::Bytes;
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use rlmesh_spaces::{DType, SpaceKind, SpaceSpec, SpaceValue, Tensor};
use serde_json::{Map, Value, json};

use super::is_image_space;
use super::os;
use super::schema::{TrajectoryRecordSpec, TrajectoryStream};
use crate::Result;

#[derive(Debug, Default, Clone)]
pub(super) struct StepValue {
    pub(super) json: Vec<u8>,
    pub(super) images: Bytes,
}

#[derive(Debug, Default, Clone)]
pub(super) struct StepRow {
    pub(super) step: i64,
    pub(super) t_ns: i64,
    pub(super) predict_ms: Option<f64>,
    pub(super) step_ms: Option<f64>,
    pub(super) reward: Option<f64>,
    pub(super) info: Option<String>,
    pub(super) obs_raw: Option<StepValue>,
    pub(super) obs_perturbed: Option<StepValue>,
    pub(super) action_raw: Option<StepValue>,
    pub(super) action_perturbed: Option<StepValue>,
    pub(super) final_obs: Option<StepValue>,
}

impl StepRow {
    fn resident_bytes(&self) -> usize {
        fn pair(a: Option<&StepValue>, b: Option<&StepValue>) -> usize {
            let shared =
                matches!((a, b), (Some(a), Some(b)) if a.images.as_ptr() == b.images.as_ptr());
            a.map_or(0, |v| v.json.len() + v.images.len())
                + b.map_or(0, |v| {
                    v.json.len() + if shared { 0 } else { v.images.len() }
                })
        }
        pair(self.obs_raw.as_ref(), self.obs_perturbed.as_ref())
            + pair(self.action_raw.as_ref(), self.action_perturbed.as_ref())
            + pair(self.final_obs.as_ref(), None)
    }
}

fn value_of(name: &str) -> fn(&StepRow) -> Option<&StepValue> {
    match name {
        "obs_raw" => |row| row.obs_raw.as_ref(),
        "obs_perturbed" => |row| row.obs_perturbed.as_ref(),
        "action_raw" => |row| row.action_raw.as_ref(),
        "action_perturbed" => |row| row.action_perturbed.as_ref(),
        "final_obs" => |row| row.final_obs.as_ref(),
        _ => |_| None,
    }
}

fn blob(row: &StepRow, get: fn(&StepRow) -> Option<&StepValue>) -> Option<&[u8]> {
    get(row)
        .map(|value| value.images.as_ref())
        .filter(|pixels: &&[u8]| !pixels.is_empty())
}

fn fields(rows: &[StepRow], spec: &TrajectoryRecordSpec) -> Vec<Field> {
    let mut fields = vec![
        Field::new("step", DataType::Int64, false),
        Field::new("t_ns", DataType::Int64, false),
    ];
    if spec.step_timing {
        fields.push(Field::new("predict_ms", DataType::Float64, true));
        fields.push(Field::new("step_ms", DataType::Float64, true));
    }
    if spec.reward {
        fields.push(Field::new("reward", DataType::Float64, true));
    }
    if spec.info {
        fields.push(Field::new("info", DataType::Utf8, true));
    }
    for (name, enabled) in [
        ("obs_raw", spec.obs.raw()),
        ("obs_perturbed", spec.obs.perturbed()),
        ("action_raw", spec.action.raw()),
        ("action_perturbed", spec.action.perturbed()),
        ("final_obs", spec.obs != TrajectoryStream::None),
    ] {
        if !enabled {
            continue;
        }
        fields.push(Field::new(name, DataType::Binary, true));
        let get = value_of(name);
        // The schema is fixed at the first flush, which may come before an episode's last row.
        let final_obs_images = name == "final_obs"
            && fields.iter().any(|field| {
                matches!(
                    field.name().as_str(),
                    "obs_raw_images" | "obs_perturbed_images"
                )
            });
        if final_obs_images || rows.iter().any(|row| blob(row, get).is_some()) {
            fields.push(Field::new(format!("{name}_images"), DataType::Binary, true));
        }
    }
    fields
}

fn column(name: &str, rows: &[StepRow]) -> ArrayRef {
    let floats = |get: fn(&StepRow) -> Option<f64>| {
        Arc::new(Float64Array::from(rows.iter().map(get).collect::<Vec<_>>())) as ArrayRef
    };
    match name {
        "step" => Arc::new(Int64Array::from(
            rows.iter().map(|r| r.step).collect::<Vec<_>>(),
        )),
        "t_ns" => Arc::new(Int64Array::from(
            rows.iter().map(|r| r.t_ns).collect::<Vec<_>>(),
        )),
        "predict_ms" => floats(|r| r.predict_ms),
        "step_ms" => floats(|r| r.step_ms),
        "reward" => floats(|r| r.reward),
        "info" => Arc::new(StringArray::from_iter(
            rows.iter().map(|r| r.info.as_deref()),
        )),
        value => match value.strip_suffix("_images") {
            Some(value) => {
                let get = value_of(value);
                Arc::new(BinaryArray::from_iter(
                    rows.iter().map(|row| blob(row, get)),
                ))
            }
            None => {
                let get = value_of(value);
                Arc::new(BinaryArray::from_iter(
                    rows.iter().map(|row| get(row).map(|v| v.json.as_slice())),
                ))
            }
        },
    }
}

// TODO: share one budget across open episodes instead of one per episode.
pub(super) const CHUNK_BYTES: usize = 8 << 20;

fn writer_properties() -> WriterProperties {
    WriterProperties::builder()
        .set_compression(Compression::ZSTD(
            ZstdLevel::try_new(3).expect("3 is a valid zstd level"),
        ))
        .build()
}

pub(super) struct TrajectoryWriter {
    path: PathBuf,
    spec: TrajectoryRecordSpec,
    rows: Vec<StepRow>,
    buffered: usize,
    file: Option<(SchemaRef, ArrowWriter<File>)>,
}

impl TrajectoryWriter {
    pub(super) fn new(path: PathBuf, spec: TrajectoryRecordSpec) -> Self {
        Self {
            path,
            spec,
            rows: Vec::new(),
            buffered: 0,
            file: None,
        }
    }

    fn tmp(&self) -> PathBuf {
        self.path.with_extension("parquet.rlmesh-tmp")
    }

    pub(super) fn push(&mut self, row: StepRow) {
        self.buffered += row.resident_bytes();
        self.rows.push(row);
    }

    pub(super) fn over_budget(&self) -> bool {
        self.buffered >= CHUNK_BYTES
    }

    pub(super) fn flush(&mut self) -> Result<()> {
        if self.rows.is_empty() {
            return Ok(());
        }
        let rows = std::mem::take(&mut self.rows);
        self.buffered = 0;
        let (schema, writer) = match &mut self.file {
            Some(file) => file,
            None => {
                let schema = Arc::new(Schema::new(fields(&rows, &self.spec)));
                let writer = ArrowWriter::try_new(
                    File::create(self.tmp()).map_err(os)?,
                    schema.clone(),
                    Some(writer_properties()),
                )
                .map_err(os)?;
                self.file.insert((schema, writer))
            }
        };
        let arrays = schema
            .fields()
            .iter()
            .map(|field| column(field.name(), &rows))
            .collect();
        writer
            .write(&RecordBatch::try_new(schema.clone(), arrays).map_err(os)?)
            .map_err(os)?;
        writer.flush().map_err(os)?;
        Ok(())
    }

    pub(super) fn finish(mut self, keep: bool) -> Result<()> {
        self.flush()?;
        let Some((_, writer)) = self.file.take() else {
            return Ok(());
        };
        let closed = writer.close();
        if closed.is_err() || !keep {
            let _ = std::fs::remove_file(self.tmp());
        }
        closed.map_err(os)?;
        if keep {
            std::fs::rename(self.tmp(), &self.path).map_err(os)?;
        }
        Ok(())
    }
}

impl Drop for TrajectoryWriter {
    fn drop(&mut self) {
        if self.file.take().is_some() {
            let _ = std::fs::remove_file(self.tmp());
        }
    }
}

pub(super) fn step_value(value: &SpaceValue, space: &SpaceSpec, images: bool) -> StepValue {
    let mut buffer = images.then(Vec::new);
    let json = leaves_to_json(value, space, &mut buffer);
    StepValue {
        json: serde_json::to_vec(&json).unwrap_or_default(),
        images: buffer.map(Bytes::from).unwrap_or_default(),
    }
}

fn leaves_to_json(value: &SpaceValue, space: &SpaceSpec, images: &mut Option<Vec<u8>>) -> Value {
    match (value, space.spec.as_ref()) {
        (SpaceValue::Box(tensor), _) if is_image_space(space) => {
            let mut leaf = json!({ "shape": tensor.shape(), "dtype": "uint8" });
            if let Some(buffer) = images.as_mut() {
                let pixels = tensor.to_contiguous_bytes();
                leaf["offset"] = json!(buffer.len());
                leaf["len"] = json!(pixels.len());
                buffer.extend_from_slice(&pixels);
            }
            leaf
        }
        (SpaceValue::Box(tensor), _) => tensor_to_json(tensor),
        (SpaceValue::Discrete(value), _) => json!(value),
        (SpaceValue::MultiBinary(value), _) => json!(value),
        (SpaceValue::MultiDiscrete(value), _) => json!(value),
        (SpaceValue::Text(value), _) => json!(value),
        (SpaceValue::Dict(values), Some(SpaceKind::Dict(spec))) => {
            let mut out = Map::new();
            for (key, child_space) in spec.keys.iter().zip(spec.spaces.iter()) {
                if let Some(child_value) = values.get(key) {
                    out.insert(
                        key.clone(),
                        leaves_to_json(child_value, child_space, images),
                    );
                }
            }
            Value::Object(out)
        }
        (SpaceValue::Tuple(values), Some(SpaceKind::Tuple(spec))) => Value::Array(
            values
                .iter()
                .zip(spec.spaces.iter())
                .map(|(value, space)| leaves_to_json(value, space, images))
                .collect(),
        ),
        _ => Value::Null,
    }
}

fn tensor_to_json(tensor: &Tensor) -> Value {
    let data = tensor.to_contiguous_bytes();
    let numbers = match tensor.dtype() {
        DType::Float32 => decode_chunks(&data, 4, |b| {
            json!(f32::from_le_bytes(
                b.try_into().expect("chunk width checked")
            ))
        }),
        DType::Float64 => decode_chunks(&data, 8, |b| {
            json!(f64::from_le_bytes(
                b.try_into().expect("chunk width checked")
            ))
        }),
        DType::Int8 => Some(data.iter().map(|&b| json!(b as i8)).collect()),
        DType::Int16 => decode_chunks(&data, 2, |b| {
            json!(i16::from_le_bytes(
                b.try_into().expect("chunk width checked")
            ))
        }),
        DType::Int32 => decode_chunks(&data, 4, |b| {
            json!(i32::from_le_bytes(
                b.try_into().expect("chunk width checked")
            ))
        }),
        DType::Int64 => decode_chunks(&data, 8, |b| {
            json!(i64::from_le_bytes(
                b.try_into().expect("chunk width checked")
            ))
        }),
        DType::Uint8 => Some(data.iter().map(|&b| json!(b)).collect()),
        DType::Uint16 => decode_chunks(&data, 2, |b| {
            json!(u16::from_le_bytes(
                b.try_into().expect("chunk width checked")
            ))
        }),
        DType::Uint32 => decode_chunks(&data, 4, |b| {
            json!(u32::from_le_bytes(
                b.try_into().expect("chunk width checked")
            ))
        }),
        DType::Uint64 => decode_chunks(&data, 8, |b| {
            json!(u64::from_le_bytes(
                b.try_into().expect("chunk width checked")
            ))
        }),
        DType::Bool => Some(data.iter().map(|&b| json!(b != 0)).collect()),
        DType::Float16 => decode_chunks(&data, 2, |b| {
            json!(half::f16::from_le_bytes(b.try_into().expect("chunk width checked")).to_f32())
        }),
        DType::Unspecified => None,
    };
    match numbers {
        Some(numbers) => json!({ "shape": tensor.shape(), "data": numbers }),
        None => Value::Null,
    }
}

fn decode_chunks(data: &[u8], width: usize, decode: impl Fn(&[u8]) -> Value) -> Option<Vec<Value>> {
    if !data.len().is_multiple_of(width) {
        return None;
    }
    Some(data.chunks_exact(width).map(decode).collect())
}

#[cfg(test)]
mod tests;
