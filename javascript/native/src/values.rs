use napi::Result;
use napi::bindgen_prelude::{Float64Array, Uint8Array};
use napi_derive::napi;
use rlmesh_session::sdk;
use rlmesh_session::spec::apply::{Tensor, Value, encode};
use rlmesh_session::wire::{DType, PartSpec};

use crate::errors::invalid;

#[napi(object)]
pub struct FieldInfo {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u32>,
}

fn fields_info(fields: &[rlmesh_session::wire::FieldSpec]) -> Vec<FieldInfo> {
    fields
        .iter()
        .map(|f| FieldInfo {
            name: f.name.clone(),
            dtype: f.dtype.name().to_string(),
            shape: f.shape.clone(),
        })
        .collect()
}

#[napi(object)]
pub struct CommandInfo {
    pub mode: String,
    pub fields: Vec<FieldInfo>,
    pub group: Option<String>,
    pub safe: String,
    pub control_hz: f64,
}

#[napi(object)]
pub struct PartInfo {
    pub path: String,
    pub kind: String,
    pub hz: f64,
    pub event: bool,
    pub encoding: String,
    pub fields: Vec<FieldInfo>,
    pub command: Option<CommandInfo>,
}

pub(super) fn part_info(part: &PartSpec) -> PartInfo {
    PartInfo {
        path: part.path.to_string(),
        kind: part.kind.clone(),
        hz: part.hz,
        event: part.event,
        encoding: part.encoding.wire_name().to_string(),
        fields: fields_info(&part.fields),
        command: part.command.as_ref().map(|command| CommandInfo {
            mode: command.mode.clone(),
            fields: fields_info(&command.fields),
            group: command.group.clone(),
            safe: command.safe_behavior.clone(),
            control_hz: part.control_hz,
        }),
    }
}

#[napi(object)]
pub struct TensorData {
    pub name: Option<String>,
    pub dtype: String,
    pub shape: Vec<u32>,
    pub data: Uint8Array,
}

pub(super) fn tensor_out(name: Option<String>, tensor: Tensor) -> TensorData {
    TensorData {
        name,
        dtype: tensor.dtype.name().to_string(),
        shape: tensor.shape,
        data: Uint8Array::new(tensor.data),
    }
}

/// `values` as packed `float16` bytes, for a runtime with no `Float16Array`.
#[napi]
pub fn float16_bytes(values: Float64Array) -> Uint8Array {
    Uint8Array::new(encode(DType::F16, &values))
}

fn tensor_in(entry: &str, tensor: &TensorData) -> Result<Tensor> {
    sdk::tensor(
        entry,
        &tensor.dtype,
        tensor.shape.clone(),
        tensor.data.to_vec(),
    )
    .map_err(invalid)
}

#[napi(object)]
pub struct EntryValue {
    pub entry: String,
    pub tensor: Option<TensorData>,
    pub fields: Option<Vec<TensorData>>,
    pub text: Option<String>,
}

pub(super) fn value_out(entry: String, value: Value) -> EntryValue {
    let mut out = EntryValue {
        entry,
        tensor: None,
        fields: None,
        text: None,
    };
    match value {
        Value::Tensor(tensor) => out.tensor = Some(tensor_out(None, tensor)),
        Value::Dict(fields) => {
            out.fields = Some(
                fields
                    .into_iter()
                    .map(|(name, tensor)| tensor_out(Some(name), tensor))
                    .collect(),
            );
        }
        Value::Text(text) => out.text = Some(text),
    }
    out
}

pub(super) fn values_in(values: &[EntryValue]) -> Result<Vec<(String, Value)>> {
    values
        .iter()
        .map(|v| {
            let value = match (&v.tensor, &v.fields) {
                (Some(tensor), None) => Value::Tensor(tensor_in(&v.entry, tensor)?),
                (None, Some(fields)) => Value::Dict(
                    fields
                        .iter()
                        .map(|t| {
                            let name = t.name.clone().unwrap_or_default();
                            let tensor = tensor_in(&format!("{}.{name}", v.entry), t)?;
                            Ok((name, tensor))
                        })
                        .collect::<Result<_>>()?,
                ),
                _ => {
                    return Err(invalid(format!(
                        "{}: an action is an array or a dict of arrays",
                        v.entry
                    )));
                }
            };
            Ok((v.entry.clone(), value))
        })
        .collect()
}
