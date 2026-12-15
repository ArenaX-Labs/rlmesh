use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rlmesh_session::sdk;
use rlmesh_session::spec::apply::{Tensor, Value};
use rlmesh_session::wire::PartSpec;

use super::errors::SessionException;
use crate::spaces::wrap_native_tensor;

pub(super) fn field_bytes(
    py: Python<'_>,
    path: &str,
    fields: &[Bound<'_, PyAny>],
) -> PyResult<Vec<Vec<u8>>> {
    let mut owned: Vec<Vec<u8>> = Vec::with_capacity(fields.len());
    for field in fields {
        if let Ok(text) = field.extract::<String>() {
            owned.push(text.into_bytes());
        } else {
            let buffer = PyBuffer::<u8>::get(field).map_err(|_| {
                PyValueError::new_err(format!(
                    "{path}: a field must be a C-contiguous bytes-like or a str"
                ))
            })?;
            owned.push(buffer.to_vec(py)?);
        }
    }
    Ok(owned)
}

type FieldInfo = (String, String, Vec<u32>);

fn fields_info(fields: &[rlmesh_session::wire::FieldSpec]) -> Vec<FieldInfo> {
    fields
        .iter()
        .map(|f| (f.name.clone(), f.dtype.name().to_string(), f.shape.clone()))
        .collect()
}

pub(crate) fn part_dict<'py>(py: Python<'py>, part: &PartSpec) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("path", part.path.as_str())?;
    d.set_item("kind", &part.kind)?;
    d.set_item("hz", part.hz)?;
    d.set_item("event", part.event)?;
    d.set_item("encoding", part.encoding.wire_name())?;
    d.set_item("fields", fields_info(&part.fields))?;
    match &part.command {
        Some(command) => {
            let c = PyDict::new(py);
            c.set_item("mode", &command.mode)?;
            c.set_item("fields", fields_info(&command.fields))?;
            c.set_item("group", command.group.as_deref())?;
            c.set_item("safe", &command.safe_behavior)?;
            c.set_item("control_hz", part.control_hz)?;
            d.set_item("command", c)?;
        }
        None => d.set_item("command", py.None())?,
    }
    Ok(d)
}

/// An `rlmesh_session::spec` tensor as a native `Tensor` (zero-copy when its buffer
/// is 8-byte aligned; one copy otherwise).
pub(crate) fn tensor_to_py<'py>(py: Python<'py>, tensor: Tensor) -> PyResult<Bound<'py, PyAny>> {
    let dtype = rlmesh_spaces::DType::from_name(tensor.dtype.name()).ok_or_else(|| {
        SessionException::new_err(format!("no tensor dtype for {}", tensor.dtype.name()))
    })?;
    let shape: Vec<i64> = tensor.shape.iter().map(|d| i64::from(*d)).collect();
    let native = if tensor.data.as_ptr().addr().is_multiple_of(8) {
        rlmesh_spaces::Tensor::from_vec(tensor.data, shape, dtype)
    } else {
        rlmesh_spaces::Tensor::from_slice(&tensor.data, &shape, dtype)
    }
    .map_err(|e| SessionException::new_err(e.to_string()))?;
    wrap_native_tensor(py, native)
}

pub(crate) fn value_to_py<'py>(py: Python<'py>, value: Value) -> PyResult<Bound<'py, PyAny>> {
    match value {
        Value::Tensor(tensor) => tensor_to_py(py, tensor),
        Value::Dict(fields) => {
            let d = PyDict::new(py);
            for (name, tensor) in fields {
                d.set_item(name, tensor_to_py(py, tensor)?)?;
            }
            Ok(d.into_any())
        }
        Value::Text(text) => Ok(text.into_pyobject(py)?.into_any()),
    }
}

/// One array from Python: `(dtype, shape, bytes-like)`.
pub(crate) fn tensor_from_py(entry: &str, obj: &Bound<'_, PyAny>) -> PyResult<Tensor> {
    let (dtype, shape, data): (String, Vec<u32>, PyBuffer<u8>) = obj.extract().map_err(|_| {
        PyValueError::new_err(format!(
            "{entry}: expected an array, got {}",
            obj.get_type()
                .name()
                .map_or_else(|_| "?".into(), |n| n.to_string())
        ))
    })?;
    let data = data.to_vec(obj.py())?;
    sdk::tensor(entry, &dtype, shape, data).map_err(PyValueError::new_err)
}

/// What `predict` returned, by action entry: an array, or a dict of arrays.
pub(crate) fn values_from_py(output: &Bound<'_, PyAny>) -> PyResult<Vec<(String, Value)>> {
    let dict = output
        .cast::<PyDict>()
        .map_err(|_| PyValueError::new_err("predict must return a dict keyed by action name"))?;
    let mut values = Vec::with_capacity(dict.len());
    for (key, item) in dict.iter() {
        let entry: String = key.extract()?;
        let value = match item.cast::<PyDict>() {
            Ok(fields) => Value::Dict(
                fields
                    .iter()
                    .map(|(name, array)| {
                        let name: String = name.extract()?;
                        let tensor = tensor_from_py(&format!("{entry}.{name}"), &array)?;
                        Ok((name, tensor))
                    })
                    .collect::<PyResult<_>>()?,
            ),
            Err(_) => Value::Tensor(tensor_from_py(&entry, &item)?),
        };
        values.push((entry, value));
    }
    Ok(values)
}
