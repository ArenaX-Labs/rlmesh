use pyo3::prelude::*;
use pyo3::types::PyDict;
use rlmesh_session::spec::apply::Tensor;
use rlmesh_session::wire::PartSpec;

use super::errors::SessionException;
use crate::spaces::wrap_native_tensor;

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
            c.set_item("hold_max_s", command.hold_max.as_secs_f64())?;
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
