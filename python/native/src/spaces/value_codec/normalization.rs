use pyo3::prelude::*;
use pyo3::types::PyAny;

/// A named tuple, an array or a scalar of another library as plain Python values.
pub(crate) fn plain_value<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if value.hasattr("_asdict")? {
        return value.call_method0("_asdict");
    }
    if value.hasattr("tolist")? {
        return value.call_method0("tolist");
    }
    if value.hasattr("item")? {
        return value.call_method0("item");
    }
    Ok(value.clone())
}
