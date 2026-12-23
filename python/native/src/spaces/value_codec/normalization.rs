use pyo3::prelude::*;
use pyo3::types::PyAny;

pub(crate) fn normalize_space_value_input<'py>(
    value: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    normalize_python_wrapper(value)
}

pub(super) fn normalize_metadata_value<'py>(
    value: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    normalize_python_wrapper(value)
}

fn normalize_python_wrapper<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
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
