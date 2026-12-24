use crate::types::if_there;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyTuple};
use rlmesh_spaces::DType;

pub fn parse_dtype_strict(dtype: &str) -> PyResult<DType> {
    DType::from_name(dtype).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!("unsupported tensor dtype {dtype:?}"))
    })
}

pub fn extract_shape<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Vec<usize>> {
    if let Ok(t) = obj.cast::<PyTuple>() {
        return t.iter().map(|x| x.extract::<usize>()).collect();
    }
    obj.try_iter()?.map(|x| x?.extract::<usize>()).collect()
}

pub fn extract_dtype<'py>(obj: &Bound<'py, PyAny>) -> PyResult<DType> {
    let name = obj
        .getattr("name")
        .and_then(|name| name.extract::<String>());
    let name = match if_there(obj.py(), name)? {
        Some(name) => name,
        None => obj.str()?.to_string(),
    };
    let norm = name.to_lowercase();
    DType::from_name(&norm).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!("a Box of dtype {name} is not supported"))
    })
}

pub fn declared_dtype(space: &Bound<'_, PyAny>) -> PyResult<DType> {
    let declared = space.getattr("dtype")?;
    match extract_dtype(&declared)? {
        DType::Unspecified => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "a space of dtype {declared} is not supported"
        ))),
        dtype => Ok(dtype),
    }
}

pub fn dtype_to_py(py: Python<'_>, dtype: DType) -> PyResult<Bound<'_, PyAny>> {
    py.import("numpy")?
        .getattr("dtype")?
        .call1((dtype_name(dtype),))
}

/// `float32` for a `Dict` or `Tuple` space, which has no dtype of its own.
pub fn dtype_name(dtype: DType) -> &'static str {
    match dtype {
        DType::Unspecified => "float32",
        dtype => dtype.name(),
    }
}

pub fn flatten_f64<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Vec<f64>> {
    let mut out = Vec::new();
    flatten_f64_into(obj, &mut out)?;
    Ok(out)
}

fn flatten_f64_into<'py>(obj: &Bound<'py, PyAny>, out: &mut Vec<f64>) -> PyResult<()> {
    if let Ok(value) = obj.extract::<f64>() {
        out.push(value);
        return Ok(());
    }
    for item in obj.try_iter()? {
        flatten_f64_into(&item?, out)?;
    }
    Ok(())
}

/// When neither imports, the error is `gymnasium`'s.
pub fn import_gym<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyModule>> {
    py.import("gymnasium")
        .or_else(|err| py.import("gym").map_err(|_| err))
}
