use pyo3::prelude::*;
use pyo3::types::{PyAny, PyTuple};
use rlmesh_spaces::DType;

/// Parse a tensor dtype name, rejecting anything unknown.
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
    let name = if let Ok(n) = obj.getattr("name").and_then(|x| x.extract::<String>()) {
        n
    } else {
        obj.str()?.to_string()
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

pub fn dtype_to_py<'py, T>(py: Python<'py>, dt: T) -> PyResult<Bound<'py, PyAny>>
where
    T: Into<i32>,
{
    let np = py.import("numpy")?;
    let name = dtype_name(dt);
    np.getattr("dtype")?.call1((name,))
}

pub fn dtype_name<T>(dt: T) -> &'static str
where
    T: Into<i32>,
{
    match DType::try_from(dt.into()).unwrap_or(DType::Unspecified) {
        DType::Unspecified => "float32",
        dtype => dtype.name(),
    }
}

/// Flatten an arbitrarily nested array-like (numpy ndarray of any rank,
/// nested lists/tuples, or a scalar) into a flat row-major `Vec<f64>`.
/// Rank>=2 arrays are descended into, so a multi-dimensional Box keeps its
/// per-element bounds.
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

/// `gymnasium`, or `gym` where only that imports. When neither does, the error
/// is `gymnasium`'s.
pub fn import_gym<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyModule>> {
    py.import("gymnasium")
        .or_else(|err| py.import("gym").map_err(|_| err))
}
