use crate::spaces::utils::*;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBytes, PyDict};
use rlmesh_spaces::spaces::*;
use rlmesh_spaces::{BoxBounds, BoxSpec, DType};

pub fn make_box<'py>(
    py: Python<'py>,
    spaces: &Bound<'py, PyAny>,
    spec: &SpaceSpec,
) -> PyResult<Bound<'py, PyAny>> {
    let Some(SpaceKind::Box(BoxSpec {
        bounds: Some(bounds),
    })) = &spec.spec
    else {
        return Err(pyo3::exceptions::PyValueError::new_err("missing bounds"));
    };
    let shape: Vec<usize> = spec.shape.iter().map(|&dim| dim as usize).collect();
    let np = py.import("numpy")?;
    let dtype = dtype_to_py(py, spec.dtype)?;

    let edge = |bytes: &[u8]| {
        if bytes.len() == rlmesh_spaces::dtype_size(spec.dtype) {
            let one = bytes_to_np(py, &np, bytes, &dtype, &[1])?.get_item(0)?;
            return np.getattr("full")?.call1((&shape, one, &dtype));
        }
        bytes_to_np(py, &np, bytes, &dtype, &shape)
    };
    let [low, high] = bounds.edges(spec.dtype);
    let (low, high) = (edge(&low)?, edge(&high)?);

    let kwargs = PyDict::new(py);
    kwargs.set_item("shape", shape)?;
    kwargs.set_item("dtype", dtype)?;
    spaces.getattr("Box")?.call((low, high), Some(&kwargs))
}

fn bytes_to_np<'py>(
    py: Python<'py>,
    np: &Bound<'py, PyAny>,
    bytes: &[u8],
    dtype: &Bound<'py, PyAny>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    let buffer = PyBytes::new(py, bytes);
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", dtype)?;
    np.getattr("frombuffer")?
        .call((buffer,), Some(&kwargs))?
        .call_method0("copy")?
        .call_method1("reshape", (shape.to_vec(),))
}

pub fn parse_box<'py>(space: &Bound<'py, PyAny>) -> PyResult<SpaceSpec> {
    let py = space.py();
    let shape_usize = extract_shape(&space.getattr("shape")?)?;
    let shape: Vec<i64> = shape_usize.iter().map(|&x| x as i64).collect();

    let dtype = extract_dtype(&space.getattr("dtype")?)?;
    let np = py.import("numpy")?;
    let edge = |name: &str| {
        let whole = broadcast_to(&np, &space.getattr(name)?, &shape_usize)?;
        bytes_from_np(py, &np, dtype, &whole)
    };
    let (low, high) = (edge("low")?, edge("high")?);

    let elem = rlmesh_spaces::dtype_size(dtype);
    let bounds = match (uniform_chunk(&low, elem), uniform_chunk(&high, elem)) {
        (Some(low), Some(high)) => {
            let uniform = BoxBounds::Uniform { low, high };
            match dtype.is_float() && uniform == BoxBounds::full_range(dtype) {
                true => BoxBounds::Unbounded,
                false => uniform,
            }
        }
        _ => BoxBounds::Elementwise { low, high },
    };
    Ok(SpaceSpec {
        shape,
        dtype,
        spec: Some(SpaceKind::Box(BoxSpec {
            bounds: Some(bounds),
        })),
    })
}

fn bytes_from_np<'py>(
    py: Python<'py>,
    np: &Bound<'py, PyAny>,
    dtype: DType,
    array: &Bound<'py, PyAny>,
) -> PyResult<Vec<u8>> {
    let np_dtype = dtype_to_py(py, dtype)?;
    let typed = array.call_method1("astype", (np_dtype,))?;
    let contiguous = np.getattr("ascontiguousarray")?.call1((typed,))?;
    contiguous.call_method0("tobytes")?.extract::<Vec<u8>>()
}

fn uniform_chunk(bytes: &[u8], elem: usize) -> Option<Vec<u8>> {
    if bytes.is_empty() || !bytes.len().is_multiple_of(elem) {
        return None;
    }
    let first = &bytes[..elem];
    bytes
        .chunks_exact(elem)
        .all(|chunk| chunk == first)
        .then(|| first.to_vec())
}

fn broadcast_to<'py>(
    np: &Bound<'py, PyAny>,
    obj: &Bound<'py, PyAny>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    let array = np.getattr("asarray")?.call1((obj,))?;
    np.getattr("broadcast_to")?.call1((array, shape.to_vec()))
}

#[cfg(test)]
mod tests;
