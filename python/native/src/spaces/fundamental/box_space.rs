use crate::spaces::utils::*;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBytes, PyDict};
use rlmesh_spaces::spaces::*;
use rlmesh_spaces::{
    BoxBounds, BoxSpec, DType, ElementwiseBounds, TypedElementwiseBounds, TypedUniformBounds,
    UniformBounds,
};

pub fn make_box<'py>(
    py: Python<'py>,
    spaces: &Bound<'py, PyAny>,
    spec: &SpaceSpec,
) -> PyResult<Bound<'py, PyAny>> {
    let b = match &spec.spec {
        Some(SpaceKind::Box(b)) => b,
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "missing box detail",
            ));
        }
    };

    let shape_i64 = spec.shape.clone();
    let shape: Vec<usize> = shape_i64.iter().map(|&x| x as usize).collect();

    let np = py.import("numpy")?;
    let dtype = dtype_to_py(py, spec.dtype)?;

    let (low_obj, high_obj) = match &b.bounds {
        Some(BoxBounds::Unbounded(_)) => {
            let inf = np.getattr("inf")?;
            let low = np.getattr("full")?.call1((
                &shape,
                inf.clone().call_method0("__neg__")?,
                &dtype,
            ))?;
            let high = np.getattr("full")?.call1((&shape, inf, &dtype))?;
            (low, high)
        }
        Some(BoxBounds::Uniform(s)) => {
            let low = np.getattr("full")?.call1((&shape, s.low, &dtype))?;
            let high = np.getattr("full")?.call1((&shape, s.high, &dtype))?;
            (low, high)
        }
        Some(BoxBounds::Elementwise(t)) => {
            let low = np
                .getattr("array")?
                .call1((t.low.clone(), &dtype))?
                .call_method1("reshape", (shape.clone(),))?;
            let high = np
                .getattr("array")?
                .call1((t.high.clone(), &dtype))?
                .call_method1("reshape", (shape.clone(),))?;
            (low, high)
        }
        Some(BoxBounds::TypedUniform(t)) => {
            let low_scalar = typed_bytes_to_np(py, &np, &t.low, &dtype, &[1])?;
            let high_scalar = typed_bytes_to_np(py, &np, &t.high, &dtype, &[1])?;
            let low = np
                .getattr("full")?
                .call1((&shape, low_scalar.get_item(0)?, &dtype))?;
            let high = np
                .getattr("full")?
                .call1((&shape, high_scalar.get_item(0)?, &dtype))?;
            (low, high)
        }
        Some(BoxBounds::TypedElementwise(t)) => {
            let low = typed_bytes_to_np(py, &np, &t.low, &dtype, &shape)?;
            let high = typed_bytes_to_np(py, &np, &t.high, &dtype, &shape)?;
            (low, high)
        }
        None => return Err(pyo3::exceptions::PyValueError::new_err("missing bounds")),
    };

    let kwargs = PyDict::new(py);
    kwargs.set_item("shape", shape)?;
    kwargs.set_item("dtype", dtype)?;

    spaces
        .getattr("Box")?
        .call((low_obj, high_obj), Some(&kwargs))
}

fn typed_bytes_to_np<'py>(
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
    let low = space.getattr("low")?;
    let high = space.getattr("high")?;

    let box_spec = build_box_bounds(py, &shape_usize, dtype, &low, &high)?;

    Ok(SpaceSpec {
        shape,
        dtype,
        spec: Some(SpaceKind::Box(box_spec)),
    })
}

fn is_integral_dtype(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::Bool
            | DType::Uint8
            | DType::Int8
            | DType::Int16
            | DType::Uint16
            | DType::Int32
            | DType::Uint32
            | DType::Int64
            | DType::Uint64
    )
}

fn build_box_bounds<'py>(
    py: Python<'py>,
    shape: &[usize],
    dtype: DType,
    low: &Bound<'py, PyAny>,
    high: &Bound<'py, PyAny>,
) -> PyResult<BoxSpec> {
    let np = py.import("numpy")?;

    let low = broadcast_to(&np, low, shape)?;
    let high = broadcast_to(&np, high, shape)?;

    if is_integral_dtype(dtype) {
        return integral_box_bounds(py, &np, dtype, &low, &high);
    }

    let lo_vec = flatten_f64(&low)?;
    let hi_vec = flatten_f64(&high)?;

    let all_neg_inf = lo_vec
        .iter()
        .all(|x| x.is_infinite() && x.is_sign_negative());
    let all_pos_inf = hi_vec
        .iter()
        .all(|x| x.is_infinite() && x.is_sign_positive());
    if all_neg_inf && all_pos_inf {
        return Ok(BoxSpec {
            bounds: Some(BoxBounds::Unbounded(true)),
        });
    }

    if let (Some(lo), Some(hi)) = (uniform_value(&lo_vec), uniform_value(&hi_vec)) {
        return Ok(BoxSpec {
            bounds: Some(BoxBounds::Uniform(UniformBounds { low: lo, high: hi })),
        });
    }

    Ok(BoxSpec {
        bounds: Some(BoxBounds::Elementwise(ElementwiseBounds {
            low: lo_vec,
            high: hi_vec,
        })),
    })
}

fn integral_box_bounds<'py>(
    py: Python<'py>,
    np: &Bound<'py, PyAny>,
    dtype: DType,
    low: &Bound<'py, PyAny>,
    high: &Bound<'py, PyAny>,
) -> PyResult<BoxSpec> {
    let low_bytes = typed_bytes_from_np(py, np, dtype, low)?;
    let high_bytes = typed_bytes_from_np(py, np, dtype, high)?;

    let elem = rlmesh_spaces::dtype_size(dtype);
    if let (Some(low_one), Some(high_one)) = (
        uniform_chunk(&low_bytes, elem),
        uniform_chunk(&high_bytes, elem),
    ) {
        return Ok(BoxSpec {
            bounds: Some(BoxBounds::TypedUniform(TypedUniformBounds {
                low: low_one,
                high: high_one,
            })),
        });
    }

    Ok(BoxSpec {
        bounds: Some(BoxBounds::TypedElementwise(TypedElementwiseBounds {
            low: low_bytes,
            high: high_bytes,
        })),
    })
}

fn typed_bytes_from_np<'py>(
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

fn uniform_value(values: &[f64]) -> Option<f64> {
    let first = *values.first()?;
    values
        .iter()
        .all(|v| v.to_bits() == first.to_bits())
        .then_some(first)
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
