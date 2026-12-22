use std::collections::BTreeMap;

use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyList, PyString, PyTuple};
use rlmesh_spaces::spaces::{SpaceKind, SpaceSpec};
use rlmesh_spaces::{Conformance, DType, Scalar, SpaceValue, Tensor, conform};

use rlmesh::binding::{Fit, ImageLeaves, Place};

use super::ValueBackend;
use super::normalization::normalize_space_value_input;
use crate::spaces::tensor::{
    extract_tensor, make_tensor, with_contiguous_bytes, wrap_native_tensor,
};
use crate::spaces::utils::dtype_name;
use crate::types::to_py_err;

pub(crate) fn space_value_to_py_with_backend<'py>(
    py: Python<'py>,
    value: &SpaceValue,
    space: &SpaceSpec,
    backend: ValueBackend,
) -> PyResult<Bound<'py, PyAny>> {
    validate_received_value(space, value)?;
    space_value_to_py(py, value, space, &move |py, value, space| {
        array_leaf_to_py_with_backend(py, value, space, backend)
    })
}

pub(crate) fn space_value_to_py_neutral<'py>(
    py: Python<'py>,
    value: &SpaceValue,
    space: &SpaceSpec,
) -> PyResult<Bound<'py, PyAny>> {
    validate_received_value(space, value)?;
    space_value_to_py(py, value, space, &array_leaf_to_py_neutral)
}

pub(super) fn validate_received_value(space: &SpaceSpec, value: &SpaceValue) -> PyResult<()> {
    if let Conformance::Structural(err) = conform(space, value) {
        return Err(crate::types::ProtocolException::new_err(err.to_string()));
    }
    Ok(())
}

type LeafEncoder<'py> = dyn Fn(Python<'py>, &SpaceValue, &SpaceSpec) -> PyResult<Bound<'py, PyAny>>;

fn space_value_to_py<'py>(
    py: Python<'py>,
    value: &SpaceValue,
    space: &SpaceSpec,
    leaf: &LeafEncoder<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    match (space.spec.as_ref(), value) {
        (Some(SpaceKind::Box(_)), SpaceValue::Box(_))
        | (Some(SpaceKind::MultiBinary(_)), SpaceValue::MultiBinary(_))
        | (Some(SpaceKind::MultiDiscrete(_)), SpaceValue::MultiDiscrete(_)) => {
            leaf(py, value, space)
        }
        (Some(SpaceKind::Discrete(_)), SpaceValue::Discrete(value)) => {
            Ok(value.into_pyobject(py)?.into_any())
        }
        (Some(SpaceKind::Text(_)), SpaceValue::Text(value)) => {
            Ok(value.into_pyobject(py)?.into_any())
        }
        (Some(SpaceKind::Dict(spec)), SpaceValue::Dict(values)) => {
            let dict = PyDict::new(py);
            for (key, child_space) in spec.keys.iter().zip(spec.spaces.iter()) {
                let child_value = &values[key];
                dict.set_item(key, space_value_to_py(py, child_value, child_space, leaf)?)?;
            }
            Ok(dict.into_any())
        }
        (Some(SpaceKind::Tuple(spec)), SpaceValue::Tuple(values)) => {
            if values.len() != spec.spaces.len() {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "tuple arity mismatch: expected {}, got {}",
                    spec.spaces.len(),
                    values.len()
                )));
            }
            let items = values
                .iter()
                .zip(spec.spaces.iter())
                .map(|(value, child_space)| {
                    space_value_to_py(py, value, child_space, leaf).map(|value| value.unbind())
                })
                .collect::<PyResult<Vec<_>>>()?;
            Ok(PyTuple::new(py, items)?.into_any())
        }
        _ => Err(pyo3::exceptions::PyTypeError::new_err(
            "space/value kind mismatch",
        )),
    }
}

fn array_leaf_to_py_with_backend<'py>(
    py: Python<'py>,
    value: &SpaceValue,
    space: &SpaceSpec,
    backend: ValueBackend,
) -> PyResult<Bound<'py, PyAny>> {
    match value {
        SpaceValue::Box(value) => {
            decode_array_like_value_with_backend(py, &value.to_contiguous_bytes(), space, backend)
        }
        SpaceValue::MultiBinary(values) => {
            let bytes = values
                .iter()
                .map(|value| u8::from(*value))
                .collect::<Vec<_>>();
            decode_array_like_value_with_backend(py, &bytes, space, backend)
        }
        SpaceValue::MultiDiscrete(values) => {
            let bytes = encode_i64_sequence_bytes(values, space.dtype)?;
            decode_array_like_value_with_backend(py, &bytes, space, backend)
        }
        _ => unreachable!("array_leaf only dispatched for array-like kinds"),
    }
}

fn array_leaf_to_py_neutral<'py>(
    py: Python<'py>,
    value: &SpaceValue,
    space: &SpaceSpec,
) -> PyResult<Bound<'py, PyAny>> {
    match value {
        SpaceValue::Box(value) => wrap_native_tensor(py, value.clone()),
        SpaceValue::MultiBinary(values) => {
            let bytes = values
                .iter()
                .map(|value| u8::from(*value))
                .collect::<Vec<_>>();
            tensor_from_array_bytes(py, bytes, space.shape.clone(), space.dtype)
        }
        SpaceValue::MultiDiscrete(values) => {
            let bytes = encode_i64_sequence_bytes(values, space.dtype)?;
            tensor_from_array_bytes(py, bytes, space.shape.clone(), space.dtype)
        }
        _ => unreachable!("array_leaf only dispatched for array-like kinds"),
    }
}

pub(crate) fn py_any_to_space_value_with_backend(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    space: &SpaceSpec,
    backend: ValueBackend,
) -> PyResult<SpaceValue> {
    observation_to_space_value(py, value, space, backend, None)
}

pub(crate) fn observation_to_space_value(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    space: &SpaceSpec,
    backend: ValueBackend,
    images: Option<&ImageLeaves>,
) -> PyResult<SpaceValue> {
    let encoded = py_any_to_space_value_unchecked(py, value, space, backend, &Place::root(images))?;
    if let Conformance::Structural(err) = conform(space, &encoded) {
        return Err(pyo3::exceptions::PyValueError::new_err(err.to_string()));
    }
    Ok(encoded)
}

pub(super) fn py_any_to_space_value_unchecked(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    space: &SpaceSpec,
    backend: ValueBackend,
    place: &Place<'_>,
) -> PyResult<SpaceValue> {
    Ok(match space.spec.as_ref() {
        Some(SpaceKind::Box(_)) => SpaceValue::Box(box_tensor(py, value, space, backend, place)?),
        Some(SpaceKind::Discrete(_)) => {
            let unwrapped = scalar_from_native_tensor(value)?;
            let normalized = normalize_space_value_input(unwrapped.as_ref().unwrap_or(value))?;
            let value = if let Ok(flag) = normalized.extract::<bool>() {
                i64::from(flag)
            } else if let Ok(number) = normalized.extract::<i64>() {
                number
            } else {
                let number = normalized.extract::<f64>()?;
                if !number.is_finite() || number.fract() != 0.0 {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "Discrete value must be an integer, got {number}"
                    )));
                }
                number as i64
            };
            SpaceValue::Discrete(value)
        }
        Some(SpaceKind::MultiBinary(_)) => {
            let bytes = encode_array_like_value_with_backend(py, value, space, backend, place)?;
            SpaceValue::MultiBinary(
                rlmesh_spaces::spaces::multi_binary_bits(decode_i64_sequence_bytes(
                    &bytes,
                    space.dtype,
                )?)
                .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))?,
            )
        }
        Some(SpaceKind::MultiDiscrete(_)) => {
            let bytes = encode_array_like_value_with_backend(py, value, space, backend, place)?;
            SpaceValue::MultiDiscrete(decode_i64_sequence_bytes(&bytes, space.dtype)?)
        }
        Some(SpaceKind::Text(_)) => {
            SpaceValue::Text(normalize_space_value_input(value)?.extract::<String>()?)
        }
        Some(SpaceKind::Dict(spec)) => {
            let normalized = normalize_space_value_input(value)?;
            let dict = normalized.cast::<PyDict>()?;
            let mut values = BTreeMap::new();
            for (key, child_space) in spec.keys.iter().zip(spec.spaces.iter()) {
                if let Some(child) = dict.get_item(key)? {
                    values.insert(
                        key.clone(),
                        py_any_to_space_value_unchecked(
                            py,
                            &child,
                            child_space,
                            backend,
                            &place.key(key),
                        )?,
                    );
                }
            }
            SpaceValue::Dict(values)
        }
        Some(SpaceKind::Tuple(spec)) => {
            let items = if let Ok(tuple) = value.cast::<PyTuple>() {
                tuple.iter().collect::<Vec<_>>()
            } else if let Ok(list) = value.cast::<PyList>() {
                list.iter().collect::<Vec<_>>()
            } else {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "Tuple space values must be a tuple or list",
                ));
            };
            if items.len() != spec.spaces.len() {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Tuple space expected {} items, got {}",
                    spec.spaces.len(),
                    items.len()
                )));
            }
            let values = items
                .iter()
                .zip(spec.spaces.iter())
                .enumerate()
                .map(|(index, (item, child_space))| {
                    let place = place.item(index);
                    py_any_to_space_value_unchecked(py, item, child_space, backend, &place)
                })
                .collect::<PyResult<Vec<_>>>()?;
            SpaceValue::Tuple(values)
        }
        None => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "space spec is missing",
            ));
        }
    })
}

fn box_tensor(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    space: &SpaceSpec,
    backend: ValueBackend,
    place: &Place<'_>,
) -> PyResult<Tensor> {
    let invalid = |err: rlmesh_spaces::TensorError| {
        pyo3::exceptions::PyValueError::new_err(format!("invalid box value: {err}"))
    };
    if let Some(tensor) = extract_tensor(value)? {
        if let Some(shared) = shared_native_tensor(&tensor.inner, space, place)? {
            return Ok(shared);
        }
    } else if backend.prefers_numpy(py)? {
        let array = numpy_array(py, value, space)?;
        let copied = with_contiguous_bytes(&array, |buffer, bytes| {
            match fit(place, buffer.shape(), space)? {
                Fit::AsIs => Tensor::from_slice(bytes, &space.shape, space.dtype),
                across => {
                    let bytes = across.arrange(bytes.into(), buffer.item_size());
                    Tensor::from_vec(bytes.into_owned(), space.shape.clone(), space.dtype)
                }
            }
            .map_err(invalid)
        });
        return match copied {
            Some(tensor) => tensor,
            None => {
                let bytes = numpy_bytes(&array, space, place)?;
                Tensor::from_vec(bytes, space.shape.clone(), space.dtype).map_err(invalid)
            }
        };
    }
    Tensor::from_vec(
        encode_array_like_value_with_backend(py, value, space, backend, place)?,
        space.shape.clone(),
        space.dtype,
    )
    .map_err(invalid)
}

fn fit(place: &Place<'_>, got: &[usize], space: &SpaceSpec) -> PyResult<Fit> {
    place
        .fit(got.iter().map(|&dim| dim as i64), &space.shape)
        .map_err(to_py_err)
}

pub(crate) fn tensor_from_array_bytes<'py>(
    py: Python<'py>,
    bytes: Vec<u8>,
    shape: Vec<i64>,
    dtype: impl Into<i32>,
) -> PyResult<Bound<'py, PyAny>> {
    let shape = shape
        .into_iter()
        .map(|dim| {
            usize::try_from(dim).map_err(|_| {
                pyo3::exceptions::PyValueError::new_err(format!("negative shape dimension: {dim}"))
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    tensor_from_shape(py, bytes, shape, dtype_name(dtype))
}

pub(crate) fn tensor_from_shape<'py>(
    py: Python<'py>,
    bytes: Vec<u8>,
    shape: Vec<usize>,
    dtype: impl Into<String>,
) -> PyResult<Bound<'py, PyAny>> {
    make_tensor(py, bytes, shape, dtype)
}

pub(crate) fn encode_array_like_value_with_backend(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    space: &SpaceSpec,
    backend: ValueBackend,
    place: &Place<'_>,
) -> PyResult<Vec<u8>> {
    if let Some(bytes) = encode_native_tensor(value, space, place)? {
        return Ok(bytes);
    }
    if backend.prefers_numpy(py)? {
        return numpy_bytes(&numpy_array(py, value, space)?, space, place);
    }
    encode_scalars(value, space, place)
}

pub(crate) fn decode_array_like_value_with_backend<'py>(
    py: Python<'py>,
    bytes: &[u8],
    space: &SpaceSpec,
    backend: ValueBackend,
) -> PyResult<Bound<'py, PyAny>> {
    if backend.prefers_numpy(py)? {
        return decode_with_numpy(py, bytes, space);
    }

    let base_shape = shape_to_usize(&space.shape)?;
    let base_numel = element_count(&base_shape);
    let dtype = resolve_dtype(space.dtype);
    let item_size = dtype_size(dtype);
    let item_count = bytes.len() / item_size;

    if item_count == base_numel {
        if base_shape.is_empty() {
            let scalars = decode_scalars(bytes, dtype)?;
            return scalar_to_bound(
                py,
                scalars.first().ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err("expected one decoded scalar")
                })?,
            );
        }
        return make_tensor(
            py,
            bytes.to_vec(),
            base_shape,
            dtype_name(space.dtype as i32),
        );
    }

    if base_numel > 0 && item_count.is_multiple_of(base_numel) {
        let batch_size = item_count / base_numel;
        let mut batch_shape = vec![batch_size];
        batch_shape.extend(base_shape);
        return make_tensor(
            py,
            bytes.to_vec(),
            batch_shape,
            dtype_name(space.dtype as i32),
        );
    }

    make_tensor(
        py,
        bytes.to_vec(),
        vec![item_count],
        dtype_name(space.dtype as i32),
    )
}

pub(crate) fn encode_i64_sequence_bytes(values: &[i64], dtype: DType) -> PyResult<Vec<u8>> {
    rlmesh_spaces::encode_i64_scalars(values, normalize_dtype(dtype))
        .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))
}

pub(crate) fn decode_i64_sequence_bytes(bytes: &[u8], dtype: DType) -> PyResult<Vec<i64>> {
    Ok(decode_scalars(bytes, dtype)?
        .into_iter()
        .map(Scalar::as_i64)
        .collect())
}

fn to_host_arraylike<'py>(value: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    if value.hasattr("cpu")? {
        return Ok(Some(value.call_method0("cpu")?));
    }
    Ok(None)
}

fn numpy_bytes(
    array: &Bound<'_, PyAny>,
    space: &SpaceSpec,
    place: &Place<'_>,
) -> PyResult<Vec<u8>> {
    let shape: Vec<usize> = array.getattr("shape")?.extract()?;
    let fit = fit(place, &shape, space)?;
    let size = dtype_size(resolve_dtype(space.dtype));
    if let Some(bytes) = with_contiguous_bytes(array, |_, bytes| {
        fit.arrange(bytes.into(), size).into_owned()
    }) {
        return Ok(bytes);
    }
    // A view with its channels moved is often contiguous once they are moved back.
    let array = match fit {
        Fit::AsIs => array.clone(),
        Fit::Across { rows, .. } if rows == shape[0] => {
            array.call_method1("transpose", ((1, 2, 0),))?
        }
        Fit::Across { .. } => array.call_method1("transpose", ((2, 0, 1),))?,
    };
    match with_contiguous_bytes(&array, |_, bytes| bytes.to_vec()) {
        Some(bytes) => Ok(bytes),
        None => array.call_method0("tobytes")?.extract(),
    }
}

/// `value` as a NumPy array of the space's dtype, refused when the cast would lose a value.
fn numpy_array<'py>(
    py: Python<'py>,
    value: &Bound<'py, PyAny>,
    space: &SpaceSpec,
) -> PyResult<Bound<'py, PyAny>> {
    let numpy = py.import("numpy")?;
    let dtype_name = dtype_name(space.dtype as i32);

    let source = match numpy.getattr("asarray")?.call1((value,)) {
        Ok(source) => source,
        Err(original) => match to_host_arraylike(value)? {
            Some(host) => numpy.getattr("asarray")?.call1((&host,))?,
            None => return Err(original),
        },
    };
    let kind = source
        .getattr("dtype")?
        .getattr("kind")?
        .extract::<String>()?;
    // Reject out-of-range integers: the asarray cast would silently wrap (300 -> 44 for uint8).
    if resolve_dtype(space.dtype).is_integer()
        && matches!(kind.as_str(), "f" | "i" | "u" | "b")
        && !casts_exactly(&numpy, &source, &kind, dtype_name)?
    {
        // A float for an integer dtype coerces only when every element is finite,
        // exactly integral and in range: never truncate or wrap silently.
        if kind == "f" {
            let rint = numpy.getattr("rint")?.call1((&source,))?;
            let integral = source.call_method1("__eq__", (&rint,))?;
            let finite = numpy.getattr("isfinite")?.call1((&source,))?;
            let clean = integral.call_method1("__and__", (finite,))?;
            if !numpy.getattr("all")?.call1((&clean,))?.is_truthy()? {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "float value supplied for integer dtype {dtype_name} is not integral"
                )));
            }
        }

        let info = numpy.getattr("iinfo")?.call1((dtype_name,))?;
        let max_exclusive = info.getattr("max")?.call_method1("__add__", (1,))?;
        let in_range = source
            .call_method1("__ge__", (info.getattr("min")?,))?
            .call_method1(
                "__and__",
                (source.call_method1("__lt__", (max_exclusive,))?,),
            )?;
        if !numpy.getattr("all")?.call1((in_range,))?.is_truthy()? {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "value supplied for integer dtype {dtype_name} is not representable in its range"
            )));
        }
    }

    numpy.getattr("asarray")?.call1((&source, dtype_name))
}

/// Whether every value an integer or bool array can hold fits `dtype_name`.
fn casts_exactly(
    numpy: &Bound<'_, PyModule>,
    source: &Bound<'_, PyAny>,
    kind: &str,
    dtype_name: &str,
) -> PyResult<bool> {
    if kind == "f" {
        return Ok(false);
    }
    numpy
        .getattr("can_cast")?
        .call1((source.getattr("dtype")?, dtype_name, "safe"))?
        .is_truthy()
}

/// A native tensor that already is the space's value, sharing its storage.
fn shared_native_tensor(
    tensor: &Tensor,
    space: &SpaceSpec,
    place: &Place<'_>,
) -> PyResult<Option<Tensor>> {
    if tensor.dtype() != space.dtype || !tensor.is_contiguous() {
        return Ok(None);
    }
    let fit = place
        .fit(tensor.shape().iter().copied(), &space.shape)
        .map_err(to_py_err)?;
    Ok(match fit {
        Fit::AsIs => tensor.reshape(&space.shape).ok(),
        Fit::Across { .. } => None,
    })
}

fn encode_native_tensor(
    value: &Bound<'_, PyAny>,
    space: &SpaceSpec,
    place: &Place<'_>,
) -> PyResult<Option<Vec<u8>>> {
    let Some(tensor) = extract_tensor(value)? else {
        return Ok(None);
    };
    let expected = normalize_dtype(resolve_dtype(space.dtype));
    let actual = normalize_dtype(tensor.inner.dtype());
    if actual != expected {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "tensor dtype {} does not match space dtype {}",
            actual.name(),
            expected.name(),
        )));
    }
    let fit = place
        .fit(tensor.inner.shape().iter().copied(), &space.shape)
        .map_err(to_py_err)?;
    let bytes = tensor.inner.to_contiguous_bytes();
    Ok(Some(fit.arrange(bytes, dtype_size(expected)).into_owned()))
}

fn encode_scalars(
    value: &Bound<'_, PyAny>,
    space: &SpaceSpec,
    place: &Place<'_>,
) -> PyResult<Vec<u8>> {
    let mut flattened = Vec::new();
    let mut shape = Nested::default();
    flatten_scalars(value, 0, &mut shape, &mut flattened)?;
    if shape.ragged {
        return Err(to_py_err(place.ragged(&space.shape)));
    }
    let fit = fit(place, &shape.dims, space)?;
    let dtype = resolve_dtype(space.dtype);
    let mut bytes = Vec::with_capacity(flattened.len() * dtype_size(dtype));
    for item in flattened {
        pack_scalar_bytes(item.bind(value.py()), dtype, &mut bytes)?;
    }
    Ok(fit.arrange(bytes.into(), dtype_size(dtype)).into_owned())
}

fn decode_with_numpy<'py>(
    py: Python<'py>,
    bytes: &[u8],
    space: &SpaceSpec,
) -> PyResult<Bound<'py, PyAny>> {
    let numpy = py.import("numpy")?;
    let raw_array = numpy.call_method1("frombuffer", (bytes, dtype_name(space.dtype as i32)))?;

    let item_count: usize = raw_array.getattr("size")?.extract()?;
    let base_shape: Vec<i64> = space.shape.clone();
    let base_numel = if base_shape.is_empty() {
        1
    } else {
        base_shape.iter().product::<i64>() as usize
    };

    if item_count == base_numel {
        if base_shape.is_empty() {
            return raw_array.call_method0("item");
        }
        return raw_array.call_method1("reshape", (base_shape,));
    }

    if base_numel > 0 && item_count.is_multiple_of(base_numel) {
        let batch_size = item_count / base_numel;
        let mut batch_shape = vec![batch_size as i64];
        batch_shape.extend(base_shape);
        return raw_array.call_method1("reshape", (batch_shape,));
    }

    Ok(raw_array)
}

#[derive(Default)]
struct Nested {
    dims: Vec<usize>,
    scalars_at: Option<usize>,
    ragged: bool,
}

impl Nested {
    fn list(&mut self, depth: usize, len: usize) {
        match self.dims.get(depth) {
            Some(dim) => self.ragged |= *dim != len,
            None => {
                self.ragged |= self.scalars_at.is_some();
                self.dims.push(len);
            }
        }
    }

    fn scalar(&mut self, depth: usize) {
        self.ragged |= self.dims.len() != depth || self.scalars_at.is_some_and(|at| at != depth);
        self.scalars_at = Some(depth);
    }
}

fn flatten_scalars(
    value: &Bound<'_, PyAny>,
    depth: usize,
    shape: &mut Nested,
    out: &mut Vec<Py<PyAny>>,
) -> PyResult<()> {
    if value.cast::<PyDict>().is_ok() {
        return Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
            "array-like values cannot be dicts",
        ));
    }

    if value.cast::<PyString>().is_ok() || value.cast::<PyBytes>().is_ok() {
        shape.scalar(depth);
        out.push(value.clone().unbind());
        return Ok(());
    }

    if value.hasattr("tolist")? {
        let normalized = value.call_method0("tolist")?;
        return flatten_scalars(&normalized, depth, shape, out);
    }

    if let Ok(list) = value.cast::<PyList>() {
        shape.list(depth, list.len());
        for item in list.iter() {
            flatten_scalars(&item, depth + 1, shape, out)?;
        }
        return Ok(());
    }

    if let Ok(tuple) = value.cast::<PyTuple>() {
        shape.list(depth, tuple.len());
        for item in tuple.iter() {
            flatten_scalars(&item, depth + 1, shape, out)?;
        }
        return Ok(());
    }

    if value.hasattr("__iter__")?
        && let Ok(iter) = value.try_iter()
    {
        let items = iter.collect::<PyResult<Vec<_>>>()?;
        if !items.is_empty() {
            shape.list(depth, items.len());
            for item in &items {
                flatten_scalars(item, depth + 1, shape, out)?;
            }
            return Ok(());
        }
    }

    shape.scalar(depth);
    out.push(value.clone().unbind());
    Ok(())
}

fn pack_scalar_bytes(value: &Bound<'_, PyAny>, dtype: DType, out: &mut Vec<u8>) -> PyResult<()> {
    match dtype {
        DType::Bool => {
            let flag = if let Ok(flag) = value.extract::<bool>() {
                flag
            } else if let Ok(number) = value.extract::<i64>() {
                number != 0
            } else {
                value.extract::<f64>()? != 0.0
            };
            out.push(if flag { 1 } else { 0 });
        }
        DType::Uint8 => out.push(value.extract::<u8>()?),
        DType::Int8 => out.extend(value.extract::<i8>()?.to_le_bytes()),
        DType::Int16 => out.extend(value.extract::<i16>()?.to_le_bytes()),
        DType::Int32 => out.extend(value.extract::<i32>()?.to_le_bytes()),
        DType::Int64 => out.extend(value.extract::<i64>()?.to_le_bytes()),
        DType::Uint16 => out.extend(value.extract::<u16>()?.to_le_bytes()),
        DType::Uint32 => out.extend(value.extract::<u32>()?.to_le_bytes()),
        DType::Uint64 => out.extend(value.extract::<u64>()?.to_le_bytes()),
        DType::Float32 | DType::Unspecified => {
            out.extend((value.extract::<f64>()? as f32).to_le_bytes());
        }
        DType::Float64 => out.extend(value.extract::<f64>()?.to_le_bytes()),
        DType::Float16 => {
            out.extend(rlmesh_spaces::f64_to_f16_bits(value.extract::<f64>()?).to_le_bytes())
        }
    }
    Ok(())
}

fn decode_scalars(bytes: &[u8], dtype: DType) -> PyResult<Vec<Scalar>> {
    rlmesh_spaces::decode_scalars(bytes, normalize_dtype(dtype))
        .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))
}

fn normalize_dtype(dtype: DType) -> DType {
    match dtype {
        DType::Unspecified => DType::Float32,
        other => other,
    }
}

fn resolve_dtype<T>(dtype: T) -> DType
where
    T: Into<i32>,
{
    DType::try_from(dtype.into()).unwrap_or(DType::Float32)
}

fn dtype_size(dtype: DType) -> usize {
    match dtype {
        DType::Unspecified => 4,
        other => rlmesh_spaces::dtype_size(other),
    }
}

fn shape_to_usize(shape: &[i64]) -> PyResult<Vec<usize>> {
    shape
        .iter()
        .map(|dim| {
            usize::try_from(*dim).map_err(|_| {
                pyo3::exceptions::PyValueError::new_err(format!("negative shape dimension: {dim}"))
            })
        })
        .collect()
}

fn element_count(shape: &[usize]) -> usize {
    if shape.is_empty() {
        1
    } else {
        shape.iter().copied().product()
    }
}

fn scalar_from_native_tensor<'py>(
    value: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(tensor) = extract_tensor(value)? else {
        return Ok(None);
    };
    if tensor.inner.numel() != 1 {
        return Ok(None);
    }
    let bytes = tensor.inner.to_contiguous_bytes().into_owned();
    let dtype = tensor.inner.dtype();
    drop(tensor);
    match decode_scalars(&bytes, dtype)?.first() {
        Some(scalar) => Ok(Some(scalar_to_bound(value.py(), scalar)?)),
        None => Ok(None),
    }
}

fn scalar_to_bound<'py>(py: Python<'py>, scalar: &Scalar) -> PyResult<Bound<'py, PyAny>> {
    Ok(scalar_to_object(py, scalar)?.bind(py).clone())
}

fn scalar_to_object(py: Python<'_>, scalar: &Scalar) -> PyResult<Py<PyAny>> {
    match scalar {
        Scalar::Bool(flag) => Ok(PyBool::new(py, *flag).to_owned().into_any().unbind()),
        Scalar::Int(number) => Ok(number.into_pyobject(py)?.into_any().unbind()),
        Scalar::Float(number) => Ok(number.into_pyobject(py)?.into_any().unbind()),
    }
}

#[cfg(test)]
mod tests;
