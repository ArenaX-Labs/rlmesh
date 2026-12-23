use std::collections::BTreeMap;

use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyInt, PyList, PyString, PyTuple};
use rlmesh_spaces::spaces::{SpaceKind, SpaceSpec};
use rlmesh_spaces::{Conformance, DType, Scalar, SpaceValue, Tensor, conform};

use rlmesh::binding::{Edge, Fit, Place, range};

use super::ValueBackend;
use super::normalization::normalize_space_value_input;
use crate::spaces::tensor::{
    extract_tensor, make_tensor, with_contiguous_bytes, wrap_native_tensor,
};
use crate::spaces::utils::{dtype_name, extract_dtype};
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
    value_at_edge(py, value, space, backend, None)
}

pub(crate) fn value_at_edge(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    space: &SpaceSpec,
    backend: ValueBackend,
    edge: Option<&Edge>,
) -> PyResult<SpaceValue> {
    let encoded = py_any_to_space_value_unchecked(py, value, space, backend, &Place::root(edge))?;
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
        Some(SpaceKind::Discrete(_)) => SpaceValue::Discrete(discrete(value, space, place)?),
        Some(SpaceKind::MultiBinary(_)) => {
            let numbers = integers(py, value, space, backend, place)?;
            SpaceValue::MultiBinary(
                rlmesh_spaces::spaces::multi_binary_bits(numbers)
                    .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))?,
            )
        }
        Some(SpaceKind::MultiDiscrete(_)) => {
            SpaceValue::MultiDiscrete(integers(py, value, space, backend, place)?)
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
            if dict.len() != values.len() {
                note_undeclared(dict, &spec.keys, place)?;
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

fn whole_number(value: &Bound<'_, PyAny>, place: &Place<'_>) -> PyResult<i128> {
    value.extract::<i128>().map_err(|err| {
        if err.is_instance_of::<pyo3::exceptions::PyOverflowError>(value.py()) {
            pyo3::exceptions::PyValueError::new_err(format!(
                "{value} does not fit an integer space"
            ))
        } else {
            no_number(value, "integers", place, err)
        }
    })
}

fn real_number(value: &Bound<'_, PyAny>, place: &Place<'_>) -> PyResult<f64> {
    value
        .extract::<f64>()
        .map_err(|err| no_number(value, "numbers", place, err))
}

fn no_number(value: &Bound<'_, PyAny>, held: &str, place: &Place<'_>, err: PyErr) -> PyErr {
    match value.get_type().name() {
        Ok(given) if err.is_instance_of::<pyo3::exceptions::PyTypeError>(value.py()) => {
            to_py_err(place.no_number(given, held))
        }
        _ => err,
    }
}

/// `err` of an action that a user passed to a step, said to be the action's.
pub(crate) fn action_misfit(py: Python<'_>, space: &SpaceSpec, err: PyErr) -> PyErr {
    let class = err.get_type(py);
    let plain = class.is(py.get_type::<pyo3::exceptions::PyValueError>())
        || class.is(py.get_type::<pyo3::exceptions::PyTypeError>());
    if !plain {
        return err;
    }
    let text = crate::types::py_err_text(&err);
    PyErr::from_type(class, format!("the action does not fit {space}: {text}"))
}

fn discrete(value: &Bound<'_, PyAny>, space: &SpaceSpec, place: &Place<'_>) -> PyResult<i64> {
    let tensor = extract_tensor(value)?;
    if let Some(tensor) = &tensor
        && (tensor.inner.dtype().is_integer() || tensor.inner.dtype() == DType::Bool)
    {
        let numbers = place.integers(&tensor.inner, &space.shape, space.dtype);
        return Ok(numbers.map_err(to_py_err)?[0]);
    }
    if let Some(tensor) = &tensor {
        fit(place, &shape_to_usize(tensor.inner.shape())?, space)?;
    }
    drop(tensor);
    let unwrapped = scalar_from_native_tensor(value)?;
    let normalized = normalize_space_value_input(unwrapped.as_ref().unwrap_or(value))?;
    if normalized.is_instance_of::<PyList>() || normalized.is_instance_of::<PyTuple>() {
        let mut shape = Nested::default();
        flatten_scalars(&normalized, 0, &mut shape, &mut Vec::new())?;
        shape.fit(place, space)?;
    }
    let number = if normalized.is_instance_of::<PyInt>() {
        whole_number(&normalized, place)?
    } else {
        let number = real_number(&normalized, place)?;
        if !number.is_finite() || number.fract() != 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Discrete value must be an integer, got {number}"
            )));
        }
        number as i128
    };
    place.integer(number, space.dtype).map_err(to_py_err)
}

fn integers(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    space: &SpaceSpec,
    backend: ValueBackend,
    place: &Place<'_>,
) -> PyResult<Vec<i64>> {
    let of = |tensor: &Tensor| {
        place
            .integers(tensor, &space.shape, space.dtype)
            .map_err(to_py_err)
    };
    if let Some(tensor) = extract_tensor(value)? {
        return of(&tensor.inner);
    }
    if backend.prefers_numpy(py)? {
        return of(&integer_tensor(py, value, place)?);
    }
    let mut flattened = Vec::new();
    let mut shape = Nested::default();
    flatten_scalars(value, 0, &mut shape, &mut flattened)?;
    let numbers = flattened
        .iter()
        .map(|item| {
            place
                .integer(whole_number(item.bind(py), place)?, space.dtype)
                .map_err(to_py_err)
        })
        .collect::<PyResult<_>>()?;
    shape.fit(place, space)?;
    Ok(numbers)
}

fn integer_tensor(py: Python<'_>, value: &Bound<'_, PyAny>, place: &Place<'_>) -> PyResult<Tensor> {
    let numpy = py.import("numpy")?;
    let source = as_numpy(&numpy, value)?;
    let declared = source.getattr("dtype")?;
    let array = match declared.getattr("kind")?.extract::<String>()?.as_str() {
        "b" | "i" | "u" => {
            let kwargs = PyDict::new(py);
            kwargs.set_item("order", "C")?;
            let native = (&source, declared.getattr("name")?);
            numpy.call_method("asarray", native, Some(&kwargs))?
        }
        "f" | "O" => numpy_array(py, &source, DType::Int64, place)?,
        _ => {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "a {declared} value is not an integer"
            )));
        }
    };
    let dtype = extract_dtype(&array.getattr("dtype")?)?;
    let shape: Vec<i64> = array.getattr("shape")?.extract()?;
    let bytes = match with_contiguous_bytes(&array, |_, bytes| bytes.to_vec()) {
        Some(bytes) => bytes,
        None => array.call_method0("tobytes")?.extract()?,
    };
    Tensor::from_vec(bytes, shape, dtype)
        .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))
}

pub(super) fn note_undeclared(
    dict: &Bound<'_, PyDict>,
    declared: &[String],
    place: &Place<'_>,
) -> PyResult<()> {
    for key in dict.keys() {
        let key = key.str()?;
        let key = key.to_str()?;
        if !declared.iter().any(|name| name == key) {
            place.undeclared(key);
        }
    }
    Ok(())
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
        let array = numpy_array(py, value, space.dtype, place)?;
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
        return numpy_bytes(&numpy_array(py, value, space.dtype, place)?, space, place);
    }
    encode_scalars(value, space, place)
}

pub(crate) fn decode_array_like_value_with_backend<'py>(
    py: Python<'py>,
    bytes: &[u8],
    space: &SpaceSpec,
    backend: ValueBackend,
) -> PyResult<Bound<'py, PyAny>> {
    let dtype = dtype_name(space.dtype as i32);
    if backend.prefers_numpy(py)? {
        return py
            .import("numpy")?
            .call_method1("frombuffer", (bytes, dtype))?
            .call_method1("reshape", (space.shape.clone(),));
    }
    make_tensor(py, bytes.to_vec(), shape_to_usize(&space.shape)?, dtype)
}

pub(crate) fn encode_i64_sequence_bytes(values: &[i64], dtype: DType) -> PyResult<Vec<u8>> {
    rlmesh_spaces::encode_i64_scalars(values, normalize_dtype(dtype))
        .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))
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

fn as_numpy<'py>(
    numpy: &Bound<'py, PyModule>,
    value: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    match numpy.getattr("asarray")?.call1((value,)) {
        Ok(source) => Ok(source),
        Err(original) => match to_host_arraylike(value)? {
            Some(host) => numpy.getattr("asarray")?.call1((&host,)),
            None => Err(original),
        },
    }
}

/// Refused when the cast would lose a value.
fn numpy_array<'py>(
    py: Python<'py>,
    value: &Bound<'py, PyAny>,
    dtype: DType,
    place: &Place<'_>,
) -> PyResult<Bound<'py, PyAny>> {
    let numpy = py.import("numpy")?;
    let dtype_name = dtype_name(dtype as i32);
    let source = as_numpy(&numpy, value)?;
    let kind = source
        .getattr("dtype")?
        .getattr("kind")?
        .extract::<String>()?;
    let first_but = |held: &Bound<'py, PyAny>| -> PyResult<Option<Bound<'py, PyAny>>> {
        if numpy.getattr("all")?.call1((held,))?.is_truthy()? {
            return Ok(None);
        }
        let others = held.call_method1("__eq__", (false,))?;
        let found = numpy.call_method1("extract", (others, &source))?;
        found.get_item(0).map(Some)
    };
    let integral = resolve_dtype(dtype).is_integer();
    // The cast would wrap a number out of range (300 -> 44 for uint8) and cut a fraction.
    if integral
        && matches!(kind.as_str(), "f" | "i" | "u" | "b" | "O")
        && !casts_exactly(&numpy, &source, &kind, dtype_name)?
    {
        if kind == "f" {
            let rint = numpy.getattr("rint")?.call1((&source,))?;
            let whole = source.call_method1("__eq__", (&rint,))?;
            let finite = numpy.getattr("isfinite")?.call1((&source,))?;
            if let Some(number) = first_but(&whole.call_method1("__and__", (finite,))?)? {
                return Err(to_py_err(place.fraction(number)));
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
        if let Some(number) = first_but(&in_range)? {
            return Err(to_py_err(place.beyond(number, dtype, range(dtype))));
        }
    }

    let array = numpy.getattr("asarray")?.call1((&source, dtype_name))?;
    if integral
        && kind == "O"
        && let Some(number) = first_but(&numpy.call_method1("equal", (&source, &array))?)?
    {
        return Err(to_py_err(place.fraction(number)));
    }
    Ok(array)
}

fn casts_exactly(
    numpy: &Bound<'_, PyModule>,
    source: &Bound<'_, PyAny>,
    kind: &str,
    dtype_name: &str,
) -> PyResult<bool> {
    if kind == "f" || kind == "O" {
        return Ok(false);
    }
    numpy
        .getattr("can_cast")?
        .call1((source.getattr("dtype")?, dtype_name, "safe"))?
        .is_truthy()
}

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
    let dtype = resolve_dtype(space.dtype);
    let mut bytes = Vec::with_capacity(flattened.len() * dtype_size(dtype));
    for item in flattened {
        pack_scalar_bytes(item.bind(value.py()), dtype, place, &mut bytes)?;
    }
    let fit = shape.fit(place, space)?;
    Ok(fit.arrange(bytes.into(), dtype_size(dtype)).into_owned())
}

#[derive(Default)]
struct Nested {
    dims: Vec<usize>,
    scalars_at: Option<usize>,
    ragged: bool,
}

impl Nested {
    fn fit(&self, place: &Place<'_>, space: &SpaceSpec) -> PyResult<Fit> {
        if self.ragged {
            return Err(to_py_err(place.ragged(&space.shape)));
        }
        fit(place, &self.dims, space)
    }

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

fn pack_scalar_bytes(
    value: &Bound<'_, PyAny>,
    dtype: DType,
    place: &Place<'_>,
    out: &mut Vec<u8>,
) -> PyResult<()> {
    match dtype {
        DType::Bool => {
            let flag = if let Ok(flag) = value.extract::<bool>() {
                flag
            } else if let Ok(number) = value.extract::<i64>() {
                number != 0
            } else {
                real_number(value, place)? != 0.0
            };
            out.push(if flag { 1 } else { 0 });
        }
        DType::Float32 | DType::Unspecified => {
            out.extend((real_number(value, place)? as f32).to_le_bytes());
        }
        DType::Float64 => out.extend(real_number(value, place)?.to_le_bytes()),
        DType::Float16 => {
            out.extend(rlmesh_spaces::f64_to_f16_bits(real_number(value, place)?).to_le_bytes())
        }
        _ => place
            .packed(whole_number(value, place)?, dtype, out)
            .map_err(to_py_err)?,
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
