use std::collections::BTreeMap;

use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
use rlmesh_spaces::spaces::{SpaceKind, SpaceSpec};
use rlmesh_spaces::{Conformance, SpaceValue, Tensor, conform};

use rlmesh::binding::{Edge, Place};

use super::ValueBackend;
use super::codec::{
    encode_i64_sequence_bytes, note_undeclared, py_any_to_space_value_unchecked,
    space_value_to_py_neutral, space_value_to_py_with_backend, tensor_from_shape,
    validate_received_value,
};
use super::normalization::normalize_space_value_input;
use crate::spaces::tensor::{extract_tensor, wrap_native_tensor};
use crate::spaces::utils::dtype_name;

pub(crate) fn batched_space_values_to_py_with_backend<'py>(
    py: Python<'py>,
    values: &[SpaceValue],
    space: &SpaceSpec,
    backend: ValueBackend,
) -> PyResult<Bound<'py, PyAny>> {
    for value in values {
        validate_received_value(space, value)?;
    }
    batched_space_values_to_py(py, values, space, &move |py, values, space| {
        batched_values_to_py(py, values, space, backend)
    })
}

type BatchLeafEncoder<'py> =
    dyn Fn(Python<'py>, &[SpaceValue], &SpaceSpec) -> PyResult<Bound<'py, PyAny>>;

fn batched_space_values_to_py<'py>(
    py: Python<'py>,
    values: &[SpaceValue],
    space: &SpaceSpec,
    leaf: &BatchLeafEncoder<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    match space.spec.as_ref() {
        Some(SpaceKind::Dict(spec)) => {
            let dict = PyDict::new(py);
            for (key, child_space) in spec.keys.iter().zip(spec.spaces.iter()) {
                let child_values = dict_column(values, key)?;
                dict.set_item(
                    key,
                    batched_space_values_to_py(py, &child_values, child_space, leaf)?,
                )?;
            }
            Ok(dict.into_any())
        }
        Some(SpaceKind::Tuple(spec)) => {
            let columns = tuple_columns(values, spec.spaces.len())?;
            let items = columns
                .iter()
                .zip(spec.spaces.iter())
                .map(|(child_values, child_space)| {
                    batched_space_values_to_py(py, child_values, child_space, leaf)
                        .map(|value| value.unbind())
                })
                .collect::<PyResult<Vec<_>>>()?;
            Ok(PyTuple::new(py, items)?.into_any())
        }
        _ => leaf(py, values, space),
    }
}

fn dict_column(values: &[SpaceValue], key: &str) -> PyResult<Vec<SpaceValue>> {
    values
        .iter()
        .map(|value| match value {
            SpaceValue::Dict(fields) => Ok(fields[key].clone()),
            _ => Err(batch_kind_err("Dict")),
        })
        .collect()
}

fn tuple_columns(values: &[SpaceValue], arity: usize) -> PyResult<Vec<Vec<SpaceValue>>> {
    let mut columns = vec![Vec::with_capacity(values.len()); arity];
    for value in values {
        let items = match value {
            SpaceValue::Tuple(items) => items,
            _ => return Err(batch_kind_err("Tuple")),
        };
        if items.len() != arity {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "tuple arity mismatch: expected {arity}, got {}",
                items.len()
            )));
        }
        for (column, item) in columns.iter_mut().zip(items.iter()) {
            column.push(item.clone());
        }
    }
    Ok(columns)
}

pub(crate) fn py_any_to_batched_space_values_with_backend(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    space: &SpaceSpec,
    num_envs: usize,
    backend: ValueBackend,
) -> PyResult<Vec<SpaceValue>> {
    values_at_edge(py, value, space, num_envs, backend, None)
}

pub(crate) fn values_at_edge(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    space: &SpaceSpec,
    num_envs: usize,
    backend: ValueBackend,
    edge: Option<&Edge>,
) -> PyResult<Vec<SpaceValue>> {
    let place = Place::root(edge);
    let values =
        py_any_to_batched_space_values_unchecked(py, value, space, num_envs, backend, &place)?;
    for value in &values {
        if let Conformance::Structural(err) = conform(space, value) {
            return Err(pyo3::exceptions::PyValueError::new_err(err.to_string()));
        }
    }
    Ok(values)
}

fn py_any_to_batched_space_values_unchecked(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    space: &SpaceSpec,
    num_envs: usize,
    backend: ValueBackend,
    place: &Place<'_>,
) -> PyResult<Vec<SpaceValue>> {
    if num_envs == 0 {
        return Ok(vec![]);
    }

    match space.spec.as_ref() {
        Some(SpaceKind::Dict(spec)) => {
            let normalized = normalize_space_value_input(value)?;
            let dict = normalized.cast::<PyDict>()?;
            if dict.len() != spec.keys.len() {
                note_undeclared(dict, &spec.keys, place)?;
            }
            let child_batches = spec
                .keys
                .iter()
                .zip(spec.spaces.iter())
                .map(|(key, child_space)| {
                    dict.get_item(key)?
                        .map(|child| {
                            py_any_to_batched_space_values_unchecked(
                                py,
                                &child,
                                child_space,
                                num_envs,
                                backend,
                                &place.key(key),
                            )
                        })
                        .transpose()
                })
                .collect::<PyResult<Vec<_>>>()?;

            let mut values = vec![BTreeMap::new(); num_envs];
            for ((key, _), batch) in spec.keys.iter().zip(spec.spaces.iter()).zip(child_batches) {
                let Some(batch) = batch else { continue };
                if batch.len() != num_envs {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "dict batch for key '{key}' expected {num_envs} values, got {}",
                        batch.len()
                    )));
                }
                for (index, child_value) in batch.into_iter().enumerate() {
                    values[index].insert(key.clone(), child_value);
                }
            }

            Ok(values.into_iter().map(SpaceValue::Dict).collect())
        }
        Some(SpaceKind::Tuple(spec)) => {
            let items = if let Ok(tuple) = value.cast::<PyTuple>() {
                tuple.iter().collect::<Vec<_>>()
            } else if let Ok(list) = value.cast::<PyList>() {
                list.iter().collect::<Vec<_>>()
            } else {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "Tuple space batched values must be a tuple or list",
                ));
            };
            if items.len() != spec.spaces.len() {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Tuple space expected {} items, got {}",
                    spec.spaces.len(),
                    items.len()
                )));
            }

            let child_batches = items
                .iter()
                .zip(spec.spaces.iter())
                .enumerate()
                .map(|(index, (item, child_space))| {
                    py_any_to_batched_space_values_unchecked(
                        py,
                        item,
                        child_space,
                        num_envs,
                        backend,
                        &place.item(index),
                    )
                })
                .collect::<PyResult<Vec<_>>>()?;

            let mut values = vec![Vec::with_capacity(spec.spaces.len()); num_envs];
            for batch in child_batches {
                if batch.len() != num_envs {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "tuple batch expected {num_envs} values, got {}",
                        batch.len()
                    )));
                }
                for (index, child_value) in batch.into_iter().enumerate() {
                    values[index].push(child_value);
                }
            }

            Ok(values.into_iter().map(SpaceValue::Tuple).collect())
        }
        _ => {
            let items = match array_lanes(py, value, space, num_envs, backend)? {
                Some(lanes) => lanes,
                None => batched_items(value, num_envs)?,
            };
            items
                .iter()
                .map(|item| py_any_to_space_value_unchecked(py, item, space, backend, place))
                .collect()
        }
    }
}

/// The lanes of a numeric ndarray batch of a Box space, each a view of it: no element
/// becomes a Python object on the way. Only for an exact `numpy.ndarray`: a subclass (a
/// masked array) says what its elements are through its own `tolist`.
fn array_lanes<'py>(
    py: Python<'py>,
    value: &Bound<'py, PyAny>,
    space: &SpaceSpec,
    num_envs: usize,
    backend: ValueBackend,
) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
    if !matches!(space.spec.as_ref(), Some(SpaceKind::Box(_))) || !backend.prefers_numpy(py)? {
        return Ok(None);
    }
    if !value
        .get_type()
        .is(&py.import("numpy")?.getattr("ndarray")?)
    {
        return Ok(None);
    }
    let kind = value
        .getattr("dtype")?
        .getattr("kind")?
        .extract::<String>()?;
    if value.getattr("ndim")?.extract::<usize>()? < 2
        || !matches!(kind.as_str(), "b" | "i" | "u" | "f")
    {
        return Ok(None);
    }
    let lanes = value.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    if lanes.len() != num_envs {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "expected {num_envs} batched values, got {}",
            lanes.len()
        )));
    }
    Ok(Some(lanes))
}

/// Neutral-backend batched decode: native tensors stay zero-copy where the
/// backend can hand them over directly.
pub(crate) fn batched_space_values_to_py_neutral<'py>(
    py: Python<'py>,
    values: &[SpaceValue],
    space: &SpaceSpec,
) -> PyResult<Bound<'py, PyAny>> {
    for value in values {
        validate_received_value(space, value)?;
    }
    batched_space_values_to_py(py, values, space, &batched_leaf_neutral)
}

fn batched_leaf_neutral<'py>(
    py: Python<'py>,
    values: &[SpaceValue],
    space: &SpaceSpec,
) -> PyResult<Bound<'py, PyAny>> {
    match space.spec.as_ref() {
        Some(SpaceKind::Box(_)) if !values.is_empty() => {
            let lanes = values
                .iter()
                .map(|value| match value {
                    SpaceValue::Box(tensor) => Ok(tensor.clone()),
                    _ => Err(batch_kind_err("Box")),
                })
                .collect::<PyResult<Vec<_>>>()?;
            let stacked = Tensor::stack(&lanes)
                .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))?;
            wrap_native_tensor(py, stacked)
        }
        Some(SpaceKind::Box(_)) => batch_array_bytes(py, values, space, |value| match value {
            SpaceValue::Box(value) => Ok(value.to_contiguous_bytes().into_owned()),
            _ => Err(batch_kind_err("Box")),
        }),
        Some(SpaceKind::Discrete(_)) => {
            let items = values
                .iter()
                .map(|value| match value {
                    SpaceValue::Discrete(value) => Ok(value.into_pyobject(py)?.into_any().unbind()),
                    _ => Err(batch_kind_err("Discrete")),
                })
                .collect::<PyResult<Vec<_>>>()?;
            Ok(PyList::new(py, items)?.into_any())
        }
        Some(SpaceKind::MultiBinary(_)) => {
            batch_array_bytes(py, values, space, |value| match value {
                SpaceValue::MultiBinary(bits) => {
                    Ok(bits.iter().map(|bit| u8::from(*bit)).collect())
                }
                _ => Err(batch_kind_err("MultiBinary")),
            })
        }
        Some(SpaceKind::MultiDiscrete(_)) => {
            batch_array_bytes(py, values, space, |value| match value {
                SpaceValue::MultiDiscrete(items) => encode_i64_sequence_bytes(items, space.dtype),
                _ => Err(batch_kind_err("MultiDiscrete")),
            })
        }
        _ => {
            let items = values
                .iter()
                .map(|value| {
                    space_value_to_py_neutral(py, value, space).map(|value| value.unbind())
                })
                .collect::<PyResult<Vec<_>>>()?;
            Ok(PyList::new(py, items)?.into_any())
        }
    }
}

fn batch_array_bytes<'py>(
    py: Python<'py>,
    values: &[SpaceValue],
    space: &SpaceSpec,
    lane_bytes: impl Fn(&SpaceValue) -> PyResult<Vec<u8>>,
) -> PyResult<Bound<'py, PyAny>> {
    let mut bytes = Vec::new();
    for value in values {
        bytes.extend(lane_bytes(value)?);
    }
    let mut shape = vec![values.len()];
    shape.extend(space.shape.iter().map(|dim| *dim as usize));
    tensor_from_shape(py, bytes, shape, dtype_name(space.dtype))
}

fn batch_kind_err(space: &str) -> PyErr {
    pyo3::exceptions::PyTypeError::new_err(format!("batched value kind mismatch for {space} space"))
}

fn batched_values_to_py<'py>(
    py: Python<'py>,
    values: &[SpaceValue],
    child_space: &SpaceSpec,
    backend: ValueBackend,
) -> PyResult<Bound<'py, PyAny>> {
    let items = values
        .iter()
        .map(|value| {
            space_value_to_py_with_backend(py, value, child_space, backend)
                .map(|value| value.unbind())
        })
        .collect::<PyResult<Vec<_>>>()?;

    match child_space.spec.as_ref() {
        Some(SpaceKind::Box(_))
        | Some(SpaceKind::Discrete(_))
        | Some(SpaceKind::MultiBinary(_))
        | Some(SpaceKind::MultiDiscrete(_)) => {
            let items = PyList::new(py, items)?;
            if backend.prefers_numpy(py)? {
                let numpy = py.import("numpy")?;
                let dtype = dtype_name(child_space.dtype);
                return numpy.getattr("array")?.call1((items, dtype));
            }
            Ok(items.into_any())
        }
        _ => Ok(PyList::new(py, items)?.into_any()),
    }
}

fn batched_items<'py>(
    value: &Bound<'py, PyAny>,
    num_envs: usize,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    if let Some(tensor) = extract_tensor(value)? {
        let lanes = tensor.inner.unstack().map_err(|err| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "cannot split a batched tensor action into per-lane values: {err}"
            ))
        })?;
        if lanes.len() != num_envs {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "expected {num_envs} batched values, got {}",
                lanes.len()
            )));
        }
        let py = value.py();
        return lanes
            .into_iter()
            .map(|lane| wrap_native_tensor(py, lane))
            .collect();
    }

    let normalized = normalize_space_value_input(value)?;
    if normalized.is_instance_of::<PyString>()
        || normalized.is_instance_of::<PyBytes>()
        || normalized.is_instance_of::<PyDict>()
    {
        return Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "expected {num_envs} batched values, got a {}",
            normalized.get_type().name()?
        )));
    }
    if normalized.is_instance_of::<PyInt>() || normalized.is_instance_of::<PyFloat>() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "expected {num_envs} batched values, got one number"
        )));
    }
    let items = normalized.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    if items.len() != num_envs {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "expected {num_envs} batched values, got {}",
            items.len()
        )));
    }
    Ok(items)
}

#[cfg(test)]
mod tests {
    use super::{
        batched_space_values_to_py_neutral, batched_space_values_to_py_with_backend,
        py_any_to_batched_space_values_with_backend,
    };
    use crate::spaces::ValueBackend;
    use crate::spaces::tensor::{extract_tensor, wrap_native_tensor};
    use pyo3::Python;
    use rlmesh_spaces::spaces::BoxSpaceBuilder;
    use rlmesh_spaces::{DType, SpaceValue, Tensor};

    #[test]
    fn native_tensor_action_splits_into_lanes() {
        Python::attach(|py| {
            let space = BoxSpaceBuilder::scalar(0.0, 255.0, vec![2])
                .dtype(DType::Uint8)
                .build()
                .unwrap();
            let stacked = wrap_native_tensor(
                py,
                Tensor::from_slice(&[1u8, 2, 3, 4], &[2, 2], DType::Uint8).unwrap(),
            )
            .unwrap();

            let lanes = py_any_to_batched_space_values_with_backend(
                py,
                &stacked,
                &space,
                2,
                ValueBackend::Native,
            )
            .unwrap();
            assert_eq!(
                lanes,
                vec![
                    SpaceValue::Box(Tensor::from_slice(&[1u8, 2], &[2], DType::Uint8).unwrap()),
                    SpaceValue::Box(Tensor::from_slice(&[3u8, 4], &[2], DType::Uint8).unwrap()),
                ]
            );

            assert!(
                py_any_to_batched_space_values_with_backend(
                    py,
                    &stacked,
                    &space,
                    3,
                    ValueBackend::Native,
                )
                .is_err()
            );
        });
    }

    #[test]
    fn received_box_lanes_stack_into_one_tensor() {
        Python::attach(|py| {
            let space = BoxSpaceBuilder::scalar(0.0, 255.0, vec![2])
                .dtype(DType::Uint8)
                .build()
                .unwrap();
            let lane = |bytes: &[u8]| {
                SpaceValue::Box(Tensor::from_slice(bytes, &[2], DType::Uint8).unwrap())
            };
            for (lanes, shape, bytes) in [
                (
                    vec![lane(&[1, 2]), lane(&[3, 4])],
                    vec![2, 2],
                    vec![1u8, 2, 3, 4],
                ),
                (vec![], vec![0, 2], vec![]),
            ] {
                let batch = batched_space_values_to_py_neutral(py, &lanes, &space).unwrap();
                let tensor = extract_tensor(&batch).unwrap().unwrap();
                assert_eq!(tensor.inner.shape(), shape.as_slice());
                assert_eq!(tensor.inner.dtype(), DType::Uint8);
                assert_eq!(
                    tensor.inner.to_contiguous_bytes().as_ref(),
                    bytes.as_slice()
                );
            }
        });
    }

    #[test]
    fn batched_box_decode_propagates_inhomogeneous_shape_error() {
        Python::attach(|py| {
            if py.import("numpy").is_err() {
                return;
            }
            let space = BoxSpaceBuilder::scalar(-10.0, 10.0, vec![2])
                .dtype(DType::Float32)
                .build()
                .unwrap();

            let values = vec![
                SpaceValue::Box(Tensor::from_slice(&[0u8; 8], &[2], DType::Float32).unwrap()),
                SpaceValue::Box(Tensor::from_slice(&[0u8; 12], &[3], DType::Float32).unwrap()),
            ];

            let result =
                batched_space_values_to_py_with_backend(py, &values, &space, ValueBackend::Auto);
            assert!(result.is_err(), "expected np.array stacking to error");
        });
    }
}
