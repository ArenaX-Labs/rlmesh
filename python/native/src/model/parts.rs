use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use rlmesh_spaces::TupleSpec;
use rlmesh_spaces::spaces::{SpaceKind, SpaceSpec};

/// A model's list of one tuple for each lane or action, as the tuple of columns that the codec
/// reads for a Tuple space. Only for a model's answer: an env's list of tuples is read by columns,
/// as Gymnasium's vector envs do.
pub(super) fn by_parts<'py>(
    value: &Bound<'py, PyAny>,
    space: &SpaceSpec,
) -> PyResult<Bound<'py, PyAny>> {
    let py = value.py();
    match space.spec.as_ref() {
        Some(SpaceKind::Dict(spec)) if spec.spaces.iter().any(holds_tuple) => {
            let Ok(given) = value.cast::<PyDict>() else {
                return Ok(value.clone());
            };
            let out = given.copy()?;
            for (key, child) in spec.keys.iter().zip(&spec.spaces) {
                if let Some(item) = given.get_item(key)? {
                    out.set_item(key, by_parts(&item, child)?)?;
                }
            }
            Ok(out.into_any())
        }
        Some(SpaceKind::Tuple(spec)) => {
            let Some(items) = sequence(value) else {
                return Ok(value.clone());
            };
            let parts = spec.spaces.len();
            let rows = items.iter().all(|item| is_action(item, spec));
            if rows && items.len() != parts {
                return by_rows(py, items, space);
            }
            if rows && parts > 1 && value.is_instance_of::<PyList>() {
                return Err(PyValueError::new_err(format!(
                    "a list of {parts} items for a Tuple space with {parts} parts can mean \
                     {parts} actions or the parts; return a tuple of {parts} arrays, one for \
                     each part",
                )));
            }
            if items.len() != parts {
                return Ok(value.clone());
            }
            let columns = items
                .iter()
                .zip(&spec.spaces)
                .map(|(column, child)| by_parts(column, child))
                .collect::<PyResult<Vec<_>>>()?;
            Ok(PyTuple::new(py, columns)?.into_any())
        }
        _ => Ok(value.clone()),
    }
}

/// How many actions a chunk holds.
pub(super) fn chunk_len(value: &Bound<'_, PyAny>, space: &SpaceSpec) -> Option<usize> {
    if let Ok(shape) = value.getattr("shape")
        && let Ok(first) = shape.get_item(0)
        && let Ok(len) = first.extract::<usize>()
    {
        return Some(len);
    }
    match space.spec.as_ref() {
        Some(SpaceKind::Tuple(spec)) => {
            let items = sequence(value).filter(|items| items.len() == spec.spaces.len())?;
            chunk_len(items.first()?, spec.spaces.first()?)
        }
        Some(SpaceKind::Dict(spec)) => {
            let given = value.cast::<PyDict>().ok()?;
            spec.keys
                .iter()
                .zip(&spec.spaces)
                .find_map(|(key, child)| chunk_len(&given.get_item(key).ok()??, child))
        }
        _ => sequence(value).map(|items| items.len()),
    }
}

/// The actions in `rows` as one batched value.
fn by_rows<'py>(
    py: Python<'py>,
    rows: Vec<Bound<'py, PyAny>>,
    space: &SpaceSpec,
) -> PyResult<Bound<'py, PyAny>> {
    let Some(SpaceKind::Tuple(spec)) = space.spec.as_ref() else {
        return Ok(PyList::new(py, rows)?.into_any());
    };
    let columns = spec
        .spaces
        .iter()
        .enumerate()
        .map(|(part, child)| {
            let column = rows.iter().map(|row| row.get_item(part));
            by_rows(py, column.collect::<PyResult<_>>()?, child)
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PyTuple::new(py, columns)?.into_any())
}

/// Whether the nesting of `item` can be that of one action of `spec`.
fn is_action(item: &Bound<'_, PyAny>, spec: &TupleSpec) -> bool {
    sequence(item).is_some_and(|parts| {
        parts.len() == spec.spaces.len()
            && parts
                .iter()
                .zip(&spec.spaces)
                .all(|(part, child)| match child.spec.as_ref() {
                    Some(SpaceKind::Tuple(inner)) => is_action(part, inner),
                    _ => true,
                })
    })
}

fn holds_tuple(space: &SpaceSpec) -> bool {
    match space.spec.as_ref() {
        Some(SpaceKind::Tuple(_)) => true,
        Some(SpaceKind::Dict(spec)) => spec.spaces.iter().any(holds_tuple),
        _ => false,
    }
}

fn sequence<'py>(value: &Bound<'py, PyAny>) -> Option<Vec<Bound<'py, PyAny>>> {
    if let Ok(items) = value.cast::<PyTuple>() {
        return Some(items.iter().collect());
    }
    value
        .cast::<PyList>()
        .ok()
        .map(|items| items.iter().collect())
}
