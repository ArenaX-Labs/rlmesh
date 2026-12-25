use crate::types::if_there;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use rlmesh_spaces::TupleSpec;
use rlmesh_spaces::spaces::{SpaceKind, SpaceSpec};

/// A model's list of one action for each lane or step, as the batched value that the codec reads.
/// For a Tuple space a tuple is the parts. Only for a model's answer: an env's list of tuples is read
/// by columns, as Gymnasium's vector envs do.
pub(super) fn by_parts<'py>(
    value: &Bound<'py, PyAny>,
    space: &SpaceSpec,
) -> PyResult<Bound<'py, PyAny>> {
    let py = value.py();
    match space.spec.as_ref() {
        Some(SpaceKind::Dict(spec)) => {
            if let Ok(rows) = value.cast::<PyList>() {
                return by_rows(py, rows.iter().collect(), space);
            }
            let Ok(given) = value.cast::<PyDict>() else {
                return Ok(value.clone());
            };
            if !spec.spaces.iter().any(nests) {
                return Ok(value.clone());
            }
            let out = given.copy()?;
            for (key, child) in spec.keys.iter().zip(&spec.spaces) {
                if let Some(item) = given.get_item(key)? {
                    out.set_item(key, by_parts(&item, child)?)?;
                }
            }
            Ok(out.into_any())
        }
        Some(SpaceKind::Tuple(spec)) => {
            if let Ok(rows) = value.cast::<PyList>()
                && rows.iter().all(|row| is_action(&row, spec))
            {
                return by_rows(py, rows.iter().collect(), space);
            }
            let parts = spec.spaces.len();
            let given = match value.cast::<PyTuple>() {
                Ok(given) if given.len() == parts => given,
                Err(_) if !value.is_instance_of::<PyList>() => return Ok(value.clone()),
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "for a Tuple space of {parts} parts return a tuple of the parts, each \
                         batched, or a list of one tuple for each lane or step, as list(actions) \
                         is; got a {} of {} items that is neither",
                        value.get_type().name()?,
                        value.len()?
                    )));
                }
            };
            let columns = given
                .iter()
                .zip(&spec.spaces)
                .map(|(column, child)| by_parts(&column, child))
                .collect::<PyResult<Vec<_>>>()?;
            Ok(PyTuple::new(py, columns)?.into_any())
        }
        _ => Ok(value.clone()),
    }
}

/// How many actions a chunk holds.
pub(super) fn chunk_len(value: &Bound<'_, PyAny>, space: &SpaceSpec) -> PyResult<Option<usize>> {
    let shape = value.getattr("shape");
    let first = shape.and_then(|shape| shape.get_item(0)?.extract::<usize>());
    if let Some(len) = if_there(value.py(), first)? {
        return Ok(Some(len));
    }
    match space.spec.as_ref() {
        Some(SpaceKind::Tuple(spec)) => {
            let items = sequence(value).filter(|items| items.len() == spec.spaces.len());
            let items = items.unwrap_or_default();
            match (items.first(), spec.spaces.first()) {
                (Some(item), Some(child)) => chunk_len(item, child),
                _ => Ok(None),
            }
        }
        Some(SpaceKind::Dict(spec)) => {
            let Ok(given) = value.cast::<PyDict>() else {
                return Ok(None);
            };
            for (key, child) in spec.keys.iter().zip(&spec.spaces) {
                if let Some(item) = given.get_item(key)?
                    && let Some(len) = chunk_len(&item, child)?
                {
                    return Ok(Some(len));
                }
            }
            Ok(None)
        }
        _ => Ok(sequence(value).map(|items| items.len())),
    }
}

/// The actions in `rows` as one batched value.
fn by_rows<'py>(
    py: Python<'py>,
    rows: Vec<Bound<'py, PyAny>>,
    space: &SpaceSpec,
) -> PyResult<Bound<'py, PyAny>> {
    match space.spec.as_ref() {
        Some(SpaceKind::Tuple(spec)) => {
            let parts = spec.spaces.len();
            if let Some(row) = rows.iter().find(|row| row.len().ok() != Some(parts)) {
                return Err(PyValueError::new_err(match row.len() {
                    Ok(given) => format!("Tuple space expected {parts} items, got {given}"),
                    Err(_) => "Tuple space values must be a tuple or list".to_owned(),
                }));
            }
            let column = |(part, child)| {
                let column = rows.iter().map(|row| row.get_item(part));
                by_rows(py, column.collect::<PyResult<_>>()?, child)
            };
            let columns = spec.spaces.iter().enumerate().map(column);
            Ok(PyTuple::new(py, columns.collect::<PyResult<Vec<_>>>()?)?.into_any())
        }
        Some(SpaceKind::Dict(spec)) => {
            let out = PyDict::new(py);
            for row in &rows {
                // Every key, so that the codec names one that the space does not declare.
                out.update(row.cast::<PyDict>()?.as_mapping())?;
            }
            for (key, child) in spec.keys.iter().zip(&spec.spaces) {
                if out.contains(key)? {
                    let column = rows.iter().map(|row| row.get_item(key));
                    out.set_item(key, by_rows(py, column.collect::<PyResult<_>>()?, child)?)?;
                }
            }
            Ok(out.into_any())
        }
        _ => Ok(PyList::new(py, rows)?.into_any()),
    }
}

/// Whether the nesting of `item` is that of one action of `spec`.
fn is_action(item: &Bound<'_, PyAny>, spec: &TupleSpec) -> bool {
    item.is_instance_of::<PyTuple>() && has_parts(item, spec)
}

fn has_parts(item: &Bound<'_, PyAny>, spec: &TupleSpec) -> bool {
    sequence(item).is_some_and(|parts| {
        parts.len() == spec.spaces.len()
            && parts
                .iter()
                .zip(&spec.spaces)
                .all(|(part, child)| match child.spec.as_ref() {
                    Some(SpaceKind::Tuple(inner)) => has_parts(part, inner),
                    _ => true,
                })
    })
}

fn nests(space: &SpaceSpec) -> bool {
    matches!(
        space.spec.as_ref(),
        Some(SpaceKind::Tuple(_) | SpaceKind::Dict(_))
    )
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
