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
            let rows: Option<Vec<Vec<Bound<'py, PyAny>>>> =
                items.iter().map(|item| action(item, spec)).collect();
            let either = parts > 1 && items.len() == parts && value.is_instance_of::<PyList>();
            let columns = match rows {
                Some(_) if either => {
                    return Err(PyValueError::new_err(format!(
                        "a list of {parts} items for a Tuple space with {parts} parts can mean \
                         {parts} actions or the parts; return a tuple of {parts} arrays, one for \
                         each part",
                    )));
                }
                Some(rows) if items.len() != parts => (0..parts)
                    .map(|part| {
                        let column = rows.iter().map(|row| &row[part]);
                        PyList::new(py, column).map(Bound::into_any)
                    })
                    .collect::<PyResult<Vec<_>>>()?,
                _ if items.len() == parts => items,
                _ => return Ok(value.clone()),
            };
            let columns = columns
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

/// The parts of `item`, if its nesting can be that of one action of `spec`.
fn action<'py>(item: &Bound<'py, PyAny>, spec: &TupleSpec) -> Option<Vec<Bound<'py, PyAny>>> {
    let parts = sequence(item).filter(|parts| parts.len() == spec.spaces.len())?;
    let nested = |(part, child): (&Bound<'py, PyAny>, &SpaceSpec)| match child.spec.as_ref() {
        Some(SpaceKind::Tuple(inner)) => action(part, inner).is_some(),
        _ => true,
    };
    parts.iter().zip(&spec.spaces).all(nested).then_some(parts)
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
