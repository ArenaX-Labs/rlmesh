use crate::types::if_there;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict};
use rlmesh_spaces::spaces::*;

pub fn make_text<'py>(
    py: Python<'py>,
    spaces: &Bound<'py, PyAny>,
    space: &SpaceSpec,
) -> PyResult<Bound<'py, PyAny>> {
    const PRINTABLE_ASCII: &str = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ \t\n\r\u{0b}\u{0c}";
    let text_spec = match &space.spec {
        Some(SpaceKind::Text(spec)) => spec,
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err("spec.text missing"));
        }
    };

    let kwargs = PyDict::new(py);
    kwargs.set_item("min_length", text_spec.min_length)?;
    kwargs.set_item("max_length", text_spec.max_length)?;
    kwargs.set_item(
        "charset",
        if text_spec.charset.is_empty() {
            PRINTABLE_ASCII
        } else {
            text_spec.charset.as_str()
        },
    )?;

    spaces.getattr("Text")?.call((), Some(&kwargs))
}

pub fn parse_text<'py>(space: &Bound<'py, PyAny>) -> PyResult<SpaceSpec> {
    let max_length = space.getattr("max_length")?.extract::<i64>()?;
    let min_length = match space.getattr("min_length") {
        Ok(value) => value.extract::<i64>().unwrap_or(1),
        Err(_) => 1,
    };
    let charset = rlmesh_text_charset(text_charset(space)?);

    let mut builder = TextBuilder::new(max_length).min_length(min_length);
    if let Some(charset) = charset {
        builder = builder.charset(charset);
    }
    builder
        .build()
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
}

fn text_charset(space: &Bound<'_, PyAny>) -> PyResult<String> {
    let read = |name| if_there(space.py(), space.getattr(name));
    let text = |value: &Bound<'_, PyAny>| value.extract::<String>().ok();
    if let Some(characters) = read("characters")?.as_ref().and_then(text) {
        return Ok(characters);
    }
    for (name, sort) in [("character_list", false), ("character_set", true)] {
        if let Some(value) = read(name)?
            && let Some(characters) = iterable_text_charset(&value, sort)?
        {
            return Ok(characters);
        }
    }
    let Some(value) = read("charset")?.filter(|value| !value.is_none()) else {
        return Ok(String::new());
    };
    match text(&value) {
        Some(characters) => Ok(characters),
        None => Ok(iterable_text_charset(&value, true)?.unwrap_or_default()),
    }
}

fn iterable_text_charset(value: &Bound<'_, PyAny>, sort: bool) -> PyResult<Option<String>> {
    let Ok(iter) = value.try_iter() else {
        return Ok(None);
    };
    let mut characters = iter
        .map(|item| item.and_then(|item| item.extract::<String>()))
        .collect::<PyResult<Vec<_>>>()?;
    if sort {
        characters.sort();
    }
    Ok(Some(characters.join("")))
}

fn rlmesh_text_charset(charset: String) -> Option<String> {
    if charset.is_empty() || is_gymnasium_default_text_charset(&charset) {
        None
    } else {
        Some(charset)
    }
}

fn is_gymnasium_default_text_charset(charset: &str) -> bool {
    const DEFAULT: &str = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    charset.chars().count() == DEFAULT.chars().count()
        && DEFAULT.chars().all(|character| charset.contains(character))
}
