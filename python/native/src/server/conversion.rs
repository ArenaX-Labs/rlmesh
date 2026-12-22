use image::ColorType;
use image::ImageEncoder;
use image::codecs::png::PngEncoder;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use rlmesh_spaces::spaces::SpaceSpec;
use rlmesh_spaces::{AutoresetMode, MetaMap};

use crate::spaces::{ValueBackend, py_any_to_meta_map, py_any_to_space_value_with_backend};

fn extract_optional_meta_attr(
    obj: &Bound<'_, PyAny>,
    attr_name: &str,
) -> PyResult<Option<MetaMap>> {
    if !obj.hasattr(attr_name)? {
        return Ok(None);
    }

    let value = obj.getattr(attr_name)?;
    if value.is_none() {
        return Ok(None);
    }

    Ok(Some(py_any_to_meta_map(&value)?))
}

/// The contract metadata key a Gymnasium env's `EnvSpec` travels under, as
/// `EnvSpec.to_json()` (a client strips it from the metadata it reports).
pub(super) const GYM_SPEC_KEY: &str = "rlmesh.gym.spec";

const SPEC_JSON: &std::ffi::CStr = cr#"
import dataclasses

def spec_json(env):
    spec = getattr(env, "spec", None)
    if spec is None or not hasattr(spec, "to_json"):
        return None
    try:
        return spec.to_json()
    except Exception:
        text = lambda v: v if isinstance(v, str) else None
        return dataclasses.replace(
            spec,
            entry_point=text(spec.entry_point),
            vector_entry_point=text(spec.vector_entry_point),
            kwargs={},
            additional_wrappers=(),
        ).to_json()
"#;

/// `obj.metadata` with its `EnvSpec` (if it has one) under [`GYM_SPEC_KEY`].
pub(super) fn extract_metadata(obj: &Bound<'_, PyAny>) -> PyResult<Option<MetaMap>> {
    let mut metadata = extract_optional_meta_attr(obj, "metadata")?;
    let py = obj.py();
    let globals = PyDict::new(py);
    py.run(SPEC_JSON, Some(&globals), None)?;
    let spec = globals
        .get_item("spec_json")?
        .map(|f| f.call1((obj,)))
        .transpose()
        .ok()
        .flatten()
        .and_then(|text| text.extract::<String>().ok());
    if let Some(spec) = spec {
        metadata
            .get_or_insert_with(MetaMap::new)
            .insert(GYM_SPEC_KEY.into(), rlmesh_spaces::MetaValue::String(spec));
    }
    Ok(metadata)
}

pub(super) fn extract_render_mode(obj: &Bound<'_, PyAny>) -> PyResult<String> {
    if !obj.hasattr("render_mode")? {
        return Ok(String::new());
    }

    let value = obj.getattr("render_mode")?;
    if value.is_none() {
        return Ok(String::new());
    }

    value.extract::<String>()
}

/// Derive the per-lane autoreset convention from the env's `metadata["autoreset_mode"]`: a
/// gymnasium `AutoresetMode` enum (`NextStep`/`SameStep`/`Disabled`) or that plain string.
pub(super) fn derive_autoreset_mode(obj: &Bound<'_, PyAny>) -> PyResult<AutoresetMode> {
    if !obj.hasattr("metadata")? {
        return Ok(AutoresetMode::Disabled);
    }
    let metadata = obj.getattr("metadata")?;
    if metadata.is_none() {
        return Ok(AutoresetMode::Disabled);
    }
    let mode_obj = match metadata.get_item("autoreset_mode") {
        Err(_) => return Ok(AutoresetMode::Disabled),
        Ok(value) if value.is_none() => {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "metadata[\"autoreset_mode\"] is present but None; set it to a gymnasium \
                 AutoresetMode enum or one of \"NextStep\"/\"SameStep\"/\"Disabled\", or omit the \
                 key entirely to default to DISABLED",
            ));
        }
        Ok(value) => value,
    };

    let non_string_err = || {
        PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "metadata[\"autoreset_mode\"] must be a gymnasium AutoresetMode enum or one of \
             \"NextStep\"/\"SameStep\"/\"Disabled\", got {mode_obj:?}"
        ))
    };
    let mode_str: String = if mode_obj.hasattr("value")? {
        mode_obj
            .getattr("value")?
            .extract()
            .map_err(|_| non_string_err())?
    } else {
        mode_obj.extract().map_err(|_| non_string_err())?
    };

    match mode_str.as_str() {
        "NextStep" => Ok(AutoresetMode::NextStep),
        "Disabled" => Ok(AutoresetMode::Disabled),
        "SameStep" => Ok(AutoresetMode::SameStep),
        other => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "unrecognized metadata[\"autoreset_mode\"] {other:?}; expected a gymnasium \
             AutoresetMode enum or one of \"NextStep\"/\"SameStep\"/\"Disabled\""
        ))),
    }
}

pub(super) type SingleStepResultParts<'py> =
    (Bound<'py, PyAny>, f64, bool, bool, Bound<'py, PyAny>);
pub(super) type VectorStepResultParts<'py> = (
    Bound<'py, PyAny>,
    Vec<f64>,
    Vec<bool>,
    Vec<bool>,
    Bound<'py, PyAny>,
);

pub(super) fn normalize_reset_result<'py>(
    py: Python<'py>,
    result: Bound<'py, PyAny>,
    observation_space: &SpaceSpec,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    if let Ok(tuple) = result.cast::<PyTuple>()
        && tuple.len() == 2
    {
        let info = tuple.get_item(1)?;
        if info.is_none() || info.cast::<PyDict>().is_ok() {
            let obs = tuple.get_item(0)?;
            // A Tuple space's observation may itself be a pair that ends in a dict.
            let fits_whole = || {
                let auto = ValueBackend::Auto;
                py_any_to_space_value_with_backend(py, &result, observation_space, auto).is_ok()
            };
            if !is_tuple_space(observation_space)
                || ((obs.is_instance_of::<PyTuple>() || obs.is_instance_of::<PyList>())
                    && !fits_whole())
            {
                return Ok((obs, info));
            }
        }
    }

    Ok((result, PyDict::new(py).into_any()))
}

pub(super) fn is_tuple_space(space: &SpaceSpec) -> bool {
    matches!(
        space.spec.as_ref(),
        Some(rlmesh_spaces::spaces::SpaceKind::Tuple(_))
    )
}

pub(super) fn normalize_single_step_result<'py>(
    result: Bound<'py, PyAny>,
) -> PyResult<SingleStepResultParts<'py>> {
    let tuple = result.cast::<PyTuple>()?;
    match tuple.len() {
        5 => Ok((
            tuple.get_item(0)?,
            tuple.get_item(1)?.extract::<f64>()?,
            tuple.get_item(2)?.extract::<bool>()?,
            tuple.get_item(3)?.extract::<bool>()?,
            tuple.get_item(4)?,
        )),
        4 => {
            let done = tuple.get_item(2)?.extract::<bool>()?;
            let info = tuple.get_item(3)?;
            let truncated = done && legacy_single_truncated(&info)?;
            Ok((
                tuple.get_item(0)?,
                tuple.get_item(1)?.extract::<f64>()?,
                done && !truncated,
                truncated,
                info,
            ))
        }
        len => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "env.step() must return 4 legacy Gym values or 5 Gymnasium values, got {len}"
        ))),
    }
}

pub(super) fn normalize_vector_step_result<'py>(
    result: Bound<'py, PyAny>,
    num_envs: usize,
) -> PyResult<VectorStepResultParts<'py>> {
    let tuple = result.cast::<PyTuple>()?;
    match tuple.len() {
        5 => Ok((
            tuple.get_item(0)?,
            tuple.get_item(1)?.extract::<Vec<f64>>()?,
            tuple.get_item(2)?.extract::<Vec<bool>>()?,
            tuple.get_item(3)?.extract::<Vec<bool>>()?,
            tuple.get_item(4)?,
        )),
        4 => {
            let done = tuple.get_item(2)?.extract::<Vec<bool>>()?;
            let info = tuple.get_item(3)?;
            let truncated = legacy_vector_truncated(&info, num_envs)?;
            let terminated = done
                .iter()
                .zip(truncated.iter())
                .map(|(done, truncated)| *done && !*truncated)
                .collect();
            Ok((
                tuple.get_item(0)?,
                tuple.get_item(1)?.extract::<Vec<f64>>()?,
                terminated,
                truncated,
                info,
            ))
        }
        len => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "env.step() must return 4 legacy Gym values or 5 Gymnasium values, got {len}"
        ))),
    }
}

pub(super) fn legacy_single_truncated(info: &Bound<'_, PyAny>) -> PyResult<bool> {
    if let Ok(dict) = info.cast::<PyDict>()
        && let Some(value) = dict.get_item("TimeLimit.truncated")?
    {
        return value.extract::<bool>();
    }
    Ok(false)
}

pub(super) fn legacy_vector_truncated(
    info: &Bound<'_, PyAny>,
    num_envs: usize,
) -> PyResult<Vec<bool>> {
    if let Ok(dict) = info.cast::<PyDict>()
        && let Some(value) = dict.get_item("TimeLimit.truncated")?
    {
        if let Ok(values) = value.extract::<Vec<bool>>() {
            return Ok(values);
        }
        if value.hasattr("tolist")? {
            return value.call_method0("tolist")?.extract::<Vec<bool>>();
        }
        if let Ok(value) = value.extract::<bool>() {
            return Ok(vec![value; num_envs]);
        }
    }
    Ok(vec![false; num_envs])
}

/// `lane`'s frame of what the `render()` of a vector env of `lanes` returned: its item of the
/// frames, one per lane, that Gymnasium's vector envs return. One frame of the whole vector is
/// lane 0's.
pub(super) fn lane_frame<'py>(
    rendered: &Bound<'py, PyAny>,
    lane: usize,
    lanes: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let listed = (rendered.is_instance_of::<PyTuple>() || rendered.is_instance_of::<PyList>())
        && rendered
            .try_iter()?
            .next()
            .transpose()?
            .is_none_or(|frame| frame.is_none() || frame.hasattr("shape").unwrap_or(false));
    let shape: Vec<usize> = if listed {
        Vec::new()
    } else {
        let numpy = rendered.py().import("numpy")?;
        numpy.call_method1("shape", (rendered,))?.extract()?
    };
    let per_lane = match shape[..] {
        _ if listed => true,
        [_, _, _, _] => true,
        [_, _, 3 | 4] => false,
        [first, _, _] => first == lanes,
        _ => false,
    };
    if per_lane {
        let frames = rendered.len()?;
        if lane >= frames {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "no frame for lane {lane}: the env rendered {frames}"
            )));
        }
        return rendered.get_item(lane);
    }
    if lane > 0 && matches!(shape.len(), 2 | 3) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "no frame for lane {lane}: this env renders one frame for all its lanes, which is lane \
             0's; have its render() return one frame per lane"
        )));
    }
    Ok(rendered.clone())
}

pub(super) fn encode_render_png(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
) -> PyResult<Option<Vec<u8>>> {
    if value.is_none() {
        return Ok(None);
    }

    let numpy = py.import("numpy")?;
    let mut array = if value.hasattr("tobytes")? && value.hasattr("shape")? {
        value.clone()
    } else {
        numpy.call_method1("array", (value,))?
    };

    array = array.call_method1("astype", ("uint8",))?;
    let shape = array.getattr("shape")?.extract::<Vec<usize>>()?;
    let bytes = array.call_method0("tobytes")?.extract::<Vec<u8>>()?;

    let (width, height, color_type, data) = match shape.as_slice() {
        [height, width, 3] => (*width as u32, *height as u32, ColorType::Rgb8, bytes),
        [height, width, 4] => (*width as u32, *height as u32, ColorType::Rgba8, bytes),
        [3, height, width] => (
            *width as u32,
            *height as u32,
            ColorType::Rgb8,
            chw_to_hwc(bytes, 3, *height, *width),
        ),
        [4, height, width] => (
            *width as u32,
            *height as u32,
            ColorType::Rgba8,
            chw_to_hwc(bytes, 4, *height, *width),
        ),
        [height, width] => (*width as u32, *height as u32, ColorType::L8, bytes),
        _ => {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "render() returned a {} of shape {shape:?}, which is no image",
                value.get_type().name()?
            )));
        }
    };

    let mut encoded = Vec::new();
    PngEncoder::new(&mut encoded)
        .write_image(&data, width, height, color_type.into())
        .map_err(|err| pyo3::exceptions::PyRuntimeError::new_err(err.to_string()))?;
    Ok(Some(encoded))
}

pub(super) fn chw_to_hwc(bytes: Vec<u8>, channels: usize, height: usize, width: usize) -> Vec<u8> {
    let plane = height * width;
    let mut out = Vec::with_capacity(bytes.len());
    for index in 0..plane {
        for channel in 0..channels {
            out.push(bytes[channel * plane + index]);
        }
    }
    out
}

#[cfg(test)]
mod tests;
