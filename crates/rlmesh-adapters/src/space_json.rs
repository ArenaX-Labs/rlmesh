use rlmesh_spaces::scalar::{Scalar, decode_scalars, encode_scalars};
use rlmesh_spaces::spaces::{SpaceKind, SpaceSpec};
use rlmesh_spaces::{
    BoxBounds, BoxSpec, DType, DictSpec, DiscreteSpec, ElementwiseBounds, MultiBinarySpec,
    MultiDiscreteSpec, TextSpec, TupleSpec, TypedElementwiseBounds, TypedUniformBounds,
    UniformBounds,
};
use serde_json::{Map, Value, json};

/// A space that cannot be rendered (no spec at all, or typed Box bounds whose
/// bytes do not decode in the space's dtype), or JSON that is no space.
#[derive(Debug, thiserror::Error)]
pub enum SpaceJsonError {
    #[error("space spec is missing")]
    Missing,
    #[error("{0}")]
    Bounds(String),
    #[error("space json: {0}")]
    Json(String),
}

/// The canonical kind name (`"box"`, `"multi_discrete"`, ...).
pub fn space_kind_name(space: &SpaceSpec) -> &'static str {
    match space.spec.as_ref() {
        Some(SpaceKind::Box(_)) => "box",
        Some(SpaceKind::Discrete(_)) => "discrete",
        Some(SpaceKind::MultiBinary(_)) => "multi_binary",
        Some(SpaceKind::MultiDiscrete(_)) => "multi_discrete",
        Some(SpaceKind::Text(_)) => "text",
        Some(SpaceKind::Dict(_)) => "dict",
        Some(SpaceKind::Tuple(_)) => "tuple",
        None => "unknown",
    }
}

/// The dtype's display name; an unspecified dtype surfaces as `float32`.
pub fn space_dtype_name(dtype: DType) -> &'static str {
    match dtype {
        DType::Unspecified => "float32",
        dtype => dtype.name(),
    }
}

/// Render a space as `{"kind", "shape", "dtype", "details"}`, nested spaces
/// recursively in the same form.
pub fn space_spec_to_json(space: &SpaceSpec) -> Result<Value, SpaceJsonError> {
    Ok(json!({
        "kind": space_kind_name(space),
        "shape": space.shape,
        "dtype": space_dtype_name(space.dtype),
        "details": details(space)?,
    }))
}

/// The inverse of [`space_spec_to_json`], exact for every valid spec it
/// renders: integer bounds keep their dtype's bytes, float bounds their bits,
/// and a `null` bound is that edge's infinity. A composite's dtype is
/// unspecified. A Dict takes its key order from `details.keys` when present,
/// else from the object.
pub fn space_spec_from_json(value: &Value) -> Result<SpaceSpec, SpaceJsonError> {
    let field = |name: &str| value.get(name).ok_or_else(|| json_error(name));
    let kind = field("kind")?.as_str().ok_or_else(|| json_error("kind"))?;
    let shape = field("shape")?
        .as_array()
        .and_then(|dims| dims.iter().map(Value::as_i64).collect())
        .ok_or_else(|| json_error("shape"))?;
    let details = field("details")?;
    let detail = |name: &str| details.get(name).ok_or_else(|| json_error(name));
    let int = |name: &str| detail(name)?.as_i64().ok_or_else(|| json_error(name));
    let dtype = match kind {
        "dict" | "tuple" => DType::Unspecified,
        _ => field("dtype")?
            .as_str()
            .and_then(DType::from_name)
            .ok_or_else(|| json_error("dtype"))?,
    };
    let spec = match kind {
        "box" => SpaceKind::Box(BoxSpec {
            bounds: box_bounds(details, dtype)?,
        }),
        "discrete" => SpaceKind::Discrete(DiscreteSpec {
            n: int("n")?,
            start: int("start")?,
        }),
        "multi_binary" => SpaceKind::MultiBinary(MultiBinarySpec),
        "multi_discrete" => {
            let mut nvec = Vec::new();
            flat_ints(detail("nvec")?, &mut nvec).ok_or_else(|| json_error("nvec"))?;
            let mut start = Vec::new();
            if let Some(value) = details.get("start") {
                flat_ints(value, &mut start).ok_or_else(|| json_error("start"))?;
            }
            SpaceKind::MultiDiscrete(MultiDiscreteSpec { nvec, start })
        }
        "text" => SpaceKind::Text(TextSpec {
            min_length: int("min_length")?,
            max_length: int("max_length")?,
            charset: detail("charset")?
                .as_str()
                .ok_or_else(|| json_error("charset"))?
                .to_string(),
        }),
        "dict" => {
            let spaces = detail("spaces")?
                .as_object()
                .ok_or_else(|| json_error("spaces"))?;
            let keys: Vec<String> = match details.get("keys") {
                Some(keys) => keys
                    .as_array()
                    .and_then(|keys| keys.iter().map(|k| Some(k.as_str()?.to_string())).collect())
                    .ok_or_else(|| json_error("keys"))?,
                None => spaces.keys().cloned().collect(),
            };
            // Read twice at every level, a key would make a large space of a short text.
            let mut seen = std::collections::BTreeSet::new();
            if let Some(twice) = keys.iter().find(|key| !seen.insert(*key)) {
                return Err(SpaceJsonError::Json(format!(
                    "the key {twice:?} is listed twice"
                )));
            }
            let spaces = keys
                .iter()
                .map(|key| space_spec_from_json(spaces.get(key).ok_or_else(|| json_error(key))?))
                .collect::<Result<_, _>>()?;
            SpaceKind::Dict(DictSpec { keys, spaces })
        }
        "tuple" => SpaceKind::Tuple(TupleSpec {
            spaces: detail("spaces")?
                .as_array()
                .ok_or_else(|| json_error("spaces"))?
                .iter()
                .map(space_spec_from_json)
                .collect::<Result<_, _>>()?,
        }),
        other => return Err(SpaceJsonError::Json(format!("no space kind {other:?}"))),
    };
    Ok(SpaceSpec {
        shape,
        dtype,
        spec: Some(spec),
    })
}

fn json_error(field: &str) -> SpaceJsonError {
    SpaceJsonError::Json(format!("no valid {field}"))
}

fn flat_ints(value: &Value, out: &mut Vec<i64>) -> Option<()> {
    match value {
        Value::Array(items) => items.iter().try_for_each(|item| flat_ints(item, out)),
        other => {
            out.push(other.as_i64()?);
            Some(())
        }
    }
}

fn box_bounds(details: &Value, dtype: DType) -> Result<Option<BoxBounds>, SpaceJsonError> {
    let kind = match details.get("bounds_kind") {
        None | Some(Value::Null) => return Ok(None),
        Some(kind) => kind.as_str().ok_or_else(|| json_error("bounds_kind"))?,
    };
    let edges = |name: &str, unbounded: f64| -> Result<Vec<Scalar>, SpaceJsonError> {
        let value = details.get(name).ok_or_else(|| json_error(name))?;
        let items = match value {
            Value::Array(items) => items.as_slice(),
            one => std::slice::from_ref(one),
        };
        items
            .iter()
            .map(|item| scalar(item, unbounded))
            .collect::<Option<_>>()
            .ok_or_else(|| json_error(name))
    };
    let floats = |name: &str, unbounded: f64| -> Result<Vec<f64>, SpaceJsonError> {
        Ok(edges(name, unbounded)?
            .into_iter()
            .map(|s| match s {
                Scalar::Float(x) => x,
                other => other.as_i64() as f64,
            })
            .collect())
    };
    let uniform = |name: &str, unbounded: f64| -> Result<f64, SpaceJsonError> {
        match floats(name, unbounded)?.as_slice() {
            [x] => Ok(*x),
            _ => Err(json_error(name)),
        }
    };
    let typed = |name: &str, unbounded: f64| -> Result<Vec<u8>, SpaceJsonError> {
        encode_scalars(&edges(name, unbounded)?, dtype)
            .map_err(|err| SpaceJsonError::Bounds(err.to_string()))
    };
    let (low, high) = (f64::NEG_INFINITY, f64::INFINITY);
    Ok(Some(match kind {
        "unbounded" => BoxBounds::Unbounded(true),
        "uniform" => BoxBounds::Uniform(UniformBounds {
            low: uniform("low", low)?,
            high: uniform("high", high)?,
        }),
        "elementwise" => BoxBounds::Elementwise(ElementwiseBounds {
            low: floats("low", low)?,
            high: floats("high", high)?,
        }),
        "typed_uniform" => BoxBounds::TypedUniform(TypedUniformBounds {
            low: typed("low", low)?,
            high: typed("high", high)?,
        }),
        "typed_elementwise" => BoxBounds::TypedElementwise(TypedElementwiseBounds {
            low: typed("low", low)?,
            high: typed("high", high)?,
        }),
        other => return Err(SpaceJsonError::Json(format!("no bounds kind {other:?}"))),
    }))
}

fn scalar(value: &Value, unbounded: f64) -> Option<Scalar> {
    match value {
        Value::Null => Some(Scalar::Float(unbounded)),
        Value::Bool(b) => Some(Scalar::Bool(*b)),
        Value::Number(n) if !n.is_f64() => n
            .as_i64()
            .or_else(|| n.as_u64().map(|u| u as i64))
            .map(Scalar::Int),
        Value::Number(n) => n.as_f64().map(Scalar::Float),
        _ => None,
    }
}

fn details(space: &SpaceSpec) -> Result<Value, SpaceJsonError> {
    let mut details = Map::new();
    match space.spec.as_ref().ok_or(SpaceJsonError::Missing)? {
        SpaceKind::Box(spec) => box_details(&mut details, spec, space.dtype)?,
        SpaceKind::Discrete(spec) => {
            details.insert("n".into(), spec.n.into());
            details.insert("start".into(), spec.start.into());
        }
        SpaceKind::MultiBinary(_) => {
            if space.shape.len() == 1 {
                details.insert("size".into(), space.shape[0].into());
            } else {
                details.insert("dims".into(), space.shape.clone().into());
            }
        }
        SpaceKind::MultiDiscrete(spec) => {
            let shaped = |flat: &[i64]| {
                if space.shape.len() == 2 {
                    let cols = space.shape[1].max(0) as usize;
                    let rows: Vec<Vec<i64>> = if cols == 0 {
                        Vec::new()
                    } else {
                        flat.chunks(cols).map(<[i64]>::to_vec).collect()
                    };
                    json!(rows)
                } else {
                    json!(flat)
                }
            };
            details.insert("nvec".into(), shaped(&spec.nvec));
            if spec.has_start() {
                details.insert("start".into(), shaped(&spec.start));
            }
        }
        SpaceKind::Text(spec) => {
            details.insert("min_length".into(), spec.min_length.into());
            details.insert("max_length".into(), spec.max_length.into());
            details.insert("charset".into(), spec.charset.clone().into());
        }
        SpaceKind::Dict(spec) => {
            let mut spaces = Map::new();
            for (key, child) in spec.keys.iter().zip(&spec.spaces) {
                spaces.insert(key.clone(), space_spec_to_json(child)?);
            }
            details.insert("spaces".into(), Value::Object(spaces));
        }
        SpaceKind::Tuple(spec) => {
            let spaces = spec
                .spaces
                .iter()
                .map(space_spec_to_json)
                .collect::<Result<Vec<_>, _>>()?;
            details.insert("spaces".into(), Value::Array(spaces));
        }
    }
    Ok(Value::Object(details))
}

fn box_details(
    details: &mut Map<String, Value>,
    spec: &BoxSpec,
    dtype: DType,
) -> Result<(), SpaceJsonError> {
    let (kind, low, high) = match &spec.bounds {
        Some(BoxBounds::Unbounded(_)) => ("unbounded", None, None),
        Some(BoxBounds::Uniform(bounds)) => (
            "uniform",
            Some(Value::from(bounds.low)),
            Some(Value::from(bounds.high)),
        ),
        Some(BoxBounds::Elementwise(bounds)) => (
            "elementwise",
            Some(floats(&bounds.low)),
            Some(floats(&bounds.high)),
        ),
        Some(BoxBounds::TypedUniform(bounds)) => (
            "typed_uniform",
            Some(typed(&bounds.low, dtype)?),
            Some(typed(&bounds.high, dtype)?),
        ),
        Some(BoxBounds::TypedElementwise(bounds)) => (
            "typed_elementwise",
            Some(typed(&bounds.low, dtype)?),
            Some(typed(&bounds.high, dtype)?),
        ),
        None => {
            details.insert("bounds_kind".into(), Value::Null);
            return Ok(());
        }
    };
    details.insert("bounds_kind".into(), kind.into());
    if let (Some(low), Some(high)) = (low, high) {
        details.insert("low".into(), low);
        details.insert("high".into(), high);
    }
    Ok(())
}

fn floats(values: &[f64]) -> Value {
    Value::Array(values.iter().copied().map(Value::from).collect())
}

fn typed(bytes: &[u8], dtype: DType) -> Result<Value, SpaceJsonError> {
    let scalars =
        decode_scalars(bytes, dtype).map_err(|err| SpaceJsonError::Bounds(err.to_string()))?;
    Ok(Value::Array(
        scalars
            .into_iter()
            .map(|scalar| match scalar {
                Scalar::Bool(value) => Value::from(value),
                // `Uint64` decodes into a wrapped i64; reinterpret so values above i64::MAX stay positive.
                Scalar::Int(_) if dtype == DType::Uint64 => Value::from(scalar.as_u64()),
                Scalar::Int(value) => Value::from(value),
                Scalar::Float(value) => Value::from(value),
            })
            .collect(),
    ))
}

#[cfg(test)]
mod tests;
