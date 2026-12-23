use rlmesh_spaces::scalar::{
    Scalar, check_int_in_dtype_range, check_uint_in_dtype_range, decode_scalars, encode_scalars,
};
use rlmesh_spaces::spaces::{BoundSide, SpaceKind, SpaceSpec, bound_scalar};
use rlmesh_spaces::{
    BoxBounds, BoxSpec, DType, DictSpec, DiscreteSpec, MultiBinarySpec, MultiDiscreteSpec,
    TextSpec, TupleSpec,
};
use serde_json::{Map, Number, Value, json};

#[derive(Debug, thiserror::Error)]
pub enum SpaceJsonError {
    #[error("space spec is missing")]
    Missing,
    #[error("{0}")]
    Bounds(String),
    #[error("space json: {0}")]
    Json(String),
}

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

pub fn space_dtype_name(dtype: DType) -> &'static str {
    match dtype {
        DType::Unspecified => "float32",
        dtype => dtype.name(),
    }
}

pub fn space_spec_to_json(space: &SpaceSpec) -> Result<Value, SpaceJsonError> {
    Ok(json!({
        "kind": space_kind_name(space),
        "shape": space.shape,
        "dtype": space_dtype_name(space.dtype),
        "details": details(space)?,
    }))
}

/// Exact for every valid space: integer bounds keep their dtype's bytes, float bounds their bits,
/// and `null` is that edge's infinity. A Dict's order comes from `details.keys` when it is there.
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

/// Images of 0.1 and of the 0.2 pre-releases say `typed_uniform` and `typed_elementwise`.
fn box_bounds(details: &Value, dtype: DType) -> Result<Option<BoxBounds>, SpaceJsonError> {
    let kind = match details.get("bounds_kind") {
        None | Some(Value::Null) => return Ok(None),
        Some(kind) => kind.as_str().ok_or_else(|| json_error("bounds_kind"))?,
    };
    let edge = |name: &str, side: BoundSide| -> Result<Vec<u8>, SpaceJsonError> {
        let value = details.get(name).ok_or_else(|| json_error(name))?;
        let items = match value {
            Value::Array(items) => items.as_slice(),
            one => std::slice::from_ref(one),
        };
        if kind.ends_with("uniform") && items.len() != 1 {
            return Err(json_error(name));
        }
        let scalars = items
            .iter()
            .map(|item| bound(item, name, side, dtype))
            .collect::<Result<Vec<_>, _>>()?;
        encode_scalars(&scalars, dtype).map_err(|err| SpaceJsonError::Bounds(err.to_string()))
    };
    let edges = || -> Result<_, SpaceJsonError> {
        Ok((edge("low", BoundSide::Low)?, edge("high", BoundSide::High)?))
    };
    Ok(Some(match kind {
        "unbounded" => BoxBounds::Unbounded,
        "uniform" | "typed_uniform" => {
            let (low, high) = edges()?;
            BoxBounds::Uniform { low, high }
        }
        "elementwise" | "typed_elementwise" => {
            let (low, high) = edges()?;
            BoxBounds::Elementwise { low, high }
        }
        other => return Err(SpaceJsonError::Json(format!("no bounds kind {other:?}"))),
    }))
}

fn bound(
    value: &Value,
    name: &str,
    side: BoundSide,
    dtype: DType,
) -> Result<Scalar, SpaceJsonError> {
    let float = match value {
        Value::Null => match side {
            BoundSide::Low => f64::NEG_INFINITY,
            BoundSide::High => f64::INFINITY,
        },
        Value::Bool(value) => f64::from(u8::from(*value)),
        // A 64-bit integer may have no `f64`.
        Value::Number(n) if dtype.is_integer() && fits(n, dtype) => {
            let whole = n.as_i64().or_else(|| n.as_u64().map(|value| value as i64));
            return whole.map(Scalar::Int).ok_or_else(|| json_error(name));
        }
        Value::Number(n) => n.as_f64().ok_or_else(|| json_error(name))?,
        _ => return Err(json_error(name)),
    };
    bound_scalar(float, side, dtype).map_err(|err| SpaceJsonError::Bounds(err.to_string()))
}

fn fits(number: &Number, dtype: DType) -> bool {
    match (number.as_u64(), number.as_i64()) {
        (Some(value), _) => check_uint_in_dtype_range(value, dtype).is_ok(),
        (None, Some(value)) => check_int_in_dtype_range(value, dtype).is_ok(),
        (None, None) => false,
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
    let (kind, edges) = match &spec.bounds {
        None => (Value::Null, None),
        Some(BoxBounds::Unbounded) => ("unbounded".into(), None),
        Some(BoxBounds::Uniform { low, high }) => (
            "uniform".into(),
            Some((one(low, dtype)?, one(high, dtype)?)),
        ),
        Some(BoxBounds::Elementwise { low, high }) => (
            "elementwise".into(),
            Some((each(low, dtype)?.into(), each(high, dtype)?.into())),
        ),
    };
    details.insert("bounds_kind".into(), kind);
    if let Some((low, high)) = edges {
        details.insert("low".into(), low);
        details.insert("high".into(), high);
    }
    Ok(())
}

fn one(bytes: &[u8], dtype: DType) -> Result<Value, SpaceJsonError> {
    match each(bytes, dtype)?.as_mut_slice() {
        [value] => Ok(value.take()),
        many => Err(SpaceJsonError::Bounds(format!(
            "{} values for a uniform bound",
            many.len()
        ))),
    }
}

fn each(bytes: &[u8], dtype: DType) -> Result<Vec<Value>, SpaceJsonError> {
    let scalars =
        decode_scalars(bytes, dtype).map_err(|err| SpaceJsonError::Bounds(err.to_string()))?;
    Ok(scalars
        .into_iter()
        .map(|scalar| match scalar {
            Scalar::Bool(value) => Value::from(value),
            // A `Uint64` decodes into a wrapped i64.
            Scalar::Int(_) if dtype == DType::Uint64 => Value::from(scalar.as_u64()),
            Scalar::Int(value) => Value::from(value),
            Scalar::Float(value) => Value::from(value),
        })
        .collect())
}

#[cfg(test)]
mod tests;
