//! A Gym space as JSON on the pair: the describe form, a Dict's keys in their order, and a Box's
//! bounds by their values.
//!
//! `details.low` and `details.high` of a Box each hold the smallest array that broadcasts to its
//! shape as numpy does it: one value, or `{"shape", "values"}` with the values row-major. A value
//! is what the space's dtype holds of it, an infinite one the string `"inf"` or `"-inf"`. So the
//! same bounds are the same bytes however an env declared them, and an env that bounds an image
//! by channel sends three values.

use rlmesh_adapters::v1::{space_spec_from_json, space_spec_to_json};
use rlmesh_spaces::{
    BoxBounds, BoxSpec, DType, DictSpec, ElementwiseBounds, Scalar, SpaceKind, SpaceSpec,
    TupleSpec, TypedElementwiseBounds, TypedUniformBounds, UniformBounds, decode_scalars,
    dtype_size, encode_scalars,
};
use serde_json::{Map, Value, json};

/// The most memory the bounds of one env's spaces take that differ within an array: two 1080p
/// cameras of `float32` bounded by channel. A driver holds each contract several times.
const MAX_BOUNDS_BYTES: usize = 256 << 20;

/// `spec` without what it holds: a Dict's and a Tuple's spaces, a Box's bounds.
pub(super) fn bare(spec: &SpaceSpec) -> SpaceSpec {
    SpaceSpec {
        shape: spec.shape.clone(),
        dtype: spec.dtype,
        spec: match &spec.spec {
            Some(SpaceKind::Dict(_)) => Some(SpaceKind::Dict(DictSpec::default())),
            Some(SpaceKind::Tuple(_)) => Some(SpaceKind::Tuple(TupleSpec::default())),
            Some(SpaceKind::Box(_)) => Some(SpaceKind::Box(BoxSpec { bounds: None })),
            other => other.clone(),
        },
    }
}

/// `spec` as JSON: equal spaces are equal JSON, however they were declared.
pub fn to_json(spec: &SpaceSpec) -> Value {
    let mut value = space_spec_to_json(&bare(spec)).unwrap_or(Value::Null);
    let Some(details) = value.get_mut("details") else {
        return value;
    };
    match &spec.spec {
        Some(SpaceKind::Dict(dict)) => {
            let spaces = dict.keys.iter().cloned();
            let spaces: Map<String, Value> = spaces.zip(dict.spaces.iter().map(to_json)).collect();
            *details = json!({"keys": dict.keys, "spaces": spaces});
        }
        Some(SpaceKind::Tuple(tuple)) => {
            *details = json!({"spaces": tuple.spaces.iter().map(to_json).collect::<Vec<_>>()});
        }
        Some(SpaceKind::Box(BoxSpec {
            bounds: Some(bounds),
        })) => {
            let [low, high] = edges(bounds, spec.dtype).map(|edge| edge_json(edge, spec));
            *details = json!({"low": low, "high": high});
        }
        _ => {}
    }
    value
}

/// A contract's observation and action spaces, the inverse of [`to_json`]: bounds that differ
/// within an array come back whole.
pub(super) fn read_spaces(contract: &Value) -> Result<[Option<SpaceSpec>; 2], String> {
    let mut spaces = bare_spaces(contract)?;
    let boxes = boxes_of(&mut spaces, contract);
    limit(&boxes, contract)?;
    for (space, json) in boxes {
        space.spec = Some(SpaceKind::Box(BoxSpec {
            bounds: Some(read_bounds(space, &json["details"])?),
        }));
    }
    Ok(spaces)
}

/// Refuses a contract's JSON whose bounds would take more than [`MAX_BOUNDS_BYTES`] whole.
pub(super) fn check(contract: &Value) -> Result<(), String> {
    limit(&boxes_of(&mut bare_spaces(contract)?, contract), contract)
}

const SIDES: [&str; 2] = ["observation_space", "action_space"];

fn bare_spaces(contract: &Value) -> Result<[Option<SpaceSpec>; 2], String> {
    let mut spaces = [None, None];
    for (space, side) in spaces.iter_mut().zip(SIDES) {
        *space = match contract.get(side) {
            None => return Err(format!("no {side}")),
            Some(Value::Null) => None,
            Some(json) => Some(space_spec_from_json(json).map_err(|e| e.to_string())?),
        };
    }
    Ok(spaces)
}

type Boxed<'a> = (&'a mut SpaceSpec, &'a Value);

fn boxes_of<'a>(spaces: &'a mut [Option<SpaceSpec>; 2], contract: &'a Value) -> Vec<Boxed<'a>> {
    let mut out = Vec::new();
    for (space, side) in spaces.iter_mut().zip(SIDES) {
        if let Some(space) = space {
            boxes(space, &contract[side], &mut out);
        }
    }
    out
}

fn boxes<'a>(space: &'a mut SpaceSpec, json: &'a Value, out: &mut Vec<Boxed<'a>>) {
    if matches!(space.spec, Some(SpaceKind::Box(_))) {
        return out.push((space, json));
    }
    let children = &json["details"]["spaces"];
    match &mut space.spec {
        Some(SpaceKind::Dict(dict)) => {
            for (key, child) in dict.keys.iter().zip(&mut dict.spaces) {
                boxes(child, &children[key], out);
            }
        }
        Some(SpaceKind::Tuple(tuple)) => {
            for (i, child) in tuple.spaces.iter_mut().enumerate() {
                boxes(child, &children[i], out);
            }
        }
        _ => {}
    }
}

/// What a Box's bounds take in memory, whole; 0 for one low and one high.
fn whole_bytes((space, json): &Boxed<'_>) -> usize {
    let details = &json["details"];
    if !details["low"].is_object() && !details["high"].is_object() {
        return 0;
    }
    let each = match space.dtype {
        DType::Float16 | DType::Float32 => size_of::<f64>(),
        dtype => dtype_size(dtype),
    };
    let dims = space.shape.iter().map(|d| usize::try_from(*d).unwrap_or(0));
    dims.fold(2 * each, usize::saturating_mul)
}

fn limit(boxes: &[Boxed<'_>], contract: &Value) -> Result<(), String> {
    let sizes = || boxes.iter().map(whole_bytes);
    let total = sizes().fold(0, usize::saturating_add);
    match sizes().zip(boxes).max_by_key(|(bytes, _)| *bytes) {
        Some((bytes, (_, json))) if total > MAX_BOUNDS_BYTES => Err(format!(
            "the bounds that differ within an array take {total} bytes in memory (at most \
             {MAX_BOUNDS_BYTES}), {bytes} of them for {}: bound it with one low and one high",
            name_of(contract, json)
        )),
        _ => Ok(()),
    }
}

/// The keys that lead to `target` in a contract: `observation["cam"]`.
fn name_of(contract: &Value, target: &Value) -> String {
    fn below(space: &Value, target: &Value) -> Option<String> {
        if std::ptr::eq(space, target) {
            return Some(String::new());
        }
        let step = |key: String, child| below(child, target).map(|rest| format!("[{key}]{rest}"));
        match &space["details"]["spaces"] {
            Value::Object(spaces) => spaces
                .iter()
                .find_map(|(key, child)| step(format!("{key:?}"), child)),
            Value::Array(spaces) => spaces
                .iter()
                .enumerate()
                .find_map(|(i, child)| step(i.to_string(), child)),
            _ => None,
        }
    }
    SIDES
        .into_iter()
        .find_map(|side| {
            let space = &contract[side];
            let name = side.trim_end_matches("_space");
            Some(format!("{name}{}", below(space, target)?))
        })
        .unwrap_or_default()
}

/// What makes the description of an env with this contract too large, and what to do about it.
pub(super) fn largest_bounds(contract: &Value) -> Option<String> {
    let mut spaces = bare_spaces(contract).ok()?;
    let (bytes, json) = boxes_of(&mut spaces, contract)
        .into_iter()
        .filter(|one| whole_bytes(one) > 0)
        .map(|(_, json)| (json["details"].to_string().len(), json))
        .max_by_key(|(bytes, _)| *bytes)?;
    Some(format!(
        "the bounds of {} take {bytes} of them, as they differ from element to element: bound it \
         by channel, or with one low and one high",
        name_of(contract, json)
    ))
}

fn read_bounds(space: &SpaceSpec, details: &Value) -> Result<BoxBounds, String> {
    let (shape, dtype) = (&space.shape, space.dtype);
    let edge = |name: &str| {
        read_edge(&details[name], shape, dtype).ok_or(format!(
            "a Box of shape {shape:?} has no valid {name} bound of {dtype}"
        ))
    };
    Ok(whole(edge("low")?, edge("high")?, dtype))
}

/// An edge of a Box as its dtype's bytes: one element, or all of them.
fn edges(bounds: &BoxBounds, dtype: DType) -> [Vec<u8>; 2] {
    let float = |edge: &[f64]| -> Vec<u8> {
        edge.chunks(4096)
            .flat_map(|some| {
                let held: Vec<Scalar> = some.iter().map(|x| held(*x, dtype)).collect();
                encode_scalars(&held, dtype).unwrap_or_default()
            })
            .collect()
    };
    // A `bool` may be any byte that is not 0.
    let typed = |edge: &[u8]| -> Vec<u8> {
        let bool = dtype == DType::Bool;
        edge.iter()
            .map(|b| if bool { u8::from(*b != 0) } else { *b })
            .collect()
    };
    match bounds {
        BoxBounds::Unbounded(_) => [float(&[f64::NEG_INFINITY]), float(&[f64::INFINITY])],
        BoxBounds::Uniform(b) => [float(&[b.low]), float(&[b.high])],
        BoxBounds::Elementwise(b) => [float(&b.low), float(&b.high)],
        BoxBounds::TypedUniform(b) => [typed(&b.low), typed(&b.high)],
        BoxBounds::TypedElementwise(b) => [typed(&b.low), typed(&b.high)],
    }
}

/// The nearest value to `x` an array of `dtype` holds.
fn held(x: f64, dtype: DType) -> Scalar {
    let bits = 8 * dtype_size(dtype) as u32;
    let (low, high) = match dtype {
        DType::Bool => return Scalar::Bool(x > 0.0),
        DType::Uint8 | DType::Uint16 | DType::Uint32 | DType::Uint64 => (0, (1_i128 << bits) - 1),
        DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64 => {
            (-(1_i128 << (bits - 1)), (1_i128 << (bits - 1)) - 1)
        }
        _ => return Scalar::Float(x),
    };
    Scalar::Int((x as i128).clamp(low, high) as i64)
}

/// The smallest array that broadcasts to the space's shape and holds the same bytes.
fn edge_json(mut edge: Vec<u8>, spec: &SpaceSpec) -> Value {
    let size = dtype_size(spec.dtype).max(1);
    let mut shape: Vec<usize> = spec.shape.iter().map(|d| (*d).max(0) as usize).collect();
    if edge.len() == size {
        shape.clear();
    } else if edge.is_empty() || Some(edge.len()) != bytes_of(&shape, size) {
        return Value::Null;
    }
    for axis in 0..shape.len() {
        let step = size * shape[axis + 1..].iter().product::<usize>();
        let run = step * shape[axis];
        if shape[axis] > 1
            && edge
                .chunks(run)
                .all(|run| run.chunks(step).all(|one| one == &run[..step]))
        {
            edge = edge
                .chunks(run)
                .flat_map(|run| &run[..step])
                .copied()
                .collect();
            shape[axis] = 1;
        }
    }
    let leading = shape.iter().take_while(|d| **d == 1).count();
    let values = decode_scalars(&edge, spec.dtype).unwrap_or_default();
    let mut values = values.into_iter().map(|value| match value {
        Scalar::Bool(value) => json!(value),
        Scalar::Int(_) if spec.dtype == DType::Uint64 => json!(value.as_u64()),
        Scalar::Int(value) => json!(value),
        Scalar::Float(f64::INFINITY) => json!("inf"),
        Scalar::Float(f64::NEG_INFINITY) => json!("-inf"),
        Scalar::Float(value) => json!(value),
    });
    if leading == shape.len() {
        return values.next().unwrap_or(Value::Null);
    }
    json!({"shape": shape[leading..], "values": values.collect::<Vec<_>>()})
}

fn bytes_of(shape: &[usize], size: usize) -> Option<usize> {
    shape.iter().try_fold(size, |n, d| n.checked_mul(*d))
}

/// An edge's bytes, one element or all of them.
fn read_edge(value: &Value, shape: &[i64], dtype: DType) -> Option<Vec<u8>> {
    let read = |values: &[Value]| -> Option<Vec<u8>> {
        let scalars: Option<Vec<Scalar>> = values
            .iter()
            .map(|value| match value {
                Value::Bool(b) if dtype == DType::Bool => Some(Scalar::Bool(*b)),
                Value::Number(n) if dtype.is_integer() => n
                    .as_i64()
                    .or_else(|| n.as_u64().map(|u| u as i64))
                    .map(Scalar::Int),
                Value::Number(n) if dtype != DType::Bool => n.as_f64().map(Scalar::Float),
                Value::String(s) if !dtype.is_integer() && dtype != DType::Bool => match s.as_str()
                {
                    "inf" => Some(Scalar::Float(f64::INFINITY)),
                    "-inf" => Some(Scalar::Float(f64::NEG_INFINITY)),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        encode_scalars(&scalars?, dtype).ok()
    };
    if !value.is_object() {
        return read(std::slice::from_ref(value));
    }
    let own: Vec<usize> = serde_json::from_value(value["shape"].clone()).ok()?;
    let bytes = read(value["values"].as_array()?)?;
    let size = dtype_size(dtype);
    let whole: Option<Vec<usize>> = shape.iter().map(|d| usize::try_from(*d).ok()).collect();
    let whole = whole?;
    let missing = whole.len().checked_sub(own.len())?;
    let fits = own
        .iter()
        .zip(&whole[missing..])
        .all(|(d, all)| *d == 1 || d == all);
    if !fits || whole.contains(&0) || own.contains(&0) || bytes_of(&own, size)? != bytes.len() {
        return None;
    }
    let own = [vec![1; missing], own].concat();
    Some(broadcast(bytes, &own, &whole, size))
}

fn broadcast(mut bytes: Vec<u8>, own: &[usize], whole: &[usize], size: usize) -> Vec<u8> {
    let mut step = size;
    for (own, all) in own.iter().zip(whole).rev() {
        if own != all {
            let mut more = Vec::with_capacity(bytes.len() * all);
            for one in bytes.chunks(step) {
                (0..*all).for_each(|_| more.extend_from_slice(one));
            }
            bytes = more;
        }
        step *= all;
    }
    bytes
}

/// The bounds whose edges are `low` and `high`, each one element or all of them.
fn whole(low: Vec<u8>, high: Vec<u8>, dtype: DType) -> BoxBounds {
    let size = dtype_size(dtype);
    let uniform = low.len() == size && high.len() == size;
    let all = low.len().max(high.len()) / size;
    let [low, high] = [low, high].map(|edge| match edge.len() == size {
        true => edge.repeat(all),
        false => edge,
    });
    if dtype.is_integer() || dtype == DType::Bool {
        return match uniform {
            true => BoxBounds::TypedUniform(TypedUniformBounds { low, high }),
            false => BoxBounds::TypedElementwise(TypedElementwiseBounds { low, high }),
        };
    }
    let [low, high] = [low, high].map(|edge| -> Vec<f64> {
        let some = edge.chunks(4096 * size);
        some.flat_map(|some| decode_scalars(some, dtype).unwrap_or_default())
            .map(|x| x.to_f64(dtype))
            .collect()
    });
    match (low.as_slice(), high.as_slice()) {
        ([f64::NEG_INFINITY], [f64::INFINITY]) => BoxBounds::Unbounded(true),
        ([low], [high]) => BoxBounds::Uniform(UniformBounds {
            low: *low,
            high: *high,
        }),
        _ => BoxBounds::Elementwise(ElementwiseBounds { low, high }),
    }
}

#[cfg(test)]
mod tests;
