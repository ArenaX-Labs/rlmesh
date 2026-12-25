#![allow(missing_docs)]

use std::borrow::Cow;

use rlmesh_spaces::spaces::SpaceKind as WireKind;
use rlmesh_spaces::{
    DType as CoreDType, Scalar, SpaceSpec as WireSpec, SpaceValue, Tensor as CoreTensor,
    decode_scalars, encode_i64_scalars, f64_to_f16_bits,
};

use super::place::{Edge, Place};
use super::{Metadata, Value};
use crate::{Error, Result, Tensor};

pub fn value_from_space(spec: &WireSpec, value: SpaceValue) -> Result<Value> {
    if let rlmesh_spaces::Conformance::Structural(err) = rlmesh_spaces::conform(spec, &value) {
        return Err(Error::Protocol(err.to_string()));
    }
    Ok(value_from_space_unchecked(spec, value))
}

fn value_from_space_unchecked(spec: &WireSpec, value: SpaceValue) -> Value {
    match (spec.spec.as_ref(), value) {
        (Some(WireKind::MultiBinary(_)), SpaceValue::MultiBinary(bits)) => {
            let ints: Vec<i64> = bits.iter().map(|&bit| i64::from(bit)).collect();
            int_tensor(&ints, &spec.shape, resolved(spec.dtype, CoreDType::Int8))
        }
        (Some(WireKind::MultiDiscrete(_)), SpaceValue::MultiDiscrete(ints)) => {
            int_tensor(&ints, &spec.shape, resolved(spec.dtype, CoreDType::Int64))
        }
        (Some(WireKind::Dict(dict)), SpaceValue::Dict(mut values)) => {
            let mut map = Metadata::new();
            for (key, child) in dict.keys.iter().zip(&dict.spaces) {
                if let Some(value) = values.remove(key) {
                    map.insert(key.clone(), value_from_space_unchecked(child, value));
                }
            }
            Value::Dict(map)
        }
        (Some(WireKind::Tuple(tuple)), SpaceValue::Tuple(items))
            if items.len() == tuple.spaces.len() =>
        {
            Value::Tuple(
                items
                    .into_iter()
                    .zip(&tuple.spaces)
                    .map(|(item, child)| value_from_space_unchecked(child, item))
                    .collect(),
            )
        }
        (_, value) => value_from_unspecced(value),
    }
}

fn value_from_unspecced(value: SpaceValue) -> Value {
    match value {
        SpaceValue::Box(tensor) => Value::Tensor(Tensor::wrap(tensor)),
        SpaceValue::Discrete(number) => Value::Int(number),
        SpaceValue::MultiBinary(bits) => {
            let ints: Vec<i64> = bits.iter().map(|&bit| i64::from(bit)).collect();
            int_tensor(&ints, &[], CoreDType::Int8)
        }
        SpaceValue::MultiDiscrete(ints) => int_tensor(&ints, &[], CoreDType::Int64),
        SpaceValue::Text(text) => Value::Text(text),
        SpaceValue::Dict(values) => Value::Dict(
            values
                .into_iter()
                .map(|(key, value)| (key, value_from_unspecced(value)))
                .collect(),
        ),
        SpaceValue::Tuple(items) => {
            Value::Tuple(items.into_iter().map(value_from_unspecced).collect())
        }
    }
}

fn int_tensor(ints: &[i64], shape: &[i64], dtype: CoreDType) -> Value {
    let numel: i64 = shape.iter().product();
    let shape = if !shape.is_empty() && usize::try_from(numel).ok() == Some(ints.len()) {
        shape.to_vec()
    } else {
        vec![ints.len() as i64]
    };
    let bytes = encode_i64_scalars(ints, dtype).unwrap_or_default();
    match CoreTensor::from_vec(bytes, shape, dtype) {
        Ok(tensor) => Value::Tensor(Tensor::wrap(tensor)),
        Err(_) => Value::List(ints.iter().map(|&int| Value::Int(int)).collect()),
    }
}

fn resolved(dtype: CoreDType, default: CoreDType) -> CoreDType {
    if dtype == CoreDType::Unspecified {
        default
    } else {
        dtype
    }
}

pub(crate) fn space_contains(spec: &WireSpec, value: &Value) -> bool {
    membership(spec, value).is_ok()
}

pub(crate) fn membership(spec: &WireSpec, value: &Value) -> Result<()> {
    exact(spec, value, &Place::root(None))?;
    let encoded = value_to_space(spec, value)?;
    rlmesh_spaces::contains(spec, &encoded).map_err(|err| Error::invalid_argument(err.to_string()))
}

/// What encoding a value would forgive: a key more, a dimension of 1 more or less.
fn exact(spec: &WireSpec, value: &Value, place: &Place<'_>) -> Result<()> {
    match (spec.spec.as_ref(), value) {
        (Some(WireKind::Box(_)), value) => {
            let shape = input_shape(value).ok_or_else(|| place.ragged(&spec.shape))?;
            if shape != spec.shape {
                return Err(place.misshapen(&shape, &spec.shape));
            }
        }
        (Some(WireKind::Dict(dict)), Value::Dict(map)) => {
            if let Some(key) = map
                .keys()
                .find(|key| dict.keys.iter().all(|known| known != key))
            {
                return Err(place.unexpected(key));
            }
            for (key, child) in dict.keys.iter().zip(&dict.spaces) {
                if let Some(item) = map.get(key) {
                    exact(child, item, &place.key(key))?;
                }
            }
        }
        (Some(WireKind::Tuple(tuple)), Value::Tuple(items) | Value::List(items)) => {
            for (index, (item, child)) in items.iter().zip(&tuple.spaces).enumerate() {
                exact(child, item, &place.item(index))?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn input_shape(value: &Value) -> Option<Vec<i64>> {
    match value {
        Value::Tensor(tensor) => Some(tensor.core().shape().to_vec()),
        Value::List(items) | Value::Tuple(items) => {
            let mut inner: Option<Vec<i64>> = None;
            for item in items {
                let shape = input_shape(item)?;
                match &inner {
                    Some(existing) if *existing != shape => return None,
                    Some(_) => {}
                    None => inner = Some(shape),
                }
            }
            let mut shape = vec![items.len() as i64];
            shape.extend(inner.unwrap_or_default());
            Some(shape)
        }
        _ => Some(Vec::new()),
    }
}

pub fn value_to_space(spec: &WireSpec, value: &Value) -> Result<SpaceValue> {
    value_at_edge(spec, value, None)
}

/// An action that a user passed to a step: an error says that it is the action's.
pub(crate) fn action_to_space(spec: &WireSpec, action: &Value) -> Result<SpaceValue> {
    let misfit = |why: &str| format!("the action does not fit {spec}: {why}");
    value_to_space(spec, action).map_err(|err| match err {
        Error::InvalidArgument(why) => Error::invalid_argument(misfit(&why.message)),
        Error::Type(why) => Error::Type(misfit(&why)),
        other => other,
    })
}

pub(crate) fn value_at_edge(
    spec: &WireSpec,
    value: &Value,
    edge: Option<&Edge>,
) -> Result<SpaceValue> {
    let encoded = value_to_space_unchecked(spec, value, &Place::root(edge))?;
    if let rlmesh_spaces::Conformance::Structural(err) = rlmesh_spaces::conform(spec, &encoded) {
        return Err(Error::invalid_argument(err.to_string()));
    }
    Ok(encoded)
}

fn value_to_space_unchecked(
    spec: &WireSpec,
    value: &Value,
    place: &Place<'_>,
) -> Result<SpaceValue> {
    Ok(match spec.spec.as_ref() {
        Some(WireKind::Box(_)) => SpaceValue::Box(box_tensor(
            value,
            spec,
            resolved(spec.dtype, CoreDType::Float32),
            place,
        )?),
        Some(WireKind::Discrete(_)) => SpaceValue::Discrete(discrete(value, spec, place)?),
        Some(WireKind::MultiBinary(_)) => {
            let dtype = resolved(spec.dtype, CoreDType::Int8);
            let numbers = integers(value, spec, dtype, place)?;
            SpaceValue::MultiBinary(
                rlmesh_spaces::spaces::multi_binary_bits(numbers)
                    .map_err(|err| Error::invalid_argument(err.to_string()))?,
            )
        }
        Some(WireKind::MultiDiscrete(_)) => {
            let dtype = resolved(spec.dtype, CoreDType::Int64);
            SpaceValue::MultiDiscrete(integers(value, spec, dtype, place)?)
        }
        Some(WireKind::Text(_)) => SpaceValue::Text(value.as_text()?.to_string()),
        Some(WireKind::Dict(dict)) => {
            let map = value.as_dict()?;
            let mut values = std::collections::BTreeMap::new();
            for (key, child) in dict.keys.iter().zip(&dict.spaces) {
                if let Some(item) = map.get(key) {
                    values.insert(
                        key.clone(),
                        value_to_space_unchecked(child, item, &place.key(key))?,
                    );
                }
            }
            if map.len() != values.len() {
                for key in map.keys().filter(|key| !values.contains_key(*key)) {
                    place.undeclared(key);
                }
            }
            SpaceValue::Dict(values)
        }
        Some(WireKind::Tuple(tuple)) => {
            let items = match value {
                Value::Tuple(items) | Value::List(items) => items,
                _ => {
                    return Err(Error::Type(
                        "Tuple space values must be a tuple or list".into(),
                    ));
                }
            };
            if items.len() != tuple.spaces.len() {
                return Err(Error::invalid_argument(format!(
                    "Tuple space expected {} items, got {}",
                    tuple.spaces.len(),
                    items.len()
                )));
            }
            SpaceValue::Tuple(
                items
                    .iter()
                    .zip(&tuple.spaces)
                    .enumerate()
                    .map(|(index, (item, child))| {
                        value_to_space_unchecked(child, item, &place.item(index))
                    })
                    .collect::<Result<_>>()?,
            )
        }
        None => return Err(Error::invalid_argument("space spec is missing")),
    })
}

fn scalars(bytes: &[u8], dtype: CoreDType) -> Result<Vec<Scalar>> {
    decode_scalars(bytes, dtype).map_err(|err| Error::invalid_argument(err.to_string()))
}

fn discrete(value: &Value, spec: &WireSpec, place: &Place<'_>) -> Result<i64> {
    let dtype = resolved(spec.dtype, CoreDType::Int64);
    if matches!(value, Value::Tensor(_) | Value::List(_) | Value::Tuple(_)) {
        let shape = input_shape(value).ok_or_else(|| place.ragged(&[]))?;
        place.fit(shape.iter().copied(), &[])?;
    }
    let number = match value {
        Value::Int(number) => i128::from(*number),
        Value::Bool(flag) => i128::from(*flag),
        Value::Float(number) => integral(*number)?,
        Value::Tensor(tensor) => {
            let core = tensor.core();
            match scalars(&core.to_contiguous_bytes(), core.dtype())?.first() {
                Some(Scalar::Float(number)) => integral(*number)?,
                _ => return Ok(place.integers(core, &[], dtype)?[0]),
            }
        }
        other => {
            return Err(Error::Type(format!(
                "Discrete value must be an integer, got {:?}",
                other.kind()
            )));
        }
    };
    place.integer(number, dtype)
}

fn integral(number: f64) -> Result<i128> {
    if !number.is_finite() || number.fract() != 0.0 {
        return Err(Error::invalid_argument(format!(
            "Discrete value must be an integer, got {number}"
        )));
    }
    Ok(number as i128)
}

fn integers(
    value: &Value,
    spec: &WireSpec,
    dtype: CoreDType,
    place: &Place<'_>,
) -> Result<Vec<i64>> {
    if let Value::Tensor(tensor) = value {
        return place.integers(tensor.core(), &spec.shape, dtype);
    }
    let mut flat = Vec::new();
    flatten(value, &mut flat)?;
    let numbers = flat
        .into_iter()
        .map(|item| match item {
            Value::Int(number) => place.integer((*number).into(), dtype),
            Value::Bool(flag) => Ok(i64::from(*flag)),
            other => Err(Error::Type(format!(
                "cannot encode a {:?} value as {}",
                other.kind(),
                crate::DType::from_core(dtype).as_str()
            ))),
        })
        .collect::<Result<_>>()?;
    let shape = input_shape(value).ok_or_else(|| place.ragged(&spec.shape))?;
    place.fit(shape.iter().copied(), &spec.shape)?;
    Ok(numbers)
}

/// A contiguous tensor that holds the space's elements in their order shares its storage: a frame
/// is not copied on its way to the wire.
fn box_tensor(
    value: &Value,
    spec: &WireSpec,
    dtype: CoreDType,
    place: &Place<'_>,
) -> Result<CoreTensor> {
    let bytes = array_bytes(value, spec, dtype, place)?;
    if let (Value::Tensor(tensor), Cow::Borrowed(_)) = (value, &bytes)
        && spec.shape.iter().all(|&dim| dim >= 0)
        && let Ok(shared) = tensor.core().reshape(&spec.shape)
    {
        return Ok(shared);
    }
    CoreTensor::from_vec(bytes.into_owned(), spec.shape.clone(), dtype)
        .map_err(|err| Error::invalid_argument(format!("invalid box value: {err}")))
}

fn array_bytes<'a>(
    value: &'a Value,
    spec: &WireSpec,
    dtype: CoreDType,
    place: &Place<'_>,
) -> Result<Cow<'a, [u8]>> {
    let size = rlmesh_spaces::dtype_size(dtype);
    if let Value::Tensor(tensor) = value {
        let core = tensor.core();
        if core.dtype() != dtype {
            return Err(Error::invalid_argument(format!(
                "tensor dtype {} does not match space dtype {}",
                crate::DType::from_core(core.dtype()).as_str(),
                crate::DType::from_core(dtype).as_str(),
            )));
        }
        let fit = place.fit(core.shape().iter().copied(), &spec.shape)?;
        return Ok(fit.arrange(core.to_contiguous_bytes(), size));
    }
    let mut flat = Vec::new();
    flatten(value, &mut flat)?;
    let mut bytes = Vec::with_capacity(flat.len() * size);
    for item in flat {
        pack(item, dtype, place, &mut bytes)?;
    }
    let shape = input_shape(value).ok_or_else(|| place.ragged(&spec.shape))?;
    let fit = place.fit(shape.iter().copied(), &spec.shape)?;
    Ok(fit.arrange(Cow::Owned(bytes), size))
}

fn flatten<'a>(value: &'a Value, out: &mut Vec<&'a Value>) -> Result<()> {
    match value {
        Value::List(items) | Value::Tuple(items) => {
            for item in items {
                flatten(item, out)?;
            }
            Ok(())
        }
        Value::Dict(_) => Err(Error::Type("array-like values cannot be dicts".into())),
        Value::Tensor(_) => Err(Error::Type(
            "a nested tensor is not an array element".into(),
        )),
        other => {
            out.push(other);
            Ok(())
        }
    }
}

fn pack(value: &Value, dtype: CoreDType, place: &Place<'_>, out: &mut Vec<u8>) -> Result<()> {
    let refused = || {
        Error::Type(format!(
            "cannot encode a {:?} value as {}",
            value.kind(),
            crate::DType::from_core(dtype).as_str()
        ))
    };
    let number = |value: &Value| -> Option<f64> {
        match value {
            Value::Bool(flag) => Some(f64::from(u8::from(*flag))),
            Value::Int(number) => Some(*number as f64),
            Value::Float(number) => Some(*number),
            _ => None,
        }
    };
    match dtype {
        CoreDType::Bool => {
            let flag = match value {
                Value::Bool(flag) => *flag,
                Value::Int(number) => *number != 0,
                Value::Float(number) => *number != 0.0,
                _ => return Err(refused()),
            };
            out.push(u8::from(flag));
        }
        CoreDType::Float32 | CoreDType::Unspecified => {
            out.extend((number(value).ok_or_else(refused)? as f32).to_le_bytes());
        }
        CoreDType::Float64 => out.extend(number(value).ok_or_else(refused)?.to_le_bytes()),
        CoreDType::Float16 => {
            out.extend(f64_to_f16_bits(number(value).ok_or_else(refused)?).to_le_bytes());
        }
        int_dtype => {
            let int = match value {
                Value::Int(number) => *number,
                Value::Bool(flag) => i64::from(*flag),
                _ => return Err(refused()),
            };
            place.packed(int.into(), int_dtype, out)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
