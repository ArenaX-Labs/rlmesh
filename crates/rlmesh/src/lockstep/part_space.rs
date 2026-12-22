//! The Gym spaces of a robot's parts: each part an entry keyed by path, its
//! fields an array, a text or a dict of arrays.
//!
//! An array entry is a `Box` spanning its dtype (a float's unbounded), a
//! text entry a `Text`, a multi-field entry a `Dict` of its fields. A float
//! observation field's `Box` is its part's declared `range`, a float command
//! field's its declared limits.

use std::collections::BTreeMap;

use rlmesh_session::spec::apply::{Tensor, Value};
use rlmesh_session::spec::normalise::attrs;
use rlmesh_session::wire::{DType, FieldSpec, PartSpec};
use rlmesh_spaces::{
    BoxBounds, BoxSpec, DictSpec, ElementwiseBounds, Scalar, SpaceKind, SpaceSpec, TextSpec,
    TypedUniformBounds, UniformBounds,
};
use serde_json::Value as Json;

/// What one observation or action entry is.
#[derive(Clone, Debug, PartialEq)]
pub enum Entry {
    /// One array.
    Array { dtype: DType, shape: Vec<u32> },
    /// Arrays by field name.
    Dict(Vec<(String, DType, Vec<u32>)>),
    /// A `str`.
    Text,
}

/// The entry a part's `fields` make.
pub fn entry_of(fields: &[FieldSpec]) -> Entry {
    match fields {
        [field] if field.dtype == DType::Utf8 => Entry::Text,
        [field] => Entry::Array {
            dtype: field.dtype,
            shape: field.shape.clone(),
        },
        fields => Entry::Dict(
            fields
                .iter()
                .map(|f| (f.name.clone(), f.dtype, f.shape.clone()))
                .collect(),
        ),
    }
}

/// A value of a part's `fields` that holds zeros (an empty text).
pub fn zeros(fields: &[FieldSpec]) -> Value {
    let tensor = |f: &FieldSpec| Tensor {
        dtype: f.dtype,
        shape: f.shape.clone(),
        data: vec![0; f.byte_len().unwrap_or(0) as usize],
    };
    match fields {
        [field] if field.dtype == DType::Utf8 => Value::Text(String::new()),
        [field] => Value::Tensor(tensor(field)),
        fields => Value::Dict(fields.iter().map(|f| (f.name.clone(), tensor(f))).collect()),
    }
}

/// The observation space of a part's published fields.
pub fn observed_space(part: &PartSpec) -> SpaceSpec {
    let ranges = ranges(part);
    let bounds = |field: &str| ranges.get(field).map(|r| vec![*r]);
    entry_space(&entry_of(&part.fields), &part.fields, bounds)
}

/// The action space of a part's command, `None` when it takes none.
pub fn command_space(part: &PartSpec) -> Option<SpaceSpec> {
    let command = part.command.as_ref()?;
    let bounds = |name: &str| {
        let limit = command.limit(name)?;
        let field = command.fields.iter().find(|f| f.name == name)?;
        let si = |bound: &f64| to_si(part, field, *bound);
        let pairs = limit.low.iter().zip(&limit.high);
        let pairs: Vec<(f64, f64)> = pairs
            .map(|(low, high)| Some((si(low)?, si(high)?)))
            .collect::<Option<_>>()?;
        (!pairs.is_empty()).then_some(pairs)
    };
    Some(entry_space(
        &entry_of(&command.fields),
        &command.fields,
        bounds,
    ))
}

/// One float vector of a part's `fields`, in order, bounded by each field's
/// declared `range`; `None` when one is not a 1-D float field or their dtypes
/// differ.
pub fn concat_space(part: &PartSpec, fields: &[&str]) -> Option<SpaceSpec> {
    let ranges = ranges(part);
    let mut dtype = None;
    let mut pairs = Vec::new();
    let mut bounded = false;
    for name in fields {
        let field = part.fields.iter().find(|f| f.name == *name)?;
        let ([len], DType::F32 | DType::F64) = (field.shape.as_slice(), field.dtype) else {
            return None;
        };
        if dtype.replace(field.dtype).is_some_and(|d| d != field.dtype) {
            return None;
        }
        let range = ranges.get(*name).copied();
        bounded |= range.is_some();
        let pair = range.unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
        pairs.extend(std::iter::repeat_n(pair, *len as usize));
    }
    let len = pairs.len() as u32;
    Some(array_space(dtype?, &[len], bounded.then_some(pairs)))
}

/// A `Dict` space of `entries`, in order.
pub fn dict_of(entries: Vec<(String, SpaceSpec)>) -> SpaceSpec {
    let (keys, spaces) = entries.into_iter().unzip();
    dict_space(keys, spaces)
}

fn dict_space(keys: Vec<String>, spaces: Vec<SpaceSpec>) -> SpaceSpec {
    SpaceSpec {
        shape: Vec::new(),
        dtype: rlmesh_spaces::DType::Unspecified,
        spec: Some(SpaceKind::Dict(DictSpec { keys, spaces })),
    }
}

/// `bound`, declared in `field`'s own unit, in the unit a model speaks (SI): what the session
/// converts a delivered value to and a command from. `None` when it converts by no factor.
pub fn to_si(part: &PartSpec, field: &FieldSpec, bound: f64) -> Option<f64> {
    let kind = rlmesh_session::spec::Kind::parse(&part.kind).ok()?;
    let quantity = rlmesh_session::spec::kinds::quantity(kind, &field.name, &field.unit);
    rlmesh_session::spec::units::to_si(quantity, &field.unit, bound)
}

/// Each published field's declared range, in the unit a model speaks.
pub fn ranges(part: &PartSpec) -> BTreeMap<String, (f64, f64)> {
    let Some(Ok(Json::Object(ranges))) = part
        .attrs
        .get(attrs::RANGE)
        .map(|text| serde_json::from_str::<Json>(text))
    else {
        return BTreeMap::new();
    };
    ranges
        .into_iter()
        .filter_map(|(name, pair)| {
            let field = part.fields.iter().find(|f| f.name == name)?;
            let at = |i: usize| to_si(part, field, pair.get(i)?.as_f64()?);
            Some((name, (at(0)?, at(1)?)))
        })
        .collect()
}

fn float_bounds(pairs: &[(f64, f64)], numel: usize) -> Option<BoxBounds> {
    match pairs {
        [(low, high)] => Some(BoxBounds::Uniform(UniformBounds {
            low: *low,
            high: *high,
        })),
        pairs if pairs.len() == numel => Some(BoxBounds::Elementwise(ElementwiseBounds {
            low: pairs.iter().map(|p| p.0).collect(),
            high: pairs.iter().map(|p| p.1).collect(),
        })),
        _ => None,
    }
}

fn array_space(dtype: DType, shape: &[u32], bounds: Option<Vec<(f64, f64)>>) -> SpaceSpec {
    let native = rlmesh_spaces::DType::from_name(dtype.name()).unwrap_or_default();
    let numel = shape.iter().map(|d| *d as usize).product();
    let declared = bounds
        .filter(|_| matches!(dtype, DType::F32 | DType::F64))
        .and_then(|pairs| float_bounds(&pairs, numel));
    let typed = |low: Scalar, high: Scalar| {
        let bytes = |s| rlmesh_spaces::encode_scalars(&[s], native).unwrap_or_default();
        BoxBounds::TypedUniform(TypedUniformBounds {
            low: bytes(low),
            high: bytes(high),
        })
    };
    let bounds = match (declared, dtype) {
        (Some(declared), _) => declared,
        (None, DType::F16 | DType::F32 | DType::F64) => BoxBounds::Uniform(UniformBounds {
            low: f64::NEG_INFINITY,
            high: f64::INFINITY,
        }),
        (None, DType::Bool) => typed(Scalar::Bool(false), Scalar::Bool(true)),
        (None, DType::U64) => typed(Scalar::Int(0), Scalar::Int(-1)),
        (None, _) => {
            let bits = dtype.size() * 8;
            let signed = matches!(dtype, DType::I8 | DType::I16 | DType::I32 | DType::I64);
            let (low, high) = if signed {
                (-(1_i128 << (bits - 1)), (1_i128 << (bits - 1)) - 1)
            } else {
                (0, (1_i128 << bits) - 1)
            };
            typed(Scalar::Int(low as i64), Scalar::Int(high as i64))
        }
    };
    SpaceSpec {
        shape: shape.iter().map(|d| i64::from(*d)).collect(),
        dtype: native,
        spec: Some(SpaceKind::Box(BoxSpec {
            bounds: Some(bounds),
        })),
    }
}

/// The space of `entry`, whose `fields` are a part's, with each float field's
/// declared `bounds`.
pub fn entry_space(
    entry: &Entry,
    fields: &[FieldSpec],
    bounds: impl Fn(&str) -> Option<Vec<(f64, f64)>>,
) -> SpaceSpec {
    match entry {
        Entry::Array { dtype, shape } => {
            let field = match fields {
                [field] => bounds(&field.name),
                _ => None,
            };
            array_space(*dtype, shape, field)
        }
        Entry::Text => SpaceSpec {
            shape: Vec::new(),
            dtype: rlmesh_spaces::DType::Uint8,
            spec: Some(SpaceKind::Text(TextSpec {
                min_length: 1,
                max_length: 4096,
                charset: String::new(),
            })),
        },
        Entry::Dict(fields) => dict_space(
            fields.iter().map(|(name, _, _)| name.clone()).collect(),
            fields
                .iter()
                .map(|(name, dtype, shape)| array_space(*dtype, shape, bounds(name)))
                .collect(),
        ),
    }
}
