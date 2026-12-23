use std::collections::BTreeMap;

use rlmesh_session::spec::normalise::attrs;
use rlmesh_session::wire::{DType, FieldSpec, PartSpec};
use rlmesh_spaces::{
    BoxBounds, BoxSpec, DictSpec, Scalar, SpaceKind, SpaceSpec, TextSpec, TypedUniformBounds,
    UniformBounds,
};
use serde_json::Value as Json;

pub fn observed_space(part: &PartSpec) -> SpaceSpec {
    let ranges = ranges(part);
    let space = |field: &FieldSpec| {
        let range = ranges.get(&field.name).copied();
        array_space(field.dtype, &field.shape, range)
    };
    match part.fields.as_slice() {
        [field] if field.dtype == DType::Utf8 => SpaceSpec {
            shape: Vec::new(),
            dtype: rlmesh_spaces::DType::Uint8,
            spec: Some(SpaceKind::Text(TextSpec {
                min_length: 1,
                max_length: 4096,
                charset: String::new(),
            })),
        },
        [field] => space(field),
        fields => dict_space(
            fields.iter().map(|field| field.name.clone()).collect(),
            fields.iter().map(space).collect(),
        ),
    }
}

pub fn concat_space(part: &PartSpec, fields: &[&str]) -> Option<SpaceSpec> {
    let mut dtype = None;
    let mut width = 0;
    for name in fields {
        let field = part.fields.iter().find(|f| f.name == *name)?;
        let ([len], DType::F32 | DType::F64) = (field.shape.as_slice(), field.dtype) else {
            return None;
        };
        if dtype.replace(field.dtype).is_some_and(|d| d != field.dtype) {
            return None;
        }
        width += len;
    }
    Some(array_space(dtype?, &[width], None))
}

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

/// Bounds are declared in the field's own unit; a model speaks SI.
pub fn to_si(part: &PartSpec, field: &FieldSpec, bound: f64) -> Option<f64> {
    let kind = rlmesh_session::spec::Kind::parse(&part.kind).ok()?;
    let quantity = rlmesh_session::spec::kinds::quantity(kind, &field.name, &field.unit);
    rlmesh_session::spec::units::to_si(quantity, &field.unit, bound)
}

/// Not of a measured field: its unit says all of it, and a range would be mapped onto the model's.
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
            let at = |i: usize| pair.get(i)?.as_f64();
            let measured = crate::lockstep::robot_env::measured(&part.kind, [field].into_iter());
            if measured.is_some() {
                return None;
            }
            Some((name, (at(0)?, at(1)?)))
        })
        .collect()
}

fn array_space(dtype: DType, shape: &[u32], bounds: Option<(f64, f64)>) -> SpaceSpec {
    let native = rlmesh_spaces::DType::from_name(dtype.name()).unwrap_or_default();
    let declared = bounds.filter(|_| matches!(dtype, DType::F32 | DType::F64));
    let typed = |low: Scalar, high: Scalar| {
        let bytes = |s| rlmesh_spaces::encode_scalars(&[s], native).unwrap_or_default();
        BoxBounds::TypedUniform(TypedUniformBounds {
            low: bytes(low),
            high: bytes(high),
        })
    };
    let bounds = match (declared, dtype) {
        (Some((low, high)), _) => BoxBounds::Uniform(UniformBounds { low, high }),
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
