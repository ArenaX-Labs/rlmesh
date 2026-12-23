//! Values as JavaScript has them: numbers, strings, typed arrays, and objects and arrays of those.

use napi::bindgen_prelude::{
    Array, BigInt64Array, BigUint64Array, Float32Array, Float64Array, FromNapiValue, Int8Array,
    Int16Array, Int32Array, JsValue, Null, Object, ToNapiValue, TypedArray, TypedArrayType,
    Uint8Array, Uint16Array, Uint32Array, Unknown,
};
use napi::{Env, Result, ValueType, sys};
use rlmesh::spaces::{SpaceKind, SpaceSpec};
use rlmesh::{DType, Metadata, Tensor, Value};

use crate::errors::{core_err, invalid};

/// A value on its way to or from JavaScript. An array of numbers has no shape there, and gets it
/// back from its space ([`shaped`]).
pub struct Js(pub Value);

/// An object nested deeper than this is taken for one that contains itself.
const DEEPEST: usize = 32;

#[allow(
    unsafe_code,
    reason = "the trait's method is unsafe; each call passes on the live env it was given"
)]
impl ToNapiValue for Js {
    unsafe fn to_napi_value(env: sys::napi_env, value: Self) -> Result<sys::napi_value> {
        match value.0 {
            Value::None => unsafe { Null::to_napi_value(env, Null) },
            Value::Bool(b) => unsafe { bool::to_napi_value(env, b) },
            Value::Int(n) => unsafe { i64::to_napi_value(env, n) },
            Value::Float(x) => unsafe { f64::to_napi_value(env, x) },
            Value::Text(text) => unsafe { String::to_napi_value(env, text) },
            Value::Bytes(bytes) => unsafe { Uint8Array::to_napi_value(env, bytes.into()) },
            Value::Tensor(tensor) => unsafe { typed_array(env, &tensor) },
            Value::List(items) | Value::Tuple(items) => {
                let items: Vec<Js> = items.into_iter().map(Js).collect();
                unsafe { Vec::to_napi_value(env, items) }
            }
            Value::Dict(entries) => {
                let mut object = Object::new(&Env::from_raw(env))?;
                for (name, value) in entries {
                    object.set(name, Js(value))?;
                }
                unsafe { Object::to_napi_value(env, object) }
            }
            other => Err(invalid(format!(
                "a {:?} has no form in JavaScript",
                other.kind()
            ))),
        }
    }
}

macro_rules! numbers {
    ($bytes:expr, $number:ty) => {
        $bytes
            .chunks_exact(size_of::<$number>())
            .map(|b| <$number>::from_le_bytes(b.try_into().unwrap_or_default()))
            .collect::<Vec<$number>>()
    };
}

/// # Safety
/// `env` is a live Node-API env.
#[allow(unsafe_code, reason = "it hands `env` to napi's own conversions")]
unsafe fn typed_array(env: sys::napi_env, tensor: &Tensor) -> Result<sys::napi_value> {
    let bytes = tensor.tobytes();
    macro_rules! array {
        ($array:ident, $number:ty) => {
            unsafe { $array::to_napi_value(env, $array::new(numbers!(bytes, $number))) }
        };
    }
    match tensor.dtype() {
        DType::Bool | DType::Uint8 => unsafe {
            Uint8Array::to_napi_value(env, Uint8Array::new(bytes))
        },
        DType::Int8 => array!(Int8Array, i8),
        DType::Uint16 => array!(Uint16Array, u16),
        DType::Int16 => array!(Int16Array, i16),
        DType::Uint32 => array!(Uint32Array, u32),
        DType::Int32 => array!(Int32Array, i32),
        DType::Uint64 => array!(BigUint64Array, u64),
        DType::Int64 => array!(BigInt64Array, i64),
        DType::Float32 => array!(Float32Array, f32),
        DType::Float64 => array!(Float64Array, f64),
        DType::Float16 => {
            let wide = numbers!(bytes, u16)
                .into_iter()
                .map(|bits| half::f16::from_bits(bits).to_f32());
            unsafe { Float32Array::to_napi_value(env, Float32Array::new(wide.collect())) }
        }
        other => Err(invalid(format!("a tensor of {}", other.as_str()))),
    }
}

#[allow(
    unsafe_code,
    reason = "the trait's method is unsafe; it only wraps the value it was given"
)]
impl FromNapiValue for Js {
    unsafe fn from_napi_value(env: sys::napi_env, value: sys::napi_value) -> Result<Self> {
        let value = unsafe { Unknown::from_napi_value(env, value) }?;
        read(value, 0).map(Js)
    }
}

fn read(value: Unknown, depth: usize) -> Result<Value> {
    if depth > DEEPEST {
        return Err(invalid(
            "a value nested too deeply, or one that contains itself",
        ));
    }
    Ok(match value.get_type()? {
        ValueType::Undefined | ValueType::Null => Value::None,
        ValueType::Boolean => Value::Bool(bool::from_unknown(value)?),
        ValueType::Number => number(f64::from_unknown(value)?),
        ValueType::BigInt => Value::Int(i64::from_unknown(value)?),
        ValueType::String => Value::Text(String::from_unknown(value)?),
        ValueType::Object if value.is_typedarray()? => {
            Value::Tensor(tensor(&TypedArray::from_unknown(value)?)?)
        }
        ValueType::Object if value.is_array()? => {
            let items = Array::from_unknown(value)?;
            let item = |i| {
                read(
                    items.get::<Unknown>(i)?.ok_or_else(|| invalid("a hole"))?,
                    depth + 1,
                )
            };
            Value::List((0..items.len()).map(item).collect::<Result<_>>()?)
        }
        ValueType::Object => {
            let object = Object::from_unknown(value)?;
            let mut entries = Metadata::new();
            for name in Object::keys(&object)? {
                if let Some(value) = object.get::<Unknown>(&name)?
                    && value.get_type()? != ValueType::Undefined
                {
                    entries.insert(name, read(value, depth + 1)?);
                }
            }
            Value::Dict(entries)
        }
        other => return Err(invalid(format!("a {other} is not a value"))),
    })
}

fn number(x: f64) -> Value {
    const EXACT: f64 = 9_007_199_254_740_992.0;
    if x.fract() == 0.0 && x.abs() <= EXACT {
        Value::Int(x as i64)
    } else {
        Value::Float(x)
    }
}

fn tensor(array: &TypedArray) -> Result<Tensor> {
    let dtype = match array.typed_array_type {
        TypedArrayType::Uint8 | TypedArrayType::Uint8Clamped => DType::Uint8,
        TypedArrayType::Int8 => DType::Int8,
        TypedArrayType::Uint16 => DType::Uint16,
        TypedArrayType::Int16 => DType::Int16,
        TypedArrayType::Uint32 => DType::Uint32,
        TypedArrayType::Int32 => DType::Int32,
        TypedArrayType::BigUint64 => DType::Uint64,
        TypedArrayType::BigInt64 => DType::Int64,
        TypedArrayType::Float32 => DType::Float32,
        TypedArrayType::Float64 => DType::Float64,
        _ => return Err(invalid("a typed array of a kind with no dtype")),
    };
    let bytes: &[u8] = &array.arraybuffer;
    let elements = bytes.len() / rlmesh::ext::dtype_size(dtype);
    Tensor::new(bytes, &[elements], dtype).map_err(|err| core_err(&err))
}

/// `value` with the shapes and kinds of `space`. What does not match is left for the caller's own
/// check of the space.
pub fn shaped(space: &SpaceSpec, value: Value) -> Value {
    match value {
        Value::Tensor(flat) if space.kind() == SpaceKind::Box => {
            Value::Tensor(flat.reshape(space.shape()).unwrap_or(flat))
        }
        Value::List(items) if space.kind() == SpaceKind::Tuple => {
            let children = rlmesh::binding::tuple_spaces(space);
            let item = |(i, item)| match children.get(i) {
                Some(child) => shaped(child, item),
                None => item,
            };
            Value::List(items.into_iter().enumerate().map(item).collect())
        }
        Value::Dict(entries) => {
            let space = space.to_space();
            let Some(children) = space.as_dict() else {
                return Value::Dict(entries);
            };
            let mut out = Metadata::new();
            for (name, value) in entries {
                let value = match children.get(&name) {
                    Some(child) => shaped(child.spec(), value),
                    None => value,
                };
                out.insert(name, value);
            }
            Value::Dict(out)
        }
        other => other,
    }
}

/// How `actual` differs from the space a program wrote down, as one sentence. Entries of `actual` that
/// were not written down are no difference, and neither are bounds.
pub fn difference(path: &str, written: &SpaceSpec, actual: &SpaceSpec) -> Option<String> {
    if let (Some(written), Some(actual)) =
        (written.to_space().as_dict(), actual.to_space().as_dict())
    {
        return written.items().find_map(|(name, child)| {
            let path = format!("{path}.{name}");
            match actual.get(name) {
                Some(found) => difference(&path, child.spec(), found.spec()),
                None => Some(format!("{path} is not in the environment")),
            }
        });
    }
    let dtype = |s: &SpaceSpec| (s.kind() == SpaceKind::Box).then(|| s.dtype());
    let shape = |s: &SpaceSpec| (s.kind(), s.shape().to_vec(), dtype(s));
    let choices = |s: &SpaceSpec| s.to_space().as_discrete().map(|d| (d.n(), d.start()));
    (shape(written) != shape(actual) || choices(written) != choices(actual))
        .then(|| format!("{path} is {actual} in the environment, and {written} in the model"))
}
