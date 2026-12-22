#![allow(unsafe_code)]
use std::fmt::Write as _;

use std::sync::{Arc, OnceLock};

use rlmesh::{Metadata, Value};

use super::tensor::{RLMeshTensor, tensor_ref};
use crate::abi::status::{CapiError, RLMeshStatus, guard, guard_ptr, guard_value};
use crate::codec::RLMeshBytes;
use crate::space_handle::RLMeshStr;

#[derive(Clone)]
pub struct RLMeshValue(Arc<Node>);
struct Node {
    value: Value,
    children: OnceLock<Vec<RLMeshValue>>,
}

impl RLMeshValue {
    pub(crate) fn new(value: Value) -> Self {
        Self(Arc::new(Node {
            value,
            children: OnceLock::new(),
        }))
    }
    pub(crate) fn value(&self) -> &Value {
        &self.0.value
    }
    fn children(&self) -> &[RLMeshValue] {
        self.0.children.get_or_init(|| match self.value() {
            Value::List(items) | Value::Tuple(items) => {
                items.iter().cloned().map(Self::new).collect()
            }
            Value::Dict(map) => map.values().cloned().map(Self::new).collect(),
            _ => Vec::new(),
        })
    }
}

#[repr(i32)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RLMeshValueKind {
    Invalid = 0,
    None = 1,
    Bool = 2,
    Int = 3,
    Float = 4,
    Text = 5,
    Bytes = 6,
    Tensor = 7,
    List = 8,
    Tuple = 9,
    Dict = 10,
}

pub(crate) unsafe fn value_ref<'a>(value: *const RLMeshValue) -> Result<&'a Value, CapiError> {
    Ok(unsafe {
        // SAFETY: the FFI contract supplies live handles and writable output storage.
        handle_ref(value)
    }?
    .value())
}
unsafe fn handle_ref<'a>(value: *const RLMeshValue) -> Result<&'a RLMeshValue, CapiError> {
    unsafe { value.as_ref() }.ok_or_else(|| CapiError::invalid_arg("null value"))
}

#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_value_kind(value: *const RLMeshValue) -> RLMeshValueKind {
    use rlmesh::ValueKind as K;
    guard_value(RLMeshValueKind::Invalid, || {
        match unsafe {
            // SAFETY: the FFI contract supplies live handles and writable output storage.
            value_ref(value)
        }
        .map(Value::kind)
        {
            Ok(K::None) => RLMeshValueKind::None,
            Ok(K::Bool) => RLMeshValueKind::Bool,
            Ok(K::Int) => RLMeshValueKind::Int,
            Ok(K::Float) => RLMeshValueKind::Float,
            Ok(K::Text) => RLMeshValueKind::Text,
            Ok(K::Bytes) => RLMeshValueKind::Bytes,
            Ok(K::Tensor) => RLMeshValueKind::Tensor,
            Ok(K::List) => RLMeshValueKind::List,
            Ok(K::Tuple) => RLMeshValueKind::Tuple,
            Ok(K::Dict) => RLMeshValueKind::Dict,
            _ => RLMeshValueKind::Invalid,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_value_clone(value: *const RLMeshValue) -> *mut RLMeshValue {
    guard_ptr(|| {
        Ok(Box::into_raw(Box::new(
            unsafe {
                // SAFETY: the FFI contract supplies live handles and writable output storage.
                handle_ref(value)
            }?
            .clone(),
        )))
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_value_equals(a: *const RLMeshValue, b: *const RLMeshValue) -> bool {
    guard_value(false, || {
        match (
            unsafe {
                /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
                value_ref(a)
            },
            unsafe {
                /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
                value_ref(b)
            },
        ) {
            (Ok(a), Ok(b)) => a == b,
            _ => false,
        }
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_value_free(value: *mut RLMeshValue) {
    guard_value((), || {
        if !value.is_null() {
            drop(unsafe { Box::from_raw(value) });
        }
    });
}

pub(crate) fn into_handle(value: Value) -> *mut RLMeshValue {
    Box::into_raw(Box::new(RLMeshValue::new(value)))
}
fn output(out: *mut *mut RLMeshValue, value: Value) -> Result<(), CapiError> {
    if out.is_null() {
        return Err(CapiError::invalid_arg("null out"));
    }
    unsafe {
        /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
        write_out(out, into_handle(value))
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_value_none(out: *mut *mut RLMeshValue) -> RLMeshStatus {
    guard(|| output(out, Value::None))
}
macro_rules! scalar {
    ($ctor:ident, $read:ident, $ty:ty, $variant:ident, $access:ident) => {
        #[unsafe(no_mangle)]
        pub extern "C" fn $ctor(v: $ty, out: *mut *mut RLMeshValue) -> RLMeshStatus {
            guard(|| output(out, Value::$variant(v)))
        }
        #[unsafe(no_mangle)]
        pub extern "C" fn $read(value: *const RLMeshValue, out: *mut $ty) -> RLMeshStatus {
            guard(|| unsafe {
                // SAFETY: the FFI contract supplies live handles and writable output storage.
                write_out(out, value_ref(value)?.$access()?)
            })
        }
    };
}
scalar!(rlmesh_value_bool, rlmesh_value_as_bool, bool, Bool, as_bool);
scalar!(rlmesh_value_int, rlmesh_value_as_int, i64, Int, as_int);
scalar!(
    rlmesh_value_float,
    rlmesh_value_as_float,
    f64,
    Float,
    as_float
);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_value_text(
    v: RLMeshStr,
    out: *mut *mut RLMeshValue,
) -> RLMeshStatus {
    guard(|| output(out, Value::Text(unsafe { v.read("text") }?.to_owned())))
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_value_as_text(
    value: *const RLMeshValue,
    out: *mut RLMeshStr,
) -> RLMeshStatus {
    guard(|| unsafe {
        /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
        write_out(out, RLMeshStr::borrowed(value_ref(value)?.as_text()?))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_value_bytes(
    data: *const u8,
    len: usize,
    out: *mut *mut RLMeshValue,
) -> RLMeshStatus {
    guard(|| {
        output(
            out,
            Value::Bytes(unsafe { crate::spaces::slice_arg(data, len, "bytes") }?.to_vec()),
        )
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_value_as_bytes(
    value: *const RLMeshValue,
    out_data: *mut *const u8,
    out_len: *mut usize,
) -> RLMeshStatus {
    guard(|| {
        let bytes = unsafe {
            // SAFETY: the FFI contract supplies live handles and writable output storage.
            value_ref(value)
        }?
        .as_bytes()?;
        if out_data.is_null() || out_len.is_null() {
            return Err(CapiError::invalid_arg("null out"));
        }
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(out_data, bytes.as_ptr())
        }?;
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(out_len, bytes.len())
        }
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_value_tensor(
    tensor: *const RLMeshTensor,
    out: *mut *mut RLMeshValue,
) -> RLMeshStatus {
    guard(|| {
        output(
            out,
            Value::Tensor(
                unsafe {
                    // SAFETY: the FFI contract supplies live handles and writable output storage.
                    tensor_ref(tensor)
                }?
                .clone(),
            ),
        )
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_value_as_tensor(
    value: *const RLMeshValue,
    out: *mut *mut RLMeshTensor,
) -> RLMeshStatus {
    guard(|| {
        super::tensor::output(
            out,
            unsafe {
                // SAFETY: the FFI contract supplies live handles and writable output storage.
                value_ref(value)
            }?
            .as_tensor()?
            .clone(),
        )
    })
}

unsafe fn items(items: *const *const RLMeshValue, n: usize) -> Result<Vec<RLMeshValue>, CapiError> {
    unsafe { crate::spaces::slice_arg(items, n, "items") }?
        .iter()
        .map(|&p| {
            unsafe {
                // SAFETY: the FFI contract supplies live handles and writable output storage.
                handle_ref(p)
            }
            .cloned()
        })
        .collect()
}
fn composite(
    out: *mut *mut RLMeshValue,
    value: Value,
    children: Vec<RLMeshValue>,
) -> Result<(), CapiError> {
    if out.is_null() {
        return Err(CapiError::invalid_arg("null out"));
    }
    let handle = RLMeshValue::new(value);
    let _ = handle.0.children.set(children);
    unsafe {
        /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
        write_out(out, Box::into_raw(Box::new(handle)))
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_value_list(
    items_: *const *mut RLMeshValue,
    n: usize,
    out: *mut *mut RLMeshValue,
) -> RLMeshStatus {
    guard(|| {
        let children = unsafe { items(items_.cast(), n) }?;
        composite(
            out,
            Value::List(children.iter().map(|v| v.value().clone()).collect()),
            children,
        )
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_value_tuple(
    items_: *const *mut RLMeshValue,
    n: usize,
    out: *mut *mut RLMeshValue,
) -> RLMeshStatus {
    guard(|| {
        let children = unsafe { items(items_.cast(), n) }?;
        composite(
            out,
            Value::Tuple(children.iter().map(|v| v.value().clone()).collect()),
            children,
        )
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_value_dict(
    keys: *const RLMeshStr,
    values: *const *mut RLMeshValue,
    n: usize,
    out: *mut *mut RLMeshValue,
) -> RLMeshStatus {
    guard(|| {
        let keys = unsafe { crate::spaces::slice_arg(keys, n, "keys") }?;
        let children = unsafe { items(values.cast(), n) }?;
        let mut map = Metadata::new();
        let mut handles = Vec::<(String, RLMeshValue)>::new();
        for (key, child) in keys.iter().zip(children) {
            let key = unsafe { key.read("dict key") }?;
            map.insert(key, child.value().clone());
            if let Some((_, existing)) = handles.iter_mut().find(|(k, _)| k == key) {
                *existing = child;
            } else {
                handles.push((key.to_owned(), child));
            }
        }
        composite(
            out,
            Value::Dict(map),
            handles.into_iter().map(|(_, v)| v).collect(),
        )
    })
}
fn show(value: &Value, out: &mut String) -> std::fmt::Result {
    fn all<'a>(
        [open, close]: [char; 2],
        items: impl Iterator<Item = (Option<&'a str>, &'a Value)>,
        out: &mut String,
    ) -> std::fmt::Result {
        out.push(open);
        for (index, (key, item)) in items.enumerate() {
            if index > 0 {
                out.push_str(", ");
            }
            if let Some(key) = key {
                write!(out, "{key:?}: ")?;
            }
            show(item, out)?;
        }
        out.push(close);
        Ok(())
    }
    match value {
        Value::None => out.write_str("null"),
        Value::Bool(v) => write!(out, "{v}"),
        Value::Int(v) => write!(out, "{v}"),
        Value::Float(v) => write!(out, "{v:?}"),
        Value::Text(v) => write!(out, "{v:?}"),
        Value::Bytes(v) => write!(out, "<{} bytes>", v.len()),
        Value::Tensor(v) => write!(out, "{v}"),
        Value::List(v) => all(['[', ']'], v.iter().map(|v| (None, v)), out),
        Value::Tuple(v) => all(['(', ')'], v.iter().map(|v| (None, v)), out),
        Value::Dict(v) => all(['{', '}'], v.iter().map(|(k, v)| (Some(k), v)), out),
        _ => write!(out, "<{:?}>", value.kind()),
    }
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_value_repr(
    value: *const RLMeshValue,
    out: *mut RLMeshBytes,
) -> RLMeshStatus {
    guard(|| {
        let mut text = String::new();
        let value = unsafe {
            /* SAFETY: the FFI caller supplies a live input handle for this call. */
            value_ref(value)
        }?;
        show(value, &mut text).map_err(|error| CapiError::invalid_arg(error.to_string()))?;
        crate::ffi::bytes(out, text)
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_value_len(value: *const RLMeshValue, out: *mut usize) -> RLMeshStatus {
    guard(|| {
        let len = match unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            value_ref(value)
        }? {
            Value::List(v) | Value::Tuple(v) => v.len(),
            Value::Dict(v) => v.len(),
            _ => return Err(CapiError::type_error("value is not a list, tuple or dict")),
        };
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(out, len)
        }
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_value_get(
    value: *const RLMeshValue,
    i: usize,
    out: *mut *const RLMeshValue,
) -> RLMeshStatus {
    guard(|| {
        let handle = unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            handle_ref(value)
        }?;
        if !matches!(handle.value(), Value::List(_) | Value::Tuple(_)) {
            return Err(CapiError::type_error("value is not a list or tuple"));
        }
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(
                out,
                handle
                    .children()
                    .get(i)
                    .map_or(std::ptr::null(), std::ptr::from_ref),
            )
        }
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_value_dict_key_at(
    value: *const RLMeshValue,
    i: usize,
    out: *mut RLMeshStr,
) -> RLMeshStatus {
    guard(|| {
        let key = unsafe {
            // SAFETY: the FFI contract supplies live handles and writable output storage.
            value_ref(value)
        }?
        .as_dict()?
        .keys()
        .nth(i);
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(
                out,
                key.map_or(
                    RLMeshStr {
                        data: std::ptr::null(),
                        len: 0,
                    },
                    RLMeshStr::borrowed,
                ),
            )
        }
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_value_dict_value_at(
    value: *const RLMeshValue,
    i: usize,
    out: *mut *const RLMeshValue,
) -> RLMeshStatus {
    guard(|| {
        let handle = unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            handle_ref(value)
        }?;
        handle.value().as_dict()?;
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(
                out,
                handle
                    .children()
                    .get(i)
                    .map_or(std::ptr::null(), std::ptr::from_ref),
            )
        }
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_value_dict_get(
    value: *const RLMeshValue,
    key: RLMeshStr,
    out: *mut *const RLMeshValue,
) -> RLMeshStatus {
    guard(|| {
        let handle = unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            handle_ref(value)
        }?;
        let map = handle.value().as_dict()?;
        let key = unsafe { key.read("dict key") }?;
        let child = map
            .keys()
            .position(|k| k == key)
            .map(|i| &handle.children()[i]);
        unsafe {
            /* SAFETY: the FFI caller supplies live input handles and valid writable output storage for this call. */
            write_out(out, child.map_or(std::ptr::null(), std::ptr::from_ref))
        }
    })
}

pub(crate) unsafe fn write_out<T>(out: *mut T, value: T) -> Result<(), CapiError> {
    if out.is_null() {
        return Err(CapiError::invalid_arg("null out"));
    }
    // SAFETY: the caller supplies writable storage; ptr::write never reads it.
    unsafe { out.write(value) };
    Ok(())
}
