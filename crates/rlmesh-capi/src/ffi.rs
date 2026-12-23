#![allow(unsafe_code)]
use crate::abi::status::{
    CapiError, callback_message, callback_recoverable, error_of_class, take_callback_class,
};
use crate::border::{Handle, Out};
use crate::codec::RLMeshBytes;
use crate::value::handle::RLMeshValue;
use rlmesh::{Error, Metadata, Value};
use std::ffi::{CStr, CString, c_char};
use std::time::Duration;

pub(crate) unsafe fn text(ptr: *const c_char) -> Result<Option<String>, CapiError> {
    if ptr.is_null() {
        return Ok(None);
    }
    Ok(Some(
        unsafe { CStr::from_ptr(ptr) }
            .to_str()
            .map_err(|_| CapiError::invalid_arg("text must be UTF-8"))?
            .to_owned(),
    ))
}
/// The text lent to C, up to its first NUL.
pub(crate) fn lent_text(text: &str) -> CString {
    let end = text.find('\0').unwrap_or(text.len());
    CString::new(&text[..end]).expect("cut at the first NUL")
}
/// `out` is written only when the text is present.
pub(crate) fn optional_bytes(
    out_has: Out<bool>,
    out: Out<RLMeshBytes>,
    text: Option<&str>,
) -> Result<(), CapiError> {
    out.check()?;
    out_has.check()?;
    if let Some(text) = text {
        bytes(out, text.to_owned())?;
    }
    out_has.write(text.is_some())
}
/// NULL is none given.
pub(crate) unsafe fn suites(
    names: *const *const c_char,
    len: usize,
) -> Result<Option<rlmesh::PairSuites>, CapiError> {
    if names.is_null() {
        return if len == 0 {
            Ok(None)
        } else {
            Err(CapiError::invalid_arg("null suites"))
        };
    }
    let mut parsed = Vec::with_capacity(len);
    let refused = |err: &dyn std::fmt::Display| CapiError::invalid_arg(format!("suites: {err}"));
    for &name in unsafe { crate::spaces::slice_arg(names, len, "suites") }? {
        let name = unsafe { text(name) }?.ok_or_else(|| CapiError::invalid_arg("null suite"))?;
        parsed.push(rlmesh::PairSuite::parse(&name).map_err(|err| refused(&err))?);
    }
    rlmesh::PairSuites::new(parsed)
        .map(Some)
        .map_err(|err| refused(&err))
}
pub(crate) fn dict(value: Handle<RLMeshValue>) -> Result<Option<Metadata>, CapiError> {
    Ok(value
        .get()
        .map(|value| value.value().as_dict().cloned())
        .transpose()?)
}
pub(crate) fn bytes(out: Out<RLMeshBytes>, text: String) -> Result<(), CapiError> {
    out.write(RLMeshBytes::from_vec(text.into_bytes()))
}
pub(crate) fn duration(value: f64, name: &str) -> Result<Duration, CapiError> {
    Duration::try_from_secs_f64(value).map_err(|_| {
        CapiError::invalid_arg(format!(
            "{name} must be finite, non-negative and representable"
        ))
    })
}
/// An optional number of an options struct: any but 0 is given, and `has` gives a 0.
pub(crate) fn given<T: Default + PartialEq>(has: bool, value: T) -> Option<T> {
    (has || value != T::default()).then_some(value)
}
pub(crate) fn callback_error(kind: &str, status: i32) -> Error {
    let message = callback_message();
    let message = if message.is_empty() {
        crate::abi::status::failed_call_text(status)
            .unwrap_or_else(|| format!("callback failed with status {status}"))
    } else {
        message
    };
    if let Some(class) = take_callback_class() {
        return crate::abi::status::attach_callback_payload(error_of_class(class, &message));
    }
    let error = match (kind, callback_recoverable()) {
        ("hook" | "context", _) => Error::Internal(message),
        ("env", true) => Error::environment_recoverable(message),
        ("env", false) => Error::environment(message),
        (_, true) => Error::model_recoverable(message),
        (_, false) => Error::model(message),
    };
    crate::abi::status::attach_callback_payload(error)
}
pub(crate) fn callback_result(kind: &str, status: i32) -> rlmesh::Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(callback_error(kind, status))
    }
}
pub(crate) unsafe fn take(ptr: *mut RLMeshValue) -> Option<Value> {
    if ptr.is_null() {
        None
    } else {
        Some(unsafe { Box::from_raw(ptr) }.value().clone())
    }
}
pub(crate) fn info(value: Option<Value>) -> rlmesh::Result<Metadata> {
    value.map_or_else(|| Ok(Metadata::new()), |v| v.as_dict().cloned())
}
