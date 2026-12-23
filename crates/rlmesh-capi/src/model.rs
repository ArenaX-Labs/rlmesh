#![allow(unsafe_code)]
use crate::abi::status::RLMeshStatus;
use std::ffi::{CStr, c_char};

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_callback_set_error(message: *const c_char, recoverable: bool) {
    let message = if message.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(message) }
            .to_string_lossy()
            .into_owned()
    };
    crate::abi::status::store_last_error(&message, recoverable, RLMeshStatus::Model);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_callback_set_error_class(error_class: i32, message: *const c_char) {
    let message = if message.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(message) }
            .to_string_lossy()
            .into_owned()
    };
    crate::abi::status::store_last_error_class(&message, error_class);
}
