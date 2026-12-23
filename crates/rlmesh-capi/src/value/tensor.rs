#![allow(unsafe_code)]

use super::dtype::{dtype_from_c, dtype_to_c};
use super::handle::{RLMeshValue, value_ref};
use crate::abi::status::{CapiError, RLMeshStatus, guard, guard_ptr, guard_value};
use crate::border::{Handle, Out};
use crate::bytes::RLMeshBytes;
use crate::spaces::slice_arg;
use rlmesh::{Tensor, Value};
use std::ffi::c_void;

pub struct RLMeshTensor(pub(crate) Tensor);
pub(crate) fn tensor_ref(tensor: &Handle<RLMeshTensor>) -> Result<&Tensor, CapiError> {
    Ok(&tensor.require("tensor")?.0)
}
pub(crate) fn output(out: Out<*mut RLMeshTensor>, tensor: Tensor) -> Result<(), CapiError> {
    out.give(RLMeshTensor(tensor))
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_tensor_new(
    buffer: *const c_void,
    buffer_len: usize,
    shape: *const usize,
    ndim: usize,
    dtype: i32,
    out: Out<*mut RLMeshTensor>,
) -> RLMeshStatus {
    guard(|| {
        let dtype =
            dtype_from_c(dtype).ok_or_else(|| CapiError::invalid_arg("invalid tensor dtype"))?;
        let buffer = unsafe { slice_arg(buffer.cast::<u8>(), buffer_len, "buffer") }?;
        let shape = unsafe { slice_arg(shape, ndim, "shape") }?;
        output(out, Tensor::new(buffer, shape, dtype)?)
    })
}
/// # Safety
/// `data` holds the elements of `shape`; `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_value_array(
    data: *const c_void,
    dtype: i32,
    shape: *const i64,
    shape_len: usize,
    out: Out<*mut RLMeshValue>,
) -> RLMeshStatus {
    guard(|| {
        out.check()?;
        let dtype =
            dtype_from_c(dtype).ok_or_else(|| CapiError::invalid_arg("invalid tensor dtype"))?;
        let shape = unsafe { slice_arg(shape, shape_len, "shape") }?
            .iter()
            .map(|&axis| usize::try_from(axis))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| CapiError::invalid_arg("a shape axis must not be negative"))?;
        let len = shape
            .iter()
            .try_fold(rlmesh::ext::dtype_size(dtype), |bytes, &axis| {
                bytes.checked_mul(axis)
            })
            .ok_or_else(|| CapiError::invalid_arg("shape is too large"))?;
        let data = unsafe { slice_arg(data.cast::<u8>(), len, "data") }?;
        let value = Value::Tensor(Tensor::new(data, &shape, dtype)?);
        out.give(RLMeshValue::new(value))
    })
}
/// # Safety
/// `value` is live and `data` has room for `count` elements of `dtype`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_value_read_array(
    value: Handle<RLMeshValue>,
    dtype: i32,
    data: *mut c_void,
    count: usize,
) -> RLMeshStatus {
    guard(|| {
        let dtype =
            dtype_from_c(dtype).ok_or_else(|| CapiError::invalid_arg("invalid tensor dtype"))?;
        let tensor = value_ref(&value)?.as_tensor()?;
        if tensor.dtype() != dtype || tensor.size() != count {
            return Err(CapiError::type_error(format!(
                "expected {count} {} elements, got {} {}",
                dtype.as_str(),
                tensor.size(),
                tensor.dtype().as_str()
            )));
        }
        let bytes = tensor.tobytes();
        if !bytes.is_empty() {
            if data.is_null() {
                return Err(CapiError::invalid_arg("null data"));
            }
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), data.cast(), bytes.len()) };
        }
        Ok(())
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_tensor_clone(tensor: Handle<RLMeshTensor>) -> *mut RLMeshTensor {
    guard_ptr(|| {
        Ok(Box::into_raw(Box::new(RLMeshTensor(
            tensor_ref(&tensor)?.clone(),
        ))))
    })
}
crate::abi::free!(rlmesh_tensor_free, RLMeshTensor);
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_tensor_shape(
    tensor: Handle<RLMeshTensor>,
    out: Out<usize>,
    cap: usize,
    out_len: Out<usize>,
) -> RLMeshStatus {
    guard(|| out.copy_from(tensor_ref(&tensor)?.shape(), cap, out_len))
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_tensor_strides(
    tensor: Handle<RLMeshTensor>,
    out: Out<usize>,
    cap: usize,
    out_len: Out<usize>,
) -> RLMeshStatus {
    guard(|| out.copy_from(&tensor_ref(&tensor)?.strides(), cap, out_len))
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_tensor_dtype(tensor: Handle<RLMeshTensor>) -> i32 {
    guard_value(0, || {
        tensor_ref(&tensor).map_or(0, |t| dtype_to_c(t.dtype()))
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_tensor_device(tensor: Handle<RLMeshTensor>) -> i32 {
    guard_value(0, || tensor_ref(&tensor).map_or(0, |_| 1))
}
macro_rules! size_read {
    ($name:ident, $method:ident) => {
        #[unsafe(no_mangle)]
        pub extern "C" fn $name(tensor: Handle<RLMeshTensor>, out: Out<usize>) -> RLMeshStatus {
            guard(|| out.write(tensor_ref(&tensor)?.$method()))
        }
    };
}
size_read!(rlmesh_tensor_ndim, ndim);
size_read!(rlmesh_tensor_size, size);
size_read!(rlmesh_tensor_nbytes, nbytes);
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_tensor_buffer(
    tensor: Handle<RLMeshTensor>,
    out_data: Out<*const c_void>,
    out_len: Out<usize>,
) -> RLMeshStatus {
    guard(|| {
        let data = tensor_ref(&tensor)?.buffer();
        out_data.check()?;
        out_len.check()?;
        out_data.write(data.as_ptr().cast())?;
        out_len.write(data.len())
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_tensor_is_contiguous(tensor: Handle<RLMeshTensor>) -> bool {
    guard_value(false, || {
        tensor_ref(&tensor).is_ok_and(Tensor::is_contiguous)
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_tensor_reshape(
    tensor: Handle<RLMeshTensor>,
    shape: *const i64,
    ndim: usize,
    out: Out<*mut RLMeshTensor>,
) -> RLMeshStatus {
    guard(|| {
        output(
            out,
            tensor_ref(&tensor)?.reshape(unsafe { slice_arg(shape, ndim, "shape") }?)?,
        )
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_tensor_copy(
    tensor: Handle<RLMeshTensor>,
    out: Out<*mut RLMeshTensor>,
) -> RLMeshStatus {
    guard(|| output(out, tensor_ref(&tensor)?.copy()))
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_tensor_tobytes(
    tensor: Handle<RLMeshTensor>,
    out: Out<RLMeshBytes>,
) -> RLMeshStatus {
    guard(|| {
        out.check()?;
        out.write(RLMeshBytes::from_vec(tensor_ref(&tensor)?.tobytes()))
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_tensor_repr(
    tensor: Handle<RLMeshTensor>,
    out: Out<RLMeshBytes>,
) -> RLMeshStatus {
    guard(|| crate::ffi::bytes(out, tensor_ref(&tensor)?.to_string()))
}

#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_device_str(device: i32) -> *const std::ffi::c_char {
    if device == 1 {
        super::dtype::static_str("cpu")
    } else {
        std::ptr::null()
    }
}
