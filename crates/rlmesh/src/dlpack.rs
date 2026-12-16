//! Shared DLPack ABI and ownership. Only this module dereferences producers'
//! pointers; the Python layer handles capsule negotiation and naming.
#![allow(unsafe_code)]

use std::ffi::c_void;
use std::ptr::NonNull;

use crate::{DType, Error, Result, Tensor, ToDlpackOptions};
use rlmesh_spaces::Storage;

pub use rlmesh_spaces::DLPackType;

/// Map a facade dtype to its DLPack triple.
pub fn dlpack_type(dtype: DType) -> Option<DLPackType> {
    rlmesh_spaces::dlpack_type(dtype.to_core())
}

/// Parse a supported scalar DLPack triple.
pub fn dtype_from_dlpack(dtype: DLPackType) -> Option<DType> {
    rlmesh_spaces::dtype_from_dlpack(dtype).map(DType::from_core)
}

/// DLPack device descriptor (`kDLCPU = 1`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DLDevice {
    /// DLPack device type code (1 for CPU).
    pub device_type: i32,
    /// Device index (0 for CPU).
    pub device_id: i32,
}

/// DLPack element type descriptor.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DLDataType {
    /// DLPack scalar kind code.
    pub code: u8,
    /// Width of one scalar in bits.
    pub bits: u8,
    /// Number of vector lanes (1 for scalar dtypes).
    pub lanes: u16,
}

/// A borrowed DLPack tensor view. Strides are in **elements**, unlike
/// [`Tensor::strides`], which returns bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DLTensor {
    /// Base allocation pointer; add byte_offset to find the first element.
    pub data: *mut c_void,
    /// Device holding the data.
    pub device: DLDevice,
    /// Number of dimensions.
    pub ndim: i32,
    /// Element type descriptor.
    pub dtype: DLDataType,
    /// Array of ndim dimension lengths.
    pub shape: *mut i64,
    /// Array of ndim element strides; NULL means C-contiguous.
    pub strides: *mut i64,
    /// Offset from data to the first element, in bytes.
    pub byte_offset: u64,
}

/// Legacy capsule layout, used only by the Python binding.
#[repr(C)]
pub struct DLManagedTensor {
    /// Borrowed layout and element data, valid until the deleter runs.
    pub dl_tensor: DLTensor,
    /// Opaque producer context; consumers must leave it untouched.
    pub manager_ctx: *mut c_void,
    /// Optional producer callback, invoked once by the owner.
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

/// DLPack protocol version.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DLPackVersion {
    /// Major protocol version.
    pub major: u32,
    /// Minor protocol version.
    pub minor: u32,
}

/// DLPack 1.0 managed tensor layout. Ownership passes through `deleter`.
#[repr(C)]
pub struct DLManagedTensorVersioned {
    /// Protocol version describing this managed tensor.
    pub version: DLPackVersion,
    /// Opaque producer context; consumers must leave it untouched.
    pub manager_ctx: *mut c_void,
    /// Optional producer callback, invoked once by the owner.
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensorVersioned)>,
    /// DLPack flag bits: READ_ONLY = 1 and IS_COPIED = 2.
    pub flags: u64,
    /// Borrowed layout and element data, valid until the deleter runs.
    pub dl_tensor: DLTensor,
}

/// Owns a versioned DLPack export and invokes its deleter exactly once on
/// drop. Use [`Self::into_raw`] to transfer ownership to a consumer.
pub struct DlpackTensor(NonNull<DLManagedTensorVersioned>);

impl DlpackTensor {
    /// Give ownership to a consumer without calling the deleter.
    pub fn into_raw(self) -> NonNull<DLManagedTensorVersioned> {
        let ptr = self.0;
        std::mem::forget(self);
        ptr
    }

    /// Take back ownership, for example after a failed import.
    ///
    /// # Safety
    /// `ptr` must be a live, exclusively owned managed tensor whose deleter
    /// may be called once. No other owner may invoke it after this call.
    pub unsafe fn from_raw(ptr: NonNull<DLManagedTensorVersioned>) -> Self {
        Self(ptr)
    }
}

impl Drop for DlpackTensor {
    fn drop(&mut self) {
        // SAFETY: construction requires exclusive ownership of this live
        // managed tensor, and into_raw suppresses Drop on ownership transfer.
        unsafe {
            if let Some(deleter) = self.0.as_ref().deleter {
                deleter(self.0.as_ptr());
            }
        }
    }
}

impl Tensor {
    /// Copy a versioned CPU DLPack tensor into fresh contiguous storage.
    ///
    /// # Safety
    /// `obj` must point to a live, exclusively owned managed tensor. Its
    /// shape/stride arrays must be readable for `ndim` entries and all
    /// described element addresses must be readable, initialized CPU bytes
    /// for the duration of the call. The producer must not mutate them
    /// concurrently. The deleter must be valid to call once on success.
    pub unsafe fn from_dlpack(obj: NonNull<DLManagedTensorVersioned>) -> Result<Tensor> {
        // SAFETY: the caller guarantees a live descriptor and its metadata.
        unsafe {
            let managed = obj.as_ref();
            if managed.version.major > 1 {
                return Err(Error::invalid_argument(format!(
                    "unsupported DLPack major version {}",
                    managed.version.major
                )));
            }
            let tensor = copy_dl_tensor(&managed.dl_tensor)?;
            if let Some(deleter) = managed.deleter {
                deleter(obj.as_ptr());
            }
            Ok(tensor)
        }
    }

    /// Export a DLPack 1.0 tensor, sharing read-only storage by default. A copying export
    /// owns fresh writable storage.
    pub fn to_dlpack(&self, options: ToDlpackOptions) -> Result<DlpackTensor> {
        if let Some(device) = options.dl_device
            && device != self.dlpack_device()
        {
            return Err(Error::invalid_argument(format!(
                "cannot export to device {device:?}; only CPU (1, 0) is supported"
            )));
        }
        let tensor = self;
        let ndim = i32::try_from(tensor.ndim())
            .map_err(|_| Error::invalid_argument("DLPack tensor rank overflows i32"))?;
        let ty = dlpack_type(tensor.dtype()).expect("all facade dtypes support DLPack");
        let strides = match tensor.core().strides().filter(|_| !options.copy) {
            Some(strides) => strides.to_vec(),
            None => {
                let mut strides = vec![0; tensor.ndim()];
                let mut stride = 1i64;
                for (out, &dim) in strides.iter_mut().zip(tensor.core().shape()).rev() {
                    *out = stride;
                    stride = stride
                        .checked_mul(dim)
                        .ok_or_else(|| Error::invalid_argument("DLPack tensor strides overflow"))?;
                }
                strides
            }
        };
        let (data, storage, copy) = if options.copy {
            let bytes = tensor.tobytes();
            let capacity = bytes
                .len()
                .checked_add(63)
                .ok_or_else(|| Error::invalid_argument("DLPack copy size overflows usize"))?;
            let mut copy = Vec::with_capacity(capacity);
            let offset = (64 - copy.as_ptr() as usize % 64) % 64;
            copy.resize(offset, 0);
            copy.extend_from_slice(&bytes);
            let data = copy.as_mut_ptr().wrapping_add(offset).cast::<c_void>();
            (data, None, Some(copy))
        } else {
            let storage = tensor.core().storage().clone();
            let data = storage.as_slice()[tensor.core().byte_offset()..].as_ptr() as *mut c_void;
            (data, Some(storage), None)
        };
        let mut holder = Box::new(ExportHolder {
            managed: DLManagedTensorVersioned {
                version: DLPackVersion { major: 1, minor: 0 },
                manager_ctx: std::ptr::null_mut(),
                deleter: Some(versioned_deleter),
                flags: if options.copy { 2 } else { 1 },
                dl_tensor: DLTensor {
                    data,
                    device: DLDevice {
                        device_type: 1,
                        device_id: 0,
                    },
                    ndim,
                    dtype: DLDataType {
                        code: ty.code,
                        bits: ty.bits,
                        lanes: ty.lanes,
                    },
                    shape: std::ptr::null_mut(),
                    strides: std::ptr::null_mut(),
                    byte_offset: 0,
                },
            },
            _storage: storage,
            _copy: copy,
            shape: tensor.core().shape().to_vec(),
            strides,
        });
        holder.managed.dl_tensor.shape = holder.shape.as_mut_ptr();
        holder.managed.dl_tensor.strides = holder.strides.as_mut_ptr();
        holder.managed.manager_ctx = (&raw mut *holder).cast();
        let ptr = NonNull::new(Box::into_raw(holder).cast()).expect("Box is non-null");
        Ok(DlpackTensor(ptr))
    }

    /// The DLPack device `(kDLCPU, 0)`.
    pub fn dlpack_device(&self) -> (i32, i32) {
        (1, 0)
    }
}

#[repr(C)]
struct ExportHolder {
    managed: DLManagedTensorVersioned,
    _storage: Option<Storage>,
    _copy: Option<Vec<u8>>,
    shape: Vec<i64>,
    strides: Vec<i64>,
}

unsafe extern "C" fn versioned_deleter(managed: *mut DLManagedTensorVersioned) {
    if !managed.is_null() {
        // SAFETY: to_dlpack allocated this repr(C) holder with managed at
        // offset zero; the consumer owns the sole right to call its deleter.
        unsafe { drop(Box::from_raw(managed.cast::<ExportHolder>())) };
    }
}

#[repr(C)]
struct LegacyHolder {
    managed: DLManagedTensor,
    _versioned: DlpackTensor,
}

/// Adapt an owned versioned export for Python's legacy capsule protocol.
pub fn export_legacy(export: DlpackTensor) -> NonNull<DLManagedTensor> {
    // SAFETY: export owns a live descriptor, kept alive by the new holder.
    let dl_tensor = unsafe { export.0.as_ref().dl_tensor };
    let holder = Box::new(LegacyHolder {
        managed: DLManagedTensor {
            dl_tensor,
            manager_ctx: std::ptr::null_mut(),
            deleter: Some(legacy_deleter),
        },
        _versioned: export,
    });
    NonNull::new(Box::into_raw(holder).cast()).expect("Box is non-null")
}

unsafe extern "C" fn legacy_deleter(managed: *mut DLManagedTensor) {
    if !managed.is_null() {
        // SAFETY: export_legacy allocates this holder with managed at offset
        // zero. Dropping its versioned owner releases the storage once.
        unsafe { drop(Box::from_raw(managed.cast::<LegacyHolder>())) };
    }
}

/// Copy and consume a legacy Python capsule descriptor on success only.
///
/// # Safety
/// The pointer and ownership requirements are those of [`Tensor::from_dlpack`].
pub unsafe fn import_legacy(obj: NonNull<DLManagedTensor>) -> Result<Tensor> {
    // SAFETY: caller guarantees live, exclusively owned descriptor and data.
    unsafe {
        let managed = obj.as_ref();
        let tensor = copy_dl_tensor(&managed.dl_tensor)?;
        if let Some(deleter) = managed.deleter {
            deleter(obj.as_ptr());
        }
        Ok(tensor)
    }
}

unsafe fn copy_dl_tensor(dl: &DLTensor) -> Result<Tensor> {
    let invalid = Error::invalid_argument;
    if dl.device.device_type != 1 {
        return Err(invalid(format!(
            "only CPU DLPack tensors are supported, got device type {}",
            dl.device.device_type
        )));
    }
    let dtype = dtype_from_dlpack(DLPackType {
        code: dl.dtype.code,
        bits: dl.dtype.bits,
        lanes: dl.dtype.lanes,
    })
    .ok_or_else(|| {
        invalid(format!(
            "unsupported DLPack dtype (code={}, bits={}, lanes={})",
            dl.dtype.code, dl.dtype.bits, dl.dtype.lanes
        ))
    })?;
    if dl.ndim < 0 {
        return Err(invalid("DLPack tensor has negative ndim".to_owned()));
    }
    let ndim = dl.ndim as usize;
    if ndim > isize::MAX as usize / std::mem::size_of::<i64>() {
        return Err(invalid("DLPack metadata size overflows isize".to_owned()));
    }
    if ndim > 0 && dl.shape.is_null() {
        return Err(invalid("DLPack tensor has a null shape".to_owned()));
    }
    // SAFETY: the caller guarantees readable metadata arrays; don't form a
    // slice from NULL even for rank zero.
    let shape = if ndim == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(dl.shape, ndim) }
    };
    let shape: Vec<usize> = shape
        .iter()
        .map(|&dim| {
            usize::try_from(dim)
                .map_err(|_| invalid("DLPack tensor has a negative dimension".to_owned()))
        })
        .collect::<Result<_>>()?;
    let overflow = || invalid("DLPack tensor size or strides overflow".to_owned());
    let numel = if shape.contains(&0) {
        0
    } else {
        shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .ok_or_else(overflow)?
    };
    let itemsize = crate::ext::dtype_size(dtype);
    let nbytes = numel
        .checked_mul(itemsize)
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(overflow)?;
    if numel == 0 {
        return Tensor::new(&[], &shape, dtype);
    }
    if dl.data.is_null() {
        return Err(invalid("DLPack tensor has null data".to_owned()));
    }
    let mut strides = vec![0isize; ndim];
    if dl.strides.is_null() {
        let mut stride = itemsize;
        for (out, &dim) in strides.iter_mut().zip(&shape).rev() {
            *out = isize::try_from(stride).map_err(|_| overflow())?;
            stride = stride.checked_mul(dim).ok_or_else(overflow)?;
        }
    } else {
        // SAFETY: caller guarantees ndim readable entries when non-null.
        let elements = unsafe { std::slice::from_raw_parts(dl.strides, ndim) };
        for (out, &stride) in strides.iter_mut().zip(elements) {
            *out = isize::try_from(stride)
                .ok()
                .and_then(|s| s.checked_mul(itemsize as isize))
                .ok_or_else(overflow)?;
        }
    }
    let mut min = 0isize;
    let mut max = 0isize;
    for (&dim, &stride) in shape.iter().zip(&strides) {
        let extent = isize::try_from(dim - 1)
            .ok()
            .and_then(|d| d.checked_mul(stride))
            .ok_or_else(overflow)?;
        min = min.checked_add(extent.min(0)).ok_or_else(overflow)?;
        max = max.checked_add(extent.max(0)).ok_or_else(overflow)?;
    }
    max.checked_sub(min)
        .and_then(|n| n.checked_add(itemsize as isize))
        .ok_or_else(overflow)?;
    let byte_offset = usize::try_from(dl.byte_offset)
        .ok()
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(overflow)?;
    // SAFETY: caller guarantees every described element is readable. The
    // checked extents ensure no stride calculation or slice size overflows.
    let base = unsafe { dl.data.cast::<u8>().add(byte_offset) };
    let mut expected = itemsize;
    let contiguous = shape.iter().zip(&strides).rev().all(|(&dim, &stride)| {
        let matches = dim == 1 || stride == expected as isize;
        expected *= dim;
        matches
    });
    if contiguous {
        // SAFETY: a contiguous descriptor covers nbytes initialized bytes
        // from base, and nbytes was checked against isize::MAX above.
        return Tensor::new(
            unsafe { std::slice::from_raw_parts(base, nbytes) },
            &shape,
            dtype,
        );
    }
    let mut data = Vec::with_capacity(nbytes);
    let mut index = vec![0usize; ndim];
    for _ in 0..numel {
        let offset: isize = index
            .iter()
            .zip(&strides)
            .map(|(&i, &s)| i as isize * s)
            .sum();
        // SAFETY: validated extents bound this offset, and the caller owns
        // the initialized itemsize bytes at this element address.
        unsafe {
            data.extend_from_slice(std::slice::from_raw_parts(base.offset(offset), itemsize));
        }
        for axis in (0..ndim).rev() {
            index[axis] += 1;
            if index[axis] < shape[axis] {
                break;
            }
            index[axis] = 0;
        }
    }
    crate::ext::TensorExt::from_vec(data, &shape, dtype)
}

#[cfg(test)]
mod tests;
