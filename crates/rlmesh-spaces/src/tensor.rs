mod dlpack;
mod storage;

pub use dlpack::{DLPackType, dlpack_type, dtype_from_dlpack};
pub use storage::Storage;

use std::borrow::Cow;

use bytes::Bytes;
use thiserror::Error;

use crate::dtype::{DType, dtype_size};

/// Device a tensor's storage lives on, mirroring DLPack's `DLDeviceType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
#[non_exhaustive]
pub enum Device {
    /// Host CPU memory (`kDLCPU`).
    Cpu = 1,
}

impl Device {
    /// Python's spelling of the device (`"cpu"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Device::Cpu => "cpu",
        }
    }
}

impl std::fmt::Display for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Errors raised by [`Tensor`] constructors and transformations.
#[derive(Error, Debug, Clone, PartialEq, Eq)]
pub enum TensorError {
    #[error("tensor dtype must be specified")]
    UnspecifiedDtype,
    #[error("negative dimension {0} in shape")]
    NegativeDim(i64),
    #[error("negative stride {0}")]
    NegativeStride(i64),
    #[error("strides rank {strides} does not match shape rank {shape}")]
    StrideRankMismatch { strides: usize, shape: usize },
    #[error("data is {actual} bytes but shape and dtype require exactly {expected}")]
    ByteLengthMismatch { expected: usize, actual: usize },
    #[error(
        "view requires {required} bytes at byte offset {byte_offset} but storage holds {available}"
    )]
    OutOfBounds {
        required: usize,
        byte_offset: usize,
        available: usize,
    },
    #[error("cannot reshape {from} elements into {to}")]
    NumelMismatch { from: usize, to: usize },
    #[error("reshape shape may contain at most one -1")]
    AmbiguousReshape,
    #[error("stack requires at least one tensor")]
    EmptyStack,
    #[error("stack requires uniform dtype and shape; tensor {index} differs")]
    StackMismatch { index: usize },
    #[error("cannot unstack a 0-dimensional tensor")]
    UnstackScalar,
    #[error("tensor size overflows usize")]
    Overflow,
}

/// C-contiguous (row-major) strides for `shape`, in element units.
pub fn contiguous_strides(shape: &[i64]) -> Vec<i64> {
    let mut strides = vec![0i64; shape.len()];
    let mut stride = 1i64;
    for (slot, dim) in strides.iter_mut().zip(shape).rev() {
        *slot = stride;
        stride *= *dim;
    }
    strides
}

/// An n-dimensional, immutable tensor backed by shared [`Storage`].
///
/// The layout follows DLPack: C-order shape, element-unit strides (`None` means
/// C-contiguous) and a byte offset into the storage. Constructors validate that every
/// addressable element falls inside the storage, so accessors never fail.
///
/// Equality is logical: dtype, shape and element bytes in C order, whatever the layout.
#[derive(Debug, Clone)]
pub struct Tensor {
    storage: Storage,
    dtype: DType,
    shape: Vec<i64>,
    strides: Option<Vec<i64>>,
    byte_offset: usize,
}

impl Tensor {
    /// Adopt `data` as a C-contiguous tensor without copying.
    pub fn from_vec(data: Vec<u8>, shape: Vec<i64>, dtype: DType) -> Result<Self, TensorError> {
        let expected = checked_nbytes(&shape, dtype)?;
        if data.len() != expected {
            return Err(TensorError::ByteLengthMismatch {
                expected,
                actual: data.len(),
            });
        }
        Self::from_storage(Storage::from_vec(data), dtype, shape, None, 0)
    }

    /// Copy `data` into a fresh 64-byte-aligned C-contiguous tensor.
    pub fn from_slice(data: &[u8], shape: &[i64], dtype: DType) -> Result<Self, TensorError> {
        let expected = checked_nbytes(shape, dtype)?;
        if data.len() != expected {
            return Err(TensorError::ByteLengthMismatch {
                expected,
                actual: data.len(),
            });
        }
        Self::from_storage(Storage::from_slice(data), dtype, shape.to_vec(), None, 0)
    }

    /// A C-contiguous tensor over `data`: shared without copying when it is 64-byte aligned,
    /// copied into a fresh 64-byte-aligned buffer otherwise.
    pub fn from_bytes(data: Bytes, shape: &[i64], dtype: DType) -> Result<Self, TensorError> {
        if !data.as_ptr().addr().is_multiple_of(storage::ALIGN) {
            return Self::from_slice(&data, shape, dtype);
        }
        let expected = checked_nbytes(shape, dtype)?;
        if data.len() != expected {
            return Err(TensorError::ByteLengthMismatch {
                expected,
                actual: data.len(),
            });
        }
        Self::from_storage(Storage::from_bytes(data), dtype, shape.to_vec(), None, 0)
    }

    /// A zero-filled, 64-byte-aligned C-contiguous tensor.
    pub fn zeros(shape: &[i64], dtype: DType) -> Result<Self, TensorError> {
        let nbytes = checked_nbytes(shape, dtype)?;
        Self::from_storage(Storage::zeroed(nbytes), dtype, shape.to_vec(), None, 0)
    }

    /// A tensor view over `storage` with full layout control.
    ///
    /// `strides` are in element units; `None` means C-contiguous. Dims and strides
    /// must be non-negative and every addressable element must fall inside the storage.
    pub fn from_storage(
        storage: Storage,
        dtype: DType,
        shape: Vec<i64>,
        strides: Option<Vec<i64>>,
        byte_offset: usize,
    ) -> Result<Self, TensorError> {
        if dtype == DType::Unspecified {
            return Err(TensorError::UnspecifiedDtype);
        }
        if let Some(strides) = &strides {
            if strides.len() != shape.len() {
                return Err(TensorError::StrideRankMismatch {
                    strides: strides.len(),
                    shape: shape.len(),
                });
            }
            for &stride in strides {
                if stride < 0 {
                    return Err(TensorError::NegativeStride(stride));
                }
            }
        }
        let required = required_bytes(&shape, strides.as_deref(), dtype)?;
        // Holds even for zero-element views: accessors slice `storage[byte_offset..]` unconditionally.
        if byte_offset > storage.len() || required > storage.len() - byte_offset {
            return Err(TensorError::OutOfBounds {
                required,
                byte_offset,
                available: storage.len(),
            });
        }
        Ok(Self {
            storage,
            dtype,
            shape,
            strides,
            byte_offset,
        })
    }

    /// Element data type.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Dimension sizes in C order.
    pub fn shape(&self) -> &[i64] {
        &self.shape
    }

    /// Explicit element-unit strides, or `None` when C-contiguous.
    pub fn strides(&self) -> Option<&[i64]> {
        self.strides.as_deref()
    }

    /// Element-unit strides, materializing the C-contiguous default.
    pub fn effective_strides(&self) -> Cow<'_, [i64]> {
        match &self.strides {
            Some(strides) => Cow::Borrowed(strides),
            None => Cow::Owned(contiguous_strides(&self.shape)),
        }
    }

    /// Offset in bytes from the start of the storage to the first element.
    pub fn byte_offset(&self) -> usize {
        self.byte_offset
    }

    /// Device the storage lives on.
    pub fn device(&self) -> Device {
        Device::Cpu
    }

    /// The shared backing storage.
    pub fn storage(&self) -> &Storage {
        &self.storage
    }

    /// Number of elements.
    pub fn numel(&self) -> usize {
        self.shape.iter().map(|&dim| dim as usize).product()
    }

    /// Logical size of the element data in bytes (`numel * dtype_size`).
    pub fn nbytes(&self) -> usize {
        self.numel() * dtype_size(self.dtype)
    }

    /// Whether elements are laid out C-contiguously.
    pub fn is_contiguous(&self) -> bool {
        let Some(strides) = &self.strides else {
            return true;
        };
        let mut expected = 1i64;
        for (&dim, &stride) in self.shape.iter().zip(strides).rev() {
            if dim == 0 {
                return true;
            }
            if dim != 1 {
                if stride != expected {
                    return false;
                }
                expected *= dim;
            }
        }
        true
    }

    /// A tensor with the same elements and a new shape.
    ///
    /// At most one dimension may be `-1`, inferred from the element count. Returns a
    /// zero-copy view when the layout is contiguous, and a contiguous copy otherwise.
    pub fn reshape(&self, shape: &[i64]) -> Result<Self, TensorError> {
        let shape = self.resolve_reshape_dims(shape)?;
        let to = checked_numel(&shape)?;
        let from = self.numel();
        if from != to {
            return Err(TensorError::NumelMismatch { from, to });
        }
        if self.is_contiguous() {
            Self::from_storage(
                self.storage.clone(),
                self.dtype,
                shape,
                None,
                self.byte_offset,
            )
        } else {
            let storage = Storage::aligned_with(self.nbytes(), |buf| self.gather_into(buf));
            Self::from_storage(storage, self.dtype, shape, None, 0)
        }
    }

    fn resolve_reshape_dims(&self, shape: &[i64]) -> Result<Vec<i64>, TensorError> {
        let wildcards = shape.iter().filter(|&&dim| dim == -1).count();
        if wildcards > 1 {
            return Err(TensorError::AmbiguousReshape);
        }
        if wildcards == 0 {
            return Ok(shape.to_vec());
        }
        let mut known = 1usize;
        for &dim in shape {
            if dim < -1 {
                return Err(TensorError::NegativeDim(dim));
            }
            if dim >= 0 {
                known = known
                    .checked_mul(dim as usize)
                    .ok_or(TensorError::Overflow)?;
            }
        }
        let from = self.numel();
        if known == 0 || !from.is_multiple_of(known) {
            return Err(TensorError::NumelMismatch { from, to: known });
        }
        let inferred = (from / known) as i64;
        Ok(shape
            .iter()
            .map(|&dim| if dim == -1 { inferred } else { dim })
            .collect())
    }

    /// The element bytes in C order.
    pub fn to_contiguous_bytes(&self) -> Cow<'_, [u8]> {
        if self.is_contiguous() {
            let start = self.byte_offset;
            return Cow::Borrowed(&self.storage.as_slice()[start..start + self.nbytes()]);
        }
        let mut out = Vec::with_capacity(self.nbytes());
        self.gather_into(&mut out);
        Cow::Owned(out)
    }

    /// Stack tensors of identical dtype and shape along a new leading axis: a view over their
    /// storage when they already lie side by side in it, as [`unstack`](Self::unstack) leaves
    /// them, and a 64-byte-aligned copy otherwise. The view keeps the whole of that storage
    /// alive, however little of it is stacked.
    pub fn stack(tensors: &[Tensor]) -> Result<Tensor, TensorError> {
        let Some(first) = tensors.first() else {
            return Err(TensorError::EmptyStack);
        };
        for (index, tensor) in tensors.iter().enumerate() {
            if tensor.dtype != first.dtype || tensor.shape != first.shape {
                return Err(TensorError::StackMismatch { index });
            }
        }
        let total = first
            .nbytes()
            .checked_mul(tensors.len())
            .ok_or(TensorError::Overflow)?;
        let mut shape = Vec::with_capacity(first.shape.len() + 1);
        shape.push(tensors.len() as i64);
        shape.extend_from_slice(&first.shape);
        if first.is_followed_by(&tensors[1..]) {
            let storage = first.storage.clone();
            return Self::from_storage(storage, first.dtype, shape, None, first.byte_offset);
        }
        let storage = Storage::aligned_with(total, |buf| {
            for tensor in tensors {
                match tensor.to_contiguous_bytes() {
                    Cow::Borrowed(bytes) => buf.extend_from_slice(bytes),
                    Cow::Owned(bytes) => buf.extend_from_slice(&bytes),
                }
            }
        });
        Self::from_storage(storage, first.dtype, shape, None, 0)
    }

    /// Whether `rest`, tensors of this one's shape, lie in its storage right after it, one
    /// behind the other, and it starts on a 64-byte boundary.
    fn is_followed_by(&self, rest: &[Tensor]) -> bool {
        let start = self.storage.as_slice().as_ptr().addr() + self.byte_offset;
        start.is_multiple_of(storage::ALIGN)
            && self.is_contiguous()
            && rest.iter().enumerate().all(|(index, tensor)| {
                tensor.is_contiguous()
                    && tensor.storage.ptr_eq(&self.storage)
                    && tensor.byte_offset == self.byte_offset + (index + 1) * self.nbytes()
            })
    }

    /// Split along axis 0 into zero-copy views sharing this storage.
    pub fn unstack(&self) -> Result<Vec<Tensor>, TensorError> {
        if self.shape.is_empty() {
            return Err(TensorError::UnstackScalar);
        }
        let count = self.shape[0] as usize;
        let inner_shape = &self.shape[1..];
        let strides = self.effective_strides();
        let outer_stride_bytes = strides[0] as usize * dtype_size(self.dtype);
        let inner_strides = self.strides.as_ref().map(|_| strides[1..].to_vec());
        (0..count)
            .map(|index| {
                Self::from_storage(
                    self.storage.clone(),
                    self.dtype,
                    inner_shape.to_vec(),
                    inner_strides.clone(),
                    self.byte_offset + index * outer_stride_bytes,
                )
            })
            .collect()
    }

    fn gather_into(&self, out: &mut Vec<u8>) {
        let itemsize = dtype_size(self.dtype);
        let strides = self.effective_strides();
        let data = &self.storage.as_slice()[self.byte_offset..];
        let mut index = vec![0usize; self.shape.len()];
        for _ in 0..self.numel() {
            let element: usize = index
                .iter()
                .zip(strides.iter())
                .map(|(&i, &stride)| i * stride as usize)
                .sum();
            let start = element * itemsize;
            out.extend_from_slice(&data[start..start + itemsize]);
            for axis in (0..index.len()).rev() {
                index[axis] += 1;
                if (index[axis] as i64) < self.shape[axis] {
                    break;
                }
                index[axis] = 0;
            }
        }
    }
}

impl PartialEq for Tensor {
    fn eq(&self, other: &Self) -> bool {
        self.dtype == other.dtype
            && self.shape == other.shape
            && self.to_contiguous_bytes() == other.to_contiguous_bytes()
    }
}

fn checked_numel(shape: &[i64]) -> Result<usize, TensorError> {
    let mut numel = 1usize;
    for &dim in shape {
        if dim < 0 {
            return Err(TensorError::NegativeDim(dim));
        }
        numel = numel
            .checked_mul(dim as usize)
            .ok_or(TensorError::Overflow)?;
    }
    Ok(numel)
}

fn checked_nbytes(shape: &[i64], dtype: DType) -> Result<usize, TensorError> {
    if dtype == DType::Unspecified {
        return Err(TensorError::UnspecifiedDtype);
    }
    checked_numel(shape)?
        .checked_mul(dtype_size(dtype))
        .ok_or(TensorError::Overflow)
}

fn required_bytes(
    shape: &[i64],
    strides: Option<&[i64]>,
    dtype: DType,
) -> Result<usize, TensorError> {
    let numel = checked_numel(shape)?;
    if numel == 0 {
        return Ok(0);
    }
    let itemsize = dtype_size(dtype);
    let Some(strides) = strides else {
        return numel.checked_mul(itemsize).ok_or(TensorError::Overflow);
    };
    let mut last_element = 0usize;
    for (&dim, &stride) in shape.iter().zip(strides) {
        let span = (dim as usize - 1)
            .checked_mul(stride as usize)
            .ok_or(TensorError::Overflow)?;
        last_element = last_element
            .checked_add(span)
            .ok_or(TensorError::Overflow)?;
    }
    last_element
        .checked_add(1)
        .ok_or(TensorError::Overflow)?
        .checked_mul(itemsize)
        .ok_or(TensorError::Overflow)
}

#[cfg(test)]
mod tests;
