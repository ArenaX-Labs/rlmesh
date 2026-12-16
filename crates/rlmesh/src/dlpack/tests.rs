use super::*;
use crate::ext::TensorExt;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

#[repr(C)]
struct Tracked {
    managed: DLManagedTensorVersioned,
    calls: Arc<AtomicUsize>,
    _export: DlpackTensor,
}

unsafe extern "C" fn tracked_deleter(ptr: *mut DLManagedTensorVersioned) {
    // SAFETY: tracked() allocated this repr(C) box, with managed first.
    let holder = unsafe { Box::from_raw(ptr.cast::<Tracked>()) };
    holder.calls.fetch_add(1, Ordering::SeqCst);
}

fn tracked(tensor: &Tensor) -> (NonNull<DLManagedTensorVersioned>, Arc<AtomicUsize>) {
    let export = tensor.to_dlpack(ToDlpackOptions::default()).unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let holder = Box::new(Tracked {
        managed: DLManagedTensorVersioned {
            version: DLPackVersion { major: 1, minor: 0 },
            manager_ctx: std::ptr::null_mut(),
            deleter: Some(tracked_deleter),
            flags: 1,
            // SAFETY: export owns the descriptor and stays in the holder.
            dl_tensor: unsafe { export.0.as_ref().dl_tensor },
        },
        calls: calls.clone(),
        _export: export,
    });
    (NonNull::new(Box::into_raw(holder).cast()).unwrap(), calls)
}

#[test]
fn all_dtypes_copy_in_and_release_producer_once() {
    for dtype in DType::ALL {
        let bytes = vec![1; crate::ext::dtype_size(dtype) * 6];
        let tensor = Tensor::new(&bytes, &[2, 3], dtype).unwrap();
        let (ptr, calls) = tracked(&tensor);
        // SAFETY: tracked produces a valid exclusively owned descriptor.
        let imported = unsafe { Tensor::from_dlpack(ptr) }.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(imported, tensor);
        assert_ne!(imported.buffer().as_ptr(), tensor.buffer().as_ptr());
        drop(tensor);
        assert_eq!(imported.tobytes(), bytes);
        drop(imported);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(dtype_from_dlpack(dlpack_type(dtype).unwrap()), Some(dtype));
    }
}

#[test]
fn exports_keep_source_storage_and_layout_alive() {
    let storage = Storage::from_vec((0..24).collect());
    let tensor = Tensor::from_storage(storage, DType::Int32, &[2, 2], Some(&[3, 2]), 0).unwrap();
    assert_eq!(tensor.strides(), vec![12, 8]);
    let bytes = tensor.tobytes();
    let original_ptr = tensor.buffer().as_ptr();
    let shared = tensor.to_dlpack(ToDlpackOptions::default()).unwrap();
    let copied = tensor
        .to_dlpack(ToDlpackOptions {
            copy: true,
            dl_device: Some((1, 0)),
        })
        .unwrap();
    drop(tensor);
    // SAFETY: both exports own live descriptors and metadata arrays.
    unsafe {
        let dl = shared.0.as_ref();
        assert_eq!(dl.flags, 1);
        assert_eq!(dl.dl_tensor.data.cast_const().cast::<u8>(), original_ptr);
        assert_eq!(std::slice::from_raw_parts(dl.dl_tensor.strides, 2), &[3, 2]);
        assert_eq!(copied.0.as_ref().flags, 2);
        assert_ne!(
            copied.0.as_ref().dl_tensor.data.cast_const().cast::<u8>(),
            original_ptr
        );
        let from_shared = Tensor::from_dlpack(shared.into_raw()).unwrap();
        let from_copy = Tensor::from_dlpack(copied.into_raw()).unwrap();
        assert_eq!(from_shared.tobytes(), bytes);
        assert_eq!(from_copy.tobytes(), bytes);
        assert_eq!(from_shared.strides(), vec![8, 4]);
    }
}

#[test]
fn copying_export_is_writable_and_isolated() {
    let tensor = Tensor::new(&[1, 2, 3, 4], &[4], DType::Uint8).unwrap();
    let copy = tensor
        .to_dlpack(ToDlpackOptions {
            copy: true,
            ..Default::default()
        })
        .unwrap();
    // SAFETY: a copying export is exclusively owned and writable. No
    // Rust slice into its fresh storage exists during this write.
    unsafe {
        *copy.0.as_ref().dl_tensor.data.cast::<u8>() = 42;
    }
    assert_eq!(tensor.tobytes(), vec![1, 2, 3, 4]);
    // SAFETY: copy transfers a live uniquely owned descriptor.
    let imported = unsafe { Tensor::from_dlpack(copy.into_raw()) }.unwrap();
    assert_eq!(imported.tobytes(), vec![42, 2, 3, 4]);
}

#[test]
fn failed_import_leaves_ownership_with_caller() {
    let tensor = Tensor::new(&[0; 24], &[2, 3], DType::Float32).unwrap();
    for case in 0..10 {
        let (mut ptr, calls) = tracked(&tensor);
        // SAFETY: we own this descriptor. Each malformed field is either
        // rejected before data access, or describes an empty tensor.
        unsafe {
            let dl = &mut ptr.as_mut().dl_tensor;
            let mut dims = [i64::MAX, 3];
            let mut strides = [i64::MAX, 1];
            match case {
                0 => ptr.as_mut().version.major = 2,
                1 => dl.device.device_type = 2,
                2 => dl.dtype.lanes = 2,
                3 => dl.ndim = -1,
                4 => dl.shape = std::ptr::null_mut(),
                5 => dl.data = std::ptr::null_mut(),
                6 => dl.shape = dims.as_mut_ptr(),
                7 => dl.strides = strides.as_mut_ptr(),
                8 => dl.byte_offset = u64::MAX,
                _ => {
                    dims[0] = -1;
                    dl.shape = dims.as_mut_ptr();
                }
            }
            let err = Tensor::from_dlpack(ptr).unwrap_err();
            assert_eq!(err.class(), crate::ErrorClass::ValueError);
            assert_eq!(calls.load(Ordering::SeqCst), 0, "case {case}");
            drop(DlpackTensor::from_raw(ptr));
            assert_eq!(calls.load(Ordering::SeqCst), 1, "case {case}");
        }
    }
}

#[test]
fn negative_zero_and_null_strides_and_byte_offsets() {
    let source = Tensor::new(&[0, 1, 2, 3, 4, 5], &[2, 3], DType::Uint8).unwrap();
    for (strides, offset, expected) in [
        (Some([3, -1]), 2, vec![2, 1, 0, 5, 4, 3]),
        (Some([0, 1]), 1, vec![1, 2, 3, 1, 2, 3]),
        (None, 0, vec![0, 1, 2, 3, 4, 5]),
    ] {
        let (mut ptr, calls) = tracked(&source);
        let mut strides = strides;
        // SAFETY: each modified layout only addresses bytes in source;
        // strides stays alive during import, which consumes the holder.
        unsafe {
            ptr.as_mut().dl_tensor.strides = strides
                .as_mut()
                .map_or(std::ptr::null_mut(), |s| s.as_mut_ptr());
            ptr.as_mut().dl_tensor.byte_offset = offset;
            let imported = Tensor::from_dlpack(ptr).unwrap();
            assert_eq!(imported.tobytes(), expected);
            assert_eq!(imported.strides(), vec![3, 1]);
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }
}

#[test]
fn scalar_and_empty_null_data_imports() {
    for shape in [&[][..], &[0, 3][..]] {
        let source = Tensor::zeros(shape, DType::Int64).unwrap();
        let (mut ptr, calls) = tracked(&source);
        // SAFETY: NULL metadata for scalars and NULL data for empty
        // tensors are valid; neither is dereferenced during import.
        unsafe {
            if shape.is_empty() {
                ptr.as_mut().dl_tensor.shape = std::ptr::null_mut();
                ptr.as_mut().dl_tensor.strides = std::ptr::null_mut();
            } else {
                ptr.as_mut().dl_tensor.data = std::ptr::null_mut();
            }
            assert_eq!(Tensor::from_dlpack(ptr).unwrap(), source);
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }
}

#[test]
fn unsupported_export_device_and_defaults() {
    let options = ToDlpackOptions::default();
    assert_eq!(options.dl_device, None);
    assert!(!options.copy);
    let source = Tensor::new(&[], &[0], DType::Bool).unwrap();
    assert_eq!(source.dlpack_device(), (1, 0));
    for device in [(2, 0), (1, 1)] {
        let result = source.to_dlpack(ToDlpackOptions {
            dl_device: Some(device),
            ..Default::default()
        });
        assert_eq!(result.err().unwrap().class(), crate::ErrorClass::ValueError);
    }
}

#[test]
fn exported_owner_drop_releases_shared_storage() {
    let tensor = Tensor::new(&[1, 2], &[2], DType::Uint8).unwrap();
    let (ptr, calls) = tracked(&tensor);
    // SAFETY: tracked gives exclusive ownership; Drop calls its deleter.
    let owned = unsafe { DlpackTensor::from_raw(ptr) };
    drop(tensor);
    drop(owned);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}
