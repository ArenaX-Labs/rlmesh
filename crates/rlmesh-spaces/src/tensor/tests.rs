use proptest::prelude::*;

use super::*;
use super::{Storage, Tensor, contiguous_strides};
use crate::dtype::{DType, dtype_size};

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn test_from_vec_adopts_and_validates_length() {
    let tensor = Tensor::from_vec(f32_bytes(&[1.0, 2.0, 3.0]), vec![3], DType::Float32)
        .expect("valid tensor");
    assert_eq!(tensor.shape(), &[3]);
    assert_eq!(tensor.numel(), 3);
    assert_eq!(tensor.nbytes(), 12);
    assert!(tensor.is_contiguous());
    assert_eq!(tensor.strides(), None);
    assert_eq!(tensor.effective_strides().as_ref(), &[1]);
    assert_eq!(tensor.device(), Device::Cpu);

    assert_eq!(
        Tensor::from_vec(vec![0u8; 11], vec![3], DType::Float32),
        Err(TensorError::ByteLengthMismatch {
            expected: 12,
            actual: 11
        })
    );
}

#[test]
fn test_constructor_rejects_invalid_inputs() {
    assert_eq!(
        Tensor::from_vec(vec![], vec![2], DType::Unspecified),
        Err(TensorError::UnspecifiedDtype)
    );
    assert_eq!(
        Tensor::from_vec(vec![], vec![-1], DType::Float32),
        Err(TensorError::NegativeDim(-1))
    );
    assert_eq!(
        Tensor::from_storage(
            Storage::zeroed(8),
            DType::Float32,
            vec![2],
            Some(vec![1, 1]),
            0
        ),
        Err(TensorError::StrideRankMismatch {
            strides: 2,
            shape: 1
        })
    );
    assert_eq!(
        Tensor::from_storage(
            Storage::zeroed(8),
            DType::Float32,
            vec![2],
            Some(vec![-1]),
            0
        ),
        Err(TensorError::NegativeStride(-1))
    );
    assert_eq!(
        Tensor::from_storage(Storage::zeroed(8), DType::Float32, vec![3], None, 0),
        Err(TensorError::OutOfBounds {
            required: 12,
            byte_offset: 0,
            available: 8
        })
    );
    assert_eq!(
        Tensor::from_storage(
            Storage::zeroed(12),
            DType::Float32,
            vec![2],
            Some(vec![3]),
            0
        ),
        Err(TensorError::OutOfBounds {
            required: 16,
            byte_offset: 0,
            available: 12
        })
    );
    assert_eq!(
        Tensor::from_vec(vec![], vec![i64::MAX, i64::MAX], DType::Float32),
        Err(TensorError::Overflow)
    );
}

#[test]
fn test_zeros_is_aligned_and_zero_filled() {
    let tensor = Tensor::zeros(&[4, 4], DType::Int32).expect("valid tensor");
    assert_eq!(tensor.nbytes(), 64);
    assert!(tensor.to_contiguous_bytes().iter().all(|&b| b == 0));
    assert_eq!(tensor.storage().as_slice().as_ptr() as usize % 64, 0);
}

#[test]
fn test_scalar_tensor() {
    let tensor =
        Tensor::from_slice(&1.0f64.to_le_bytes(), &[], DType::Float64).expect("valid tensor");
    assert_eq!(tensor.shape(), &[] as &[i64]);
    assert_eq!(tensor.numel(), 1);
    assert_eq!(tensor.to_contiguous_bytes().as_ref(), 1.0f64.to_le_bytes());
}

#[test]
fn test_reshape_contiguous_is_view() {
    let tensor = Tensor::from_slice(
        &f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        &[2, 3],
        DType::Float32,
    )
    .expect("valid tensor");
    let reshaped = tensor.reshape(&[3, 2]).expect("valid reshape");
    assert!(reshaped.storage().ptr_eq(tensor.storage()));
    assert_eq!(reshaped.shape(), &[3, 2]);
    assert_eq!(reshaped.byte_offset(), tensor.byte_offset());
    assert_eq!(
        tensor.reshape(&[4, 2]),
        Err(TensorError::NumelMismatch { from: 6, to: 8 })
    );
}

#[test]
fn test_reshape_infers_one_dimension() {
    let tensor = Tensor::zeros(&[2, 3, 4], DType::Uint8).expect("valid tensor");

    let inferred = tensor.reshape(&[2, -1, 3]).expect("valid reshape");
    assert_eq!(inferred.shape(), &[2, 4, 3]);
    assert!(inferred.storage().ptr_eq(tensor.storage()));

    let flat = tensor.reshape(&[-1]).expect("valid reshape");
    assert_eq!(flat.shape(), &[24]);

    assert_eq!(
        tensor.reshape(&[-1, -1]),
        Err(TensorError::AmbiguousReshape)
    );
    assert_eq!(
        tensor.reshape(&[-1, 5]),
        Err(TensorError::NumelMismatch { from: 24, to: 5 })
    );
    assert_eq!(tensor.reshape(&[-2, 4]), Err(TensorError::NegativeDim(-2)));
}

#[test]
fn test_reshape_inference_on_empty_tensors() {
    let empty = Tensor::zeros(&[0, 3], DType::Float32).expect("valid tensor");

    let inferred = empty.reshape(&[-1, 3]).expect("valid reshape");
    assert_eq!(inferred.shape(), &[0, 3]);

    assert_eq!(
        empty.reshape(&[0, -1]),
        Err(TensorError::NumelMismatch { from: 0, to: 0 })
    );
}

#[test]
fn test_reshape_strided_copies() {
    let storage = Storage::from_slice(&f32_bytes(&[1.0, 3.0, 2.0, 4.0]));
    let tensor = Tensor::from_storage(storage, DType::Float32, vec![2, 2], Some(vec![1, 2]), 0)
        .expect("valid tensor");
    assert!(!tensor.is_contiguous());

    let reshaped = tensor.reshape(&[4]).expect("valid reshape");
    assert!(!reshaped.storage().ptr_eq(tensor.storage()));
    assert!(reshaped.is_contiguous());
    assert_eq!(
        reshaped.to_contiguous_bytes().as_ref(),
        f32_bytes(&[1.0, 2.0, 3.0, 4.0]).as_slice()
    );
}

#[test]
fn test_to_contiguous_bytes_borrows_when_contiguous() {
    let tensor = Tensor::from_slice(&f32_bytes(&[1.0, 2.0]), &[2], DType::Float32).expect("valid");
    assert!(matches!(tensor.to_contiguous_bytes(), Cow::Borrowed(_)));

    let storage = Storage::from_slice(&f32_bytes(&[1.0, 2.0, 3.0, 4.0]));
    let strided = Tensor::from_storage(storage, DType::Float32, vec![2], Some(vec![2]), 0)
        .expect("valid tensor");
    assert!(!strided.is_contiguous());
    let gathered = strided.to_contiguous_bytes();
    assert!(matches!(gathered, Cow::Owned(_)));
    assert_eq!(gathered.as_ref(), f32_bytes(&[1.0, 3.0]).as_slice());
}

#[test]
fn test_strided_gather_multi_dimensional() {
    let values: Vec<f32> = (0..12).map(|v| v as f32).collect();
    let storage = Storage::from_slice(&f32_bytes(&values));
    let view = Tensor::from_storage(storage, DType::Float32, vec![3, 2], Some(vec![4, 2]), 0)
        .expect("valid tensor");
    assert_eq!(
        view.to_contiguous_bytes().as_ref(),
        f32_bytes(&[0.0, 2.0, 4.0, 6.0, 8.0, 10.0]).as_slice()
    );
}

#[test]
fn test_stack_and_unstack_roundtrip() {
    let tensors: Vec<Tensor> = (0..3)
        .map(|i| {
            Tensor::from_slice(
                &f32_bytes(&[i as f32, i as f32 + 0.5]),
                &[2],
                DType::Float32,
            )
            .expect("valid tensor")
        })
        .collect();

    let stacked = Tensor::stack(&tensors).expect("valid stack");
    assert_eq!(stacked.shape(), &[3, 2]);
    assert!(stacked.is_contiguous());
    assert_eq!(stacked.storage().as_slice().as_ptr() as usize % 64, 0);

    let views = stacked.unstack().expect("valid unstack");
    assert_eq!(views.len(), 3);
    for (index, (view, original)) in views.iter().zip(&tensors).enumerate() {
        assert!(view.storage().ptr_eq(stacked.storage()));
        assert_eq!(view.byte_offset(), index * 8);
        assert_eq!(view, original);
    }
}

#[test]
fn stacking_views_that_lie_side_by_side_from_an_aligned_start_copies_nothing() {
    let batch = Tensor::from_slice(&(0..=255).collect::<Vec<u8>>(), &[4, 64], DType::Uint8)
        .expect("valid tensor");
    let lanes = batch.unstack().expect("valid unstack");
    let copied = |lanes: &[Tensor]| {
        let stacked = Tensor::stack(lanes).expect("valid stack");
        let expected: Vec<u8> = lanes
            .iter()
            .flat_map(|lane| lane.to_contiguous_bytes().into_owned())
            .collect();
        assert_eq!(*stacked.to_contiguous_bytes(), *expected);
        !stacked.storage().ptr_eq(batch.storage())
    };
    assert!(!copied(&lanes));
    assert!(!copied(&lanes[1..3]));
    assert!(
        copied(&[lanes[1].clone(), lanes[0].clone()]),
        "out of order"
    );
    assert!(copied(&[lanes[0].clone(), lanes[2].clone()]), "a gap");
    assert!(copied(&[lanes[0].clone(), lanes[0].clone()]), "repeated");
    let halves = batch.reshape(&[8, 32]).expect("valid reshape");
    let halves = halves.unstack().expect("valid unstack");
    assert!(!copied(&halves[2..5]));
    assert!(copied(&halves[1..5]), "an unaligned start");
    let other = Tensor::from_slice(&[7; 64], &[64], DType::Uint8).expect("valid tensor");
    assert!(copied(&[lanes[0].clone(), other]), "another storage");
}

#[test]
fn test_stack_rejects_empty_and_mismatched() {
    assert_eq!(Tensor::stack(&[]), Err(TensorError::EmptyStack));

    let a = Tensor::zeros(&[2], DType::Float32).expect("valid tensor");
    let b = Tensor::zeros(&[3], DType::Float32).expect("valid tensor");
    let c = Tensor::zeros(&[2], DType::Int32).expect("valid tensor");
    assert_eq!(
        Tensor::stack(&[a.clone(), b]),
        Err(TensorError::StackMismatch { index: 1 })
    );
    assert_eq!(
        Tensor::stack(&[a, c]),
        Err(TensorError::StackMismatch { index: 1 })
    );
}

#[test]
fn test_unstack_scalar_fails() {
    let scalar = Tensor::zeros(&[], DType::Float32).expect("valid tensor");
    assert_eq!(scalar.unstack(), Err(TensorError::UnstackScalar));
}

#[test]
fn test_partial_eq_is_logical() {
    let storage = Storage::from_slice(&f32_bytes(&[1.0, 2.0, 3.0, 4.0]));
    let strided = Tensor::from_storage(storage, DType::Float32, vec![2], Some(vec![2]), 0)
        .expect("valid tensor");
    let contiguous =
        Tensor::from_slice(&f32_bytes(&[1.0, 3.0]), &[2], DType::Float32).expect("valid");
    assert_eq!(strided, contiguous);

    let other_dtype = Tensor::from_slice(&[0u8; 2], &[2], DType::Uint8).expect("valid");
    let same_bytes = Tensor::from_slice(&[0u8; 2], &[2], DType::Int8).expect("valid");
    assert_ne!(other_dtype, same_bytes);

    let flat = Tensor::zeros(&[4], DType::Float32).expect("valid");
    let square = Tensor::zeros(&[2, 2], DType::Float32).expect("valid");
    assert_ne!(flat, square);
}

#[test]
fn test_view_with_byte_offset() {
    let storage = Storage::from_slice(&f32_bytes(&[1.0, 2.0, 3.0, 4.0]));
    let tail =
        Tensor::from_storage(storage, DType::Float32, vec![2], None, 8).expect("valid tensor");
    assert_eq!(
        tail.to_contiguous_bytes().as_ref(),
        f32_bytes(&[3.0, 4.0]).as_slice()
    );
    assert_eq!(tail.byte_offset(), 8);
}

#[test]
fn test_empty_view_offset_must_stay_inside_storage() {
    let storage = Storage::zeroed(8);
    assert_eq!(
        Tensor::from_storage(storage.clone(), DType::Float32, vec![0], None, 9),
        Err(TensorError::OutOfBounds {
            required: 0,
            byte_offset: 9,
            available: 8
        })
    );
    let at_end =
        Tensor::from_storage(storage, DType::Float32, vec![0], None, 8).expect("valid empty view");
    assert!(at_end.to_contiguous_bytes().is_empty());
}

#[test]
fn test_empty_tensor() {
    let tensor = Tensor::zeros(&[0, 3], DType::Float32).expect("valid tensor");
    assert_eq!(tensor.numel(), 0);
    assert_eq!(tensor.nbytes(), 0);
    assert!(tensor.is_contiguous());
    assert!(tensor.to_contiguous_bytes().is_empty());
    let views = tensor.unstack().expect("valid unstack");
    assert!(views.is_empty());
}

#[test]
fn test_contiguous_strides_table() {
    assert_eq!(contiguous_strides(&[]), Vec::<i64>::new());
    assert_eq!(contiguous_strides(&[5]), vec![1]);
    assert_eq!(contiguous_strides(&[2, 3]), vec![3, 1]);
    assert_eq!(contiguous_strides(&[2, 3, 4]), vec![12, 4, 1]);
    assert_eq!(contiguous_strides(&[0, 3]), vec![3, 1]);
}

#[test]
fn test_explicit_contiguous_strides_detected() {
    let storage = Storage::from_slice(&f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
    let tensor = Tensor::from_storage(storage, DType::Float32, vec![2, 3], Some(vec![3, 1]), 0)
        .expect("valid tensor");
    assert!(tensor.is_contiguous());
    assert!(matches!(tensor.to_contiguous_bytes(), Cow::Borrowed(_)));
}

fn concrete_dtype() -> impl Strategy<Value = DType> {
    prop::sample::select(
        DType::ALL
            .into_iter()
            .filter(|&dtype| dtype != DType::Unspecified)
            .collect::<Vec<_>>(),
    )
}

fn shape() -> impl Strategy<Value = Vec<i64>> {
    prop::collection::vec(0i64..=6, 0..=4)
}

fn tensor_parts() -> impl Strategy<Value = (DType, Vec<i64>, Vec<u8>)> {
    (concrete_dtype(), shape()).prop_flat_map(|(dtype, shape)| {
        let numel: usize = shape.iter().map(|&dim| dim as usize).product();
        let nbytes = numel * dtype_size(dtype);
        prop::collection::vec(any::<u8>(), nbytes)
            .prop_map(move |data| (dtype, shape.clone(), data))
    })
}

proptest! {
    #[test]
    fn prop_reshape_preserves_bytes((dtype, shape, data) in tensor_parts()) {
        let tensor = Tensor::from_vec(data.clone(), shape, dtype).expect("valid parts");
        let numel = tensor.numel() as i64;

        let flat = tensor.reshape(&[numel]).expect("flatten");
        prop_assert!(flat.storage().ptr_eq(tensor.storage()));
        let flat_bytes = flat.to_contiguous_bytes();
        prop_assert_eq!(flat_bytes.as_ref(), data.as_slice());

        if numel > 0 {
            let inferred = tensor.reshape(&[-1]).expect("infer");
            prop_assert_eq!(inferred.shape(), &[numel]);
            let inferred_bytes = inferred.to_contiguous_bytes();
            prop_assert_eq!(inferred_bytes.as_ref(), data.as_slice());
        }
    }

    #[test]
    fn prop_stack_unstack_roundtrip(
        (dtype, shape, data) in tensor_parts(),
        count in 1usize..=4,
    ) {
        let item = Tensor::from_vec(data, shape, dtype).expect("valid parts");
        let items: Vec<Tensor> = (0..count).map(|_| item.clone()).collect();

        let stacked = Tensor::stack(&items).expect("stack");
        prop_assert_eq!(stacked.numel(), item.numel() * count);

        let views = stacked.unstack().expect("unstack");
        prop_assert_eq!(views.len(), count);
        for view in &views {
            prop_assert!(view.storage().ptr_eq(stacked.storage()));
            prop_assert_eq!(view, &item);
        }
    }

    #[test]
    fn prop_strided_view_matches_reference(
        dtype in concrete_dtype(),
        dims in prop::collection::vec(1i64..=5, 1..=3),
        keep in prop::collection::vec(1u32..=100, 3),
    ) {
        let numel: usize = dims.iter().map(|&dim| dim as usize).product();
        let item = dtype_size(dtype);
        let data: Vec<u8> = (0..numel * item).map(|index| index as u8).collect();
        let storage = Storage::from_slice(&data);

        let base_strides = contiguous_strides(&dims);
        let view_shape: Vec<i64> = dims
            .iter()
            .zip(&keep)
            .map(|(&dim, &fraction)| 1 + (dim - 1) * i64::from(fraction) / 100)
            .collect();

        let view = Tensor::from_storage(
            storage,
            dtype,
            view_shape.clone(),
            Some(base_strides.clone()),
            0,
        )
        .expect("valid view");

        let mut expected = Vec::new();
        let mut index = vec![0i64; view_shape.len()];
        let count: usize = view_shape.iter().map(|&dim| dim as usize).product();
        for _ in 0..count {
            let element: i64 = index
                .iter()
                .zip(&base_strides)
                .map(|(&position, &stride)| position * stride)
                .sum();
            let start = element as usize * item;
            expected.extend_from_slice(&data[start..start + item]);
            for axis in (0..index.len()).rev() {
                index[axis] += 1;
                if index[axis] < view_shape[axis] {
                    break;
                }
                index[axis] = 0;
            }
        }

        let gathered = view.to_contiguous_bytes();
        prop_assert_eq!(gathered.as_ref(), expected.as_slice());
    }
}

#[test]
fn test_from_bytes_shares_an_aligned_buffer_and_copies_an_unaligned_one() {
    let source = Tensor::from_slice(
        &(0..130).map(|i| i as u8).collect::<Vec<_>>(),
        &[130],
        DType::Uint8,
    )
    .unwrap();
    let held = Holder(source.storage().clone());
    let whole = bytes::Bytes::from_owner(held);
    assert_eq!(whole.as_ptr().addr() % 64, 0);

    let shared = Tensor::from_bytes(whole.slice(..128), &[2, 64], DType::Uint8).unwrap();
    assert_eq!(shared.storage().as_slice().as_ptr(), whole.as_ptr());
    assert_eq!(shared.to_contiguous_bytes().as_ref(), &whole[..128]);

    let later = Tensor::from_bytes(whole.slice(64..128), &[64], DType::Uint8).unwrap();
    assert_eq!(later.storage().as_slice().as_ptr(), whole[64..].as_ptr());

    let copied = Tensor::from_bytes(whole.slice(1..129), &[128], DType::Uint8).unwrap();
    assert_ne!(copied.storage().as_slice().as_ptr(), whole[1..].as_ptr());
    assert_eq!(copied.storage().as_slice().as_ptr().addr() % 64, 0);
    assert_eq!(copied.to_contiguous_bytes().as_ref(), &whole[1..129]);

    for data in [whole.slice(..128), whole.slice(1..129)] {
        assert!(matches!(
            Tensor::from_bytes(data, &[127], DType::Uint8),
            Err(TensorError::ByteLengthMismatch {
                expected: 127,
                actual: 128
            })
        ));
    }
}

struct Holder(Storage);

impl AsRef<[u8]> for Holder {
    fn as_ref(&self) -> &[u8] {
        self.0.as_slice()
    }
}
