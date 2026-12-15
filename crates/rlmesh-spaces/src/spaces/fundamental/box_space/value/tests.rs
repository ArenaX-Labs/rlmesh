use super::*;
use crate::spaces::fundamental::BoxSpaceBuilder;
use crate::spaces::{Conformance, conform, contains};
use crate::tensor::{Storage, Tensor};

fn box_space(low: f64, high: f64, shape: Vec<i64>, dtype: DType) -> SpaceSpec {
    BoxSpaceBuilder::scalar(low, high, shape)
        .dtype(dtype)
        .build()
        .expect("valid space")
}

#[test]
fn test_box_contains() {
    let space = box_space(0.0, 1.0, vec![2, 3], DType::Float32);

    let valid = SpaceValue::Box(
        Tensor::from_vec(vec![0u8; 24], vec![2, 3], DType::Float32).expect("valid tensor"),
    );
    assert!(contains(&space, &valid).is_ok());

    let wrong_shape = SpaceValue::Box(
        Tensor::from_vec(vec![0u8; 24], vec![3, 2], DType::Float32).expect("valid tensor"),
    );
    assert!(contains(&space, &wrong_shape).is_err());

    let wrong_dtype = SpaceValue::Box(
        Tensor::from_vec(vec![0u8; 48], vec![2, 3], DType::Float64).expect("valid tensor"),
    );
    assert!(contains(&space, &wrong_dtype).is_err());
}

#[test]
fn test_box_contains_rejects_out_of_bounds_values() {
    let space = box_space(0.0, 1.0, vec![2], DType::Float32);

    let data: Vec<u8> = [0.5f32, 2.5f32]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let invalid =
        SpaceValue::Box(Tensor::from_vec(data, vec![2], DType::Float32).expect("valid tensor"));

    assert!(contains(&space, &invalid).is_err());
}

#[test]
fn test_box_conform_classifies_deviations() {
    let space = box_space(0.0, 1.0, vec![2], DType::Float32);

    let oob: Vec<u8> = [0.5f32, 2.5].iter().flat_map(|v| v.to_le_bytes()).collect();
    let oob = SpaceValue::Box(Tensor::from_vec(oob, vec![2], DType::Float32).expect("tensor"));
    assert!(matches!(conform(&space, &oob), Conformance::Range(_)));

    let nan_and_oob: Vec<u8> = [2.5f32, f32::NAN]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let nan_and_oob =
        SpaceValue::Box(Tensor::from_vec(nan_and_oob, vec![2], DType::Float32).expect("tensor"));
    assert!(matches!(
        conform(&space, &nan_and_oob),
        Conformance::Structural(_)
    ));
}

#[test]
fn test_box_contains_rejects_nan_even_when_unbounded() {
    let space = box_space(f64::NEG_INFINITY, f64::INFINITY, vec![2], DType::Float32);
    let data: Vec<u8> = [f32::NAN, 0.5]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let value = SpaceValue::Box(Tensor::from_vec(data, vec![2], DType::Float32).expect("tensor"));
    assert!(contains(&space, &value).is_err());
    assert!(matches!(
        conform(&space, &value),
        Conformance::Structural(_)
    ));
}

#[test]
fn test_box_contains_rejects_nan_for_bounded_float_values() {
    let space = box_space(0.0, 1.0, vec![2], DType::Float32);

    let data: Vec<u8> = [f32::NAN, 0.5]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let invalid =
        SpaceValue::Box(Tensor::from_vec(data, vec![2], DType::Float32).expect("valid tensor"));

    assert!(contains(&space, &invalid).is_err());
}

#[test]
fn test_box_contains_new_int_dtypes() {
    let space = box_space(-100.0, 100.0, vec![2], DType::Int16);
    let in_bounds: Vec<u8> = [(-50i16), 99]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let valid =
        SpaceValue::Box(Tensor::from_vec(in_bounds, vec![2], DType::Int16).expect("valid tensor"));
    assert!(contains(&space, &valid).is_ok());

    let out_of_bounds: Vec<u8> = [(-50i16), 101]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let invalid = SpaceValue::Box(
        Tensor::from_vec(out_of_bounds, vec![2], DType::Int16).expect("valid tensor"),
    );
    assert!(contains(&space, &invalid).is_err());

    let space = box_space(0.0, 70000.0, vec![1], DType::Uint32);
    let value = SpaceValue::Box(
        Tensor::from_vec(65536u32.to_le_bytes().to_vec(), vec![1], DType::Uint32)
            .expect("valid tensor"),
    );
    assert!(contains(&space, &value).is_ok());
}

#[test]
fn test_box_contains_rejects_mismatched_elementwise_bounds() {
    use crate::{BoxSpec, ElementwiseBounds};

    let space = SpaceSpec {
        shape: vec![3],
        dtype: DType::Float32,
        spec: Some(SpaceKind::Box(BoxSpec {
            bounds: Some(BoxBounds::Elementwise(ElementwiseBounds {
                low: vec![0.0],
                high: vec![1.0],
            })),
        })),
    };

    let value = SpaceValue::Box(
        Tensor::from_vec(vec![0u8; 12], vec![3], DType::Float32).expect("valid tensor"),
    );
    assert!(contains(&space, &value).is_err());
}

#[test]
fn test_strided_view_passes_contains() {
    let data: Vec<u8> = [0.5f32, 9.0, 0.5, 9.0]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let storage = Storage::from_slice(&data);
    let view = Tensor::from_storage(storage, DType::Float32, vec![2], Some(vec![2]), 0)
        .expect("valid tensor");
    assert!(!view.is_contiguous());

    let space = box_space(0.0, 1.0, vec![2], DType::Float32);
    assert!(contains(&space, &SpaceValue::Box(view)).is_ok());
}

fn i64_box(low: i64, high: i64, shape: Vec<i64>, dtype: DType) -> SpaceSpec {
    BoxSpaceBuilder::int_scalar(low, high, shape)
        .dtype(dtype)
        .build()
        .expect("valid space")
}

#[test]
fn test_box_contains_int64_extreme_bounds_are_exact() {
    let space = i64_box(i64::MAX - 1, i64::MAX, vec![3], DType::Int64);

    let inside: Vec<u8> = [i64::MAX - 1, i64::MAX, i64::MAX - 1]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert!(
        contains(
            &space,
            &SpaceValue::Box(Tensor::from_vec(inside, vec![3], DType::Int64).expect("tensor")),
        )
        .is_ok()
    );

    let below: Vec<u8> = [i64::MAX - 2, i64::MAX, i64::MAX]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert!(
        contains(
            &space,
            &SpaceValue::Box(Tensor::from_vec(below, vec![3], DType::Int64).expect("tensor")),
        )
        .is_err()
    );
}

#[test]
fn test_box_contains_int64_min_bound() {
    let space = i64_box(i64::MIN, i64::MIN + 1, vec![2], DType::Int64);

    let inside: Vec<u8> = [i64::MIN, i64::MIN + 1]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert!(
        contains(
            &space,
            &SpaceValue::Box(Tensor::from_vec(inside, vec![2], DType::Int64).expect("tensor")),
        )
        .is_ok()
    );

    let above: Vec<u8> = [i64::MIN, i64::MIN + 2]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert!(
        contains(
            &space,
            &SpaceValue::Box(Tensor::from_vec(above, vec![2], DType::Int64).expect("tensor")),
        )
        .is_err()
    );
}

#[test]
fn test_box_contains_uint64_max_bound() {
    let space = BoxSpaceBuilder::uint_scalar(0, u64::MAX, vec![1])
        .build()
        .expect("valid space");

    let top: Vec<u8> = u64::MAX.to_le_bytes().to_vec();
    assert!(
        contains(
            &space,
            &SpaceValue::Box(Tensor::from_vec(top, vec![1], DType::Uint64).expect("tensor")),
        )
        .is_ok()
    );

    let mid: Vec<u8> = (1u64 << 63).to_le_bytes().to_vec();
    assert!(
        contains(
            &space,
            &SpaceValue::Box(Tensor::from_vec(mid, vec![1], DType::Uint64).expect("tensor")),
        )
        .is_ok()
    );
}

#[test]
fn test_box_contains_typed_elementwise_bounds() {
    let space = BoxSpaceBuilder::int_tensor(vec![0, 100], vec![10, i64::MAX], vec![2])
        .dtype(DType::Int64)
        .build()
        .expect("valid space");

    let inside: Vec<u8> = [5i64, i64::MAX]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert!(
        contains(
            &space,
            &SpaceValue::Box(Tensor::from_vec(inside, vec![2], DType::Int64).expect("tensor")),
        )
        .is_ok()
    );

    let below: Vec<u8> = [5i64, 99].iter().flat_map(|v| v.to_le_bytes()).collect();
    assert!(
        contains(
            &space,
            &SpaceValue::Box(Tensor::from_vec(below, vec![2], DType::Int64).expect("tensor")),
        )
        .is_err()
    );
}

#[test]
fn test_box_contains_float_bound_uint64_dtype_no_truncation() {
    let space = box_space(-1.0, 100.0, vec![1], DType::Uint64);
    for v in [0u64, 1, 50, 100] {
        let value = SpaceValue::Box(
            Tensor::from_vec(v.to_le_bytes().to_vec(), vec![1], DType::Uint64).expect("tensor"),
        );
        assert!(
            contains(&space, &value).is_ok(),
            "u64 {v} must be in [-1.0, 100.0]"
        );
    }
    let above = SpaceValue::Box(
        Tensor::from_vec(101u64.to_le_bytes().to_vec(), vec![1], DType::Uint64).expect("tensor"),
    );
    assert!(contains(&space, &above).is_err());
}

#[test]
fn test_box_rejects_fractional_float_bound_on_int_dtype() {
    let err = BoxSpaceBuilder::scalar(0.5, 10.0, vec![1])
        .dtype(DType::Int64)
        .build()
        .expect_err("fractional int-dtype bound must be rejected");
    assert!(
        err.to_string().contains("finite whole number"),
        "unexpected error: {err}"
    );
    assert!(
        BoxSpaceBuilder::scalar(f64::NEG_INFINITY, 10.0, vec![1])
            .dtype(DType::Int64)
            .build()
            .is_err()
    );

    let space = box_space(0.0, 10.0, vec![1], DType::Int64);
    let one = SpaceValue::Box(
        Tensor::from_vec(1i64.to_le_bytes().to_vec(), vec![1], DType::Int64).expect("tensor"),
    );
    assert!(contains(&space, &one).is_ok());
    let neg = SpaceValue::Box(
        Tensor::from_vec((-1i64).to_le_bytes().to_vec(), vec![1], DType::Int64).expect("tensor"),
    );
    assert!(contains(&space, &neg).is_err(), "-1 < 0 must be rejected");
    let eleven = SpaceValue::Box(
        Tensor::from_vec(11i64.to_le_bytes().to_vec(), vec![1], DType::Int64).expect("tensor"),
    );
    assert!(
        contains(&space, &eleven).is_err(),
        "11 > 10 must be rejected"
    );
}

#[test]
fn test_validate_rejects_typed_bounds_byte_length_mismatch() {
    use crate::{BoxSpec, TypedUniformBounds};

    let space = SpaceSpec {
        shape: vec![1],
        dtype: DType::Uint64,
        spec: Some(SpaceKind::Box(BoxSpec {
            bounds: Some(BoxBounds::TypedUniform(TypedUniformBounds {
                low: vec![0u8; 4],
                high: vec![0u8; 8],
            })),
        })),
    };
    assert!(crate::spaces::validate_space(&space).is_err());
}
