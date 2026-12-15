use super::*;

#[test]
fn test_int_builder_encodes_typed_uniform_bounds() {
    let spec = BoxSpaceBuilder::int_scalar(i64::MIN, i64::MAX, vec![2])
        .dtype(DType::Int64)
        .build()
        .expect("valid space");
    let Some(SpaceKind::Box(b)) = spec.spec else {
        panic!("expected Box");
    };
    let Some(BoxBounds::TypedUniform(t)) = b.bounds else {
        panic!("expected typed-uniform bounds");
    };
    assert_eq!(t.low, i64::MIN.to_le_bytes());
    assert_eq!(t.high, i64::MAX.to_le_bytes());
}

#[test]
fn test_uint_builder_encodes_u64_max_exactly() {
    let spec = BoxSpaceBuilder::uint_scalar(0, u64::MAX, vec![1])
        .build()
        .expect("valid space");
    let Some(SpaceKind::Box(b)) = spec.spec else {
        panic!("expected Box");
    };
    let Some(BoxBounds::TypedUniform(t)) = b.bounds else {
        panic!("expected typed-uniform bounds");
    };
    assert_eq!(t.high, u64::MAX.to_le_bytes());
}

#[test]
fn test_uint_tensor_builder_encodes_u64_bounds_exactly_and_checks_range() {
    let spec = BoxSpaceBuilder::uint_tensor(vec![0, 1], vec![u64::MAX, 1 << 63], vec![2])
        .build()
        .expect("valid space");
    let Some(SpaceKind::Box(b)) = spec.spec else {
        panic!("expected Box");
    };
    let Some(BoxBounds::TypedElementwise(t)) = b.bounds else {
        panic!("expected typed-elementwise bounds");
    };
    let high: Vec<u8> = [u64::MAX, 1 << 63]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    assert_eq!(t.high, high);
    assert!(
        BoxSpaceBuilder::uint_tensor(vec![0, 0], vec![255, 256], vec![2])
            .dtype(DType::Uint8)
            .build()
            .is_err()
    );
}

#[test]
fn test_uint_builder_encodes_large_float_bounds_without_signed_wrap() {
    let low = u64::MAX - 1;
    let high = u64::MAX;
    let spec = BoxSpaceBuilder::uint_scalar(low, high, vec![1])
        .dtype(DType::Float64)
        .build()
        .expect("valid space");
    let Some(SpaceKind::Box(b)) = spec.spec else {
        panic!("expected Box");
    };
    let Some(BoxBounds::TypedUniform(t)) = b.bounds else {
        panic!("expected typed-uniform bounds");
    };
    let decoded_low = decode_typed(&t.low, DType::Float64, "$").expect("decode");
    let [Scalar::Float(decoded_low)] = decoded_low.as_slice() else {
        panic!("expected float low bound");
    };
    let decoded_high = decode_typed(&t.high, DType::Float64, "$").expect("decode");
    let [Scalar::Float(decoded_high)] = decoded_high.as_slice() else {
        panic!("expected float high bound");
    };
    assert_eq!(*decoded_low, low as f64);
    assert_eq!(*decoded_high, high as f64);
    assert!(*decoded_low > 0.0);
    assert!(*decoded_high > 0.0);
}

#[test]
fn test_validate_rejects_typed_uniform_low_above_high() {
    let spec = SpaceSpec {
        shape: vec![1],
        dtype: DType::Int64,
        spec: Some(SpaceKind::Box(BoxSpec {
            bounds: Some(BoxBounds::TypedUniform(TypedUniformBounds {
                low: 10i64.to_le_bytes().to_vec(),
                high: 5i64.to_le_bytes().to_vec(),
            })),
        })),
    };
    assert!(crate::spaces::validate_space(&spec).is_err());
}

#[test]
fn test_validate_rejects_nan_bounds() {
    let uniform = SpaceSpec {
        shape: vec![1],
        dtype: DType::Float64,
        spec: Some(SpaceKind::Box(BoxSpec {
            bounds: Some(BoxBounds::Uniform(UniformBounds {
                low: f64::NAN,
                high: 1.0,
            })),
        })),
    };
    assert!(crate::spaces::validate_space(&uniform).is_err());

    let typed = SpaceSpec {
        shape: vec![1],
        dtype: DType::Float64,
        spec: Some(SpaceKind::Box(BoxSpec {
            bounds: Some(BoxBounds::TypedUniform(TypedUniformBounds {
                low: f64::NAN.to_le_bytes().to_vec(),
                high: 1.0f64.to_le_bytes().to_vec(),
            })),
        })),
    };
    assert!(crate::spaces::validate_space(&typed).is_err());
}

#[test]
fn test_int_builder_rejects_out_of_dtype_range_bounds() {
    let err = BoxSpaceBuilder::int_scalar(0, 300, vec![1])
        .dtype(DType::Int8)
        .build();
    assert!(
        err.is_err(),
        "300 is out of Int8 range and must be rejected"
    );

    let err = BoxSpaceBuilder::uint_scalar(0, 1 << 33, vec![1])
        .dtype(DType::Uint32)
        .build();
    assert!(
        err.is_err(),
        "1<<33 is out of Uint32 range and must be rejected"
    );

    assert!(
        BoxSpaceBuilder::int_scalar(0, 100, vec![1])
            .dtype(DType::Int8)
            .build()
            .is_ok()
    );
    assert!(
        BoxSpaceBuilder::uint_scalar(0, u64::MAX, vec![1])
            .build()
            .is_ok()
    );
}

#[test]
fn test_float_form_int_bound_rejects_set_changing_saturation() {
    assert!(
        BoxSpaceBuilder::scalar(300.0, 400.0, vec![1])
            .dtype(DType::Uint8)
            .build()
            .is_err(),
        "low above the dtype max must be rejected (saturation changes the set)"
    );

    assert!(
        BoxSpaceBuilder::tensor(vec![0.0, 300.0], vec![10.0, 400.0], vec![2])
            .dtype(DType::Uint8)
            .build()
            .is_err(),
        "elementwise low above the dtype max must be rejected"
    );

    assert!(
        BoxSpaceBuilder::scalar(-400.0, -300.0, vec![1])
            .dtype(DType::Uint8)
            .build()
            .is_err(),
        "high below the dtype min must be rejected (saturation changes the set)"
    );

    assert!(
        BoxSpaceBuilder::scalar(-1.0, 100.0, vec![1])
            .dtype(DType::Uint64)
            .build()
            .is_ok(),
        "a low below the dtype min must stay allowed (vacuous, saturates harmlessly)"
    );

    assert!(
        BoxSpaceBuilder::scalar(0.0, 999.0, vec![1])
            .dtype(DType::Uint8)
            .build()
            .is_ok(),
        "a high above the dtype max must stay allowed (vacuous, saturates harmlessly)"
    );

    assert!(
        BoxSpaceBuilder::scalar(0.0, 1.5, vec![1])
            .dtype(DType::Int32)
            .build()
            .is_err()
    );

    assert!(
        BoxSpaceBuilder::scalar(0.0, 255.0, vec![1])
            .dtype(DType::Uint8)
            .build()
            .is_ok()
    );
}

#[test]
fn test_float_form_int_bound_rejects_rounded_64bit_max() {
    assert!(
        BoxSpaceBuilder::scalar(i64::MAX as f64, i64::MAX as f64, vec![1])
            .dtype(DType::Int64)
            .build()
            .is_err(),
        "a low bound at the f64-rounded i64::MAX must be rejected"
    );
    assert!(
        BoxSpaceBuilder::scalar(u64::MAX as f64, u64::MAX as f64, vec![1])
            .dtype(DType::Uint64)
            .build()
            .is_err(),
        "a low bound at the f64-rounded u64::MAX must be rejected"
    );

    assert!(
        BoxSpaceBuilder::scalar(2.0_f64.powi(62), 2.0_f64.powi(62), vec![1])
            .dtype(DType::Int64)
            .build()
            .is_ok(),
        "an in-range 64-bit bound (2^62) must still build"
    );
}

#[test]
fn test_validate_uint64_high_below_low_in_unsigned_domain() {
    let spec = SpaceSpec {
        shape: vec![1],
        dtype: DType::Uint64,
        spec: Some(SpaceKind::Box(BoxSpec {
            bounds: Some(BoxBounds::TypedUniform(TypedUniformBounds {
                low: u64::MAX.to_le_bytes().to_vec(),
                high: 0u64.to_le_bytes().to_vec(),
            })),
        })),
    };
    assert!(crate::spaces::validate_space(&spec).is_err());
}
