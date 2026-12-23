use super::*;

#[test]
fn test_int_builder_encodes_uniform_bounds() {
    let spec = BoxSpaceBuilder::int_scalar(i64::MIN, i64::MAX, vec![2])
        .dtype(DType::Int64)
        .build()
        .expect("valid space");
    let Some(SpaceKind::Box(b)) = spec.spec else {
        panic!("expected Box");
    };
    let Some(BoxBounds::Uniform { low, high }) = b.bounds else {
        panic!("expected uniform bounds");
    };
    assert_eq!(low, i64::MIN.to_le_bytes());
    assert_eq!(high, i64::MAX.to_le_bytes());
}

#[test]
fn test_uint_builder_encodes_u64_max_exactly() {
    let spec = BoxSpaceBuilder::uint_scalar(0, u64::MAX, vec![1])
        .build()
        .expect("valid space");
    let Some(SpaceKind::Box(b)) = spec.spec else {
        panic!("expected Box");
    };
    let Some(BoxBounds::Uniform { high, .. }) = b.bounds else {
        panic!("expected uniform bounds");
    };
    assert_eq!(high, u64::MAX.to_le_bytes());
}

#[test]
fn test_uint_tensor_builder_encodes_u64_bounds_exactly_and_checks_range() {
    let spec = BoxSpaceBuilder::uint_tensor(vec![0, 1], vec![u64::MAX, 1 << 63], vec![2])
        .build()
        .expect("valid space");
    let Some(SpaceKind::Box(b)) = spec.spec else {
        panic!("expected Box");
    };
    let Some(BoxBounds::Elementwise { high, .. }) = b.bounds else {
        panic!("expected elementwise bounds");
    };
    let expected: Vec<u8> = [u64::MAX, 1 << 63]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    assert_eq!(high, expected);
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
    let Some(BoxBounds::Uniform {
        low: held_low,
        high: held_high,
    }) = b.bounds
    else {
        panic!("expected uniform bounds");
    };
    let decoded_low = decode_bounds(&held_low, DType::Float64, "$").expect("decode");
    let [Scalar::Float(decoded_low)] = decoded_low.as_slice() else {
        panic!("expected float low bound");
    };
    let decoded_high = decode_bounds(&held_high, DType::Float64, "$").expect("decode");
    let [Scalar::Float(decoded_high)] = decoded_high.as_slice() else {
        panic!("expected float high bound");
    };
    assert_eq!(*decoded_low, low as f64);
    assert_eq!(*decoded_high, high as f64);
    assert!(*decoded_low > 0.0);
    assert!(*decoded_high > 0.0);
}

#[test]
fn test_validate_takes_a_box_of_shape_unit_and_refuses_a_dimension_of_zero() {
    let spec = |shape: Vec<i64>| SpaceSpec {
        shape,
        dtype: DType::Float32,
        spec: Some(SpaceKind::Box(BoxSpec {
            bounds: Some(BoxBounds::uniform(0.0, 1.0, DType::Float32).expect("bounds")),
        })),
    };
    assert!(crate::spaces::validate_space(&spec(vec![])).is_ok());
    let error = crate::spaces::validate_space(&spec(vec![0, 3]))
        .unwrap_err()
        .to_string();
    assert_eq!(error, "$: [Box] shape[0] must be > 0");
}

#[test]
fn test_validate_rejects_uniform_low_above_high() {
    let spec = SpaceSpec {
        shape: vec![1],
        dtype: DType::Int64,
        spec: Some(SpaceKind::Box(BoxSpec {
            bounds: Some(BoxBounds::Uniform {
                low: 10i64.to_le_bytes().to_vec(),
                high: 5i64.to_le_bytes().to_vec(),
            }),
        })),
    };
    assert!(crate::spaces::validate_space(&spec).is_err());
}

#[test]
fn test_validate_elementwise_bounds_refuse_low_above_high_per_element() {
    let elementwise = |low: Vec<f64>, high: Vec<f64>| {
        BoxSpaceBuilder::tensor(low, high, vec![2])
            .dtype(DType::Float32)
            .build()
    };
    assert!(elementwise(vec![0.0, 2.0], vec![1.0, 2.0]).is_ok());
    assert!(elementwise(vec![0.0, 2.5], vec![1.0, 2.0]).is_err());
}

#[test]
fn test_nan_bounds_are_refused() {
    for dtype in [DType::Float64, DType::Int32, DType::Bool] {
        assert!(BoxBounds::uniform(f64::NAN, 1.0, dtype).is_err());
        assert!(BoxBounds::elementwise(&[0.0], &[f64::NAN], dtype).is_err());
    }
    let spec = SpaceSpec {
        shape: vec![1],
        dtype: DType::Float64,
        spec: Some(SpaceKind::Box(BoxSpec {
            bounds: Some(BoxBounds::Uniform {
                low: f64::NAN.to_le_bytes().to_vec(),
                high: 1.0f64.to_le_bytes().to_vec(),
            }),
        })),
    };
    assert!(crate::spaces::validate_space(&spec).is_err());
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
fn test_float_form_int_bounds_admit_exactly_the_dtype_range() {
    let ranges: [(DType, f64, f64); 6] = [
        (DType::Uint8, 0.0, 255.0),
        (DType::Int8, -128.0, 127.0),
        (DType::Int16, -32768.0, 32767.0),
        (DType::Uint16, 0.0, 65535.0),
        (DType::Int32, -2147483648.0, 2147483647.0),
        (DType::Uint32, 0.0, 4294967295.0),
    ];
    for (dtype, min, max) in ranges {
        let builds = |bound: f64| {
            BoxSpaceBuilder::scalar(bound, bound, vec![1])
                .dtype(dtype)
                .build()
                .is_ok()
        };
        assert!(builds(min), "{dtype:?} {min}");
        assert!(builds(max), "{dtype:?} {max}");
        assert!(!builds(min - 1.0), "{dtype:?} {min} - 1");
        assert!(!builds(max + 1.0), "{dtype:?} {max} + 1");
    }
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
            bounds: Some(BoxBounds::Uniform {
                low: u64::MAX.to_le_bytes().to_vec(),
                high: 0u64.to_le_bytes().to_vec(),
            }),
        })),
    };
    assert!(crate::spaces::validate_space(&spec).is_err());
}

#[test]
fn a_float_bound_is_a_member_of_its_box() {
    for bound in [0.1, 0.2, 0.3, 0.05, 1.7] {
        for dtype in [DType::Float16, DType::Float32, DType::Float64] {
            let space = BoxSpaceBuilder::scalar(-bound, bound, vec![2])
                .dtype(dtype)
                .build()
                .unwrap();
            let edges = [Scalar::Float(-bound), Scalar::Float(bound)];
            let bytes = encode_scalars(&edges, dtype).unwrap();
            let value = crate::Tensor::from_vec(bytes, vec![2], dtype).unwrap();
            let value = crate::SpaceValue::Box(value);
            crate::contains(&space, &value)
                .unwrap_or_else(|err| panic!("{dtype:?} {bound}: {err}"));
        }
    }
}

#[test]
fn a_half_infinite_integer_bound_is_refused() {
    for (low, high) in [(f64::NEG_INFINITY, 5.0), (0.0, f64::INFINITY)] {
        let build = |dtype| {
            BoxSpaceBuilder::scalar(low, high, vec![1])
                .dtype(dtype)
                .build()
        };
        assert!(build(DType::Int32).is_err());
        assert!(build(DType::Float32).is_ok());
    }
}
