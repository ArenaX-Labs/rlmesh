use super::*;

#[test]
fn value_encoding_v1_float_golden() {
    let double_rounding = 1.0_f64 + 1.0 / 2048.0 + 1.0 / 33_554_432.0;
    let cases: &[(&str, f64, DType, &[u8])] = &[
        ("f16 +0.0", 0.0, DType::Float16, &[0x00, 0x00]),
        ("f16 -0.0", -0.0, DType::Float16, &[0x00, 0x80]),
        ("f16 1.0", 1.0, DType::Float16, &[0x00, 0x3C]),
        ("f16 +inf", f64::INFINITY, DType::Float16, &[0x00, 0x7C]),
        ("f16 -inf", f64::NEG_INFINITY, DType::Float16, &[0x00, 0xFC]),
        ("f16 max finite", 65504.0, DType::Float16, &[0xFF, 0x7B]),
        (
            "f16 min subnormal",
            1.0 / 16_777_216.0,
            DType::Float16,
            &[0x01, 0x00],
        ),
        ("f16 NaN(quiet)", f64::NAN, DType::Float16, &[0x00, 0x7E]),
        (
            "f16 double-rounding",
            double_rounding,
            DType::Float16,
            &[0x01, 0x3C],
        ),
        ("f32 1.0", 1.0, DType::Float32, &[0x00, 0x00, 0x80, 0x3F]),
        ("f32 -0.0", -0.0, DType::Float32, &[0x00, 0x00, 0x00, 0x80]),
        (
            "f64 1.0",
            1.0,
            DType::Float64,
            &[0, 0, 0, 0, 0, 0, 0xF0, 0x3F],
        ),
        (
            "f64 -0.0",
            -0.0,
            DType::Float64,
            &[0, 0, 0, 0, 0, 0, 0, 0x80],
        ),
    ];
    for (label, value, dtype, want) in cases {
        let got = encode_scalars(&[Scalar::Float(*value)], *dtype).expect("encode");
        assert_eq!(&got, want, "{label}: got {got:02x?}, want {want:02x?}");
    }
}

#[test]
fn value_encoding_v1_integer_golden() {
    let cases: &[(&str, &[i64], DType, &[u8])] = &[
        (
            "i8",
            &[0, 1, i8::MIN as i64, i8::MAX as i64],
            DType::Int8,
            &[0x00, 0x01, 0x80, 0x7F],
        ),
        (
            "i16",
            &[0, 1, i16::MIN as i64, i16::MAX as i64],
            DType::Int16,
            &[0x00, 0x00, 0x01, 0x00, 0x00, 0x80, 0xFF, 0x7F],
        ),
        (
            "i32",
            &[0, 1, i32::MIN as i64, i32::MAX as i64],
            DType::Int32,
            &[
                0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0xFF, 0xFF,
                0xFF, 0x7F,
            ],
        ),
        (
            "i64",
            &[0, 1, i64::MIN, i64::MAX],
            DType::Int64,
            &[
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0xFF, 0xFF, 0xFF, 0xFF,
                0xFF, 0xFF, 0xFF, 0x7F,
            ],
        ),
        (
            "u8",
            &[0, 1, u8::MIN as i64, u8::MAX as i64],
            DType::Uint8,
            &[0x00, 0x01, 0x00, 0xFF],
        ),
        (
            "u16",
            &[0, 1, u16::MIN as i64, u16::MAX as i64],
            DType::Uint16,
            &[0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0xFF, 0xFF],
        ),
        (
            "u32",
            &[0, 1, u32::MIN as i64, u32::MAX as i64],
            DType::Uint32,
            &[
                0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF,
                0xFF, 0xFF,
            ],
        ),
        (
            "u64",
            &[0, 1, u64::MIN as i64, u64::MAX as i64],
            DType::Uint64,
            &[
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF,
                0xFF, 0xFF, 0xFF, 0xFF,
            ],
        ),
    ];
    for (label, values, dtype, want) in cases {
        let scalars: Vec<Scalar> = values.iter().copied().map(Scalar::Int).collect();
        let got = encode_scalars(&scalars, *dtype).expect("encode");
        assert_eq!(&got, want, "{label}: got {got:02x?}, want {want:02x?}");
    }
}

#[test]
fn value_encoding_v1_decode_golden() {
    let cases: &[(&str, &[u8], DType, &[Scalar])] = &[
        (
            "f16",
            &[0x00, 0x3C, 0x00, 0x3E, 0x00, 0xC0],
            DType::Float16,
            &[Scalar::Float(1.0), Scalar::Float(1.5), Scalar::Float(-2.0)],
        ),
        (
            "f32",
            &[
                0x00, 0x00, 0x80, 0x3F, 0x00, 0x00, 0xC0, 0x3F, 0x00, 0x00, 0x00, 0xC0,
            ],
            DType::Float32,
            &[Scalar::Float(1.0), Scalar::Float(1.5), Scalar::Float(-2.0)],
        ),
        (
            "f64",
            &[
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xF0, 0x3F, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                0xF8, 0x3F, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xC0,
            ],
            DType::Float64,
            &[Scalar::Float(1.0), Scalar::Float(1.5), Scalar::Float(-2.0)],
        ),
        (
            "i8",
            &[0x00, 0x01, 0x80, 0x7F],
            DType::Int8,
            &[
                Scalar::Int(0),
                Scalar::Int(1),
                Scalar::Int(i8::MIN as i64),
                Scalar::Int(i8::MAX as i64),
            ],
        ),
        (
            "i16",
            &[0x00, 0x00, 0x01, 0x00, 0x00, 0x80, 0xFF, 0x7F],
            DType::Int16,
            &[
                Scalar::Int(0),
                Scalar::Int(1),
                Scalar::Int(i16::MIN as i64),
                Scalar::Int(i16::MAX as i64),
            ],
        ),
        (
            "i32",
            &[
                0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0xFF, 0xFF,
                0xFF, 0x7F,
            ],
            DType::Int32,
            &[
                Scalar::Int(0),
                Scalar::Int(1),
                Scalar::Int(i32::MIN as i64),
                Scalar::Int(i32::MAX as i64),
            ],
        ),
        (
            "i64",
            &[
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0xFF, 0xFF, 0xFF, 0xFF,
                0xFF, 0xFF, 0xFF, 0x7F,
            ],
            DType::Int64,
            &[
                Scalar::Int(0),
                Scalar::Int(1),
                Scalar::Int(i64::MIN),
                Scalar::Int(i64::MAX),
            ],
        ),
        (
            "u8",
            &[0x00, 0x01, 0x00, 0xFF],
            DType::Uint8,
            &[
                Scalar::Int(0),
                Scalar::Int(1),
                Scalar::Int(0),
                Scalar::Int(u8::MAX as i64),
            ],
        ),
        (
            "u16",
            &[0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0xFF, 0xFF],
            DType::Uint16,
            &[
                Scalar::Int(0),
                Scalar::Int(1),
                Scalar::Int(0),
                Scalar::Int(u16::MAX as i64),
            ],
        ),
        (
            "u32",
            &[
                0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF,
                0xFF, 0xFF,
            ],
            DType::Uint32,
            &[
                Scalar::Int(0),
                Scalar::Int(1),
                Scalar::Int(0),
                Scalar::Int(u32::MAX as i64),
            ],
        ),
        (
            "u64",
            &[
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF,
                0xFF, 0xFF, 0xFF, 0xFF,
            ],
            DType::Uint64,
            &[
                Scalar::Int(0),
                Scalar::Int(1),
                Scalar::Int(0),
                Scalar::Int(u64::MAX as i64),
            ],
        ),
    ];
    for (label, bytes, dtype, want) in cases {
        let got = decode_scalars(bytes, *dtype).expect("decode");
        assert_eq!(&got, want, "{label}: got {got:?}, want {want:?}");
    }
}

#[test]
fn test_scalar_roundtrip_bool_and_float_dtypes() {
    let cases: [(DType, Vec<Scalar>); 4] = [
        (DType::Bool, vec![Scalar::Bool(true), Scalar::Bool(false)]),
        (
            DType::Float16,
            vec![Scalar::Float(1.5), Scalar::Float(-2.0)],
        ),
        (
            DType::Float32,
            vec![Scalar::Float(1.5), Scalar::Float(-2.0)],
        ),
        (
            DType::Float64,
            vec![Scalar::Float(1.5), Scalar::Float(-2.0)],
        ),
    ];
    for (dtype, values) in cases {
        let bytes = encode_scalars(&values, dtype).expect("encode");
        assert_eq!(bytes.len(), values.len() * dtype_size(dtype), "{dtype:?}");
        let decoded = decode_scalars(&bytes, dtype).expect("decode");
        assert_eq!(decoded, values, "{dtype:?}");
    }
}

#[test]
fn test_u64_above_i64_max_wraps() {
    let bytes = u64::MAX.to_le_bytes();
    let decoded = decode_scalars(&bytes, DType::Uint64).expect("decode");
    assert_eq!(decoded, vec![Scalar::Int(-1)]);
    let encoded = encode_scalars(&decoded, DType::Uint64).expect("encode");
    assert_eq!(encoded, bytes);
}

#[test]
fn test_float_to_uint8_saturates_but_other_ints_wrap_via_i64() {
    let encoded =
        encode_scalars(&[Scalar::Float(300.5), Scalar::Float(-3.0)], DType::Uint8).expect("encode");
    assert_eq!(encoded, vec![255, 0]);

    let encoded = encode_scalars(&[Scalar::Float(-3.0)], DType::Uint16).expect("encode");
    assert_eq!(encoded, (-3i64 as u16).to_le_bytes().to_vec());
}

#[test]
fn f64_to_f16_bits_rounds_corners_correctly() {
    assert_eq!(f64_to_f16_bits(65504.0), 0x7BFF);
    assert_eq!(f64_to_f16_bits(65519.0), 0x7BFF);
    assert_eq!(f64_to_f16_bits(65520.0), 0x7C00);
    assert_eq!(f64_to_f16_bits(70000.0), 0x7C00);
    assert_eq!(f64_to_f16_bits(1e300), 0x7C00);
    assert_eq!(f64_to_f16_bits(-1e39), 0xFC00);
    assert_eq!(f64_to_f16_bits(f64::NAN) & 0x7C00, 0x7C00);
    assert_ne!(f64_to_f16_bits(f64::NAN) & 0x03FF, 0);

    let below = 1.0_f64 + 1.0 / 2048.0 - 2.0f64.powi(-40);
    assert_eq!(f64_to_f16_bits(below), 0x3C00);
    assert_eq!(f64_to_f16_bits(-below), 0xBC00);
    assert_eq!(
        f64_to_f16_bits(1.0 + 3.0 / 2048.0 - 2.0f64.powi(-40)),
        0x3C01
    );

    assert_eq!(f64_to_f16_bits(2.0f64.powi(-24)), 0x0001);
    assert_eq!(f64_to_f16_bits(2.0f64.powi(-25)), 0x0000);
    assert_eq!(f64_to_f16_bits(2.0f64.powi(-25) * 1.5), 0x0001);
    assert_eq!(f64_to_f16_bits(1023.0 * 2.0f64.powi(-24)), 0x03FF);
    assert_eq!(f64_to_f16_bits(2.0f64.powi(-14)), 0x0400);

    let sentinel = 1.0_f64 + 1.0 / 2048.0 + 1.0 / 33_554_432.0;
    assert_eq!(f64_to_f16_bits(sentinel), 0x3C01);
    assert_eq!(f64_to_f16_bits(-sentinel), 0xBC01);
    let above_tie_odd_f32 = 1.0 + 2.0f64.powi(-11) + 2.0f64.powi(-23) + 2.0f64.powi(-40);
    assert_eq!(f64_to_f16_bits(above_tie_odd_f32), 0x3C01);
    assert_eq!(f64_to_f16_bits(-2.0), 0xC000);

    assert_eq!(f64_to_f16_bits(2.0f64.powi(-30)), 0x0000);
    assert_eq!(f64_to_f16_bits(-0.0), 0x8000);

    let int = (1 << 24) + 1;
    assert_eq!(
        encode_scalars(&[Scalar::Int(int)], DType::Float16).expect("encode"),
        f64_to_f16_bits(int as f64).to_le_bytes().to_vec()
    );
}

#[test]
fn test_bool_coerces_into_every_dtype() {
    for dtype in DType::ALL {
        if dtype == DType::Unspecified {
            continue;
        }
        let encoded =
            encode_scalars(&[Scalar::Bool(true), Scalar::Bool(false)], dtype).expect("encode");
        let decoded = decode_scalars(&encoded, dtype).expect("decode");
        assert_eq!(decoded[0].as_i64(), 1, "{dtype:?}");
        assert_eq!(decoded[1].as_i64(), 0, "{dtype:?}");
    }
}

#[test]
fn numbers_encode_into_bool_as_nonzero() {
    let values = [
        Scalar::Float(0.0),
        Scalar::Float(-0.5),
        Scalar::Int(0),
        Scalar::Int(-3),
    ];
    assert_eq!(
        encode_scalars(&values, DType::Bool).expect("encode"),
        [0, 1, 0, 1]
    );
}

#[test]
fn test_trailing_bytes_are_an_error() {
    let result = decode_scalars(&[0, 1, 2, 3, 4], DType::Float32);
    assert_eq!(
        result,
        Err(ScalarError::ByteLengthMismatch {
            len: 5,
            elem: 4,
            dtype: DType::Float32
        })
    );
}

#[test]
fn test_unspecified_dtype_is_rejected() {
    assert_eq!(
        encode_scalars(&[Scalar::Int(1)], DType::Unspecified),
        Err(ScalarError::UnspecifiedDtype)
    );
    assert_eq!(
        decode_scalars(&[0, 0, 0, 0], DType::Unspecified),
        Err(ScalarError::UnspecifiedDtype)
    );
    assert_eq!(
        encode_i64_scalars(&[1], DType::Unspecified),
        Err(ScalarError::UnspecifiedDtype)
    );
}

#[test]
fn test_cmp_typed_uint64_compares_unsigned() {
    let max = decode_scalars(&u64::MAX.to_le_bytes(), DType::Uint64).unwrap()[0];
    let zero = Scalar::Int(0);
    assert_eq!(max.cmp_typed(zero, DType::Uint64), Some(Ordering::Greater));
    assert_eq!(zero.cmp_typed(max, DType::Uint64), Some(Ordering::Less));
}

#[test]
fn test_cmp_typed_mixed_float_int_is_exact_no_truncation() {
    assert_eq!(
        Scalar::Int(0).cmp_typed(Scalar::Float(0.5), DType::Int64),
        Some(Ordering::Less)
    );
    assert_eq!(
        Scalar::Float(-1.0).cmp_typed(Scalar::Int(0), DType::Uint64),
        Some(Ordering::Less),
        "float low -1.0 must be below uint value 0"
    );
    assert_eq!(
        Scalar::Float(0.0).cmp_typed(Scalar::Int(0), DType::Uint64),
        Some(Ordering::Equal)
    );
    assert_eq!(
        Scalar::Int(0).cmp_typed(Scalar::Float(0.5), DType::Uint64),
        Some(Ordering::Less)
    );
    let umax = Scalar::Int(-1);
    assert_eq!(
        umax.cmp_typed(Scalar::Float(100.0), DType::Uint64),
        Some(Ordering::Greater)
    );
}

#[test]
fn test_cmp_typed_float_int_edge_at_i64_extremes() {
    let f = i64::MAX as f64;
    assert_eq!(
        Scalar::Int(i64::MAX).cmp_typed(Scalar::Float(f), DType::Int64),
        Some(Ordering::Less)
    );
    let f = i64::MIN as f64;
    assert_eq!(
        Scalar::Int(i64::MIN).cmp_typed(Scalar::Float(f), DType::Int64),
        Some(Ordering::Equal)
    );
}

#[test]
fn test_cmp_typed_float_int_fractional_and_infinity() {
    assert_eq!(
        Scalar::Int(3).cmp_typed(Scalar::Float(2.9), DType::Int64),
        Some(Ordering::Greater)
    );
    assert_eq!(
        Scalar::Int(2).cmp_typed(Scalar::Float(2.9), DType::Int64),
        Some(Ordering::Less)
    );
    assert_eq!(
        Scalar::Int(0).cmp_typed(Scalar::Float(f64::INFINITY), DType::Int64),
        Some(Ordering::Less)
    );
    assert_eq!(
        Scalar::Int(0).cmp_typed(Scalar::Float(f64::NEG_INFINITY), DType::Int64),
        Some(Ordering::Greater)
    );
    assert_eq!(
        Scalar::Int(0).cmp_typed(Scalar::Float(f64::NAN), DType::Int64),
        None
    );
}

#[test]
fn test_to_f64_uint64_reinterprets() {
    let umax = decode_scalars(&u64::MAX.to_le_bytes(), DType::Uint64).unwrap()[0];
    assert_eq!(umax.to_f64(DType::Uint64), u64::MAX as f64);
    assert_eq!(umax.to_f64(DType::Int64), -1.0);
}

const INTEGER_DTYPE_RANGES: [(DType, i128, i128); 9] = [
    (DType::Bool, 0, 1),
    (DType::Uint8, 0, 255),
    (DType::Int8, -128, 127),
    (DType::Int16, -32768, 32767),
    (DType::Uint16, 0, 65535),
    (DType::Int32, -2147483648, 2147483647),
    (DType::Uint32, 0, 4294967295),
    (DType::Int64, -9223372036854775808, 9223372036854775807),
    (DType::Uint64, 0, 18446744073709551615),
];

#[test]
fn integer_range_checks_accept_exactly_the_dtype_range() {
    for (dtype, min, max) in INTEGER_DTYPE_RANGES {
        let signed = |value: i128| match i64::try_from(value) {
            Ok(value) => Some(check_int_in_dtype_range(value, dtype).is_ok()),
            Err(_) => None,
        };
        let unsigned = |value: i128| match u64::try_from(value) {
            Ok(value) => Some(check_uint_in_dtype_range(value, dtype).is_ok()),
            Err(_) => None,
        };
        let i64_max = i128::from(i64::MAX);
        assert_eq!(signed(min), Some(true), "{dtype:?} signed {min}");
        assert_eq!(signed(max.min(i64_max)), Some(true), "{dtype:?} signed max");
        assert_ne!(signed(min - 1), Some(true), "{dtype:?} signed {min} - 1");
        assert_ne!(signed(max + 1), Some(true), "{dtype:?} signed {max} + 1");
        assert_eq!(unsigned(min.max(0)), Some(true), "{dtype:?} unsigned min");
        assert_eq!(unsigned(max), Some(true), "{dtype:?} unsigned {max}");
        assert_ne!(
            unsigned(max + 1),
            Some(true),
            "{dtype:?} unsigned {max} + 1"
        );
    }
}

#[test]
fn integer_range_checks_accept_any_value_for_float_dtypes() {
    for dtype in [DType::Float16, DType::Float32, DType::Float64] {
        assert!(check_int_in_dtype_range(i64::MIN, dtype).is_ok());
        assert!(check_int_in_dtype_range(i64::MAX, dtype).is_ok());
        assert!(check_uint_in_dtype_range(u64::MAX, dtype).is_ok());
    }
}

#[test]
fn test_as_i64_truncates_and_saturates() {
    assert_eq!(Scalar::Float(2.9).as_i64(), 2);
    assert_eq!(Scalar::Float(-2.9).as_i64(), -2);
    assert_eq!(Scalar::Float(f64::INFINITY).as_i64(), i64::MAX);
    assert_eq!(Scalar::Bool(true).as_i64(), 1);
}

mod proptests {
    use proptest::prelude::*;

    use super::*;

    fn exact_range(dtype: DType) -> std::ops::RangeInclusive<i64> {
        match dtype {
            DType::Bool => 0..=1,
            DType::Uint8 => 0..=u8::MAX as i64,
            DType::Int8 => i8::MIN as i64..=i8::MAX as i64,
            DType::Int16 => i16::MIN as i64..=i16::MAX as i64,
            DType::Uint16 => 0..=u16::MAX as i64,
            DType::Int32 => i32::MIN as i64..=i32::MAX as i64,
            DType::Uint32 => 0..=u32::MAX as i64,
            DType::Int64 | DType::Uint64 => i64::MIN..=i64::MAX,
            DType::Float16 => -2048..=2048,
            DType::Float32 => -(1 << 24)..=(1 << 24),
            DType::Float64 => -(1 << 53)..=(1 << 53),
            DType::Unspecified => unreachable!("not generated"),
        }
    }

    fn dtype_and_values() -> impl Strategy<Value = (DType, Vec<i64>)> {
        prop::sample::select(
            DType::ALL
                .into_iter()
                .filter(|&dtype| dtype != DType::Unspecified)
                .collect::<Vec<_>>(),
        )
        .prop_flat_map(|dtype| {
            prop::collection::vec(exact_range(dtype), 0..=16)
                .prop_map(move |values| (dtype, values))
        })
    }

    proptest! {
        #[test]
        fn prop_exact_integers_roundtrip((dtype, values) in dtype_and_values()) {
            let encoded = encode_i64_scalars(&values, dtype).expect("encode");
            prop_assert_eq!(encoded.len(), values.len() * dtype_size(dtype));
            let decoded = decode_scalars(&encoded, dtype).expect("decode");
            let roundtripped: Vec<i64> =
                decoded.into_iter().map(Scalar::as_i64).collect();
            prop_assert_eq!(roundtripped, values);
        }
    }
}
