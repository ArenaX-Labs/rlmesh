use crate::ext::TensorExt;
use rlmesh_spaces::types::{MultiBinarySpec, MultiDiscreteSpec, TupleSpec};

use super::*;
use crate::{DType, ValueKind};

fn spec(shape: &[i64], dtype: CoreDType, kind: WireKind) -> WireSpec {
    WireSpec {
        shape: shape.to_vec(),
        dtype,
        spec: Some(kind),
    }
}

#[test]
fn missing_dict_keys_match_conformance_on_encode_and_are_protocol_errors_on_decode() {
    use rlmesh_spaces::spaces::{DictSpaceBuilder, DiscreteBuilder};
    let child = DictSpaceBuilder::new()
        .insert("choice", DiscreteBuilder::new(3).build().unwrap())
        .build()
        .unwrap();
    let nested = DictSpaceBuilder::new()
        .insert("nested", child.clone())
        .build()
        .unwrap();
    for (space, value, wire) in [
        (
            child,
            Value::Dict(Metadata::new()),
            SpaceValue::Dict(Default::default()),
        ),
        (
            nested,
            Value::Dict(
                [("nested", Value::Dict(Metadata::new()))]
                    .into_iter()
                    .collect(),
            ),
            SpaceValue::Dict(
                [("nested".into(), SpaceValue::Dict(Default::default()))]
                    .into_iter()
                    .collect(),
            ),
        ),
    ] {
        let rlmesh_spaces::Conformance::Structural(expected) =
            rlmesh_spaces::conform(&space, &wire)
        else {
            panic!("missing key must be structural");
        };
        let err = value_to_space(&space, &value).unwrap_err();
        assert_eq!(err.class(), crate::ErrorClass::ValueError);
        assert_eq!(err.to_string(), expected.to_string());
        let err = value_from_space(&space, wire).unwrap_err();
        assert_eq!(err.class(), crate::ErrorClass::ProtocolException);
        assert_eq!(err.to_string(), expected.to_string());
    }
}

#[test]
fn received_extra_keys_and_domain_errors_are_protocol_errors() {
    use rlmesh_spaces::spaces::{DictSpaceBuilder, DiscreteBuilder, TextBuilder};
    let child = DictSpaceBuilder::new()
        .insert("choice", DiscreteBuilder::new(3).build().unwrap())
        .build()
        .unwrap();
    let space = DictSpaceBuilder::new()
        .insert("nested", child)
        .build()
        .unwrap();
    for fields in [
        [
            ("choice".into(), SpaceValue::Discrete(1)),
            ("extra".into(), SpaceValue::Discrete(0)),
        ]
        .into_iter()
        .collect(),
        [("choice".into(), SpaceValue::Text("wrong kind".into()))]
            .into_iter()
            .collect(),
        [("choice".into(), SpaceValue::Discrete(3))]
            .into_iter()
            .collect(),
    ] {
        let value = SpaceValue::Dict(
            [("nested".into(), SpaceValue::Dict(fields))]
                .into_iter()
                .collect(),
        );
        let rlmesh_spaces::Conformance::Structural(expected) =
            rlmesh_spaces::conform(&space, &value)
        else {
            panic!("expected structural deviation");
        };
        let err = value_from_space(&space, value).unwrap_err();
        assert_eq!(err.class(), crate::ErrorClass::ProtocolException);
        assert_eq!(err.to_string(), expected.to_string());
    }
    let space = TextBuilder::new(1).charset("a").build().unwrap();
    let value = SpaceValue::Text("bbb".into());
    assert!(matches!(
        rlmesh_spaces::conform(&space, &value),
        rlmesh_spaces::Conformance::Range(_)
    ));
    assert!(value_from_space(&space, value).is_ok());
}

#[test]
fn array_kinds_read_as_tensors_of_the_space_dtype() {
    let bits = spec(
        &[2, 2],
        CoreDType::Uint8,
        WireKind::MultiBinary(MultiBinarySpec),
    );
    let value = value_from_space(
        &bits,
        SpaceValue::MultiBinary(vec![true, false, false, true]),
    )
    .unwrap();
    let tensor = value.as_tensor().unwrap();
    assert_eq!(
        (tensor.shape(), tensor.dtype()),
        (&[2usize, 2][..], DType::Uint8)
    );
    assert_eq!(tensor.tobytes(), [1, 0, 0, 1]);
    assert!(space_contains(&bits, &value));
    assert!(!space_contains(&bits, &Value::List(vec![Value::Int(1)])));
    let two = Value::List(vec![
        Value::List([1, 0].map(Value::Int).to_vec()),
        Value::List([2, 1].map(Value::Int).to_vec()),
    ]);
    assert!(!space_contains(&bits, &two));
    assert_eq!(
        value_to_space(&bits, &two).unwrap_err().to_string(),
        "$: [MultiBinary] element 2 is 2; an element is 0 or 1"
    );

    let flat = Value::List([1, 0, 0, 1].map(Value::Int).to_vec());
    assert_eq!(
        value_to_space(&bits, &flat).unwrap_err().to_string(),
        "$: the value's shape is (4,), and the space's is (2, 2)"
    );

    let counts = spec(
        &[2],
        CoreDType::Int64,
        WireKind::MultiDiscrete(MultiDiscreteSpec {
            nvec: vec![3, 4],
            ..Default::default()
        }),
    );
    let value = value_from_space(&counts, SpaceValue::MultiDiscrete(vec![2, 3])).unwrap();
    assert_eq!(value.kind(), ValueKind::Tensor);
    assert!(space_contains(&counts, &value));
    assert!(space_contains(
        &counts,
        &Value::List(vec![Value::Int(0), Value::Int(3)])
    ));
    assert!(!space_contains(
        &counts,
        &Value::List(vec![Value::Int(3), Value::Int(0)])
    ));
}

#[test]
fn a_box_tensor_shares_its_storage_and_another_shape_is_refused() {
    use rlmesh_spaces::spaces::BoxSpaceBuilder;

    let frame = BoxSpaceBuilder::unbounded([2, 3])
        .dtype(CoreDType::Uint8)
        .build()
        .unwrap();
    let tensor = Tensor::new(&[1, 2, 3, 4, 5, 6], &[1, 2, 3], DType::Uint8).unwrap();
    let Ok(SpaceValue::Box(encoded)) = value_to_space(&frame, &Value::Tensor(tensor.clone()))
    else {
        panic!("a Box value");
    };
    assert_eq!(encoded.shape(), [2, 3]);
    assert!(encoded.storage().ptr_eq(tensor.core().storage()));

    let ints = |items: &[i64]| Value::List(items.iter().copied().map(Value::Int).collect());
    let tensor = |shape: &[usize]| {
        Tensor::zeros(shape, DType::Uint8)
            .map(Value::Tensor)
            .unwrap()
    };
    for (value, shown) in [
        (tensor(&[2, 2, 3]), "(2, 2, 3)"),
        (tensor(&[3, 2]), "(3, 2)"),
        (ints(&[1, 2, 3, 4, 5, 6]), "(6,)"),
        (
            Value::List(vec![ints(&[1, 2, 3, 4]), ints(&[5, 6])]),
            "made of lists of different lengths",
        ),
    ] {
        assert_eq!(
            value_to_space(&frame, &value).unwrap_err().to_string(),
            format!("$: the value's shape is {shown}, and the space's is (2, 3)")
        );
    }
}

#[test]
fn tuples_take_a_tuple_or_a_list() {
    let child = spec(
        &[],
        CoreDType::Int64,
        WireKind::Discrete(rlmesh_spaces::types::DiscreteSpec { n: 2, start: 0 }),
    );
    let pair = spec(
        &[],
        CoreDType::Unspecified,
        WireKind::Tuple(TupleSpec {
            spaces: vec![child.clone(), child],
        }),
    );
    let value = value_from_space(
        &pair,
        SpaceValue::Tuple(vec![SpaceValue::Discrete(1), SpaceValue::Discrete(0)]),
    )
    .unwrap();
    assert_eq!(value, Value::Tuple(vec![Value::Int(1), Value::Int(0)]));
    assert!(space_contains(&pair, &value));
    assert!(space_contains(
        &pair,
        &Value::List(vec![Value::Int(1), Value::Int(1)])
    ));
    assert!(!space_contains(&pair, &Value::List(vec![Value::Int(1)])));
}

#[test]
fn a_choice_of_another_shape_is_a_value_error_and_one_of_another_type_a_type_error() {
    let choice = spec(
        &[],
        CoreDType::Int64,
        WireKind::Discrete(rlmesh_spaces::types::DiscreteSpec { n: 9, start: 0 }),
    );
    let ones = |shape: &[usize]| {
        let count = shape.iter().product::<usize>();
        Value::Tensor(Tensor::new(&vec![1; count], shape, DType::Uint8).unwrap())
    };
    assert!(value_to_space(&choice, &ones(&[1])).is_ok());
    let pair = Value::List(vec![Value::Int(1), Value::Int(2)]);
    for (wrong, shape) in [(ones(&[2]), "(2,)"), (pair, "(2,)"), (ones(&[0]), "(0,)")] {
        let err = value_to_space(&choice, &wrong).unwrap_err();
        assert_eq!(err.class(), crate::ErrorClass::ValueError);
        assert_eq!(
            err.to_string(),
            format!("$: the value's shape is {shape}, and the space's is ()")
        );
    }
    let pair = rlmesh_spaces::spaces::BoxSpaceBuilder::unbounded([2])
        .build()
        .unwrap();
    for space in [&choice, &pair] {
        let err = value_to_space(space, &Value::Text("left".into())).unwrap_err();
        assert_eq!(err.class(), crate::ErrorClass::TypeError);
    }
}

#[test]
fn an_integer_space_takes_a_tensor_of_any_integer_dtype_and_no_number_beyond_its_own() {
    use rlmesh_spaces::spaces::{DiscreteBuilder, MultiDiscreteBuilder};

    let many = MultiDiscreteBuilder::vector([9, 9])
        .dtype(CoreDType::Uint8)
        .build()
        .unwrap();
    let one = DiscreteBuilder::new(9)
        .dtype(CoreDType::Int16)
        .build()
        .unwrap();
    let of = |numbers: &[i64], dtype: DType| {
        let bytes = encode_i64_scalars(numbers, dtype.to_core()).unwrap();
        Value::Tensor(Tensor::new(&bytes, &[numbers.len()], dtype).unwrap())
    };
    for dtype in [DType::Int64, DType::Int32, DType::Int8, DType::Uint64] {
        let two = value_to_space(&many, &of(&[2, 8], dtype)).unwrap();
        assert_eq!(two, SpaceValue::MultiDiscrete(vec![2, 8]));
        let single = value_to_space(&one, &of(&[8], dtype)).unwrap();
        assert_eq!(single, SpaceValue::Discrete(8));
    }
    for (space, value, text) in [
        (
            &many,
            of(&[2, 300], DType::Int64),
            "$: 300 does not fit the space's uint8, which holds 0 to 255",
        ),
        (
            &many,
            of(&[-1, 2], DType::Int64),
            "$: -1 does not fit the space's uint8, which holds 0 to 255",
        ),
        (
            &one,
            of(&[-1], DType::Uint64),
            "$: 18446744073709551615 does not fit the space's int16, which holds -32768 to 32767",
        ),
        (
            &one,
            Value::Int(40_000),
            "$: 40000 does not fit the space's int16, which holds -32768 to 32767",
        ),
        (
            &many,
            of(&[2, 8], DType::Float32),
            "$: a float32 tensor does not go into the space's uint8",
        ),
    ] {
        let err = value_to_space(space, &value).unwrap_err();
        assert_eq!(err.class(), crate::ErrorClass::ValueError);
        assert_eq!(err.to_string(), text);
    }
}

#[test]
fn a_number_an_integer_box_does_not_hold_is_named_with_the_range() {
    let grip = rlmesh_spaces::spaces::BoxSpaceBuilder::unbounded([2])
        .dtype(CoreDType::Uint8)
        .build()
        .unwrap();
    let numbers = |last| Value::List(vec![Value::Int(1), last]);
    assert!(value_to_space(&grip, &numbers(Value::Int(255))).is_ok());
    let err = value_to_space(&grip, &numbers(Value::Int(300))).unwrap_err();
    assert_eq!(err.class(), crate::ErrorClass::ValueError);
    assert_eq!(
        err.to_string(),
        "$: 300 does not fit the space's uint8, which holds 0 to 255"
    );
    for float in [2.7, 2.0, f64::NAN] {
        let err = value_to_space(&grip, &numbers(Value::Float(float))).unwrap_err();
        assert_eq!(err.class(), crate::ErrorClass::TypeError);
    }
}
