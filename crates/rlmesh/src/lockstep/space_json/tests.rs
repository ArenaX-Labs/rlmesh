use rlmesh_spaces::validate_space;

use super::*;

fn boxed(dtype: DType, shape: &[i64], bounds: BoxBounds) -> SpaceSpec {
    SpaceSpec {
        shape: shape.to_vec(),
        dtype,
        spec: Some(SpaceKind::Box(BoxSpec {
            bounds: Some(bounds),
        })),
    }
}

fn uniform(low: f64, high: f64, dtype: DType) -> BoxBounds {
    BoxBounds::uniform(low, high, dtype).expect("bounds")
}

fn each(low: &[f64], high: &[f64], dtype: DType) -> BoxBounds {
    BoxBounds::elementwise(low, high, dtype).expect("bounds")
}

fn ints(low: &[i64], high: &[i64], dtype: DType) -> BoxBounds {
    let bytes = |edge| rlmesh_spaces::encode_i64_scalars(edge, dtype).expect("integers");
    BoxBounds::Elementwise {
        low: bytes(low),
        high: bytes(high),
    }
}

fn from_json(space: &Value) -> Result<SpaceSpec, String> {
    let [space, _] = read_spaces(&json!({"observation_space": space, "action_space": null}))?;
    Ok(space.expect("a space"))
}

fn details(space: &SpaceSpec) -> Value {
    let json = to_json(space);
    let back = from_json(&serde_json::from_str(&json.to_string()).expect("json"))
        .unwrap_or_else(|why| panic!("{why}: {json}"));
    validate_space(&back).expect("a valid space");
    assert_eq!(to_json(&back), json);
    json["details"].clone()
}

#[test]
fn a_box_of_no_dimensions_is_bounded_by_one_number_a_side() {
    for bounds in [
        uniform(-1.0, 0.5, DType::Float32),
        each(&[-1.0], &[0.5], DType::Float32),
    ] {
        let space = boxed(DType::Float32, &[], bounds);
        assert_eq!(details(&space), json!({"low": -1.0, "high": 0.5}));
        let back = from_json(&to_json(&space)).expect("a space");
        assert_eq!(
            back,
            boxed(DType::Float32, &[], uniform(-1.0, 0.5, DType::Float32))
        );
    }
}

#[test]
fn equal_bounds_are_equal_however_they_were_declared() {
    const INF: f64 = f64::INFINITY;
    let one = 0.1_f32;
    for (dtype, same, expected) in [
        (
            DType::Float32,
            vec![
                BoxBounds::Unbounded,
                uniform(-INF, INF, DType::Float32),
                each(&[-INF; 6], &[INF; 6], DType::Float32),
            ],
            json!({"low": "-inf", "high": "inf"}),
        ),
        (
            DType::Float32,
            vec![
                uniform(0.0, 0.1, DType::Float32),
                uniform(0.0, one.into(), DType::Float32),
                each(
                    &[0.0; 6],
                    &[0.1, one.into(), 0.1, 0.1, 0.1, 0.1],
                    DType::Float32,
                ),
            ],
            json!({"low": 0.0, "high": f64::from(one)}),
        ),
        (
            DType::Uint8,
            vec![
                BoxBounds::Unbounded,
                uniform(0.0, 255.0, DType::Uint8),
                uniform(-7.0, 300.0, DType::Uint8),
                ints(&[0; 6], &[255; 6], DType::Uint8),
                BoxBounds::Uniform {
                    low: vec![0],
                    high: vec![255],
                },
            ],
            json!({"low": 0, "high": 255}),
        ),
        (
            DType::Uint64,
            vec![BoxBounds::Unbounded, ints(&[0; 6], &[-1; 6], DType::Uint64)],
            json!({"low": 0, "high": u64::MAX}),
        ),
        (
            DType::Int64,
            vec![
                BoxBounds::Unbounded,
                ints(&[i64::MIN; 6], &[i64::MAX; 6], DType::Int64),
            ],
            json!({"low": i64::MIN, "high": i64::MAX}),
        ),
        (
            DType::Bool,
            vec![
                BoxBounds::Unbounded,
                uniform(0.0, 1.0, DType::Bool),
                ints(&[0; 6], &[1; 6], DType::Bool),
                BoxBounds::Elementwise {
                    low: vec![0; 6],
                    high: vec![1, 2, 255, 1, 1, 1],
                },
            ],
            json!({"low": false, "high": true}),
        ),
        (
            DType::Float64,
            vec![each(
                &[1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
                &[INF; 6],
                DType::Float64,
            )],
            json!({"low": {"shape": [3], "values": [1.0, 2.0, 3.0]}, "high": "inf"}),
        ),
        (
            DType::Int16,
            vec![
                ints(&[-1, -1, -1, 4, 4, 4], &[9, 8, 7, 6, 5, 4], DType::Int16),
                each(
                    &[-1.0, -1.0, -1.0, 4.0, 4.0, 4.0],
                    &[9.0, 8.0, 7.0, 6.0, 5.0, 4.0],
                    DType::Int16,
                ),
            ],
            json!({"low": {"shape": [2, 1], "values": [-1, 4]},
                   "high": {"shape": [2, 3], "values": [9, 8, 7, 6, 5, 4]}}),
        ),
    ] {
        for bounds in same {
            assert_eq!(details(&boxed(dtype, &[2, 3], bounds)), expected);
        }
    }
}

#[test]
fn an_edge_keeps_the_axes_it_varies_along_and_comes_back_whole() {
    let shape = [2_i64, 1, 3, 4];
    for axes in 0..16_u32 {
        let low: Vec<f64> = (0..24)
            .map(|i| {
                let at = [i / 12, 0, i / 4 % 3, i % 4];
                let kept = (0..4).filter(|axis| axes >> axis & 1 == 1);
                kept.map(|axis| at[axis] * 10_i32.pow(axis as u32))
                    .sum::<i32>()
                    .into()
            })
            .collect();
        let space = boxed(
            DType::Float32,
            &shape,
            each(&low, &[1e6; 24], DType::Float32),
        );
        let kept: Vec<i64> = (0..4)
            .map(|axis| {
                if axes >> axis & 1 == 1 {
                    shape[axis]
                } else {
                    1
                }
            })
            .skip_while(|d| *d == 1)
            .collect();
        let edge = &details(&space)["low"];
        match kept.is_empty() {
            true => assert_eq!(edge, &json!(0.0)),
            false => assert_eq!(edge["shape"], json!(kept)),
        }
        let back = from_json(&to_json(&space)).expect("a space");
        let expected = match kept.is_empty() {
            true => uniform(0.0, 1e6, DType::Float32),
            false => each(&low, &[1e6; 24], DType::Float32),
        };
        assert_eq!(back, boxed(DType::Float32, &shape, expected));
    }
}

#[test]
fn an_edge_that_does_not_broadcast_is_refused_by_name() {
    let edge = |low: Value| {
        json!({"kind": "box", "shape": [2, 3], "dtype": "float32",
               "details": {"low": low, "high": 1.0}})
    };
    let array = |shape: Value, values: Value| edge(json!({"shape": shape, "values": values}));
    assert!(from_json(&array(json!([2, 1]), json!([0, 1]))).is_ok());
    for bad in [
        edge(Value::Null),
        edge(json!(true)),
        edge(json!("nan")),
        edge(json!([0.0])),
        array(json!([2]), json!([0, 1])),
        array(json!([1, 2, 3]), json!([0, 1, 2, 3, 4, 5])),
        array(json!([3]), json!([0, 1])),
        array(json!([0]), json!([])),
        array(json!([usize::MAX, 3]), json!([0, 1, 2])),
    ] {
        let why = from_json(&bad).expect_err("not an edge");
        assert!(why.contains("no valid low bound of float32"), "{why}");
    }
    let mut empty = array(json!([1]), json!([0]));
    empty["shape"] = json!([3, 0]);
    assert!(from_json(&empty).is_err());
}

#[test]
fn a_box_of_no_dimensions_has_one_low_and_one_high() {
    for bounds in [
        uniform(-1.0, 2.0, DType::Float32),
        each(&[-1.0], &[2.0], DType::Float32),
    ] {
        let json = to_json(&boxed(DType::Float32, &[], bounds));
        assert_eq!(json["shape"], json!([]));
        assert_eq!(json["details"], json!({"low": -1.0, "high": 2.0}));
        let back = from_json(&json).expect("a space");
        assert_eq!(
            back,
            boxed(DType::Float32, &[], uniform(-1.0, 2.0, DType::Float32))
        );
    }
}

#[test]
fn bounds_are_counted_whatever_stands_beside_them() {
    let huge = |beside: &[(&str, Value)]| {
        let mut space = json!({
            "kind": "box", "shape": [1_u64 << 40, 2], "dtype": "uint8",
            "details": {"low": {"shape": [2], "values": [0, 1]}, "high": 9},
        });
        for (key, value) in beside {
            space["details"][key] = value.clone();
        }
        space
    };
    let tuple = |spaces: Value, beside: Value| {
        json!({"kind": "tuple", "shape": [], "dtype": "float32",
               "details": {"spaces": spaces, "low": beside, "high": 0}})
    };
    let dict = json!({"kind": "dict", "shape": [], "dtype": "float32",
                      "details": {"keys": ["a"], "spaces": {"a": huge(&[])}}});
    for space in [
        huge(&[]),
        huge(&[("spaces", json!({}))]),
        huge(&[("spaces", json!([]))]),
        huge(&[("spaces", json!({"a": 1})), ("keys", json!([]))]),
        huge(&[("bounds_kind", json!("unbounded"))]),
        tuple(
            json!([huge(&[("spaces", json!({}))])]),
            json!({"shape": []}),
        ),
        dict,
    ] {
        let why = from_json(&space).expect_err("too large whole");
        assert!(why.contains("4398046511104 bytes in memory"), "{why}");
        assert!(why.contains("for observation"), "{why}");
    }
}
