use super::*;

fn space(shape: &[i64], dtype: DType, kind: SpaceKind) -> SpaceSpec {
    SpaceSpec {
        shape: shape.to_vec(),
        dtype,
        spec: Some(kind),
    }
}

fn boxed(shape: &[i64], dtype: DType, bounds: BoxBounds) -> SpaceSpec {
    space(
        shape,
        dtype,
        SpaceKind::Box(BoxSpec {
            bounds: Some(bounds),
        }),
    )
}

fn render(space: &SpaceSpec) -> String {
    serde_json::to_string(&space_spec_to_json(space).expect("renders")).unwrap()
}

#[test]
fn box_bounds_render_per_kind() {
    let uniform = boxed(
        &[3],
        DType::Float32,
        BoxBounds::uniform(-1.0, 1.0, DType::Float32).expect("bounds"),
    );
    assert_eq!(
        render(&uniform),
        r#"{"details":{"bounds_kind":"uniform","high":1.0,"low":-1.0},"dtype":"float32","kind":"box","shape":[3]}"#
    );
    let half = boxed(
        &[2],
        DType::Float64,
        BoxBounds::elementwise(
            &[f64::NEG_INFINITY, 0.0],
            &[2.5, f64::INFINITY],
            DType::Float64,
        )
        .expect("bounds"),
    );
    assert_eq!(
        render(&half),
        r#"{"details":{"bounds_kind":"elementwise","high":[2.5,null],"low":[null,0.0]},"dtype":"float64","kind":"box","shape":[2]}"#
    );
    let unbounded = boxed(&[1], DType::Float32, BoxBounds::Unbounded);
    assert_eq!(
        render(&unbounded),
        r#"{"details":{"bounds_kind":"unbounded"},"dtype":"float32","kind":"box","shape":[1]}"#
    );
    let none = space(
        &[1],
        DType::Float32,
        SpaceKind::Box(BoxSpec { bounds: None }),
    );
    assert_eq!(
        render(&none),
        r#"{"details":{"bounds_kind":null},"dtype":"float32","kind":"box","shape":[1]}"#
    );
}

#[test]
fn typed_bounds_stay_exact_in_their_dtype() {
    let bytes = |values: &[Scalar], dtype| encode_scalars(values, dtype).unwrap();
    let image = boxed(
        &[2, 2, 3],
        DType::Uint8,
        BoxBounds::Uniform {
            low: bytes(&[Scalar::Int(0)], DType::Uint8),
            high: bytes(&[Scalar::Int(255)], DType::Uint8),
        },
    );
    assert_eq!(
        render(&image),
        r#"{"details":{"bounds_kind":"uniform","high":255,"low":0},"dtype":"uint8","kind":"box","shape":[2,2,3]}"#
    );
    let wide = boxed(
        &[2],
        DType::Uint64,
        BoxBounds::Elementwise {
            low: bytes(&[Scalar::Int(0), Scalar::Int(1)], DType::Uint64),
            high: bytes(&[Scalar::Int(-1), Scalar::Int(i64::MAX)], DType::Uint64),
        },
    );
    assert_eq!(
        render(&wide),
        r#"{"details":{"bounds_kind":"elementwise","high":[18446744073709551615,9223372036854775807],"low":[0,1]},"dtype":"uint64","kind":"box","shape":[2]}"#
    );
    let truncated = boxed(
        &[1],
        DType::Int32,
        BoxBounds::Uniform {
            low: vec![0, 0, 0],
            high: vec![0, 0, 0, 0],
        },
    );
    assert!(matches!(
        space_spec_to_json(&truncated).unwrap_err(),
        SpaceJsonError::Bounds(_)
    ));
}

#[test]
fn every_rendered_space_reads_back_exactly() {
    let bytes = |values: &[Scalar], dtype| encode_scalars(values, dtype).unwrap();
    let spaces = [
        boxed(
            &[2],
            DType::Float64,
            BoxBounds::elementwise(
                &[f64::NEG_INFINITY, 0.1],
                &[1.0 / 3.0, f64::INFINITY],
                DType::Float64,
            )
            .expect("bounds"),
        ),
        boxed(
            &[2],
            DType::Uint64,
            BoxBounds::Elementwise {
                low: bytes(&[Scalar::Int(0), Scalar::Int(1)], DType::Uint64),
                high: bytes(&[Scalar::Int(-1), Scalar::Int(i64::MAX)], DType::Uint64),
            },
        ),
        boxed(
            &[3],
            DType::Int8,
            BoxBounds::Uniform {
                low: bytes(&[Scalar::Int(-128)], DType::Int8),
                high: bytes(&[Scalar::Int(127)], DType::Int8),
            },
        ),
        boxed(
            &[1],
            DType::Float32,
            BoxBounds::uniform(f64::NEG_INFINITY, 2.5, DType::Float32).expect("bounds"),
        ),
        boxed(&[1], DType::Float32, BoxBounds::Unbounded),
        space(
            &[2, 2],
            DType::Int64,
            SpaceKind::MultiDiscrete(MultiDiscreteSpec {
                nvec: vec![2, 3, 4, 5],
                ..Default::default()
            }),
        ),
        space(
            &[2, 2],
            DType::Int64,
            SpaceKind::MultiDiscrete(MultiDiscreteSpec {
                nvec: vec![2, 3, 4, 5],
                start: vec![-1, 0, 5, 9],
            }),
        ),
        space(
            &[2, 3],
            DType::Int8,
            SpaceKind::MultiBinary(MultiBinarySpec),
        ),
        space(
            &[],
            DType::Uint8,
            SpaceKind::Text(TextSpec {
                min_length: 1,
                max_length: 8,
                charset: "ab".into(),
            }),
        ),
        space(
            &[],
            DType::Unspecified,
            SpaceKind::Tuple(TupleSpec {
                spaces: vec![space(
                    &[],
                    DType::Int32,
                    SpaceKind::Discrete(DiscreteSpec { n: 4, start: -1 }),
                )],
            }),
        ),
    ];
    for spec in spaces {
        let json = space_spec_to_json(&spec).unwrap();
        assert_eq!(space_spec_from_json(&json).unwrap(), spec, "{json}");
    }
    let discrete = space(
        &[],
        DType::Int64,
        SpaceKind::Discrete(DiscreteSpec { n: 2, start: 0 }),
    );
    let dict = space(
        &[],
        DType::Unspecified,
        SpaceKind::Dict(DictSpec {
            keys: vec!["b".into(), "a".into()],
            spaces: vec![discrete.clone(), discrete],
        }),
    );
    let mut json = space_spec_to_json(&dict).unwrap();
    json["details"]["keys"] = json!(["b", "a"]);
    assert_eq!(space_spec_from_json(&json).unwrap(), dict);
    assert!(space_spec_from_json(&json!({"kind": "box"})).is_err());
}

#[test]
fn the_names_of_older_images_read_as_uniform_and_elementwise() {
    let read = |dtype: &str, details: Value| {
        space_spec_from_json(
            &json!({"kind": "box", "shape": [2], "dtype": dtype, "details": details}),
        )
    };
    let details = |kind: &str, low: Value, high: Value| json!({"bounds_kind": kind, "low": low, "high": high});
    for (dtype, old, new) in [
        (
            "uint8",
            details("typed_uniform", json!([0]), json!([255])),
            details("uniform", json!(0), json!(255)),
        ),
        (
            "uint64",
            details("typed_elementwise", json!([0, 1]), json!([u64::MAX, 9])),
            details("elementwise", json!([0, 1]), json!([u64::MAX, 9])),
        ),
        (
            "float32",
            details("uniform", json!(-0.1), json!(null)),
            details("uniform", json!(f64::from(-0.1_f32)), json!(null)),
        ),
        (
            "int64",
            details("uniform", json!(-5.0), json!(5.0)),
            details("uniform", json!(-5), json!(5)),
        ),
    ] {
        let space = read(dtype, old).expect("an older label");
        assert_eq!(space_spec_to_json(&space).unwrap()["details"], new);
    }
    for (low, high) in [
        (json!(0.5), json!(9)),
        (json!(null), json!(9)),
        (json!(0), json!(null)),
        (json!(300), json!(400)),
        (json!([0, 1]), json!(9)),
    ] {
        let refused = read("uint8", details("uniform", low.clone(), high));
        assert!(refused.is_err(), "{low}");
    }
}

#[test]
fn discrete_family_and_text() {
    let discrete = space(
        &[],
        DType::Int64,
        SpaceKind::Discrete(DiscreteSpec { n: 4, start: -1 }),
    );
    assert_eq!(
        render(&discrete),
        r#"{"details":{"n":4,"start":-1},"dtype":"int64","kind":"discrete","shape":[]}"#
    );
    let flat = space(&[5], DType::Int8, SpaceKind::MultiBinary(MultiBinarySpec));
    assert!(render(&flat).contains(r#""details":{"size":5}"#));
    let grid = space(
        &[2, 3],
        DType::Int8,
        SpaceKind::MultiBinary(MultiBinarySpec),
    );
    assert!(render(&grid).contains(r#""details":{"dims":[2,3]}"#));
    let matrix = space(
        &[2, 2],
        DType::Int64,
        SpaceKind::MultiDiscrete(MultiDiscreteSpec {
            nvec: vec![2, 3, 4, 5],
            ..Default::default()
        }),
    );
    assert!(render(&matrix).contains(r#""details":{"nvec":[[2,3],[4,5]]}"#));
    let vector = space(
        &[2],
        DType::Int64,
        SpaceKind::MultiDiscrete(MultiDiscreteSpec {
            nvec: vec![2, 3],
            ..Default::default()
        }),
    );
    assert!(render(&vector).contains(r#""details":{"nvec":[2,3]}"#));
    let text = space(
        &[],
        DType::Unspecified,
        SpaceKind::Text(TextSpec {
            min_length: 0,
            max_length: 8,
            charset: "ab".into(),
        }),
    );
    assert!(render(&text).contains(r#""details":{"charset":"ab","max_length":8,"min_length":0}"#));
}

#[test]
fn composites_nest_the_same_form() {
    let discrete = space(
        &[],
        DType::Int64,
        SpaceKind::Discrete(DiscreteSpec { n: 2, start: 0 }),
    );
    let tuple = space(
        &[],
        DType::Unspecified,
        SpaceKind::Tuple(TupleSpec {
            spaces: vec![discrete.clone()],
        }),
    );
    let dict = space(
        &[],
        DType::Unspecified,
        SpaceKind::Dict(DictSpec {
            keys: vec!["b".into(), "a".into()],
            spaces: vec![discrete, tuple],
        }),
    );
    assert_eq!(
        render(&dict),
        concat!(
            r#"{"details":{"spaces":{"#,
            r#""a":{"details":{"spaces":[{"details":{"n":2,"start":0},"dtype":"int64","kind":"discrete","shape":[]}]},"dtype":"float32","kind":"tuple","shape":[]},"#,
            r#""b":{"details":{"n":2,"start":0},"dtype":"int64","kind":"discrete","shape":[]}"#,
            r#"}},"dtype":"float32","kind":"dict","shape":[]}"#,
        )
    );
    let missing = SpaceSpec::default();
    assert!(matches!(
        space_spec_to_json(&missing).unwrap_err(),
        SpaceJsonError::Missing
    ));
}
