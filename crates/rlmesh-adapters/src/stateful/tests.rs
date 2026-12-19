use super::*;
use rlmesh_spaces::{DType, DictSpec, SpaceKind, SpaceSpec};

fn frame(base: u8) -> Tensor {
    Tensor::from_vec(vec![base, base + 1], vec![2], DType::Uint8).expect("frame")
}

fn flat(shape: Vec<i64>, dtype: DType) -> SpaceSpec {
    SpaceSpec {
        shape,
        dtype,
        spec: None,
    }
}

#[test]
fn advance_step_holds_an_episode_to_consecutive_steps() {
    let mut buffers = FrameBuffers::new();
    buffers.advance_step("ep", 7).expect("first step");
    buffers.advance_step("ep", 8).expect("next step");
    let repeat = buffers.advance_step("ep", 8).unwrap_err().to_string();
    assert!(repeat.contains("step 8 arrived after step 8"), "{repeat}");
    let gap = buffers.advance_step("ep", 11).unwrap_err().to_string();
    assert!(gap.contains("expected 9"), "{gap}");
    buffers
        .advance_step("other", 0)
        .expect("independent episode");
    buffers.evict("ep");
    buffers.advance_step("ep", 0).expect("fresh after eviction");
}

#[test]
fn frame_buffers_report_held_episodes_and_bytes() {
    let mut buffers = FrameBuffers::new();
    assert_eq!((buffers.episodes(), buffers.state_bytes()), (0, 0));

    buffers.episode("ep-1").insert(
        NodePath::root().push_key("image"),
        Window::from([frame(1), frame(2)]),
    );
    buffers
        .episode("ep-2")
        .insert(NodePath::root().push_key("image"), Window::from([frame(3)]));
    assert_eq!(buffers.episodes(), 2);
    assert_eq!(buffers.state_bytes(), 6);
    assert!(buffers.holds("ep-1") && !buffers.holds("ep-3"));

    buffers.evict("ep-1");
    assert!(!buffers.holds("ep-1"));
    assert_eq!((buffers.episodes(), buffers.state_bytes()), (1, 2));
    buffers.clear();
    assert_eq!((buffers.episodes(), buffers.state_bytes()), (0, 0));
}

#[test]
fn split_chunk_unstacks_a_tensor_leading_axis() {
    let chunk = Tensor::from_vec(vec![0, 1, 2, 3, 4, 5], vec![3, 2], DType::Uint8).unwrap();
    let steps = split_chunk(Value::Tensor(chunk)).expect("split");
    assert_eq!(steps.len(), 3);
    let bytes: Vec<Vec<u8>> = steps
        .iter()
        .map(|step| match step {
            Value::Tensor(t) => {
                assert_eq!(t.shape(), &[2]);
                assert_eq!(t.dtype(), DType::Uint8);
                t.to_contiguous_bytes().into_owned()
            }
            other => panic!("expected tensor, got {other:?}"),
        })
        .collect();
    assert_eq!(bytes, vec![vec![0u8, 1], vec![2, 3], vec![4, 5]]);

    let listed =
        split_chunk(Value::List(vec![Value::Number(1.0), Value::Number(2.0)])).expect("list");
    assert_eq!(listed.len(), 2);
    assert_eq!(split_chunk(Value::Number(7.0)).expect("leaf").len(), 1);

    let scalar = Tensor::from_vec(vec![9], vec![], DType::Uint8).unwrap();
    assert_eq!(split_chunk(Value::Tensor(scalar)).expect("scalar").len(), 1);
}

#[test]
fn split_chunk_unstacks_a_map_per_leaf() {
    let arm = Tensor::from_vec(vec![0, 1, 2, 3], vec![2, 2], DType::Uint8).unwrap();
    let grip = Tensor::from_vec(vec![7, 8], vec![2, 1], DType::Uint8).unwrap();
    let chunk = Value::Map(BTreeMap::from([
        ("arm".to_owned(), Value::Tensor(arm)),
        ("grip".to_owned(), Value::Tensor(grip)),
    ]));
    let steps = split_chunk(chunk).expect("split map");
    assert_eq!(steps.len(), 2);
    for (i, step) in steps.iter().enumerate() {
        let map = match step {
            Value::Map(m) => m,
            other => panic!("expected map, got {other:?}"),
        };
        match map.get("arm") {
            Some(Value::Tensor(t)) => {
                assert_eq!(t.shape(), &[2]);
                assert_eq!(
                    t.to_contiguous_bytes().into_owned(),
                    vec![i as u8 * 2, i as u8 * 2 + 1]
                );
            }
            other => panic!("expected arm tensor, got {other:?}"),
        }
        match map.get("grip") {
            Some(Value::Tensor(t)) => {
                assert_eq!(t.shape(), &[1]);
                assert_eq!(t.to_contiguous_bytes().into_owned(), vec![7 + i as u8]);
            }
            other => panic!("expected grip tensor, got {other:?}"),
        }
    }

    let three = Tensor::from_vec(vec![0, 1, 2], vec![3], DType::Uint8).unwrap();
    let two = Tensor::from_vec(vec![0, 1], vec![2], DType::Uint8).unwrap();
    let ragged = Value::Map(BTreeMap::from([
        ("a".to_owned(), Value::Tensor(three)),
        ("b".to_owned(), Value::Tensor(two)),
    ]));
    assert!(split_chunk(ragged).is_err());
}

#[test]
fn bridge_flat_box_keys_under_root_envelope() {
    use crate::plans::OBS_ROOT_KEY;
    let tensor = Tensor::from_vec(vec![1, 2, 3, 4], vec![4], DType::Uint8).expect("tensor");
    let value = SpaceValue::Box(tensor.clone());
    let space = flat(vec![4], DType::Uint8);
    let referenced: BTreeSet<String> = [OBS_ROOT_KEY.to_owned()].into_iter().collect();

    let map = space_value_to_obs_map(&value, &space, &referenced).expect("bridge");
    assert_eq!(map.len(), 1);
    assert_eq!(map.get(OBS_ROOT_KEY), Some(&Value::Tensor(tensor)));
}

#[test]
fn bridge_discrete_becomes_number() {
    use crate::plans::OBS_ROOT_KEY;
    let value = SpaceValue::Discrete(7);
    let space = flat(vec![], DType::Int64);
    let referenced: BTreeSet<String> = [OBS_ROOT_KEY.to_owned()].into_iter().collect();

    let map = space_value_to_obs_map(&value, &space, &referenced).expect("bridge");
    assert_eq!(map.get(OBS_ROOT_KEY), Some(&Value::Int(7)));
}

#[test]
fn bridge_dict_selects_referenced_top_level_keys() {
    let cam = Tensor::from_vec(vec![9, 8], vec![2], DType::Uint8).expect("cam");
    let unused = Tensor::from_vec(vec![1], vec![1], DType::Uint8).expect("unused");
    let value = SpaceValue::Dict(
        [
            ("cam".to_owned(), SpaceValue::Box(cam.clone())),
            ("unused".to_owned(), SpaceValue::Box(unused)),
        ]
        .into_iter()
        .collect(),
    );
    let space = SpaceSpec {
        shape: vec![],
        dtype: DType::Uint8,
        spec: Some(SpaceKind::Dict(DictSpec {
            keys: vec!["cam".to_owned(), "unused".to_owned()],
            spaces: vec![flat(vec![2], DType::Uint8), flat(vec![1], DType::Uint8)],
        })),
    };
    let referenced: BTreeSet<String> = ["cam".to_owned()].into_iter().collect();

    let map = space_value_to_obs_map(&value, &space, &referenced).expect("bridge");
    assert_eq!(map.len(), 1);
    assert_eq!(map.get("cam"), Some(&Value::Tensor(cam)));
    assert!(!map.contains_key("unused"));
}

#[test]
fn value_max_abs_diff_measures_numeric_drift() {
    let tensor = |values: &[f32]| {
        Value::Tensor(crate::apply::value::tensor_from_f32(
            vec![values.len() as i64],
            values,
        ))
    };
    assert_eq!(
        value_max_abs_diff(&Value::Number(1.0), &Value::Number(1.0)),
        Some(0.0)
    );
    assert_eq!(
        value_max_abs_diff(&Value::Number(1.0), &Value::Number(3.5)),
        Some(2.5)
    );
    assert_eq!(
        value_max_abs_diff(&tensor(&[1.0, 2.0]), &tensor(&[1.0, 2.0])),
        Some(0.0)
    );
    assert_eq!(
        value_max_abs_diff(&tensor(&[1.0, 2.0]), &tensor(&[1.0, 5.0])),
        Some(3.0)
    );
    assert!(value_max_abs_diff(&tensor(&[1.0]), &tensor(&[1.0, 2.0])).is_none());
    assert!(value_max_abs_diff(&Value::Number(1.0), &tensor(&[1.0])).is_none());
}

#[test]
fn value_max_abs_diff_recurses_through_every_host_value_kind() {
    let map = |entries: &[(&str, Value)]| {
        Value::Map(
            entries
                .iter()
                .map(|(key, value)| ((*key).to_owned(), value.clone()))
                .collect(),
        )
    };
    for (left, right, want) in [
        (Value::Int(3), Value::Int(-2), Some(5.0)),
        (
            Value::Int(i64::MAX),
            Value::Int(i64::MIN),
            Some(u64::MAX as f64),
        ),
        (Value::Bool(true), Value::Bool(true), Some(0.0)),
        (Value::Bool(true), Value::Bool(false), Some(1.0)),
        (Value::None, Value::None, Some(0.0)),
        (
            Value::List(vec![Value::Int(1), Value::Number(2.0)]),
            Value::List(vec![Value::Int(4), Value::Number(2.5)]),
            Some(3.0),
        ),
        (
            Value::Tuple(vec![Value::Number(1.0)]),
            Value::Tuple(vec![Value::Number(1.0), Value::Number(2.0)]),
            None,
        ),
        (
            Value::List(vec![Value::Number(1.0)]),
            Value::Tuple(vec![Value::Number(1.0)]),
            None,
        ),
        (
            map(&[("a", Value::Number(1.0)), ("b", Value::Int(2))]),
            map(&[("a", Value::Number(1.5)), ("b", Value::Int(0))]),
            Some(2.0),
        ),
        (
            map(&[("a", Value::Number(1.0))]),
            map(&[("b", Value::Number(1.0))]),
            None,
        ),
        (
            map(&[("a", Value::Number(1.0))]),
            map(&[("a", Value::Number(1.0)), ("b", Value::Number(1.0))]),
            None,
        ),
        (Value::Int(1), Value::Number(1.0), None),
    ] {
        assert_eq!(
            value_max_abs_diff(&left, &right),
            want,
            "{left:?} vs {right:?}"
        );
    }
}

#[test]
fn an_env_action_tensor_converts_to_its_space_kind() {
    let action =
        |values: &[f32]| crate::apply::value::tensor_from_f32(vec![values.len() as i64], values);
    let space = |shape: Vec<i64>, kind: SpaceKind| SpaceSpec {
        shape,
        dtype: DType::Int64,
        spec: Some(kind),
    };
    let discrete = space(
        vec![],
        SpaceKind::Discrete(rlmesh_spaces::DiscreteSpec { n: 4, start: 0 }),
    );
    let multi_binary = space(
        vec![3],
        SpaceKind::MultiBinary(rlmesh_spaces::MultiBinarySpec),
    );
    let multi_discrete = space(
        vec![2],
        SpaceKind::MultiDiscrete(rlmesh_spaces::MultiDiscreteSpec {
            nvec: vec![5, 5],
            start: vec![],
        }),
    );
    for (values, space, want) in [
        (&[2.0][..], &discrete, SpaceValue::Discrete(2)),
        (
            &[0.0, -0.5, 1.0],
            &multi_binary,
            SpaceValue::MultiBinary(vec![false, true, true]),
        ),
        (
            &[3.0, -1.0],
            &multi_discrete,
            SpaceValue::MultiDiscrete(vec![3, -1]),
        ),
    ] {
        assert_eq!(
            tensor_to_space_value(action(values), space).expect("converts"),
            want
        );
    }
    for (values, space) in [
        (&[2.5][..], &discrete),
        (&[][..], &discrete),
        (&[1.0, f32::NAN], &multi_discrete),
    ] {
        assert!(
            tensor_to_space_value(action(values), space).is_err(),
            "{values:?}"
        );
    }
}

#[test]
fn a_chunk_starts_past_the_last_recorded_action_or_at_the_last_observed_step() {
    let adapter = previous_adapter();
    let mut buffers = FrameBuffers::new();
    assert_eq!(buffers.chunk_start("ep"), 0);
    buffers.advance_step("ep", 5).unwrap();
    assert_eq!(buffers.chunk_start("ep"), 5);
    for step in 5..8 {
        record_action(
            &adapter,
            &vector(&[0.0, 1.0, 2.0]),
            &mut buffers,
            "ep",
            step,
        )
        .unwrap();
    }
    assert_eq!(buffers.chunk_start("ep"), 8);
    for step in 6..=9 {
        buffers.advance_step("ep", step).unwrap();
    }
    assert_eq!(buffers.chunk_start("ep"), 9);
    assert_eq!(buffers.chunk_start("other"), 0);
}

#[test]
fn a_cut_chunk_forgets_the_actions_that_never_ran_and_the_next_starts_where_it_was_cut() {
    let adapter = previous_adapter();
    let mut buffers = FrameBuffers::new();
    buffers.advance_step("ep", 7).unwrap();
    for (step, value) in (7..11).zip([1.0, 2.0, 3.0, 4.0]) {
        record_action(
            &adapter,
            &vector(&[value, 0.0, 0.0]),
            &mut buffers,
            "ep",
            step,
        )
        .unwrap();
    }
    assert_eq!(buffers.chunk_start("ep"), 11);
    buffers.forget_actions_from("ep", 8);
    buffers.forget_actions_from("other", 8);
    buffers.advance_step("ep", 8).unwrap();
    assert_eq!(buffers.chunk_start("ep"), 8);
}

fn stacked_adapter(stack: u32) -> ResolvedAdapter {
    strided_adapter(stack, None, StackPad::First, None)
}

fn strided_adapter(
    stack: u32,
    offsets: Option<Vec<i32>>,
    stack_pad: StackPad,
    normalize: Option<(f64, f64)>,
) -> ResolvedAdapter {
    let mut image = serde_json::json!({
        "type": "image", "role": "image/primary", "stack": stack,
        "resample": "bilinear_aa", "dtype": "uint8",
    });
    if let Some(offsets) = offsets {
        image["offsets"] = serde_json::json!(offsets);
    }
    if stack_pad == StackPad::Black {
        image["stack_pad"] = serde_json::json!("black");
    }
    if let Some((low, high)) = normalize {
        image["normalize"] = serde_json::json!([low, high]);
        image["dtype"] = serde_json::json!("float32");
    }
    images_adapter(&[("cam", "cam", image)])
}

fn images_adapter(inputs: &[(&str, &str, serde_json::Value)]) -> ResolvedAdapter {
    let roles = ["image/primary", "image/secondary"];
    let mut tags = serde_json::Map::new();
    let mut keys = Vec::new();
    let mut model = serde_json::Map::new();
    for (i, (placement, source, input)) in inputs.iter().enumerate() {
        let mut input = input.clone();
        input["role"] = serde_json::json!(roles[i]);
        tags.insert(
            (*source).to_owned(),
            serde_json::json!({"type": "image", "role": roles[i]}),
        );
        keys.push(*source);
        match placement.split_once('/') {
            Some((outer, inner)) => {
                model
                    .entry(outer.to_owned())
                    .or_insert_with(|| serde_json::json!({}))[inner] = input;
            }
            None => {
                model.insert((*placement).to_owned(), input);
            }
        }
    }
    let tags: crate::spec::EnvTags = serde_json::from_value(serde_json::json!({
        "observation": tags, "action": {"components": [{"dim": 1}]},
    }))
    .expect("env tags");
    let spec: crate::spec::ModelSpec = serde_json::from_value(serde_json::json!({
        "input": model, "output": {"components": [{"dim": 1}]},
    }))
    .expect("model spec");
    let camera = serde_json::json!({"kind": "box", "shape": [1, 1, 3], "dtype": "uint8"});
    let obs: crate::space_view::SpaceView = serde_json::from_value(serde_json::json!({
        "kind": "dict", "dtype": "unspecified", "keys": keys,
        "children": vec![camera; keys.len()],
    }))
    .expect("obs space");
    let act: crate::space_view::SpaceView =
        serde_json::from_str(r#"{"kind":"box","shape":[1],"dtype":"float32"}"#)
            .expect("action space");
    crate::resolve::resolve(&tags, &obs, &act, &spec, false).expect("resolves")
}

fn tagged_obs(tag: u8) -> BTreeMap<String, Value> {
    let image =
        Tensor::from_vec(vec![tag, tag, tag], vec![1, 1, 3], DType::Uint8).expect("tagged frame");
    [("cam".to_owned(), Value::Tensor(image))]
        .into_iter()
        .collect()
}

fn cam_stack(payload: &Value) -> (Vec<i64>, Vec<u8>) {
    let Value::Map(map) = payload else {
        panic!("payload not a map: {payload:?}");
    };
    match map.get("cam").expect("cam present") {
        Value::Tensor(tensor) => (
            tensor.shape().to_vec(),
            tensor.to_contiguous_bytes().into_owned(),
        ),
        other => panic!("cam not a tensor: {other:?}"),
    }
}

#[test]
fn a_dotted_key_and_the_nested_path_it_renders_like_keep_separate_windows() {
    use crate::apply::NoCustoms;
    use crate::path::NodePath;

    let dotted = NodePath::root().push_key("camera.rgb");
    let nested = NodePath::root().push_key("camera").push_key("rgb");
    assert_eq!(dotted.to_string(), nested.to_string());
    let image = serde_json::json!({"type": "image", "stack": 2});
    let adapter = images_adapter(&[
        ("camera.rgb", "primary", image.clone()),
        ("camera/rgb", "secondary", image),
    ]);
    let obs = |primary: u8, secondary: u8| -> BTreeMap<String, Value> {
        let frame = |tag| {
            Value::Tensor(Tensor::from_vec(vec![tag; 3], vec![1, 1, 3], DType::Uint8).unwrap())
        };
        [
            ("primary".to_owned(), frame(primary)),
            ("secondary".to_owned(), frame(secondary)),
        ]
        .into_iter()
        .collect()
    };
    let mut buffers = FrameBuffers::new();
    let mut payload = Value::Number(0.0);
    for (step, (primary, secondary)) in [(10, 100), (11, 101)].into_iter().enumerate() {
        payload = assemble_obs(
            &adapter,
            &obs(primary, secondary),
            "ep",
            step as i64,
            &mut buffers,
            &NoCustoms,
            &NoEncodings,
        )
        .expect("assemble");
    }
    let mut bytes = |path: &NodePath| {
        let Value::Tensor(tensor) =
            crate::apply::lookup::resolve_source_mut(&mut payload, path).unwrap()
        else {
            panic!("stacked input is not a tensor")
        };
        tensor.to_contiguous_bytes().into_owned()
    };
    assert_eq!(bytes(&dotted), vec![10, 10, 10, 11, 11, 11]);
    assert_eq!(bytes(&nested), vec![100, 100, 100, 101, 101, 101]);
}

#[test]
fn contiguous_stack_bytes_are_frozen() {
    use crate::apply::NoCustoms;

    let adapter = stacked_adapter(3);
    let mut buffers = FrameBuffers::new();
    let step = |adapter: &ResolvedAdapter, tag: u8, buffers: &mut FrameBuffers| {
        cam_stack(
            &assemble_obs(
                adapter,
                &tagged_obs(tag),
                "ep",
                0,
                buffers,
                &NoCustoms,
                &NoEncodings,
            )
            .expect("assemble"),
        )
    };

    assert_eq!(
        step(&adapter, 10, &mut buffers),
        (vec![3, 1, 1, 3], vec![10; 9])
    );
    assert_eq!(
        step(&adapter, 11, &mut buffers).1,
        vec![10, 10, 10, 10, 10, 10, 11, 11, 11]
    );
    assert_eq!(
        step(&adapter, 12, &mut buffers).1,
        vec![10, 10, 10, 11, 11, 11, 12, 12, 12]
    );
    assert_eq!(
        step(&adapter, 13, &mut buffers).1,
        vec![11, 11, 11, 12, 12, 12, 13, 13, 13]
    );
    assert_eq!(
        step(&adapter, 14, &mut buffers).1,
        vec![12, 12, 12, 13, 13, 13, 14, 14, 14]
    );
}

#[test]
fn a_strided_window_gathers_the_rldx_frame_table() {
    use crate::apply::NoCustoms;

    let adapter = strided_adapter(4, Some(vec![-6, -4, -2, 0]), StackPad::First, None);
    let mut buffers = FrameBuffers::new();
    let step = |tag: u8, buffers: &mut FrameBuffers| {
        cam_stack(
            &assemble_obs(
                &adapter,
                &tagged_obs(tag),
                "ep",
                0,
                buffers,
                &NoCustoms,
                &NoEncodings,
            )
            .expect("assemble"),
        )
    };
    let table: [(u8, [u8; 4]); 9] = [
        (0, [0, 0, 0, 0]),
        (1, [0, 0, 0, 1]),
        (2, [0, 0, 0, 2]),
        (3, [0, 0, 1, 3]),
        (4, [0, 0, 2, 4]),
        (5, [0, 1, 3, 5]),
        (6, [0, 2, 4, 6]),
        (7, [1, 3, 5, 7]),
        (8, [2, 4, 6, 8]),
    ];
    for (tag, expected) in table {
        let (shape, bytes) = step(tag, &mut buffers);
        assert_eq!(shape, vec![4, 1, 1, 3], "step {tag}: shape");
        let picked: Vec<u8> = bytes.chunks(3).map(|frame| frame[0]).collect();
        assert_eq!(picked, expected, "step {tag}");
    }
}

#[test]
fn a_black_pad_lands_on_the_plan_s_normalized_floor() {
    use crate::apply::NoCustoms;

    let adapter = strided_adapter(
        6,
        Some(vec![-25, -20, -15, -10, -5, 0]),
        StackPad::Black,
        Some((-1.0, 1.0)),
    );
    let mut buffers = FrameBuffers::new();
    let first = assemble_obs(
        &adapter,
        &tagged_obs(255),
        "ep",
        0,
        &mut buffers,
        &NoCustoms,
        &NoEncodings,
    )
    .expect("assemble");
    let Value::Map(map) = &first else {
        panic!("payload not a map");
    };
    let Value::Tensor(stacked) = map.get("cam").expect("cam") else {
        panic!("cam not a tensor");
    };
    assert_eq!(stacked.shape(), &[6, 1, 1, 3]);
    let values = crate::apply::value::to_f64_vec(stacked);
    assert_eq!(&values[..15], &[-1.0f64; 15]);
    assert_eq!(&values[15..], &[1.0f64; 3]);
    assert_eq!(buffers.state_bytes(), 26 * 3 * 4);
}

#[test]
fn observing_a_step_advances_the_window_exactly_like_assembling_one() {
    use crate::apply::NoCustoms;

    let adapter = strided_adapter(3, Some(vec![-4, -2, 0]), StackPad::First, None);
    let assembled = |buffers: &mut FrameBuffers, tag: u8| {
        cam_stack(
            &assemble_obs(
                &adapter,
                &tagged_obs(tag),
                "ep",
                0,
                buffers,
                &NoCustoms,
                &NoEncodings,
            )
            .expect("assemble"),
        )
        .1
    };

    let mut every_step = FrameBuffers::new();
    let mut expected = Vec::new();
    for tag in 0..8u8 {
        expected.push(assembled(&mut every_step, tag));
    }

    let mut chunked = FrameBuffers::new();
    for tag in 0..8u8 {
        if tag % 3 == 0 {
            assert_eq!(assembled(&mut chunked, tag), expected[tag as usize]);
        } else {
            observe_obs(&adapter, &tagged_obs(tag), "ep", &mut chunked).expect("observe");
        }
    }
}

fn previous_adapter() -> ResolvedAdapter {
    let tags: crate::spec::EnvTags = serde_json::from_str(
        r#"{"observation":{"g":{"type":"state","role":"proprio/gripper"}},
                "action":{"components":[{"role":"action/gripper","dim":1},
                                        {"role":"action/joint_pos","dim":2}]}}"#,
    )
    .expect("env tags");
    let spec: crate::spec::ModelSpec = serde_json::from_str(
        r#"{"input":{"type":"state","components":["proprio/gripper",
                    {"role":"action/joint_pos","source":"action","fill":-1.0}]},
                "output":{"components":[{"role":"action/gripper","dim":1},
                                        {"role":"action/joint_pos","dim":2}]}}"#,
    )
    .expect("model spec");
    let obs: crate::space_view::SpaceView = serde_json::from_str(
        r#"{"kind":"dict","dtype":"unspecified","keys":["g"],
                "children":[{"kind":"box","shape":[1],"dtype":"float32"}]}"#,
    )
    .expect("obs space");
    let act: crate::space_view::SpaceView =
        serde_json::from_str(r#"{"kind":"box","shape":[3],"dtype":"float32"}"#)
            .expect("action space");
    crate::resolve::resolve(&tags, &obs, &act, &spec, false).expect("resolves")
}

fn vector(values: &[f32]) -> Value {
    Value::Tensor(crate::apply::value::tensor_from_f32(
        vec![values.len() as i64],
        values,
    ))
}

fn assembled(adapter: &ResolvedAdapter, buffers: &mut FrameBuffers, step: i64) -> Vec<f32> {
    use crate::apply::NoCustoms;
    let raw = [("g".to_owned(), vector(&[9.0]))].into_iter().collect();
    match assemble_obs(adapter, &raw, "ep", step, buffers, &NoCustoms, &NoEncodings)
        .expect("assemble")
    {
        Value::Tensor(tensor) => crate::apply::value::to_f64_vec(&tensor)
            .into_iter()
            .map(|v| v as f32)
            .collect(),
        other => panic!("expected a tensor, got {other:?}"),
    }
}

fn executed(
    adapter: &ResolvedAdapter,
    buffers: &mut FrameBuffers,
    raw: &[f32],
    step: i64,
) -> SpaceValue {
    let space = SpaceSpec {
        shape: vec![3],
        dtype: DType::Float32,
        spec: Some(SpaceKind::Box(rlmesh_spaces::BoxSpec { bounds: None })),
    };
    apply_actions(
        adapter,
        vector(raw),
        &space,
        &NoEncodings,
        buffers,
        "ep",
        step,
    )
    .expect("apply")
}

#[test]
fn a_previous_action_part_reads_the_fill_then_the_raw_action_of_the_step_before() {
    let adapter = previous_adapter();
    let mut buffers = FrameBuffers::new();
    assert_eq!(assembled(&adapter, &mut buffers, 0), [9.0, -1.0, -1.0]);
    let env_action = executed(&adapter, &mut buffers, &[0.5, 7.0, 8.0], 0);
    assert!(matches!(env_action, SpaceValue::Box(_)));
    assert_eq!(assembled(&adapter, &mut buffers, 1), [9.0, 7.0, 8.0]);
    executed(&adapter, &mut buffers, &[0.5, 9.0, 10.0], 1);
    assert_eq!(assembled(&adapter, &mut buffers, 2), [9.0, 9.0, 10.0]);
    assert_eq!(buffers.state_bytes(), 3 * 4);
    buffers.evict("ep");
    assert_eq!(assembled(&adapter, &mut buffers, 0), [9.0, -1.0, -1.0]);
}

#[test]
fn a_missed_action_tick_is_loud() {
    let adapter = previous_adapter();
    let mut buffers = FrameBuffers::new();
    assembled(&adapter, &mut buffers, 0);
    let raw = [("g".to_owned(), vector(&[9.0]))].into_iter().collect();
    let err = assemble_obs(
        &adapter,
        &raw,
        "ep",
        1,
        &mut buffers,
        &crate::apply::NoCustoms,
        &NoEncodings,
    )
    .expect_err("no action was recorded for step 0")
    .to_string();
    assert!(
        err.contains("episode ep: the observation at step 1 reads the previous action but no action was recorded for step 0"),
        "{err}"
    );
    let err = record_action(&adapter, &vector(&[1.0]), &mut buffers, "ep", 0)
        .expect_err("width")
        .to_string();
    assert!(
        err.contains("has 1 elements but the action plan reads 3"),
        "{err}"
    );
}

#[test]
fn chunk_frames_recorded_under_their_steps_feed_the_replan() {
    let adapter = previous_adapter();
    let mut buffers = FrameBuffers::new();
    assembled(&adapter, &mut buffers, 0);
    for frame in 0..4 {
        let k = frame as f32;
        executed(&adapter, &mut buffers, &[0.0, 10.0 + k, 20.0 + k], frame);
    }
    assert_eq!(buffers.state_bytes(), 4 * 3 * 4);
    assert_eq!(assembled(&adapter, &mut buffers, 4), [9.0, 13.0, 23.0]);
    for frame in 0..4 {
        let k = frame as f32;
        executed(
            &adapter,
            &mut buffers,
            &[0.0, 30.0 + k, 40.0 + k],
            4 + frame,
        );
    }
    assert_eq!(assembled(&adapter, &mut buffers, 6), [9.0, 31.0, 41.0]);
    executed(&adapter, &mut buffers, &[0.0, 50.0, 60.0], 6);
    assert_eq!(assembled(&adapter, &mut buffers, 7), [9.0, 50.0, 60.0]);
}

#[test]
fn a_route_without_an_action_source_part_records_nothing() {
    let adapter = stacked_adapter(2);
    let mut buffers = FrameBuffers::new();
    record_action(&adapter, &Value::Number(1.0), &mut buffers, "ep", 0).expect("no-op");
    assert_eq!((buffers.episodes(), buffers.state_bytes()), (0, 0));
    assert!(!adapter.reads_previous_action());
}

#[test]
fn assemble_obs_stacks_each_episode_independently_across_autoreset() {
    use crate::apply::NoCustoms;

    let adapter = stacked_adapter(2);
    let stack = |adapter: &ResolvedAdapter, tag: u8, episode: &str, buffers: &mut FrameBuffers| {
        let payload = assemble_obs(
            adapter,
            &tagged_obs(tag),
            episode,
            0,
            buffers,
            &NoCustoms,
            &NoEncodings,
        )
        .unwrap();
        let (shape, bytes) = cam_stack(&payload);
        assert_eq!(shape, vec![2, 1, 1, 3]);
        bytes
    };

    let mut buffers = FrameBuffers::new();

    assert_eq!(stack(&adapter, 10, "ep-a", &mut buffers), vec![10; 6]);
    assert_eq!(stack(&adapter, 20, "ep-b", &mut buffers), vec![20; 6]);
    assert_eq!(
        stack(&adapter, 11, "ep-a", &mut buffers),
        vec![10, 10, 10, 11, 11, 11]
    );
    assert_eq!(
        stack(&adapter, 21, "ep-b", &mut buffers),
        vec![20, 20, 20, 21, 21, 21]
    );

    buffers.evict("ep-a");
    assert_eq!(stack(&adapter, 30, "ep-c", &mut buffers), vec![30; 6]);
    assert_eq!(
        stack(&adapter, 22, "ep-b", &mut buffers),
        vec![21, 21, 21, 22, 22, 22]
    );
}
