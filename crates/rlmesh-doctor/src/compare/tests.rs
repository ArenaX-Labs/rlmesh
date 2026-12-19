use std::collections::BTreeMap;

use rlmesh_spaces::spaces::{BoxSpaceBuilder, DictSpaceBuilder};
use serde_json::json;

use super::*;

#[test]
fn probe_actions_stay_in_range_and_zero_only_the_open_elements() {
    let space = BoxSpaceBuilder::tensor(
        vec![2.0, f64::NEG_INFINITY, 2.0, f64::NEG_INFINITY],
        vec![5.0, 5.0, f64::INFINITY, f64::INFINITY],
        vec![4],
    )
    .dtype(DType::Float64)
    .build()
    .expect("box space");
    let values = |action: SpaceValue| -> Vec<f64> {
        assert!(
            matches!(conform(&space, &action), Conformance::Ok),
            "action must conform to its own space: {action:?}"
        );
        let SpaceValue::Box(tensor) = action else {
            panic!("expected a Box value, got {action:?}");
        };
        tensor_f64(&tensor).expect("decode")
    };

    const NEUTRAL: [f64; 4] = [3.5, 0.0, 2.0, 0.0];
    assert_eq!(values(neutral_action(&space).expect("neutral")), NEUTRAL);

    let first = values(bounded_action(&space, ENV_STEP_SEED).expect("bounded"));
    let second = values(bounded_action(&space, ENV_STEP_SEED + 1).expect("bounded"));
    for values in [&first, &second] {
        assert!((2.0..=5.0).contains(&values[0]), "{values:?}");
        assert_eq!(&values[1..], &NEUTRAL[1..], "open elements stay neutral");
    }
    assert_ne!(
        first[0], second[0],
        "the bounded element must move between steps, or the preview is a still"
    );
}

#[test]
fn typed_bounds_broadcast_their_first_scalar_like_the_sampler() {
    let pair = |value: f64| {
        encode_scalars(
            &[Scalar::Float(value), Scalar::Float(value + 1.0)],
            DType::Float64,
        )
        .expect("encode bounds")
    };
    let spec = BoxSpec {
        bounds: Some(BoxBounds::TypedUniform(rlmesh_spaces::TypedUniformBounds {
            low: pair(2.0),
            high: pair(5.0),
        })),
    };
    assert_eq!(
        box_bounds(&spec, 3, DType::Float64),
        (vec![2.0; 3], vec![5.0; 3])
    );
}

#[test]
fn env_contract_gates_the_branch_the_image_actually_serves() {
    let delta_tags = json!({
        "observation": {"eef": {"kind": "state", "role": "proprio/eef_pos"}},
        "action": {"components": [{"role": "action/delta_eef_pos", "dim": 3}]},
    });
    let abs_tags = json!({
        "observation": {"eef": {"kind": "state", "role": "proprio/eef_pos"}},
        "action": {"components": [{"role": "action/eef_pos", "dim": 3}]},
    });
    let contracts = json!({
        "discriminants": ["action_type"],
        "branches": [
            {"params": {"action_type": "delta"}, "default": true, "env_tags": delta_tags},
            {"params": {"action_type": "abs"}, "default": false, "env_tags": abs_tags},
        ],
    });
    let delta = json!({"action_type": "delta"});
    let abs = json!({"action_type": "abs"});
    let cases = [
        (
            Value::Null,
            Value::Null,
            Value::Null,
            CheckStatus::Skip,
            None,
        ),
        (
            contracts.clone(),
            abs.clone(),
            abs_tags.clone(),
            CheckStatus::Pass,
            None,
        ),
        (
            contracts.clone(),
            delta.clone(),
            delta_tags.clone(),
            CheckStatus::Pass,
            None,
        ),
        (
            contracts.clone(),
            Value::Null,
            delta_tags.clone(),
            CheckStatus::Fail,
            Some("env_branch_missing"),
        ),
        (
            contracts.clone(),
            json!({"action_type": "joint"}),
            delta_tags.clone(),
            CheckStatus::Fail,
            Some("env_branch_undeclared"),
        ),
        (
            contracts.clone(),
            abs.clone(),
            delta_tags.clone(),
            CheckStatus::Fail,
            Some("env_contract_tags_mismatch"),
        ),
        (
            json!({"error": "make() needs a GPU"}),
            abs.clone(),
            abs_tags.clone(),
            CheckStatus::Fail,
            Some("env_contracts_unusable"),
        ),
    ];
    for (contracts, branch, tags, status, tag) in cases {
        let check = env_contract_check(&contracts, &branch, &tags);
        assert_eq!(check.status, status, "{branch}: {}", check.detail);
        assert_eq!(check.tags, tag.into_iter().collect::<Vec<_>>());
    }
}

#[test]
fn differences_ignore_number_representation_and_name_the_path() {
    let live = json!({"kind": "box", "shape": [3], "details": {"low": -1.0}});
    assert_eq!(
        first_difference(
            &live,
            &json!({"kind": "box", "shape": [3], "details": {"low": -1}})
        ),
        None
    );
    assert_eq!(
        first_difference(
            &live,
            &json!({"kind": "box", "shape": [4], "details": {"low": -1}})
        )
        .as_deref(),
        Some("$.shape[0]: 3 vs declared 4")
    );
    assert!(
        first_difference(&live, &json!({"kind": "box", "shape": [3]}))
            .unwrap()
            .starts_with("$.details")
    );
}

#[test]
fn max_abs_diff_covers_scalar_and_composite_values() {
    let a = SpaceValue::Tuple(vec![
        SpaceValue::Discrete(3),
        SpaceValue::MultiDiscrete(vec![1, 5]),
    ]);
    let b = SpaceValue::Tuple(vec![
        SpaceValue::Discrete(1),
        SpaceValue::MultiDiscrete(vec![1, 4]),
    ]);
    let stats = value_diff_stats(&a, &b).expect("comparable");
    assert_eq!(stats.max, 2.0);
    assert_eq!((stats.count, stats.differing), (3, 2));
    assert_eq!(stats.mean(), 1.0);
    assert_eq!(value_diff_stats(&a, &SpaceValue::Discrete(1)), None);
    let frames_a: Frames = vec![vec![a.clone()]];
    let frames_b: Frames = vec![vec![a.clone()], vec![b.clone()]];
    assert_eq!(frames_max_abs_diff(&frames_a, &frames_b), None);
    assert_eq!(frames_max_abs_diff(&frames_a, &frames_a), Some(0.0));

    let spread = trials_spread(&[frames_a.clone(), frames_a.clone(), vec![vec![b]]])
        .expect("comparable trials");
    assert_eq!(
        (spread.max, spread.elements, spread.comparisons),
        (2.0, 3, 2)
    );
    assert!((spread.mean() - 0.5).abs() < 1e-12);
    assert!((spread.differing_fraction() - 1.0 / 3.0).abs() < 1e-12);
    assert!(trials_spread(&[frames_a, frames_b]).is_none());
    assert!(trials_spread(&[]).is_none());
}

fn image_and_state_space() -> SpaceSpec {
    let image = BoxSpaceBuilder::scalar(0.0, 255.0, vec![10, 100, 1])
        .dtype(DType::Uint8)
        .build()
        .expect("image");
    let state = BoxSpaceBuilder::scalar(-1.0, 1.0, vec![2])
        .dtype(DType::Float32)
        .build()
        .expect("state");
    DictSpaceBuilder::new()
        .insert("cam", image)
        .insert("pos", state)
        .build()
        .expect("dict")
}

fn observation(flipped: usize, jump: u8, pos: f32) -> SpaceValue {
    let mut pixels = vec![10u8; 1000];
    pixels[..flipped].fill(10 + jump);
    SpaceValue::Dict(BTreeMap::from([
        (
            "cam".to_string(),
            SpaceValue::Box(
                Tensor::from_vec(pixels, vec![10, 100, 1], DType::Uint8).expect("tensor"),
            ),
        ),
        (
            "pos".to_string(),
            SpaceValue::Box(
                Tensor::from_vec(
                    [pos, 0.0].iter().flat_map(|v| v.to_le_bytes()).collect(),
                    vec![2],
                    DType::Float32,
                )
                .expect("tensor"),
            ),
        ),
    ]))
}

fn replay(observations: Vec<SpaceValue>, reward: f64) -> Replay {
    Replay {
        rewards: vec![reward; observations.len() - 1],
        dones: vec![false; observations.len() - 1],
        observations,
        reset_ms: 0.0,
    }
}

#[test]
fn replay_divergence_ranks_state_and_image_leaves_separately() {
    let space = image_and_state_space();
    let images = vec![vec!["cam".to_string()]];
    let base = replay(vec![observation(0, 0, 0.5); 3], 1.0);

    let same = compare_replays(&base, &base, &space, &images).expect("comparable");
    assert_eq!(same.steps, 2);
    assert_eq!((same.state_first, same.image_first), (None, None));

    let jitter = replay(
        vec![
            observation(0, 0, 0.5),
            observation(1000, 2, 0.5),
            observation(0, 0, 0.5),
        ],
        1.0,
    );
    let within = compare_replays(&base, &jitter, &space, &images).expect("comparable");
    assert_eq!((within.state_first, within.image_first), (None, None));
    assert_eq!(within.image_max, 2.0);

    let render = replay(
        vec![
            observation(0, 0, 0.5),
            observation(0, 0, 0.5),
            observation(1000, 30, 0.5),
        ],
        1.0,
    );
    let image_only = compare_replays(&base, &render, &space, &images).expect("comparable");
    assert_eq!(
        (image_only.state_first, image_only.image_first),
        (None, Some(2))
    );

    let physics = replay(
        vec![
            observation(0, 0, 0.5),
            observation(0, 0, 0.75),
            observation(0, 0, 0.5),
        ],
        1.0,
    );
    let state = compare_replays(&base, &physics, &space, &images).expect("comparable");
    assert_eq!(state.state_first, Some(1));
    assert!((state.state_max - 0.25).abs() < 1e-6);

    let reward = replay(vec![observation(0, 0, 0.5); 3], 2.0);
    let rewards = compare_replays(&base, &reward, &space, &images).expect("comparable");
    assert_eq!((rewards.state_first, rewards.state_max), (Some(1), 1.0));

    let short = replay(vec![observation(0, 0, 0.5); 2], 1.0);
    let ended = compare_replays(&base, &short, &space, &images).expect("comparable");
    assert_eq!((ended.steps, ended.state_first), (1, Some(1)));

    let mut found = Vec::new();
    image_leaves(&space, Vec::new(), &mut found);
    assert_eq!(found, images);
}

#[test]
fn replay_divergence_tolerates_a_few_hard_pixel_flips() {
    let space = image_and_state_space();
    let images = vec![vec!["cam".to_string()]];
    let base = replay(vec![observation(0, 0, 0.5); 2], 0.0);

    let flips = replay(vec![observation(5, 149, 0.5), observation(0, 0, 0.5)], 0.0);
    let within = compare_replays(&base, &flips, &space, &images).expect("comparable");
    assert_eq!(within.image_first, None);
    assert_eq!(within.image_max, 149.0);
    assert!((within.image_over_fraction - 0.005).abs() < 1e-12);

    let broken = replay(vec![observation(20, 149, 0.5), observation(0, 0, 0.5)], 0.0);
    let diverged = compare_replays(&base, &broken, &space, &images).expect("comparable");
    assert_eq!(diverged.image_first, Some(0));
    assert!((diverged.image_over_fraction - 0.02).abs() < 1e-12);
}

#[test]
fn action_range_is_the_widest_bounded_box_span() {
    let action = BoxSpaceBuilder::scalar(-1.0, 1.0, vec![7])
        .dtype(DType::Float32)
        .build()
        .expect("box");
    assert_eq!(action_range(&action), Some(2.0));
    let unbounded = BoxSpaceBuilder::unbounded(vec![3])
        .dtype(DType::Float32)
        .build()
        .expect("box");
    assert_eq!(action_range(&unbounded), None);
    let dict = DictSpaceBuilder::new()
        .insert(
            "arm",
            BoxSpaceBuilder::scalar(0.0, 5.0, vec![2])
                .build()
                .expect("box"),
        )
        .insert("gripper", action)
        .build()
        .expect("dict");
    assert_eq!(action_range(&dict), Some(5.0));
    assert_eq!(
        range_fraction_note(0.25, Some(2.0)),
        " (12.5% of the action range)"
    );
    assert_eq!(range_fraction_note(0.25, None), "");
}

#[test]
fn replay_drift_splits_on_tolerance_and_shape() {
    assert!(matches!(replay_drift(None, 1.0), Drift::Shape));
    assert!(matches!(replay_drift(Some(1.0), 1.0), Drift::Within(_)));
    assert!(matches!(replay_drift(Some(1.5), 1.0), Drift::Beyond(_)));
}

#[test]
fn stateful_verdict_is_informational_only_when_a_fresh_episode_clears_the_state() {
    let cleared = stateful_check(2.0, 1.0, Ok(Some(0.0)));
    assert_eq!(cleared.status, CheckStatus::Warn);
    assert_eq!(cleared.tags, ["stateful", "resets_on_episode_end"]);
    assert_eq!(cleared.metrics["resetMaxAbsDiff"], 0.0);

    let survives = stateful_check(2.0, 1.0, Ok(Some(2.0)));
    assert_eq!(survives.status, CheckStatus::Fail);
    assert_eq!(survives.tags, ["stateful"]);
    assert!(
        survives
            .detail
            .starts_with("state survives the episode end")
    );

    let shape = stateful_check(2.0, 1.0, Ok(None));
    assert_eq!(shape.status, CheckStatus::Fail);
    assert!(shape.tags.contains(&"nondeterministic_shape".to_string()));

    let failed = stateful_check(2.0, 1.0, Err("boom".to_string()));
    assert_eq!(failed.status, CheckStatus::Fail);
    assert!(failed.detail.ends_with("boom"));
}
