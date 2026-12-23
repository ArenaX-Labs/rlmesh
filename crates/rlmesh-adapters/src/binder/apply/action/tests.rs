use core::f64;

use crate::binder::plan::{ActionPlan, ActionSegment};
use crate::spec::Actuator;

fn numbers(values: &[f64]) -> Vec<f32> {
    values.iter().map(|&v| v as f32).collect()
}

fn segment() -> ActionSegment {
    ActionSegment {
        role: Some("action/gripper".to_owned()),
        stop: 1,
        fill: None,
        ..ActionSegment::filled(&Actuator::default())
    }
}

fn one_segment(
    scale: Option<f64>,
    invert: bool,
    threshold: Option<f64>,
    binarize: bool,
) -> ActionPlan {
    ActionPlan {
        segments: vec![ActionSegment {
            scale,
            invert,
            threshold,
            binarize,
            ..segment()
        }],
        clip: None,
        in_dim: 1,
        drops_nonfinite: false,
    }
}

#[test]
fn per_actuator_clip_clamps_to_its_range() {
    let plan = ActionPlan {
        segments: vec![
            ActionSegment {
                role: Some("action/a".to_owned()),
                clip: Some((-1.0, 1.0)),
                ..segment()
            },
            ActionSegment {
                role: Some("action/b".to_owned()),
                start: 1,
                stop: 2,
                clip: Some((-f64::consts::FRAC_PI_2, f64::consts::FRAC_PI_2)),
                ..segment()
            },
        ],
        clip: None,
        in_dim: 2,
        drops_nonfinite: false,
    };
    let got = ActionPlan::apply(&plan, &numbers(&[5.0, 5.0])).unwrap();
    assert_eq!(got[0], 1.0);
    assert!((got[1] - (f64::consts::FRAC_PI_2 as f32)).abs() < 1e-6);
}

#[test]
fn opaque_fill_segment_emits_the_constant() {
    let plan = ActionPlan {
        segments: vec![
            ActionSegment {
                role: Some("action/x".to_owned()),
                ..segment()
            },
            ActionSegment {
                role: None,
                stop: 0,
                fill: Some((3, 0.5)),
                ..segment()
            },
        ],
        clip: None,
        in_dim: 1,
        drops_nonfinite: false,
    };
    let got = ActionPlan::apply(&plan, &numbers(&[0.7])).unwrap();
    assert_eq!(got, vec![0.7, 0.5, 0.5, 0.5]);
}

#[test]
fn model_side_corrections_apply_before_env_side() {
    let plan = ActionPlan {
        segments: vec![ActionSegment {
            model_scale: Some(2.0),
            model_invert: true,
            invert: true,
            ..segment()
        }],
        clip: None,
        in_dim: 1,
        drops_nonfinite: false,
    };
    let out = ActionPlan::apply(&plan, &numbers(&[0.3])).unwrap();
    assert!((out[0] - 0.6).abs() < 1e-6);
}

fn apply_one(plan: &ActionPlan, value: f32) -> f32 {
    ActionPlan::apply(plan, &[value]).unwrap()[0]
}

#[test]
fn single_segment_corrections() {
    for (case, scale, invert, threshold, model_threshold, binarize, sent) in [
        (
            "invert flips the binary decision",
            None,
            true,
            None,
            None,
            true,
            &[(0.8, -1.0), (-0.8, 1.0)][..],
        ),
        (
            "scale multiplies the value",
            Some(2.0),
            false,
            None,
            None,
            false,
            &[(0.3, 0.6)],
        ),
        (
            "threshold recenters the binary split",
            None,
            false,
            Some(0.5),
            None,
            true,
            &[(0.8, 1.0), (0.3, -1.0)],
        ),
        (
            "the binary boundary opens rather than emitting zero",
            None,
            false,
            Some(0.5),
            None,
            true,
            &[(0.5, 1.0)],
        ),
        (
            "the model threshold boundary opens",
            None,
            false,
            None,
            Some(0.5),
            true,
            &[(0.5, 1.0)],
        ),
        (
            "a raw zero without a threshold opens",
            None,
            false,
            None,
            None,
            true,
            &[(0.0, 1.0), (0.2, 1.0), (-0.2, -1.0)],
        ),
        (
            "corrections apply in scale, invert, threshold order",
            Some(2.0),
            true,
            Some(0.5),
            None,
            false,
            &[(0.3, -1.1)],
        ),
    ] {
        let mut plan = one_segment(scale, invert, threshold, binarize);
        plan.segments[0].model_threshold = model_threshold;
        for &(value, expected) in sent {
            let got = apply_one(&plan, value);
            assert!(
                (got - expected).abs() < 1e-6,
                "{case}: {value} sent {got}, expected {expected}"
            );
        }
    }
}

#[test]
fn a_scatter_permutes_the_model_piece_between_the_two_sides_corrections() {
    let mut plan = one_segment(None, false, None, false);
    plan.in_dim = 3;
    let segment = &mut plan.segments[0];
    segment.stop = 3;
    segment.model_scale = Some(2.0);
    segment.offset = Some(1.0);
    segment.scatter = Some(vec![2, 0, 1]);
    let raw = numbers(&[1.0, 2.0, 3.0]);
    assert_eq!(ActionPlan::apply(&plan, &raw).unwrap(), vec![7.0, 3.0, 5.0]);
}

#[test]
fn invert_reflects_within_the_working_range_on_either_side() {
    let mut model_side = one_segment(None, false, None, false);
    model_side.segments[0].model_invert = true;
    model_side.segments[0].working_range = Some((0.0, 1.0));
    assert!((apply_one(&model_side, 0.3) - 0.7).abs() < 1e-6);
    let mut env_side = one_segment(None, true, None, false);
    env_side.segments[0].working_range = Some((0.0, 2.0));
    assert!((apply_one(&env_side, 0.5) - 1.5).abs() < 1e-6);
    env_side.segments[0].working_range = Some((-1.0, 1.0));
    assert_eq!(apply_one(&env_side, 0.5), -0.5);
}

#[test]
fn a_binary_command_snaps_to_its_levels_at_the_working_range_middle() {
    let mut plan = one_segment(None, false, None, true);
    plan.segments[0].working_range = Some((0.0, 1.0));
    plan.segments[0].binary_levels = (0.0, 1.0);
    assert_eq!(apply_one(&plan, 0.3), 0.0);
    assert_eq!(apply_one(&plan, 0.5), 1.0);
    assert_eq!(apply_one(&plan, 0.6), 1.0);
    plan.segments[0].threshold = Some(0.25);
    assert_eq!(apply_one(&plan, 0.3), 1.0);
    assert_eq!(apply_one(&plan, 0.2), 0.0);
}

fn sign_change_affine(
    value: f32,
    scale: Option<f64>,
    offset: Option<f64>,
    invert: bool,
    threshold: Option<f64>,
) -> f32 {
    let sign = if invert { -1.0 } else { 1.0 };
    (f64::from(value) * (sign * scale.unwrap_or(1.0))
        + (sign * offset.unwrap_or(0.0) - threshold.unwrap_or(0.0))) as f32
}

fn sign_change_reference(
    segment: &ActionSegment,
    env_range: Option<(f64, f64)>,
    value: f32,
) -> f32 {
    let mut value = value;
    if let (Some(src), Some(dst)) = (segment.src_range, segment.dst_range) {
        let (src_low, src_high) = (src.0 as f32, src.1 as f32);
        let (dst_low, dst_high) = (dst.0 as f32, dst.1 as f32);
        value = (value - src_low) / (src_high - src_low) * (dst_high - dst_low) + dst_low;
    }
    value = sign_change_affine(
        value,
        segment.model_scale,
        segment.model_offset,
        segment.model_invert,
        segment.model_threshold,
    );
    if segment.flip.is_some() {
        let sum = env_range.map_or(0.0, |(low, high)| low + high);
        value = (sum - f64::from(value)) as f32;
    }
    value = sign_change_affine(
        value,
        segment.scale,
        segment.offset,
        segment.invert,
        segment.threshold,
    );
    if segment.binarize {
        value = if value >= 0.0 { 1.0 } else { -1.0 };
    }
    if let Some((low, high)) = segment.clip {
        value = value.clamp(low as f32, high as f32);
    }
    value
}

fn gripper(range: Option<(f64, f64)>) -> Actuator {
    let mut gripper: Actuator =
        serde_json::from_value(serde_json::json!({"role": "action/gripper", "dim": 1}))
            .expect("actuator");
    gripper.range = range;
    gripper
}

fn resolve(
    model: Actuator,
    env: Actuator,
    advisories: &mut Vec<crate::advisory::Advisory>,
) -> ActionPlan {
    use crate::binder::action::{index_outputs, plan_action};
    use crate::binder::bind::Projections;
    use rlmesh_protocol::spec::projection::Projection;
    let models = [model];
    plan_action(
        &[env],
        None,
        &index_outputs(&models).unwrap(),
        advisories,
        &mut Projections::allowing(&[Projection::FlipGripper]),
    )
    .unwrap()
}

const VALUES: core::ops::RangeInclusive<i32> = -30..=30;

#[test]
fn every_pairing_on_a_range_symmetric_about_zero_reflects_by_a_sign_change() {
    use crate::spec::Polarity;
    let (mut pairings, mut mismatched) = (0, Vec::new());
    for env_range in [
        None,
        Some((-1.0, 1.0)),
        Some((-2.0, 2.0)),
        Some((-0.5, 0.5)),
    ] {
        for model_range in [None, Some((-1.0, 1.0)), Some((-0.5, 0.5)), Some((0.0, 1.0))] {
            if env_range.is_none() && model_range == Some((0.0, 1.0)) {
                continue;
            }
            for bits in 0..(1u32 << 11) {
                let on = |bit: u32| bits & (1 << bit) != 0;
                let mut model = gripper(model_range);
                model.invert = on(0);
                model.scale = on(1).then_some(-2.0);
                model.binary = on(2);
                model.threshold = (on(2) && on(3)).then_some(0.25);
                model.offset = on(10).then_some(0.2);
                let mut env = gripper(env_range);
                env.invert = on(4);
                env.scale = on(5).then_some(0.5);
                env.offset = on(6).then_some(0.1);
                env.binary = on(7);
                env.threshold = (on(7) && on(8)).then_some(-0.5);
                env.clip = env_range.is_some() && on(3) && !on(2);
                if on(9) {
                    model.polarity = Some(Polarity::Open);
                    env.polarity = Some(Polarity::Close);
                }
                let plan = resolve(model, env, &mut Vec::new());
                pairings += 1;
                for value in VALUES.map(|i| i as f32 / 20.0) {
                    let sent = ActionPlan::apply(&plan, &[value]).unwrap()[0];
                    let expected = sign_change_reference(&plan.segments[0], env_range, value);
                    if sent.to_bits() != expected.to_bits() && !(sent == 0.0 && expected == 0.0) {
                        mismatched.push((env_range, model_range, bits, value, expected, sent));
                    }
                }
            }
        }
    }
    assert_eq!(pairings, 15 * 2048);
    assert!(
        mismatched.is_empty(),
        "{} mismatched, e.g. {:?}",
        mismatched.len(),
        &mismatched[..mismatched.len().min(5)]
    );
}

#[test]
fn a_polarity_flip_sends_what_invert_sends_on_any_range() {
    use crate::spec::Polarity;
    let mut compared = 0;
    let ranges = [None, Some((-1.0, 1.0)), Some((0.0, 1.0)), Some((0.0, 2.0))];
    for env_range in ranges {
        for model_range in ranges {
            for bits in 0..(1u32 << 7) {
                let on = |bit: u32| bits & (1 << bit) != 0;
                let mut model = gripper(model_range);
                model.scale = on(0).then_some(-2.0);
                model.offset = on(1).then_some(0.2);
                model.binary = on(2);
                let mut env = gripper(env_range);
                env.invert = on(3);
                env.offset = on(4).then_some(0.1);
                env.binary = on(5);
                env.threshold = (on(5) && on(6)).then_some(-0.5);
                let reversed = on(0) ^ on(3);
                let mut flipped = (model.clone(), env.clone());
                flipped.0.polarity = Some(Polarity::Open);
                flipped.1.polarity = Some(if reversed {
                    Polarity::Open
                } else {
                    Polarity::Close
                });
                let mut inverted = (model, env);
                inverted.0.invert = true;
                let flip = resolve(flipped.0, flipped.1, &mut Vec::new());
                assert!(flip.segments[0].flip.is_some(), "{bits}");
                let invert = resolve(inverted.0, inverted.1, &mut Vec::new());
                for value in VALUES.map(|i| i as f32 / 20.0) {
                    let (a, b) = (
                        ActionPlan::apply(&flip, &[value]).unwrap()[0],
                        ActionPlan::apply(&invert, &[value]).unwrap()[0],
                    );
                    // One float32 rounding apart: the flip reflects a rounded value.
                    assert!(
                        (a - b).abs() <= 1e-6,
                        "{env_range:?} {model_range:?} {bits} at {value}: flip {a}, invert {b}"
                    );
                }
                compared += 1;
            }
        }
    }
    assert_eq!(compared, 16 * 128);
}

#[test]
fn a_polarity_flip_closes_a_binary_gripper_on_an_asymmetric_range() {
    use crate::spec::Polarity;
    for (env_range, levels) in [((0.0, 1.0), (0.0, 1.0)), ((0.0, 2.0), (0.0, 2.0))] {
        let mut model = gripper(Some((0.0, 1.0)));
        model.polarity = Some(Polarity::Open);
        let mut env = gripper(Some(env_range));
        env.polarity = Some(Polarity::Close);
        env.binary = true;
        let plan = resolve(model, env, &mut Vec::new());
        let sent: Vec<f32> = [0.1, 0.3, 0.6, 0.9]
            .iter()
            .map(|&v| apply_one(&plan, v))
            .collect();
        let (low, high) = (levels.0 as f32, levels.1 as f32);
        assert_eq!(sent, [high, high, low, low], "{env_range:?}");
    }
    let mut model = gripper(Some((0.0, 1.0)));
    model.polarity = Some(Polarity::Open);
    let mut env = gripper(None);
    env.polarity = Some(Polarity::Close);
    let plan = resolve(model, env, &mut Vec::new());
    let sent: Vec<f32> = [0.0, 0.3, 1.0]
        .iter()
        .map(|&v| apply_one(&plan, v))
        .collect();
    assert!(
        sent.iter()
            .zip([1.0, 0.7, 0.0])
            .all(|(a, b)| (a - b).abs() < 1e-6),
        "{sent:?}"
    );
}

#[test]
fn a_gripper_correction_on_an_asymmetric_range_sends_the_expected_values() {
    let side = |range: (f64, f64), invert: bool, binary: bool, threshold: Option<f64>| {
        let mut actuator = gripper(Some(range));
        actuator.invert = invert;
        actuator.binary = binary;
        actuator.threshold = threshold;
        actuator
    };
    for (case, env, model, sent) in [
        (
            "a model invert reflects within the env range (0, 2)",
            side((0.0, 2.0), false, false, None),
            side((0.0, 1.0), true, false, None),
            &[(0.0, 2.0), (0.3, 1.4), (1.0, 0.0)][..],
        ),
        (
            "an env invert and a model invert cancel",
            side((0.0, 1.0), true, false, None),
            side((0.0, 1.0), true, false, None),
            &[(0.0, 0.0), (0.3, 0.3), (1.0, 1.0)],
        ),
        (
            "an inverted env threshold keeps its split and sends the range ends",
            side((0.0, 1.0), true, true, Some(-0.5)),
            side((0.0, 1.0), false, false, None),
            &[(0.2, 1.0), (0.4, 1.0), (0.6, 0.0), (0.8, 0.0)],
        ),
        (
            "an inverted binary model snaps to the env range at its middle",
            side((0.0, 1.0), false, false, None),
            side((0.0, 1.0), true, true, None),
            &[(0.0, 1.0), (0.3, 1.0), (0.6, 0.0), (1.0, 0.0)],
        ),
    ] {
        let plan = resolve(model, env, &mut Vec::new());
        for &(value, expected) in sent {
            let got = apply_one(&plan, value);
            assert!(
                (got - expected).abs() < 1e-6,
                "{case}: {value} sent {got}, expected {expected}"
            );
        }
    }
}

#[test]
fn a_model_action_of_the_wrong_length_is_refused() {
    let mut plan = one_segment(None, false, None, false);
    plan.in_dim = 7;
    plan.segments[0].stop = 7;
    for len in [5, 9] {
        let error = ActionPlan::apply(&plan, &vec![0.0; len]).unwrap_err();
        assert!(
            error
                .to_string()
                .contains(&format!("expected 7-dim model action, got shape ({len},)")),
            "{error}"
        );
    }
    assert_eq!(ActionPlan::apply(&plan, &[0.0; 7]).unwrap().len(), 7);
}

#[test]
fn a_split_outside_the_working_range_is_advised_and_one_inside_is_not() {
    let mut model = gripper(Some((0.0, 1.0)));
    model.invert = true;
    let mut env = gripper(Some((0.0, 1.0)));
    env.binary = true;
    env.threshold = Some(0.5);
    let mut advisories = Vec::new();
    let plan = resolve(model.clone(), env.clone(), &mut advisories);
    let sent: Vec<f32> = [0.1, 0.3, 0.6, 0.9]
        .iter()
        .map(|&v| apply_one(&plan, v))
        .collect();
    assert_eq!(sent, [0.0, 0.0, 0.0, 0.0]);
    assert!(
        advisories
            .iter()
            .any(|a| a.message.contains("binary split is at -0.5")
                && a.message.contains("always closed")
                && a.severity == crate::advisory::AdvisorySeverity::Caution),
        "{advisories:?}"
    );
    env.threshold = Some(-0.5);
    let mut advisories = Vec::new();
    resolve(model, env, &mut advisories);
    assert!(
        !advisories
            .iter()
            .any(|a| a.message.contains("binary split")),
        "{advisories:?}"
    );
}

#[test]
fn a_split_is_called_stuck_only_when_the_model_s_values_cannot_pass_it() {
    for (model_threshold, env_threshold) in [(Some(0.0), None), (None, Some(0.0))] {
        let mut model = gripper(None);
        model.binary = model_threshold.is_some();
        model.threshold = model_threshold;
        let mut env = gripper(Some((0.0, 1.0)));
        env.binary = env_threshold.is_some();
        env.threshold = env_threshold;
        let mut advisories = Vec::new();
        let plan = resolve(model.clone(), env.clone(), &mut advisories);
        assert_eq!([-0.5, 0.5].map(|v| apply_one(&plan, v)), [0.0, 1.0]);
        let said = |advisories: &[crate::advisory::Advisory]| match advisories {
            [one] => one.message.clone(),
            _ => panic!("{advisories:?}"),
        };
        assert_eq!(
            said(&advisories),
            "action role \"action/gripper\": its binary split is at 0, at the edge of the env's \
             range (0, 1), and values that are all on one side of the split never move it; check \
             that the model gives values on both sides"
        );
        for (range, scale) in [(Some((0.0, 1.0)), None), (None, Some(0.0))] {
            (model.range, model.scale) = (range, scale);
            let mut advisories = Vec::new();
            resolve(model.clone(), env.clone(), &mut advisories);
            assert!(
                said(&advisories).contains("always open"),
                "{range:?} {scale:?}: {advisories:?}"
            );
        }
    }
}

#[test]
fn a_split_on_the_edge_every_value_opens_at_is_advised_with_a_threshold_that_works() {
    let side = |range: (f64, f64), invert: bool, threshold: Option<f64>| {
        let mut actuator = gripper(Some(range));
        actuator.invert = invert;
        actuator.binary = threshold.is_some();
        actuator.threshold = threshold;
        actuator
    };
    type Case = ((f64, f64), bool, f64, Option<(&'static str, f64)>);
    let unit = (0.0, 1.0);
    let cases: [Case; 10] = [
        (unit, false, 0.0, Some(("at the edge of", 0.5))),
        (unit, false, 1.0, None),
        (unit, false, 0.5, None),
        (unit, false, -0.1, Some(("outside", 0.5))),
        (unit, false, 1.1, Some(("outside", 0.5))),
        (unit, true, -1.0, Some(("at the edge of", -0.5))),
        (unit, true, 0.0, None),
        ((0.1, 0.7), false, 0.1, Some(("at the edge of", 0.4))),
        ((0.7, 0.9), false, 0.7, Some(("at the edge of", 0.8))),
        ((0.3, 0.7), true, -0.7, Some(("at the edge of", -0.5))),
    ];
    for on_model in [false, true] {
        for (range, invert, threshold, advised) in cases {
            let sides = |threshold: f64| match on_model {
                true => (
                    side((-1.0, 1.0), invert, Some(threshold)),
                    side(range, false, None),
                ),
                false => (
                    side((-1.0, 1.0), false, None),
                    side(range, invert, Some(threshold)),
                ),
            };
            let run = |threshold: f64| {
                let (model, env) = sides(threshold);
                let mut advisories = Vec::new();
                let plan = resolve(model, env, &mut advisories);
                let sent: Vec<bool> = [-1.0, -0.5, 0.5, 1.0]
                    .iter()
                    .map(|&v| apply_one(&plan, v) == range.1 as f32)
                    .collect();
                let split: Vec<String> = advisories
                    .into_iter()
                    .map(|advisory| advisory.message)
                    .filter(|message| message.contains("binary split"))
                    .collect();
                (sent, split)
            };
            let (sent, split) = run(threshold);
            let case =
                format!("model side {on_model}, {range:?}, {invert}, {threshold}: {split:?}");
            let Some((place, works)) = advised else {
                assert!(split.is_empty() && sent[0] != sent[3], "{case} {sent:?}");
                continue;
            };
            let [message] = &split[..] else {
                panic!("{case}")
            };
            let state = if sent[1] { "open" } else { "closed" };
            let whose = if on_model { "model" } else { "env" };
            for text in [
                format!("{place} its range"),
                format!("always {state}"),
                format!("set the {whose}'s threshold to {works} to split"),
            ] {
                assert!(message.contains(&text), "{case}: {text}");
            }
            assert!(!message.contains("at -0,"), "{case}");
            assert!(sent[1] == sent[2], "{case} {sent:?}");
            let (sent, split) = run(works);
            assert!(split.is_empty() && sent[1] != sent[2], "{case} {sent:?}");
        }
    }
}

#[test]
fn a_threshold_is_advised_only_when_it_splits_the_range_of_every_element() {
    for (scales, advised) in [([1.0, 1.0], [true, true]), ([1.0, 10.0], [true, false])] {
        let mut model = gripper(Some((0.0, 1.0)));
        model.dim = 2;
        let mut env = model.clone();
        env.binary = true;
        env.threshold = Some(0.0);
        env.axis_scale = Some(scales.to_vec());
        let mut advisories = Vec::new();
        resolve(model, env, &mut advisories);
        let stuck: Vec<_> = advisories
            .iter()
            .filter(|advisory| advisory.message.contains("always open"))
            .map(|advisory| advisory.message.as_str())
            .collect();
        let says = |text: &str| -> Vec<bool> { stuck.iter().map(|m| m.contains(text)).collect() };
        assert_eq!(
            says("set the env's threshold to 0.5 "),
            advised,
            "{stuck:?}"
        );
        assert_eq!(says("set the"), advised, "{stuck:?}");
    }
}

#[test]
fn an_action_that_is_not_finite_comes_out_infinite_only_for_an_env_that_drops_it() {
    let binary = || Actuator {
        binary: true,
        ..gripper(Some((0.0, 1.0)))
    };
    let plan = resolve(binary(), gripper(Some((0.0, 1.0))), &mut Vec::new());
    assert_eq!(plan.apply(&[f32::NAN]).unwrap(), [0.0]);
    let env = Actuator {
        drops_nonfinite: true,
        ..gripper(Some((0.0, 1.0)))
    };
    let plan = resolve(binary(), env, &mut Vec::new());
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(plan.apply(&[bad]).unwrap(), [f32::INFINITY]);
    }
    assert_eq!(plan.apply(&[0.9]).unwrap(), [1.0]);
}
