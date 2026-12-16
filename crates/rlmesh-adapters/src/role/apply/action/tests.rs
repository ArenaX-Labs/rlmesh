use core::f64;

use crate::role::plan::{ActionPlan, ActionSegment};
use crate::spec::Actuator;

fn numbers(values: &[f64]) -> Vec<f32> {
    values.iter().map(|&v| v as f32).collect()
}

fn one_segment(
    scale: Option<f64>,
    invert: bool,
    threshold: Option<f64>,
    binarize: bool,
) -> ActionPlan {
    ActionPlan {
        segments: vec![ActionSegment {
            role: Some("action/gripper".to_owned()),
            start: 0,
            stop: 1,
            src_encoding: None,
            dst_encoding: None,
            src_range: None,
            dst_range: None,
            model_scale: None,
            model_offset: None,
            model_axis_scale: None,
            model_axis_offset: None,
            model_invert: false,
            model_threshold: None,
            scale,
            offset: None,
            axis_scale: None,
            axis_offset: None,
            invert,
            threshold,
            scatter: None,
            labels: None,
            model_labels: None,
            binarize,
            working_range: None,
            binary_levels: (-1.0, 1.0),
            clip: None,
            fill: None,
            frame: None,
            reference: None,
            part: None,
            flip: None,
            unit_factor: None,
        }],
        clip: None,
        in_dim: 1,
    }
}

#[test]
fn per_actuator_clip_clamps_to_its_range() {
    let plan = ActionPlan {
        segments: vec![
            ActionSegment {
                role: Some("action/a".to_owned()),
                start: 0,
                stop: 1,
                src_encoding: None,
                dst_encoding: None,
                src_range: None,
                dst_range: None,
                model_scale: None,
                model_offset: None,
                model_axis_scale: None,
                model_axis_offset: None,
                model_invert: false,
                model_threshold: None,
                scale: None,
                offset: None,
                axis_scale: None,
                axis_offset: None,
                invert: false,
                threshold: None,
                scatter: None,
                labels: None,
                model_labels: None,
                binarize: false,
                working_range: None,
                binary_levels: (-1.0, 1.0),
                clip: Some((-1.0, 1.0)),
                fill: None,
                frame: None,
                reference: None,
                part: None,
                flip: None,
                unit_factor: None,
            },
            ActionSegment {
                role: Some("action/b".to_owned()),
                start: 1,
                stop: 2,
                src_encoding: None,
                dst_encoding: None,
                src_range: None,
                dst_range: None,
                model_scale: None,
                model_offset: None,
                model_axis_scale: None,
                model_axis_offset: None,
                model_invert: false,
                model_threshold: None,
                scale: None,
                offset: None,
                axis_scale: None,
                axis_offset: None,
                invert: false,
                threshold: None,
                scatter: None,
                labels: None,
                model_labels: None,
                binarize: false,
                working_range: None,
                binary_levels: (-1.0, 1.0),
                clip: Some((-f64::consts::FRAC_PI_2, f64::consts::FRAC_PI_2)),
                fill: None,
                frame: None,
                reference: None,
                part: None,
                flip: None,
                unit_factor: None,
            },
        ],
        clip: None,
        in_dim: 2,
    };
    let out = ActionPlan::apply(&plan, &numbers(&[5.0, 5.0])).unwrap();
    let got = out;
    assert_eq!(got[0], 1.0);
    assert!((got[1] - (f64::consts::FRAC_PI_2 as f32)).abs() < 1e-6);
}

#[test]
fn opaque_fill_segment_emits_the_constant() {
    let plan = ActionPlan {
        segments: vec![
            ActionSegment {
                role: Some("action/x".to_owned()),
                start: 0,
                stop: 1,
                src_encoding: None,
                dst_encoding: None,
                src_range: None,
                dst_range: None,
                model_scale: None,
                model_offset: None,
                model_axis_scale: None,
                model_axis_offset: None,
                model_invert: false,
                model_threshold: None,
                scale: None,
                offset: None,
                axis_scale: None,
                axis_offset: None,
                invert: false,
                threshold: None,
                scatter: None,
                labels: None,
                model_labels: None,
                binarize: false,
                working_range: None,
                binary_levels: (-1.0, 1.0),
                clip: None,
                fill: None,
                frame: None,
                reference: None,
                part: None,
                flip: None,
                unit_factor: None,
            },
            ActionSegment {
                role: None,
                start: 0,
                stop: 0,
                src_encoding: None,
                dst_encoding: None,
                src_range: None,
                dst_range: None,
                model_scale: None,
                model_offset: None,
                model_axis_scale: None,
                model_axis_offset: None,
                model_invert: false,
                model_threshold: None,
                scale: None,
                offset: None,
                axis_scale: None,
                axis_offset: None,
                invert: false,
                threshold: None,
                scatter: None,
                labels: None,
                model_labels: None,
                binarize: false,
                working_range: None,
                binary_levels: (-1.0, 1.0),
                clip: None,
                fill: Some((3, 0.5)),
                frame: None,
                reference: None,
                part: None,
                flip: None,
                unit_factor: None,
            },
        ],
        clip: None,
        in_dim: 1,
    };
    let out = ActionPlan::apply(&plan, &numbers(&[0.7])).unwrap();
    let got = out;
    assert_eq!(got, vec![0.7, 0.5, 0.5, 0.5]);
}

#[test]
fn model_side_corrections_apply_before_env_side() {
    let plan = ActionPlan {
        segments: vec![ActionSegment {
            role: Some("action/gripper".to_owned()),
            start: 0,
            stop: 1,
            src_encoding: None,
            dst_encoding: None,
            src_range: None,
            dst_range: None,
            model_scale: Some(2.0),
            model_offset: None,
            model_axis_scale: None,
            model_axis_offset: None,
            model_invert: true,
            model_threshold: None,
            scale: None,
            offset: None,
            axis_scale: None,
            axis_offset: None,
            invert: true,
            threshold: None,
            scatter: None,
            labels: None,
            model_labels: None,
            binarize: false,
            working_range: None,
            binary_levels: (-1.0, 1.0),
            clip: None,
            fill: None,
            frame: None,
            reference: None,
            part: None,
            flip: None,
            unit_factor: None,
        }],
        clip: None,
        in_dim: 1,
    };
    let out = ActionPlan::apply(&plan, &numbers(&[0.3])).unwrap();
    assert!((out[0] - 0.6).abs() < 1e-6);
}

fn apply_one(plan: &ActionPlan, value: f32) -> f32 {
    ActionPlan::apply(plan, &[value]).unwrap()[0]
}

#[test]
fn invert_flips_the_binary_decision() {
    let plan = one_segment(None, true, None, true);
    assert_eq!(apply_one(&plan, 0.8), -1.0);
    assert_eq!(apply_one(&plan, -0.8), 1.0);
}

#[test]
fn scale_multiplies_the_value() {
    let plan = one_segment(Some(2.0), false, None, false);
    assert_eq!(apply_one(&plan, 0.3), 0.6);
}

#[test]
fn threshold_recenters_the_binary_split() {
    let plan = one_segment(None, false, Some(0.5), true);
    assert_eq!(apply_one(&plan, 0.8), 1.0);
    assert_eq!(apply_one(&plan, 0.3), -1.0);
}

#[test]
fn binary_boundary_opens_rather_than_emitting_zero() {
    let plan = one_segment(None, false, Some(0.5), true);
    assert_eq!(apply_one(&plan, 0.5), 1.0);
}

#[test]
fn model_threshold_boundary_opens() {
    let mut plan = one_segment(None, false, None, true);
    plan.segments[0].model_threshold = Some(0.5);
    assert_eq!(apply_one(&plan, 0.5), 1.0);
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
fn raw_zero_without_threshold_stays_neutral() {
    let plan = one_segment(None, false, None, true);
    assert_eq!(apply_one(&plan, 0.0), 0.0);
    assert_eq!(apply_one(&plan, 0.2), 1.0);
    assert_eq!(apply_one(&plan, -0.2), -1.0);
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
    assert_eq!(apply_one(&plan, 0.6), 1.0);
    plan.segments[0].threshold = Some(0.25);
    assert_eq!(apply_one(&plan, 0.3), 1.0);
    assert_eq!(apply_one(&plan, 0.2), 0.0);
}

/// The action transform as it was before `invert`, the polarity flip and the binary snap knew
/// the working range: `invert` a sign change, the flip `low + high - v` with the env's range
/// only, the snap `-1`/`+1` at zero (a raw zero kept without a threshold). It calls today's
/// `apply_affine` with `reflect` zero, which is the old formula.
fn before_ranges(segment: &ActionSegment, env_range: Option<(f64, f64)>, value: f32) -> f32 {
    use crate::role::apply::state::{apply_affine, map_range};
    let mut piece = vec![value];
    if let (Some(src), Some(dst)) = (segment.src_range, segment.dst_range) {
        map_range(&mut piece, src, dst).unwrap();
    }
    apply_affine(
        &mut piece,
        segment.model_scale,
        None,
        segment.model_offset,
        None,
        segment.model_invert,
        segment.model_threshold,
        0.0,
    );
    if segment.flip.is_some() {
        let sum = env_range.map_or(0.0, |(low, high)| low + high);
        piece[0] = (sum - f64::from(piece[0])) as f32;
    }
    apply_affine(
        &mut piece,
        segment.scale,
        None,
        segment.offset,
        None,
        segment.invert,
        segment.threshold,
        0.0,
    );
    if segment.binarize
        && (segment.threshold.is_some() || segment.model_threshold.is_some() || piece[0] != 0.0)
    {
        piece[0] = rlmesh_protocol::spec::convert::binary(f64::from(piece[0]), -1.0, 1.0) as f32;
    }
    if let Some((low, high)) = segment.clip {
        piece[0] = piece[0].clamp(low as f32, high as f32);
    }
    piece[0]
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
    use crate::role::action::{index_outputs, plan_action};
    use crate::role::bind::Projections;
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
fn every_pairing_on_a_range_symmetric_about_zero_sends_what_it_did() {
    use crate::spec::Polarity;
    let (mut pairings, mut changed) = (0, Vec::new());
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
                    let now = ActionPlan::apply(&plan, &[value]).unwrap()[0];
                    let before = before_ranges(&plan.segments[0], env_range, value);
                    if now.to_bits() != before.to_bits() && !(now == 0.0 && before == 0.0) {
                        changed.push((env_range, model_range, bits, value, before, now));
                    }
                }
            }
        }
    }
    assert_eq!(pairings, 15 * 2048);
    assert!(
        changed.is_empty(),
        "{} changed, e.g. {:?}",
        changed.len(),
        &changed[..changed.len().min(5)]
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
                // The bridge flips when the delivered polarity disagrees with the env's.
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
                && a.message.contains("always closed")),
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
fn corrections_apply_in_scale_invert_threshold_order() {
    let plan = one_segment(Some(2.0), true, Some(0.5), false);
    assert!((apply_one(&plan, 0.3) - (-1.1)).abs() < 1e-6);
}
