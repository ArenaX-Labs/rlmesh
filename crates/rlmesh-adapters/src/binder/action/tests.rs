use super::{index_outputs, plan_action};
use crate::advisory::Advisory;
use crate::binder::ErrorCode;
use crate::binder::bind::{Projections, Result};
use crate::binder::plan::ActionPlan;
use crate::spec::{ActionEncoding, Actuator, CustomEncoding, RotationEncoding};

fn plan(
    model: &[Actuator],
    env: &[Actuator],
    advisories: &mut Vec<Advisory>,
) -> Result<ActionPlan> {
    plan_action(
        env,
        None,
        &index_outputs(model)?,
        advisories,
        &mut Projections::allowing(&[]),
    )
}

fn component(role: &str) -> Actuator {
    serde_json::from_value(serde_json::json!({"role": role, "dim": 1})).expect("actuator")
}

fn opaque(dim: u32, fill: f64) -> Actuator {
    serde_json::from_value(serde_json::json!({"dim": dim, "fill": fill})).expect("actuator")
}

fn native(encoding: RotationEncoding) -> Option<ActionEncoding> {
    Some(ActionEncoding::Native(encoding))
}

fn custom_rot6d(to_base: bool) -> Option<ActionEncoding> {
    Some(ActionEncoding::Custom(CustomEncoding {
        base: RotationEncoding::Rot6d,
        name: "custom".to_owned(),
        from_base: (!to_base).then(|| "pkg.mod:pack".to_owned()),
        to_base: to_base.then(|| "pkg.mod:unpack".to_owned()),
    }))
}

fn layout(components: Vec<Actuator>) -> Vec<Actuator> {
    components
}

#[test]
fn rejects_threshold_without_a_binary_component() {
    let model = layout(vec![component("action/gripper")]);
    let mut gripper = component("action/gripper");
    gripper.threshold = Some(0.5);
    let env = layout(vec![gripper]);
    let error = plan(&model, &env, &mut Vec::new()).unwrap_err();
    assert_eq!(error.code, ErrorCode::Unsupported);
    assert!(error.message.contains("threshold requires a binary"));
}

#[test]
fn rejects_custom_action_encoding_with_a_non_base_width() {
    let mut model_rot = component("custom/rot");
    model_rot.dim = 3;
    model_rot.encoding = custom_rot6d(true);
    let mut env_rot = component("custom/rot");
    env_rot.dim = 6;
    env_rot.encoding = native(RotationEncoding::Rot6d);
    let error = plan(
        &layout(vec![model_rot]),
        &layout(vec![env_rot]),
        &mut Vec::new(),
    )
    .unwrap_err();
    assert_eq!(error.code, ErrorCode::DimMismatch);
    assert!(
        error.message.contains("preserves its base width"),
        "{}",
        error.message
    );
}

#[test]
fn rejects_model_axis_corrections_across_a_rotation_conversion() {
    let rotation = |dim, encoding| {
        let mut rot = component("custom/rot");
        rot.dim = dim;
        rot.encoding = native(encoding);
        rot
    };
    let mut model_rot = rotation(4, RotationEncoding::QuatXyzw);
    model_rot.axis_scale = Some(vec![1.0, 1.0, 1.0, 10.0]);
    let env_rot = rotation(3, RotationEncoding::EulerXyz);
    let error = plan(
        &layout(vec![model_rot.clone()]),
        &layout(vec![env_rot]),
        &mut Vec::new(),
    )
    .unwrap_err();
    assert_eq!(error.code, ErrorCode::Unsupported);
    assert!(
        error
            .message
            .contains("cannot apply across a rotation conversion"),
        "{}",
        error.message
    );
    let same = rotation(4, RotationEncoding::QuatXyzw);
    assert!(
        plan(
            &layout(vec![model_rot]),
            &layout(vec![same]),
            &mut Vec::new()
        )
        .is_ok()
    );
}

#[test]
fn threshold_with_a_binary_component_is_accepted() {
    let model = layout(vec![component("action/gripper")]);
    let mut gripper = component("action/gripper");
    gripper.threshold = Some(0.5);
    gripper.binary = true;
    let env = layout(vec![gripper]);
    assert!(plan(&model, &env, &mut Vec::new()).is_ok());
}

#[test]
fn model_side_corrections_resolve_onto_the_segment() {
    let mut model_gripper = component("action/gripper");
    model_gripper.scale = Some(2.0);
    model_gripper.invert = true;
    let model = layout(vec![model_gripper]);
    let env = layout(vec![component("action/gripper")]);
    let plan = plan(&model, &env, &mut Vec::new()).unwrap();
    assert_eq!(plan.segments[0].model_scale, Some(2.0));
    assert!(plan.segments[0].model_invert);
    assert_eq!(plan.segments[0].scale, None);
    assert!(!plan.segments[0].invert);
}

#[test]
fn the_working_range_is_the_envs_else_the_models_and_levels_follow_the_env() {
    let mut model_gripper = component("action/gripper");
    model_gripper.range = Some((0.0, 1.0));
    let mut env_gripper = component("action/gripper");
    env_gripper.range = Some((0.0, 2.0));
    let both = plan(
        &layout(vec![model_gripper.clone()]),
        &layout(vec![env_gripper]),
        &mut Vec::new(),
    )
    .unwrap();
    assert_eq!(both.segments[0].working_range, Some((0.0, 2.0)));
    assert_eq!(both.segments[0].binary_levels, (0.0, 2.0));
    let model_only = plan(
        &layout(vec![model_gripper]),
        &layout(vec![component("action/gripper")]),
        &mut Vec::new(),
    )
    .unwrap();
    assert_eq!(model_only.segments[0].working_range, Some((0.0, 1.0)));
    assert_eq!(model_only.segments[0].binary_levels, (-1.0, 1.0));
}

#[test]
fn clip_resolves_to_the_env_actuator_range() {
    let model = layout(vec![component("action/x")]);
    let mut env_x = component("action/x");
    env_x.range = Some((-1.5, 1.5));
    env_x.clip = true;
    let env = layout(vec![env_x]);
    let plan = plan(&model, &env, &mut Vec::new()).unwrap();
    assert_eq!(plan.segments[0].clip, Some((-1.5, 1.5)));
}

#[test]
fn rejects_clip_without_a_range() {
    let model = layout(vec![component("action/x")]);
    let mut env_x = component("action/x");
    env_x.clip = true;
    let env = layout(vec![env_x]);
    let error = plan(&model, &env, &mut Vec::new()).unwrap_err();
    assert_eq!(error.code, ErrorCode::Unsupported);
    assert!(
        error.message.contains("clamps to range"),
        "{}",
        error.message
    );
}

#[test]
fn rejects_clip_declared_on_the_model_component() {
    let mut model_x = component("action/x");
    model_x.clip = true;
    let model = layout(vec![model_x]);
    let env = layout(vec![component("action/x")]);
    let error = plan(&model, &env, &mut Vec::new()).unwrap_err();
    assert_eq!(error.code, ErrorCode::Unsupported);
    assert!(
        error.message.contains("env-side clamp"),
        "{}",
        error.message
    );
}

#[test]
fn opaque_env_actuator_resolves_to_a_fill_segment() {
    let model = layout(vec![component("action/gripper")]);
    let env = layout(vec![component("action/gripper"), opaque(2, 0.25)]);
    let plan = plan(&model, &env, &mut Vec::new()).unwrap();
    assert_eq!(plan.in_dim, 1);
    assert_eq!(plan.segments.len(), 2);
    assert!(plan.segments[0].role.is_some());
    assert_eq!(plan.segments[1].role, None);
    assert_eq!(plan.segments[1].fill, Some((2, 0.25)));
}

#[test]
fn optional_roled_actuator_with_no_model_output_resolves_to_a_fill_segment() {
    let model = layout(vec![component("action/gripper")]);
    let mut base = component("x/base_motion");
    base.dim = 4;
    base.optional = true;
    base.fill = 0.0;
    let env = layout(vec![component("action/gripper"), base]);
    let plan = plan(&model, &env, &mut Vec::new()).unwrap();
    assert_eq!(plan.in_dim, 1);
    assert_eq!(plan.segments.len(), 2);
    assert_eq!(plan.segments[1].role.as_deref(), Some("x/base_motion"));
    assert_eq!(plan.segments[1].fill, Some((4, 0.0)));
}

#[test]
fn optional_role_the_model_does_output_is_driven_normally() {
    let model = layout(vec![component("action/gripper")]);
    let mut env_gripper = component("action/gripper");
    env_gripper.optional = true;
    let env = layout(vec![env_gripper]);
    let plan = plan(&model, &env, &mut Vec::new()).unwrap();
    assert_eq!(plan.segments.len(), 1);
    assert_eq!(plan.segments[0].fill, None);
    assert_eq!(plan.in_dim, 1);
}

#[test]
fn non_optional_unmatched_role_still_errors() {
    let model = layout(vec![component("action/gripper")]);
    let env = layout(vec![
        component("action/gripper"),
        component("x/base_motion"),
    ]);
    let error = plan(&model, &env, &mut Vec::new()).unwrap_err();
    assert_eq!(error.code, ErrorCode::MissingRole);
    assert!(error.message.contains("env action needs role"));
}

#[test]
fn action_dims_are_checked_per_rule() {
    use super::check_action_dims;

    let rot = |dim: u32, encoding: Option<RotationEncoding>| Actuator {
        dim,
        encoding: encoding.map(ActionEncoding::Native),
        ..component("custom/rot")
    };
    let custom = |to_base: bool, dim: u32| Actuator {
        encoding: custom_rot6d(to_base),
        ..rot(dim, None)
    };
    let quat = Some(RotationEncoding::QuatXyzw);
    let euler = Some(RotationEncoding::EulerXyz);
    let scaled = Actuator {
        axis_scale: Some(vec![1.0; 4]),
        ..rot(4, quat)
    };
    let offset = Actuator {
        axis_offset: Some(vec![0.0; 4]),
        ..rot(4, quat)
    };
    let pos = |dim: u32| Actuator {
        dim,
        ..component("action/delta_eef_pos")
    };
    let cases: Vec<(&str, Actuator, Actuator, Option<ErrorCode>)> = vec![
        ("the role's fixed dims", pos(3), pos(3), None),
        (
            "off the role's fixed dims",
            pos(2),
            pos(2),
            Some(ErrorCode::DimMismatch),
        ),
        (
            "a custom with its action arm",
            custom(true, 6),
            rot(6, Some(RotationEncoding::Rot6d)),
            None,
        ),
        (
            "a custom without it",
            custom(false, 6),
            rot(6, Some(RotationEncoding::Rot6d)),
            Some(ErrorCode::Unsupported),
        ),
        (
            "an env custom off its base width",
            rot(3, Some(RotationEncoding::Rot6d)),
            custom(true, 3),
            Some(ErrorCode::DimMismatch),
        ),
        ("a quaternion to Euler", rot(4, quat), rot(3, euler), None),
        (
            "a model dim off its encoding",
            rot(3, quat),
            rot(3, euler),
            Some(ErrorCode::DimMismatch),
        ),
        (
            "an env dim off its encoding",
            rot(4, quat),
            rot(4, euler),
            Some(ErrorCode::DimMismatch),
        ),
        (
            "model axis_scale across a conversion",
            scaled.clone(),
            rot(3, euler),
            Some(ErrorCode::Unsupported),
        ),
        (
            "model axis_offset across a conversion",
            offset.clone(),
            rot(3, euler),
            Some(ErrorCode::Unsupported),
        ),
        (
            "model axis corrections, no conversion",
            scaled,
            rot(4, quat),
            None,
        ),
        (
            "an encoding on the model alone",
            rot(4, quat),
            rot(4, None),
            Some(ErrorCode::EncodingMismatch),
        ),
        (
            "an encoding on the env alone",
            rot(4, None),
            rot(4, quat),
            Some(ErrorCode::EncodingMismatch),
        ),
        (
            "no encoding, the same dims",
            rot(2, None),
            rot(2, None),
            None,
        ),
        (
            "no encoding, other dims",
            rot(2, None),
            rot(3, None),
            Some(ErrorCode::DimMismatch),
        ),
        (
            "one encoding, other dims",
            offset,
            rot(3, quat),
            Some(ErrorCode::DimMismatch),
        ),
    ];
    for (what, model, env, want) in cases {
        let role = model.role.clone().expect("a role");
        let got = check_action_dims(&model, &env, &role).err().map(|e| e.code);
        assert_eq!(got, want, "{what}");
    }
}

#[test]
fn a_unit_mismatch_is_the_factor_that_rescales_it() {
    use super::check_unit;
    use crate::advisory::AdvisorySeverity;
    use rlmesh_protocol::spec::projection::Projection;

    let side = |unit: Option<f64>, range: Option<(f64, f64)>, scale: Option<f64>| Actuator {
        unit,
        range,
        scale,
        ..component("action/delta_eef_pos")
    };
    let allowed = || Projections::allowing(&[Projection::ConvertUnits]);
    let cases: Vec<(&str, Actuator, Actuator, bool, Option<f64>)> = vec![
        (
            "no units",
            side(None, None, None),
            side(None, None, None),
            false,
            None,
        ),
        (
            "equal units",
            side(Some(1000.0), None, None),
            side(Some(1000.0), None, None),
            false,
            None,
        ),
        (
            "within a relative 1e-9",
            side(Some(1000.0), None, None),
            side(Some(1000.0 * (1.0 + 1e-10)), None, None),
            false,
            None,
        ),
        (
            "other units",
            side(Some(0.01), None, None),
            side(Some(0.04), None, None),
            false,
            Some(0.25),
        ),
        (
            "a range map",
            side(Some(0.04), Some((1.0, 3.0)), None),
            side(Some(0.01), Some((2.0, 10.0)), None),
            false,
            None,
        ),
        (
            "a range map the caller found the same",
            side(Some(0.04), Some((1.0, 3.0)), None),
            side(Some(0.01), Some((2.0, 10.0)), None),
            true,
            Some(4.0),
        ),
        (
            "an empty model range maps nothing",
            side(Some(0.04), Some((2.0, 2.0)), None),
            side(Some(0.01), Some((2.0, 10.0)), None),
            false,
            Some(4.0),
        ),
        (
            "both scales, by magnitude",
            side(Some(0.06), None, Some(-5.0)),
            side(Some(0.01), None, Some(-3.0)),
            false,
            Some(2.0),
        ),
        (
            "the model's scale alone",
            side(Some(0.06), None, Some(2.0)),
            side(Some(0.01), None, None),
            false,
            Some(6.0),
        ),
        (
            "the env's scale alone",
            side(Some(0.06), None, None),
            side(Some(0.01), None, Some(2.0)),
            false,
            Some(3.0),
        ),
    ];
    for (what, model, env, same_range, want) in cases {
        let mut advisories = Vec::new();
        let mut projections = allowed();
        let got = check_unit(
            "action/delta_eef_pos",
            &env,
            &model,
            same_range,
            &mut advisories,
            &mut projections,
        )
        .expect(what);
        match (got, want) {
            (Some(got), Some(want)) => {
                assert!((got - want).abs() < 1e-12, "{what}: {got} != {want}")
            }
            (got, want) => assert_eq!(got, want, "{what}"),
        }
        assert!(advisories.is_empty(), "{what}: {advisories:?}");
    }
    let refused = check_unit(
        "action/delta_eef_pos",
        &side(Some(0.04), None, None),
        &side(Some(0.01), None, None),
        false,
        &mut Vec::new(),
        &mut Projections::allowing(&[]),
    )
    .unwrap_err();
    assert_eq!(refused.code, ErrorCode::ConventionMismatch);
    for (model, env, who) in [(Some(0.01), None, "model"), (None, Some(0.01), "env")] {
        let mut advisories = Vec::new();
        let got = check_unit(
            "action/delta_eef_pos",
            &side(env, None, None),
            &side(model, None, None),
            false,
            &mut advisories,
            &mut allowed(),
        )
        .expect("noted");
        assert_eq!(got, None);
        assert_eq!(advisories.len(), 1, "{who}");
        assert_eq!(advisories[0].severity, AdvisorySeverity::Info);
        assert!(
            advisories[0]
                .message
                .contains(&format!("only the {who} declares a unit")),
            "{}",
            advisories[0].message
        );
    }
}
