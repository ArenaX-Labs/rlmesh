use super::{reject_bare_fields_env, reject_unknowns_env, reject_unknowns_model};
use crate::spec::{EnvTags, ModelSpec};

#[test]
fn env_clean_spec_passes_unknown_field_fails() {
    let clean: EnvTags = serde_json::from_str(
        r#"{"observation": {"cam": {"type": "image", "role": "image/primary"}},
                "action": {"components": [{"role": "a", "dim": 1}]}}"#,
    )
    .unwrap();
    assert!(reject_unknowns_env(&clean).is_ok());

    let dirty: EnvTags = serde_json::from_str(
        r#"{"observation": {"cam": {"type": "image", "role": "image/primary", "wat": 1}},
                "action": {"components": [{"role": "a", "dim": 1}]}}"#,
    )
    .unwrap();
    let err = reject_unknowns_env(&dirty).unwrap_err();
    assert!(err.contains("cam") && err.contains("wat"), "got: {err}");
}

#[test]
fn x_prefixed_field_is_tolerated_at_both_doors() {
    let spec: EnvTags = serde_json::from_str(
        r#"{"observation": {"cam": {"type": "image", "role": "image/primary",
                "x-vendor-note": "hi", "ext.team": 7}},
                "action": {"components": [{"role": "a", "dim": 1, "x-tune": 1}]}}"#,
    )
    .unwrap();
    assert!(reject_unknowns_env(&spec).is_ok(), "publish gate");
    assert!(reject_bare_fields_env(&spec).is_ok(), "read taint");
}

#[test]
fn read_taint_flags_bare_field_but_tolerates_unknown_kind() {
    let bare: EnvTags = serde_json::from_str(
        r#"{"observation": {"cam": {"type": "image", "role": "image/primary", "normalize": false}},
                "action": {"components": []}}"#,
    )
    .unwrap();
    let err = reject_bare_fields_env(&bare).unwrap_err();
    assert!(err.contains("normalize"), "got: {err}");

    let unknown_kind: EnvTags = serde_json::from_str(
        r#"{"observation": {"mic": {"type": "audio", "role": "audio/mic"}},
                "action": {"components": []}}"#,
    )
    .unwrap();
    assert!(
        reject_bare_fields_env(&unknown_kind).is_ok(),
        "read door tolerates unknown kinds"
    );
}

#[test]
fn the_publish_door_rejects_an_unknown_leaf_type() {
    let env: EnvTags = serde_json::from_str(
        r#"{"observation": {"mic": {"type": "audio", "role": "audio/mic", "sample_rate": 16000}},
                "action": {"components": [{"role": "action/delta_eef_pos", "dim": 3}]}}"#,
    )
    .unwrap();
    let err = reject_unknowns_env(&env).unwrap_err();
    assert!(
        err.contains(r#"observation "mic" declares unrecognized kind "audio""#),
        "got: {err}"
    );
    let model: ModelSpec = serde_json::from_str(
        r#"{"input": {"vibe": {"type": "haptics", "role": "touch", "channels": 12}},
                "output": {"components": [{"role": "action/gripper", "dim": 1}]}}"#,
    )
    .unwrap();
    let err = reject_unknowns_model(&model).unwrap_err();
    assert!(
        err.contains(r#"model input "vibe" declares unrecognized kind "haptics""#),
        "got: {err}"
    );
}

#[test]
fn model_unknown_field_on_state_leaf_fails() {
    let dirty: ModelSpec = serde_json::from_str(
        r#"{"input": {"type": "state", "components": ["r"], "huh": true},
                "output": {"components": []}}"#,
    )
    .unwrap();
    let err = reject_unknowns_model(&dirty).unwrap_err();
    assert!(err.contains("huh"), "got: {err}");
}

#[test]
fn action_component_unknown_field_fails() {
    let dirty: ModelSpec = serde_json::from_str(
        r#"{"input": {"type": "text", "role": "instruction"},
                "output": {"components": [{"role": "g", "dim": 1, "wobble": 3}]}}"#,
    )
    .unwrap();
    let err = reject_unknowns_model(&dirty).unwrap_err();
    assert!(err.contains("wobble"), "got: {err}");
}

#[test]
fn inner_leaf_unknown_field_fails_the_gate() {
    let dirty: EnvTags = serde_json::from_str(
        r#"{"observation": {"s": {"type": "split",
                    "fields": [{"role": "r", "dim": 1, "wobble": 1}]}},
                "action": {"components": []}}"#,
    )
    .unwrap();
    let err = reject_unknowns_env(&dirty).unwrap_err();
    assert!(
        err.contains("field[0]") && err.contains("\"wobble\"") && err.contains("prefix it `x-`"),
        "got: {err}"
    );
    assert!(reject_bare_fields_env(&dirty).is_err(), "read taint");

    let escaped: EnvTags = serde_json::from_str(
        r#"{"observation": {"s": {"type": "split",
                    "fields": [{"role": "r", "dim": 1, "x-note": 1}]}},
                "action": {"components": []}}"#,
    )
    .unwrap();
    assert!(reject_unknowns_env(&escaped).is_ok(), "`x-` is ignorable");

    let dirty: ModelSpec = serde_json::from_str(
        r#"{"input": {"type": "state", "components": [{"role": "r", "wobble": 1}]},
                "output": {"components": []}}"#,
    )
    .unwrap();
    let err = reject_unknowns_model(&dirty).unwrap_err();
    assert!(
        err.contains("part[0]") && err.contains("\"wobble\"") && err.contains("prefix it `x-`"),
        "got: {err}"
    );
}

#[test]
fn require_frames_rejects_only_the_roles_that_owe_one() {
    use super::{FramePolicy, reject_unframed_roles_env, reject_unframed_roles_model};

    let bare: EnvTags = serde_json::from_str(
        r#"{"observation": {"p": {"type": "state", "role": "proprio/eef_pos"}},
                "action": {"components": [
                    {"role": "action/delta_eef_pos", "dim": 3},
                    {"role": "action/gripper", "dim": 1}]}}"#,
    )
    .unwrap();
    assert!(reject_unframed_roles_env(&bare, FramePolicy::Allow).is_ok());
    let err = reject_unframed_roles_env(&bare, FramePolicy::Require).unwrap_err();
    assert!(
        err.contains("proprio/eef_pos") && err.contains("without a frame"),
        "got: {err}"
    );

    let declared: EnvTags = serde_json::from_str(
        r#"{"observation": {"p": {"type": "state", "role": "proprio/eef_pos",
                    "frame": "robot_base"}},
                "action": {"components": [
                    {"role": "action/delta_eef_pos", "dim": 3, "reference": "current"},
                    {"role": "action/gripper", "dim": 1}]}}"#,
    )
    .unwrap();
    assert!(reject_unframed_roles_env(&declared, FramePolicy::Require).is_ok());

    let no_reference: EnvTags = serde_json::from_str(
        r#"{"observation": {"c": {"type": "image", "role": "image/primary"}},
                "action": {"components": [{"role": "action/delta_eef_pos", "dim": 3}]}}"#,
    )
    .unwrap();
    let err = reject_unframed_roles_env(&no_reference, FramePolicy::Require).unwrap_err();
    assert!(
        err.contains("without a reference") && err.contains("current"),
        "got: {err}"
    );

    let model: ModelSpec = serde_json::from_str(
        r#"{"input": {"type": "state", "components": [{"role": "proprio/eef_pos", "dim": 3}]},
                "output": {"components": [{"role": "action/gripper", "dim": 1}]}}"#,
    )
    .unwrap();
    assert!(reject_unframed_roles_model(&model, FramePolicy::Allow).is_ok());
    let err = reject_unframed_roles_model(&model, FramePolicy::Require).unwrap_err();
    assert!(err.contains("proprio/eef_pos"), "got: {err}");
}

#[test]
fn strict_allows_escape_and_opaque_but_forbid_rejects_escape() {
    use super::{RolePolicy, reject_unsanctioned_roles_env, reject_unsanctioned_roles_model};

    let with_escape: EnvTags = serde_json::from_str(
        r#"{"observation": {"cam": {"type": "image", "role": "image/primary"},
                "ext": {"type": "state", "role": "x/custom"}},
                "action": {"components": [{"role": "action/gripper", "dim": 1}, {"dim": 2}]}}"#,
    )
    .unwrap();
    assert!(reject_unsanctioned_roles_env(&with_escape, RolePolicy::Strict).is_ok());

    let err = reject_unsanctioned_roles_env(&with_escape, RolePolicy::Forbid).unwrap_err();
    assert!(
        err.contains("x/custom") && err.contains("including the `x/`"),
        "{err}"
    );

    let bad: EnvTags = serde_json::from_str(
        r#"{"observation": {"cam": {"type": "image", "role": "image/primary"}},
                "action": {"components": [{"role": "action/wiggle", "dim": 1}]}}"#,
    )
    .unwrap();
    let err = reject_unsanctioned_roles_env(&bad, RolePolicy::Strict).unwrap_err();
    assert!(
        err.contains("action/wiggle") && err.contains("unregistered"),
        "{err}"
    );

    let bad_model: ModelSpec = serde_json::from_str(
        r#"{"input": {"type": "state", "components": ["proprio/eef_pos", "proprio/made_up"]},
                "output": {"components": []}}"#,
    )
    .unwrap();
    let err = reject_unsanctioned_roles_model(&bad_model, RolePolicy::Strict).unwrap_err();
    assert!(err.contains("proprio/made_up"), "{err}");
    assert!(!err.contains("names no kind"), "{err}");

    let kindless: EnvTags = serde_json::from_str(
        r#"{"observation": {"cam": {"type": "image", "role": "image/primary"}},
                "action": {"components": [{"role": "wiggle", "dim": 1}]}}"#,
    )
    .unwrap();
    assert!(reject_unknowns_env(&kindless).is_ok());
    let err = reject_unsanctioned_roles_env(&kindless, RolePolicy::Strict).unwrap_err();
    assert!(
        err.contains("names no kind") && err.contains("e.g. x/wiggle"),
        "{err}"
    );
    assert!(!err.contains("  "), "{err:?}");
}

#[test]
fn parts_are_never_tiered_and_kinds_hold_at_the_publish_door() {
    use super::{RolePolicy, reject_unsanctioned_roles_env, reject_unsanctioned_roles_model};

    let custom: EnvTags = serde_json::from_str(
        r#"{"observation": {"l": {"type": "state", "role": "proprio/eef_pos", "part": "franka"}},
                "action": {"components": [{"role": "action/gripper", "dim": 1, "part": "tail"}]}}"#,
    )
    .unwrap();
    assert!(reject_unsanctioned_roles_env(&custom, RolePolicy::Forbid).is_ok());
    let custom: ModelSpec = serde_json::from_str(
        r#"{"input": {"type": "state", "components": [{"role": "proprio/eef_pos", "part": "x/tail"}]},
                "output": {"components": [{"role": "action/gripper", "dim": 1, "part": "tail"}]}}"#,
    )
    .unwrap();
    assert!(reject_unsanctioned_roles_model(&custom, RolePolicy::Forbid).is_ok());

    let bad_kind: EnvTags = serde_json::from_str(
        r#"{"observation": {"l": {"type": "state", "role": "audio/mic"}},
                "action": {"components": []}}"#,
    )
    .unwrap();
    let err = reject_unknowns_env(&bad_kind).unwrap_err();
    assert!(err.contains("kind this core does not define"), "{err}");
    assert!(reject_bare_fields_env(&bad_kind).is_ok());
}
