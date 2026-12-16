use super::{Action, Actuator};
use crate::spec::env_tags::EnvTags;
use crate::spec::model::ModelSpec;

#[test]
fn rejects_infinity_token() {
    assert!(
        serde_json::from_str::<Action>(r#"{"components": [], "clip": [Infinity, 1.0]}"#).is_err()
    );
}

#[test]
fn rejects_overflow_literal() {
    assert!(serde_json::from_str::<Action>(r#"{"components": [], "clip": [1e400, 1.0]}"#).is_err());
    assert!(
        serde_json::from_str::<Action>(
            r#"{"components": [{"role": "g", "dim": 1, "scale": 1e400}]}"#
        )
        .is_err()
    );
}

#[test]
fn accepts_finite_bounds() {
    let ok: Action = serde_json::from_str(r#"{"components": [], "clip": [-1.0, 1.0]}"#).unwrap();
    assert_eq!(ok.clip, Some((-1.0, 1.0)));
}

#[test]
fn actuator_captures_unknown_field_for_round_trip() {
    let actuator: Actuator =
        serde_json::from_str(r#"{"role": "x", "dim": 1, "rnge": [0.0, 1.0]}"#).unwrap();
    assert_eq!(
        actuator.unknown.get("rnge"),
        Some(&serde_json::json!([0.0, 1.0]))
    );
    let json = serde_json::to_string(&actuator).unwrap();
    assert!(json.contains("rnge"), "unknown field dropped: {json}");
}

#[test]
fn action_envelope_stays_strict() {
    let err = serde_json::from_str::<Action>(r#"{"components": [], "clipp": null}"#).unwrap_err();
    assert!(err.to_string().contains("unknown field"), "got: {err}");
}

#[test]
fn a_zero_width_actuator_is_rejected() {
    for json in [
        r#"{"components": [{"role": "action/gripper", "dim": 0}]}"#,
        r#"{"components": [{"dim": 0}]}"#,
    ] {
        let err = serde_json::from_str::<Action>(json).unwrap_err();
        assert!(err.to_string().contains("dim must be >= 1"), "got: {err}");
    }
}

#[test]
fn role_less_actuator_carries_only_dim_and_fill() {
    let ok: Action = serde_json::from_str(r#"{"components": [{"dim": 2, "fill": 0.25}]}"#).unwrap();
    assert_eq!(ok.components[0].role, None);
    assert_eq!(ok.components[0].fill, 0.25);

    let err =
        serde_json::from_str::<Action>(r#"{"components": [{"dim": 2, "range": [-1.0, 1.0]}]}"#)
            .unwrap_err();
    assert!(err.to_string().contains("role-less"), "{err}");

    for doc in [
        r#"{"components": [{"dim": 2, "frame": "world"}]}"#,
        r#"{"components": [{"dim": 2, "reference": "current"}]}"#,
    ] {
        let err = serde_json::from_str::<Action>(doc).unwrap_err();
        assert!(err.to_string().contains("role-less"), "{err}");
    }
}

#[test]
fn fill_on_a_roled_actuator_is_rejected() {
    let err =
        serde_json::from_str::<Action>(r#"{"components": [{"role": "g", "dim": 1, "fill": 0.5}]}"#)
            .unwrap_err();
    assert!(err.to_string().contains("fill applies only"), "{err}");
}

#[test]
fn fill_on_an_optional_roled_actuator_is_accepted() {
    let ok: Action = serde_json::from_str(
        r#"{"components": [{"role": "g", "dim": 1, "optional": true, "fill": 0.5}]}"#,
    )
    .unwrap();
    assert_eq!(ok.components[0].role.as_deref(), Some("g"));
    assert!(ok.components[0].optional);
    assert_eq!(ok.components[0].fill, 0.5);
}

#[test]
fn optional_on_a_role_less_actuator_is_rejected() {
    let err = serde_json::from_str::<Action>(r#"{"components": [{"dim": 1, "optional": true}]}"#)
        .unwrap_err();
    assert!(err.to_string().contains("role-less"), "{err}");
}

#[test]
fn part_is_barred_from_an_opaque_actuator_and_keys_the_dup_check() {
    let err = serde_json::from_str::<Action>(r#"{"components": [{"dim": 2, "part": "left_arm"}]}"#)
        .unwrap_err();
    assert!(err.to_string().contains("role-less"), "{err}");

    let ok: Action = serde_json::from_str(
        r#"{"components": [{"role": "action/joint_pos", "dim": 7, "part": "left_arm"},
                               {"role": "action/joint_pos", "dim": 7, "part": "right_arm"}]}"#,
    )
    .expect("a role split across parts parses");
    assert_eq!(ok.components[0].part.as_deref(), Some("left_arm"));
    let json = serde_json::to_string(&ok).unwrap();
    assert!(json.contains(r#""part":"left_arm""#), "{json}");
    let err = serde_json::from_str::<Action>(
        r#"{"components": [{"role": "action/joint_pos", "dim": 7, "part": "left_arm"},
                               {"role": "action/joint_pos", "dim": 7, "part": "left_arm"}]}"#,
    )
    .unwrap_err();
    assert!(
        err.to_string()
            .contains(r#"under part "left_arm" more than once"#),
        "{err}"
    );
    let bare: Action =
        serde_json::from_str(r#"{"components": [{"role": "g", "dim": 1}]}"#).unwrap();
    assert!(!serde_json::to_string(&bare).unwrap().contains("part"));
}

#[test]
fn labels_match_dim_and_are_barred_from_an_opaque_actuator() {
    let ok: Action = serde_json::from_str(
        r#"{"components": [{"role": "action/joint_pos", "dim": 2, "labels": ["FR_hip_joint", "FR_thigh_joint"]}]}"#,
    )
    .unwrap();
    assert_eq!(
        ok.components[0].labels.as_deref(),
        Some(&["FR_hip_joint".to_owned(), "FR_thigh_joint".to_owned()][..])
    );
    let json = serde_json::to_string(&ok).unwrap();
    assert!(
        json.contains(r#""labels":["FR_hip_joint","FR_thigh_joint"]"#),
        "{json}"
    );
    for (doc, expect) in [
        (
            r#"{"components": [{"role": "a", "dim": 3, "labels": ["x", "y"]}]}"#,
            "one label per axis",
        ),
        (
            r#"{"components": [{"role": "a", "dim": 2, "labels": ["x", "x"]}]}"#,
            "is repeated",
        ),
        (
            r#"{"components": [{"dim": 1, "labels": ["x"]}]}"#,
            "role-less",
        ),
    ] {
        let err = serde_json::from_str::<Action>(doc).unwrap_err();
        assert!(err.to_string().contains(expect), "{doc}: {err}");
    }
}

#[test]
fn offset_and_the_per_axis_forms_serialize_only_when_set() {
    let ok: Action = serde_json::from_str(
        r#"{"components": [{"role": "a", "dim": 2, "offset": 0.8, "axis_scale": [0.125, 0.25]}]}"#,
    )
    .unwrap();
    assert_eq!(ok.components[0].offset, Some(0.8));
    assert_eq!(ok.components[0].axis_scale, Some(vec![0.125, 0.25]));
    let json = serde_json::to_string(&ok).unwrap();
    assert!(
        json.contains(r#""offset":0.8,"axis_scale":[0.125,0.25]"#) && !json.contains("axis_offset"),
        "{json}"
    );
    for (doc, expect) in [
        (
            r#"{"components": [{"role": "a", "dim": 1, "scale": 2.0, "axis_scale": [1.0]}]}"#,
            "both scale and axis_scale",
        ),
        (
            r#"{"components": [{"role": "a", "dim": 1, "offset": 2.0, "axis_offset": [1.0]}]}"#,
            "both offset and axis_offset",
        ),
        (
            r#"{"components": [{"dim": 1, "offset": 1.0}]}"#,
            "role-less",
        ),
    ] {
        let err = serde_json::from_str::<Action>(doc).unwrap_err();
        assert!(err.to_string().contains(expect), "{doc}: {err}");
    }
}

#[test]
fn role_less_actuators_do_not_collide_on_the_dup_check() {
    let ok: Action = serde_json::from_str(r#"{"components": [{"dim": 1}, {"dim": 2}]}"#).unwrap();
    assert_eq!(ok.components.len(), 2);
}

const LIST_ENCODED_COMPONENTS: &str =
    r#"{"components": [{"role": "action/rot", "dim": 6, "encoding": ["rot6d", "quat_wxyz"]}]}"#;

#[test]
fn the_gravity_sink_is_refused_on_any_actuator() {
    for doc in [
        r#"{"components": [{"role": "action/rot", "dim": 3, "encoding": "gravity_xyz"}]}"#,
        r#"{"components": [{"role": "action/rot", "dim": 3, "encoding": {"base": "gravity_xyz", "to_base": "m:g"}}]}"#,
    ] {
        let err = serde_json::from_str::<Action>(doc).unwrap_err();
        assert!(err.to_string().contains("observation-only"), "{doc}: {err}");
    }
}

#[test]
fn action_encoding_list_fails_to_parse() {
    assert!(serde_json::from_str::<Action>(LIST_ENCODED_COMPONENTS).is_err());

    let ok: Action = serde_json::from_str(
        r#"{"components": [{"role": "action/rot", "dim": 6, "encoding": "rot6d"}]}"#,
    )
    .expect("a single encoding value parses");
    assert_eq!(
        ok.components[0].encoding,
        Some(crate::spec::ActionEncoding::Native(
            crate::spec::rotations::RotationEncoding::Rot6d
        ))
    );

    let custom: Action = serde_json::from_str(
        r#"{"components": [{"role": "action/rot", "dim": 3, "encoding": {"base": "euler_xyz", "to_base": "m:g"}}]}"#,
    )
    .expect("a custom-encoding object parses");
    assert!(
        custom.components[0]
            .encoding
            .as_ref()
            .unwrap()
            .custom()
            .is_some()
    );
}

const SINGLE_ENCODED_COMPONENTS: &str =
    r#"{"components": [{"role": "action/rot", "dim": 6, "encoding": "rot6d"}]}"#;

#[test]
fn env_side_action_encoding_list_fails_to_parse() {
    let ok = format!(r#"{{"observation": {{}}, "action": {SINGLE_ENCODED_COMPONENTS}}}"#);
    serde_json::from_str::<EnvTags>(&ok).expect("the single-encoding control doc parses");

    let doc = format!(r#"{{"observation": {{}}, "action": {LIST_ENCODED_COMPONENTS}}}"#);
    assert!(serde_json::from_str::<EnvTags>(&doc).is_err());
}

#[test]
fn model_side_action_encoding_list_fails_to_parse() {
    let ok = format!(r#"{{"input": {{}}, "output": {SINGLE_ENCODED_COMPONENTS}}}"#);
    serde_json::from_str::<ModelSpec>(&ok).expect("the single-encoding control doc parses");

    let doc = format!(r#"{{"input": {{}}, "output": {LIST_ENCODED_COMPONENTS}}}"#);
    assert!(serde_json::from_str::<ModelSpec>(&doc).is_err());
}

#[test]
fn rejects_duplicate_component_role() {
    let err = serde_json::from_str::<Action>(
        r#"{"components": [{"role": "g", "dim": 1}, {"role": "g", "dim": 1}]}"#,
    )
    .unwrap_err();
    assert!(err.to_string().contains("more than once"), "got: {err}");

    let ok: Action = serde_json::from_str(r#"{"components": []}"#).expect("empty parses");
    assert!(ok.components.is_empty());
    let ok: Action = serde_json::from_str(
        r#"{"components": [{"role": "a", "dim": 1}, {"role": "b", "dim": 1}]}"#,
    )
    .expect("distinct roles parse");
    assert_eq!(ok.components.len(), 2);
}
