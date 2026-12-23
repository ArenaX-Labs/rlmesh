use super::{Action, Actuator};
use crate::spec::env_tags::EnvTags;
use crate::spec::model::ModelSpec;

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
        r#"{"components": [{"dim": 2, "polarity": "open"}]}"#,
        r#"{"components": [{"dim": 2, "unit": 0.01}]}"#,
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
            r#"{"components": [{"role": "a", "dim": 2, "axis_scale": [1.0, 2.0, 3.0]}]}"#,
            "declares dim 2 but axis_scale has 3 values",
        ),
        (
            r#"{"components": [{"role": "a", "dim": 2, "axis_offset": [1.0]}]}"#,
            "declares dim 2 but axis_offset has 1 values",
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
fn a_role_repeated_without_a_part_is_rejected() {
    for (case, doc, role) in [
        (
            "a model output",
            r#"{"components": [{"role": "g", "dim": 1}, {"role": "g", "dim": 1}]}"#,
            "g",
        ),
        (
            "an env action",
            r#"{"components": [{"role": "action/delta_eef_pos", "dim": 3},
                               {"role": "action/delta_eef_pos", "dim": 3},
                               {"role": "action/gripper", "dim": 1}]}"#,
            "action/delta_eef_pos",
        ),
    ] {
        let err = serde_json::from_str::<Action>(doc).unwrap_err();
        assert!(
            err.to_string()
                .contains(&format!("declares role {role:?} more than once")),
            "{case}: {err}"
        );
    }
}

#[test]
fn a_correction_of_the_wrong_json_type_is_rejected() {
    let spec = |correction: &str| {
        serde_json::from_str::<ModelSpec>(&format!(
            r#"{{"input": {{}}, "output": {{"components": [
                {{"role": "action/gripper", "dim": 1, {correction}}}]}}}}"#
        ))
    };
    for correction in [
        r#""invert": 1"#,
        r#""invert": "yes""#,
        r#""scale": "2""#,
        r#""threshold": true"#,
        r#""binary": 1"#,
    ] {
        assert!(spec(correction).is_err(), "{correction} parsed");
    }
    let ok = spec(r#""invert": true, "scale": 2.0, "threshold": 0.5, "binary": true"#).unwrap();
    let gripper = &ok.output.components[0];
    assert!(gripper.invert && gripper.binary);
    assert_eq!((gripper.scale, gripper.threshold), (Some(2.0), Some(0.5)));
}

#[test]
fn role_less_actuators_do_not_collide_on_the_dup_check() {
    let ok: Action = serde_json::from_str(r#"{"components": [{"dim": 1}, {"dim": 2}]}"#).unwrap();
    assert_eq!(ok.components.len(), 2);
}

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

const LIST_ENCODED_COMPONENTS: &str =
    r#"{"components": [{"role": "action/rot", "dim": 6, "encoding": ["rot6d", "quat_wxyz"]}]}"#;
const SINGLE_ENCODED_COMPONENTS: &str =
    r#"{"components": [{"role": "action/rot", "dim": 6, "encoding": "rot6d"}]}"#;

#[test]
fn action_encoding_list_fails_to_parse() {
    fn parses<T: serde::de::DeserializeOwned>(doc: &str) -> bool {
        serde_json::from_str::<T>(doc).is_ok()
    }
    type Wrap = fn(&str) -> String;
    for (document, doc, parse) in [
        (
            "action",
            str::to_owned as Wrap,
            parses::<Action> as fn(&str) -> bool,
        ),
        (
            "env tags",
            |action: &str| format!(r#"{{"observation": {{}}, "action": {action}}}"#),
            parses::<EnvTags>,
        ),
        (
            "model spec",
            |output: &str| format!(r#"{{"input": {{}}, "output": {output}}}"#),
            parses::<ModelSpec>,
        ),
    ] {
        assert!(
            parse(&doc(SINGLE_ENCODED_COMPONENTS)),
            "{document}: the single-encoding control doc parses"
        );
        assert!(
            !parse(&doc(LIST_ENCODED_COMPONENTS)),
            "{document}: a list encoding must not parse"
        );
    }

    let ok: Action = serde_json::from_str(SINGLE_ENCODED_COMPONENTS).unwrap();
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
