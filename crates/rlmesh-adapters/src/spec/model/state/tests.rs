use super::{ConcatPart, PartSource, State};
use crate::spec::Provenance;

#[test]
fn a_part_with_only_a_role_and_a_polarity_keeps_its_polarity() {
    let json = r#"{"components": [{"role": "proprio/gripper", "polarity": "open"}]}"#;
    let state: State = serde_json::from_str(json).expect("parse");
    let written = serde_json::to_string(&state).expect("serialize");
    assert!(written.contains(r#""polarity":"open""#), "{written}");
    assert_eq!(
        serde_json::from_str::<State>(&written).expect("reparse"),
        state
    );
}

#[test]
fn rejects_empty_components() {
    let err = serde_json::from_str::<State>(r#"{"components": []}"#).unwrap_err();
    assert!(
        err.to_string().contains("at least one component"),
        "got: {err}"
    );
    let ok: State =
        serde_json::from_str(r#"{"components": [{"role": "r"}]}"#).expect("non-empty parses");
    assert_eq!(ok.components.len(), 1);
}

#[test]
fn part_parses_from_bare_role_string_or_object() {
    let state: State = serde_json::from_str(
        r#"{"components": ["proprio/eef_pos", {"role": "proprio/gripper", "dim": 1}]}"#,
    )
    .expect("parse");
    assert_eq!(state.components.len(), 2);
    assert_eq!(state.components[0].role.as_deref(), Some("proprio/eef_pos"));
    assert_eq!(state.components[0].dim, None);
    assert_eq!(state.components[1].dim, Some(1));
}

#[test]
fn role_only_part_round_trips_to_a_bare_string() {
    let state: State = serde_json::from_str(r#"{"components": ["proprio/eef_pos"]}"#).unwrap();
    let json = serde_json::to_string(&state).unwrap();
    assert!(
        json.contains(r#""components":["proprio/eef_pos"]"#),
        "got: {json}"
    );
}

#[test]
fn rejects_component_with_both_dim_and_index() {
    let err =
        serde_json::from_str::<State>(r#"{"components": [{"role": "r", "dim": 3, "index": 0}]}"#)
            .unwrap_err();
    assert!(err.to_string().contains("both dim and index"), "got: {err}");
}

#[test]
fn rejects_invalid_reshape_dims() {
    let err = serde_json::from_str::<State>(r#"{"components": [{"role": "r"}], "reshape": [-5]}"#)
        .unwrap_err();
    assert!(err.to_string().contains("infer"), "got: {err}");
    let err =
        serde_json::from_str::<State>(r#"{"components": [{"role": "r"}], "reshape": [-1, -1]}"#)
            .unwrap_err();
    assert!(err.to_string().contains("at most one -1"), "got: {err}");
    let ok: State = serde_json::from_str(r#"{"components": [{"role": "r"}], "reshape": [-1, 4]}"#)
        .expect("one infer parses");
    assert_eq!(ok.reshape, Some(vec![-1, 4]));
}

#[test]
fn constant_part_round_trips_to_a_dim_and_fill_object() {
    let state: State = serde_json::from_str(
        r#"{"components": ["proprio/eef_pos", {"dim": 1}, {"dim": 2, "fill": 0.5}]}"#,
    )
    .expect("parse");
    assert_eq!(state.components[1].role, None);
    assert_eq!(state.components[1].fill, 0.0);
    assert_eq!(state.components[2].fill, 0.5);
    let json = serde_json::to_string(&state).unwrap();
    assert!(
        json.contains(r#"["proprio/eef_pos",{"dim":1},{"dim":2,"fill":0.5}]"#),
        "got: {json}"
    );
}

#[test]
fn rejects_a_state_of_only_constants() {
    let err = serde_json::from_str::<State>(r#"{"components": [{"dim": 3}]}"#).unwrap_err();
    assert!(err.to_string().contains("reads nothing"), "got: {err}");
}

#[test]
fn rejects_a_constant_part_without_dim_or_with_source_fields() {
    let err = serde_json::from_str::<State>(r#"{"components": ["r", {"fill": 1.0}]}"#).unwrap_err();
    assert!(err.to_string().contains("needs dim"), "got: {err}");
    let err = serde_json::from_str::<State>(r#"{"components": ["r", {"dim": 1, "scale": 2.0}]}"#)
        .unwrap_err();
    assert!(err.to_string().contains("only dim and"), "got: {err}");
    for field in [
        r#""encoding": "quat_xyzw""#,
        r#""range": [-1.0, 1.0]"#,
        r#""optional": true"#,
        r#""post_rotate": {"encoding": "quat_xyzw", "value": [0.0, 0.0, 0.0, 1.0]}"#,
        r#""scale": 2.0"#,
        r#""offset": 1.0"#,
        r#""axis_scale": [2.0]"#,
        r#""axis_offset": [1.0]"#,
        r#""frame": "world""#,
        r#""provenance": "sensed""#,
        r#""part": "left_arm""#,
        r#""labels": ["a"]"#,
        r#""polarity": "open""#,
    ] {
        let doc = format!(r#"{{"components": ["r", {{"dim": 1, {field}}}]}}"#);
        let err = serde_json::from_str::<State>(&doc).unwrap_err();
        assert!(err.to_string().contains("only dim and"), "{field}: {err}");
    }
}

#[test]
fn rejects_a_non_zero_fill_on_a_required_roled_part() {
    let err = serde_json::from_str::<State>(r#"{"components": [{"role": "r", "fill": 1.0}]}"#)
        .unwrap_err();
    assert!(err.to_string().contains("or optional part"), "got: {err}");
    let ok: State = serde_json::from_str(
        r#"{"components": [{"role": "r", "dim": 1, "optional": true, "fill": 1.0}]}"#,
    )
    .expect("optional parses");
    assert_eq!(ok.components[0].fill, 1.0);
}

#[test]
fn rejects_post_rotate_without_an_encoding() {
    let err = serde_json::from_str::<State>(
        r#"{"components": [{"role": "r", "post_rotate": {"encoding": "rot6d",
               "value": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]}}]}"#,
    )
    .unwrap_err();
    assert!(err.to_string().contains("needs a rotation"), "got: {err}");
    let err = serde_json::from_str::<State>(
        r#"{"components": [{"role": "r", "encoding": {"base": "quat_xyzw", "to_base": "m:f"},
               "post_rotate": {"encoding": "quat_xyzw", "value": [0.0, 0.0, 0.0, 1.0]}}]}"#,
    )
    .unwrap_err();
    assert!(err.to_string().contains("custom encoding"), "got: {err}");
}

#[test]
fn container_is_written_only_when_not_the_default_array() {
    for (doc, written) in [
        (r#"{"components": ["r"]}"#, None),
        (
            r#"{"components": ["r"], "container": "list"}"#,
            Some(r#""container":"list""#),
        ),
    ] {
        let state: State = serde_json::from_str(doc).unwrap();
        let json = serde_json::to_string(&state).unwrap();
        match written {
            Some(field) => assert!(json.contains(field), "got: {json}"),
            None => assert!(!json.contains("container"), "got: {json}"),
        }
        assert_eq!(serde_json::from_str::<State>(&json).unwrap(), state);
    }
}

#[test]
fn part_round_trips_as_an_object_field_and_is_barred_from_a_constant() {
    let state: State = serde_json::from_str(
        r#"{"components": [{"role": "proprio/eef_pos", "part": "left_arm"}, "proprio/gripper"]}"#,
    )
    .unwrap();
    assert_eq!(state.components[0].part.as_deref(), Some("left_arm"));
    let json = serde_json::to_string(&state).unwrap();
    assert!(
        json.contains(r#"[{"role":"proprio/eef_pos","part":"left_arm"},"proprio/gripper"]"#),
        "got: {json}"
    );
    let err =
        serde_json::from_str::<State>(r#"{"components": ["r", {"dim": 1, "part": "left_arm"}]}"#)
            .unwrap_err();
    assert!(err.to_string().contains("only dim and"), "got: {err}");
}

#[test]
fn labels_fix_dim_and_refuse_index_duplicates_and_a_constant() {
    let state: State = serde_json::from_str(
        r#"{"components": [{"role": "proprio/joint_pos", "labels": ["FR_hip_joint", "FR_thigh_joint"]}]}"#,
    )
    .unwrap();
    assert_eq!(state.components[0].dim, None);
    let json = serde_json::to_string(&state).unwrap();
    assert!(
        json.contains(
            r#"[{"role":"proprio/joint_pos","labels":["FR_hip_joint","FR_thigh_joint"]}]"#
        ),
        "got: {json}"
    );
    let ok: State =
        serde_json::from_str(r#"{"components": [{"role": "r", "dim": 2, "labels": ["a", "b"]}]}"#)
            .expect("an agreeing dim parses");
    assert_eq!(ok.components[0].dim, Some(2));
    for (doc, expect) in [
        (
            r#"{"components": [{"role": "r", "dim": 3, "labels": ["a", "b"]}]}"#,
            "labels fix the width",
        ),
        (
            r#"{"components": [{"role": "r", "index": 0, "labels": ["a", "b"]}]}"#,
            "both labels and index",
        ),
        (
            r#"{"components": [{"role": "r", "labels": ["a", "a"]}]}"#,
            "is repeated",
        ),
        (
            r#"{"components": [{"role": "r", "labels": []}]}"#,
            "at least one axis",
        ),
        (
            r#"{"components": ["r", {"dim": 1, "labels": ["a"]}]}"#,
            "only dim and",
        ),
    ] {
        let err = serde_json::from_str::<State>(doc).unwrap_err();
        assert!(err.to_string().contains(expect), "{doc}: {err}");
    }
}

#[test]
fn per_axis_affine_is_a_vector_key_and_never_doubles_the_scalar() {
    let state: State = serde_json::from_str(
        r#"{"components": [{"role": "r", "axis_scale": [0.5, 1], "axis_offset": [0.0, -1.5]}]}"#,
    )
    .unwrap();
    assert_eq!(state.components[0].axis_scale, Some(vec![0.5, 1.0]));
    assert_eq!(state.components[0].axis_offset, Some(vec![0.0, -1.5]));
    assert_eq!(state.components[0].scale, None);
    let json = serde_json::to_string(&state).unwrap();
    assert!(
        json.contains(r#""axis_scale":[0.5,1.0],"axis_offset":[0.0,-1.5]"#),
        "got: {json}"
    );
    for (doc, expect) in [
        (
            r#"{"components": [{"role": "r", "scale": 2.0, "axis_scale": [1.0]}]}"#,
            "both scale and axis_scale",
        ),
        (
            r#"{"components": [{"role": "r", "offset": 2.0, "axis_offset": [1.0]}]}"#,
            "both offset and axis_offset",
        ),
        (
            r#"{"components": [{"role": "r", "axis_offset": []}]}"#,
            "at least one value",
        ),
        (
            r#"{"components": [{"role": "r", "axis_scale": ["x"]}]}"#,
            "a number",
        ),
        (
            r#"{"components": ["r", {"dim": 1, "axis_scale": [1.0]}]}"#,
            "only dim and",
        ),
    ] {
        let err = serde_json::from_str::<State>(doc).unwrap_err();
        assert!(err.to_string().contains(expect), "{doc}: {err}");
    }
}

#[test]
fn provenance_is_one_value_or_a_set_and_is_barred_from_a_constant() {
    let state: State = serde_json::from_str(
        r#"{"components": [{"role": "proprio/base_rot", "provenance": "estimated"},
                {"role": "proprio/joint_pos", "provenance": ["privileged", "estimated"]}]}"#,
    )
    .unwrap();
    let single = state.components[0].provenance.as_ref().unwrap();
    assert_eq!(single.first_known(), Some(Provenance::Estimated));
    let set = state.components[1].provenance.as_ref().unwrap();
    assert!(set.accepts(Provenance::Privileged) && set.accepts(Provenance::Estimated));
    let json = serde_json::to_string(&state).unwrap();
    assert!(
        json.contains(r#"{"role":"proprio/base_rot","provenance":"estimated"}"#)
            && json.contains(r#""provenance":["privileged","estimated"]"#),
        "got: {json}"
    );
    let state: State =
        serde_json::from_str(r#"{"components": [{"role": "r", "provenance": "guessed"}]}"#)
            .unwrap();
    assert_eq!(
        state.components[0]
            .provenance
            .as_ref()
            .unwrap()
            .first_known(),
        None
    );
    let err = serde_json::from_str::<State>(
        r#"{"components": ["r", {"dim": 1, "provenance": "sensed"}]}"#,
    )
    .unwrap_err();
    assert!(err.to_string().contains("only dim and"), "got: {err}");
}

#[test]
fn clip_is_a_container_range_omitted_when_unset() {
    let state: State =
        serde_json::from_str(r#"{"components": ["r"], "clip": [-100, 100]}"#).unwrap();
    assert_eq!(state.clip, Some((-100.0, 100.0)));
    let json = serde_json::to_string(&state).unwrap();
    assert!(json.contains(r#""clip":[-100.0,100.0]"#), "got: {json}");
    let bare: State = serde_json::from_str(r#"{"components": ["r"]}"#).unwrap();
    assert!(!serde_json::to_string(&bare).unwrap().contains("clip"));
    let err =
        serde_json::from_str::<State>(r#"{"components": ["r"], "clip": [1.0, -1.0]}"#).unwrap_err();
    assert!(!err.to_string().is_empty());
}

#[test]
fn an_action_source_part_carries_only_its_identity_labels_and_fill() {
    let state: State = serde_json::from_str(
        r#"{"components": ["proprio/joint_pos",
                {"role": "action/joint_pos", "source": "action"},
                {"role": "action/joint_pos", "source": "action", "part": "left_arm",
                 "labels": ["a", "b"], "dim": 2, "fill": 0.5}]}"#,
    )
    .unwrap();
    assert_eq!(state.components[0].source, PartSource::Observation);
    assert_eq!(state.components[1].source, PartSource::Action);
    assert_eq!(state.components[2].fill, 0.5);
    let json = serde_json::to_string(&state).unwrap();
    assert!(
        json.contains(r#"["proprio/joint_pos",{"role":"action/joint_pos","source":"action"},"#),
        "got: {json}"
    );
    assert_eq!(json.matches("source").count(), 2);
    for (doc, expect) in [
        (
            r#"{"components": ["r", {"dim": 1, "source": "action"}]}"#,
            "needs the role",
        ),
        (
            r#"{"components": [{"role": "r", "source": "sideways"}]}"#,
            "unknown variant",
        ),
    ] {
        let err = serde_json::from_str::<State>(doc).unwrap_err();
        assert!(err.to_string().contains(expect), "{doc}: {err}");
    }
    for field in [
        r#""encoding": "quat_xyzw""#,
        r#""index": 0"#,
        r#""range": [-1.0, 1.0]"#,
        r#""optional": true"#,
        r#""post_rotate": {"encoding": "quat_xyzw", "value": [0.0, 0.0, 0.0, 1.0]}"#,
        r#""scale": 2.0"#,
        r#""offset": 1.0"#,
        r#""axis_scale": [2.0]"#,
        r#""axis_offset": [1.0]"#,
        r#""frame": "world""#,
        r#""provenance": "sensed""#,
        r#""polarity": "open""#,
    ] {
        let doc = format!(r#"{{"components": [{{"role": "r", "source": "action", {field}}}]}}"#);
        let err = serde_json::from_str::<State>(&doc).unwrap_err();
        assert!(
            err.to_string()
                .contains("carries only part/labels/dim/fill"),
            "{field}: {err}"
        );
    }
}

#[test]
fn bare_role_part_constructs() {
    let part: ConcatPart = serde_json::from_str(r#""only/role""#).unwrap();
    assert_eq!(part.role.as_deref(), Some("only/role"));
    assert!(part.dim.is_none() && !part.optional);
}
