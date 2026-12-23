use super::{Field, ObsLeaf, ObsNode};

#[test]
fn obs_tag_captures_unknown_field_and_never_leaks_type() {
    let tag: ObsLeaf =
        serde_json::from_str(r#"{"type": "image", "role": "x", "layuot": "chw"}"#).unwrap();
    let ObsLeaf::Image(image) = &tag else {
        panic!("expected image")
    };
    assert_eq!(image.unknown.get("layuot"), Some(&serde_json::json!("chw")));
    assert!(
        !image.unknown.contains_key("type"),
        "type leaked into capture"
    );
    let json = serde_json::to_string(&tag).unwrap();
    assert!(
        json.contains("layuot") && json.contains(r#""type":"image""#),
        "got: {json}"
    );

    let tag: ObsLeaf =
        serde_json::from_str(r#"{"type": "image", "role": "x", "layout": "chw"}"#).unwrap();
    let ObsLeaf::Image(image) = &tag else {
        panic!("expected image")
    };
    assert!(image.unknown.is_empty());
}

#[test]
fn rejects_zero_dim() {
    let err = serde_json::from_str::<Field>(r#"{"role": "x", "dim": 0}"#).unwrap_err();
    assert!(err.to_string().contains("dim must be >= 1"), "got: {err}");
}

#[test]
fn rejects_skip_carrying_encoding_or_range() {
    let err = serde_json::from_str::<Field>(r#"{"dim": 3, "encoding": "rot6d"}"#).unwrap_err();
    assert!(err.to_string().contains("role-less"), "got: {err}");
    let err = serde_json::from_str::<Field>(r#"{"dim": 3, "range": [0.0, 1.0]}"#).unwrap_err();
    assert!(err.to_string().contains("role-less"), "got: {err}");
    let err = serde_json::from_str::<Field>(r#"{"dim": 3, "frame": "world"}"#).unwrap_err();
    assert!(err.to_string().contains("role-less"), "got: {err}");
}

#[test]
fn accepts_valid_field_and_pure_skip() {
    let field: Field = serde_json::from_str(r#"{"role": "x", "dim": 3}"#).unwrap();
    assert_eq!(field.dim, 3);
    let skip: Field = serde_json::from_str(r#"{"dim": 2}"#).unwrap();
    assert!(skip.role.is_none());
}

#[test]
fn rejects_empty_layout() {
    use super::SplitLayout;
    let err = serde_json::from_str::<SplitLayout>(r#"{"fields": []}"#).unwrap_err();
    assert!(err.to_string().contains("at least one field"), "got: {err}");
    let ok: SplitLayout = serde_json::from_str(r#"{"fields": [{"role": "x", "dim": 1}]}"#)
        .expect("non-empty layout parses");
    assert_eq!(ok.fields.len(), 1);
}

#[test]
fn part_is_optional_omitted_when_unset_and_barred_from_a_skip() {
    let field: Field = serde_json::from_str(r#"{"role": "x", "dim": 3}"#).unwrap();
    assert_eq!(field.part, None);
    assert!(!serde_json::to_string(&field).unwrap().contains("part"));
    let field: Field =
        serde_json::from_str(r#"{"role": "x", "dim": 3, "part": "left_arm"}"#).unwrap();
    assert_eq!(field.part.as_deref(), Some("left_arm"));
    assert!(
        serde_json::to_string(&field)
            .unwrap()
            .contains(r#""part":"left_arm""#)
    );
    let err = serde_json::from_str::<Field>(r#"{"dim": 3, "part": "left_arm"}"#).unwrap_err();
    assert!(err.to_string().contains("role-less"), "got: {err}");

    for (doc, expect) in [
        (
            r#"{"type": "state", "role": "proprio/eef_pos", "part": "left_arm"}"#,
            true,
        ),
        (r#"{"type": "state", "role": "proprio/eef_pos"}"#, false),
        (
            r#"{"type": "image", "role": "image/wrist", "part": "left_arm"}"#,
            true,
        ),
        (r#"{"type": "image", "role": "image/wrist"}"#, false),
    ] {
        let leaf: super::ObsLeaf = serde_json::from_str(doc).unwrap();
        let json = serde_json::to_string(&leaf).unwrap();
        assert_eq!(
            json.contains(r#""part":"left_arm""#),
            expect,
            "{doc} -> {json}"
        );
    }
}

#[test]
fn labels_are_optional_match_dim_and_are_barred_from_a_skip() {
    let field: Field =
        serde_json::from_str(r#"{"role": "x", "dim": 2, "labels": ["a", "b"]}"#).unwrap();
    assert_eq!(field.labels.as_ref().map(Vec::len), Some(2));
    assert!(
        serde_json::to_string(&field)
            .unwrap()
            .contains(r#""labels":["a","b"]"#)
    );
    let bare: Field = serde_json::from_str(r#"{"role": "x", "dim": 2}"#).unwrap();
    assert!(!serde_json::to_string(&bare).unwrap().contains("labels"));
    for (doc, expect) in [
        (
            r#"{"role": "x", "dim": 3, "labels": ["a", "b"]}"#,
            "one label per element",
        ),
        (
            r#"{"role": "x", "dim": 2, "labels": ["a", "a"]}"#,
            "is repeated",
        ),
        (r#"{"dim": 1, "labels": ["a"]}"#, "role-less"),
    ] {
        let err = serde_json::from_str::<Field>(doc).unwrap_err();
        assert!(err.to_string().contains(expect), "{doc}: {err}");
    }
    let tag: super::ObsLeaf = serde_json::from_str(
        r#"{"type": "state", "role": "proprio/joint_pos", "labels": ["FR_hip_joint"]}"#,
    )
    .unwrap();
    let json = serde_json::to_string(&tag).unwrap();
    assert!(json.contains(r#""labels":["FR_hip_joint"]"#), "{json}");
}

#[test]
fn provenance_is_one_value_omitted_when_unset_and_keys_a_split_field() {
    use super::SplitLayout;
    let tag: super::ObsLeaf = serde_json::from_str(
        r#"{"type": "state", "role": "proprio/base_rot", "provenance": "privileged"}"#,
    )
    .unwrap();
    let json = serde_json::to_string(&tag).unwrap();
    assert!(json.contains(r#""provenance":"privileged""#), "{json}");
    let bare: super::ObsLeaf =
        serde_json::from_str(r#"{"type": "state", "role": "proprio/base_rot"}"#).unwrap();
    assert!(!serde_json::to_string(&bare).unwrap().contains("provenance"));
    let err = serde_json::from_str::<Field>(r#"{"dim": 3, "provenance": "sensed"}"#).unwrap_err();
    assert!(err.to_string().contains("role-less"), "got: {err}");
    let ok: SplitLayout = serde_json::from_str(
        r#"{"fields": [{"role": "proprio/base_rot", "dim": 4, "provenance": "privileged"},
                           {"role": "proprio/base_rot", "dim": 4, "provenance": "estimated"}]}"#,
    )
    .expect("one role, two provenances");
    assert_eq!(
        ok.fields[1].provenance.as_ref().map(|p| p.as_str()),
        Some("estimated")
    );
    let err = serde_json::from_str::<SplitLayout>(
        r#"{"fields": [{"role": "r", "dim": 1, "provenance": "estimated"},
                           {"role": "r", "dim": 1, "provenance": "estimated"}]}"#,
    )
    .unwrap_err();
    assert!(err.to_string().contains("more than once"), "got: {err}");
}

#[test]
fn a_role_may_repeat_across_parts_but_not_within_one() {
    use super::SplitLayout;
    let ok: SplitLayout = serde_json::from_str(
        r#"{"fields": [{"role": "r", "dim": 1, "part": "left_arm"},
                           {"role": "r", "dim": 1, "part": "right_arm"},
                           {"role": "r", "dim": 1}]}"#,
    )
    .expect("one role, three parts");
    assert_eq!(ok.fields.len(), 3);
    let err = serde_json::from_str::<SplitLayout>(
        r#"{"fields": [{"role": "r", "dim": 1, "part": "left_arm"},
                           {"role": "r", "dim": 1, "part": "left_arm"}]}"#,
    )
    .unwrap_err();
    assert!(
        err.to_string()
            .contains(r#"under part "left_arm" more than once"#),
        "got: {err}"
    );
}

#[test]
fn rejects_duplicate_layout_role() {
    use super::SplitLayout;
    let err = serde_json::from_str::<SplitLayout>(
        r#"{"fields": [{"role": "r", "dim": 1}, {"role": "r", "dim": 1}]}"#,
    )
    .unwrap_err();
    assert!(err.to_string().contains("more than once"), "got: {err}");
    let ok: SplitLayout =
        serde_json::from_str(r#"{"fields": [{"dim": 1}, {"dim": 2}]}"#).expect("skips repeat");
    assert_eq!(ok.fields.len(), 2);
}

fn round_trip(json: &str) -> ObsNode {
    let node: ObsNode = serde_json::from_str(json).expect("parse node");
    let serialized = serde_json::to_string(&node).expect("serialize node");
    let reparsed: ObsNode = serde_json::from_str(&serialized).expect("re-parse node");
    assert_eq!(node, reparsed, "round-trip differs for {json}");
    node
}

#[test]
fn single_leaf_is_bare() {
    let node = round_trip(r#"{"type": "state", "role": "proprio/eef_pos"}"#);
    assert!(matches!(node, ObsNode::Leaf(ObsLeaf::State(_))));
}

#[test]
fn flat_dict_of_leaves() {
    let node = round_trip(
        r#"{"cam": {"type": "image", "role": "image/primary"}, "instruction": {"type": "text", "role": "instruction"}}"#,
    );
    let ObsNode::Dict(map) = node else {
        panic!("expected dict")
    };
    assert_eq!(map.len(), 2);
    assert!(matches!(map["cam"], ObsNode::Leaf(ObsLeaf::Image(_))));
}

#[test]
fn nested_dict() {
    let node =
        round_trip(r#"{"robot": {"eef_pos": {"type": "state", "role": "proprio/eef_pos"}}}"#);
    let ObsNode::Dict(map) = node else {
        panic!("expected dict")
    };
    assert!(matches!(map["robot"], ObsNode::Dict(_)));
}

#[test]
fn tuple_of_nodes() {
    let node = round_trip(
        r#"[{"type": "state", "role": "proprio/eef_pos"}, {"type": "text", "role": "instruction"}]"#,
    );
    let ObsNode::Tuple(items) = node else {
        panic!("expected tuple")
    };
    assert_eq!(items.len(), 2);
}

#[test]
fn split_leaf() {
    let node = round_trip(
        r#"{"type": "split", "fields": [{"role": "proprio/eef_pos", "dim": 3}, {"dim": 1}]}"#,
    );
    assert!(matches!(node, ObsNode::Leaf(ObsLeaf::Split(_))));
}

#[test]
fn unknown_type_parses_into_a_tolerant_unknown_leaf() {
    let node: ObsNode =
        serde_json::from_str(r#"{"type": "audio", "role": "x", "sample_rate": 16000}"#)
            .expect("unknown kind parses");
    let ObsNode::Leaf(super::ObsLeaf::Unknown { kind, role, .. }) = &node else {
        panic!("expected an unknown leaf, got {node:?}")
    };
    assert_eq!(kind, "audio");
    assert_eq!(role.as_deref(), Some("x"));
    let json = serde_json::to_string(&node).unwrap();
    assert!(
        json.contains(r#""type":"audio""#) && json.contains("sample_rate"),
        "got: {json}"
    );
}

#[test]
fn non_string_type_is_a_reserved_key_error() {
    let err =
        serde_json::from_str::<ObsNode>(r#"{"type": 7}"#).expect_err("non-string type rejected");
    assert!(
        err.to_string()
            .contains(r#"the reserved key "type" may not name a dict child (observation tree)"#),
        "got: {err}"
    );
}
