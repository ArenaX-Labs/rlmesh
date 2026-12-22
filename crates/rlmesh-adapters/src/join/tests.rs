use std::collections::BTreeMap;

use super::*;
use crate::spec::{AcceptSet, FrameRef, RotationEncoding};
use crate::spec::{Actuator, Field, ImageTag, SplitLayout, StateTag, TextTag};

fn box_view(shape: Vec<i64>, low: Option<Vec<f64>>, high: Option<Vec<f64>>) -> SpaceView {
    SpaceView {
        kind: SpaceViewKind::Box,
        shape,
        dtype: "float32".to_owned(),
        low,
        high,
        keys: Vec::new(),
        children: Vec::new(),
    }
}

fn text_view() -> SpaceView {
    SpaceView {
        kind: SpaceViewKind::Text,
        shape: Vec::new(),
        dtype: "unspecified".to_owned(),
        low: None,
        high: None,
        keys: Vec::new(),
        children: Vec::new(),
    }
}

fn dict_view(entries: Vec<(&str, SpaceView)>) -> SpaceView {
    SpaceView {
        kind: SpaceViewKind::Dict,
        shape: Vec::new(),
        dtype: "unspecified".to_owned(),
        low: None,
        high: None,
        keys: entries.iter().map(|(key, _)| (*key).to_owned()).collect(),
        children: entries.into_iter().map(|(_, view)| view).collect(),
    }
}

fn action_layout(components: Vec<Actuator>) -> Action {
    Action {
        components,
        clip: None,
    }
}

fn component(role: &str, dim: u32, encoding: Option<RotationEncoding>) -> Actuator {
    Actuator {
        role: Some(role.to_owned()),
        dim,
        encoding: encoding.map(crate::spec::ActionEncoding::Native),
        range: None,
        scale: None,
        offset: None,
        axis_scale: None,
        axis_offset: None,
        invert: false,
        threshold: None,
        binary: false,
        clip: false,
        fill: 0.0,
        optional: false,
        unknown: Default::default(),
        frame: None,
        part: None,
        labels: None,
        reference: None,
        polarity: None,
        unit: None,
        drops_nonfinite: false,
    }
}

fn leaf_at(key: &str, leaf: ObsLeaf) -> ObsNode {
    let mut map = BTreeMap::new();
    map.insert(key.to_owned(), ObsNode::Leaf(leaf));
    ObsNode::Dict(map)
}

fn empty_obs() -> ObsNode {
    ObsNode::Dict(BTreeMap::new())
}

fn join_obs(key: &str, view: SpaceView, leaf: ObsLeaf) -> Result<EnvFeatures> {
    let obs = dict_view(vec![(key, view)]);
    let tags = EnvTags {
        observation: leaf_at(key, leaf),
        action: action_layout(vec![]),
    };
    join(&tags, &obs, &box_view(vec![0], None, None))
}

#[test]
fn joins_image_state_text_and_action() {
    let obs = dict_view(vec![
        (
            "camera",
            box_view(vec![64, 64, 3], Some(vec![0.0]), Some(vec![255.0])),
        ),
        (
            "eef_pos",
            box_view(vec![3], Some(vec![-1.0]), Some(vec![1.0])),
        ),
        ("instruction", text_view()),
    ]);
    let action = box_view(vec![4], None, None);
    let mut observation = BTreeMap::new();
    observation.insert(
        "camera".to_owned(),
        ObsNode::Leaf(ObsLeaf::Image(ImageTag {
            role: "image/primary".to_owned(),
            layout: Default::default(),
            upside_down: false,
            part: None,
            unknown: Default::default(),
        })),
    );
    observation.insert(
        "eef_pos".to_owned(),
        ObsNode::Leaf(ObsLeaf::State(StateTag {
            role: "proprio/eef_pos".to_owned(),
            encoding: None,
            range: None,
            unknown: Default::default(),
            frame: None,
            provenance: None,
            part: None,
            labels: None,
            polarity: None,
            unit: None,
        })),
    );
    observation.insert(
        "instruction".to_owned(),
        ObsNode::Leaf(ObsLeaf::Text(TextTag {
            role: "instruction".to_owned(),
            unknown: Default::default(),
        })),
    );
    let tags = EnvTags {
        observation: ObsNode::Dict(observation),
        action: action_layout(vec![component("action/delta_pos", 4, None)]),
    };

    let features = join(&tags, &obs, &action).expect("join");
    assert_eq!(features.observation.len(), 3);
    let state = features
        .observation
        .iter()
        .find_map(|feature| match feature {
            EnvFeature::State(state) => Some(state),
            _ => None,
        })
        .expect("state feature");
    assert_eq!(state.dim, Some(3));
    assert_eq!(state.range, Some((-1.0, 1.0)));
    assert_eq!(state.source.to_string(), "eef_pos");
}

#[test]
fn action_role_dim_law_rejects_a_fixed_role_with_the_wrong_dim() {
    let action = action_layout(vec![component("action/delta_eef_pos", 4, None)]);
    let err = resolve_action(&action, &box_view(vec![4], None, None)).unwrap_err();
    assert!(
        matches!(
            err,
            JoinError::RoleDimMismatch {
                expected: 3,
                actual: 4,
                ..
            }
        ),
        "{err:?}"
    );

    let adhoc = action_layout(vec![component("action/custom_thing", 4, None)]);
    assert!(resolve_action(&adhoc, &box_view(vec![4], None, None)).is_ok());
}

#[test]
fn join_nudges_ad_hoc_roles_but_not_registered_or_escape() {
    let obs = dict_view(vec![("instruction", text_view())]);
    let action_space = box_view(vec![3], None, None);
    let mut observation = BTreeMap::new();
    observation.insert(
        "instruction".to_owned(),
        ObsNode::Leaf(ObsLeaf::Text(TextTag {
            role: "text/instruction".to_owned(),
            unknown: Default::default(),
        })),
    );
    let tags = EnvTags {
        observation: ObsNode::Dict(observation),
        action: action_layout(vec![
            component("action/gripper", 1, None),
            component("action/wiggle", 1, None),
            component("x/custom", 1, None),
        ]),
    };
    let features = join(&tags, &obs, &action_space).expect("join");
    let nudges: Vec<&Advisory> = features
        .advisories
        .iter()
        .filter(|note| note.message.contains("role registry"))
        .collect();
    assert_eq!(nudges.len(), 1, "{:?}", features.advisories);
    assert!(nudges[0].message.contains("action/wiggle"), "{}", nudges[0]);
    assert_eq!(nudges[0].severity, crate::advisory::AdvisorySeverity::Info);
    assert!(
        !nudges[0].message.contains("names no kind"),
        "{}",
        nudges[0]
    );
}

#[test]
fn join_nudges_an_ad_hoc_observation_role_but_not_an_escape() {
    let state = |role: &str| {
        ObsNode::Leaf(ObsLeaf::State(StateTag {
            role: role.to_owned(),
            encoding: None,
            range: None,
            unknown: Default::default(),
            frame: None,
            provenance: None,
            part: None,
            labels: None,
            polarity: None,
            unit: None,
        }))
    };
    let obs = dict_view(vec![
        ("thing", box_view(vec![3], None, None)),
        ("escaped", box_view(vec![3], None, None)),
    ]);
    let tags = EnvTags {
        observation: ObsNode::Dict(BTreeMap::from([
            ("thing".to_owned(), state("proprio/made_up")),
            ("escaped".to_owned(), state("x/custom")),
        ])),
        action: action_layout(vec![component("action/gripper", 1, None)]),
    };
    let features = join(&tags, &obs, &box_view(vec![1], None, None)).expect("join");
    let nudges: Vec<&Advisory> = features
        .advisories
        .iter()
        .filter(|note| note.message.contains("role registry"))
        .collect();
    assert_eq!(nudges.len(), 1, "{:?}", features.advisories);
    assert!(
        nudges[0].message.contains(r#""proprio/made_up""#),
        "{}",
        nudges[0]
    );
    assert_eq!(nudges[0].severity, crate::advisory::AdvisorySeverity::Info);
}

#[test]
fn join_nudges_a_kindless_role_toward_a_kind_prefix() {
    let obs = dict_view(vec![("instruction", text_view())]);
    let action_space = box_view(vec![1], None, None);
    let mut observation = BTreeMap::new();
    observation.insert(
        "instruction".to_owned(),
        ObsNode::Leaf(ObsLeaf::Text(TextTag {
            role: "text/instruction".to_owned(),
            unknown: Default::default(),
        })),
    );
    let tags = EnvTags {
        observation: ObsNode::Dict(observation),
        action: action_layout(vec![component("wiggle", 1, None)]),
    };
    let features = join(&tags, &obs, &action_space).expect("join");
    let nudge = features
        .advisories
        .iter()
        .find(|note| note.message.contains("names no kind"))
        .unwrap_or_else(|| panic!("{:?}", features.advisories));
    assert!(nudge.message.contains("e.g. x/wiggle"), "{nudge}");
    assert!(!nudge.message.contains("  "), "{nudge}");
    assert_eq!(nudge.severity, crate::advisory::AdvisorySeverity::Info);
}

#[test]
fn joins_a_nested_dict_observation() {
    let obs = dict_view(vec![(
        "robot",
        dict_view(vec![(
            "eef_pos",
            box_view(vec![3], Some(vec![-1.0]), Some(vec![1.0])),
        )]),
    )]);
    let action = box_view(vec![0], None, None);
    let mut robot = BTreeMap::new();
    robot.insert(
        "eef_pos".to_owned(),
        ObsNode::Leaf(ObsLeaf::State(StateTag {
            role: "proprio/eef_pos".to_owned(),
            encoding: None,
            range: None,
            unknown: Default::default(),
            frame: None,
            provenance: None,
            part: None,
            labels: None,
            polarity: None,
            unit: None,
        })),
    );
    let mut root = BTreeMap::new();
    root.insert("robot".to_owned(), ObsNode::Dict(robot));
    let tags = EnvTags {
        observation: ObsNode::Dict(root),
        action: action_layout(vec![]),
    };
    let features = join(&tags, &obs, &action).expect("join");
    let EnvFeature::State(state) = &features.observation[0] else {
        panic!("expected state");
    };
    assert_eq!(state.source.to_string(), "robot.eef_pos");
}

#[test]
fn joins_a_tuple_observation_positionally() {
    let obs = SpaceView {
        kind: SpaceViewKind::Tuple,
        shape: Vec::new(),
        dtype: "unspecified".to_owned(),
        low: None,
        high: None,
        keys: Vec::new(),
        children: vec![
            box_view(vec![3], Some(vec![-1.0]), Some(vec![1.0])),
            text_view(),
        ],
    };
    let action = box_view(vec![0], None, None);
    let tags = EnvTags {
        observation: ObsNode::Tuple(vec![
            ObsNode::Leaf(ObsLeaf::State(StateTag {
                role: "proprio/eef_pos".to_owned(),
                encoding: None,
                range: None,
                unknown: Default::default(),
                frame: None,
                provenance: None,
                part: None,
                labels: None,
                polarity: None,
                unit: None,
            })),
            ObsNode::Leaf(ObsLeaf::Text(TextTag {
                role: "instruction".to_owned(),
                unknown: Default::default(),
            })),
        ]),
        action: action_layout(vec![]),
    };
    let features = join(&tags, &obs, &action).expect("join");
    assert_eq!(features.observation.len(), 2);
    let EnvFeature::State(state) = &features.observation[0] else {
        panic!("expected state");
    };
    assert_eq!(state.source.to_string(), "[0]");
}

#[test]
fn rejects_tuple_arity_mismatch() {
    let obs = SpaceView {
        kind: SpaceViewKind::Tuple,
        shape: Vec::new(),
        dtype: "unspecified".to_owned(),
        low: None,
        high: None,
        keys: Vec::new(),
        children: vec![box_view(vec![3], None, None)],
    };
    let action = box_view(vec![0], None, None);
    let tags = EnvTags {
        observation: ObsNode::Tuple(vec![
            ObsNode::Leaf(ObsLeaf::State(StateTag {
                role: "a".to_owned(),
                encoding: None,
                range: None,
                unknown: Default::default(),
                frame: None,
                provenance: None,
                part: None,
                labels: None,
                polarity: None,
                unit: None,
            })),
            ObsNode::Leaf(ObsLeaf::State(StateTag {
                role: "b".to_owned(),
                encoding: None,
                range: None,
                unknown: Default::default(),
                frame: None,
                provenance: None,
                part: None,
                labels: None,
                polarity: None,
                unit: None,
            })),
        ]),
        action: action_layout(vec![]),
    };
    assert!(matches!(
        join(&tags, &obs, &action),
        Err(JoinError::TupleArityMismatch {
            expected: 1,
            actual: 2,
            ..
        })
    ));
}

#[test]
fn rejects_dict_node_against_non_dict_space() {
    let obs = box_view(vec![3], None, None);
    let action = box_view(vec![0], None, None);
    let tags = EnvTags {
        observation: leaf_at(
            "eef_pos",
            ObsLeaf::State(StateTag {
                role: "a".to_owned(),
                encoding: None,
                range: None,
                unknown: Default::default(),
                frame: None,
                provenance: None,
                part: None,
                labels: None,
                polarity: None,
                unit: None,
            }),
        ),
        action: action_layout(vec![]),
    };
    assert!(matches!(
        join(&tags, &obs, &action),
        Err(JoinError::ClassMismatch {
            expected: "a Dict space",
            ..
        })
    ));
}

#[test]
fn joins_a_bare_single_leaf_at_root() {
    let obs = box_view(vec![3], Some(vec![-1.0]), Some(vec![1.0]));
    let action = box_view(vec![0], None, None);
    let tags = EnvTags {
        observation: ObsNode::Leaf(ObsLeaf::State(StateTag {
            role: "proprio/eef_pos".to_owned(),
            encoding: None,
            range: None,
            unknown: Default::default(),
            frame: None,
            provenance: None,
            part: None,
            labels: None,
            polarity: None,
            unit: None,
        })),
        action: action_layout(vec![]),
    };
    let features = join(&tags, &obs, &action).expect("join");
    let EnvFeature::State(state) = &features.observation[0] else {
        panic!("expected state");
    };
    assert!(state.source.is_root());
    assert_eq!(state.dim, Some(3));
}

#[test]
fn rejects_key_not_in_space() {
    let obs = dict_view(vec![("camera", box_view(vec![8, 8, 3], None, None))]);
    let tags = EnvTags {
        observation: leaf_at(
            "missing",
            ObsLeaf::Text(TextTag {
                role: "instruction".to_owned(),
                unknown: Default::default(),
            }),
        ),
        action: action_layout(vec![]),
    };
    let action = box_view(vec![0], None, None);
    assert!(matches!(
        join(&tags, &obs, &action),
        Err(JoinError::KeyNotInSpace { key }) if key == "missing"
    ));
}

#[test]
fn rejects_action_dim_sum_overflow() {
    let obs = dict_view(vec![]);
    let action = box_view(vec![3], None, None);
    let tags = EnvTags {
        observation: empty_obs(),
        action: action_layout(vec![
            component("action/a", u32::MAX, None),
            component("action/b", 2, None),
        ]),
    };
    assert!(matches!(
        join(&tags, &obs, &action),
        Err(JoinError::ActionWidthOverflow)
    ));
}

#[test]
fn rejects_state_layout_dim_sum_overflow() {
    let result = join_obs(
        "state",
        box_view(vec![3], None, None),
        ObsLeaf::Split(SplitLayout {
            fields: vec![
                Field {
                    role: Some("a".to_owned()),
                    dim: u32::MAX,
                    encoding: None,
                    range: None,
                    unknown: Default::default(),
                    frame: None,
                    provenance: None,
                    part: None,
                    labels: None,
                    polarity: None,
                    unit: None,
                },
                Field {
                    role: Some("b".to_owned()),
                    dim: 2,
                    encoding: None,
                    range: None,
                    unknown: Default::default(),
                    frame: None,
                    provenance: None,
                    part: None,
                    labels: None,
                    polarity: None,
                    unit: None,
                },
            ],
        }),
    );
    assert!(matches!(
        result,
        Err(JoinError::StateLayoutWidthOverflow { key }) if key == "state"
    ));
}

#[test]
fn rejects_image_on_non_3d_box() {
    let result = join_obs(
        "camera",
        box_view(vec![64, 64], None, None),
        ObsLeaf::Image(ImageTag {
            role: "image/primary".to_owned(),
            layout: Default::default(),
            upside_down: false,
            part: None,
            unknown: Default::default(),
        }),
    );
    assert!(matches!(
        result,
        Err(JoinError::ClassMismatch { key, .. }) if key == "camera"
    ));
}

fn image_leaf(layout: ImageLayout) -> ObsLeaf {
    ObsLeaf::Image(ImageTag {
        role: "image/primary".to_owned(),
        layout,
        upside_down: false,
        part: None,
        unknown: Default::default(),
    })
}

fn cam_advisories(shape: Vec<i64>, layout: ImageLayout) -> Vec<String> {
    join_obs("camera", box_view(shape, None, None), image_leaf(layout))
        .expect("joins")
        .advisories
        .into_iter()
        .map(|advisory| advisory.message)
        .collect()
}

#[test]
fn a_mislabeled_image_layout_draws_a_hint() {
    for (case, shape, layout, hint) in [
        (
            "hwc label on a chw shape",
            vec![3, 224, 224],
            ImageLayout::Hwc,
            Some(("layout=hwc", "looks like chw")),
        ),
        (
            "chw label on an hwc shape",
            vec![224, 224, 3],
            ImageLayout::Chw,
            Some(("layout=chw", "looks like hwc")),
        ),
        (
            "correct hwc label",
            vec![224, 224, 3],
            ImageLayout::Hwc,
            None,
        ),
        ("six-channel hwc", vec![224, 224, 6], ImageLayout::Hwc, None),
        (
            "rgba hwc four rows tall",
            vec![4, 64, 4],
            ImageLayout::Hwc,
            None,
        ),
        (
            "hwc label on a four-channel chw shape",
            vec![4, 64, 64],
            ImageLayout::Hwc,
            Some(("layout=hwc", "looks like chw")),
        ),
        (
            "hwc five rows tall",
            vec![5, 64, 64],
            ImageLayout::Hwc,
            None,
        ),
    ] {
        let advisories = cam_advisories(shape, layout);
        match hint {
            Some((label, guess)) => assert!(
                advisories
                    .iter()
                    .any(|a| a.contains(label) && a.contains(guess)),
                "{case}: {advisories:?}"
            ),
            None => assert!(advisories.is_empty(), "{case}: {advisories:?}"),
        }
    }
}

#[test]
fn enforces_rotation_width_law_unconditionally() {
    let result = join_obs(
        "rot",
        box_view(vec![3], None, None),
        ObsLeaf::State(StateTag {
            role: "proprio/eef_rot".to_owned(),
            encoding: Some(AcceptSet::single(RotationEncoding::QuatXyzw)),
            range: None,
            unknown: Default::default(),
            frame: None,
            provenance: None,
            part: None,
            labels: None,
            polarity: None,
            unit: None,
        }),
    );
    assert!(matches!(
        result,
        Err(JoinError::EncodingWidthMismatch {
            width: 3,
            dims: 4,
            ..
        })
    ));
}

#[test]
fn labels_must_name_every_element_of_the_leaf() {
    let joints = |labels: &[&str]| {
        ObsLeaf::State(StateTag {
            role: "proprio/joint_pos".to_owned(),
            encoding: None,
            range: None,
            unknown: Default::default(),
            frame: None,
            provenance: None,
            part: None,
            labels: Some(labels.iter().map(|label| (*label).to_owned()).collect()),
            polarity: None,
            unit: None,
        })
    };
    assert!(matches!(
        join_obs("q", box_view(vec![3], None, None), joints(&["a", "b"])),
        Err(JoinError::LabelWidthMismatch {
            labels: 2,
            width: 3,
            ..
        })
    ));
    join_obs("q", box_view(vec![2], None, None), joints(&["a", "b"])).expect("joins");
    assert!(matches!(
        join_obs("q", box_view(vec![3], None, None), joints(&["a", "a", "b"])),
        Err(JoinError::InvalidLabels { .. })
    ));
    assert!(matches!(
        join_obs("q", box_view(vec![0], None, None), joints(&[])),
        Err(JoinError::InvalidLabels { .. })
    ));
}

#[test]
fn rejects_finite_range_disagreement_but_allows_unbounded_override() {
    let gripper = || {
        ObsLeaf::State(StateTag {
            role: "proprio/gripper".to_owned(),
            encoding: None,
            range: Some((0.0, 2.0)),
            unknown: Default::default(),
            frame: None,
            provenance: None,
            part: None,
            labels: None,
            polarity: None,
            unit: None,
        })
    };
    assert!(matches!(
        join_obs(
            "g",
            box_view(vec![1], Some(vec![0.0]), Some(vec![1.0])),
            gripper(),
        ),
        Err(JoinError::RangeDisagreement { .. })
    ));

    let features = join_obs("g", box_view(vec![1], None, None), gripper()).expect("join");
    let EnvFeature::State(state) = &features.observation[0] else {
        panic!("expected state");
    };
    assert_eq!(state.range, Some((0.0, 2.0)));
}

#[test]
fn finite_bounds_agree_with_tag_up_to_float32_rounding() {
    for high in [0.08, 1000.1] {
        let f32_high = f64::from(high as f32);
        assert_ne!(f32_high, high);
        let features = join_obs(
            "g",
            box_view(vec![1], Some(vec![0.0]), Some(vec![f32_high])),
            ObsLeaf::State(StateTag {
                role: "proprio/gripper".to_owned(),
                encoding: None,
                range: Some((0.0, high)),
                unknown: Default::default(),
                frame: None,
                provenance: None,
                part: None,
                labels: None,
                polarity: None,
                unit: None,
            }),
        )
        .expect("join");
        let EnvFeature::State(state) = &features.observation[0] else {
            panic!("expected state");
        };
        assert_eq!(state.range, Some((0.0, high)));
    }
}

fn field(role: Option<&str>, dim: u32, encoding: Option<RotationEncoding>) -> Field {
    Field {
        role: role.map(str::to_owned),
        dim,
        encoding: encoding.map(AcceptSet::single),
        range: None,
        unknown: Default::default(),
        frame: None,
        provenance: None,
        part: None,
        labels: None,
        polarity: None,
        unit: None,
    }
}

fn layout_tags(fields: Vec<Field>) -> EnvTags {
    EnvTags {
        observation: ObsNode::Leaf(ObsLeaf::Split(SplitLayout { fields })),
        action: action_layout(vec![]),
    }
}

#[test]
fn splits_flat_layout_into_role_fields_with_offsets() {
    let obs = box_view(vec![8], None, None);
    let action = box_view(vec![0], None, None);
    let tags = layout_tags(vec![
        field(Some("proprio/eef_pos"), 3, None),
        field(Some("proprio/gripper"), 1, None),
        field(None, 1, None),
        field(Some("proprio/obj_pos"), 3, None),
    ]);
    let features = join(&tags, &obs, &action).expect("join");
    assert_eq!(features.observation.len(), 3);
    let states: Vec<&EnvState> = features
        .observation
        .iter()
        .filter_map(|feature| match feature {
            EnvFeature::State(state) => Some(state),
            _ => None,
        })
        .collect();
    assert_eq!(states[0].role, "proprio/eef_pos");
    assert_eq!((states[0].slice_offset, states[0].dim), (Some(0), Some(3)));
    assert_eq!(states[1].role, "proprio/gripper");
    assert_eq!((states[1].slice_offset, states[1].dim), (Some(3), Some(1)));
    assert_eq!(states[2].role, "proprio/obj_pos");
    assert_eq!((states[2].slice_offset, states[2].dim), (Some(5), Some(3)));
}

#[test]
fn a_split_may_publish_one_role_under_two_provenances() {
    let obs = box_view(vec![8], None, None);
    let action = box_view(vec![0], None, None);
    let mut truth = field(
        Some("proprio/base_rot"),
        4,
        Some(RotationEncoding::QuatWxyz),
    );
    truth.provenance = Some(FrameRef::from("privileged"));
    let mut estimate = truth.clone();
    estimate.provenance = Some(FrameRef::from("estimated"));
    let features = join(&layout_tags(vec![truth.clone(), estimate]), &obs, &action)
        .expect("two provenances are two leaves");
    let provenances: Vec<Option<&str>> = features
        .observation
        .iter()
        .filter_map(|feature| match feature {
            EnvFeature::State(state) => Some(state.provenance.as_ref().map(FrameRef::as_str)),
            _ => None,
        })
        .collect();
    assert_eq!(provenances, vec![Some("privileged"), Some("estimated")]);
    let err = join(&layout_tags(vec![truth.clone(), truth]), &obs, &action).unwrap_err();
    assert!(
        matches!(err, JoinError::DuplicateLayoutRole { .. }),
        "{err}"
    );
}

#[test]
fn derives_layout_field_range_from_its_own_bounds_slice() {
    let low = vec![-1.0, -1.0, -1.0, 0.0, -1.0];
    let high = vec![1.0, 1.0, 1.0, 1.0, 1.0];
    let obs = box_view(vec![5], Some(low), Some(high));
    let action = box_view(vec![0], None, None);
    let tags = layout_tags(vec![
        field(Some("proprio/eef_pos"), 3, None),
        field(Some("proprio/gripper"), 1, None),
        field(Some("proprio/extra"), 1, None),
    ]);
    let features = join(&tags, &obs, &action).expect("join");
    let by_role = |role: &str| {
        features
            .observation
            .iter()
            .find_map(|feature| match feature {
                EnvFeature::State(state) if state.role == role => Some(state.range),
                _ => None,
            })
    };
    assert_eq!(by_role("proprio/eef_pos"), Some(Some((-1.0, 1.0))));
    assert_eq!(by_role("proprio/gripper"), Some(Some((0.0, 1.0))));
}

#[test]
fn rejects_state_layout_width_mismatch() {
    let obs = box_view(vec![5], None, None);
    let action = box_view(vec![0], None, None);
    let tags = layout_tags(vec![
        field(Some("proprio/eef_pos"), 3, None),
        field(Some("proprio/gripper"), 1, None),
    ]);
    assert!(matches!(
        join(&tags, &obs, &action),
        Err(JoinError::StateLayoutWidthMismatch {
            layout_sum: 4,
            width: 5,
            ..
        })
    ));
}

#[test]
fn rejects_duplicate_role_in_layout() {
    let obs = box_view(vec![6], None, None);
    let action = box_view(vec![0], None, None);
    let tags = layout_tags(vec![
        field(Some("proprio/eef_pos"), 3, None),
        field(Some("proprio/eef_pos"), 3, None),
    ]);
    assert!(matches!(
        join(&tags, &obs, &action),
        Err(JoinError::DuplicateLayoutRole { role, .. }) if role == "proprio/eef_pos"
    ));
}

#[test]
fn an_action_role_on_an_observation_leaf_fails_the_join() {
    let obs = box_view(vec![6], None, None);
    let action = box_view(vec![0], None, None);
    let mut last = field(Some("action/joint_pos"), 3, None);
    let fine = field(Some("proprio/eef_pos"), 3, None);
    assert!(matches!(
        join(&layout_tags(vec![last.clone(), fine.clone()]), &obs, &action),
        Err(JoinError::ActionRoleOnObservation { role, .. }) if role == "action/joint_pos"
    ));
    last.role = Some("proprio/joint_pos".to_owned());
    join(&layout_tags(vec![last, fine]), &obs, &action).expect("joins");
}

#[test]
fn a_role_repeats_across_parts_and_an_unknown_kind_fails_the_join() {
    let obs = box_view(vec![6], None, None);
    let action = box_view(vec![0], None, None);
    let mut left = field(Some("proprio/eef_pos"), 3, None);
    left.part = Some("left_arm".to_owned());
    let mut right = field(Some("proprio/eef_pos"), 3, None);
    right.part = Some("right_arm".to_owned());
    let joined = join(&layout_tags(vec![left.clone(), right]), &obs, &action).expect("joins");
    assert_eq!(joined.observation.len(), 2);
    assert!(joined.advisories.is_empty(), "{:?}", joined.advisories);
    assert!(matches!(
        join(&layout_tags(vec![left.clone(), left.clone()]), &obs, &action),
        Err(JoinError::DuplicateLayoutRole { role, .. }) if role == "proprio/eef_pos"
    ));

    let mut odd = field(Some("audio/mic"), 3, None);
    odd.part = Some("franka".to_owned());
    assert!(matches!(
        join(&layout_tags(vec![odd.clone(), left.clone()]), &obs, &action),
        Err(JoinError::InvalidRole { reason, .. }) if reason.contains("kind this core does not define")
    ));
    odd.role = Some("x/mic".to_owned());
    let mut tail = field(Some("proprio/eef_pos"), 3, None);
    tail.part = Some("tail".to_owned());
    let obs = box_view(vec![9], None, None);
    let joined = join(&layout_tags(vec![odd, left, tail]), &obs, &action).expect("joins");
    assert!(joined.advisories.is_empty(), "{:?}", joined.advisories);
}

#[test]
fn rejects_layout_field_encoding_width_mismatch() {
    let obs = box_view(vec![3], None, None);
    let action = box_view(vec![0], None, None);
    let tags = layout_tags(vec![field(
        Some("proprio/eef_rot"),
        3,
        Some(RotationEncoding::QuatXyzw),
    )]);
    assert!(matches!(
        join(&tags, &obs, &action),
        Err(JoinError::EncodingWidthMismatch {
            width: 3,
            dims: 4,
            ..
        })
    ));
}

#[test]
fn rejects_layout_on_non_numeric_leaf() {
    let result = join_obs(
        "text",
        text_view(),
        ObsLeaf::Split(SplitLayout {
            fields: vec![field(Some("proprio/eef_pos"), 3, None)],
        }),
    );
    assert!(matches!(
        result,
        Err(JoinError::ClassMismatch { key, .. }) if key == "text"
    ));
}

#[test]
fn rejects_action_width_mismatch() {
    let obs = dict_view(vec![]);
    let action = box_view(vec![7], None, None);
    let tags = EnvTags {
        observation: empty_obs(),
        action: action_layout(vec![component("action/delta_pos", 3, None)]),
    };
    assert!(matches!(
        join(&tags, &obs, &action),
        Err(JoinError::ActionWidthMismatch {
            action_width: 7,
            component_sum: 3,
        })
    ));
}

#[test]
fn derives_action_component_ranges_from_bounded_space() {
    let obs = dict_view(vec![]);
    let action = box_view(vec![4], Some(vec![0.0]), Some(vec![1.0]));
    let tags = EnvTags {
        observation: empty_obs(),
        action: action_layout(vec![
            component("action/delta_eef_pos", 3, None),
            component("action/gripper", 1, None),
        ]),
    };
    let features = join(&tags, &obs, &action).expect("join");
    assert_eq!(features.action.components[0].range, Some((0.0, 1.0)));
    assert_eq!(features.action.components[1].range, Some((0.0, 1.0)));
}

#[test]
fn leaves_action_ranges_untouched_for_unbounded_space() {
    let obs = dict_view(vec![]);
    let action = box_view(vec![1], None, None);
    let mut gripper = component("action/gripper", 1, None);
    gripper.range = Some((-1.0, 1.0));
    let tags = EnvTags {
        observation: empty_obs(),
        action: action_layout(vec![gripper]),
    };
    let features = join(&tags, &obs, &action).expect("join");
    assert_eq!(features.action.components[0].range, Some((-1.0, 1.0)));
}

#[test]
fn each_action_component_reads_the_bounds_at_its_own_offset() {
    let action = box_view(
        vec![5],
        Some(vec![-5.0, -1.0, -1.0, -1.0, 0.0]),
        Some(vec![5.0, 1.0, 1.0, 1.0, 1.0]),
    );
    let mut opaque = component("action/unused", 1, None);
    opaque.role = None;
    let tags = EnvTags {
        observation: empty_obs(),
        action: action_layout(vec![
            opaque,
            component("action/delta_eef_pos", 3, None),
            component("action/gripper", 1, None),
        ]),
    };
    let features = join(&tags, &dict_view(vec![]), &action).expect("join");
    let ranges: Vec<_> = features.action.components.iter().map(|c| c.range).collect();
    assert_eq!(ranges, [None, Some((-1.0, 1.0)), Some((0.0, 1.0))]);
}

#[test]
fn a_half_bounded_action_space_derives_no_range() {
    for (low, high) in [(0.0, f64::INFINITY), (f64::NEG_INFINITY, 1.0)] {
        let action = box_view(vec![1], Some(vec![low]), Some(vec![high]));
        let tags = EnvTags {
            observation: empty_obs(),
            action: action_layout(vec![component("action/gripper", 1, None)]),
        };
        let features = join(&tags, &dict_view(vec![]), &action).expect("join");
        assert_eq!(features.action.components[0].range, None, "({low}, {high})");
    }
}

#[test]
fn rejects_action_range_disagreeing_with_bounded_space() {
    let obs = dict_view(vec![]);
    let action = box_view(vec![1], Some(vec![0.0]), Some(vec![1.0]));
    let mut gripper = component("action/gripper", 1, None);
    gripper.range = Some((-1.0, 1.0));
    let tags = EnvTags {
        observation: empty_obs(),
        action: action_layout(vec![gripper]),
    };
    assert!(matches!(
        join(&tags, &obs, &action),
        Err(JoinError::RangeDisagreement { .. })
    ));
}
