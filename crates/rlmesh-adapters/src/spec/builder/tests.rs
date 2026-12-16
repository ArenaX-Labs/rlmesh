use std::collections::BTreeMap;

use crate::roles::core::{IMAGE_PRIMARY, INSTRUCTION};
use crate::roles::manipulation::{
    ACTION_DELTA_POS, ACTION_DELTA_ROT, ACTION_GRIPPER, EEF_POS, EEF_ROT, GRIPPER_POS,
};
use crate::spec::{
    AcceptSet, Action, ActionEncoding, Actuator, ConcatPart, EnvTags, Image, ImageTag, InputNode,
    ModelSpec, ObsNode, RotationEncoding, State, StateEncoding, StateTag, Text, TextTag, Timing,
    part,
};

use RotationEncoding::Rot6d;

fn round_trips<T>(value: &T)
where
    T: serde::Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug,
{
    let json = serde_json::to_string(value).expect("serialize");
    let back: T = serde_json::from_str(&json).expect("parse");
    assert_eq!(&back, value, "round trip through {json}");
}

#[test]
fn the_model_spec_builder_equals_the_struct_literal_and_round_trips() {
    let built = ModelSpec::builder()
        .input("image", Image::new(IMAGE_PRIMARY).size(224))
        .input(
            "proprio",
            State::new([
                part(EEF_POS),
                part(EEF_ROT).encoding(Rot6d),
                part(GRIPPER_POS),
            ]),
        )
        .input("task", Text::new(INSTRUCTION))
        .output(Action::new([
            Actuator::new(ACTION_DELTA_POS, 3),
            Actuator::new(ACTION_DELTA_ROT, 6).encoding(Rot6d),
            Actuator::new(ACTION_GRIPPER, 1).range(-1.0, 1.0),
        ]))
        .build();

    let literal = ModelSpec::new(
        InputNode::Dict(BTreeMap::from([
            (
                "image".to_owned(),
                Image {
                    height: Some(224),
                    width: Some(224),
                    ..Image::new(IMAGE_PRIMARY)
                }
                .into(),
            ),
            (
                "proprio".to_owned(),
                State::new([
                    ConcatPart::new(EEF_POS),
                    ConcatPart {
                        encoding: Some(StateEncoding::Native(AcceptSet::single(Rot6d))),
                        ..ConcatPart::new(EEF_ROT)
                    },
                    ConcatPart::new(GRIPPER_POS),
                ])
                .into(),
            ),
            ("task".to_owned(), Text::new(INSTRUCTION).into()),
        ])),
        Action::new([
            Actuator {
                role: Some(ACTION_DELTA_POS.into()),
                dim: 3,
                ..Default::default()
            },
            Actuator {
                role: Some(ACTION_DELTA_ROT.into()),
                dim: 6,
                encoding: Some(ActionEncoding::Native(Rot6d)),
                ..Default::default()
            },
            Actuator {
                role: Some(ACTION_GRIPPER.into()),
                dim: 1,
                range: Some((-1.0, 1.0)),
                ..Default::default()
            },
        ]),
    );

    assert_eq!(built, literal);
    round_trips(&built);
}

#[test]
fn the_env_tags_builder_equals_the_struct_literal_and_round_trips() {
    let built = EnvTags::builder()
        .observation("wrist_rgb", ImageTag::new(IMAGE_PRIMARY))
        .observation("ee_pos", StateTag::new(EEF_POS))
        .observation(
            "ee_quat",
            StateTag::new(EEF_ROT).encoding(RotationEncoding::QuatXyzw),
        )
        .observation("grip", StateTag::new(GRIPPER_POS))
        .observation("goal", TextTag::new(INSTRUCTION))
        .action(
            Action::new([
                Actuator::new(ACTION_DELTA_POS, 3),
                Actuator::new(ACTION_DELTA_ROT, 3).encoding(RotationEncoding::AxisAngle),
                Actuator::new(ACTION_GRIPPER, 1).range(-1.0, 1.0),
            ])
            .clip(-1.0, 1.0),
        )
        .build();

    let literal = EnvTags {
        observation: ObsNode::Dict(BTreeMap::from([
            ("wrist_rgb".to_owned(), ImageTag::new(IMAGE_PRIMARY).into()),
            ("ee_pos".to_owned(), StateTag::new(EEF_POS).into()),
            (
                "ee_quat".to_owned(),
                StateTag {
                    encoding: Some(AcceptSet::single(RotationEncoding::QuatXyzw)),
                    ..StateTag::new(EEF_ROT)
                }
                .into(),
            ),
            ("grip".to_owned(), StateTag::new(GRIPPER_POS).into()),
            ("goal".to_owned(), TextTag::new(INSTRUCTION).into()),
        ])),
        action: Action {
            components: vec![
                Actuator {
                    role: Some(ACTION_DELTA_POS.into()),
                    dim: 3,
                    ..Default::default()
                },
                Actuator {
                    role: Some(ACTION_DELTA_ROT.into()),
                    dim: 3,
                    encoding: Some(ActionEncoding::Native(RotationEncoding::AxisAngle)),
                    ..Default::default()
                },
                Actuator {
                    role: Some(ACTION_GRIPPER.into()),
                    dim: 1,
                    range: Some((-1.0, 1.0)),
                    ..Default::default()
                },
            ],
            clip: Some((-1.0, 1.0)),
        },
    };

    assert_eq!(built, literal);
    round_trips(&built);
}

#[test]
fn allow_and_timing_reach_the_spec_and_a_repeated_key_replaces() {
    let spec = ModelSpec::builder()
        .input("task", Text::new("old"))
        .input("task", Text::new(INSTRUCTION))
        .output(Action::new([Actuator::new(ACTION_GRIPPER, 1)]))
        .allow(["drop_action"])
        .allow(["select_state".to_owned()])
        .timing(Timing::default().execution(8))
        .build();
    assert_eq!(spec.allow, ["drop_action", "select_state"]);
    assert_eq!(spec.timing.execution, Some(8));
    assert_eq!(
        spec.input,
        InputNode::Dict(BTreeMap::from([(
            "task".to_owned(),
            Text::new(INSTRUCTION).into()
        )]))
    );
    round_trips(&spec);
}
