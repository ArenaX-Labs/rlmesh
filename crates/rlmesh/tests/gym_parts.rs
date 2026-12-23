//! What a Gym env describes as parts on the pair, and how a step's leaves lay out as part slabs,
//! frozen for a set of env contracts shaped like the catalog's envs and the examples.
//!
//! A driver rebuilds an env's part map from its contract and refuses any difference, so these
//! bytes are part of the pair in effect, though no proto field carries them. A change to this
//! fixture is a wire change: it needs a feature the two sides negotiate, never a rewrite.

mod common;

use std::fmt::Write as _;
use std::path::Path;

use bytes::Bytes;
use rlmesh::binding::Edition;
use rlmesh::binding::runtime::DriverDefaults;
use rlmesh::lockstep::map::{self, GymEnvInfo, GymMap, Leaf};
use rlmesh::lockstep::session::GYM_HZ;
use rlmesh_session::wire::codec::encode_channel_reply;
use rlmesh_session::wire::{
    Answer, ChannelBody, ChannelReply, FieldSpec, Layout, PartSpec, ParticipantId,
};
use rlmesh_spaces::{
    AutoresetMode, BoxBounds, BoxSpec, DType, DictSpec, DiscreteSpec, ElementwiseBounds,
    EnvContract, MetaMap, MetaValue, MultiBinarySpec, MultiDiscreteSpec, SpaceKind, SpaceSpec,
    Tensor, TextSpec, TupleSpec, TypedElementwiseBounds, TypedUniformBounds, UniformBounds,
};
use serde_json::json;

const FIXTURE: &str = "../rlmesh-protocol/tests/vectors/gym_parts.txt";

fn boxed(dtype: DType, shape: &[i64], low: f64, high: f64) -> SpaceSpec {
    SpaceSpec {
        shape: shape.to_vec(),
        dtype,
        spec: Some(SpaceKind::Box(BoxSpec {
            bounds: Some(BoxBounds::Uniform(UniformBounds { low, high })),
        })),
    }
}

fn image() -> SpaceSpec {
    boxed(DType::Uint8, &[4, 6, 3], 0.0, 255.0)
}

fn floats(dtype: DType, n: i64) -> SpaceSpec {
    boxed(dtype, &[n], -1.0, 1.0)
}

fn text() -> SpaceSpec {
    SpaceSpec {
        shape: Vec::new(),
        dtype: DType::Uint8,
        spec: Some(SpaceKind::Text(TextSpec {
            min_length: 0,
            max_length: 64,
            charset: String::new(),
        })),
    }
}

fn discrete(n: i64) -> SpaceSpec {
    SpaceSpec {
        shape: Vec::new(),
        dtype: DType::Int64,
        spec: Some(SpaceKind::Discrete(DiscreteSpec { n, start: 0 })),
    }
}

fn dict(items: Vec<(&str, SpaceSpec)>) -> SpaceSpec {
    SpaceSpec {
        shape: Vec::new(),
        dtype: DType::Unspecified,
        spec: Some(SpaceKind::Dict(DictSpec {
            keys: items.iter().map(|(k, _)| (*k).to_string()).collect(),
            spaces: items.into_iter().map(|(_, s)| s).collect(),
        })),
    }
}

fn native(value: &serde_json::Value) -> MetaValue {
    match value {
        serde_json::Value::Null => MetaValue::Null,
        serde_json::Value::Bool(b) => MetaValue::Bool(*b),
        serde_json::Value::Number(n) => match n.as_i64() {
            Some(i) => MetaValue::Int(i),
            None => MetaValue::Float(n.as_f64().unwrap_or(0.0)),
        },
        serde_json::Value::String(s) => MetaValue::String(s.clone()),
        serde_json::Value::Array(items) => MetaValue::List(items.iter().map(native).collect()),
        serde_json::Value::Object(map) => MetaValue::Map(
            map.iter()
                .map(|(k, v)| (k.clone(), native(v)))
                .collect::<MetaMap>(),
        ),
    }
}

fn contract(
    id: &str,
    observation: SpaceSpec,
    action: SpaceSpec,
    tags: Option<serde_json::Value>,
    num_envs: u32,
) -> EnvContract {
    let metadata = tags.map(|tags| {
        let mut metadata = MetaMap::new();
        metadata.insert(
            rlmesh::lockstep::adapters::ENV_METADATA_KEY.to_string(),
            native(&tags),
        );
        metadata
    });
    EnvContract {
        id: id.into(),
        render_mode: String::new(),
        num_envs,
        autoreset_mode: if num_envs > 1 {
            AutoresetMode::NextStep
        } else {
            AutoresetMode::Disabled
        },
        observation_space: Some(observation),
        action_space: Some(action),
        metadata,
    }
}

fn manipulation_tags() -> serde_json::Value {
    json!({
            "observation": {
                "agentview": {"type": "image", "role": "image/primary"},
                "wrist": {"type": "image", "role": "image/wrist", "upside_down": true},
                "eef_pos": {"type": "state", "role": "proprio/eef_pos", "frame": "robot_base"},
                "eef_quat": {"type": "state", "role": "proprio/eef_rot", "encoding": "quat_xyzw",
                             "frame": "robot_base"},
                "gripper": {"type": "state", "role": "proprio/gripper"},
                "instruction": {"type": "text", "role": "text/instruction"},
            },
            "action": {"components": [
                {"role": "action/delta_eef_pos", "dim": 3},
                {"role": "action/delta_eef_rot", "dim": 3, "encoding": "axis_angle"},
                {"role": "action/gripper", "dim": 1, "range": [-1.0, 1.0]},
            ]},
    })
}

fn manipulation(num_envs: u32) -> EnvContract {
    contract(
        "Manipulation-v0",
        dict(vec![
            ("agentview", image()),
            ("wrist", image()),
            ("eef_pos", floats(DType::Float32, 3)),
            ("eef_quat", floats(DType::Float32, 4)),
            ("gripper", floats(DType::Float32, 2)),
            ("instruction", text()),
        ]),
        floats(DType::Float32, 7),
        Some(manipulation_tags()),
        num_envs,
    )
}

fn bounds(dtype: DType, shape: &[i64], bounds: BoxBounds) -> SpaceSpec {
    SpaceSpec {
        spec: Some(SpaceKind::Box(BoxSpec {
            bounds: Some(bounds),
        })),
        ..boxed(dtype, shape, 0.0, 0.0)
    }
}

fn grid(shape: &[i64], nvec: Vec<i64>, start: Vec<i64>) -> SpaceSpec {
    SpaceSpec {
        shape: shape.to_vec(),
        dtype: DType::Int64,
        spec: Some(SpaceKind::MultiDiscrete(MultiDiscreteSpec { nvec, start })),
    }
}

fn untagged(id: &str, observation: SpaceSpec, action: SpaceSpec) -> EnvContract {
    contract(id, observation, action, None, 1)
}

/// The manipulation env, its tags changed.
fn retagged(edit: impl FnOnce(&mut serde_json::Value)) -> EnvContract {
    let mut env = manipulation(1);
    let mut tags = manipulation_tags();
    edit(&mut tags);
    env.metadata = Some(MetaMap::from_iter([(
        rlmesh::lockstep::adapters::ENV_METADATA_KEY.to_string(),
        native(&tags),
    )]));
    env
}

/// What the table does off the usual path.
fn corner_cases() -> Vec<(&'static str, EnvContract)> {
    let one = || floats(DType::Float32, 1);
    let every_number = [
        ("bool", DType::Bool),
        ("float16", DType::Float16),
        ("int8", DType::Int8),
        ("int16", DType::Int16),
        ("int32", DType::Int32),
        ("uint16", DType::Uint16),
        ("uint32", DType::Uint32),
    ];
    let deep = |levels: usize| (0..levels).fold(one(), |space, _| dict(vec![("in", space)]));
    vec![
        (
            "every other number type",
            untagged(
                "Numbers-v0",
                dict(
                    every_number
                        .map(|(k, d)| (k, boxed(d, &[3], 0.0, 1.0)))
                        .into(),
                ),
                boxed(DType::Uint8, &[2], 0.0, 9.0),
            ),
        ),
        (
            "bounds of every kind",
            untagged(
                "Bounds-v0",
                dict(vec![
                    (
                        "unbounded",
                        bounds(DType::Float32, &[2], BoxBounds::Unbounded(true)),
                    ),
                    (
                        "each",
                        bounds(
                            DType::Float64,
                            &[2],
                            BoxBounds::Elementwise(ElementwiseBounds {
                                low: vec![-1.0, f64::NEG_INFINITY],
                                high: vec![0.5, 2.0],
                            }),
                        ),
                    ),
                    (
                        "typed",
                        bounds(
                            DType::Int64,
                            &[2],
                            BoxBounds::TypedUniform(TypedUniformBounds {
                                low: i64::MIN.to_le_bytes().into(),
                                high: i64::MAX.to_le_bytes().into(),
                            }),
                        ),
                    ),
                    (
                        "typed_each",
                        bounds(
                            DType::Int16,
                            &[2],
                            BoxBounds::TypedElementwise(TypedElementwiseBounds {
                                low: vec![0, 0, 1, 0],
                                high: vec![2, 0, 3, 1],
                            }),
                        ),
                    ),
                ]),
                one(),
            ),
        ),
        (
            "arrays of no, four and eight dimensions",
            untagged(
                "Shapes-v0",
                dict(vec![
                    ("scalar", boxed(DType::Float32, &[], 0.0, 1.0)),
                    ("four", boxed(DType::Uint8, &[2, 1, 2, 3], 0.0, 255.0)),
                    (
                        "eight",
                        boxed(DType::Float32, &[1, 2, 1, 2, 1, 2, 1, 2], 0.0, 1.0),
                    ),
                ]),
                boxed(DType::Float32, &[2, 3], -1.0, 1.0),
            ),
        ),
        (
            "integer spaces with starts and more than one dimension",
            untagged(
                "Starts-v0",
                dict(vec![
                    (
                        "from_five",
                        SpaceSpec {
                            spec: Some(SpaceKind::Discrete(DiscreteSpec { n: 3, start: 5 })),
                            ..discrete(3)
                        },
                    ),
                    (
                        "bits",
                        SpaceSpec {
                            shape: vec![2, 3],
                            dtype: DType::Int8,
                            spec: Some(SpaceKind::MultiBinary(MultiBinarySpec)),
                        },
                    ),
                ]),
                grid(&[2, 2], vec![2, 3, 4, 5], vec![0, 1, 0, -1]),
            ),
        ),
        ("a text action", untagged("Talk-v0", text(), text())),
        (
            "a nested action",
            untagged(
                "Arms-v0",
                one(),
                dict(vec![
                    ("arm", dict(vec![("left", one()), ("right", one())])),
                    (
                        "keys",
                        SpaceSpec {
                            shape: Vec::new(),
                            dtype: DType::Unspecified,
                            spec: Some(SpaceKind::Tuple(TupleSpec {
                                spaces: vec![discrete(2), one()],
                            })),
                        },
                    ),
                ]),
            ),
        ),
        (
            "keys no path takes as they are, some of which meet",
            untagged(
                "Keys-v0",
                dict(vec![
                    ("Pos", one()),
                    ("pos", one()),
                    ("agent-pos.x", one()),
                    ("agent pos/x", one()),
                    ("0rgb", one()),
                    ("_hidden", one()),
                    ("", one()),
                    ("Größe", one()),
                    ("a_key_of_exactly_32_characters__", one()),
                    ("a_key_of_33_characters_is_cut_here", one()),
                    ("action", one()),
                    ("task", one()),
                ]),
                dict(vec![("Go", one()), ("go", one())]),
            ),
        ),
        (
            "an observation under action, beside an action that takes its path",
            untagged(
                "Under-v0",
                dict(vec![("action", dict(vec![("go", one()), ("x", one())]))]),
                dict(vec![("go", one())]),
            ),
        ),
        (
            "31 levels deep, and 32 with the action's own",
            untagged("Deep-v0", deep(31), deep(31)),
        ),
        (
            "no observation at all",
            untagged("Blind-v0", dict(Vec::new()), one()),
        ),
        (
            "tags on arrays that no core kind takes",
            contract(
                "Misfits-v0",
                dict(vec![
                    ("cam", image()),
                    ("same_role", image()),
                    ("chw", boxed(DType::Uint8, &[3, 4, 6], 0.0, 255.0)),
                    ("gray", boxed(DType::Uint8, &[4, 6], 0.0, 255.0)),
                    ("other_role", image()),
                    ("q", floats(DType::Float32, 2)),
                    ("dq", floats(DType::Float32, 3)),
                    ("q_again", floats(DType::Float32, 2)),
                    ("half", floats(DType::Float16, 1)),
                    ("grip", floats(DType::Float32, 3)),
                    ("ft", floats(DType::Float32, 6)),
                    ("flat", floats(DType::Float32, 3)),
                    ("later", floats(DType::Float32, 3)),
                ]),
                floats(DType::Float32, 1),
                Some(json!({
                    "observation": {
                        "cam": {"type": "image", "role": "image/primary"},
                        "same_role": {"type": "image", "role": "image/primary"},
                        "chw": {"type": "image", "role": "image/secondary", "layout": "chw"},
                        "gray": {"type": "image", "role": "image/wrist"},
                        "other_role": {"type": "image", "role": "x/overhead"},
                        "q": {"type": "state", "role": "proprio/joint_pos"},
                        "dq": {"type": "state", "role": "proprio/joint_vel"},
                        "q_again": {"type": "state", "role": "proprio/joint_pos"},
                        "half": {"type": "state", "role": "proprio/gripper"},
                        "grip": {"type": "state", "role": "proprio/gripper", "part": "a__b"},
                        "ft": {"type": "state", "role": "proprio/eef_wrench"},
                        "flat": {"type": "split", "fields": [
                            {"role": "proprio/eef_pos", "dim": 2}, {"dim": 1}]},
                        "later": {"type": "depth", "role": "depth/primary"},
                    },
                    "action": {"components": [{"role": "action/gripper", "dim": 1}]},
                })),
                1,
            ),
        ),
        (
            "tag keys this build does not know, which it skips",
            retagged(|tags| {
                tags["later"] = json!({"a": 1});
                tags["action"]["later"] = json!(2);
                tags["action"]["components"][0]["later"] = json!(3);
                tags["observation"]["agentview"]["later"] = json!(4);
            }),
        ),
        (
            "a tag value this build cannot read",
            retagged(|tags| tags["observation"]["wrist"]["layout"] = json!("hwc_planar")),
        ),
    ]
}

fn each(dtype: DType, shape: &[i64], low: Vec<f64>, high: Vec<f64>) -> SpaceSpec {
    let elementwise = ElementwiseBounds { low, high };
    bounds(dtype, shape, BoxBounds::Elementwise(elementwise))
}

/// Bounds by the axis they vary along, and one space as each language declares it.
fn bounded_cases() -> Vec<(&'static str, EnvContract)> {
    let along = |shape: &[i64], axis: usize| -> Vec<f64> {
        let step: i64 = shape[axis + 1..].iter().product();
        let count: i64 = shape.iter().product();
        (0..count)
            .map(|i| (i / step % shape[axis]) as f64 - 2.0)
            .collect()
    };
    let varying = |shape: &[i64], axis: usize| {
        let count = shape.iter().product::<i64>() as usize;
        each(DType::Float32, shape, along(shape, axis), vec![9.0; count])
    };
    let int64 = |values: [i64; 6]| rlmesh_spaces::encode_i64_scalars(&values, DType::Int64);
    let ints = |low, high| {
        let typed = TypedElementwiseBounds {
            low: int64(low).expect("integers"),
            high: int64(high).expect("integers"),
        };
        bounds(DType::Int64, &[2, 3], BoxBounds::TypedElementwise(typed))
    };
    let same = |dtype, declared: Vec<BoxBounds>| {
        let spaces = declared.into_iter().map(|b| bounds(dtype, &[2], b));
        SpaceSpec {
            spec: Some(SpaceKind::Tuple(TupleSpec {
                spaces: spaces.collect(),
            })),
            ..dict(Vec::new())
        }
    };
    let uniform = |low, high| BoxBounds::Uniform(UniformBounds { low, high });
    let elementwise = |low: [f64; 2], high: [f64; 2]| {
        BoxBounds::Elementwise(ElementwiseBounds {
            low: low.into(),
            high: high.into(),
        })
    };
    let typed = |low: u8, high: u8| {
        BoxBounds::TypedUniform(TypedUniformBounds {
            low: vec![low],
            high: vec![high],
        })
    };
    let typed_each = |low: u8, high: u8| {
        BoxBounds::TypedElementwise(TypedElementwiseBounds {
            low: vec![low; 2],
            high: vec![high; 2],
        })
    };
    let (inf, tenth) = (f64::INFINITY, f64::from(0.1_f32));
    vec![
        (
            "bounds that differ along one axis, or along each",
            untagged(
                "Varying-v0",
                dict(vec![
                    ("last", varying(&[2, 2, 3], 2)),
                    ("first", varying(&[3, 2, 2], 0)),
                    ("middle", varying(&[2, 3, 2], 1)),
                    (
                        "whole",
                        ints([1, 2, 3, 4, 5, i64::MIN], [9, 9, 9, 9, 9, i64::MAX]),
                    ),
                    ("rows", ints([1, 1, 1, 2, 2, 2], [9; 6])),
                    (
                        "half_open",
                        each(DType::Float64, &[2], vec![0.0, -inf], vec![inf, 0.0]),
                    ),
                ]),
                varying(&[4], 0),
            ),
        ),
        (
            "equal bounds, however they were declared",
            untagged(
                "Equal-v0",
                dict(vec![
                    (
                        "unbounded",
                        same(
                            DType::Float32,
                            vec![
                                BoxBounds::Unbounded(true),
                                uniform(-inf, inf),
                                elementwise([-inf; 2], [inf; 2]),
                            ],
                        ),
                    ),
                    (
                        "rounded",
                        same(
                            DType::Float32,
                            vec![
                                uniform(0.0, 0.1),
                                uniform(0.0, tenth),
                                elementwise([0.0; 2], [tenth, 0.1]),
                            ],
                        ),
                    ),
                    (
                        "bytes",
                        same(
                            DType::Uint8,
                            vec![
                                BoxBounds::Unbounded(true),
                                uniform(0.0, 255.0),
                                elementwise([0.0; 2], [255.0; 2]),
                                typed(0, 255),
                                typed_each(0, 255),
                            ],
                        ),
                    ),
                    (
                        "bools",
                        same(
                            DType::Bool,
                            vec![
                                BoxBounds::Unbounded(true),
                                uniform(0.0, 1.0),
                                typed(0, 1),
                                typed_each(0, 1),
                            ],
                        ),
                    ),
                    (
                        "signed",
                        same(
                            DType::Int8,
                            vec![
                                BoxBounds::Unbounded(true),
                                uniform(-128.0, 127.0),
                                typed(0x80, 0x7f),
                            ],
                        ),
                    ),
                    (
                        "beyond",
                        same(DType::Uint64, vec![BoxBounds::Unbounded(true)]),
                    ),
                ]),
                floats(DType::Float32, 1),
            ),
        ),
    ]
}

/// A state tag with `role`, and the fields of `more`.
fn state(role: &str, more: serde_json::Value) -> serde_json::Value {
    let mut tag = json!({"type": "state", "role": role});
    let object = tag.as_object_mut().expect("an object");
    object.extend(more.as_object().cloned().unwrap_or_default());
    tag
}

/// An env of `entries`: each observation's key, space and tag.
fn tagged(
    id: &str,
    entries: Vec<(&str, SpaceSpec, serde_json::Value)>,
    num_envs: u32,
) -> EnvContract {
    let tags: serde_json::Map<String, serde_json::Value> = entries
        .iter()
        .filter(|(_, _, tag)| !tag.is_null())
        .map(|(key, _, tag)| ((*key).to_string(), tag.clone()))
        .collect();
    let spaces = entries.into_iter().map(|(key, space, _)| (key, space));
    contract(
        id,
        dict(spaces.collect()),
        floats(DType::Float32, 1),
        Some(json!({
            "observation": tags,
            "action": {"components": [{"role": "action/gripper", "dim": 1}]},
        })),
        num_envs,
    )
}

/// Each way a tag makes a part, or does not.
fn tagged_cases() -> Vec<(&'static str, EnvContract)> {
    let f32s = |n| floats(DType::Float32, n);
    let f64s = |n| floats(DType::Float64, n);
    let camera = |role: &str| json!({"type": "image", "role": role});
    let sim = |part: &str| json!({"part": part, "provenance": "privileged", "frame": "tool"});
    let gripper = "proprio/gripper";
    let wrench = "proprio/eef_wrench";
    let (pos, vel) = ("proprio/joint_pos", "proprio/joint_vel");
    let int32 = |space: SpaceSpec| SpaceSpec {
        dtype: DType::Int32,
        ..space
    };
    let words = SpaceSpec {
        spec: Some(SpaceKind::Text(TextSpec {
            min_length: 2,
            max_length: 9,
            charset: "abé".into(),
        })),
        ..text()
    };
    let whole = |id, space, tag| {
        let action = json!({"components": [{"role": "action/gripper", "dim": 1}]});
        let tags = json!({"observation": tag, "action": action});
        contract(id, space, f32s(1), Some(tags), 1)
    };
    vec![
        (
            "one tagged image, and nothing else",
            whole("Camera-v0", image(), camera("image/primary")),
        ),
        (
            "one tagged joint reading, and nothing else",
            whole("Joint-v0", f32s(2), state(pos, json!({}))),
        ),
        (
            "integer spaces of 32 bits, and of a shape that is not their count",
            untagged(
                "Int32-v0",
                dict(vec![
                    ("one", int32(discrete(3))),
                    ("many", int32(grid(&[2], vec![3, 4], Vec::new()))),
                    ("shapeless", grid(&[], vec![3, 4, 5], vec![0, 0, 0])),
                    (
                        "bits",
                        SpaceSpec {
                            shape: vec![3],
                            dtype: DType::Uint8,
                            spec: Some(SpaceKind::MultiBinary(MultiBinarySpec)),
                        },
                    ),
                    ("words", words),
                ]),
                int32(grid(&[2], vec![3, 4], vec![1, 0])),
            ),
        ),
        (
            "grippers and wrenches of 64 bits, sensed and read in simulation",
            tagged(
                "Doubles-v0",
                vec![
                    ("grip", f64s(1), state(gripper, json!({"part": "left"}))),
                    ("grip_sim", f64s(1), state(gripper, sim("left"))),
                    ("fingers", f64s(2), state(gripper, json!({"part": "right"}))),
                    ("fingers_sim", f32s(2), state(gripper, sim("right"))),
                    (
                        "ft",
                        f64s(6),
                        state(
                            wrench,
                            json!({"part": "left", "frame": "world", "provenance": "sensed"}),
                        ),
                    ),
                    ("ft_sim", f32s(6), state(wrench, sim("left"))),
                    ("ft_short", f32s(3), state(wrench, sim("right"))),
                ],
                2,
            ),
        ),
        (
            "joint readings in another order, one of them with labels",
            tagged(
                "Joints-v0",
                vec![
                    ("tau", f32s(3), state("x/joint_torque", json!({}))),
                    ("dq", f32s(3), state(vel, json!({}))),
                    ("q", f32s(3), state(pos, json!({"labels": ["a", "b", "c"]}))),
                ],
                2,
            ),
        ),
        (
            "joint readings no part joins",
            tagged(
                "Apart-v0",
                vec![
                    ("q", f32s(2), state(pos, json!({}))),
                    ("dq", f64s(2), state(vel, json!({}))),
                    ("q_flat", boxed(DType::Float32, &[1, 2], 0.0, 1.0), {
                        state(pos, json!({"part": "flat"}))
                    }),
                    ("q_int", boxed(DType::Int32, &[2], 0.0, 1.0), {
                        state(pos, json!({"part": "int"}))
                    }),
                    (
                        "q_sim",
                        f32s(2),
                        state(pos, json!({"provenance": "privileged"})),
                    ),
                ],
                1,
            ),
        ),
        (
            "body parts named in every way",
            tagged(
                "Bodies-v0",
                vec![
                    ("a", f32s(1), state(gripper, json!({"part": "a__b"}))),
                    (
                        "b",
                        f32s(2),
                        state(gripper, json!({"part": "_Left-Hand_2_"})),
                    ),
                    ("c", f32s(1), state(gripper, json!({"part": ""}))),
                    ("d", image(), {
                        json!({"type": "image", "role": "image/wrist", "part": "left_arm"})
                    }),
                ],
                1,
            ),
        ),
        (
            "tags of a role or a kind that makes no part of its own",
            tagged(
                "Others-v0",
                vec![
                    ("note", text(), json!({"type": "text", "role": "x/note"})),
                    ("order", f32s(2), {
                        json!({"type": "text", "role": "text/instruction"})
                    }),
                    ("said", text(), {
                        json!({"type": "text", "role": "text/instruction", "x-lang": "en"})
                    }),
                    ("said_again", text(), {
                        json!({"type": "text", "role": "text/instruction"})
                    }),
                    ("chw", image(), {
                        json!({"type": "image", "role": "image/primary", "layout": "chw"})
                    }),
                    (
                        "floats",
                        boxed(DType::Float32, &[4, 6, 3], 0.0, 1.0),
                        camera("image/secondary"),
                    ),
                    (
                        "rgba",
                        boxed(DType::Uint8, &[4, 6, 4], 0.0, 255.0),
                        camera("image/secondary"),
                    ),
                    (
                        "bits",
                        SpaceSpec {
                            shape: vec![4, 6, 3],
                            dtype: DType::Uint8,
                            spec: Some(SpaceKind::MultiBinary(MultiBinarySpec)),
                        },
                        camera("image/wrist"),
                    ),
                    (
                        "all",
                        f32s(4),
                        state(
                            "proprio/eef_rot",
                            json!({"encoding": ["quat_xyzw", "quat_wxyz"], "range": [-1, 1],
                                   "frame": "world", "provenance": "estimated", "part": "left",
                                   "labels": ["x", "y", "z", "w"], "ext.a": [1, 2.5, null]}),
                        ),
                    ),
                    ("open", f32s(3), state(gripper, json!({"polarity": "open"}))),
                    (
                        "split",
                        f32s(5),
                        json!({"type": "split", "x-a": 1, "later": 2, "fields": [
                            {"role": "proprio/eef_rot", "dim": 3, "encoding": "axis_angle",
                             "range": [-4, 4], "frame": "world", "provenance": "sensed",
                             "part": "left", "labels": ["x", "y", "z"], "x-b": 1},
                            {"role": gripper, "dim": 1, "polarity": "close", "later": 3},
                            {"dim": 1}]}),
                    ),
                ],
                1,
            ),
        ),
        (
            "untagged keys at the paths of tagged ones, before them and after",
            tagged(
                "Taken-v0",
                vec![
                    ("arm", f32s(1), serde_json::Value::Null),
                    ("q", f32s(2), state(pos, json!({}))),
                    ("grip", f32s(1), state(gripper, json!({}))),
                    ("gripper", f32s(1), serde_json::Value::Null),
                    (
                        "scene",
                        dict(vec![("cam", f32s(1)), ("cam_side", f32s(1))]),
                        serde_json::Value::Null,
                    ),
                    ("top", image(), camera("image/primary")),
                ],
                1,
            ),
        ),
        ("tags under a tuple, with keys a reader skips", {
            let tuple = |spaces| SpaceSpec {
                spec: Some(SpaceKind::Tuple(TupleSpec { spaces })),
                ..dict(Vec::new())
            };
            let named = vec![
                ("x-grip", f32s(1)),
                ("x-pair", tuple(vec![f32s(2)])),
                ("rest", f32s(1)),
            ];
            let pair = tuple(vec![image(), dict(named)]);
            let nodes = json!([
                camera("image/primary"),
                {"x-grip": state(gripper, json!({})), "x-pair": [state(pos, json!({}))],
                 "x-note": {"a": 1}, "x-typed": {"type": 3}, "ext.note": 2},
            ]);
            let mut env = whole("Nested-v0", pair, nodes.clone());
            let encoding = json!({"base": "axis_angle", "to_base": "m:f", "later": 1, "x-c": 1});
            let tags = json!({
                "x-note": "ignored",
                "observation": nodes,
                "action": {"x-note": 1, "clip": [-1, 1], "components": [
                    {"role": "action/delta_eef_rot", "dim": 3, "encoding": encoding},
                ]},
            });
            env.action_space = Some(f32s(3));
            env.metadata = Some(MetaMap::from_iter([(
                rlmesh::lockstep::adapters::ENV_METADATA_KEY.to_string(),
                native(&tags),
            )]));
            env
        }),
        (
            "arrays of 4096 bytes, the last that count as small, and of one more",
            untagged(
                "Large-v0",
                dict(vec![
                    ("small", boxed(DType::Uint8, &[4096], 0.0, 1.0)),
                    ("large", boxed(DType::Uint8, &[4097], 0.0, 1.0)),
                ]),
                f32s(1),
            ),
        ),
        (
            "long keys, cut for their prefix or because they meet, and a letter that is not ASCII",
            untagged(
                "Long-v0",
                dict(vec![
                    ("0_key_of_exactly_32_characters__", f32s(1)),
                    ("a_long_observation_key_of_30_c", f32s(1)),
                    ("A_long_observation_key_of_30_c", f32s(1)),
                    // The kelvin sign, whose lowercase is an ASCII `k`.
                    ("\u{212a}elvin", f32s(1)),
                    ("arm", dict(vec![("Pos", f32s(1)), ("pos", f32s(1))])),
                ]),
                f32s(1),
            ),
        ),
    ]
}

/// What the table does with shapes, bounds and tags that no case above holds.
fn further_cases() -> Vec<(&'static str, EnvContract)> {
    let f32s = |n| floats(DType::Float32, n);
    let f64s =
        |low: Vec<f64>, high: Vec<f64>, shape: &[i64]| each(DType::Float64, shape, low, high);
    let bits = |shape: &[i64]| SpaceSpec {
        shape: shape.to_vec(),
        dtype: DType::Int8,
        spec: Some(SpaceKind::MultiBinary(MultiBinarySpec)),
    };
    let typed = |dtype, shape: &[i64], low: &[i64], high: &[i64]| {
        let bytes = |edge| rlmesh_spaces::encode_i64_scalars(edge, dtype).expect("integers");
        let each = TypedElementwiseBounds {
            low: bytes(low),
            high: bytes(high),
        };
        bounds(dtype, shape, BoxBounds::TypedElementwise(each))
    };
    let by = |f: fn(i64) -> f64, count| (0..count).map(f).collect::<Vec<_>>();
    let eight = [1, 2, 1, 2, 1, 2, 1, 2];
    let mut empty = untagged("Empty-v0", f32s(1), f32s(1));
    empty.metadata = Some(MetaMap::new());
    let mut array_range = tagged(
        "Ranged-v0",
        vec![("q", f32s(2), state("proprio/joint_pos", json!({})))],
        1,
    );
    let range = Tensor::from_slice(
        &[-2.5_f64, 2.5].map(f64::to_le_bytes).concat(),
        &[2],
        DType::Float64,
    );
    let tags = array_range
        .metadata
        .iter_mut()
        .flat_map(MetaMap::values_mut);
    for tags in tags {
        let MetaValue::Map(tags) = tags else { continue };
        let Some(MetaValue::Map(nodes)) = tags.get_mut("observation") else {
            continue;
        };
        let Some(MetaValue::Map(tag)) = nodes.get_mut("q") else {
            continue;
        };
        let range = MetaValue::Tensor(range.clone().expect("a tensor"));
        tag.insert("range".into(), range);
    }
    vec![
        (
            "keys that only begin with a path the table keeps",
            untagged(
                "Masks-v0",
                dict(vec![("action_mask", bits(&[3])), ("actions", f32s(1))]),
                bits(&[2]),
            ),
        ),
        (
            "integer spaces of one and of three dimensions",
            untagged(
                "Grids-v0",
                dict(vec![
                    ("cube", grid(&[2, 1, 2], vec![2, 3, 4, 5], vec![0, 1, 0, 0])),
                    ("bit", bits(&[1])),
                    ("bits", bits(&[2, 1, 2])),
                ]),
                grid(&[2, 1, 2], vec![2, 3, 4, 5], Vec::new()),
            ),
        ),
        (
            "bounds at the ends of their type",
            untagged(
                "Ends-v0",
                dict(vec![
                    ("half", boxed(DType::Float16, &[2], -0.1, 0.1)),
                    ("wide", boxed(DType::Int64, &[2], -9.3e18, 9.3e18)),
                    (
                        "large",
                        typed(DType::Uint64, &[3], &[0, 1, i64::MIN], &[-1, -2, -3]),
                    ),
                    ("zeros", f64s(vec![-0.0, 0.0], vec![0.0, 0.0], &[2])),
                    ("zero", f64s(vec![-0.0, -0.0], vec![0.0, 0.0], &[2])),
                ]),
                f32s(1),
            ),
        ),
        (
            "bounds that differ along axes apart",
            untagged(
                "Axes-v0",
                dict(vec![
                    (
                        "crossed",
                        f64s(
                            by(|i| (i % 3) as f64, 6),
                            by(|i| (i / 3 + 5) as f64, 6),
                            &[2, 3],
                        ),
                    ),
                    (
                        "outer",
                        f64s(
                            by(|i| (i / 4 * 2 + i % 2) as f64, 8),
                            vec![9.0; 8],
                            &[2, 2, 2],
                        ),
                    ),
                    (
                        "eight",
                        f64s(
                            by(|i| (i / 8 * 2 + i % 2) as f64, 16),
                            vec![9.0; 16],
                            &eight,
                        ),
                    ),
                ]),
                f32s(1),
            ),
        ),
        (
            "tags beside others of their kind, and under keys marked ignorable",
            tagged(
                "Tagged-v0",
                vec![
                    ("cam", image(), {
                        json!({"type": "image", "role": "image/primary", "upside_down": true})
                    }),
                    (
                        "q",
                        f32s(2),
                        state("proprio/joint_pos", json!({"labels": ["a", "b"]})),
                    ),
                    (
                        "dq",
                        f32s(2),
                        state("proprio/joint_vel", json!({"labels": ["c", "d"]})),
                    ),
                    (
                        "column",
                        boxed(DType::Float32, &[2, 1], -1.0, 1.0),
                        state("proprio/joint_pos", json!({"part": "left"})),
                    ),
                    (
                        "x-depth",
                        f32s(2),
                        json!({"type": "depth", "role": "depth/primary"}),
                    ),
                ],
                1,
            ),
        ),
        ("a range given as an array", array_range),
        ("metadata with nothing in it", empty),
    ]
}

/// What an env of today's edition publishes for its driver to apply.
fn publishing(mode: AutoresetMode) -> GymEnvInfo {
    let mut info = info(untagged(
        "Published-v0",
        floats(DType::Float32, 1),
        discrete(2),
    ));
    info.contract.autoreset_mode = mode;
    let edition = Edition::parse("2026.12").expect("an edition");
    info.driver_defaults = Some(DriverDefaults::published(edition, mode));
    info
}

/// What an env publishes beside its spaces and tags.
fn published() -> GymEnvInfo {
    let mut env = contract("Told-v1", floats(DType::Float32, 1), discrete(2), None, 4);
    env.render_mode = "rgb_array".into();
    env.autoreset_mode = AutoresetMode::SameStep;
    let small = Tensor::from_slice(&[1, 0, 2, 0], &[2], DType::Int16).expect("a tensor");
    env.metadata = Some(MetaMap::from_iter([
        (rlmesh::ENV_CHUNK_KEY.into(), MetaValue::Int(4)),
        (rlmesh::ENV_TICK_HZ_KEY.into(), MetaValue::Float(12.5)),
        ("null".into(), MetaValue::Null),
        ("bool".into(), MetaValue::Bool(true)),
        ("whole".into(), MetaValue::Float(2.0)),
        ("inf".into(), MetaValue::Float(f64::INFINITY)),
        ("down".into(), MetaValue::Float(f64::NEG_INFINITY)),
        ("nan".into(), MetaValue::Float(f64::NAN)),
        ("$dollar".into(), MetaValue::Bool(false)),
        ("bytes".into(), MetaValue::Bytes(vec![0, 255])),
        ("tensor".into(), MetaValue::Tensor(small)),
        (
            "array".into(),
            MetaValue::Array {
                shape: vec![1],
                items: vec![MetaValue::String("a".into())],
            },
        ),
        (
            "nested".into(),
            MetaValue::List(vec![MetaValue::Map(MetaMap::from_iter([(
                "é \"key\"".into(),
                MetaValue::Int(i64::MIN),
            )]))]),
        ),
    ]));
    GymEnvInfo {
        contract: env,
        workflow_edition: "2026.06".into(),
        capabilities: vec!["subset_step".into(), "later".into()],
        driver_defaults: None,
    }
}

fn cases() -> Vec<(&'static str, EnvContract)> {
    vec![
        (
            "an image dict with state, text and a tagged action",
            manipulation(1),
        ),
        ("the same as a vector env of three lanes", manipulation(3)),
        (
            "an untagged state vector and float action",
            contract(
                "Locomotion-v0",
                floats(DType::Float64, 17),
                floats(DType::Float32, 6),
                None,
                1,
            ),
        ),
        (
            "an untagged discrete action",
            contract(
                "Balance-v0",
                floats(DType::Float32, 4),
                discrete(2),
                None,
                1,
            ),
        ),
        (
            "joint state with labels and a tagged joint action",
            contract(
                "Bimanual-v0",
                dict(vec![
                    ("top", image()),
                    ("qpos", floats(DType::Float64, 2)),
                    ("qvel", floats(DType::Float64, 2)),
                    ("tau", floats(DType::Float32, 2)),
                    ("grip", floats(DType::Float32, 1)),
                    ("fingers", floats(DType::Float64, 2)),
                    ("ft", floats(DType::Float32, 6)),
                ]),
                floats(DType::Float32, 4),
                Some(json!({
                    "observation": {
                        "top": {"type": "image", "role": "image/secondary"},
                        "qpos": {"type": "state", "role": "proprio/joint_pos", "part": "left_arm",
                                 "labels": ["elbow", "wrist"], "provenance": "privileged"},
                        "qvel": {"type": "state", "role": "proprio/joint_vel", "part": "left_arm",
                                 "labels": ["elbow", "wrist"], "provenance": "privileged"},
                        "tau": {"type": "state", "role": "x/joint_torque", "part": "right_arm"},
                        "grip": {"type": "state", "role": "proprio/gripper", "part": "left_arm"},
                        "fingers": {"type": "state", "role": "proprio/gripper",
                                    "part": "right_arm"},
                        "ft": {"type": "state", "role": "proprio/eef_wrench", "frame": "tool"},
                    },
                    "action": {"components": [
                        {"role": "action/joint_pos", "dim": 4, "part": "left_arm"},
                    ]},
                })),
                1,
            ),
        ),
        (
            "text, a tuple and the integer spaces, untagged",
            contract(
                "Puzzle-v0",
                dict(vec![
                    ("prompt", text()),
                    (
                        "pair",
                        SpaceSpec {
                            shape: Vec::new(),
                            dtype: DType::Unspecified,
                            spec: Some(SpaceKind::Tuple(TupleSpec {
                                spaces: vec![
                                    boxed(DType::Int8, &[3], -4.0, 4.0),
                                    boxed(DType::Uint64, &[2], 0.0, 9.0),
                                ],
                            })),
                        },
                    ),
                    (
                        "mb",
                        SpaceSpec {
                            shape: vec![5],
                            dtype: DType::Int8,
                            spec: Some(SpaceKind::MultiBinary(MultiBinarySpec)),
                        },
                    ),
                ]),
                SpaceSpec {
                    shape: vec![2],
                    dtype: DType::Int64,
                    spec: Some(SpaceKind::MultiDiscrete(MultiDiscreteSpec {
                        nvec: vec![3, 4],
                        ..Default::default()
                    })),
                },
                None,
                2,
            ),
        ),
        (
            "a tagged reading and an action of no dimensions, in two lanes",
            contract(
                "Valve-v0",
                dict(vec![
                    ("grip", boxed(DType::Float64, &[], 0.0, 1.0)),
                    ("count", boxed(DType::Uint8, &[], 0.0, 9.0)),
                ]),
                boxed(DType::Float32, &[], -1.0, 1.0),
                Some(json!({
                    "observation": {"grip": {"type": "state", "role": "proprio/gripper"}},
                    "action": {"components": [{"role": "action/gripper", "dim": 1}]},
                })),
                2,
            ),
        ),
    ]
}

fn info(contract: EnvContract) -> GymEnvInfo {
    let mut defaults = DriverDefaults::unpublished();
    defaults.default_max_episode_steps = 50;
    GymEnvInfo {
        contract,
        workflow_edition: "2026.12".into(),
        capabilities: Vec::new(),
        driver_defaults: Some(defaults),
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn leaf_bytes(leaf: &Leaf, lanes: usize) -> Bytes {
    match leaf.lane_bytes {
        None => {
            let bodies: Vec<String> = (0..lanes).map(|i| format!("lane {i}")).collect();
            let mut out = Vec::new();
            out.extend_from_slice(&(lanes as u64).to_le_bytes());
            for body in &bodies {
                out.extend_from_slice(&(body.len() as u64).to_le_bytes());
            }
            for body in &bodies {
                out.extend_from_slice(body.as_bytes());
            }
            Bytes::from(out)
        }
        Some(per_lane) => Bytes::from(
            (0..per_lane * lanes)
                .map(|i| (i as u8).wrapping_mul(31).wrapping_add(7))
                .collect::<Vec<u8>>(),
        ),
    }
}

fn field(f: &FieldSpec) -> String {
    let mut out = format!("{}:{}{:?}", f.name, f.dtype.name(), f.shape);
    if !f.unit.is_empty() {
        let _ = write!(out, " {}", f.unit);
    }
    if !f.rotation.is_empty() {
        let _ = write!(out, " {}", f.rotation);
    }
    out
}

fn part_line(part: &PartSpec, layout: &Layout, zero_copy: bool) -> String {
    let fields: Vec<String> = part.fields.iter().map(field).collect();
    let mut out = format!(
        "part {} kind {} channel {} fields [{}]",
        part.path,
        part.kind,
        part.channel.0,
        fields.join(", ")
    );
    if let Some(command) = &part.command {
        let fields: Vec<String> = command.fields.iter().map(field).collect();
        let _ = write!(
            out,
            " command {} [{}] safe {}",
            command.mode,
            fields.join(", "),
            command.safe_behavior
        );
    }
    if !part.frame.is_empty() {
        let _ = write!(out, " frame {}", part.frame);
    }
    if !part.names.is_empty() {
        let _ = write!(out, " names {:?}", part.names);
    }
    match layout {
        Layout::Packed {
            offsets, stride, ..
        } => {
            let _ = write!(out, " packed stride {stride} offsets {offsets:?}");
        }
        Layout::Text => out.push_str(" text"),
    }
    if zero_copy {
        out.push_str(" zero-copy");
    }
    out
}

fn describe(name: &str, info: GymEnvInfo) -> String {
    let lanes = info.contract.num_envs.max(1) as usize;
    let Ok(mut map) = GymMap::new(info, GYM_HZ) else {
        return format!("# {name}\nrefused\n");
    };
    let description =
        rlmesh::lockstep::pair::describe(&ParticipantId::new("env").expect("an id"), &mut map)
            .expect("a description");
    let reply = ChannelReply {
        request_id: 1,
        result: Ok(Some(ChannelBody::Answer(Answer::EnvDescription(Box::new(
            description,
        ))))),
        index: 0,
        last: true,
    };
    let mut out = format!("# {name}\n");
    for part in map.parts() {
        let _ = writeln!(
            out,
            "{}",
            part_line(&part.spec, &part.layout, part.zero_copy)
        );
    }
    let _ = writeln!(out, "describe {}", hex(&encode_channel_reply(&reply)));
    for (side, label) in [(&map.observation, "observation"), (&map.action, "action")] {
        let leaves: Vec<Bytes> = side.leaves.iter().map(|l| leaf_bytes(l, lanes)).collect();
        let slabs = map::pack(side, &leaves, lanes).expect("pack");
        for (part, slab) in side.parts.iter().zip(&slabs) {
            let _ = writeln!(out, "{label} {} {}", part.spec.path, hex(slab));
        }
        assert_eq!(
            map::unpack(side, &slabs, lanes).expect("unpack"),
            leaves,
            "{name}: {label} slabs give back the leaves"
        );
    }
    out
}

#[test]
fn a_gym_env_describes_the_parts_and_slabs_it_always_has() {
    let mut text = String::from(
        "# What a Gym env describes as parts on the pair, and its step's part slabs (lanes as \
         its num_envs). A change here is a wire change: it needs a negotiated feature.\n",
    );
    let contracts = [
        cases(),
        corner_cases(),
        bounded_cases(),
        tagged_cases(),
        further_cases(),
    ];
    let told = [
        (
            "all an env publishes beside its spaces and tags",
            published(),
        ),
        (
            "driver defaults of an env its driver resets",
            publishing(AutoresetMode::Disabled),
        ),
        (
            "driver defaults of an env that resets itself",
            publishing(AutoresetMode::NextStep),
        ),
    ];
    for (name, info) in contracts
        .into_iter()
        .flatten()
        .map(|(name, contract)| (name, info(contract)))
        .chain(told)
    {
        text.push('\n');
        text.push_str(&describe(name, info));
    }
    common::golden::assert_golden(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE),
        &text,
        "a Gym env's parts or slabs changed: that is a wire change, which needs a feature the \
         two sides negotiate, not a new fixture",
    );
}
