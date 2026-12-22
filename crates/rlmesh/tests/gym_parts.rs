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
    TextSpec, TupleSpec, TypedElementwiseBounds, TypedUniformBounds, UniformBounds,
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

fn describe(name: &str, contract: EnvContract) -> String {
    let lanes = contract.num_envs.max(1) as usize;
    let Ok(mut map) = GymMap::new(info(contract), GYM_HZ) else {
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
    for (name, contract) in cases().into_iter().chain(corner_cases()) {
        text.push('\n');
        text.push_str(&describe(name, contract));
    }
    common::golden::assert_golden(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE),
        &text,
        "a Gym env's parts or slabs changed: that is a wire change, which needs a feature the \
         two sides negotiate, not a new fixture",
    );
}
