//! A lockstep robot as the one-lane env a model runs.
//!
//! - The observation is the robot's [`GymView`] without a controller: every
//!   part, keyed by entry.
//! - The action is one flat float `Box`: each commanded part's command
//!   fields, in part order, bounded by the part's declared limits.
//! - The v1 tags a model's adapter matches come from each part's kind,
//!   command and path, by the table in [`part_roles`](super::part_roles).

use std::collections::BTreeMap;

use rlmesh_adapters::v1::{
    ActionEncoding, ENV_METADATA_KEY, EnvTags, FRAMES, FrameRef, ImageLayout, ImageTag, ObsLeaf,
    ObsNode, REFERENCES, StateTag, TextTag,
};
use rlmesh_session::spec::apply::{Tensor, Value};
use rlmesh_session::spec::normalise::attrs;
use rlmesh_session::wire::{DType, PartSpec};
use rlmesh_spaces::{
    AutoresetMode, BoxBounds, BoxSpec, ElementwiseBounds, EnvContract, SpaceKind, SpaceSpec,
    UniformBounds,
};
use serde_json::{Value as Json, json};

use crate::lockstep::error::GymError;
use crate::lockstep::meta_json;
use crate::lockstep::part_roles as roles;
use crate::lockstep::view::GymView;

/// One command field's place in the flat action vector.
#[derive(Clone, Debug, PartialEq)]
pub struct CommandField {
    /// Its name.
    pub name: String,
    /// The dtype the part takes it in.
    pub dtype: DType,
    /// Its shape.
    pub shape: Vec<u32>,
    /// Its first element in the vector.
    pub offset: usize,
    /// Its element count.
    pub len: usize,
}

/// One commanded part's slice of the flat action vector.
#[derive(Clone, Debug, PartialEq)]
pub struct CommandSlice {
    /// Its action entry in the view.
    pub entry: String,
    /// Its command fields, in payload order.
    pub fields: Vec<CommandField>,
}

/// A lockstep robot presented to a model: its contract, and where each
/// commanded part sits in the action vector.
#[derive(Clone, Debug)]
pub struct RobotContract {
    /// One env named for the robot, its observation the view's, its action
    /// the flat vector, its tags (when they hold) in its metadata.
    pub contract: EnvContract,
    /// The commanded parts, in vector order.
    pub commands: Vec<CommandSlice>,
    /// The vector's dtype: `float64` when any command field is, else
    /// `float32`.
    pub dtype: DType,
}

impl RobotContract {
    /// The contract of `robot` as `view` (a view without a controller)
    /// presents it.
    ///
    /// # Errors
    /// The robot commands nothing, or a commanded part takes a command that
    /// is not `float32` or `float64` (a model's action is one float vector).
    pub fn of(robot: &str, view: &GymView) -> Result<Self, GymError> {
        Self::new(
            robot,
            view.spaces().0,
            &view.observed_parts(),
            &view.commanded_parts(),
        )
    }

    /// The contract of `robot` with `observation` (its view's observation
    /// space), whose `observed` and `commanded` parts are keyed by entry.
    ///
    /// # Errors
    /// As [`Self::of`].
    pub fn new(
        robot: &str,
        observation: SpaceSpec,
        observed: &[(&str, &PartSpec)],
        commanded: &[(&str, &PartSpec)],
    ) -> Result<Self, GymError> {
        if commanded.is_empty() {
            return Err(GymError::Config(format!(
                "robot {robot} has no commandable part, so a model has nothing to drive"
            )));
        }
        let mut commands = Vec::with_capacity(commanded.len());
        let mut bounds = Vec::new();
        let mut wide = false;
        for (entry, part) in commanded {
            let Some(command) = &part.command else {
                continue;
            };
            let mut fields = Vec::with_capacity(command.fields.len());
            for field in &command.fields {
                if !matches!(field.dtype, DType::F32 | DType::F64) {
                    return Err(GymError::Config(format!(
                        "robot {robot}: part {} (kind {}, command {}) takes {} as {}, and a \
                         model's action is one float vector; drive this robot with a \
                         realtime.Controller",
                        part.path,
                        part.kind,
                        command.mode,
                        field.name,
                        field.dtype.name()
                    )));
                }
                wide |= field.dtype == DType::F64;
                let len = field.shape.iter().map(|d| *d as usize).product();
                let declared = command.limit(&field.name);
                let pair = |i: usize| {
                    let at = |v: &[f64]| match v.len() {
                        1 => Some(v[0]),
                        n if n == len => Some(v[i]),
                        _ => None,
                    };
                    declared
                        .and_then(|l| Some((at(&l.low)?, at(&l.high)?)))
                        .unwrap_or((f64::NEG_INFINITY, f64::INFINITY))
                };
                fields.push(CommandField {
                    name: field.name.clone(),
                    dtype: field.dtype,
                    shape: field.shape.clone(),
                    offset: bounds.len(),
                    len,
                });
                bounds.extend((0..len).map(pair));
            }
            commands.push(CommandSlice {
                entry: (*entry).to_string(),
                fields,
            });
        }
        let dtype = if wide { DType::F64 } else { DType::F32 };
        let tags = robot_tags(observed, commanded, &bounds);
        let metadata = tags
            .and_then(|tags| serde_json::to_value(tags).ok())
            .and_then(|tags| meta_json::map_from_value(json!({ ENV_METADATA_KEY: tags })).ok());
        let action = SpaceSpec {
            shape: vec![bounds.len() as i64],
            dtype: rlmesh_spaces::DType::from_name(dtype.name()).unwrap_or_default(),
            spec: Some(SpaceKind::Box(BoxSpec {
                bounds: Some(box_bounds(&bounds)),
            })),
        };
        Ok(Self {
            contract: EnvContract {
                id: robot.to_string(),
                render_mode: String::new(),
                num_envs: 1,
                autoreset_mode: AutoresetMode::Disabled,
                observation_space: Some(observation),
                action_space: Some(action),
                metadata,
            },
            commands,
            dtype,
        })
    }

    /// One action vector (raw little-endian, [`Self::dtype`]) as the view's
    /// actions by entry.
    ///
    /// # Errors
    /// The vector is not the action space's length.
    pub fn actions(&self, vector: &[u8]) -> Result<Vec<(String, Value)>, GymError> {
        let size = self.dtype.size() as usize;
        let total: usize = self
            .commands
            .iter()
            .flat_map(|c| &c.fields)
            .map(|f| f.len)
            .sum();
        if vector.len() != total * size {
            return Err(GymError::Value(format!(
                "an action of {} bytes, the robot takes {total} {}",
                vector.len(),
                self.dtype.name()
            )));
        }
        let element = |i: usize| -> f64 {
            let bytes = &vector[i * size..(i + 1) * size];
            match self.dtype {
                DType::F64 => f64::from_le_bytes(bytes.try_into().unwrap_or([0; 8])),
                _ => f64::from(f32::from_le_bytes(bytes.try_into().unwrap_or([0; 4]))),
            }
        };
        let tensor = |field: &CommandField| Tensor {
            dtype: field.dtype,
            shape: field.shape.clone(),
            data: (field.offset..field.offset + field.len)
                .flat_map(|i| match field.dtype {
                    DType::F64 => element(i).to_le_bytes().to_vec(),
                    _ => (element(i) as f32).to_le_bytes().to_vec(),
                })
                .collect(),
        };
        Ok(self
            .commands
            .iter()
            .map(|command| {
                let value = match command.fields.as_slice() {
                    [field] => Value::Tensor(tensor(field)),
                    fields => Value::Dict(
                        fields
                            .iter()
                            .map(|field| (field.name.clone(), tensor(field)))
                            .collect(),
                    ),
                };
                (command.entry.clone(), value)
            })
            .collect())
    }
}

fn box_bounds(bounds: &[(f64, f64)]) -> BoxBounds {
    match bounds.first() {
        Some(first) if bounds.iter().all(|b| b == first) => BoxBounds::Uniform(UniformBounds {
            low: first.0,
            high: first.1,
        }),
        Some(_) => BoxBounds::Elementwise(ElementwiseBounds {
            low: bounds.iter().map(|b| b.0).collect(),
            high: bounds.iter().map(|b| b.1).collect(),
        }),
        None => BoxBounds::Uniform(UniformBounds {
            low: f64::NEG_INFINITY,
            high: f64::INFINITY,
        }),
    }
}

/// The body part a part at `path` names: the segments left once its kind's
/// canonical `tail` is dropped, joined with `_` (`left/arm/arm` is
/// `left_arm`), and `None` when none are left. A path that does not end in
/// `tail` keeps every segment.
pub fn body_part(path: &str, tail: &str) -> Option<String> {
    joined(strip_tail(path, tail).unwrap_or(path))
}

fn strip_tail<'p>(path: &'p str, tail: &str) -> Option<&'p str> {
    if tail.is_empty() {
        return None;
    }
    match path.strip_suffix(tail)? {
        "" => Some(""),
        head => head.strip_suffix('/'),
    }
}

fn joined(head: &str) -> Option<String> {
    (!head.is_empty()).then(|| head.split('/').collect::<Vec<_>>().join("_"))
}

/// The v1 tags of a robot whose `observed` and `commanded` parts are keyed
/// by entry, `bounds` holding each action element's limits: `None` when
/// they do not hold together (two components under one role and part).
/// An action role only one part takes names no body part, so a model that
/// names none drives it; an observation keeps its part, which a model that
/// names none still binds.
pub fn robot_tags(
    observed: &[(&str, &PartSpec)],
    commanded: &[(&str, &PartSpec)],
    bounds: &[(f64, f64)],
) -> Option<EnvTags> {
    let observation: BTreeMap<String, ObsNode> = observed
        .iter()
        .filter_map(|(entry, part)| Some(((*entry).to_string(), observation_node(part)?)))
        .collect();
    let mut components = Vec::new();
    let mut offset = 0;
    for (_, part) in commanded {
        for mut component in action_components(part) {
            let dim = component["dim"].as_u64().unwrap_or(0) as usize;
            if let Some(range) = uniform(bounds.get(offset..offset + dim).unwrap_or_default()) {
                component["range"] = json!([range.0, range.1]);
            }
            offset += dim;
            components.push(component);
        }
    }
    let roles: Vec<Json> = components.iter().map(|c| c["role"].clone()).collect();
    for component in &mut components {
        let alone = roles
            .iter()
            .filter(|role| **role == component["role"])
            .count()
            == 1;
        if let (true, Some(component)) = (alone, component.as_object_mut()) {
            component.remove("part");
        }
    }
    let tags = json!({
        "observation": serde_json::to_value(ObsNode::Dict(observation)).ok()?,
        "action": {"components": components},
    });
    match rlmesh_adapters::v1::parse_value(tags) {
        Ok(tags) => Some(tags),
        Err(err) => {
            tracing::warn!(%err, "the robot's parts give no consistent tags; it publishes none");
            None
        }
    }
}

fn uniform(bounds: &[(f64, f64)]) -> Option<(f64, f64)> {
    let first = *bounds.first()?;
    (first.0.is_finite() && first.1.is_finite() && bounds.iter().all(|b| *b == first))
        .then_some(first)
}

fn observation_node(part: &PartSpec) -> Option<ObsNode> {
    let mut leaves = field_tags(part);
    match part.fields.as_slice() {
        [_] => leaves.pop().map(|(_, leaf)| ObsNode::Leaf(leaf)),
        _ if leaves.is_empty() => None,
        _ => Some(ObsNode::Dict(
            leaves
                .into_iter()
                .map(|(field, leaf)| (field.to_string(), ObsNode::Leaf(leaf)))
                .collect(),
        )),
    }
}

fn state(role: &str, part: Option<String>, provenance: bool, labels: &[String]) -> ObsLeaf {
    ObsLeaf::State(StateTag {
        role: role.to_string(),
        encoding: None,
        range: None,
        frame: None,
        provenance: provenance.then(|| FrameRef::from(roles::PRIVILEGED_PROVENANCE)),
        part,
        labels: (!labels.is_empty()).then(|| labels.to_vec()),
        polarity: None,
        unknown: BTreeMap::new(),
    })
}

fn field_tags(part: &PartSpec) -> Vec<(&'static str, ObsLeaf)> {
    let path = part.path.as_str();
    let (rest, privileged) = match path
        .strip_prefix(roles::PRIVILEGED)
        .and_then(|r| r.strip_prefix('/'))
    {
        Some(rest) => (rest, true),
        None => (path, false),
    };
    match part.kind.as_str() {
        "camera" if !privileged => roles::CAMERAS
            .iter()
            .find_map(|(role, tail)| Some((*role, strip_tail(rest, tail)?)))
            .map(|(role, head)| {
                let image = ImageTag {
                    role: role.to_string(),
                    layout: ImageLayout::Hwc,
                    upside_down: part.attrs.get(attrs::MOUNT).map(String::as_str)
                        == Some("upside_down"),
                    part: joined(head),
                    unknown: BTreeMap::new(),
                };
                ("image", ObsLeaf::Image(image))
            })
            .into_iter()
            .collect(),
        "text" if path == roles::INSTRUCTION.1 => vec![(
            "text",
            ObsLeaf::Text(TextTag {
                role: roles::INSTRUCTION.0.to_string(),
                unknown: BTreeMap::new(),
            }),
        )],
        "gripper" => vec![(
            "pos",
            state(
                roles::GRIPPER_STATE,
                body_part(rest, roles::GRIPPER),
                privileged,
                &[],
            ),
        )],
        "joints" => match strip_tail(rest, roles::FINGERS) {
            Some(head) => part
                .fields
                .iter()
                .filter(|f| f.name == "pos")
                .map(|_| {
                    (
                        "pos",
                        state(roles::GRIPPER_STATE, joined(head), privileged, &[]),
                    )
                })
                .collect(),
            None => roles::JOINT_FIELDS
                .iter()
                .filter(|(field, _)| part.fields.iter().any(|f| f.name == *field))
                .map(|(field, role)| {
                    let body = body_part(rest, roles::ARM);
                    (*field, state(role, body, privileged, &part.names))
                })
                .collect(),
        },
        _ => Vec::new(),
    }
}

fn action_components(part: &PartSpec) -> Vec<Json> {
    let Some(command) = &part.command else {
        return Vec::new();
    };
    let path = part.path.as_str();
    let dims: Vec<usize> = command
        .fields
        .iter()
        .map(|f| f.shape.iter().map(|d| *d as usize).product())
        .collect();
    let dim: usize = dims.iter().sum();
    let labels = (part.names.len() == dim).then_some(&part.names);
    let component = |role: &str, dim: usize, body: Option<String>| {
        let mut out = json!({"role": role, "dim": dim});
        if let Some(body) = body {
            out["part"] = json!(body);
        }
        out
    };
    let joints = roles::JOINT_COMMANDS
        .iter()
        .find(|(mode, _)| part.kind == "joints" && *mode == command.mode);
    if let Some((_, role)) = joints {
        let mut out = component(role, dim, body_part(path, roles::ARM));
        if let Some(labels) = labels {
            out["labels"] = json!(labels);
        }
        return vec![out];
    }
    if part.kind == "gripper" && command.mode == "position" {
        return vec![component(
            roles::GRIPPER_COMMAND,
            dim,
            body_part(path, roles::GRIPPER),
        )];
    }
    if part.kind == "pose"
        && let Some(pose) = pose_components(part, &dims)
    {
        return pose;
    }
    let mut out = component(
        &format!("x/{}", part.kind.replace('/', "_")),
        dim,
        joined(path),
    );
    if let Some(labels) = labels {
        out["labels"] = json!(labels);
    }
    vec![out]
}

fn pose_components(part: &PartSpec, dims: &[usize]) -> Option<Vec<Json>> {
    let command = part.command.as_ref()?;
    let ([pos, rot], [3, rot_dim]) = (command.fields.as_slice(), dims) else {
        return None;
    };
    if pos.name != "pos" || rot.name != "rot" {
        return None;
    }
    serde_json::from_value::<ActionEncoding>(json!(rot.rotation)).ok()?;
    let (_, pos_role, rot_role) = roles::POSE_COMMANDS
        .iter()
        .find(|(mode, _, _)| *mode == command.mode)?;
    let frame = FRAMES.contains(&part.frame.as_str()).then_some(&part.frame);
    let reference = REFERENCES
        .contains(&command.reference.as_str())
        .then_some(&command.reference);
    let delta = command.mode == "delta";
    if !delta && frame.is_none() {
        return None;
    }
    let body = joined(part.path.as_str());
    Some(
        [
            (pos_role, 3, None),
            (rot_role, *rot_dim, Some(&rot.rotation)),
        ]
        .into_iter()
        .map(|(role, dim, encoding)| {
            let mut out = json!({"role": role, "dim": dim});
            for (key, value) in [
                ("encoding", encoding),
                ("frame", frame),
                ("reference", reference.filter(|_| delta)),
                ("part", body.as_ref()),
            ] {
                if let Some(value) = value {
                    out[key] = json!(value);
                }
            }
            out
        })
        .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlmesh_session::wire::ParticipantId;

    fn parts(robot_json: &str) -> Vec<PartSpec> {
        let map = crate::lockstep::session::lockstep_robot_map(robot_json).unwrap();
        rlmesh_session::spec::normalise(
            &ParticipantId::new("sim").unwrap(),
            rlmesh_session::wire::version::SPEC_VERSION,
            &map,
        )
        .unwrap()
    }

    fn contract(robot_json: &str) -> Result<RobotContract, GymError> {
        let parts = parts(robot_json);
        let observed: Vec<(&str, &PartSpec)> = parts.iter().map(|p| (p.path.as_str(), p)).collect();
        let commanded: Vec<(&str, &PartSpec)> = observed
            .iter()
            .copied()
            .filter(|(_, p)| p.command.is_some())
            .collect();
        let observation = SpaceSpec::default();
        RobotContract::new("sim", observation, &observed, &commanded)
    }

    #[test]
    fn a_body_part_is_the_path_without_its_kind_tail() {
        for (path, tail, part) in [
            ("arm", "arm", None),
            ("left/arm/arm", "arm", Some("left_arm")),
            ("servos", "arm", Some("servos")),
            ("farm", "arm", Some("farm")),
            ("left/gripper", "gripper", Some("left")),
            ("scene/cam", "scene/cam", None),
            ("tool/tcp", "", Some("tool_tcp")),
        ] {
            assert_eq!(body_part(path, tail).as_deref(), part, "{path} - {tail}");
        }
    }

    #[test]
    fn a_command_a_float_vector_cannot_carry_is_refused_by_part() {
        let err = contract(
            r#"{"led": {"kind": "switch", "command": "set", "safe": "stop"},
                "arm": {"kind": "joints", "count": 2, "command": "position", "safe": "hold"}}"#,
        )
        .unwrap_err()
        .to_string();
        for named in ["led", "switch", "set", "bool", "realtime.Controller"] {
            assert!(err.contains(named), "{named}: {err}");
        }
    }

    #[test]
    fn a_float_command_with_no_role_takes_an_escape_role_by_kind() {
        let robot = contract(
            r#"{"arm": {"kind": "joints", "names": ["a", "b"], "command": "torque",
                        "safe": "stop"},
                "dial": {"kind": "value", "command": "set", "safe": "stop"},
                "base/servo": {"kind": "acme/servo", "fields": {"v": ["float64", [3]]},
                               "command": "go", "safe": "stop"}}"#,
        )
        .unwrap();
        assert_eq!(robot.dtype, DType::F64);
        let tags = crate::lockstep::map::contract_tags(&robot.contract)
            .unwrap()
            .unwrap()
            .0;
        let roles: Vec<(Option<&str>, u32, Option<&str>)> = tags
            .action
            .components
            .iter()
            .map(|c| (c.role.as_deref(), c.dim, c.part.as_deref()))
            .collect();
        assert_eq!(
            roles,
            [
                (Some(roles::JOINT_TORQUE), 2, None),
                (Some("x/value"), 1, None),
                (Some("x/acme_servo"), 3, None),
            ]
        );
    }

    #[test]
    fn an_action_vector_splits_into_each_parts_typed_fields() {
        let robot = contract(
            r#"{"arm/tcp": {"kind": "pose", "frame": "robot_base", "child": "tool0",
                            "command": "delta", "safe": "stop"},
                "base/servo": {"kind": "acme/servo", "fields": {"v": ["float64", [2]]},
                               "command": "go", "safe": "stop"}}"#,
        )
        .unwrap();
        assert_eq!(robot.dtype, DType::F64);
        let vector: Vec<u8> = (1..=8).flat_map(|i| f64::from(i).to_le_bytes()).collect();
        let floats = |tensor: &Tensor| -> Vec<f64> {
            match tensor.dtype {
                DType::F64 => tensor
                    .data
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|b| f64::from_le_bytes(*b))
                    .collect(),
                _ => tensor
                    .data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f64::from(f32::from_le_bytes(*b)))
                    .collect(),
            }
        };
        let actions = robot.actions(&vector).unwrap();
        let [(tcp, Value::Dict(pose)), (servo, Value::Tensor(v))] = actions.as_slice() else {
            panic!("{actions:?}");
        };
        assert_eq!((tcp.as_str(), servo.as_str()), ("arm/tcp", "base/servo"));
        let pose: Vec<(&str, DType, Vec<f64>)> = pose
            .iter()
            .map(|(name, t)| (name.as_str(), t.dtype, floats(t)))
            .collect();
        assert_eq!(
            pose,
            [
                ("pos", DType::F32, vec![1.0, 2.0, 3.0]),
                ("rot", DType::F32, vec![4.0, 5.0, 6.0]),
            ]
        );
        assert_eq!((v.dtype, floats(v)), (DType::F64, vec![7.0, 8.0]));
        let tags = crate::lockstep::map::contract_tags(&robot.contract)
            .unwrap()
            .unwrap()
            .0;
        let components: Vec<_> = tags
            .action
            .components
            .iter()
            .map(|c| (c.role.as_deref(), c.dim, c.part.as_deref()))
            .collect();
        assert_eq!(
            components,
            [
                (Some("action/delta_eef_pos"), 3, None),
                (Some("action/delta_eef_rot"), 3, None),
                (Some("x/acme_servo"), 2, None),
            ]
        );
    }

    #[test]
    fn an_action_names_its_body_part_only_to_tell_two_parts_apart() {
        let parts = |robot: &str| -> Vec<Option<String>> {
            let robot = contract(robot).unwrap();
            let tags = crate::lockstep::map::contract_tags(&robot.contract)
                .unwrap()
                .unwrap()
                .0;
            tags.action
                .components
                .iter()
                .map(|c| c.part.clone())
                .collect()
        };
        let joints = r#"{"kind": "joints", "count": 2, "command": "position", "safe": "hold"}"#;
        assert_eq!(parts(&format!(r#"{{"servos": {joints}}}"#)), [None]);
        assert_eq!(
            parts(&format!(
                r#"{{"left/arm": {joints}, "right/arm": {joints}}}"#
            )),
            [Some("left".to_string()), Some("right".to_string())]
        );
    }
}
