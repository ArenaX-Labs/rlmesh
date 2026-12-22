//! A robot as the one-lane env a model runs.
//!
//! - The observation is every part, keyed by entry (its dotted path): its
//!   fields as [`part_space`] gives them, except that a
//!   part whose role reads several fields as one vector is that vector.
//! - The action is one flat float `Box`: each commanded part's command
//!   fields, in part order, bounded by the part's declared limits.
//! - The v1 tags a model's adapter matches come from each part's kind,
//!   command and path, by the table in [`part_roles`](super::part_roles).

use std::collections::BTreeMap;

use rlmesh_adapters::v1::{
    ActionEncoding, ENV_METADATA_KEY, EnvTags, FRAMES, FrameRef, ImageLayout, ImageTag, ModelSpec,
    ObsLeaf, ObsNode, Polarity, REFERENCES, StateTag, TextTag,
};
use rlmesh_session::spec::apply::{Tensor, Value, lead};
use rlmesh_session::spec::normalise::attrs;
use rlmesh_session::wire::{DType, PartSpec};
use rlmesh_spaces::{
    AutoresetMode, BoxBounds, BoxSpec, ElementwiseBounds, EnvContract, SpaceKind, SpaceSpec,
    SpaceValue, UniformBounds,
};
use serde_json::{Value as Json, json};

use crate::lockstep::error::GymError;
use crate::lockstep::meta_json;
use crate::lockstep::part_roles::{self as roles, At};
use crate::lockstep::part_space;
use crate::lockstep::view::{GymView, dotted, observation_value};

mod drives;
pub use drives::{Drives, driven};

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

/// A robot presented to a model: its contract, and where each commanded part
/// sits in the action vector.
#[derive(Clone, Debug)]
pub struct RobotContract {
    /// One env named for the robot, its observation every part by entry, its
    /// action the flat vector, its tags (when they hold) in its metadata.
    pub contract: EnvContract,
    /// The commanded parts, in vector order.
    pub commands: Vec<CommandSlice>,
    /// The vector's dtype: `float64` when any command field is, else
    /// `float32`.
    pub dtype: DType,
    /// The observation entries a role reads as one vector of several fields,
    /// and those fields in order.
    pub fused: Vec<(String, Vec<String>)>,
    /// Each role a part gives or takes, observed ones first.
    pub roles: Vec<PartRole>,
}

/// One role a part of a robot gives or takes.
#[derive(Clone, Debug)]
pub struct PartRole {
    /// The role.
    pub role: String,
    /// The name a spec picks the part by (`part=`), when several give the role or the part
    /// names a body part.
    pub name: Option<String>,
    /// Its entry in the observation, and the field it reads of several.
    pub entry: String,
    /// See [`entry`](Self::entry).
    pub field: Option<&'static str>,
    /// The part's path and kind.
    pub path: String,
    /// See [`path`](Self::path).
    pub kind: String,
    /// The command mode it takes the role in; `None` for a role it gives.
    pub mode: Option<String>,
    /// What the part states of the role's values, as its tag does (`polarity`, `unit`, `range`,
    /// `frame`, ...).
    pub states: Json,
}

impl RobotContract {
    /// The contract of `robot` as `view` (a view without a controller)
    /// presents it.
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn of(robot: &str, view: &GymView) -> Result<Self, GymError> {
        Self::new(robot, &view.observed_parts(), &view.commanded_parts())
    }

    /// The contract of `robot` for a model of `spec` (`None`: a model without one, which drives
    /// every commandable part) and reads `reads`, the entries it reads
    /// (`None`: every part), its `parts` keyed by their dotted path. Roles are named as the
    /// whole robot tells its parts apart.
    ///
    /// # Errors
    /// As [`driven`] and [`Self::new`].
    pub fn from_parts(
        robot: &str,
        parts: &[PartSpec],
        spec: Option<&ModelSpec>,
        reads: Option<&[&str]>,
    ) -> Result<Self, GymError> {
        let entries: Vec<String> = parts.iter().map(|p| dotted(p.path.as_str())).collect();
        let all: Vec<(&str, &PartSpec)> = entries.iter().map(String::as_str).zip(parts).collect();
        let commandable = commandable(&all);
        if commandable.is_empty() {
            return Self::new(robot, &all, &[]);
        }
        let commanded = driven(robot, &commandable, spec).map_err(GymError::Config)?;
        let mut observed = all.clone();
        observed.retain(|(entry, _)| reads.is_none_or(|reads| reads.contains(entry)));
        Self::build(robot, &observed, &commanded, &all)
    }

    /// The contract of `robot` whose `observed` and `commanded` parts are
    /// keyed by entry.
    ///
    /// # Errors
    /// The robot commands nothing, or a commanded part takes a command that
    /// is not `float32` or `float64` (a model's action is one float vector).
    pub fn new(
        robot: &str,
        observed: &[(&str, &PartSpec)],
        commanded: &[(&str, &PartSpec)],
    ) -> Result<Self, GymError> {
        Self::build(robot, observed, commanded, observed)
    }

    /// [`Self::new`], its roles named as `all`, the whole robot, tells its parts apart.
    fn build(
        robot: &str,
        observed: &[(&str, &PartSpec)],
        commanded: &[(&str, &PartSpec)],
        all: &[(&str, &PartSpec)],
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
                         model's action is one float vector: give the part a float command \
                         (a value part, not a switch), or give the model a spec that does not \
                         drive it",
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
                let si = |bound: f64| part_space::to_si(part, field, bound);
                let pair = |i: usize| {
                    let at = |v: &[f64]| match v.len() {
                        1 => Some(v[0]),
                        n if n == len => Some(v[i]),
                        _ => None,
                    };
                    declared
                        .and_then(|l| Some((at(&l.low)?, at(&l.high)?)))
                        .and_then(|(low, high)| Some((si(low)?, si(high)?)))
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
        let mut fused = Vec::new();
        let observation = part_space::dict_of(
            observed
                .iter()
                .map(|(entry, part)| {
                    let space = fused_row(part)
                        .and_then(|row| Some((row, part_space::concat_space(part, row.fields)?)));
                    let space = match space {
                        Some((row, space)) => {
                            let fields = row.fields.iter().map(|f| (*f).to_string()).collect();
                            fused.push(((*entry).to_string(), fields));
                            space
                        }
                        None => part_space::observed_space(part),
                    };
                    ((*entry).to_string(), space)
                })
                .collect(),
        );
        let (tags, roles) = tags_among(observed, commanded, all, &bounds);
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
            fused,
            roles,
        })
    }

    /// The parts' values by entry as a value of the contract's observation
    /// space.
    ///
    /// # Errors
    /// A value is not of its part's fields.
    pub fn observation(&self, values: Vec<(String, Value)>) -> Result<SpaceValue, GymError> {
        let values = values
            .into_iter()
            .map(|(entry, value)| {
                let fields = self
                    .fused
                    .iter()
                    .find_map(|(fused, fields)| (*fused == entry).then_some(fields));
                let value =
                    match (fields, value) {
                        (Some(fields), Value::Dict(mut by_field)) => {
                            let mut joined: Option<Tensor> = None;
                            for name in fields {
                                let at = by_field.iter().position(|(n, _)| n == name).ok_or_else(
                                    || GymError::Value(format!("{entry}: no field {name}")),
                                )?;
                                let (_, tensor) = by_field.swap_remove(at);
                                joined = Some(match joined {
                                    None => tensor,
                                    Some(mut head) => {
                                        let len = head.shape.first().copied().unwrap_or(0)
                                            + tensor.shape.first().copied().unwrap_or(0);
                                        head.data.extend_from_slice(&tensor.data);
                                        head.shape = vec![len];
                                        head
                                    }
                                });
                            }
                            joined
                                .map(Value::Tensor)
                                .ok_or_else(|| GymError::Value(format!("{entry}: no fields")))?
                        }
                        (_, value) => value,
                    };
                Ok((entry, value))
            })
            .collect::<Result<Vec<_>, GymError>>()?;
        observation_value(values)
    }

    /// A chunk of action vectors as each commanded part takes them, in the parts' order: one array
    /// per command field, with a leading chunk axis.
    ///
    /// # Errors
    /// A vector is not the action space's length.
    pub fn chunk(&self, vectors: &[Vec<f64>]) -> Result<Vec<Value>, GymError> {
        let fields = self.commands.iter().flat_map(|c| &c.fields);
        let total: usize = fields.map(|f| f.len).sum();
        if let Some(short) = vectors.iter().find(|v| v.len() != total) {
            return Err(GymError::Value(format!(
                "an action of {} values, and the parts it drives take {total}",
                short.len()
            )));
        }
        let field = |field: &CommandField| {
            let values = vectors
                .iter()
                .flat_map(|v| &v[field.offset..field.offset + field.len]);
            let shape = lead(vectors.len() as u32, &field.shape);
            let values: Vec<f64> = values.copied().collect();
            (
                field.name.clone(),
                Tensor::from_f64(field.dtype, shape, &values),
            )
        };
        let parts = self.commands.iter();
        Ok(parts
            .map(|part| Value::Dict(part.fields.iter().map(field).collect()))
            .collect())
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

/// Whether a row at `at` fits a part at `path`, and if so the body part it
/// names.
fn fits(at: At, path: &str) -> Option<Option<String>> {
    match at {
        At::Any(tail) => Some(body_part(path, tail)),
        At::Tail(tail) => strip_tail(path, tail).map(joined),
        At::Exact(exact) => (path == exact).then_some(None),
    }
}

/// A part's path without [`PRIVILEGED`](roles::PRIVILEGED), and whether it
/// was under it.
fn unprivileged(path: &str) -> (&str, bool) {
    match path
        .strip_prefix(roles::PRIVILEGED)
        .and_then(|r| r.strip_prefix('/'))
    {
        Some(rest) => (rest, true),
        None => (path, false),
    }
}

fn elements(part: &PartSpec, field: &str) -> Option<u32> {
    let field = part.fields.iter().find(|f| f.name == field)?;
    u32::try_from(field.elements()?).ok()
}

/// The rows of [`OBSERVED`](roles::OBSERVED) that apply to `part`, each with
/// the body part it names.
pub fn observed_rows(part: &PartSpec) -> Vec<(&'static roles::Observed, Option<String>)> {
    let (rest, privileged) = unprivileged(part.path.as_str());
    let fitting: Vec<(&'static roles::Observed, Option<String>)> = roles::OBSERVED
        .iter()
        .filter(|row| row.kind == part.kind && (!privileged || row.leaf == roles::Leaf::State))
        .filter_map(|row| Some((row, fits(row.at, rest)?)))
        .collect();
    let specific = fitting.iter().any(|(row, _)| !matches!(row.at, At::Any(_)));
    fitting
        .into_iter()
        .filter(|(row, _)| specific != matches!(row.at, At::Any(_)))
        .filter(|(row, _)| {
            let width: Option<u32> = row.fields.iter().map(|f| elements(part, f)).sum();
            width.is_some()
                && row.width.is_none_or(|w| width == Some(w))
                && row
                    .unless
                    .is_none_or(|f| !part.fields.iter().any(|g| g.name == f))
                && (row.fields.len() == 1
                    || part
                        .fields
                        .iter()
                        .map(|f| f.name.as_str())
                        .eq(row.fields.iter().copied()))
        })
        .collect()
}

fn fused_row(part: &PartSpec) -> Option<&'static roles::Observed> {
    observed_rows(part)
        .into_iter()
        .map(|(row, _)| row)
        .find(|row| row.fields.len() > 1)
}

/// One leaf a part gives, before its `part` is settled.
struct Given<'p> {
    entry: &'p str,
    field: Option<&'static str>,
    row: &'static roles::Observed,
    body: Option<String>,
    part: &'p PartSpec,
    privileged: bool,
}

/// The `part` each of `given` names, in order: when it alone gives its role,
/// its body part if `alone` says so, else none; among several that give one
/// role, their body parts when they all differ, else their paths.
fn settle<T>(
    given: &[T],
    alone: bool,
    group: impl Fn(&T) -> (String, bool),
    entry: impl Fn(&T) -> &str,
    body: impl Fn(&T) -> Option<String>,
    path: impl Fn(&T) -> String,
) -> Vec<Option<String>> {
    given
        .iter()
        .map(|this| {
            let key = group(this);
            let peers: Vec<&T> = given.iter().filter(|g| group(g) == key).collect();
            let mut entries: Vec<&str> = peers.iter().map(|g| entry(g)).collect();
            entries.dedup();
            if entries.len() < 2 {
                return body(this).filter(|_| alone);
            }
            let bodies: Option<Vec<String>> = peers.iter().map(|g| body(g)).collect();
            let distinct = bodies.is_some_and(|mut bodies| {
                let n = bodies.len();
                bodies.sort();
                bodies.dedup();
                bodies.len() == n
            });
            if distinct {
                body(this)
            } else {
                Some(path(this))
            }
        })
        .collect()
}

/// The v1 tags of a robot whose `observed` and `commanded` parts are keyed
/// by entry, `bounds` holding each action element's limits, by the rows of
/// [`part_roles`](super::part_roles): `None` when they do not hold together.
/// An action role only one part takes names no part, so a model that names
/// none drives it; an observation keeps its body part, which a model that
/// names none still binds.
pub fn robot_tags(
    observed: &[(&str, &PartSpec)],
    commanded: &[(&str, &PartSpec)],
    bounds: &[(f64, f64)],
) -> Option<EnvTags> {
    tags_among(observed, commanded, observed, bounds).0
}

fn commandable<'e, 'p>(parts: &[(&'e str, &'p PartSpec)]) -> Vec<(&'e str, &'p PartSpec)> {
    let mut parts = parts.to_vec();
    parts.retain(|(_, part)| part.command.is_some());
    parts
}

fn tags_among(
    observed: &[(&str, &PartSpec)],
    commanded: &[(&str, &PartSpec)],
    all: &[(&str, &PartSpec)],
    bounds: &[(f64, f64)],
) -> (Option<EnvTags>, Vec<PartRole>) {
    let mut given = Vec::new();
    for (entry, part) in all {
        let privileged = unprivileged(part.path.as_str()).1;
        let rows = observed_rows(part);
        for (row, body) in rows {
            let field = match (row.fields, part.fields.len()) {
                ([field], n) if n > 1 => Some(*field),
                _ => None,
            };
            given.push(Given {
                entry,
                field,
                row,
                body,
                part,
                privileged,
            });
        }
    }
    let parts = settle(
        &given,
        true,
        |g| (g.row.role.to_string(), g.privileged),
        |g| g.entry,
        |g| g.body.clone(),
        |g| g.part.path.to_string(),
    );
    let mut roles = Vec::new();
    let mut observation: BTreeMap<String, ObsNode> = BTreeMap::new();
    let reads = |g: &Given<'_>| observed.iter().any(|(_, p)| p.path == g.part.path);
    for (g, part) in given.iter().zip(parts).filter(|(g, _)| reads(g)) {
        let Some(leaf) = observed_leaf(g, part.clone()) else {
            continue;
        };
        roles.push(PartRole {
            role: g.row.role.to_string(),
            name: part,
            entry: g.entry.to_string(),
            field: g.field,
            path: g.part.path.to_string(),
            kind: g.part.kind.clone(),
            mode: None,
            states: serde_json::to_value(&leaf).unwrap_or_default(),
        });
        match g.field {
            None => {
                observation.insert(g.entry.to_string(), ObsNode::Leaf(leaf));
            }
            Some(field) => {
                let node = observation
                    .entry(g.entry.to_string())
                    .or_insert_with(|| ObsNode::Dict(BTreeMap::new()));
                if let ObsNode::Dict(fields) = node {
                    fields.insert(field.to_string(), ObsNode::Leaf(leaf));
                }
            }
        }
    }
    let drives = |part: &PartSpec| commanded.iter().any(|(_, p)| p.path == part.path);
    let mut offset = 0;
    let components: Vec<Json> = drives::named(&commandable(all), false)
        .into_iter()
        .filter(|(part, _, _)| drives(part))
        .map(|(part, mut component, name)| {
            let dim = component.json["dim"].as_u64().unwrap_or(0) as usize;
            let limits = uniform(bounds.get(offset..offset + dim).unwrap_or_default());
            if let Some(range) = limits.filter(|_| component.json.get("range").is_none()) {
                component.json["range"] = json!([range.0, range.1]);
            }
            offset += dim;
            if let Some(name) = &name {
                component.json["part"] = json!(name);
            }
            component.json["drops_nonfinite"] = json!(true);
            roles.push(PartRole {
                role: component.role().to_string(),
                name,
                entry: dotted(part.path.as_str()),
                field: None,
                path: part.path.to_string(),
                kind: part.kind.clone(),
                mode: part.command.as_ref().map(|c| c.mode.clone()),
                states: component.json.clone(),
            });
            component.json
        })
        .collect();
    let tags = serde_json::to_value(ObsNode::Dict(observation))
        .map_err(|err| err.to_string())
        .and_then(|observation| {
            let action = json!({"components": components});
            let tags = json!({"observation": observation, "action": action});
            rlmesh_adapters::v1::parse_value(tags)
        });
    match tags {
        Ok(tags) => (Some(tags), roles),
        Err(err) => {
            tracing::warn!(%err, "the robot's parts give no consistent tags; it publishes none");
            (None, Vec::new())
        }
    }
}

fn uniform(bounds: &[(f64, f64)]) -> Option<(f64, f64)> {
    let first = *bounds.first()?;
    (first.0.is_finite() && first.1.is_finite() && bounds.iter().all(|b| *b == first))
        .then_some(first)
}

fn observed_leaf(given: &Given<'_>, part: Option<String>) -> Option<ObsLeaf> {
    let Given {
        row,
        part: spec,
        privileged,
        ..
    } = given;
    Some(match row.leaf {
        roles::Leaf::Image => ObsLeaf::Image(ImageTag {
            role: row.role.to_string(),
            layout: ImageLayout::Hwc,
            upside_down: spec.attrs.get(attrs::MOUNT).map(String::as_str) == Some("upside_down"),
            part,
            unknown: BTreeMap::new(),
        }),
        roles::Leaf::Text => ObsLeaf::Text(TextTag {
            role: row.role.to_string(),
            unknown: BTreeMap::new(),
        }),
        roles::Leaf::State => {
            let encoding = match row.rotation {
                roles::Rotation::None => None,
                roles::Rotation::Field => {
                    let field = spec.fields.iter().find(|f| f.name == row.fields[0])?;
                    Some(serde_json::from_value(json!(field.rotation)).ok()?)
                }
                roles::Rotation::Named(name) => Some(serde_json::from_value(json!(name)).ok()?),
            };
            let frame = (row.framed && FRAMES.contains(&spec.frame.as_str()))
                .then(|| FrameRef::from(spec.frame.as_str()));
            let labels = (row.labels && !spec.names.is_empty()).then(|| spec.names.clone());
            let gripper = spec.kind == "gripper";
            let declared = part_space::ranges(spec).get(row.fields[0]).copied();
            ObsLeaf::State(StateTag {
                role: row.role.to_string(),
                encoding,
                range: gripper.then_some(GRIPPER_RANGE).or(declared),
                frame,
                provenance: privileged.then(|| FrameRef::from(roles::PRIVILEGED_PROVENANCE)),
                part,
                labels,
                polarity: gripper.then_some(Polarity::Open),
                unknown: BTreeMap::new(),
            })
        }
    })
}

/// A `gripper` part's values: 0 closed to 1 open.
const GRIPPER_RANGE: (f64, f64) = (0.0, 1.0);

/// One action component a commanded part gives, before its `part` is
/// settled.
struct Component {
    json: Json,
    body: Option<String>,
    path: String,
}

impl Component {
    fn role(&self) -> &str {
        self.json["role"].as_str().unwrap_or_default()
    }
}

fn action_components(part: &PartSpec) -> Vec<Component> {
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
    let component = |json: Json, body: Option<String>| Component {
        json,
        body,
        path: path.to_string(),
    };
    let row = roles::COMMANDED
        .iter()
        .filter(|row| row.kind == part.kind && row.mode == command.mode)
        .find_map(|row| Some((row, fits(row.at, path)?)));
    match row {
        Some((row, body)) if row.kind == "pose" => {
            if let Some(pose) = pose_components(part, &dims, row) {
                return pose
                    .into_iter()
                    .map(|json| component(json, body.clone()))
                    .collect();
            }
        }
        Some((row, body)) => {
            let mut out = json!({"role": row.roles[0], "dim": dim});
            if let (true, Some(labels)) = (row.kind == "joints", labels) {
                out["labels"] = json!(labels);
            }
            if row.kind == "gripper" {
                out["polarity"] = json!(Polarity::Open);
                out["range"] = json!([GRIPPER_RANGE.0, GRIPPER_RANGE.1]);
            }
            return vec![component(out, body)];
        }
        None => {}
    }
    let mut out = json!({"role": format!("x/{}", part.kind.replace('/', "_")), "dim": dim});
    if let Some(labels) = labels {
        out["labels"] = json!(labels);
    }
    vec![component(out, joined(path))]
}

fn pose_components(part: &PartSpec, dims: &[usize], row: &roles::Commanded) -> Option<Vec<Json>> {
    let command = part.command.as_ref()?;
    let ([pos, rot], [3, rot_dim], [pos_role, rot_role]) =
        (command.fields.as_slice(), dims, row.roles)
    else {
        return None;
    };
    if pos.name != "pos" || rot.name != "rot" {
        return None;
    }
    serde_json::from_value::<ActionEncoding>(json!(rot.rotation)).ok()?;
    let frame = FRAMES.contains(&part.frame.as_str()).then_some(&part.frame);
    let reference = REFERENCES
        .contains(&command.reference.as_str())
        .then_some(&command.reference);
    let delta = command.mode == "delta";
    if !delta && frame.is_none() {
        return None;
    }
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
            ] {
                if let Some(value) = value {
                    out[key] = json!(value);
                }
            }
            if delta {
                out["unit"] = json!(1.0);
            }
            out
        })
        .collect(),
    )
}

#[cfg(test)]
mod tests;
