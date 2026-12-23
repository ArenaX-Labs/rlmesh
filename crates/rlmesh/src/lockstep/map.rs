//! A Gym env as a robot: its spaces and v1 tags become a robot map,
//! and its observation and action leaves become part slabs.
//!
//! Every observation leaf lands in exactly one part, so the v1 bytes of an observation are
//! recoverable bit for bit from the parts. A tagged leaf whose role has no core kind, or whose
//! leaf does not fit the kind's layout, keeps the custom kind of its space at its key path,
//! with the tag in `env_tags`. Each part carries its original keys (`gym_key`) and tag
//! (`env_tags`) in `attrs`; the robot's first part carries the whole contract and handshake
//! (`gym_env`), from which the driver rebuilds the spaces and this same map.

use std::collections::BTreeMap;

use bytes::Bytes;
use rlmesh_adapters::v1::{EnvTags, ObsLeaf, ObsNode, read_peer_tags};
use rlmesh_session::wire::codec::MAX_DESCRIPTION_BYTES;
use rlmesh_session::wire::{ChannelId, DType, Layout, PartLimits, PartSpec, ParticipantId};
use rlmesh_spaces::{AutoresetMode, EnvContract, SpaceKind, SpaceSpec};
use serde_json::{Value, json};

use crate::editions::DriverDefaults;
use crate::lockstep::error::GymError;
use crate::lockstep::escape::{self, KeySeg};
use crate::lockstep::meta_json;
use crate::lockstep::part_roles as roles;
use crate::lockstep::space_json;

/// What a driver needs to drive a Gym env it cannot handshake with: the
/// contract and the handshake answers, carried in `gym_env` as plain JSON
/// (spaces in their describe form with a Box's bounds by value, metadata as tagged meta JSON).
#[derive(Clone, Debug, PartialEq)]
pub struct GymEnvInfo {
    /// The v1 env contract (spaces, metadata and tags, `num_envs`,
    /// autoreset).
    pub contract: EnvContract,
    /// The workflow edition the env declares.
    pub workflow_edition: String,
    /// Its handshake capabilities (`subset_step`).
    pub capabilities: Vec<String>,
    /// The edition values it publishes for its driver to apply; `None` from an
    /// env built before they were published.
    pub driver_defaults: Option<DriverDefaults>,
}

/// The most bytes one lane's observation and action take together: what one message carries.
const MAX_LANE_BYTES: usize = 1 << 30;
/// The most bytes of the keys that lead to one array: every part repeats its own.
const MAX_KEY_BYTES: usize = 4096;
/// The most levels one metadata value nests: `serde_json` opens 127 containers, and three hold it.
const MAX_METADATA_LEVELS: usize = 124;
/// The most lanes a served env has.
const MAX_LANES: u32 = 1 << 20;

/// The handshake capability of an env whose lanes step and reset
/// individually (v1's `subset_step`).
pub const SUBSET_STEP: &str = "subset_step";

impl GymEnvInfo {
    /// Whether lanes step and reset individually (`subset_step`).
    pub fn subset_step(&self) -> bool {
        self.capabilities.iter().any(|c| c == SUBSET_STEP)
    }

    /// The ticks the env plays per chunk, as it declares under
    /// [`ENV_CHUNK_KEY`](crate::ENV_CHUNK_KEY): 1 when it declares none. Read the way
    /// `Model.run` reads it, for a custom driver's
    /// [`ChunkSchedule`](crate::binding::runtime::ChunkSchedule).
    ///
    /// # Errors
    /// [`GymError::Config`] for a declaration that is not a whole number of actions from 1 to
    /// [`MAX_REPLAN_EVERY`](crate::binding::runtime::MAX_REPLAN_EVERY).
    pub fn env_chunk(&self) -> Result<u32, GymError> {
        crate::clock::declared_env_chunk(&self.contract).map_err(GymError::Config)
    }

    /// The env's tick rate in steps per second, as it declares under
    /// [`ENV_TICK_HZ_KEY`](crate::ENV_TICK_HZ_KEY) or describes on the pair: `None` when it
    /// declares none. Read the way `Model.run` reads it.
    ///
    /// # Errors
    /// [`GymError::Config`] for a declaration that is not a positive number.
    pub fn tick_hz(&self) -> Result<Option<f64>, GymError> {
        crate::clock::declared_tick_hz(&self.contract).map_err(GymError::Config)
    }

    fn to_json(&self) -> Value {
        let mut info = json!({
            "contract": contract_to_json(&self.contract),
            "workflow_edition": self.workflow_edition,
            "capabilities": self.capabilities,
        });
        if let (Some(defaults), Some(object)) = (
            self.driver_defaults
                .as_ref()
                .and_then(DriverDefaults::to_json),
            info.as_object_mut(),
        ) {
            object.insert("driver_defaults".into(), defaults);
        }
        info
    }

    /// What its driver assumes: what it published, else [`DriverDefaults::unpublished`].
    pub fn driver_defaults(&self) -> DriverDefaults {
        self.driver_defaults
            .clone()
            .unwrap_or_else(DriverDefaults::unpublished)
    }

    /// Parses a `gym_env` attribute: JSON text in a JSON string, as an attribute's own numbers
    /// are rounded to doubles and `1.0` there is `1`.
    pub fn from_attr(text: &str) -> Result<Self, GymError> {
        let bad = |why: String| GymError::Map(format!("gym_env: {why}"));
        let value: Value = serde_json::from_str::<String>(text)
            .and_then(|text| serde_json::from_str(&text))
            .map_err(|e| bad(e.to_string()))?;
        let field = |v: &'_ Value, name: &str| -> Result<Value, GymError> {
            v.get(name)
                .cloned()
                .ok_or_else(|| bad(format!("no {name}")))
        };
        let text = |v: &Value, name: &str| -> Result<String, GymError> {
            field(v, name)?
                .as_str()
                .map(str::to_string)
                .ok_or_else(|| bad(format!("{name} is not a string")))
        };
        let strings = |v: Value| -> Result<Vec<String>, GymError> {
            serde_json::from_value(v).map_err(|e| bad(e.to_string()))
        };
        Ok(Self {
            contract: contract_from_json(&field(&value, "contract")?)?,
            workflow_edition: text(&value, "workflow_edition")?,
            capabilities: strings(field(&value, "capabilities")?)?,
            driver_defaults: value
                .get("driver_defaults")
                .map(DriverDefaults::from_json)
                .transpose()
                .map_err(bad)?,
        })
    }
}

/// An env contract as JSON: spaces, metadata and tags, `num_envs`,
/// autoreset.
pub fn contract_to_json(c: &EnvContract) -> Value {
    let space = |spec: &Option<SpaceSpec>| {
        spec.as_ref()
            .map(space_json::to_json)
            .unwrap_or(Value::Null)
    };
    json!({
        "id": c.id,
        "render_mode": c.render_mode,
        "num_envs": c.num_envs,
        "autoreset_mode": c.autoreset_mode as i32,
        "observation_space": space(&c.observation_space),
        "action_space": space(&c.action_space),
        "metadata": c.metadata.as_ref().map(meta_json::map_value),
    })
}

/// The inverse of [`contract_to_json`]. A peer's spaces are held to the
/// builders' invariants, as a v1 handshake holds them.
pub fn contract_from_json(c: &Value) -> Result<EnvContract, GymError> {
    let bad = |why: String| GymError::Map(format!("env contract: {why}"));
    let spaces = space_json::read_spaces(c).map_err(bad)?;
    for space in spaces.iter().flatten() {
        rlmesh_spaces::validate_space(space).map_err(|e| bad(e.to_string()))?;
    }
    let [observation_space, action_space] = spaces;
    let field = |name: &str| -> Result<Value, GymError> {
        c.get(name)
            .cloned()
            .ok_or_else(|| bad(format!("no {name}")))
    };
    let number = |name: &str| field(name)?.as_i64().ok_or_else(|| bad(name.into()));
    Ok(EnvContract {
        id: field("id")?
            .as_str()
            .map(str::to_string)
            .ok_or_else(|| bad("id is not a string".into()))?,
        render_mode: field("render_mode")?
            .as_str()
            .map(str::to_string)
            .ok_or_else(|| bad("render_mode is not a string".into()))?,
        num_envs: u32::try_from(number("num_envs")?).map_err(|e| bad(e.to_string()))?,
        autoreset_mode: i32::try_from(number("autoreset_mode")?)
            .ok()
            .and_then(|mode| AutoresetMode::try_from(mode).ok())
            .ok_or_else(|| bad("autoreset_mode".into()))?,
        observation_space,
        action_space,
        metadata: match field("metadata")? {
            Value::Null => None,
            v => Some(meta_json::map_from_value(v).map_err(bad)?),
        },
    })
}

fn check_metadata(metadata: &Value) -> Result<(), GymError> {
    fn levels(value: &Value) -> usize {
        match value {
            Value::Array(items) => 1 + items.iter().map(levels).max().unwrap_or(0),
            Value::Object(object) => 1 + object.values().map(levels).max().unwrap_or(0),
            _ => 0,
        }
    }
    for (key, value) in metadata.as_object().into_iter().flatten() {
        let levels = levels(value);
        if levels > MAX_METADATA_LEVELS {
            return Err(bad(format!(
                "the env's metadata {key:?} nests {levels} levels deep (at most \
                 {MAX_METADATA_LEVELS})"
            )));
        }
    }
    Ok(())
}

/// One fundamental leaf of a Gym space.
#[derive(Clone, Debug)]
pub struct Leaf {
    /// Its keys from the root.
    pub keys: Vec<KeySeg>,
    /// Its space, a Box without its bounds.
    pub spec: SpaceSpec,
    /// Bytes per lane (`None`: text, variable).
    pub lane_bytes: Option<usize>,
}

/// Where a part field's bytes come from: a byte range of one leaf's lane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldSource {
    /// The leaf.
    pub leaf: usize,
    /// Byte offset in the leaf's lane.
    pub offset: usize,
    /// Byte length.
    pub len: usize,
}

/// One part of a Gym robot.
#[derive(Clone, Debug)]
pub struct PartMap {
    /// The part as normalised (channel 0 until a host assigns one).
    pub spec: PartSpec,
    /// Its packed layout.
    pub layout: Layout,
    /// One source per field, in payload order.
    pub sources: Vec<FieldSource>,
    /// The slab is the leaf's own bytes (one whole leaf, 8-aligned lanes),
    /// so it is not copied either way.
    pub zero_copy: bool,
}

/// The observation or the action side of a Gym robot.
#[derive(Clone, Debug, Default)]
pub struct Side {
    /// The space's leaves, in canonical (pre-) order.
    pub leaves: Vec<Leaf>,
    /// Its parts, in declaration order.
    pub parts: Vec<PartMap>,
}

/// A Gym env as a robot.
#[derive(Clone, Debug)]
pub struct GymMap {
    /// The authored robot map, JSON in declaration order.
    pub robot_json: String,
    /// Observation leaves and parts.
    pub observation: Side,
    /// Action leaves and parts.
    pub action: Side,
    /// The contract and handshake.
    pub info: GymEnvInfo,
}

type DeclKeys = Vec<(&'static str, String)>;

struct Draft {
    path: String,
    keys: DeclKeys,
    fields: Vec<(String, FieldSource)>,
    leaves: Vec<usize>,
    origin: String,
    tags: Vec<Value>,
    joints: Option<(usize, DType)>,
}

fn bad(message: impl Into<String>) -> GymError {
    GymError::Map(message.into())
}

fn json_text(value: &Value) -> String {
    value.to_string()
}

fn wire_dtype(dtype: rlmesh_spaces::DType) -> Result<DType, GymError> {
    DType::from_code(dtype as u32).ok_or_else(|| bad(format!("dtype {dtype:?} has no v2 code")))
}

fn shape_u32(shape: &[i64]) -> Result<Vec<u32>, GymError> {
    shape
        .iter()
        .map(|d| u32::try_from(*d).map_err(|_| bad(format!("shape {shape:?}"))))
        .collect()
}

fn lane_bytes(spec: &SpaceSpec) -> Result<Option<usize>, GymError> {
    let numel = |shape: &[i64]| -> Result<usize, GymError> {
        shape.iter().try_fold(1_usize, |n, d| {
            usize::try_from(*d)
                .ok()
                .and_then(|d| n.checked_mul(d))
                .ok_or_else(|| bad(format!("shape {shape:?}")))
        })
    };
    let size = rlmesh_spaces::dtype_size(spec.dtype);
    Ok(Some(match &spec.spec {
        Some(SpaceKind::Box(_)) => numel(&spec.shape)? * size,
        Some(SpaceKind::Discrete(_)) => size,
        Some(SpaceKind::MultiBinary(_)) => numel(&spec.shape)?,
        Some(SpaceKind::MultiDiscrete(m)) => m.nvec.len() * size,
        Some(SpaceKind::Text(_)) => return Ok(None),
        other => return Err(bad(format!("no leaf layout for {other:?}"))),
    }))
}

fn walk(spec: &SpaceSpec, keys: &mut Vec<KeySeg>, out: &mut Vec<Leaf>) -> Result<(), GymError> {
    match &spec.spec {
        Some(SpaceKind::Dict(d)) => {
            for (key, child) in d.keys.iter().zip(&d.spaces) {
                keys.push(KeySeg::Key(key.clone()));
                walk(child, keys, out)?;
                keys.pop();
            }
        }
        Some(SpaceKind::Tuple(t)) => {
            for (i, child) in t.spaces.iter().enumerate() {
                keys.push(KeySeg::Item(i));
                walk(child, keys, out)?;
                keys.pop();
            }
        }
        _ => {
            let key_bytes: usize = keys.iter().map(KeySeg::len).sum();
            if key_bytes > MAX_KEY_BYTES || out.len() == PartLimits::ENV.parts {
                return Err(bad(format!(
                    "the env has more than {} arrays in one space, or one under keys of more \
                     than {MAX_KEY_BYTES} bytes",
                    PartLimits::ENV.parts
                )));
            }
            out.push(Leaf {
                keys: keys.clone(),
                spec: space_json::bare(spec),
                lane_bytes: lane_bytes(spec)?,
            });
        }
    }
    Ok(())
}

/// The leaves of a space in canonical order.
pub fn leaves(spec: &SpaceSpec) -> Result<Vec<Leaf>, GymError> {
    let mut out = Vec::new();
    walk(spec, &mut Vec::new(), &mut out)?;
    Ok(out)
}

fn tag_at<'t>(node: &'t ObsNode, keys: &[KeySeg]) -> Option<&'t ObsLeaf> {
    match (node, keys.split_first()) {
        (ObsNode::Leaf(leaf), None) => Some(leaf),
        (ObsNode::Dict(map), Some((KeySeg::Key(k), rest))) => tag_at(map.get(k)?, rest),
        (ObsNode::Tuple(items), Some((KeySeg::Item(i), rest))) => tag_at(items.get(*i)?, rest),
        _ => None,
    }
}

/// The v1 tags a contract publishes, and each key of them this build does not know and skipped;
/// `None` when it is untagged.
///
/// # Errors
/// [`GymError::Map`] for a value it cannot read, naming the tag.
pub fn contract_tags(contract: &EnvContract) -> Result<Option<(EnvTags, Vec<String>)>, GymError> {
    let published = contract
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.get(rlmesh_adapters::v1::ENV_METADATA_KEY));
    let Some(value) = published else {
        return Ok(None);
    };
    let tags = read_peer_tags(native_json(value), contract.observation_space.as_ref());
    tags.map(Some).map_err(|why| {
        bad(format!(
            "the tags of env {:?} hold a value this rlmesh ({}) cannot read: {why}. A newer rlmesh \
             may know it: upgrade this side",
            contract.id,
            env!("CARGO_PKG_VERSION")
        ))
    })
}

fn native_json(value: &rlmesh_spaces::MetaValue) -> Value {
    use rlmesh_spaces::MetaValue as M;
    match value {
        M::Null => Value::Null,
        M::Bool(b) => Value::Bool(*b),
        M::Int(i) => json!(i),
        M::Float(x) => json!(x),
        M::String(s) => Value::String(s.clone()),
        M::Bytes(b) => json!(b),
        M::List(items) => Value::Array(items.iter().map(native_json).collect()),
        M::Map(map) => Value::Object(
            map.iter()
                .map(|(k, v)| (k.clone(), native_json(v)))
                .collect(),
        ),
        array @ (M::Tensor(_) | M::Array { .. }) => native_json(&array.lowered()),
    }
}

fn part_prefix(part: Option<&str>) -> String {
    match part {
        Some(part) if !part.is_empty() => {
            let segs: Vec<String> = part
                .split('_')
                .filter(|s| !s.is_empty())
                .map(|s| escape::segment(&KeySeg::Key(s.into())))
                .collect();
            format!("{}/", segs.join("/"))
        }
        _ => String::new(),
    }
}

fn custom_kind(leaf: &Leaf, hz: f64) -> Result<(String, DeclKeys), GymError> {
    let dtype = wire_dtype(leaf.spec.dtype)?;
    let (kind, dtype, shape) = match &leaf.spec.spec {
        Some(SpaceKind::Box(_)) => ("gym/box", dtype, shape_u32(&leaf.spec.shape)?),
        Some(SpaceKind::Discrete(_)) => ("gym/discrete", dtype, Vec::new()),
        Some(SpaceKind::MultiDiscrete(m)) => (
            "gym/multi_discrete",
            dtype,
            if leaf.spec.shape.is_empty() {
                vec![u32::try_from(m.nvec.len()).map_err(|_| bad("nvec"))?]
            } else {
                shape_u32(&leaf.spec.shape)?
            },
        ),
        Some(SpaceKind::MultiBinary(_)) => {
            ("gym/multi_binary", DType::I8, shape_u32(&leaf.spec.shape)?)
        }
        Some(SpaceKind::Text(_)) => {
            return Ok(("text".into(), vec![("kind", json_text(&json!("text")))]));
        }
        other => return Err(bad(format!("no kind for {other:?}"))),
    };
    let fields = format!(
        "{{\"value\":[{:?},{}]}}",
        dtype.name(),
        json_text(&json!(shape))
    );
    Ok((
        kind.into(),
        vec![
            ("kind", json_text(&json!(kind))),
            ("hz", json_text(&json!(hz))),
            ("fields", fields),
        ],
    ))
}

impl GymMap {
    /// The robot map of a Gym env with `info`'s contract, at a notional
    /// rate of `hz` (lockstep never paces).
    pub fn new(info: GymEnvInfo, hz: f64) -> Result<Self, GymError> {
        if info.contract.num_envs > MAX_LANES {
            return Err(bad(format!(
                "the env has {} lanes (at most {MAX_LANES})",
                info.contract.num_envs
            )));
        }
        let obs_space = info
            .contract
            .observation_space
            .as_ref()
            .ok_or_else(|| bad("the env has no observation space"))?;
        let act_space = info
            .contract
            .action_space
            .as_ref()
            .ok_or_else(|| bad("the env has no action space"))?;
        let obs_leaves = leaves(obs_space)?;
        let act_leaves = leaves(act_space)?;
        let tags = contract_tags(&info.contract)?.map(|(tags, _)| tags);

        let mut drafts: Vec<Draft> = Vec::new();
        let mut by_path: BTreeMap<String, usize> = BTreeMap::new();
        for (i, leaf) in obs_leaves.iter().enumerate() {
            let tag = tags
                .as_ref()
                .and_then(|t| tag_at(&t.observation, &leaf.keys));
            if let Some(tag) = tag
                && Self::core_part(&mut drafts, &mut by_path, i, leaf, tag, hz)?
            {
                continue;
            }
            let path = if leaf.keys.is_empty() {
                "obs".to_string()
            } else {
                escape::path(&[], &leaf.keys)
            };
            let (kind, keys) = custom_kind(leaf, hz)?;
            let field = if kind == "text" { "text" } else { "value" };
            Self::push(
                &mut drafts,
                &mut by_path,
                Draft {
                    path,
                    keys,
                    fields: vec![(
                        field.into(),
                        FieldSource {
                            leaf: i,
                            offset: 0,
                            len: leaf.lane_bytes.unwrap_or(0),
                        },
                    )],
                    leaves: vec![i],
                    origin: escape::key_text(&leaf.keys),
                    tags: tag
                        .map(|t| serde_json::to_value(t).unwrap_or(Value::Null))
                        .into_iter()
                        .collect(),
                    joints: None,
                },
            )?;
        }
        let obs_count = drafts.len();
        for (i, leaf) in act_leaves.iter().enumerate() {
            let path = escape::path(&["action"], &leaf.keys);
            let (kind, mut keys) = custom_kind(leaf, hz)?;
            if kind == "text" {
                keys = vec![
                    ("kind", json_text(&json!("gym/text"))),
                    ("hz", json_text(&json!(hz))),
                    ("fields", "{\"value\":[\"utf8\",[]]}".to_string()),
                ];
            }
            keys.push(("command", json_text(&json!("value"))));
            keys.push(("safe", json_text(&json!("stop"))));
            Self::push(
                &mut drafts,
                &mut by_path,
                Draft {
                    path,
                    keys,
                    fields: vec![(
                        "value".into(),
                        FieldSource {
                            leaf: i,
                            offset: 0,
                            len: leaf.lane_bytes.unwrap_or(0),
                        },
                    )],
                    leaves: vec![i],
                    origin: escape::key_text(&leaf.keys),
                    tags: Vec::new(),
                    joints: None,
                },
            )?;
        }

        let published = info.to_json();
        space_json::check(&published["contract"]).map_err(bad)?;
        check_metadata(&published["contract"]["metadata"])?;
        let published = crate::adapters::sorted(published);
        let mut entries = Vec::with_capacity(drafts.len());
        for (n, draft) in drafts.iter().enumerate() {
            let side_leaves = if n < obs_count {
                &obs_leaves
            } else {
                &act_leaves
            };
            let mut keys = draft.keys.clone();
            let key_lists: Vec<&Vec<KeySeg>> =
                draft.leaves.iter().map(|l| &side_leaves[*l].keys).collect();
            keys.push(("gym_key", json_text(&json!(key_lists))));
            if !draft.tags.is_empty() {
                keys.push(("env_tags", json_text(&json!(draft.tags))));
            }
            if n == 0 {
                keys.push(("gym_env", json_text(&json!(json_text(&published)))));
            }
            let body: Vec<String> = keys
                .iter()
                .map(|(k, v)| format!("{}:{v}", json_text(&json!(k))))
                .collect();
            entries.push(format!(
                "{}:{{{}}}",
                json_text(&json!(draft.path)),
                body.join(",")
            ));
        }
        let robot_json = format!("{{{}}}", entries.join(","));
        if robot_json.len() > MAX_DESCRIPTION_BYTES {
            let why = space_json::largest_bounds(&published["contract"]);
            return Err(bad(format!(
                "the env describes itself in {} bytes (at most {MAX_DESCRIPTION_BYTES}){}",
                robot_json.len(),
                why.map(|why| format!("; {why}")).unwrap_or_default()
            )));
        }

        let robot = ParticipantId::new("gym").map_err(|e| bad(e.to_string()))?;
        let specs = rlmesh_session::spec::normalise_within(
            &robot,
            rlmesh_session::wire::version::ENV_SPEC_VERSION,
            &robot_json,
            &PartLimits::ENV,
        )
        .map_err(|e| {
            bad(format!(
                "the Gym robot map does not normalise: {}",
                e.message
            ))
        })?;
        let mut observation = Side {
            leaves: obs_leaves,
            parts: Vec::new(),
        };
        let mut action = Side {
            leaves: act_leaves,
            parts: Vec::new(),
        };
        for (n, (draft, spec)) in drafts.into_iter().zip(specs).enumerate() {
            let side = if n < obs_count {
                &mut observation
            } else {
                &mut action
            };
            side.parts.push(part_map(draft, spec, &side.leaves)?);
        }
        let map = Self {
            robot_json,
            observation,
            action,
            info,
        };
        let lane: usize = map.parts().filter_map(|p| p.layout.stride()).sum();
        if lane > MAX_LANE_BYTES {
            return Err(bad(format!(
                "one lane's observation and action are {lane} bytes (at most {MAX_LANE_BYTES})"
            )));
        }
        Ok(map)
    }

    fn push(
        drafts: &mut Vec<Draft>,
        by_path: &mut BTreeMap<String, usize>,
        mut draft: Draft,
    ) -> Result<(), GymError> {
        let commanded = draft.keys.iter().any(|(key, _)| *key == "command");
        let under_action = draft.path == "action" || draft.path.starts_with("action/");
        if by_path.contains_key(&draft.path) || (under_action && !commanded) {
            draft.path = escape::distinct(&draft.path, &draft.origin);
        }
        rlmesh_session::wire::PartPath::within(&draft.path, &PartLimits::ENV).map_err(|e| {
            bad(format!(
                "leaf {} maps to the path {:?}, which is refused: {}",
                draft.origin, draft.path, e.reason
            ))
        })?;
        if let Some(&other) = by_path.get(&draft.path) {
            return Err(bad(format!(
                "Gym keys {} and {} both map to the path {:?}; rename one",
                drafts[other].origin, draft.origin, draft.path
            )));
        }
        by_path.insert(draft.path.clone(), drafts.len());
        drafts.push(draft);
        Ok(())
    }

    fn core_part(
        drafts: &mut Vec<Draft>,
        by_path: &mut BTreeMap<String, usize>,
        index: usize,
        leaf: &Leaf,
        tag: &ObsLeaf,
        hz: f64,
    ) -> Result<bool, GymError> {
        let is_box = matches!(leaf.spec.spec, Some(SpaceKind::Box(_)));
        let tag_json = serde_json::to_value(tag).unwrap_or(Value::Null);
        let whole = FieldSource {
            leaf: index,
            offset: 0,
            len: leaf.lane_bytes.unwrap_or(0),
        };
        let float = matches!(
            leaf.spec.dtype,
            rlmesh_spaces::DType::Float32 | rlmesh_spaces::DType::Float64
        );
        let dtype_key = || {
            json_text(&json!(
                if leaf.spec.dtype == rlmesh_spaces::DType::Float64 {
                    "float64"
                } else {
                    "float32"
                }
            ))
        };
        let vector = (leaf.spec.shape.len() == 1).then(|| leaf.spec.shape[0] as usize);
        let single = |path: String, keys: Vec<(&'static str, String)>, fields| Draft {
            path,
            keys,
            fields,
            leaves: vec![index],
            origin: escape::key_text(&leaf.keys),
            tags: vec![tag_json.clone()],
            joints: None,
        };
        let draft = match tag {
            ObsLeaf::Image(image) => {
                let (true, rlmesh_spaces::DType::Uint8, [h, w, 3]) =
                    (is_box, leaf.spec.dtype, leaf.spec.shape.as_slice())
                else {
                    return Ok(false);
                };
                if image.layout != rlmesh_adapters::v1::ImageLayout::Hwc {
                    return Ok(false);
                }
                let Some((_, name)) = roles::CAMERAS.iter().find(|(r, _)| *r == image.role) else {
                    return Ok(false);
                };
                let mut keys = vec![
                    ("kind", json_text(&json!("camera"))),
                    ("width", json_text(&json!(w))),
                    ("height", json_text(&json!(h))),
                    ("hz", json_text(&json!(hz))),
                ];
                if image.upside_down {
                    keys.push(("mount", json_text(&json!("upside_down"))));
                }
                single(
                    format!("{}{name}", part_prefix(image.part.as_deref())),
                    keys,
                    vec![("image".into(), whole)],
                )
            }
            ObsLeaf::Text(text) if text.role == roles::INSTRUCTION.0 => {
                if !matches!(leaf.spec.spec, Some(SpaceKind::Text(_))) {
                    return Ok(false);
                }
                single(
                    roles::INSTRUCTION.1.into(),
                    vec![("kind", json_text(&json!("text")))],
                    vec![("text".into(), whole)],
                )
            }
            ObsLeaf::State(state) => {
                let (Some(n), true, true) = (vector, is_box, float) else {
                    return Ok(false);
                };
                let prefix = part_prefix(state.part.as_deref());
                let sim = if state.provenance.as_ref().map(|p| p.as_str())
                    == Some(roles::PRIVILEGED_PROVENANCE)
                {
                    format!("{}/", roles::PRIVILEGED)
                } else {
                    String::new()
                };
                let dtype = wire_dtype(leaf.spec.dtype)?;
                let joint_field = roles::JOINT_FIELDS
                    .iter()
                    .find(|(_, role)| *role == state.role)
                    .map(|(field, _)| *field);
                match (joint_field, state.role.as_str()) {
                    (Some(field), _) => {
                        let path = format!("{sim}{prefix}{}", roles::ARM);
                        if let Some(&at) = by_path.get(&path) {
                            let existing = &mut drafts[at];
                            let fits = existing.joints == Some((n, dtype))
                                && !existing.fields.iter().any(|(f, _)| f == field);
                            if !fits {
                                return Ok(false);
                            }
                            existing.fields.push((field.into(), whole));
                            existing.leaves.push(index);
                            existing.tags.push(tag_json);
                            let names: Vec<&str> = roles::JOINT_FIELDS
                                .iter()
                                .map(|(f, _)| *f)
                                .filter(|f| existing.fields.iter().any(|(g, _)| g == f))
                                .collect();
                            for (k, v) in &mut existing.keys {
                                if *k == "fields" {
                                    *v = json_text(&json!(names));
                                }
                            }
                            return Ok(true);
                        }
                        let mut keys = vec![
                            ("kind", json_text(&json!("joints"))),
                            ("hz", json_text(&json!(hz))),
                            ("dtype", dtype_key()),
                            ("fields", json_text(&json!([field]))),
                        ];
                        match &state.labels {
                            Some(labels) => keys.push(("names", json_text(&json!(labels)))),
                            None => keys.push(("count", json_text(&json!(n)))),
                        }
                        Draft {
                            path,
                            keys,
                            fields: vec![(field.into(), whole)],
                            leaves: vec![index],
                            origin: escape::key_text(&leaf.keys),
                            tags: vec![tag_json],
                            joints: Some((n, dtype)),
                        }
                    }
                    (None, role) if role == roles::GRIPPER_STATE && n == 1 => single(
                        format!("{sim}{prefix}{}", roles::GRIPPER),
                        vec![
                            ("kind", json_text(&json!("gripper"))),
                            ("hz", json_text(&json!(hz))),
                            ("dtype", dtype_key()),
                        ],
                        vec![("pos".into(), whole)],
                    ),
                    (None, role) if role == roles::GRIPPER_STATE && n == 2 => single(
                        format!("{sim}{prefix}{}", roles::FINGERS),
                        vec![
                            ("kind", json_text(&json!("joints"))),
                            ("hz", json_text(&json!(hz))),
                            ("dtype", dtype_key()),
                            ("fields", json_text(&json!(["pos"]))),
                            ("count", json_text(&json!(2))),
                        ],
                        vec![("pos".into(), whole)],
                    ),
                    (None, role) if role == roles::WRENCH.0 && n == 6 => {
                        let Some(frame) = &state.frame else {
                            return Ok(false);
                        };
                        let half = whole.len / 2;
                        single(
                            format!("{sim}{prefix}{}", roles::WRENCH.1),
                            vec![
                                ("kind", json_text(&json!("wrench"))),
                                ("frame", json_text(&json!(frame.as_str()))),
                                ("hz", json_text(&json!(hz))),
                                ("dtype", dtype_key()),
                            ],
                            vec![
                                (
                                    "force".into(),
                                    FieldSource {
                                        len: half,
                                        ..whole.clone()
                                    },
                                ),
                                (
                                    "torque".into(),
                                    FieldSource {
                                        offset: half,
                                        len: half,
                                        ..whole
                                    },
                                ),
                            ],
                        )
                    }
                    _ => return Ok(false),
                }
            }
            _ => return Ok(false),
        };
        if by_path.contains_key(&draft.path) {
            return Ok(false);
        }
        by_path.insert(draft.path.clone(), drafts.len());
        drafts.push(draft);
        Ok(true)
    }

    /// The part with `path`.
    pub fn part(&self, path: &str) -> Option<&PartMap> {
        self.observation
            .parts
            .iter()
            .chain(&self.action.parts)
            .find(|p| p.spec.path.as_str() == path)
    }

    /// Every part, observations first.
    pub fn parts(&self) -> impl Iterator<Item = &PartMap> {
        self.observation.parts.iter().chain(&self.action.parts)
    }

    /// Takes each part's channel id from the declared parts (by path).
    pub fn bind_channels(&mut self, declared: &[PartSpec]) -> Result<(), GymError> {
        for part in self
            .observation
            .parts
            .iter_mut()
            .chain(self.action.parts.iter_mut())
        {
            let found = declared
                .iter()
                .find(|d| d.path == part.spec.path)
                .ok_or_else(|| bad(format!("the robot declares no part {}", part.spec.path)))?;
            let command = |spec: &PartSpec| spec.command.as_ref().map(|c| c.fields.clone());
            if found.fields != part.spec.fields
                || found.encoding != part.spec.encoding
                || command(found) != command(&part.spec)
            {
                return Err(bad(format!(
                    "part {} is declared with other fields, commands or another encoding than \
                     this env's map",
                    part.spec.path
                )));
            }
            part.spec.channel = found.channel;
            part.spec.owner = found.owner.clone();
        }
        Ok(())
    }

    /// Numbers the parts 1, 2, ... (no host: the in-process path).
    pub fn number_channels(&mut self) {
        for (i, part) in self
            .observation
            .parts
            .iter_mut()
            .chain(self.action.parts.iter_mut())
            .enumerate()
        {
            part.spec.channel = ChannelId(i as u32 + 1);
        }
    }
}

fn part_map(draft: Draft, spec: PartSpec, leaves: &[Leaf]) -> Result<PartMap, GymError> {
    let layout = Layout::within(&spec.fields, &PartLimits::ENV)
        .map_err(|e| bad(format!("{}: {e}", spec.path)))?;
    let mut sources = Vec::with_capacity(spec.fields.len());
    for (i, field) in spec.fields.iter().enumerate() {
        let (_, source) = draft
            .fields
            .iter()
            .find(|(name, _)| *name == field.name)
            .ok_or_else(|| bad(format!("{}: no source for field {}", spec.path, field.name)))?;
        if let Some(range) = layout.field(i)
            && range.len() != source.len
        {
            return Err(bad(format!(
                "{}: field {} is {} bytes, its leaf gives {}",
                spec.path,
                field.name,
                range.len(),
                source.len
            )));
        }
        sources.push(source.clone());
    }
    let zero_copy = match (&layout, sources.as_slice()) {
        (Layout::Text, _) => true,
        (Layout::Packed { stride, .. }, [only]) => {
            only.offset == 0 && leaves[only.leaf].lane_bytes == Some(*stride)
        }
        _ => false,
    };
    Ok(PartMap {
        spec,
        layout,
        sources,
        zero_copy,
    })
}

/// Packs a side's leaf slabs (`lanes` lanes each) into one slab per part.
pub fn pack(side: &Side, leaves: &[Bytes], lanes: usize) -> Result<Vec<Bytes>, GymError> {
    if leaves.len() != side.leaves.len() {
        return Err(GymError::Malformed(format!(
            "{} leaves, the space has {}",
            leaves.len(),
            side.leaves.len()
        )));
    }
    for (leaf, bytes) in side.leaves.iter().zip(leaves) {
        if let Some(lb) = leaf.lane_bytes
            && Some(bytes.len()) != lb.checked_mul(lanes)
        {
            return Err(GymError::Malformed(format!(
                "leaf {} is {} bytes, {lanes} lanes of {lb} expected",
                escape::key_text(&leaf.keys),
                bytes.len()
            )));
        }
    }
    side.parts
        .iter()
        .map(|part| {
            if part.zero_copy {
                return Ok(leaves[part.sources[0].leaf].clone());
            }
            let Layout::Packed {
                offsets, stride, ..
            } = &part.layout
            else {
                return Ok(leaves[part.sources[0].leaf].clone());
            };
            let mut out = vec![0_u8; stride * lanes];
            for lane in 0..lanes {
                for (source, offset) in part.sources.iter().zip(offsets) {
                    let lb = side.leaves[source.leaf].lane_bytes.unwrap_or(0);
                    let from = lane * lb + source.offset;
                    let to = lane * stride + offset;
                    out[to..to + source.len]
                        .copy_from_slice(&leaves[source.leaf][from..from + source.len]);
                }
            }
            Ok(Bytes::from(out))
        })
        .collect()
}

/// Unpacks one slab per part (in part order) into the side's leaf slabs.
pub fn unpack(side: &Side, slabs: &[Bytes], lanes: usize) -> Result<Vec<Bytes>, GymError> {
    if slabs.len() != side.parts.len() {
        return Err(GymError::Malformed(format!(
            "{} part slabs, the robot has {}",
            slabs.len(),
            side.parts.len()
        )));
    }
    // Every slab is as long as its part before any buffer is made for a leaf.
    for (part, slab) in side.parts.iter().zip(slabs) {
        if let Some(stride) = part.layout.stride()
            && slab.len() != stride * lanes
        {
            return Err(GymError::Malformed(format!(
                "part {} slab is {} bytes, {lanes} lanes of {stride} expected",
                part.spec.path,
                slab.len()
            )));
        }
    }
    let mut out: Vec<Option<Bytes>> = vec![None; side.leaves.len()];
    let mut scratch: Vec<Option<Vec<u8>>> = vec![None; side.leaves.len()];
    for (part, slab) in side.parts.iter().zip(slabs) {
        match (&part.layout, part.zero_copy) {
            (Layout::Text, _) | (_, true) => {
                out[part.sources[0].leaf] = Some(slab.clone());
            }
            (
                Layout::Packed {
                    offsets, stride, ..
                },
                false,
            ) => {
                for (source, offset) in part.sources.iter().zip(offsets) {
                    let lb = side.leaves[source.leaf].lane_bytes.unwrap_or(0);
                    let buf = scratch[source.leaf].get_or_insert_with(|| vec![0_u8; lb * lanes]);
                    for lane in 0..lanes {
                        let to = lane * lb + source.offset;
                        let from = lane * stride + offset;
                        buf[to..to + source.len].copy_from_slice(&slab[from..from + source.len]);
                    }
                }
            }
        }
    }
    out.into_iter()
        .zip(scratch)
        .enumerate()
        .map(|(i, (whole, built))| {
            whole.or_else(|| built.map(Bytes::from)).ok_or_else(|| {
                GymError::Malformed(format!(
                    "leaf {} is in no part",
                    escape::key_text(&side.leaves[i].keys)
                ))
            })
        })
        .collect()
}
