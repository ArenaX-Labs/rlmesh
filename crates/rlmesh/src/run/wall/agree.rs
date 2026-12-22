//! Whether a model's spec and a robot's parts mean the same by their values: a unit, a gripper's
//! direction, a pose's frame. What only one of them states is refused, for a command and for a
//! reading alike: the policy steers the robot by both.

use rlmesh_adapters::v1::{ConcatPart, FRAMES, InputNode, ModelLeaf, ModelSpec, PartSource};
use rlmesh_session::wire::{PartSpec, ParticipantId};
use serde_json::{Map, Value as Json};

use crate::lockstep::part_roles::TCP;
use crate::lockstep::robot_env::{PartRole, RobotContract};
use crate::{Error, Result};

/// The keys a leaf is written with, in the order an author writes them.
const KEYS: [&str; 10] = [
    "part",
    "dim",
    "labels",
    "encoding",
    "range",
    "binary",
    "polarity",
    "unit",
    "frame",
    "reference",
];

/// One leaf of a spec that reads or commands a role: an `Actuator` or a `State`.
struct Leaf {
    call: &'static str,
    json: Map<String, Json>,
}

impl Leaf {
    fn of(call: &'static str, leaf: impl serde::Serialize) -> Option<Self> {
        match serde_json::to_value(leaf) {
            Ok(Json::Object(json)) => Some(Self { call, json }),
            _ => None,
        }
    }

    fn get(&self, key: &str) -> Option<&Json> {
        self.json.get(key).filter(|value| !value.is_null())
    }

    fn text(&self, key: &str) -> Option<&str> {
        self.get(key)?.as_str()
    }

    /// The part's role it binds to.
    fn bound<'r>(&self, roles: &'r [PartRole]) -> Option<&'r PartRole> {
        let commands = self.call == "Actuator";
        let given: Vec<&PartRole> = roles
            .iter()
            .filter(|r| r.mode.is_some() == commands && Some(r.role.as_str()) == self.text("role"))
            .collect();
        match given.as_slice() {
            [only] => Some(only),
            several => several
                .iter()
                .find(|r| r.name.as_deref() == self.text("part"))
                .copied(),
        }
    }

    /// The leaf as its author writes it.
    fn written(&self) -> String {
        let shown = |key: &str| {
            let value = self.json.get(key)?;
            let unset = match value {
                Json::Null | Json::Bool(false) => true,
                Json::Array(items) => items.is_empty(),
                _ => key == "fill" && value.as_f64() == Some(0.0),
            };
            (!unset && key != "role").then(|| format!("{key}={}", literal(key, value)))
        };
        let known = KEYS.iter().filter_map(|key| shown(key));
        let others = self.json.keys().filter(|key| !KEYS.contains(&key.as_str()));
        let mut args = vec![format!("{:?}", self.text("role").unwrap_or_default())];
        args.extend(known.chain(others.filter_map(|key| shown(key))));
        format!("{}({})", self.call, args.join(", "))
    }
}

fn literal(key: &str, value: &Json) -> String {
    match value {
        Json::Bool(true) => "True".into(),
        Json::Array(items) => {
            let items: Vec<String> = items.iter().map(|item| literal("", item)).collect();
            match key {
                "range" => format!("({})", items.join(", ")),
                _ => format!("[{}]", items.join(", ")),
            }
        }
        other => other.to_string(),
    }
}

/// The spec's leaves that name a role a robot gives or takes: its outputs, then its states.
fn leaves(spec: &ModelSpec) -> Vec<Leaf> {
    fn states<'n>(node: &'n InputNode, out: &mut Vec<&'n ConcatPart>) {
        match node {
            InputNode::Leaf(ModelLeaf::State(state)) => out.extend(&state.components),
            InputNode::Leaf(_) => {}
            InputNode::Dict(children) => children.values().for_each(|child| states(child, out)),
            InputNode::Tuple(children) => children.iter().for_each(|child| states(child, out)),
        }
    }
    let mut read = Vec::new();
    states(&spec.input, &mut read);
    let outputs = spec.output.components.iter();
    let read = read
        .into_iter()
        .filter(|part| part.source == PartSource::Observation);
    outputs
        .filter_map(|output| Leaf::of("Actuator", output))
        .chain(read.filter_map(|part| Leaf::of("State", part)))
        .filter(|leaf| leaf.get("role").is_some())
        .collect()
}

/// What a robot's part states of `key`, and what that means for its values.
enum Stated {
    Nothing,
    As(Json, &'static str),
    /// A frame a spec has no word for.
    Unknown(String),
}

fn stated(key: &str, at: &PartRole, part: &PartSpec) -> Stated {
    if let Some(value) = at.states.get(key).filter(|value| !value.is_null()) {
        let means = match (key, value.as_str()) {
            ("polarity", _) => ", 1 is open",
            ("unit", _) if at.role.ends_with("rot") => ", radians",
            ("unit", _) => ", metres",
            ("reference", Some("target")) => ", added to the last commanded pose",
            ("reference", _) => ", added to the measured pose",
            _ => "",
        };
        return Stated::As(value.clone(), means);
    }
    // The tag keeps only a frame it has a word for.
    let framed = key == "frame" && !part.frame.is_empty() && at.role.contains('/');
    match framed && !at.role.starts_with("x/") && part.kind != "camera" {
        true => Stated::Unknown(part.frame.clone()),
        false => Stated::Nothing,
    }
}

/// Whether a leaf's `unit` means something: a rotation has one only as three angles.
fn has_unit(leaf: &Leaf) -> bool {
    let encoding = leaf.text("encoding");
    encoding.is_none_or(|e| matches!(e, "axis_angle" | "euler_xyz"))
}

/// Refuses a model whose values the robot's parts cannot be shown to read, or be read, as it
/// means them, naming everything open at once. Returns what stays unchecked, to warn of before
/// the run takes the robot.
pub(super) fn agree(
    robot: &ParticipantId,
    parts: &[PartSpec],
    contract: &RobotContract,
    spec: Option<&ModelSpec>,
) -> Result<Vec<String>> {
    let Some(spec) = spec else {
        let taken = contract.roles.iter().filter_map(|r| {
            let mode = r.mode.as_ref()?;
            Some(format!("{} ({}, {mode})", r.path, r.kind))
        });
        let mut taken: Vec<String> = taken.collect();
        taken.dedup();
        return Ok(vec![format!(
            "the model has no spec, so its actions go to robot {robot}'s {} as they are, in the \
             robot's own units and order: nothing checks that it means them so",
            taken.join(", ")
        )]);
    };
    let (mut open, mut lines, mut unchecked) = (Vec::new(), Vec::new(), Vec::new());
    for mut leaf in leaves(spec) {
        let Some(at) = leaf.bound(&contract.roles) else {
            continue;
        };
        let Some(part) = parts.iter().find(|p| p.path.as_str() == at.path) else {
            continue;
        };
        let (mut unsaid, mut wrong) = (Vec::new(), Vec::new());
        for key in ["polarity", "unit", "frame", "reference"] {
            if key == "unit" && !has_unit(&leaf) {
                continue;
            }
            let own = leaf.get(key).cloned();
            match (own, stated(key, at, part)) {
                (None, Stated::As(value, means)) => {
                    unsaid.push(format!("{key} ({value} on the robot{means})"));
                    leaf.json.insert(key.into(), value);
                }
                (Some(own), Stated::As(value, _))
                    if own != value && matches!(key, "frame" | "reference") =>
                {
                    wrong.push(format!(
                        "the spec's {key} is {own} and the robot's is {value}, and nothing converts one \
                         into the other"
                    ));
                }
                (Some(own), Stated::Nothing) => wrong.push(format!(
                    "the spec states {key} {own} and the robot's part states none to check it against"
                )),
                (own, Stated::Unknown(frame)) => {
                    let own = own.map_or("none".to_string(), |own| own.to_string());
                    wrong.push(format!(
                        "the spec's frame is {own} and the robot's is {frame:?}, which a spec has no word \
                         for: the robot's part must declare one of {FRAMES:?}"
                    ));
                }
                _ => {}
            }
        }
        let range = at.states.get("range").filter(|range| !range.is_null());
        let binary = leaf.get("binary").and_then(Json::as_bool) == Some(true);
        match (leaf.get("range"), range) {
            (None, Some(range)) if part.kind == "gripper" && !binary => {
                unsaid.push("range (0 closed to 1 open on the robot)".into());
                leaf.json.insert("range".into(), range.clone());
            }
            (Some(own), None) if at.mode.is_some() && leaf.get("unit").is_none() => {
                wrong.push(format!(
                    "the spec's range {} has nothing to map onto: the robot's part has no one limit for \
                     all its elements",
                    literal("range", own)
                ));
            }
            _ => {}
        }
        if part.kind == "pose" && !at.path.ends_with(TCP) && leaf.get("part").is_none() {
            wrong.push(format!(
                "that part's path does not end in {TCP}, so it may not be the end effector: name \
                 it (part={:?}) if it is",
                at.name.as_deref().unwrap_or(&at.path)
            ));
        }
        let place = format!("{} on {}:{}", at.role, robot, at.path);
        if !unsaid.is_empty() {
            wrong.insert(0, format!("the spec does not state {}", unsaid.join(", ")));
            lines.push(leaf.written());
        }
        if !wrong.is_empty() {
            open.push(format!("- {place}: {}", wrong.join("; ")));
        }
        let names = at.states.get("labels").and_then(Json::as_array);
        if let (Some(names), None) = (names, leaf.get("labels")) {
            let names: Vec<&str> = names.iter().filter_map(Json::as_str).collect();
            unchecked.push(format!(
                "{place}: the spec names no labels, so nothing checks the order of its {} \
                 values; the robot's is {}",
                names.len(),
                names.join(", ")
            ));
        }
        if at.mode.is_some() && at.role.starts_with("x/") && names.is_none() {
            unchecked.push(format!(
                "{place}: neither the spec nor the robot says what one of its values is, so they \
                 go out as they are"
            ));
        }
    }
    if open.is_empty() {
        return Ok(unchecked);
    }
    let mut text = format!(
        "robot {robot}: the run takes none of its parts, because the model's spec and the robot are \
         not shown to mean the same by these values, which decide where it moves:\n{}",
        open.join("\n")
    );
    if !lines.is_empty() {
        text.push_str(&format!(
            "\nWith the robot's values filled in, the spec's lines read:\n    {}\nThese are the \
             robot's values, not the model's. Check each one against how the model was trained \
             before you paste it: a wrong one passes this check and moves the robot wrongly.",
            lines.join("\n    ")
        ));
    }
    Err(Error::adapter_resolution(text))
}
