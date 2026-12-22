//! Whether a model's spec and a robot's parts mean the same by their values, by the rows of
//! [`meaning`](super::meaning). What only one of them states is refused, for a command and for a
//! reading alike: the policy steers the robot by both.

use rlmesh_adapters::v1::{ConcatPart, FRAMES, InputNode, ModelLeaf, ModelSpec, PartSource};
use rlmesh_session::spec::normalise::attrs::CHILD;
use rlmesh_session::wire::{PartSpec, ParticipantId};
use serde_json::{Map, Value as Json, json};

use super::meaning::{self, Aspect, Gap, Rule};
use crate::lockstep::part_roles::TCP;
use crate::lockstep::robot_env::{FRAME_HELP, PartRole, RobotContract};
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

const CONVERT_UNITS: &str = "convert_units";
const FLIP_GRIPPER: &str = "flip_gripper";

/// One leaf of a spec that reads or commands a role: an `Actuator` or a `State`.
struct Leaf {
    call: &'static str,
    json: Map<String, Json>,
}

impl Leaf {
    fn of(call: &'static str, leaf: impl serde::Serialize) -> Option<Self> {
        match serde_json::to_value(leaf) {
            Ok(Json::Object(json)) => Some(Self { call, json }),
            Ok(Json::String(role)) => {
                let json = Map::from_iter([("role".to_string(), Json::String(role))]);
                Some(Self { call, json })
            }
            _ => None,
        }
    }

    fn commands(&self) -> bool {
        self.call == "Actuator"
    }

    fn get(&self, key: &str) -> Option<&Json> {
        self.json.get(key).filter(|value| !value.is_null())
    }

    fn text(&self, key: &str) -> Option<&str> {
        self.get(key)?.as_str()
    }

    fn number(&self, key: &str) -> Option<f64> {
        self.get(key)?.as_f64()
    }

    /// The part's role it binds to.
    fn bound<'r>(&self, roles: &'r [PartRole]) -> Option<&'r PartRole> {
        let given: Vec<&PartRole> = roles
            .iter()
            .filter(|r| {
                r.mode.is_some() == self.commands() && Some(r.role.as_str()) == self.text("role")
            })
            .collect();
        match given.as_slice() {
            [only] => Some(only),
            several => several
                .iter()
                .find(|r| r.name.as_deref() == self.text("part"))
                .copied(),
        }
    }

    /// Whether it reads less than the whole part, which `labels` cannot say.
    fn partial(&self, names: usize) -> bool {
        self.get("index").is_some()
            || self
                .get("dim")
                .and_then(Json::as_u64)
                .is_some_and(|dim| dim < names as u64)
    }

    /// The SI size of one of its units when each of the robot's is one, through its own range
    /// and scale.
    fn unit_through(&self, robot: Option<(f64, f64)>) -> f64 {
        let span = |(low, high): (f64, f64)| (high - low).abs();
        let range = match (pair(self.get("range")), robot) {
            (Some(own), Some(robot)) if own != robot && span(own) != 0.0 => span(robot) / span(own),
            _ => 1.0,
        };
        let scale = self.number("scale").unwrap_or(1.0).abs();
        match self.commands() {
            true => range * scale,
            false => range / scale,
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

fn pair(value: Option<&Json>) -> Option<(f64, f64)> {
    let value = value?.as_array()?;
    Some((value.first()?.as_f64()?, value.get(1)?.as_f64()?))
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

/// Whether a rotation in `encoding` is angles, which have a unit.
fn has_angles(encoding: &str) -> bool {
    matches!(encoding, "axis_angle" | "euler_xyz")
}

/// The SI name of what `role`'s values measure, for a refusal.
fn unit_name(at: &PartRole, part: &PartSpec) -> &'static str {
    use rlmesh_session::spec::{Kind, kinds};
    let command = part.command.as_ref().filter(|_| at.mode.is_some());
    let fields = command.map_or(&part.fields, |command| &command.fields);
    if at.role.ends_with("rot") {
        return "radians";
    }
    let field = match (at.field, at.role.ends_with("pos")) {
        (Some(name), _) => fields.iter().find(|f| f.name == name),
        (None, true) => fields.iter().find(|f| f.name == "pos"),
        (None, false) => fields.first(),
    };
    let quantity = Kind::parse(&part.kind)
        .ok()
        .zip(field)
        .map(|(kind, field)| kinds::quantity(kind, &field.name, &field.unit));
    match (quantity.map(|q| q.si()).unwrap_or_default(), fields.len()) {
        ("rad", _) => "radians",
        ("m", _) => "metres",
        ("m/s", 2) => "m/s and rad/s",
        ("N", 2) => "N and N*m",
        (name, _) => name,
    }
}

/// What is open about one leaf: keys the spec leaves unsaid, and what is wrong with those it
/// states.
struct Open<'a> {
    leaf: Leaf,
    at: &'a PartRole,
    part: &'a PartSpec,
    allow: &'a [String],
    unsaid: Vec<String>,
    wrong: Vec<String>,
}

impl Open<'_> {
    /// Notes that the spec does not state `key`, and fills it in with the robot's `value`.
    fn unsaid(&mut self, key: &str, value: Json, means: &str) {
        self.unsaid.push(format!("{key} ({means})"));
        self.leaf.json.insert(key.into(), value);
    }

    fn robot(&self, key: &str) -> Option<&Json> {
        self.at.states.get(key).filter(|value| !value.is_null())
    }

    fn allows(&self, projection: &str) -> bool {
        self.allow.iter().any(|name| name == projection)
    }

    fn check(&mut self, aspect: Aspect) {
        match aspect {
            Aspect::Unit => self.unit(),
            Aspect::Sign => self.polarity(),
            Aspect::Range => self.range(),
            Aspect::Frame => self.frame(),
            Aspect::Reference => self.reference(),
            Aspect::Order => self.order(),
            // The adapter refuses a rotation only one side names, or that does not convert, and
            // the clock or the spec's timing gives every run its rate.
            Aspect::Encoding | Aspect::Rate | Aspect::Zero | Aspect::Point => {}
        }
    }

    fn unit(&mut self) {
        let own = self.leaf.text("encoding").map(str::to_string);
        if self.robot("unit").is_none() || own.as_deref().is_some_and(|e| !has_angles(e)) {
            return;
        }
        let name = unit_name(self.at, self.part);
        let fits = self.leaf.unit_through(pair(self.robot("range")));
        let Some(unit) = self.leaf.number("unit") else {
            let means = match fits == 1.0 {
                true => format!("1.0 on the robot, {name}"),
                false => {
                    format!("{fits} through the spec's own range and scale, for a robot in {name}")
                }
            };
            return self.unsaid("unit", json!(fits), &means);
        };
        let equal = ((unit - fits) / unit).abs() <= 1e-9;
        let encoded = self.robot("encoding").and_then(Json::as_str);
        if own.is_some() && self.leaf.commands() && own.as_deref() != encoded {
            if unit != 1.0 {
                self.wrong.push(format!(
                    "the spec's rotation is {} in units of {unit} and the robot's is {}, and a \
                     rotation is converted only from radians: have the model give radians and \
                     state unit=1.0, or give the robot's encoding",
                    own.as_deref().unwrap_or_default(),
                    encoded.unwrap_or("another")
                ));
            }
        } else if !equal && !self.allows(CONVERT_UNITS) {
            self.wrong.push(format!(
                "one unit of the spec's is {unit} and reaches the robot as {fits} ({name}): add \
                 {CONVERT_UNITS:?} to the spec's allow and the run converts it"
            ));
        }
    }

    fn polarity(&mut self) {
        let Some(value) = self.robot("polarity").cloned() else {
            return;
        };
        let Some(own) = self.leaf.text("polarity") else {
            return self.unsaid("polarity", value, "\"open\" on the robot, 1 is open");
        };
        let turned = self.leaf.get("invert").and_then(Json::as_bool) == Some(true);
        let negative = self.leaf.number("scale").is_some_and(|scale| scale < 0.0);
        let arrives_open = (own == "open") != (turned ^ negative);
        if !arrives_open && !self.allows(FLIP_GRIPPER) {
            self.wrong.push(format!(
                "the spec's gripper value rises as it closes and the robot's as it opens: add \
                 {FLIP_GRIPPER:?} to the spec's allow and the run turns it round"
            ));
        }
    }

    fn range(&mut self) {
        let robot = self.robot("range").cloned();
        let gripper = self.part.kind == "gripper";
        match (self.leaf.get("range"), robot) {
            (None, Some(range)) if gripper => {
                let binary = self.leaf.get("binary").and_then(Json::as_bool) == Some(true);
                if binary && self.leaf.get("threshold").is_some() {
                    return;
                }
                let means = match binary {
                    true => {
                        "it is binary, and splits at the middle of its own range: 0 closed to 1 open on the robot"
                    }
                    false => "0 closed to 1 open on the robot",
                };
                self.unsaid("range", range, means);
            }
            (Some(own), None) => {
                let centred = pair(Some(own)).is_some_and(|(low, high)| low + high == 0.0);
                if centred && self.leaf.number("unit").is_some() {
                    return;
                }
                self.wrong.push(format!(
                    "the spec's range {} has nothing to map onto, because the robot's part \
                     declares no one range for all its elements: write the mapping as scale and \
                     offset, or one of each per element, and state the unit",
                    literal("range", own)
                ));
            }
            _ => {}
        }
    }

    fn frame(&mut self) {
        let own = self.leaf.text("frame").map(str::to_string);
        let declared = self.part.frame.as_str();
        if !FRAMES.contains(&declared) {
            let name = match declared.is_empty() {
                true => "none".to_string(),
                false => format!("{declared:?}, which a spec has no word for"),
            };
            return self.wrong.push(format!(
                "the robot's frame is {name}, and the spec's is {}. {FRAME_HELP}",
                own.map_or("none".into(), |own| format!("{own:?}"))
            ));
        }
        match own {
            None => {
                let means = format!("{declared:?} on the robot{}", frame_axes(declared));
                self.unsaid("frame", json!(declared), &means);
            }
            Some(own) if own != declared => self.wrong.push(format!(
                "the spec's frame is {own:?} and the robot's is {declared:?}, and nothing \
                 converts one into the other. {FRAME_HELP}"
            )),
            Some(_) => {}
        }
    }

    fn reference(&mut self) {
        let Some(value) = self.robot("reference").cloned() else {
            return;
        };
        let robot = value.as_str().unwrap_or_default().to_string();
        let added = match robot.as_str() {
            "target" => "the last commanded pose",
            _ => "the measured pose",
        };
        match self.leaf.text("reference") {
            None => {
                let means = format!("{robot:?} on the robot, added to {added}");
                self.unsaid("reference", value, &means);
            }
            Some(own) if own != robot => {
                let own = own.to_string();
                self.wrong.push(format!(
                    "the spec's reference is {own:?} and the robot adds a delta to {added} \
                     ({robot:?}), and nothing converts one into the other: declare the part with \
                     the reference the model was trained on, if the robot's driver has it"
                ));
            }
            Some(_) => {}
        }
    }

    fn order(&mut self) {
        let names = &self.part.names;
        if names.is_empty() || self.leaf.get("labels").is_some() || self.leaf.partial(names.len()) {
            return;
        }
        let means = format!("the robot's order is {}", names.join(", "));
        self.unsaid("labels", json!(names), &means);
    }
}

/// What a frame's axes are, for the reader of a refusal.
fn frame_axes(frame: &str) -> &'static str {
    match frame {
        "robot_base" => ", at the robot's base: x forward, y left, z up",
        "tool" => ", at the end effector, turning with it",
        "world" => ", fixed in the room",
        _ => "",
    }
}

/// The field of `part` a role reads or commands, as the table names it.
pub(super) fn fields<'p>(at: &'p PartRole, part: &'p PartSpec) -> Vec<&'p str> {
    let command = part.command.as_ref().filter(|_| at.mode.is_some());
    let all = command.map_or(&part.fields, |command| &command.fields);
    let named = match at.role.as_str() {
        role if part.kind == "pose" && role.ends_with("rot") => Some("rot"),
        role if part.kind == "pose" && role.ends_with("pos") => Some("pos"),
        _ => at.field,
    };
    match named {
        Some(name) => vec![name],
        None => all.iter().map(|f| f.name.as_str()).collect(),
    }
}

/// `parts` with the spec's joint names on those the robot does not name, so that a spec that
/// names its joints runs as one that does not. That nothing checks the order is said later.
pub(super) fn named(
    parts: &[PartSpec],
    contract: &RobotContract,
    spec: Option<&ModelSpec>,
) -> Result<Vec<PartSpec>> {
    let mut named = parts.to_vec();
    for leaf in spec.map(leaves).unwrap_or_default() {
        let Some(labels) = leaf.get("labels").and_then(Json::as_array) else {
            continue;
        };
        let labels: Vec<String> = labels
            .iter()
            .filter_map(Json::as_str)
            .map(Into::into)
            .collect();
        let at = leaf.bound(&contract.roles);
        let part = at.and_then(|at| parts.iter().position(|p| p.path.as_str() == at.path));
        let Some(part) = part.filter(|i| parts[*i].names.is_empty()) else {
            continue;
        };
        let given = &mut named[part].names;
        if given.is_empty() {
            *given = labels;
        } else if *given != labels {
            return Err(Error::adapter_resolution(format!(
                "the spec names the joints of part {} in two orders, {} and {}, and the robot \
                 names none, so one of them is not the robot's: name the joints on the robot's \
                 part",
                parts[part].path,
                given.join(", "),
                labels.join(", ")
            )));
        }
    }
    Ok(named)
}

/// Refuses a model whose values the robot's parts cannot be shown to read, or be read, as it
/// means them, naming everything open at once.
pub(super) fn agree(
    robot: &ParticipantId,
    parts: &[PartSpec],
    contract: &RobotContract,
    spec: Option<&ModelSpec>,
) -> Result<()> {
    let Some(spec) = spec else {
        return Ok(());
    };
    let (mut open, mut lines) = (Vec::new(), Vec::new());
    for leaf in leaves(spec) {
        let Some(at) = leaf.bound(&contract.roles) else {
            continue;
        };
        let Some(part) = parts.iter().find(|p| p.path.as_str() == at.path) else {
            continue;
        };
        let place = format!("{} on {}:{}", at.role, robot, at.path);
        let mut checked = Open {
            leaf,
            at,
            part,
            allow: &spec.allow,
            unsaid: Vec::new(),
            wrong: Vec::new(),
        };
        let mut seen = Vec::new();
        for field in fields(at, part) {
            let Some(row) = meaning::row(&part.kind, field, at.mode.as_deref()) else {
                checked.wrong.push(format!(
                    "nothing is known of what {field} of a {} part means",
                    part.kind
                ));
                continue;
            };
            for aspect in Aspect::ALL {
                let asked = matches!(row.rule(aspect), Rule::Proven | Rule::IfStated);
                if asked && !seen.contains(&aspect) {
                    seen.push(aspect);
                    checked.check(aspect);
                }
            }
        }
        if part.kind == "pose" && !at.path.ends_with(TCP) && checked.leaf.get("part").is_none() {
            checked.wrong.push(format!(
                "that part's path does not end in {TCP}, so it may not be the end effector: name \
                 it (part={:?}) if it is",
                at.name.as_deref().unwrap_or(&at.path)
            ));
        }
        let Open {
            leaf,
            unsaid,
            mut wrong,
            ..
        } = checked;
        if !unsaid.is_empty() {
            wrong.insert(0, format!("the spec does not state {}", unsaid.join(", ")));
            lines.push(leaf.written());
        }
        if !wrong.is_empty() {
            open.push(format!("- {place}: {}", wrong.join("; ")));
        }
    }
    if open.is_empty() {
        return Ok(());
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

/// What nothing checks of the parts a run reads or commands, one line a part, to warn of before
/// the run takes the robot. `reads` is `None` when the model reads every part.
pub(super) fn unproven(
    robot: &ParticipantId,
    parts: &[PartSpec],
    contract: &RobotContract,
    spec: Option<&ModelSpec>,
    reads: impl Fn(&str, Option<&str>) -> bool,
) -> Vec<String> {
    let Some(spec) = spec else {
        let taken = contract.roles.iter().filter_map(|r| {
            let mode = r.mode.as_ref()?;
            Some(format!("{} ({}, {mode})", r.path, r.kind))
        });
        let mut taken: Vec<String> = taken.collect();
        taken.dedup();
        return vec![format!(
            "the model has no spec, so its actions go to robot {robot}'s {} as they are, in the \
             robot's own units and order: nothing checks that it means them so. Give the model a \
             spec, and the run checks both",
            taken.join(", ")
        )];
    };
    let leaves = leaves(spec);
    let mut lines = Vec::new();
    for part in parts {
        let entry = crate::lockstep::robot_env::dotted(part.path.as_str());
        let mut gaps: Vec<Gap> = Vec::new();
        let mut order = false;
        let roles = contract
            .roles
            .iter()
            .filter(|r| r.path == part.path.as_str());
        let mut roles: Vec<&PartRole> = roles
            .filter(|r| r.mode.is_some() || reads(&r.entry, r.field))
            .collect();
        roles.sort_by_key(|r| r.mode.is_none());
        for at in &roles {
            for field in fields(at, part) {
                let Some(row) = meaning::row(&part.kind, field, at.mode.as_deref()) else {
                    continue;
                };
                for aspect in Aspect::ALL {
                    match row.rule(aspect) {
                        Rule::Said(gap) if !gaps.contains(&gap) => gaps.push(gap),
                        Rule::Proven if aspect == Aspect::Order => {
                            let leaf = leaves.iter().find(|leaf| {
                                leaf.bound(&contract.roles)
                                    .is_some_and(|b| std::ptr::eq(b, *at))
                            });
                            let partial = leaf.is_some_and(|l| l.partial(part.names.len()));
                            order |= part.names.is_empty() || partial;
                        }
                        _ => {}
                    }
                }
            }
        }
        // A field no role reads reaches only a function of the model's own.
        let own = part.fields.iter().filter(|field| {
            let of = (part.fields.len() > 1).then_some(field.name.as_str());
            let covered = roles
                .iter()
                .any(|r| r.mode.is_none() && fields(r, part).contains(&field.name.as_str()));
            !covered && reads(&entry, of)
        });
        let own: Vec<String> = own
            .filter(|f| meaning::row(&part.kind, &f.name, None).is_none_or(meaning::Row::counts))
            .map(|f| match f.unit.is_empty() {
                true => f.name.clone(),
                false => format!("{} in {}", f.name, f.unit),
            })
            .collect();
        let place = format!("{robot}:{} ({})", part.path, part.kind);
        if order {
            let named = match part.names.is_empty() {
                true => "the robot names none of its joints. Name them on the part and in the \
                         spec's labels, in each one's own order, and the run checks them"
                    .to_string(),
                false => format!(
                    "the spec reads some of its joints by number, and the robot's order is {}. \
                     Compare the two",
                    part.names.join(", ")
                ),
            };
            lines.push(format!(
                "{place}: nothing checks its joint order, because {named}"
            ));
        }
        if !gaps.is_empty() {
            let point = match part.kind.as_str() {
                "pose" => format!(
                    ", which is the pose of {:?}",
                    part.attrs.get(CHILD).map_or("", String::as_str)
                ),
                _ => String::new(),
            };
            let whats: Vec<&str> = gaps.iter().map(|gap| gap.what).collect();
            let remedies: Vec<String> = gaps.iter().map(|gap| sentence(gap.remedy)).collect();
            lines.push(format!(
                "{place}{point}: nothing checks {}. {}",
                whats.join(", or "),
                remedies.join(" ")
            ));
        }
        if !own.is_empty() {
            lines.push(format!(
                "{place}: a function of the model's own reads {}, and nothing checks what it takes \
                 them to mean. Check it against the part's declaration.",
                own.join(", ")
            ));
        }
    }
    lines
}

fn sentence(text: &str) -> String {
    let mut chars = text.chars();
    let first = chars.next().map(char::to_uppercase);
    first
        .into_iter()
        .flatten()
        .chain(chars)
        .chain(['.'])
        .collect()
}
