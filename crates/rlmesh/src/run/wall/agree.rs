//! Whether a model's spec and a robot's parts mean the same by their values, by the rows of
//! [`meaning`](super::meaning). What only one of them states is refused, for a command and for a
//! reading alike: the policy steers the robot by both.

use rlmesh_adapters::v1::{FRAMES, ModelSpec, SpaceView};
use rlmesh_session::spec::Projection;
use rlmesh_session::spec::normalise::attrs::CHILD;
use rlmesh_session::wire::{FieldSpec, PartSpec, ParticipantId};
use serde_json::{Value as Json, json};

use super::finished::{self, Built, FLIP_GRIPPER, Leaf, leaves, literal, pair, shown};
use super::meaning::{self, Aspect, Gap, Rule};
use crate::lockstep::part_roles::TCP;
use crate::lockstep::robot_env::{FRAME_HELP, PartRole, RobotContract};
use crate::{Error, Result};

/// What a chunk of deltas is played as.
const STEPS: &str = "each action of a chunk is one step, added to the one before it. If the model \
     measures a chunk from the pose it began at, have it take the differences first";

/// A leaf of the spec and the robot's part it reads or commands.
pub(super) struct Bound<'a> {
    pub(super) leaf: Leaf,
    pub(super) at: &'a PartRole,
    pub(super) part: &'a PartSpec,
    /// How many values the sender gives at once.
    sent: usize,
    /// For each value that arrives, the one of the sender's it comes from.
    order: Vec<usize>,
}

/// Each leaf of `spec` that binds to one of `parts`.
fn bindings<'a>(
    spec: &ModelSpec,
    contract: &'a RobotContract,
    parts: &'a [PartSpec],
) -> Vec<Bound<'a>> {
    let bound = leaves(spec).into_iter().filter_map(|leaf| {
        let mut given = contract.roles.iter().filter(|r| {
            r.mode.is_some() == leaf.commands() && Some(r.role.as_str()) == leaf.text("role")
        });
        let named = |r: &&PartRole| r.name.as_deref() == leaf.text("part");
        let at = match given.clone().count() {
            1 => given.next()?,
            _ => given.find(named)?,
        };
        let part = parts.iter().find(|p| p.path.as_str() == at.path)?;
        let named = fields(at, part);
        let read = fields_of(at, part).iter();
        let read = read.filter(|f| named.contains(&f.name.as_str()));
        let sent = read.filter_map(FieldSpec::elements).sum::<u64>() as usize;
        let order = order(&leaf, &part.names, sent);
        Some(Bound {
            leaf,
            at,
            part,
            sent,
            order,
        })
    });
    bound.collect()
}

impl Bound<'_> {
    /// What the robot states under `key`.
    fn robot(&self, key: &str) -> Option<&Json> {
        self.at.states.get(key).filter(|value| !value.is_null())
    }

    /// How many of the model's own elements the leaf is.
    fn width(&self) -> usize {
        match self.leaf.commands() {
            true => self.sent,
            false => self.order.len(),
        }
    }

    /// The name of the `i`th value on `side`: the robot's (`true`) or the model's own.
    fn name(&self, i: usize, robot: bool) -> String {
        let own = self.leaf.labels().filter(|_| !robot);
        let name = match own {
            Some(own) => own.get(i).map(|name| (*name).to_string()),
            None => self.part.names.get(i).cloned(),
        };
        name.unwrap_or(format!("element {i}"))
    }

    /// Whether it reads less than the whole part, which `labels` cannot say.
    fn partial(&self) -> bool {
        self.leaf.get("index").is_some() || !self.leaf.commands() && self.order.len() < self.sent
    }

    /// The leaf with what it says of its numbers said once.
    fn once(&self) -> Leaf {
        match self.part.kind.as_str() {
            "gripper" => self.leaf.gripper_once(),
            _ if self.robot("unit").is_some() => self.leaf.measured_once(self.width()),
            _ => self.leaf.clone(),
        }
    }
}

/// Whether a rotation in `encoding` is angles, which have a unit.
fn has_angles(encoding: &str) -> bool {
    matches!(encoding, "axis_angle" | "euler_xyz")
}

/// The SI name of what `role`'s values measure, for a refusal.
fn unit_name(at: &PartRole, part: &PartSpec) -> &'static str {
    use rlmesh_session::spec::{Kind, kinds};
    let fields = fields_of(at, part);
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
    bound: Bound<'a>,
    unsaid: Vec<String>,
    wrong: Vec<String>,
}

impl Open<'_> {
    /// Notes that the spec does not state `key`, and fills it in with the robot's `value`.
    fn unsaid(&mut self, key: &str, value: Json, means: &str) {
        self.unsaid.push(format!("{key} ({means})"));
        self.bound.leaf.json.insert(key.into(), value);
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
            Aspect::Encoding | Aspect::Rate | Aspect::Zero | Aspect::Point | Aspect::Step => {}
        }
    }

    fn unit(&mut self) {
        let own = self.bound.leaf.text("encoding");
        if self.bound.robot("unit").is_none()
            || self.bound.leaf.number("unit").is_some()
            || own.is_some_and(|e| !has_angles(e))
        {
            return;
        }
        let name = unit_name(self.bound.at, self.bound.part);
        let unit = self.bound.leaf.own_unit(self.bound.width());
        let mut means = match unit == 1.0 {
            true => format!("1.0 on the robot, {name}"),
            false => format!("{} through the spec's own scale, in {name}", shown(unit)),
        };
        if self.bound.leaf.get("range").is_some() {
            means.push_str("; its range is not mapped onto the robot's limits");
        }
        self.unsaid("unit", json!(unit), &means);
    }

    fn polarity(&mut self) {
        if self.bound.robot("polarity").is_none() && self.bound.leaf.text("polarity").is_some() {
            return self.wrong.push(
                "the part does not say which way it opens, so the spec's polarity converts \
                 nothing: leave it out, and if the model's value falls as the part's rises, put -1 \
                 into the spec's scale"
                    .into(),
            );
        }
        if self.bound.robot("polarity").is_some() && self.bound.leaf.text("polarity").is_none() {
            self.unsaid
                .push("polarity (\"open\" on the robot, 1 is open)".into());
        }
    }

    fn range(&mut self) {
        let split = self.bound.leaf.is("binary") && self.bound.leaf.get("threshold").is_some();
        if self.bound.part.kind != "gripper" || self.bound.leaf.get("range").is_some() || split {
            return;
        }
        let means = match self.bound.leaf.is("binary") {
            true => {
                "it is binary, and splits at the middle of its own range: 0 closed to 1 open on the robot"
            }
            false => "0 closed to 1 open on the robot",
        };
        self.unsaid.push(format!("range ({means})"));
    }

    fn frame(&mut self) {
        let own = self.bound.leaf.text("frame").map(str::to_string);
        let declared = self.bound.part.frame.as_str();
        if !FRAMES.contains(&declared) {
            // A kind of its own needs no frame, and one a spec has no word for is said.
            if self.bound.part.kind.contains('/') {
                return;
            }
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
        let Some(value) = self.bound.robot("reference").cloned() else {
            return;
        };
        let robot = value.as_str().unwrap_or_default().to_string();
        let added = match robot.as_str() {
            "target" => "the last commanded pose",
            _ => "the measured pose",
        };
        match self.bound.leaf.text("reference") {
            None => {
                let steps = match self.bound.at.role.ends_with("rot") {
                    true => String::new(),
                    false => format!("; {STEPS}"),
                };
                let means = format!("{robot:?} on the robot, added to {added}{steps}");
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
        let names = &self.bound.part.names;
        if names.is_empty() || self.bound.leaf.get("labels").is_some() || self.bound.partial() {
            return;
        }
        let means = format!("the robot's order is {}", names.join(", "));
        self.unsaid("labels", json!(names), &means);
    }
}

fn fields_of<'p>(at: &PartRole, part: &'p PartSpec) -> &'p [FieldSpec] {
    let command = part.command.as_ref().filter(|_| at.mode.is_some());
    command.map_or(&part.fields, |command| &command.fields)
}

/// For each value that arrives, the one of the sender's `sent` it comes from, on a part whose
/// elements are `names`.
fn order(leaf: &Leaf, names: &[String], sent: usize) -> Vec<usize> {
    let robot: Vec<&str> = names.iter().map(String::as_str).collect();
    let labels = leaf
        .labels()
        .filter(|own| own.len() == sent && robot.len() == sent);
    let own = labels.unwrap_or_else(|| robot.clone());
    let (from, to) = if leaf.commands() {
        (own, robot)
    } else {
        (robot, own)
    };
    let mut order: Vec<usize> = match to.len() == sent {
        true => to
            .iter()
            .filter_map(|name| from.iter().position(|n| n == name))
            .collect(),
        false => (0..sent).collect(),
    };
    let count = |key: &str| Some(leaf.get(key)?.as_u64()? as usize);
    if !leaf.commands() {
        order.truncate(
            count("index")
                .map(|i| i + 1)
                .or(count("dim"))
                .unwrap_or(sent),
        );
        order.drain(..count("index").unwrap_or(0).min(order.len()));
    }
    order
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
    let all = fields_of(at, part);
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
    for bound in spec
        .map(|spec| bindings(spec, contract, parts))
        .unwrap_or_default()
    {
        let Some(labels) = bound.leaf.labels().filter(|_| bound.part.names.is_empty()) else {
            continue;
        };
        let path = &bound.part.path;
        for part in named.iter_mut().filter(|part| part.path == *path) {
            if part.names.is_empty() {
                part.names = labels.iter().map(|name| (*name).into()).collect();
            } else if part.names != labels {
                return Err(Error::adapter_resolution(format!(
                    "the spec names the joints of part {path} in two orders, {} and {}, and the \
                     robot names none, so one of them is not the robot's: name the joints on the \
                     robot's part",
                    part.names.join(", "),
                    labels.join(", ")
                )));
            }
        }
    }
    Ok(named)
}

/// Everything open between a spec and a robot, and the spec's lines that would close it.
#[derive(Default)]
struct Refusal {
    open: Vec<String>,
    lines: Vec<String>,
    words: Vec<&'static str>,
}

impl Refusal {
    /// Adds a leaf's line, with the word of `allow` it needs.
    fn line(&mut self, line: &Leaf, allow: &[String]) {
        self.lines.push(line.written());
        let word = line.wants(allow);
        self.words
            .extend(word.filter(|word| !self.words.contains(word)));
    }

    fn error(self, robot: &ParticipantId, lines: &str, whose: &str) -> Result<()> {
        if self.open.is_empty() {
            return Ok(());
        }
        let mut text = format!(
            "robot {robot}: the run takes none of its parts, because the model's spec and the \
             robot are not shown to mean the same by these values, which decide where it \
             moves:\n{}",
            self.open.join("\n")
        );
        if !self.lines.is_empty() {
            let words: Vec<String> = self.words.iter().map(|w| format!("{w:?}")).collect();
            let words = match words.is_empty() {
                true => String::new(),
                false => format!("\nwith {} in its allow", words.join(" and ")),
            };
            text.push_str(&format!(
                "\n{lines}:\n    {}{words}\n{whose}Check each one against how the model was trained \
                 before you paste it: a wrong one passes this check and moves the robot wrongly.",
                self.lines.join("\n    ")
            ));
        }
        Err(Error::adapter_resolution(text))
    }
}

/// Refuses a model whose values the robot's `parts` cannot be shown to read, or be read, as it
/// means them, naming everything open at once: what one side leaves unsaid first, then what the
/// finished conversion makes of the spec's numbers. The parts it runs with, and their contract.
pub(super) fn agree(
    robot: &ParticipantId,
    parts: &[PartSpec],
    spec: Option<&ModelSpec>,
) -> Result<(Vec<PartSpec>, RobotContract)> {
    let contract = |parts: &[PartSpec]| {
        RobotContract::from_parts(robot.as_str(), parts, spec, None)
            .map_err(crate::env::client::lockstep_error)
    };
    let whole = contract(parts)?;
    let Some(spec) = spec else {
        return Ok((parts.to_vec(), whole));
    };
    said(robot, parts, &whole, spec)?;
    let named = named(parts, &whole, Some(spec))?;
    let whole = contract(&named)?;
    arrives(robot, &named, &whole, spec)?;
    Ok((named, whole))
}

/// Refuses what only one of the two sides says.
fn said(
    robot: &ParticipantId,
    parts: &[PartSpec],
    contract: &RobotContract,
    spec: &ModelSpec,
) -> Result<()> {
    let mut refusal = Refusal::default();
    for bound in bindings(spec, contract, parts) {
        let (at, part) = (bound.at, bound.part);
        let place = format!("{} on {}:{}", at.role, robot, at.path);
        let mut checked = Open {
            bound,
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
        if part.kind != "gripper" {
            checked.check(Aspect::Sign);
            if checked.bound.leaf.is("binary") {
                let why = "only a gripper is commanded by two levels: leave binary out";
                checked.wrong.push(why.into());
            }
        }
        if part.kind == "pose"
            && !at.path.ends_with(TCP)
            && checked.bound.leaf.get("part").is_none()
        {
            checked.wrong.push(format!(
                "that part's path does not end in {TCP}, so it may not be the end effector: name \
                 it (part={:?}) if it is",
                at.name.as_deref().unwrap_or(&at.path)
            ));
        }
        let Open {
            bound,
            unsaid,
            mut wrong,
        } = checked;
        if !unsaid.is_empty() {
            wrong.insert(0, format!("the spec does not state {}", unsaid.join(", ")));
            refusal.line(&bound.once(), &spec.allow);
        }
        if !wrong.is_empty() {
            refusal
                .open
                .push(format!("- {place}: {}", wrong.join("; ")));
        }
    }
    let lines = "With the robot's values filled in, the spec's lines read";
    refusal.error(
        robot,
        lines,
        "These are the robot's values, not the model's. ",
    )
}

/// Refuses what arrives as something else than the spec says it means, by putting values through
/// the plan the model's adapter builds, every conversion allowed.
fn arrives(
    robot: &ParticipantId,
    parts: &[PartSpec],
    contract: &RobotContract,
    spec: &ModelSpec,
) -> Result<()> {
    let mut whole = spec.clone();
    whole.allow = Projection::ALL.iter().map(|p| p.name().into()).collect();
    let env = &contract.contract;
    let tags = crate::lockstep::map::contract_tags(env).ok_or_else(|| {
        Error::adapter_resolution(format!(
            "robot {robot}'s parts do not hold together as roles, so nothing a spec says of them \
             can be checked"
        ))
    })?;
    let space = |space: &Option<rlmesh_spaces::SpaceSpec>| {
        SpaceView::from(
            space
                .as_ref()
                .unwrap_or(&rlmesh_spaces::SpaceSpec::default()),
        )
    };
    let (observation, action) = (space(&env.observation_space), space(&env.action_space));
    let plan = rlmesh_adapters::v1::resolve(&tags, &observation, &action, &whole, true)
        .map_err(|err| Error::adapter_resolution(err.to_string()))
        .map_err(|err| super::hinted(err, robot, contract, parts))?;
    let mut refusal = Refusal::default();
    for bound in bindings(spec, contract, parts) {
        let (leaf, at) = (&bound.leaf, bound.at);
        let Some(built) = Built::of(&plan, leaf) else {
            continue;
        };
        let place = format!("- {} on {}:{}", at.role, robot, at.path);
        let gripper = bound.part.kind == "gripper";
        if !gripper && bound.robot("unit").is_none() {
            let its = bound.robot("range");
            if let Some(own) = leaf.get("range").filter(|own| pair(Some(own)) != pair(its)) {
                refusal.open.push(format!(
                    "{place}: the spec's range is {} and the part's is {}, and only a gripper's \
                     range is mapped onto the robot's: write the mapping as scale and offset",
                    literal("range", own),
                    its.map_or("none".into(), |its| literal("range", its))
                ));
                let line = finished::unranged(&built, leaf, &bound.order, bound.sent);
                refusal.line(&line, &spec.allow);
            }
            continue;
        }
        let (astray, name) = match gripper {
            true => (
                finished::gripper(&built, leaf, bound.width()),
                ", 0 closed to 1 open".into(),
            ),
            false => (
                finished::measured(&built, leaf, &bound.order, bound.sent),
                format!(" {}", unit_name(at, bound.part)),
            ),
        };
        let Some(astray) = astray else {
            let used = built.used();
            if let Some(word) = used.filter(|word| !spec.allow.iter().any(|a| a == word)) {
                let why = match word {
                    FLIP_GRIPPER => {
                        "the spec's gripper value rises as it closes and the robot's as it opens"
                            .into()
                    }
                    _ => format!(
                        "one unit of the spec's is {} and the robot's is 1.0{name}",
                        leaf.number("unit").unwrap_or(1.0)
                    ),
                };
                refusal.open.push(format!(
                    "{place}: {why}: add {word:?} to the spec's allow and the run converts it"
                ));
            }
            continue;
        };
        if let (true, Some((own, its))) = (leaf.commands(), built.converts()) {
            refusal.open.push(format!(
                "{place}: the spec's rotation is {own} in units of {} and the robot's is {its}, \
                 and a rotation is converted only from radians: have the model give radians and \
                 state unit=1.0, or give the robot's encoding",
                leaf.number("unit").unwrap_or(1.0),
            ));
            continue;
        }
        let of = match bound.width() {
            1 => String::new(),
            _ => format!(" for {}", bound.name(astray.element, leaf.commands())),
        };
        let [value, arrives, means] = [astray.value, astray.arrives, astray.means].map(shown);
        let what = match leaf.commands() {
            true => format!(
                "{value} from the model{of} reaches the robot as {arrives}{name}, and the spec \
                 says it means {means}"
            ),
            false => format!(
                "{value}{name} at the robot{of} reaches the model as {arrives}, and the spec says \
                 it reads {means}"
            ),
        };
        refusal.open.push(format!(
            "{place}: {what}. That comes of its {} together, so say it once",
            leaf.corrections().join(", ")
        ));
        refusal.line(&bound.once(), &spec.allow);
    }
    refusal.error(robot, "The spec's lines that say it once read", "")
}

/// What nothing checks of the parts a run reads or commands, one line a part, to warn of before
/// the run takes the robot. `reads` is `None` when the model reads every part.
pub(super) fn unproven(
    robot: &ParticipantId,
    parts: &[PartSpec],
    contract: &RobotContract,
    spec: Option<&ModelSpec>,
    reads: impl Fn(&str, Option<&str>) -> bool,
    chunk: u32,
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
    let bound = bindings(spec, contract, parts);
    let mut lines = Vec::new();
    for part in parts {
        let entry = crate::lockstep::robot_env::dotted(part.path.as_str());
        let mut gaps: Vec<Gap> = Vec::new();
        let of = || bound.iter().filter(|b| std::ptr::eq(b.part, part));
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
                        Rule::Said(_) if aspect == Aspect::Step && chunk < 2 => {}
                        Rule::Said(gap) if !gaps.contains(&gap) => gaps.push(gap),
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
        let framed = match (part.kind.contains('/'), part.frame.as_str()) {
            (true, frame) if !frame.is_empty() => format!(", in frame {frame:?}"),
            _ => String::new(),
        };
        let place = format!("{robot}:{} ({}{framed})", part.path, part.kind);
        lines.extend(of().filter_map(|bound| own_sizes(&place, bound)));
        if part.command.is_some() && roles.iter().any(|r| r.mode.is_some()) {
            lines.extend(unlimited(&place, part));
        }
        let ordered = |f: &FieldSpec| {
            let row = meaning::row(&part.kind, &f.name, None);
            row.is_some_and(|row| row.rule(Aspect::Order) == Rule::Proven)
        };
        let joints = !roles.is_empty() && part.fields.iter().any(ordered);
        if joints && (part.names.is_empty() || of().any(Bound::partial)) {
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

/// What a scale list that gives each element a size of its own makes of one, in the part's unit:
/// a `unit` does not count it, so nothing proves it.
fn own_sizes(place: &str, bound: &Bound<'_>) -> Option<String> {
    let (leaf, at, part) = (&bound.leaf, bound.at, bound.part);
    let field = *fields(at, part).first()?;
    let field = fields_of(at, part).iter().find(|f| f.name == field)?;
    if bound.robot("unit").is_none() || !leaf.sizes_differ(bound.width()) {
        return None;
    }
    let one = crate::lockstep::part_space::to_si(part, field, 1.0).unwrap_or(1.0);
    let sizes = leaf.measured(bound.width()).slope.into_iter().enumerate();
    let sizes = sizes.map(|(i, slope)| {
        let size = if leaf.commands() { slope } else { 1.0 / slope };
        let name = bound.name(i, false);
        format!("{} {} of {name}", shown(size / one), field.unit)
    });
    let how = match leaf.commands() {
        true => "1.0 from the model is",
        false => "the model reads 1.0 for",
    };
    Some(format!(
        "{place}: {}. By the spec's scale list {}, {how} {}. {}.",
        meaning::SIZES.what,
        literal("", leaf.get("axis_scale")?),
        sizes.collect::<Vec<_>>().join(", "),
        meaning::SIZES.remedy
    ))
}

/// The commanded fields of `part` nothing bounds, and that a target is sent at once.
fn unlimited(place: &str, part: &PartSpec) -> Vec<String> {
    let Some(command) = &part.command else {
        return Vec::new();
    };
    // A gripper's kind bounds it, and the run holds it to that.
    if part.kind == "gripper" {
        return Vec::new();
    }
    let mut lines = Vec::new();
    let open = command
        .fields
        .iter()
        .filter(|f| command.limit(&f.name).is_none());
    let open: Vec<&str> = open.map(|f| f.name.as_str()).collect();
    if !open.is_empty() {
        lines.push(format!(
            "{place}: the part declares no limits for {}, so a value goes out however large it \
             is. Declare the part's limits, and the robot holds every command to them.",
            open.join(", ")
        ));
    }
    if matches!(command.mode.as_str(), "position" | "absolute") {
        lines.push(format!(
            "{place}: a target is sent as the model gives it, the first one at once and however \
             far it is from where the part is. Start the robot near where the model starts, and \
             bound its speed in the robot's controller."
        ));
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
