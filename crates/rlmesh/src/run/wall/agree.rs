//! Whether a model's spec and a robot's parts mean the same by their values.

use rlmesh_adapters::v1::{FRAMES, ModelLeaf, ModelSpec, RotationEncoding, SpaceView};
use rlmesh_session::spec::Projection;
use rlmesh_session::spec::normalise::attrs::CHILD;
use rlmesh_session::wire::{FieldSpec, PartSpec, ParticipantId};
use serde_json::{Value as Json, json};

use super::finished::{self, Built, FLIP_GRIPPER, Leaf, leaves, literal, pair, shown};
use super::meaning::{self, Aspect, Gap, Rule};
use crate::lockstep::part_roles::TCP;
use crate::lockstep::robot_env::{FRAME_HELP, PartRole, RobotContract};
use crate::{Error, Result};

pub(super) struct Bound<'a> {
    pub(super) leaf: Leaf,
    pub(super) at: &'a PartRole,
    pub(super) part: &'a PartSpec,
    names: Vec<String>,
    sent: usize,
    order: Vec<usize>,
}

fn names(at: &PartRole, part: &PartSpec) -> Vec<String> {
    let stated = at.states.get("labels").and_then(Json::as_array);
    match stated {
        Some(names) => names
            .iter()
            .filter_map(|n| n.as_str().map(String::from))
            .collect(),
        None => part.names.clone(),
    }
}

fn jointed(kind: &str) -> bool {
    matches!(kind, "joints" | "hand")
}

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
        let names = names(at, part);
        let order = order(&leaf, &names, sent);
        Some(Bound {
            leaf,
            at,
            part,
            names,
            sent,
            order,
        })
    });
    bound.collect()
}

impl Bound<'_> {
    fn robot(&self, key: &str) -> Option<&Json> {
        self.at.states.get(key).filter(|value| !value.is_null())
    }

    fn width(&self) -> usize {
        self.leaf.width(&self.order, self.sent)
    }

    fn name(&self, i: usize, robot: bool) -> String {
        let own = self.leaf.labels().filter(|_| !robot);
        let name = match own {
            Some(own) => own.get(i).map(|name| (*name).to_string()),
            None => self.names.get(i).cloned(),
        };
        name.unwrap_or(format!("element {i}"))
    }

    fn of(&self, i: usize, robot: bool) -> String {
        match self.width() {
            1 => String::new(),
            _ => format!(" for {}", self.name(i, robot)),
        }
    }

    fn partial(&self) -> bool {
        self.leaf.get("index").is_some() || !self.leaf.commands() && self.order.len() < self.sent
    }

    fn once(&self) -> Leaf {
        match self.part.kind.as_str() {
            "gripper" => self.leaf.gripper_once(),
            _ => self.leaf.unmapped(self.robot("unit").is_some()),
        }
    }

    fn tried(&self, built: &Built<'_>) -> Option<finished::Astray> {
        if self.part.kind == "gripper" {
            return finished::gripper(built, &self.leaf, self.width());
        }
        // A part with no measure takes the model's numbers as they are, whatever they count.
        let counted = self.leaf.in_units_of(1.0);
        let leaf = match self.robot("unit") {
            Some(_) => &self.leaf,
            None => &counted,
        };
        finished::measured(built, leaf, self.encoding(), &self.order, self.sent)
    }

    fn encoding(&self) -> Option<&str> {
        self.robot("encoding").and_then(Json::as_str)
    }

    fn field(&self, element: usize) -> Option<&FieldSpec> {
        self.field_at(self.order.iter().position(|from| *from == element)?)
    }

    /// The field that holds the robot's own number `at`.
    fn field_at(&self, mut at: usize) -> Option<&FieldSpec> {
        let named = fields(self.at, self.part);
        let mut each = fields_of(self.at, self.part).iter();
        each.find(|f| {
            let of = f.elements().unwrap_or(0) as usize;
            let here = named.contains(&f.name.as_str());
            if here && at < of {
                return true;
            }
            at -= if here { of } else { 0 };
            false
        })
    }

    fn too_far(&self) -> Option<(usize, f64, &'static str)> {
        let mode = self.at.mode.as_deref()?;
        if !matches!(mode, "position" | "absolute" | "delta") || self.part.kind == "gripper" {
            return None;
        }
        let slopes = self.leaf.measured(self.width()).slope;
        slopes.into_iter().enumerate().find_map(|(i, slope)| {
            let (unit, most) = match given(self.part, self.field(i)?) {
                "rad" => ("rad", std::f64::consts::TAU * 1.001),
                "m" => ("m", 10.0),
                _ => return None,
            };
            (slope.abs() > most).then_some((i, slope, unit))
        })
    }

    fn copied(&self) -> Option<Leaf> {
        let (_, _, unit) = self.too_far()?;
        let own = self.leaf.own(self.width());
        if own.slope.iter().all(|slope| slope.abs() <= 1.0) {
            return None;
        }
        let small = if unit == "rad" { DEGREE } else { 0.001 };
        let leaf = self.leaf.in_units_of(small);
        let slopes = leaf.measured(self.width()).slope;
        let most = if unit == "rad" {
            std::f64::consts::TAU
        } else {
            10.0
        };
        slopes.iter().all(|s| s.abs() <= most).then_some(leaf)
    }
}

const DEGREE: f64 = 0.0174533;

fn given<'p>(part: &PartSpec, field: &'p FieldSpec) -> &'p str {
    use rlmesh_session::spec::{Kind, kinds};
    if !field.rotation.is_empty() {
        return if has_angles(&field.rotation) {
            "rad"
        } else {
            ""
        };
    }
    let kind = Kind::parse(&part.kind).ok();
    let si = kind.map(|kind| kinds::quantity(kind, &field.name, &field.unit).si());
    si.filter(|si| !si.is_empty()).unwrap_or(&field.unit)
}

fn has_angles(encoding: &str) -> bool {
    matches!(encoding, "axis_angle" | "euler_xyz")
}

fn unit_name(at: &PartRole, part: &PartSpec) -> String {
    let named = fields(at, part);
    let read = fields_of(at, part).iter();
    let mut units: Vec<&str> = read
        .filter(|f| named.contains(&f.name.as_str()))
        .map(|f| match f.rotation.is_empty() {
            true => given(part, f),
            false => "rad",
        })
        .collect();
    units.dedup();
    let words = units.into_iter().map(|unit| match unit {
        "rad" => "radians",
        "m" => "metres",
        other => other,
    });
    words.collect::<Vec<_>>().join(" and ")
}

struct Open<'a> {
    bound: Bound<'a>,
    unsaid: Vec<String>,
    wrong: Vec<String>,
    righted: bool,
}

impl Open<'_> {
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
            // The adapter compares encodings, and the clock or the spec's timing gives the rate.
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
        let (unit, mut means) = match self.bound.copied().and_then(|leaf| leaf.number("unit")) {
            Some(unit) => (
                unit,
                format!("{unit} if the spec's own scale gives them so; 1.0 on the robot, {name}"),
            ),
            None => (1.0, format!("1.0 on the robot, {name}")),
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
        if self.bound.part.kind != "gripper" {
            return;
        }
        if let Some((threshold, (low, high))) = self.bound.leaf.threshold_alone() {
            self.righted = true;
            return self.wrong.push(format!(
                "its threshold {threshold} beside its range ({low}, {high}) can be read as one of \
                 the model's own values or as a part of the way from closed to open. Leave the \
                 range out, and the threshold is one of the model's own values: the gripper \
                 switches there"
            ));
        }
        let binary = self.bound.leaf.is("binary");
        let ranged = self.bound.leaf.get("range").is_some();
        let own = self.bound.leaf.corrections();
        if binary && ranged && own.iter().any(|key| ["scale", "offset"].contains(key)) {
            self.righted = true;
            return self.wrong.push(
                "it is binary and splits at the middle of its range, so its scale and offset \
                 change nothing: leave them out, or leave the range out and give a threshold"
                    .into(),
            );
        }
        if ranged || binary && self.bound.leaf.get("threshold").is_some() {
            return;
        }
        let splits = match binary {
            true => "it is binary, and splits at the middle of its own range: ",
            false => "",
        };
        let range = format!("range ({splits}0 closed to 1 open on the robot)");
        self.unsaid.push(range);
    }

    fn scaled_quaternion(&mut self) {
        let Some(own) = self.bound.quaternion() else {
            return;
        };
        let scale = self.bound.leaf.own(self.bound.numbers()).slope;
        let is = |slope: &f64, sign| finished::near(*slope, sign);
        let all = |sign| scale.iter().all(|slope| is(slope, sign));
        let whole = scale.len() == 4;
        if self.bound.leaf.commands() || all(1.0) || whole && all(-1.0) {
            return;
        }
        if !scale.iter().all(|slope| is(slope, 1.0) || is(slope, -1.0)) {
            self.wrong.push(format!(
                "its scale changes the size of numbers of the {own} the model reads, and those of \
                 a rotation have length 1: leave the scale out"
            ));
            self.bound.leaf.json.remove("scale");
            self.bound.leaf.json.remove("axis_scale");
            self.righted = true;
            return;
        }
        if !whole {
            return self.wrong.push(format!(
                "its scale changes the sign of only the part of the {own} that the model reads, \
                 which is not the same rotation: read all four numbers, or leave the scale out"
            ));
        }
        // The real part against the other three.
        let real = scale[if own == "quat_wxyz" { 0 } else { 3 }];
        let against = scale.iter().filter(|slope| !is(slope, real)).count();
        let turn = match against {
            3 => "the inverse rotation",
            _ => "another rotation",
        };
        self.wrong.push(format!(
            "its scale changes the sign of some numbers of the {own} the model reads and not of \
             all, which makes it {turn}, and the run does not check that the model was trained on \
             it. If it was, leave the scale out and turn it in an encoding of the spec's own, a \
             CustomEncoding, which the run then names"
        ));
    }

    fn unmatched(&mut self) {
        let kind = self.bound.part.kind.clone();
        let unit = self.bound.leaf.number("unit");
        if let Some(unit) = unit.filter(|_| self.bound.robot("unit").is_none()) {
            let field = field_of(self.bound.at, self.bound.part);
            let declared = field.map(|f| f.unit.clone()).unwrap_or_default();
            let size = size_of(&declared);
            if !size.is_some_and(|size| finished::near(size, unit)) {
                self.wrong.push(match size {
                    Some(size) => format!(
                        "its unit is {unit} and the part gives {declared} ({}), and nothing \
                         converts one into the other on a {kind} part: write that as scale",
                        shown(size)
                    ),
                    None if declared.is_empty() => {
                        format!("its unit is {unit} and the {kind} part has none: leave it out")
                    }
                    None => format!(
                        "its unit is {unit} and the part's is {declared:?}, which a spec has no \
                         number for: leave it out"
                    ),
                });
            }
        }
        for key in ["frame", "reference"] {
            let stated = self.bound.leaf.text(key).map(String::from);
            if let Some(own) = stated.filter(|_| self.bound.robot(key).is_none()) {
                let declared = self.bound.part.frame.as_str();
                // The rule of a frame says this of a part that must have one.
                let said = self.wrong.iter().any(|w| w.contains(key));
                if !said && !(key == "frame" && FRAMES.contains(&declared)) {
                    self.wrong.push(format!(
                        "its {key} is {own:?} and the {kind} part states none, so nothing can \
                         check it: leave it out, or have the robot's part state it"
                    ));
                }
            }
        }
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
                let meaning::Gap { what, remedy } = meaning::STEPS;
                let steps = match self.bound.at.role.ends_with("rot") {
                    true => String::new(),
                    false => format!(". That means {what}: {remedy}"),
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
        let names = self.bound.names.clone();
        let robot = jointed(&self.bound.part.kind);
        let Some(own) = self.bound.leaf.labels() else {
            if robot && !names.is_empty() && !self.bound.partial() {
                let means = format!("the robot's order is {}", names.join(", "));
                self.unsaid("labels", json!(names), &means);
            }
            return;
        };
        // Joints the robot does not name take the spec's names, which is said later.
        if robot {
            return;
        }
        if names.is_empty() {
            let why = match self.bound.leaf.encoding(self.bound.encoding()) {
                Some(encoding) => format!("{encoding} has an order of its own"),
                None => "the part names none of its values".into(),
            };
            return self.wrong.push(format!(
                "its labels order nothing, because {why}: leave them out"
            ));
        }
        if let Some(unknown) = own.iter().find(|name| !names.iter().any(|n| n == *name)) {
            self.wrong.push(format!(
                "its labels name {unknown:?}, and the part's values are {}",
                names.join(", ")
            ));
        }
    }
}

fn fields_of<'p>(at: &PartRole, part: &'p PartSpec) -> &'p [FieldSpec] {
    let command = part.command.as_ref().filter(|_| at.mode.is_some());
    command.map_or(&part.fields, |command| &command.fields)
}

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

fn frame_axes(frame: &str) -> &'static str {
    match frame {
        "robot_base" => ", at the robot's base: x forward, y left, z up",
        "tool" => ", at the end effector, turning with it",
        "world" => ", fixed in the room",
        _ => "",
    }
}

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

fn size_of(unit: &str) -> Option<f64> {
    use rlmesh_session::spec::units::{Quantity, to_si};
    let quantities = [
        Quantity::Angle,
        Quantity::Length,
        Quantity::AngularVelocity,
        Quantity::LinearVelocity,
        Quantity::Acceleration,
        Quantity::Force,
        Quantity::Torque,
    ];
    let mut known = quantities.into_iter().filter(|q| q.accepts(unit));
    known.find_map(|q| to_si(q, unit, 1.0))
}

fn field_of<'p>(at: &PartRole, part: &'p PartSpec) -> Option<&'p FieldSpec> {
    let first = *fields(at, part).first()?;
    fields_of(at, part).iter().find(|field| field.name == first)
}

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
        let unnamed = jointed(&bound.part.kind) && bound.part.names.is_empty();
        let Some(labels) = bound.leaf.labels().filter(|_| unnamed) else {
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

#[derive(Default)]
struct Refusal {
    open: Vec<String>,
    lines: Vec<String>,
    words: Vec<&'static str>,
}

impl Refusal {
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
            righted: false,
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
                let rule = row.rule(aspect);
                let asked = matches!(rule, Rule::Proven | Rule::Ordered | Rule::IfStated);
                if asked && !seen.contains(&aspect) {
                    seen.push(aspect);
                    checked.check(aspect);
                }
            }
        }
        if !seen.contains(&Aspect::Order) {
            checked.check(Aspect::Order);
        }
        checked.scaled_quaternion();
        checked.unmatched();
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
            righted,
        } = checked;
        if !unsaid.is_empty() || righted {
            refusal.line(&bound.once(), &spec.allow);
        }
        if !unsaid.is_empty() {
            wrong.insert(0, format!("the spec does not state {}", unsaid.join(", ")));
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

fn arrives(
    robot: &ParticipantId,
    parts: &[PartSpec],
    contract: &RobotContract,
    spec: &ModelSpec,
) -> Result<()> {
    let mut whole = spec.clone();
    whole.allow = Projection::ALL.iter().map(|p| p.name().into()).collect();
    let env = &contract.contract;
    let tags = crate::lockstep::map::contract_tags(env).ok().flatten().ok_or_else(|| {
        Error::adapter_resolution(format!(
            "robot {robot}'s parts do not hold together as roles, so nothing a spec says of them \
             can be checked"
        ))
    })?.0;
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
        let measures = bound.robot("unit").is_some();
        if !gripper && !measures {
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
                continue;
            }
        }
        let name = match gripper {
            true => ", 0 closed to 1 open".into(),
            false => match unit_name(at, bound.part) {
                name if name.is_empty() => name,
                name => format!(" {name}"),
            },
        };
        let astray = bound.tried(&built);
        if let Some((element, far, unit)) = bound.too_far() {
            let of = bound.of(element, false);
            refusal.open.push(format!(
                "{place}: 1.0 from the model is {}{of}, and no robot is told that far at once. A \
                 spec's unit is on the robot's side of its own scale and offset, and the run \
                 converts to the robot's units itself: a scale that was copied from a robot in \
                 degrees or millimetres belongs with that unit",
                pictured(far, unit)
            ));
            if let Some(line) = bound.copied() {
                refusal.line(&line, &spec.allow);
            }
            continue;
        }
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
        let its = bound.encoding();
        if let (Some(own), Some(its)) = (leaf.encoding(its), its)
            && own != its
        {
            refusal.open.push(format!(
                "{place}: the spec's rotation is {own} and the robot's is {its}, and a rotation is \
                 converted only from radians and with no scale, offset or range of the spec's own: \
                 have the model give radians with unit=1.0, or give the robot's encoding"
            ));
            continue;
        }
        let of = bound.of(astray.element, leaf.commands());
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
        let from = leaf.corrections().join(", ");
        refusal.open.push(match from.is_empty() {
            true => format!("{place}: {what}"),
            false => format!("{place}: {what}. That comes of its {from} together, so say it once"),
        });
        refusal.line(&bound.once(), &spec.allow);
    }
    refusal.error(robot, "The spec's lines would read", "")
}

pub(super) fn unproven(
    robot: &ParticipantId,
    parts: &[PartSpec],
    contract: &RobotContract,
    spec: Option<&ModelSpec>,
    reads: impl Fn(&str, Option<&str>) -> bool,
    chunk: u32,
    hz: f64,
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
    // First, because nothing else catches a scale that is wrong and looks right.
    let mut lines: Vec<String> = bound.iter().filter_map(|b| b.pictured(robot, hz)).collect();
    let mut functions = spec.input.leaves().into_iter();
    let functions = functions.any(|(_, leaf)| matches!(leaf, ModelLeaf::Custom(_)));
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
        // Only a function of the model's own meets a field that no role reads.
        let own = part.fields.iter().filter(|field| {
            let of = (part.fields.len() > 1).then_some(field.name.as_str());
            let covered = roles
                .iter()
                .any(|r| r.mode.is_none() && fields(r, part).contains(&field.name.as_str()));
            (!covered || functions && part.kind != "camera") && reads(&entry, of)
        });
        let own: Vec<String> = own
            .filter(|f| meaning::row(&part.kind, &f.name, None).is_none_or(meaning::Row::counts))
            .map(|f| match given(part, f) {
                "" if f.rotation.is_empty() => f.name.clone(),
                "" => format!("{} as {}", f.name, f.rotation),
                unit if unit == f.unit => format!("{} in {unit}", f.name),
                unit if f.unit.is_empty() => format!("{} in {unit}", f.name),
                unit => format!(
                    "{} in {unit}, not in the {} it is published in",
                    f.name, f.unit
                ),
            })
            .collect();
        let framed = match (part.kind.contains('/'), part.frame.as_str()) {
            (true, frame) if !frame.is_empty() => format!(", in frame {frame:?}"),
            _ => String::new(),
        };
        let place = format!("{robot}:{} ({}{framed})", part.path, part.kind);
        lines.extend(of().filter_map(|b| Some(format!("{place}: {}.", b.scaled()?))));
        let read = of().filter(|bound| !bound.leaf.commands());
        lines.extend(read.filter_map(|b| Some(format!("{place}: {}.", b.ordering()?))));
        lines.extend(of().filter_map(|bound| packed(&place, bound)));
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
                "{place}: a function of the model's own is given {}, and nothing checks what it \
                 takes them to mean. Check that against how the model was trained.",
                own.join(", ")
            ));
        }
    }
    lines
}

fn pictured(value: f64, unit: &str) -> String {
    match unit {
        "" => shown(value),
        "rad" => format!(
            "{} rad ({} degrees)",
            shown(value),
            tenth(value.to_degrees())
        ),
        "rad/s" => {
            let turned = tenth(value.to_degrees());
            format!("{} rad/s ({turned} degrees a second)", shown(value))
        }
        "m" if value.abs() < 1.0 => format!("{} m ({} mm)", shown(value), shown(value * 1e3)),
        _ => format!("{} {unit}", shown(value)),
    }
}

fn tenth(value: f64) -> f64 {
    (value * 10.0).round() / 10.0 + 0.0
}

impl Bound<'_> {
    fn pictured(&self, robot: &ParticipantId, hz: f64) -> Option<String> {
        let mode = self.at.mode.as_deref()?;
        let place = format!("{robot}:{} ({}, {mode})", self.at.path, self.part.kind);
        let leaf = &self.leaf;
        if self.part.kind == "gripper" {
            let opens = leaf.text("polarity") != Some("close");
            if let Some(split) = leaf.split() {
                let way = if opens { "above" } else { "below" };
                return Some(format!(
                    "{place}: the gripper opens {way} {} from the model, and closes otherwise.",
                    shown(split)
                ));
            }
            let (low, high) = pair(leaf.get("range")).filter(|r| *r != (0.0, 1.0) || !opens)?;
            let (shut, open) = if opens { (low, high) } else { (high, low) };
            return Some(format!(
                "{place}: the gripper is closed at {} from the model and open at {}.",
                shown(shut),
                shown(open)
            ));
        }
        let mut said = Vec::new();
        let measures = self.robot("unit").is_some();
        let line = if measures {
            leaf.clone()
        } else {
            leaf.in_units_of(1.0)
        };
        let line = line.measured(self.width());
        let each = |values: &[f64]| {
            let words = values.iter().enumerate().map(|(i, value)| {
                let unit = self.field(i).map_or("", |field| given(self.part, field));
                pictured(*value, unit)
            });
            let named = words
                .enumerate()
                .map(|(i, words)| (words, self.name(i, false)));
            grouped(named)
        };
        let plain = line.slope.iter().all(|slope| finished::near(*slope, 1.0));
        let offset = line.zero.iter().any(|zero| *zero != 0.0);
        if !plain || offset {
            let one: Vec<f64> = (0..line.slope.len())
                .map(|i| line.slope[i] + line.zero[i])
                .collect();
            let mut one = format!("1.0 from the model is {}", each(&one));
            if offset {
                one.push_str(&format!(", and 0 from it is {}", each(&line.zero)));
            }
            if mode == "delta" {
                one.push_str(&format!(", and it gives {} such steps a second", shown(hz)));
            }
            said.push(one);
        }
        if let (true, Some(range)) = (measures, leaf.get("range")) {
            let range = literal("range", range);
            said.push(format!(
                "its range {range} maps nothing, because its unit already says what its values are"
            ));
        }
        if let (Some(own), Some(its)) = (leaf.encoding(self.encoding()), self.encoding())
            && own != its
        {
            said.push(format!("its {own} rotation is sent as the robot's {its}"));
        }
        said.extend(self.ordering());
        (!said.is_empty()).then(|| format!("{place}: {}.", said.join("; ")))
    }

    /// How many the model reads, once a rotation is in its own encoding.
    fn numbers(&self) -> usize {
        let Some(encoding) = self.leaf.encoding(self.encoding()).and_then(rotation) else {
            return self.order.len();
        };
        let dims = encoding.dims() as usize;
        match (self.leaf.get("index"), self.leaf.number("dim")) {
            (Some(_), _) => 1,
            (None, Some(dim)) => dims.min(dim as usize),
            (None, None) => dims,
        }
    }

    /// What a reading's own scale makes of 1.0 from the robot.
    fn scaled(&self) -> Option<String> {
        // A quaternion with a scale is refused, or is the same rotation.
        let quiet = self.part.kind == "gripper" || self.quaternion().is_some();
        if self.leaf.commands() || quiet {
            return None;
        }
        let its = self.encoding();
        let own = self.leaf.encoding(its);
        let converts = own.is_some() && own != its;
        let width = self.numbers();
        let scale = self.leaf.own(width).slope;
        if scale.iter().all(|slope| finished::near(*slope, 1.0)) {
            return None;
        }
        let measured = match self.robot("unit") {
            Some(_) => self.leaf.measured(width),
            None => self.leaf.in_units_of(1.0).measured(width),
        };
        let one = |i: usize| {
            let unit = match own {
                Some(own) if has_angles(own) => "rad",
                Some(_) => "",
                None => self
                    .field_at(self.order[i])
                    .map_or("", |field| given(self.part, field)),
            };
            pictured(1.0, unit)
        };
        let name = |i: usize| {
            let labels = self.leaf.labels();
            let named = match labels {
                Some(own) => own.get(i).map(|name| (*name).to_string()),
                None if converts => None,
                None => self.names.get(self.order[i]).cloned(),
            };
            named.unwrap_or(format!("element {i}"))
        };
        let reads = |value: f64, i: usize| format!("{} for {}", shown(value), one(i));
        let ones = (0..width).map(|i| (reads(measured.slope[i] + measured.zero[i], i), name(i)));
        let mut said = format!("the model reads {}", grouped(ones));
        if measured.zero.iter().any(|zero| *zero != 0.0) {
            let zeros = (0..width).map(|i| (shown(measured.zero[i]), name(i)));
            said.push_str(&format!(", and {} for 0", grouped(zeros)));
        }
        Some(said)
    }

    fn quaternion(&self) -> Option<&str> {
        let own = self.leaf.encoding(self.encoding())?;
        let encoding = rotation(own)?;
        matches!(
            encoding,
            RotationEncoding::QuatXyzw | RotationEncoding::QuatWxyz
        )
        .then_some(own)
    }

    fn ordering(&self) -> Option<String> {
        if let Some(own) = self.leaf.labels() {
            let theirs = self.names.iter().map(String::as_str);
            let theirs: Vec<&str> = theirs.filter(|name| own.contains(name)).collect();
            return (!theirs.is_empty() && own != theirs).then(|| {
                format!(
                    "its numbers are {}, as the spec's labels say, and the robot's order is {}: \
                     each goes by its name",
                    own.join(", "),
                    self.names.join(", ")
                )
            });
        }
        if jointed(&self.part.kind) || self.names.len() < 2 || plain(&self.names) {
            return None;
        }
        Some(format!(
            "its numbers are {}, in that order, unless the spec's labels name another",
            self.names.join(", ")
        ))
    }
}

fn grouped(each: impl Iterator<Item = (String, String)>) -> String {
    let mut groups: Vec<(String, Vec<String>)> = Vec::new();
    for (words, name) in each {
        match groups.iter_mut().find(|(w, _)| *w == words) {
            Some((_, names)) => names.push(name),
            None => groups.push((words, vec![name])),
        }
    }
    match groups.as_slice() {
        [(words, _)] => words.clone(),
        _ => groups
            .iter()
            .map(|(words, names)| format!("{words} of {}", names.join(" and ")))
            .collect::<Vec<_>>()
            .join(", "),
    }
}

fn rotation(encoding: &str) -> Option<RotationEncoding> {
    serde_json::from_value(json!(encoding)).ok()
}

/// `vx, vy, vz`, and not `vx, vy, wz`.
pub(super) fn plain<N: AsRef<str>>(names: &[N]) -> bool {
    let of = names.first().and_then(|n| n.as_ref().strip_suffix('x'));
    let axes = ["x", "y", "z"].iter();
    names.len() == 3
        && names
            .iter()
            .zip(axes)
            .all(|(name, axis)| of.is_some() && name.as_ref().strip_suffix(axis) == of)
}

fn packed(place: &str, bound: &Bound<'_>) -> Option<String> {
    let own = bound.leaf.packed_by()?;
    let role = bound.leaf.text("role").unwrap_or_default();
    Some(format!(
        "{place}: the spec's own {own:?} packs the rotation of {role}, and nothing tries that \
         function. Put a turn you know through it, both ways, and compare."
    ))
}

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
        .filter(|f| command.limit(&f.name).is_none())
        // An absolute orientation has none to declare.
        .filter(|f| f.rotation.is_empty() || command.is_delta());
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

#[cfg(test)]
pub(super) fn astray(
    spec: &ModelSpec,
    contract: &RobotContract,
    parts: &[PartSpec],
    plan: &rlmesh_adapters::v1::ResolvedAdapter,
) -> bool {
    bindings(spec, contract, parts).iter().any(|bound| {
        Built::of(plan, &bound.leaf).is_some_and(|built| bound.tried(&built).is_some())
    })
}
