//! The finished conversion, checked before any lease: values put through the plan the model's
//! adapter built, against what the spec says of the model's own numbers. The meaning is worked out
//! here from the spec alone, so a mistake in the plan is not repeated in the check.
//!
//! - A value's `unit` is on the robot's side of the spec's own scale and offset: a command is
//!   `unit * (scale * value + offset)` of the robot's SI measure, and a reading is
//!   `scale * (measure / unit) + offset`.
//! - A gripper's means closed at one end of the range the spec states and open at the other.

use std::f64::consts::FRAC_PI_2;

use rlmesh_adapters::v1::{
    ActionPlan, ActionSegment, ModelLeaf, ModelSpec, ObsPlan, PartSource, ResolvedAdapter,
    StatePiece, StatePlan, convert_rotation,
};
use serde_json::{Map, Value as Json, json};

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

pub(super) const CONVERT_UNITS: &str = "convert_units";
pub(super) const FLIP_GRIPPER: &str = "flip_gripper";

/// One leaf of a spec that reads or commands a role: an `Actuator` or a `State`.
#[derive(Clone)]
pub(super) struct Leaf {
    pub(super) call: &'static str,
    pub(super) json: Map<String, Json>,
    /// Its place in the model's action, or its state input's plan and its piece in that.
    at: At,
}

#[derive(Clone, Copy)]
enum At {
    Action(u32),
    State(usize, usize),
}

/// `slope * value + zero`, for each element.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Affine {
    pub(super) slope: Vec<f64>,
    pub(super) zero: Vec<f64>,
}

impl Affine {
    fn at(&self, i: usize, value: f64) -> f64 {
        self.slope[i] * value + self.zero[i]
    }
}

pub(super) fn near(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-4 * a.abs().max(b.abs()).max(1e-3)
}

pub(super) fn pair(value: Option<&Json>) -> Option<(f64, f64)> {
    let value = value?.as_array()?;
    Some((value.first()?.as_f64()?, value.get(1)?.as_f64()?))
}

/// `value` to ten significant digits.
fn tidy(value: f64) -> f64 {
    format!("{value:.9e}").parse().unwrap_or(value) + 0.0
}

/// `value` as a sentence shows it.
pub(super) fn shown(value: f64) -> String {
    let text: f64 = format!("{value:.3e}").parse().unwrap_or(value);
    format!("{}", text + 0.0)
}

impl Leaf {
    fn of(call: &'static str, leaf: impl serde::Serialize, at: At) -> Option<Self> {
        match serde_json::to_value(leaf) {
            Ok(Json::Object(json)) => Some(Self { call, json, at }),
            Ok(Json::String(role)) => {
                let json = Map::from_iter([("role".to_string(), Json::String(role))]);
                Some(Self { call, json, at })
            }
            _ => None,
        }
    }

    pub(super) fn commands(&self) -> bool {
        matches!(self.at, At::Action(_))
    }

    /// How many of the model's own elements it is, where `sent` are given and `order` arrive.
    pub(super) fn width(&self, order: &[usize], sent: usize) -> usize {
        if self.commands() { sent } else { order.len() }
    }

    pub(super) fn get(&self, key: &str) -> Option<&Json> {
        self.json.get(key).filter(|value| !value.is_null())
    }

    pub(super) fn text(&self, key: &str) -> Option<&str> {
        self.get(key)?.as_str()
    }

    pub(super) fn number(&self, key: &str) -> Option<f64> {
        self.get(key)?.as_f64()
    }

    pub(super) fn is(&self, key: &str) -> bool {
        self.get(key).and_then(Json::as_bool) == Some(true)
    }

    pub(super) fn labels(&self) -> Option<Vec<&str>> {
        let labels = self.get("labels")?.as_array()?;
        Some(labels.iter().filter_map(Json::as_str).collect())
    }

    /// The spec's own scale and offset of each of `width` elements, `invert` a change of sign.
    pub(super) fn own(&self, width: usize) -> Affine {
        let list = |key: &str| -> Vec<f64> {
            let list = self.get(key).and_then(Json::as_array);
            list.map(|v| v.iter().filter_map(Json::as_f64).collect())
                .unwrap_or_default()
        };
        let (scales, offsets) = (list("axis_scale"), list("axis_offset"));
        let sign = if self.is("invert") { -1.0 } else { 1.0 };
        let (scale, offset) = (self.number("scale"), self.number("offset"));
        let each = |i: usize, one: Option<f64>, list: &[f64], default: f64| {
            one.or(list.get(i).copied()).unwrap_or(default)
        };
        Affine {
            slope: (0..width)
                .map(|i| sign * each(i, scale, &scales, 1.0))
                .collect(),
            zero: (0..width)
                .map(|i| sign * each(i, offset, &offsets, 0.0))
                .collect(),
        }
    }

    /// The keys that change its numbers, as an author writes them.
    pub(super) fn corrections(&self) -> Vec<&str> {
        let keys = [
            "scale",
            "axis_scale",
            "offset",
            "axis_offset",
            "invert",
            "range",
            "threshold",
        ];
        let set = keys
            .into_iter()
            .filter(|key| self.get(key).is_some_and(|v| v != false));
        set.map(|key| key.strip_prefix("axis_").unwrap_or(key))
            .collect()
    }

    /// What a value means: the robot's SI value of the model's for a command, the model's of the
    /// robot's for a reading.
    pub(super) fn measured(&self, width: usize) -> Affine {
        let own = self.own(width);
        let unit = self.number("unit").unwrap_or(1.0);
        match self.commands() {
            true => Affine {
                slope: own.slope.iter().map(|s| s * unit).collect(),
                zero: own.zero.iter().map(|o| o * unit).collect(),
            },
            false => Affine {
                slope: own.slope.iter().map(|s| s / unit).collect(),
                zero: own.zero,
            },
        }
    }

    /// The rotation encoding of the model's own numbers, for a robot that speaks `its`: a reading
    /// may accept several, and a packing of the spec's own is what it unpacks to.
    pub(super) fn encoding(&self, its: Option<&str>) -> Option<&str> {
        match self.get("encoding")? {
            Json::Array(accepted) => {
                let mut names = accepted.iter().filter_map(Json::as_str);
                let first = names.clone().next();
                names.find(|name| Some(*name) == its).or(first)
            }
            one => one.as_str().or_else(|| one.get("base")?.as_str()),
        }
    }

    /// The fixed turn it adds to a reading.
    fn turned(&self) -> Option<Quat> {
        let turn = self.get("post_rotate")?;
        let values = turn.get("value")?.as_array()?.iter();
        let values: Vec<f64> = values.filter_map(Json::as_f64).collect();
        let quat = convert_rotation(&values, turn.get("encoding")?.as_str()?, "quat_wxyz");
        quat.ok()?.try_into().ok()
    }

    /// The name of the function of the spec's own that packs its rotation.
    pub(super) fn packed_by(&self) -> Option<&str> {
        self.get("encoding")?.get("name")?.as_str()
    }

    fn set(&mut self, key: &str, each: &str, values: Vec<f64>, default: f64) {
        self.json.remove(key);
        self.json.remove(each);
        let values: Vec<f64> = values.into_iter().map(tidy).collect();
        let first = values.first().copied().unwrap_or(default);
        match values.iter().all(|v| *v == first) {
            true if first == default => None,
            true => self.json.insert(key.into(), json!(first)),
            false => self.json.insert(each.into(), json!(values)),
        };
    }

    /// The leaf with `affine` as its scale and offset, and neither a range nor an `invert`.
    fn with(&self, affine: Affine) -> Self {
        let mut leaf = self.clone();
        leaf.json.remove("range");
        leaf.json.remove("invert");
        leaf.set("scale", "axis_scale", affine.slope, 1.0);
        leaf.set("offset", "axis_offset", affine.zero, 0.0);
        leaf
    }

    /// The leaf with what maps nothing left out: a range, and a unit the part has none of.
    pub(super) fn unmapped(&self, measures: bool) -> Self {
        let mut leaf = self.clone();
        leaf.json.remove("range");
        if !measures {
            leaf.json.remove("unit");
        }
        leaf
    }

    /// Where a binary gripper's value splits, in the model's own numbers.
    pub(super) fn split(&self) -> Option<f64> {
        if !self.is("binary") {
            return None;
        }
        match (self.number("threshold"), pair(self.get("range"))) {
            (Some(threshold), _) => {
                let own = self.own(1);
                Some((threshold - own.zero[0]) / own.slope[0])
            }
            (None, range) => range.map(|(low, high)| (low + high) / 2.0),
        }
    }

    /// Takes the range out from beside a threshold and gives the threshold in the model's own
    /// numbers, when the two can be read in two ways: `None` when they cannot.
    pub(super) fn threshold_alone(&mut self) -> Option<(f64, (f64, f64))> {
        let threshold = self.number("threshold").filter(|_| self.is("binary"))?;
        let range = pair(self.get("range")).filter(|range| *range != (0.0, 1.0))?;
        let (low, high) = (range.0.min(range.1), range.0.max(range.1));
        // One the model never gives was written as a part of the way from closed to open.
        let own = match (low..=high).contains(&threshold) {
            true => threshold,
            false => low + threshold * (high - low),
        };
        self.json.remove("range");
        self.json.insert("threshold".into(), json!(tidy(own)));
        Some((threshold, range))
    }

    /// States its unit as `unit`.
    pub(super) fn in_units_of(&self, unit: f64) -> Self {
        let mut leaf = self.clone();
        leaf.json.insert("unit".into(), json!(unit));
        leaf
    }

    /// The leaf that says the same of a gripper once: its range and polarity, with the
    /// threshold in the units it is applied in.
    pub(super) fn gripper_once(&self) -> Self {
        let own = self.own(1);
        let (slope, mut zero) = (own.slope[0], own.zero[0]);
        if self.is("invert") && self.commands() {
            zero += 1.0;
        }
        let raw = |value: f64| (value - zero) / slope;
        let mut leaf = self.with(Affine {
            slope: vec![1.0],
            zero: vec![0.0],
        });
        let threshold = self.number("threshold").filter(|_| self.is("binary"));
        leaf.json.remove("threshold");
        let ends = pair(self.get("range")).unwrap_or(match self.commands() {
            true => (raw(0.0), raw(1.0)),
            false => (zero, slope + zero),
        });
        let (low, high) = (tidy(ends.0.min(ends.1)), tidy(ends.0.max(ends.1)));
        match (threshold.map(raw), self.get("range")) {
            (Some(split), None) => {
                leaf.json.insert("threshold".into(), json!(tidy(split)));
            }
            (split, _) => {
                leaf.json.insert("range".into(), json!([low, high]));
                // A threshold counts from closed to open, 0 to 1.
                if let Some(split) = split.filter(|split| *split > 0.0 && *split < 1.0) {
                    leaf.json.insert("threshold".into(), json!(tidy(split)));
                }
            }
        }
        if self.text("polarity").is_none() {
            let opens = if slope < 0.0 { "close" } else { "open" };
            leaf.json.insert("polarity".into(), json!(opens));
        }
        leaf
    }

    /// The word of the spec's `allow` it needs, when `allow` lacks it.
    pub(super) fn wants(&self, allow: &[String]) -> Option<&'static str> {
        let unit = self.number("unit").is_some_and(|unit| !near(unit, 1.0));
        let word = match self.text("polarity") {
            Some("close") => FLIP_GRIPPER,
            Some(_) => return None,
            None if unit => CONVERT_UNITS,
            None => return None,
        };
        (!allow.iter().any(|a| a == word)).then_some(word)
    }

    /// The leaf as its author writes it.
    pub(super) fn written(&self) -> String {
        let shown = |key: &str| {
            let value = self.json.get(key)?;
            let unset = match value {
                Json::Null | Json::Bool(false) => true,
                Json::Array(items) => items.is_empty(),
                _ => key == "fill" && value.as_f64() == Some(0.0),
            };
            let name = key.strip_prefix("axis_").unwrap_or(key);
            (!unset && key != "role").then(|| format!("{name}={}", literal(key, value)))
        };
        let known = KEYS.iter().filter_map(|key| shown(key));
        let others = self.json.keys().filter(|key| !KEYS.contains(&key.as_str()));
        let mut args = vec![format!("{:?}", self.text("role").unwrap_or_default())];
        args.extend(known.chain(others.filter_map(|key| shown(key))));
        format!("{}({})", self.call, args.join(", "))
    }
}

pub(super) fn literal(key: &str, value: &Json) -> String {
    let list = |items: &[Json]| {
        let items: Vec<String> = items.iter().map(|item| literal("", item)).collect();
        items.join(", ")
    };
    match value {
        Json::Bool(true) => "True".into(),
        Json::Array(items) if key == "range" => format!("({})", list(items)),
        Json::Array(items) => format!("[{}]", list(items)),
        // A fixed turn, or a packing of the spec's own, which only the author's code can name.
        Json::Object(turn) if key == "post_rotate" => format!(
            "Rotation({}, {})",
            turn.get("encoding").unwrap_or(&Json::Null),
            literal("", turn.get("value").unwrap_or(&Json::Null))
        ),
        Json::Object(own) => own
            .get("name")
            .and_then(Json::as_str)
            .unwrap_or("...")
            .into(),
        other => other.to_string(),
    }
}

/// The spec's leaves that name a role a robot gives or takes: its outputs, then its states.
pub(super) fn leaves(spec: &ModelSpec) -> Vec<Leaf> {
    let mut start = 0;
    let mut out: Vec<Leaf> = Vec::new();
    for output in &spec.output.components {
        out.extend(Leaf::of("Actuator", output, At::Action(start)));
        start += output.dim;
    }
    // The plan holds one conversion for each input, in this order.
    for (plan, (_, input)) in spec.input.leaves().into_iter().enumerate() {
        let ModelLeaf::State(state) = input else {
            continue;
        };
        let parts = state.components.iter().enumerate();
        let read = parts.filter(|(_, part)| part.source == PartSource::Observation);
        out.extend(read.filter_map(|(i, part)| Leaf::of("State", part, At::State(plan, i))));
    }
    out.retain(|leaf| leaf.get("role").is_some());
    out
}

/// One leaf's conversion, out of the finished plan.
pub(super) enum Built<'p> {
    Command(&'p ActionPlan, &'p ActionSegment),
    Reading(&'p StatePlan, &'p StatePiece),
}

impl<'p> Built<'p> {
    /// `leaf`'s conversion in `plan`; `None` for one that reads nothing of the robot's.
    pub(super) fn of(plan: &'p ResolvedAdapter, leaf: &Leaf) -> Option<Self> {
        match leaf.at {
            At::Action(start) => {
                let mut segments = plan.action_plan.segments.iter();
                let segment = segments.find(|s| s.fill.is_none() && s.start == start)?;
                Some(Self::Command(&plan.action_plan, segment))
            }
            At::State(input, piece) => match plan.obs_plans.get(input)? {
                ObsPlan::State(state) => {
                    let piece = state.pieces.get(piece).filter(|p| p.fill.is_none())?;
                    Some(Self::Reading(state, piece))
                }
                _ => None,
            },
        }
    }

    /// The word of `allow` this conversion used.
    pub(super) fn used(&self) -> Option<&'static str> {
        let (unit, flip) = match self {
            Self::Command(_, s) => (s.unit_factor, s.flip),
            Self::Reading(_, p) => (p.unit_factor, p.flip),
        };
        unit.map(|_| CONVERT_UNITS).or(flip.map(|_| FLIP_GRIPPER))
    }

    /// What `values` arrive as.
    fn put(&self, values: &[f64]) -> Vec<f64> {
        let values: Vec<f32> = values.iter().map(|v| *v as f32).collect();
        match self {
            Self::Command(plan, segment) => {
                let width = values.len() as u32;
                let alone = ActionPlan {
                    segments: vec![ActionSegment {
                        start: 0,
                        stop: width,
                        ..(*segment).clone()
                    }],
                    clip: None,
                    in_dim: width,
                    drops_nonfinite: plan.drops_nonfinite,
                };
                let out = alone.apply(&values).unwrap_or_default();
                out.into_iter().map(f64::from).collect()
            }
            Self::Reading(plan, piece) => {
                let alone = StatePlan {
                    pieces: vec![(*piece).clone()],
                    pad_to: None,
                    clip: None,
                    native_width: None,
                    reshape: None,
                    dtype: rlmesh_session::wire::DType::F64,
                    ..(*plan).clone()
                };
                let out = alone.apply(&mut |_| Ok(values.clone()), None);
                out.map(|out| out.to_f64()).unwrap_or_default()
            }
        }
    }
}

/// A value that arrives as something else than the spec says it means.
#[derive(Debug)]
pub(super) struct Astray {
    /// The element it is, in the order it arrives in.
    pub(super) element: usize,
    pub(super) value: f64,
    pub(super) arrives: f64,
    pub(super) means: f64,
}

/// Compares what `values` arrive as with `means`, each with the rounding to allow it.
fn compare(
    built: &Built<'_>,
    values: &[f64],
    shown: impl Fn(usize) -> f64,
    means: &[(f64, f64)],
) -> Option<Astray> {
    let mut arrives = built.put(values);
    // What does not convert arrives as nothing.
    arrives.resize(means.len(), f64::NAN);
    let mut pairs = arrives.iter().zip(means).enumerate();
    let differs = |got: f64, (want, slack): (f64, f64)| {
        let off = (got - want).abs();
        !near(got, want) && (off.is_nan() || off > slack)
    };
    let (element, (got, want)) = pairs.find(|(_, (got, want))| differs(**got, **want))?;
    Some(Astray {
        element,
        value: shown(element),
        arrives: *got,
        means: want.0,
    })
}

/// What one element means with the rounding of the terms it is the sum of.
fn meant(line: &Affine, i: usize, value: f64) -> (f64, f64) {
    let size = (line.slope[i] * value).abs() + line.zero[i].abs();
    (line.at(i, value), 1e-6 * size)
}

/// The values a check puts through for a sender of `n`, one row at a time: nothing, one unit and
/// three and a half (past a half turn) of each element alone, either way, and every element at
/// once with a value of its own.
fn rows(n: usize) -> Vec<Vec<f64>> {
    let mut rows = vec![vec![0.0; n]];
    for element in 0..n {
        for value in [1.0, -1.0, 3.5, -3.5] {
            let mut row = vec![0.0; n];
            row[element] = value;
            rows.push(row);
        }
    }
    for (step, sign) in [(0.37, 1.0), (0.61, -1.0)] {
        let each = (0..n).map(|i| {
            let turned = if i % 2 == 0 { sign } else { -sign };
            turned * step * (i + 1) as f64
        });
        rows.push(each.collect());
    }
    rows
}

/// Checks a value. `its` is the robot's rotation encoding, `order` gives, for each element that
/// arrives, the one it comes from, and `sent` is how many the sender gives.
pub(super) fn measured(
    built: &Built<'_>,
    leaf: &Leaf,
    its: Option<&str>,
    order: &[usize],
    sent: usize,
) -> Option<Astray> {
    if let (Some(own), Some(its)) = (leaf.encoding(its), its)
        && (own != its || leaf.get("post_rotate").is_some())
    {
        return match leaf.commands() {
            true => rotated(built, leaf, own, its),
            false => rotated(built, leaf, its, own),
        };
    }
    let means = leaf.measured(leaf.width(order, sent));
    let commands = leaf.commands();
    rows(sent).into_iter().find_map(|mut values| {
        if commands {
            // As many of the robot's units, whatever one of the model's is.
            for (value, slope) in values.iter_mut().zip(&means.slope) {
                *value /= if *slope == 0.0 { 1.0 } else { slope.abs() };
            }
        }
        let arriving = order.iter().enumerate();
        let want: Vec<(f64, f64)> = arriving
            .map(|(i, from)| meant(&means, if commands { *from } else { i }, values[*from]))
            .collect();
        compare(built, &values, |i| values[order[i]], &want)
    })
}

/// A rotation as a quaternion, its real part first.
type Quat = [f64; 4];

fn quat(turn: [f64; 3]) -> Quat {
    let angle = turn.iter().map(|v| v * v).sum::<f64>().sqrt();
    let sine = if angle == 0.0 {
        0.0
    } else {
        (angle / 2.0).sin() / angle
    };
    let [x, y, z] = turn.map(|v| v * sine);
    [(angle / 2.0).cos(), x, y, z]
}

/// The rotation `b` and then `a` give: `R(a) @ R(b)`.
fn product([aw, ax, ay, az]: Quat, [bw, bx, by, bz]: Quat) -> Quat {
    [
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ]
}

/// Which way is down for a body turned by a rotation.
fn down([w, x, y, z]: Quat) -> [f64; 3] {
    [
        2.0 * (w * y - x * z),
        -2.0 * (y * z + w * x),
        2.0 * (x * x + y * y) - 1.0,
    ]
}

/// The turns a rotation is tried at, as angles about x, y and z: none, half a radian either way
/// about each axis, a turn about all three; then where an encoding wraps or two of its angles
/// become one: beside a half turn about each axis and about none, and a quarter turn about y.
const TURNS: [[f64; 3]; 15] = [
    [0.0, 0.0, 0.0],
    [0.5, 0.0, 0.0],
    [-0.5, 0.0, 0.0],
    [0.0, 0.5, 0.0],
    [0.0, -0.5, 0.0],
    [0.0, 0.0, 0.5],
    [0.0, 0.0, -0.5],
    [0.3, -0.5, 1.1],
    [3.1, 0.0, 0.0],
    [-3.1, 0.0, 0.0],
    [0.0, 3.1, 0.0],
    [0.0, 0.0, -3.1],
    [2.1, -1.5, 1.6],
    [0.0, FRAC_PI_2 - 1e-4, 0.0],
    [0.2, 1e-4 - FRAC_PI_2, 0.1],
];
/// How many of them are away from every wrap.
const TAME: usize = 8;

/// Checks a rotation that is converted from one encoding into another, or turned.
fn rotated(built: &Built<'_>, leaf: &Leaf, from: &str, to: &str) -> Option<Astray> {
    let turned = match leaf.get("post_rotate") {
        Some(_) => leaf.turned().unwrap_or([f64::NAN; 4]),
        None => quat([0.0; 3]),
    };
    let count = |key: &str| leaf.number(key).map(|n| n as usize);
    let astray = |turn: [f64; 3], arrives: f64| Astray {
        element: 0,
        value: turn.into_iter().find(|v| *v != 0.0).unwrap_or(0.0),
        arrives,
        means: f64::NAN,
    };
    TURNS.into_iter().enumerate().find_map(|(at, turn)| {
        let meant = product(quat(turn), turned);
        let Ok(sent) = convert_rotation(&turn, "axis_angle", from) else {
            return Some(astray(turn, f64::NAN));
        };
        let whole = |got: Vec<f64>| {
            let got = convert_rotation(&got, to, "quat_wxyz").ok()?;
            let off = |sign: f64| {
                let each = got.iter().zip(meant).map(|(g, m)| (sign * g - m).abs());
                each.fold(0.0, f64::max)
            };
            (off(1.0).min(off(-1.0)) < 1e-3).then_some(())
        };
        if leaf.commands() {
            let means = leaf.measured(sent.len());
            let raw = sent.iter().enumerate();
            let raw: Vec<f64> = raw
                .map(|(i, v)| (v - means.zero[i]) / means.slope[i])
                .collect();
            let got = built.put(&raw);
            let first = got.first().copied().unwrap_or(f64::NAN);
            return whole(got).is_none().then(|| astray(turn, first));
        }
        let got = built.put(&sent);
        let first = got.first().copied().unwrap_or(f64::NAN);
        let part = count("index").or(count("dim"));
        if to != "gravity_xyz" && part.is_none() {
            let means = leaf.measured(got.len());
            let own = got.iter().enumerate();
            let own = own.map(|(i, v)| (v - means.zero[i]) / means.slope[i]);
            return whole(own.collect()).is_none().then(|| astray(turn, first));
        }
        // Some of its elements alone do not make a rotation, and beside a wrap they jump.
        if to != "gravity_xyz" && at >= TAME {
            return None;
        }
        let mut want = match to {
            "gravity_xyz" => down(meant).to_vec(),
            _ => convert_rotation(&meant, "quat_wxyz", to).unwrap_or_default(),
        };
        match (count("index"), count("dim")) {
            (Some(index), _) => want = vec![want.get(index).copied().unwrap_or(f64::NAN)],
            (None, Some(dim)) => want.truncate(dim),
            _ => {}
        }
        let means = leaf.measured(want.len());
        let want: Vec<(f64, f64)> = want
            .iter()
            .enumerate()
            .map(|(i, v)| (means.at(i, *v), 1e-4))
            .collect();
        compare(built, &sent, |_| turn[0], &want)
    })
}

/// Checks a gripper of `width` elements: the ends of the range its spec states are the robot's 0
/// closed and 1 open, and what is between them is as far between; a binary one is at one end or
/// the other from just beside where the spec splits it.
pub(super) fn gripper(built: &Built<'_>, leaf: &Leaf, width: usize) -> Option<Astray> {
    let opens = leaf.text("polarity") != Some("close");
    let split = leaf.split();
    let (low, high) = pair(leaf.get("range")).unwrap_or(match split {
        Some(split) => {
            let step = 1.0 / leaf.own(1).slope[0].abs();
            (split - step, split + step)
        }
        None => (0.0, 1.0),
    });
    let part = |value: f64| (value - low) / (high - low);
    let open = |way: f64| if opens { way } else { 1.0 - way };
    let points: Vec<(f64, f64)> = match split {
        None => [0.0, 0.25, 0.5, 0.75, 1.0]
            .map(|way| (low + way * (high - low), open(way)))
            .to_vec(),
        Some(split) => {
            // A split at the very end of the range parts nothing.
            let beside = (high - low) * 1e-3;
            let (last, first) = (split - beside, split + beside);
            let inside = |v: &f64| part(*v) > 0.0 && part(*v) < 1.0;
            let shut = [low + beside, last].into_iter().filter(inside);
            let full = [high - beside, first].into_iter().filter(inside);
            shut.map(|v| (v, open(0.0)))
                .chain(full.map(|v| (v, open(1.0))))
                .collect()
        }
    };
    points.into_iter().find_map(|(models, robots)| {
        let (value, means) = match leaf.commands() {
            true => (models, robots),
            false => (robots, models),
        };
        let values = vec![value; width];
        compare(built, &values, |_| value, &vec![(means, 1e-6); width])
    })
}

/// The leaf that maps a value with no unit as `built` does, without its range.
pub(super) fn unranged(built: &Built<'_>, leaf: &Leaf, order: &[usize], sent: usize) -> Leaf {
    let mut line = leaf.own(leaf.width(order, sent));
    let zeros = built.put(&vec![0.0; sent]);
    for (i, from) in order.iter().enumerate() {
        let mut values = vec![0.0; sent];
        values[*from] = 1.0;
        let element = if leaf.commands() { *from } else { i };
        let one = built.put(&values);
        if let (Some(zero), Some(one)) = (zeros.get(i), one.get(i)) {
            line.zero[element] = *zero;
            line.slope[element] = one - zero;
        }
    }
    leaf.with(line)
}

#[cfg(test)]
mod tests;
