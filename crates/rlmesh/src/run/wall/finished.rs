//! The finished conversion, checked before any lease: values put through the plan the model's
//! adapter built, against what the spec says of the model's own numbers.
//!
//! - A value with a unit means `unit` of the robot's SI measure for each one. The spec's scale
//!   gives its sign, and its size too when a list gives each element a size of its own.
//! - A gripper's means closed at one end of the range the spec states and open at the other.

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

    /// The size every slope has, when they share one.
    fn size(&self) -> Option<f64> {
        let first = self.slope.first()?.abs();
        let shared = self.slope.iter().all(|s| near(s.abs(), first));
        (shared && first > 0.0).then_some(first)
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

    /// Whether its scale list gives each element a size of its own, which its `unit` does not
    /// count.
    pub(super) fn sizes_differ(&self, width: usize) -> bool {
        self.own(width).size().is_none()
    }

    /// The unit its own scale gives a value that arrives as SI, for a spec that states none.
    pub(super) fn own_unit(&self, width: usize) -> f64 {
        let size = self.own(width).size().unwrap_or(1.0);
        tidy(if self.commands() { size } else { 1.0 / size })
    }

    /// What a value with a unit means: the robot's SI value of the model's for a command, the
    /// model's of the robot's for a reading.
    pub(super) fn measured(&self, width: usize) -> Affine {
        let own = self.own(width);
        let unit = self.number("unit").unwrap_or(1.0);
        let size = own.size();
        let slope = own.slope.iter().map(|s| match (self.commands(), size) {
            (true, Some(_)) => s.signum() * unit,
            (true, None) => s * unit,
            (false, Some(_)) => s.signum() / unit,
            (false, None) => s / unit,
        });
        let zero = own.zero.iter().map(|o| match self.commands() {
            true => o / size.unwrap_or(1.0) * unit,
            false => *o,
        });
        Affine {
            slope: slope.collect(),
            zero: zero.collect(),
        }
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

    /// The leaf that says the same of a value with a unit once: the size as `unit`, and what is
    /// left as scale and offset.
    pub(super) fn measured_once(&self, width: usize) -> Self {
        let mut means = self.measured(width);
        let unit = self.number("unit").unwrap_or(1.0);
        let commands = self.commands();
        let once = if commands { 1.0 / unit } else { unit };
        means.slope.iter_mut().for_each(|slope| *slope *= once);
        if commands {
            means.zero.iter_mut().for_each(|zero| *zero *= once);
        }
        self.with(means)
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
                let split = split.map(|split| (split - low) / (high - low));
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

    /// The model's rotation encoding and the robot's, when one is converted into the other.
    pub(super) fn converts(&self) -> Option<(&'static str, &'static str)> {
        let (from, to) = match self {
            Self::Command(_, s) => (s.src_encoding?, s.dst_encoding?),
            Self::Reading(_, p) => (p.src_encoding?, p.dst_encoding?),
        };
        (from != to).then(|| (from.name(), to.name()))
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

/// Compares what `values` arrive as with `means`, up to a common sign when `either` (a
/// quaternion and its negative are one rotation).
fn compare(
    built: &Built<'_>,
    values: &[f64],
    shown: impl Fn(usize) -> f64,
    means: &[f64],
    either: bool,
) -> Option<Astray> {
    let mut arrives = built.put(values);
    // What does not convert arrives as nothing.
    arrives.resize(means.len(), f64::NAN);
    let differs = |sign: f64| {
        let mut pairs = arrives.iter().zip(means).enumerate();
        pairs.find(|(_, (got, want))| !near(sign * **got, **want))
    };
    let (element, (got, want)) = differs(1.0)?;
    (!either || differs(-1.0).is_some()).then(|| Astray {
        element,
        value: shown(element),
        arrives: *got,
        means: *want,
    })
}

/// Checks a value with a unit. `order` gives, for each element that arrives, the one it comes
/// from, and `sent` is how many the sender gives.
pub(super) fn measured(
    built: &Built<'_>,
    leaf: &Leaf,
    order: &[usize],
    sent: usize,
) -> Option<Astray> {
    let commands = leaf.commands();
    let means = leaf.measured(leaf.width(order, sent));
    if let Some((from, to)) = built.converts() {
        if matches!(built, Built::Reading(_, piece) if piece.post_rotate.is_some()) {
            return None;
        }
        let either = to.starts_with("quat");
        return turns().find_map(|turn| {
            let from = convert_rotation(&turn, "axis_angle", from).ok()?;
            let to = convert_rotation(&turn, "axis_angle", to).ok()?;
            let (values, want): (Vec<f64>, Vec<f64>) = match commands {
                true => {
                    let raw = from.iter().enumerate();
                    let raw = raw.map(|(i, v)| (v - means.zero[i]) / means.slope[i]);
                    (raw.collect(), to)
                }
                false => {
                    let read = to.iter().enumerate();
                    (from, read.map(|(i, v)| means.at(i, *v)).collect())
                }
            };
            compare(built, &values, |_| turn[0], &want, either)
        });
    }
    let mut points = vec![(0, 0.0)];
    for element in 0..sent {
        let arriving = order.iter().position(|from| *from == element);
        let slope = match commands {
            true => means.slope[element],
            false => arriving.map_or(1.0, |i| means.slope[i]),
        };
        let size = if slope == 0.0 || !commands {
            1.0
        } else {
            1.0 / slope.abs()
        };
        points.extend([(element, size), (element, -size)]);
    }
    points.into_iter().find_map(|(element, value)| {
        let mut values = vec![0.0; sent];
        values[element] = value;
        let arriving = order.iter().enumerate();
        let want: Vec<f64> = arriving
            .map(|(i, from)| match commands {
                true => means.at(*from, values[*from]),
                false => means.at(i, values[*from]),
            })
            .collect();
        compare(built, &values, |i| values[order[i]], &want, false)
    })
}

/// No turn, and one of half a radian either way about each axis.
fn turns() -> impl Iterator<Item = [f64; 3]> {
    let about = (0..3).flat_map(|axis| {
        [0.5, -0.5].map(|angle| {
            let mut turn = [0.0; 3];
            turn[axis] = angle;
            turn
        })
    });
    [[0.0; 3]].into_iter().chain(about)
}

/// Checks a gripper of `width` elements: the ends of the range its spec states are the robot's 0
/// closed and 1 open, and a binary one's threshold parts them.
pub(super) fn gripper(built: &Built<'_>, leaf: &Leaf, width: usize) -> Option<Astray> {
    let binary = leaf.is("binary");
    let opens = leaf.text("polarity") != Some("close");
    let range = pair(leaf.get("range"));
    let (low, high) = match (range, leaf.number("threshold")) {
        (Some(range), _) => range,
        (None, Some(threshold)) => {
            let own = leaf.own(1);
            let split = (threshold - own.zero[0]) / own.slope[0];
            let step = 1.0 / own.slope[0].abs();
            (split - step, split + step)
        }
        (None, None) => (0.0, 1.0),
    };
    // A split at the very end of the range parts nothing.
    let inside = if binary { (high - low) * 1e-3 } else { 0.0 };
    let (low, high) = (low + inside, high - inside);
    let ends = if opens { [low, high] } else { [high, low] };
    let mut points = vec![(ends[0], 0.0), (ends[1], 1.0)];
    if !binary {
        points.push(((low + high) / 2.0, 0.5));
    }
    points.into_iter().find_map(|(models, robots)| {
        let (value, means) = match leaf.commands() {
            true => (models, robots),
            false => (robots, models),
        };
        let values = vec![value; width];
        compare(built, &values, |_| value, &vec![means; width], false)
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
