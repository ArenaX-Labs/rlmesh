//! What each number a robot's part carries can mean differently to a model, and what a run does
//! about it.
#![doc = include_str!("meaning.md")]

use Rule::{Fixed, IfStated, None as No, Proven, Said};

/// What two sides can mean differently by one number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Aspect {
    Unit,
    Zero,
    Sign,
    Range,
    Frame,
    Reference,
    Order,
    Encoding,
    Point,
    Rate,
    Step,
}

impl Aspect {
    /// Every aspect, in the order a [`Row`] answers them.
    pub(super) const ALL: [Self; 11] = [
        Self::Unit,
        Self::Zero,
        Self::Sign,
        Self::Range,
        Self::Frame,
        Self::Reference,
        Self::Order,
        Self::Encoding,
        Self::Point,
        Self::Rate,
        Self::Step,
    ];
}

/// What a run does about one aspect of a number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Rule {
    /// The robot states it, and the run is refused unless the spec does too and they agree or
    /// convert.
    Proven,
    /// As [`Proven`](Self::Proven), for a spec that states one.
    IfStated,
    /// The part's kind gives it one meaning on every robot.
    Fixed,
    /// The number has none.
    None,
    /// Nothing can check it, so it is said before the run takes the robot.
    Said(Gap),
}

/// What nothing can check, and what the user can do about it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Gap {
    /// Completes "nothing checks ...".
    pub(super) what: &'static str,
    /// What to do.
    pub(super) remedy: &'static str,
}

/// Some of a part kind's numbers, and what a run does about each [`Aspect`] of them.
#[derive(Clone, Copy)]
pub(super) struct Row {
    /// The part's kind; empty for a custom one.
    pub(super) kind: &'static str,
    /// Its fields; empty for whatever a custom part declares.
    pub(super) fields: &'static [&'static str],
    /// The command mode the numbers are sent in; `None` for a reading.
    pub(super) mode: Option<&'static str>,
    pub(super) rules: [Rule; Aspect::ALL.len()],
}

impl Row {
    pub(super) fn rule(&self, aspect: Aspect) -> Rule {
        self.rules[aspect as usize]
    }

    /// Whether it holds numbers a model reads or a robot plays.
    pub(super) fn counts(&self) -> bool {
        self.rules != UNREACHED
    }
}

/// The row of `field` of a part of `kind`, read or commanded in `mode`.
pub(super) fn row(kind: &str, field: &str, mode: Option<&str>) -> Option<&'static Row> {
    row_of(TABLE, kind, field, mode)
}

fn row_of<'t>(table: &'t [Row], kind: &str, field: &str, mode: Option<&str>) -> Option<&'t Row> {
    let kind = if kind.contains('/') { "" } else { kind };
    table.iter().find(|row| {
        let mode = kind.is_empty() && row.mode.is_some() == mode.is_some() || row.mode == mode;
        row.kind == kind && mode && (row.fields.is_empty() || row.fields.contains(&field))
    })
}

const ZERO: Rule = Said(Gap {
    what: "where each joint's zero is",
    remedy: "move one joint at a time to a known pose and compare it with the training robot's, \
             and put a difference into the spec's offset",
});
const TURN: Rule = Said(Gap {
    what: "which way each joint turns",
    remedy: "command one small move per joint, and put a reversed one into the spec's scale as -1",
});
const TARE: Rule = Said(Gap {
    what: "where the sensor's zero is",
    remedy: "read it with nothing touching the arm, and tare it in the robot's driver",
});
const PUSH: Rule = Said(Gap {
    what: "whether a force is what the arm feels or what it applies",
    remedy: "push on the arm along one axis, and put a reversed sign into the spec's scale as -1",
});
/// The rule on a pose's point: the text names the part's own `child` before it.
const POINT: Rule = Said(Gap {
    what: "that the model means the same point of the arm",
    remedy: "measure from the training robot's point to this one, and move the poses by it in the \
             robot's driver",
});
const VIEW: Rule = Said(Gap {
    what: "where the camera looks from and through which lens",
    remedy: "compare one of its frames with a frame the model was trained on",
});
const RAW: Rule = Said(Gap {
    what: "what the model's own function takes it to mean",
    remedy: "check that function against the part's declaration",
});
const OWN: Rule = Said(Gap {
    what: "what one of its values is, because a spec has no word for it",
    remedy: "command a small value and measure what the part does",
});

/// Of a chunk of deltas.
pub(super) const STEPS: Gap = Gap {
    what: "that each action of a chunk is one step, added to the one before it",
    remedy: "if the model measures a chunk from the pose it began at, have it take the differences \
             first, or the robot goes many times too far",
};
const STEP: Rule = Said(STEPS);
/// Of a scale list that gives each element a size of its own, whatever its unit's row says.
pub(super) const SIZES: Gap = Gap {
    what: "the spec gives each element a scale of its own, and nothing checks those numbers",
    remedy: "Compare each one with how the model was trained",
};

/// The rules of numbers that never reach a model or a robot.
const UNREACHED: [Rule; 11] = [No; 11];

const READ: Option<&str> = None;

/// Every number of every part kind.
#[rustfmt::skip]
pub(super) static TABLE: &[Row] = &[
    // The rules answer: unit, zero, sign, range, frame, reference, order, encoding, point, rate, step.
    role("camera", &["image"], READ, [No, No, No, Fixed, No, No, No, Fixed, VIEW, Fixed, No]),
    own("depth", &["depth"]),
    role("joints", &["pos"], READ, [Proven, ZERO, TURN, Fixed, No, No, Proven, No, No, Fixed, No]),
    role("joints", &["vel", "effort"], READ, [Proven, No, TURN, Fixed, No, No, Proven, No, No, Fixed, No]),
    own("hand", &["pos", "vel", "effort"]),
    role("wrench", &["force", "torque"], READ, [Proven, TARE, PUSH, Fixed, Proven, No, Fixed, No, Fixed, Fixed, No]),
    role("imu", &["orientation"], READ, [Proven, Fixed, Fixed, Fixed, Proven, No, Fixed, Proven, No, Fixed, No]),
    role("imu", &["ang_vel"], READ, [Proven, No, Fixed, Fixed, Proven, No, Fixed, No, No, Fixed, No]),
    role("imu", &["gravity"], READ, [No, No, Fixed, IfStated, Proven, No, Fixed, Proven, No, Fixed, No]),
    own("imu", &["lin_acc"]),
    role("pose", &["pos"], READ, [Proven, Fixed, Fixed, Fixed, Proven, No, Fixed, No, POINT, Fixed, No]),
    role("pose", &["rot"], READ, [Proven, Fixed, Fixed, Fixed, Proven, No, Fixed, Proven, POINT, Fixed, No]),
    role("gripper", &["pos"], READ, [Fixed, Fixed, Proven, Proven, No, No, No, No, No, Fixed, No]),
    own("switch", &["on"]),
    own("value", &["value"]),
    own("velocity", &["linear"]),
    role("velocity", &["angular"], READ, [Proven, No, Fixed, Fixed, Proven, No, Fixed, No, No, Fixed, No]),
    own("tactile", &["values"]),
    role("text", &["text"], READ, UNREACHED),
    own("reward", &["reward"]),
    own("success", &["success"]),
    own("", &[]),
    role("joints", &["pos"], Some("position"), [Proven, ZERO, TURN, Fixed, No, No, Proven, No, No, Proven, No]),
    role("joints", &["vel"], Some("velocity"), [Proven, No, TURN, Fixed, No, No, Proven, No, No, Proven, No]),
    role("joints", &["effort"], Some("torque"), [Proven, No, TURN, Fixed, No, No, Proven, No, No, Proven, No]),
    role("hand", &["pos"], Some("position"), [Proven, ZERO, TURN, Fixed, No, No, Proven, No, No, Proven, No]),
    role("hand", &["vel"], Some("velocity"), [Proven, No, TURN, Fixed, No, No, Proven, No, No, Proven, No]),
    role("hand", &["effort"], Some("torque"), [Proven, No, TURN, Fixed, No, No, Proven, No, No, Proven, No]),
    role("wrench", &["force", "torque"], Some("wrench"), [Proven, No, PUSH, Fixed, Proven, No, Fixed, No, Fixed, Proven, No]),
    role("pose", &["pos"], Some("absolute"), [Proven, Fixed, Fixed, Fixed, Proven, No, Fixed, No, POINT, Proven, No]),
    role("pose", &["rot"], Some("absolute"), [Proven, Fixed, Fixed, Fixed, Proven, No, Fixed, Proven, POINT, Proven, No]),
    role("pose", &["pos"], Some("delta"), [Proven, No, Fixed, Fixed, Proven, Proven, Fixed, No, POINT, Proven, STEP]),
    role("pose", &["rot"], Some("delta"), [Proven, No, Fixed, Fixed, Proven, Proven, Fixed, Proven, POINT, Proven, STEP]),
    role("gripper", &["pos"], Some("position"), [Fixed, Fixed, Proven, Proven, No, No, No, No, No, Proven, No]),
    Row { kind: "switch", fields: &["on"], mode: Some("set"), rules: UNREACHED },
    role("value", &["value"], Some("set"), [OWN, No, No, IfStated, No, No, No, No, No, Proven, No]),
    role("velocity", &["linear", "angular"], Some("velocity"), [Proven, No, Fixed, Fixed, Proven, No, Fixed, No, No, Proven, No]),
    role("", &[], Some("*"), [OWN, No, No, IfStated, Proven, No, No, No, No, Proven, No]),
];

const fn role(
    kind: &'static str,
    fields: &'static [&'static str],
    mode: Option<&'static str>,
    rules: [Rule; 11],
) -> Row {
    Row {
        kind,
        fields,
        mode,
        rules,
    }
}

const fn own(kind: &'static str, fields: &'static [&'static str]) -> Row {
    Row {
        kind,
        fields,
        mode: None,
        rules: [RAW, No, No, No, No, No, No, No, No, No, No],
    }
}

#[cfg(test)]
mod tests;
