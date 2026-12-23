//! Checked for agreement, never converted. A value outside a vocabulary survives reading and is
//! refused at resolve.

use serde::{Deserialize, Serialize};

/// `tool` is attached to the end effector (flange or TCP), where a wrist force sensor reads.
pub const FRAMES: [&str; 3] = ["world", "robot_base", "tool"];

/// What a controller adds a delta to: the measured pose, or the last commanded target.
pub const REFERENCES: [&str; 2] = ["current", "target"];

pub const PROVENANCES: [&str; 3] = ["sensed", "estimated", "privileged"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Provenance {
    Sensed,
    Estimated,
    /// Simulator truth with no counterpart in hardware.
    Privileged,
}

impl Provenance {
    pub const ALL: [Self; 3] = [Self::Sensed, Self::Estimated, Self::Privileged];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sensed => "sensed",
            Self::Estimated => "estimated",
            Self::Privileged => "privileged",
        }
    }
}

impl Provenance {
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|value| value.as_str() == name)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct FrameRef(String);

impl FrameRef {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<&str> for FrameRef {
    fn from(value: &str) -> Self {
        Self(value.to_owned())
    }
}

impl core::fmt::Display for FrameRef {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Attr {
    Frame,
    Reference,
    Provenance,
}

impl Attr {
    pub fn name(self) -> &'static str {
        match self {
            Attr::Frame => "frame",
            Attr::Reference => "reference",
            Attr::Provenance => "provenance",
        }
    }

    pub fn vocabulary(self) -> &'static [&'static str] {
        match self {
            Attr::Frame => &FRAMES,
            Attr::Reference => &REFERENCES,
            Attr::Provenance => &PROVENANCES,
        }
    }

    pub fn sigil(self) -> char {
        match self {
            Attr::Frame => '@',
            Attr::Reference => '~',
            Attr::Provenance => '#',
        }
    }

    pub fn recognizes(self, value: &FrameRef) -> bool {
        self.vocabulary().contains(&value.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameLaw {
    Frameless,
    Framed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceLaw {
    Unreferenced,
    Referenced,
}

#[cfg(test)]
mod tests {
    use super::{Attr, FrameRef, PROVENANCES, Provenance};

    #[test]
    fn provenance_is_a_closed_vocabulary() {
        assert_eq!(
            Provenance::ALL.map(Provenance::as_str),
            PROVENANCES,
            "the enum and the vocabulary list drift"
        );
        for value in PROVENANCES {
            assert!(Attr::Provenance.recognizes(&FrameRef::from(value)));
        }
        assert!(!Attr::Provenance.recognizes(&FrameRef::from("guessed")));
    }
}
