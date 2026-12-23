//! The value conventions a command and a reading carry: `polarity` and `unit`.
//!
//! Each side declares its own convention and the resolver compares them; a difference is refused
//! unless the model spec allows the projection that converts it (`flip_gripper`,
//! `convert_units`). A side that declares nothing is not checked. `polarity` describes a side's
//! raw value: the model's output before its own `invert` and `scale`, and the env's input at its
//! declared range. `unit` describes the value on the env's side of the model's own `scale` and
//! `offset`: after them for a command, before them for a reading.

use serde::{Deserialize, Serialize};

/// Which way a gripper moves as its value rises: `open` (a higher command
/// opens it, a higher reading is more open: openness) or `close` (closedness).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Polarity {
    /// A higher value is more open.
    Open,
    /// A higher value is more closed.
    Close,
}

impl Polarity {
    /// Its wire spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::Close => "close",
        }
    }

    /// The other polarity.
    pub fn flipped(self) -> Self {
        match self {
            Self::Open => Self::Close,
            Self::Close => Self::Open,
        }
    }

    /// The polarity after a side's own sign corrections: `invert` and a
    /// negative `scale` (or `axis_scale` on every axis) each reverse it.
    pub fn through(self, invert: bool, scale: Option<f64>, axis_scale: Option<&[f64]>) -> Self {
        let negative = scale.is_some_and(|scale| scale < 0.0)
            || axis_scale.is_some_and(|axes| axes.iter().all(|scale| *scale < 0.0));
        if invert ^ negative {
            self.flipped()
        } else {
            self
        }
    }
}

pub(crate) fn check_unit(unit: Option<f64>, locus: &str) -> Result<(), String> {
    match unit {
        Some(unit) if !(unit.is_finite() && unit > 0.0) => Err(format!(
            "{locus}: unit must be a positive number (the SI size of one unit), got {unit}"
        )),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::Polarity;

    #[test]
    fn polarity_is_open_or_close_and_reverses_through_a_sign_correction() {
        let open: Polarity = serde_json::from_str(r#""open""#).unwrap();
        assert_eq!(open, Polarity::Open);
        assert!(serde_json::from_str::<Polarity>(r#""opened""#).is_err());
        assert_eq!(open.through(true, None, None), Polarity::Close);
        assert_eq!(open.through(true, Some(-2.0), None), Polarity::Open);
        assert_eq!(open.through(false, Some(0.5), None), Polarity::Open);
    }
}
