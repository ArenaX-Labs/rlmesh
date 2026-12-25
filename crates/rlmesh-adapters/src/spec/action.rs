use std::collections::BTreeMap;

use super::conventions::Polarity;
use serde::{Deserialize, Serialize};

use super::FrameRef;
use super::custom_encoding::ActionEncoding;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Actuator {
    /// Without a role the actuator is opaque: `dim` times `fill`, driven by no model output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(deserialize_with = "crate::spec::num::de_count")]
    pub dim: u32,
    #[serde(default)]
    pub encoding: Option<ActionEncoding>,
    #[serde(default, deserialize_with = "crate::spec::num::de_opt_range")]
    pub range: Option<(f64, f64)>,
    #[serde(default)]
    pub binary: bool,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::spec::num::de_opt_number"
    )]
    pub scale: Option<f64>,
    /// Added after `scale` and before `invert`, such as the stand pose a joint target is relative
    /// to.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::spec::num::de_opt_number"
    )]
    pub offset: Option<f64>,
    /// One value per axis, in this side's own label order.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::spec::num::de_opt_numbers"
    )]
    pub axis_scale: Option<Vec<f64>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::spec::num::de_opt_numbers"
    )]
    pub axis_offset: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub invert: bool,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::spec::num::de_opt_number"
    )]
    pub threshold: Option<f64>,
    /// Clamps to `range`, on the env's side only. `Action::clip` cannot do it for actuators of
    /// different ranges.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub clip: bool,
    #[serde(default, skip_serializing_if = "is_default_fill")]
    pub fill: f64,
    /// Filled with `fill` when the model does not output the role.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub optional: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<FrameRef>,
    /// What a delta is added to, `current` or `target`; `frame` says along which axes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<FrameRef>,
    /// For a role that repeats on a body: any name both sides spell the same.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub part: Option<String>,
    /// The model's output is reordered onto the env's axes by these names; both sides must name the
    /// same set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub labels: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polarity: Option<Polarity>,
    /// The SI size of one unit (0.0174533 for degrees), on the env's side of this side's own
    /// `scale` and `offset`: of what they give, or of what the env's controller takes.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::spec::num::de_opt_number"
    )]
    pub unit: Option<f64>,
    /// Set for a robot. An action with a value that is not finite comes out infinite throughout,
    /// for the robot's side to drop whole, and the action space's bounds are its limits, not a
    /// `range`.
    #[doc(hidden)]
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub drops_nonfinite: bool,
    #[serde(flatten)]
    pub unknown: BTreeMap<String, serde_json::Value>,
}

impl Default for Actuator {
    fn default() -> Self {
        Self {
            role: None,
            dim: 0,
            encoding: None,
            range: None,
            binary: false,
            scale: None,
            offset: None,
            axis_scale: None,
            axis_offset: None,
            invert: false,
            threshold: None,
            clip: false,
            fill: 0.0,
            optional: false,
            frame: None,
            reference: None,
            part: None,
            labels: None,
            polarity: None,
            unit: None,
            drops_nonfinite: false,
            unknown: BTreeMap::new(),
        }
    }
}

impl Actuator {
    pub fn new(role: impl Into<String>, dim: u32) -> Self {
        Self {
            role: Some(role.into()),
            dim,
            ..Self::default()
        }
    }
}

fn is_default_fill(fill: &f64) -> bool {
    *fill == 0.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "ActionWire")]
pub struct Action {
    pub components: Vec<Actuator>,
    #[serde(default)]
    pub clip: Option<(f64, f64)>,
}

impl Action {
    pub fn new(components: impl IntoIterator<Item = Actuator>) -> Self {
        Self {
            components: components.into_iter().collect(),
            clip: None,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ActionWire {
    components: Vec<Actuator>,
    #[serde(default, deserialize_with = "crate::spec::num::de_opt_range")]
    clip: Option<(f64, f64)>,
}

impl TryFrom<ActionWire> for Action {
    type Error = String;

    fn try_from(wire: ActionWire) -> Result<Self, Self::Error> {
        let mut seen = std::collections::BTreeSet::new();
        for component in &wire.components {
            if !component.fill.is_finite() {
                return Err(format!("actuator {:?} fill must be finite", component.role));
            }
            let locus = match &component.role {
                Some(role) => format!("actuator {role:?}"),
                None => "actuator".to_owned(),
            };
            if component.dim < 1 {
                return Err(format!("{locus}: dim must be >= 1, got {}", component.dim));
            }
            crate::spec::conventions::check_unit(component.unit, &locus)?;
            if let Some(encoding) = component.encoding.as_ref().map(|encoding| encoding.base())
                && encoding.is_sink()
            {
                return Err(format!(
                    "{locus}: encoding {:?} is observation-only (a direction gravity points, \
                     not a rotation a controller can take); declare a rotation encoding",
                    encoding.as_str()
                ));
            }
            for (name, scalar, axis) in [
                (
                    "scale",
                    component.scale.is_some(),
                    component.axis_scale.as_deref(),
                ),
                (
                    "offset",
                    component.offset.is_some(),
                    component.axis_offset.as_deref(),
                ),
            ] {
                if scalar && axis.is_some() {
                    return Err(format!(
                        "{locus}: sets both {name} and axis_{name}; a quantity is a scalar \
                         or a per-axis vector, not both"
                    ));
                }
                crate::spec::labels::check_axis(axis, &format!("axis_{name}"), &locus)?;
                if let Some(axis) = axis.filter(|axis| axis.len() != component.dim as usize) {
                    return Err(format!(
                        "{locus}: declares dim {} but axis_{name} has {} values; one value per axis",
                        component.dim,
                        axis.len()
                    ));
                }
            }
            if let Some(labels) = &component.labels {
                crate::spec::labels::check_labels(labels, &locus)?;
                if labels.len() != component.dim as usize {
                    return Err(format!(
                        "{locus}: declares dim {} but names {} labels; one label per axis",
                        component.dim,
                        labels.len()
                    ));
                }
            }
            match &component.role {
                Some(role) => {
                    if !seen.insert((role.as_str(), component.part.as_deref())) {
                        return Err(match &component.part {
                            Some(part) => format!(
                                "an action layout declares role {role:?} under part {part:?} \
                                 more than once"
                            ),
                            None => {
                                format!("an action layout declares role {role:?} more than once")
                            }
                        });
                    }
                    if component.fill != 0.0 && !component.optional {
                        return Err(format!(
                            "actuator {role:?}: fill applies only to a role-less (opaque) \
                             or optional actuator; a roled, non-optional actuator takes \
                             its values from the model"
                        ));
                    }
                }
                None => {
                    if component.encoding.is_some()
                        || component.range.is_some()
                        || component.scale.is_some()
                        || component.offset.is_some()
                        || component.axis_scale.is_some()
                        || component.axis_offset.is_some()
                        || component.invert
                        || component.threshold.is_some()
                        || component.binary
                        || component.clip
                        || component.optional
                        || component.frame.is_some()
                        || component.reference.is_some()
                        || component.part.is_some()
                        || component.labels.is_some()
                        || component.polarity.is_some()
                        || component.unit.is_some()
                    {
                        return Err("a role-less (opaque) actuator carries only dim and \
                             fill; drop encoding/range/scale/offset/axis_scale/axis_offset/\
                             invert/threshold/binary/clip/optional/frame/reference/part/labels/polarity/\
                             unit (an opaque actuator is already always filled)"
                            .to_owned());
                    }
                }
            }
        }
        Ok(Action {
            components: wire.components,
            clip: wire.clip,
        })
    }
}

#[cfg(test)]
mod tests;
