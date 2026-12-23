use std::collections::BTreeMap;

use super::conventions::Polarity;
use serde::{Deserialize, Serialize};

use super::FrameRef;
use super::custom_encoding::ActionEncoding;

/// One contiguous slice of an action vector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Actuator {
    /// A role-less actuator is *opaque*: it occupies `dim` dims of the action
    /// vector with the constant `fill`, matched by no model role -- the
    /// action-side mirror of a role-less `Field`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(deserialize_with = "crate::spec::num::de_count")]
    pub dim: u32,
    /// A single native encoding (bare string) or a custom-encoding object
    /// (`{base, ...}`) that shadows to its `base`.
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
    /// Added after `scale` and before `invert`: `value * scale + offset`, the
    /// stand pose a joint target is expressed around.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::spec::num::de_opt_number"
    )]
    pub offset: Option<f64>,
    /// The per-axis forms of `scale`/`offset`, one value per axis in this
    /// actuator's own label order (its `dim` otherwise).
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
    /// Env-side per-actuator safety clamp: clamp this component's mapped value to
    /// its declared `range` (the global `Action.clip` cannot, since it applies one
    /// bound to a whole mixed-range vector).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub clip: bool,
    /// Constant emitted for each dim of a role-less (opaque) actuator -- the env
    /// requires these dims but no model produces them.
    #[serde(default, skip_serializing_if = "is_default_fill")]
    pub fill: f64,
    /// On a *roled* actuator: the role is optional. If no model output declares it,
    /// resolution fills the actuator's `dim` dims with `fill` instead of failing; a
    /// model that outputs the role drives it normally. Rejected on a role-less
    /// actuator.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub optional: bool,
    /// The coordinate frame a Cartesian command's axes are expressed in, optional on an
    /// absolute pose (`action/eef_*`) and on a delta: when both sides declare one they
    /// must agree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<FrameRef>,
    /// What a *delta* command is integrated against (`action/delta_eef_*`): the
    /// env declares what its controller adds the delta to, a model declares what
    /// it was trained against, and a disagreement is a hard resolve error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<FrameRef>,
    /// The body part this actuator drives, when the role repeats across a
    /// body (`left_arm`, `right_arm`, ...): an identity key, matched never
    /// checked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub part: Option<String>,
    /// The axis names this actuator drives, `dim` of them in this side's own
    /// order. When both sides carry them they must name the same set, and the
    /// model's output is permuted onto the env's axes by name. An opaque actuator
    /// may not carry them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub labels: Option<Vec<String>>,
    /// Which way a gripper moves as this command rises (`action/gripper`):
    /// see `Polarity`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polarity: Option<Polarity>,
    /// The SI size of one unit of this command (0.0174533 for degrees), on the env's or robot's
    /// side of this side's own `scale` and `offset`: of what they give, or of what the env's
    /// controller takes.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::spec::num::de_opt_number"
    )]
    pub unit: Option<f64>,
    /// Env-side, for a robot: an action with a value anywhere that is not finite comes out as
    /// infinity throughout, for the robot's side to drop whole, rather than thresholded, clamped or
    /// converted into a command. The action space's bounds are the robot's limits, and give the
    /// command no `range`.
    #[doc(hidden)]
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub drops_nonfinite: bool,
    /// Unrecognized additive fields, retained for round-trip and surfaced to the
    /// publish-door `reject_unknowns` guard.
    #[serde(flatten)]
    pub unknown: BTreeMap<String, serde_json::Value>,
}

impl Default for Actuator {
    /// A role-less actuator of `dim` 0: set `dim`, and `role` unless it is opaque.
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
    /// An actuator of `dim` dims driving `role`, every other field at its default.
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

/// Ordered action components plus optional clipping bounds.
///
/// Deserialization rejects a duplicate component `(role, part)`: one role may repeat
/// across parts, never within one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "ActionWire")]
pub struct Action {
    pub components: Vec<Actuator>,
    #[serde(default)]
    pub clip: Option<(f64, f64)>,
}

impl Action {
    /// An action layout of `components`, in order, with no clip.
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
