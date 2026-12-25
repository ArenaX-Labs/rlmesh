use std::collections::BTreeMap;
use std::fmt;

use serde::de::{self, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::spec::leaf_codec::checked_codec;
use crate::spec::{AcceptSet, FrameRef, Provenance, RotationLiteral, StateEncoding};

fn default_float32() -> String {
    "float32".to_owned()
}

fn is_default_fill(fill: &f64) -> bool {
    *fill == 0.0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PartSource {
    #[default]
    Observation,
    /// What the model itself emitted for this role at the previous step, before the actuator's
    /// scale and offset; `fill` before the first action.
    Action,
}

fn is_observation(source: &PartSource) -> bool {
    *source == PartSource::Observation
}

/// A part with only a role is written as a bare string. One without a role is a constant: `dim`
/// times `fill`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(remote = "Self", expecting = "struct ConcatPartWire")]
pub struct ConcatPart {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(default, skip_serializing_if = "is_observation")]
    pub source: PartSource,
    /// In preference order: the env's own encoding when it is listed, else the first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoding: Option<StateEncoding>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::spec::num::de_opt_count"
    )]
    pub dim: Option<u32>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::spec::num::de_opt_count"
    )]
    pub index: Option<u32>,
    /// Maps the env's range onto this one. Without a range on the env's side it does nothing: it
    /// does not clamp.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::spec::num::de_opt_range"
    )]
    pub range: Option<(f64, f64)>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub optional: bool,
    #[serde(default, skip_serializing_if = "is_default_fill")]
    pub fill: f64,
    /// `R_out = R_in @ post_rotate`, before the value is re-encoded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_rotate: Option<RotationLiteral>,
    /// `value * scale + offset`, after the range map.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::spec::num::de_opt_number"
    )]
    pub scale: Option<f64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::spec::num::de_opt_number"
    )]
    pub offset: Option<f64>,
    /// One value per axis, in this part's own label order.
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<FrameRef>,
    /// Also picks the leaf where an env publishes the role under several.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<AcceptSet<Provenance>>,
    /// For a role that repeats on a body. `None` takes the env's only leaf of the role.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub part: Option<String>,
    /// In the checkpoint's order: the env's axes are reordered by these names, and both sides must
    /// name the same set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub labels: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polarity: Option<crate::spec::Polarity>,
    /// The SI size of one unit (0.0174533 for degrees), on the env's side of this part's own
    /// `scale` and `offset`: of what they take.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::spec::num::de_opt_number"
    )]
    pub unit: Option<f64>,
    #[serde(flatten)]
    pub unknown: BTreeMap<String, serde_json::Value>,
}

impl Default for ConcatPart {
    fn default() -> Self {
        Self {
            role: None,
            source: PartSource::default(),
            encoding: None,
            dim: None,
            index: None,
            range: None,
            optional: false,
            fill: 0.0,
            post_rotate: None,
            scale: None,
            offset: None,
            axis_scale: None,
            axis_offset: None,
            frame: None,
            provenance: None,
            part: None,
            labels: None,
            polarity: None,
            unit: None,
            unknown: BTreeMap::new(),
        }
    }
}

impl ConcatPart {
    pub fn new(role: impl Into<String>) -> Self {
        Self {
            role: Some(role.into()),
            ..Self::default()
        }
    }
}

impl ConcatPart {
    fn check(&self) -> Result<(), String> {
        let locus = match &self.role {
            Some(role) => format!("state part {role:?}"),
            None => "state part".to_owned(),
        };
        if self.dim.is_some() && self.index.is_some() {
            return Err(format!(
                "{locus} sets both dim and index; index selects one element and dim truncates to \
                 the leading N -- set one, not both"
            ));
        }
        if !self.fill.is_finite() {
            return Err(format!("{locus} fill must be finite"));
        }
        crate::spec::conventions::check_unit(self.unit, &locus)?;
        if self.source == PartSource::Action {
            if self.role.is_none() {
                return Err(
                    "a state part with source \"action\" needs the role of the actuator it \
                     reads"
                        .to_owned(),
                );
            }
            if self.encoding.is_some()
                || self.index.is_some()
                || self.range.is_some()
                || self.optional
                || self.post_rotate.is_some()
                || self.scale.is_some()
                || self.offset.is_some()
                || self.axis_scale.is_some()
                || self.axis_offset.is_some()
                || self.frame.is_some()
                || self.provenance.is_some()
                || self.polarity.is_some()
                || self.unit.is_some()
            {
                return Err(format!(
                    "{locus}: source \"action\" reads the model's own raw output and carries \
                     only part/labels/dim/fill; drop encoding/index/range/optional/\
                     post_rotate/scale/offset/axis_scale/axis_offset/frame/provenance/\
                     polarity/unit"
                ));
            }
        }
        for (name, scalar, axis) in [
            ("scale", self.scale.is_some(), self.axis_scale.as_deref()),
            ("offset", self.offset.is_some(), self.axis_offset.as_deref()),
        ] {
            if scalar && axis.is_some() {
                return Err(format!(
                    "{locus}: sets both {name} and axis_{name}; a quantity is a scalar or a \
                     per-axis vector, not both"
                ));
            }
            crate::spec::labels::check_axis(axis, &format!("axis_{name}"), &locus)?;
        }
        if let Some(labels) = &self.labels {
            crate::spec::labels::check_labels(labels, &locus)?;
            if self.index.is_some() {
                return Err(format!(
                    "{locus}: sets both labels and index; labels name every axis of the \
                     leaf, so drop one of them"
                ));
            }
            if let Some(dim) = self.dim
                && dim as usize != labels.len()
            {
                return Err(format!(
                    "{locus}: declares dim {dim} but names {} labels; labels fix the width, \
                     so drop dim or make them agree",
                    labels.len()
                ));
            }
        }
        match &self.role {
            Some(role) => {
                if self.fill != 0.0 && !self.optional && self.source == PartSource::Observation {
                    return Err(format!(
                        "state part {role:?}: fill applies only to a constant (role-less) \
                         or optional part; a roled, non-optional part takes its values \
                         from the env"
                    ));
                }
                if self.post_rotate.is_some() {
                    match &self.encoding {
                        None => {
                            return Err(format!(
                                "state part {role:?}: post_rotate needs a rotation encoding"
                            ));
                        }
                        Some(encoding) if encoding.custom().is_some() => {
                            return Err(format!(
                                "state part {role:?}: post_rotate cannot combine with a \
                                 custom encoding; fold the rotation into the repack"
                            ));
                        }
                        Some(_) => {}
                    }
                }
            }
            None => {
                if self.dim.is_none() {
                    return Err(
                        "a constant (role-less) state part needs dim to size itself".to_owned()
                    );
                }
                if self.encoding.is_some()
                    || self.range.is_some()
                    || self.optional
                    || self.post_rotate.is_some()
                    || self.scale.is_some()
                    || self.offset.is_some()
                    || self.axis_scale.is_some()
                    || self.axis_offset.is_some()
                    || self.frame.is_some()
                    || self.provenance.is_some()
                    || self.part.is_some()
                    || self.labels.is_some()
                    || self.polarity.is_some()
                    || self.unit.is_some()
                {
                    return Err("a constant (role-less) state part carries only dim and \
                         fill; drop encoding/index/range/optional/post_rotate/scale/offset/\
                         axis_scale/axis_offset/frame/provenance/part/labels/polarity/unit"
                        .to_owned());
                }
            }
        }
        Ok(())
    }
}

impl Serialize for ConcatPart {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        Self::serialize(self, serializer)
    }
}

impl<'de> Deserialize<'de> for ConcatPart {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct PartVisitor;

        impl<'de> Visitor<'de> for PartVisitor {
            type Value = ConcatPart;

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str("a role name (string) or a state-part object")
            }

            fn visit_str<E: de::Error>(self, value: &str) -> Result<ConcatPart, E> {
                Ok(ConcatPart::new(value))
            }

            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<ConcatPart, A::Error> {
                let part = ConcatPart::deserialize(de::value::MapAccessDeserializer::new(map))?;
                part.check().map_err(de::Error::custom)?;
                Ok(part)
            }
        }

        deserializer.deserialize_any(PartVisitor)
    }
}

fn serialize_concat_part<S: Serializer>(
    part: &ConcatPart,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    if let Some(role) = &part.role
        && *part == ConcatPart::new(role)
    {
        serializer.serialize_str(role)
    } else {
        part.serialize(serializer)
    }
}

fn serialize_parts<S: Serializer>(parts: &[ConcatPart], serializer: S) -> Result<S::Ok, S::Error> {
    use serde::ser::SerializeSeq;
    let mut seq = serializer.serialize_seq(Some(parts.len()))?;
    for part in parts {
        seq.serialize_element(&PartWrapper(part))?;
    }
    seq.end()
}

struct PartWrapper<'a>(&'a ConcatPart);

impl Serialize for PartWrapper<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serialize_concat_part(self.0, serializer)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StateContainer {
    #[default]
    Array,
    List,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(remote = "Self", expecting = "struct StateWire")]
pub struct State {
    #[serde(serialize_with = "serialize_parts")]
    pub components: Vec<ConcatPart>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::spec::num::de_opt_count"
    )]
    pub pad_to: Option<u32>,
    #[serde(default = "default_float32")]
    pub dtype: String,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::spec::num::de_opt_dims"
    )]
    pub reshape: Option<Vec<i64>>,
    #[serde(default, skip_serializing_if = "is_default_container")]
    pub container: StateContainer,
    /// After every part's own transforms and before the pad, as legged_gym's `clip_obs`.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::spec::num::de_opt_range"
    )]
    pub clip: Option<(f64, f64)>,
    #[serde(flatten)]
    pub unknown: BTreeMap<String, serde_json::Value>,
}

impl State {
    pub fn new(components: impl IntoIterator<Item = ConcatPart>) -> Self {
        Self {
            components: components.into_iter().collect(),
            pad_to: None,
            dtype: default_float32(),
            reshape: None,
            container: StateContainer::default(),
            clip: None,
            unknown: BTreeMap::new(),
        }
    }
}

fn is_default_container(container: &StateContainer) -> bool {
    *container == StateContainer::Array
}

checked_codec!(State);

impl State {
    fn check(&self) -> Result<(), String> {
        if self.components.is_empty() {
            return Err("a state input needs at least one component".to_owned());
        }
        if self.components.iter().all(|part| part.role.is_none()) {
            return Err(
                "a state input of only constant parts reads nothing from the env; give it \
                 at least one roled part"
                    .to_owned(),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
