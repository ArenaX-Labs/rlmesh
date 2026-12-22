//! The sparse env-side tags users author over a gymnasium space.
//!
//! Tags carry only semantics: the role each observation entry plays and how to read it
//! (image layout, rotation encoding, value range). Structure (widths, dtypes, bounds) comes
//! from the space; `join` validates the tags against it and derives the
//! [`EnvFeatures`](super::env::EnvFeatures) the resolver consumes.

use std::collections::BTreeMap;

use super::conventions::Polarity;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::AcceptSet;
use super::FrameRef;
use super::action::Action;
use super::layouts::ImageLayout;
use super::leaf_codec::leaf_codec;
use super::model::{NodeShape, TreeNode, deserialize_node};
use super::rotations::RotationEncoding;

/// A camera image entry's semantics. Width, height and channels come from the space;
/// only the layout and the upside-down flag are carried.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageTag {
    pub role: String,
    #[serde(default)]
    pub layout: ImageLayout,
    #[serde(default)]
    pub upside_down: bool,
    /// The body part this leaf sits on, when the role repeats across a body
    /// (`left_arm`, `head`, ...): an identity key the resolver matches on, not
    /// a value it checks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub part: Option<String>,
    /// Unrecognized additive fields, retained verbatim for round-trip and
    /// surfaced to the publish-door `reject_unknowns` guard.
    #[serde(flatten)]
    pub unknown: BTreeMap<String, serde_json::Value>,
}

/// A numeric proprioception entry's semantics. The width comes from the space; an
/// `encoding` declares a rotation representation (its width is checked against the
/// space) and `range` overrides infinite space bounds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StateTag {
    pub role: String,
    #[serde(default)]
    pub encoding: Option<AcceptSet<RotationEncoding>>,
    #[serde(default, deserialize_with = "crate::spec::num::de_opt_range")]
    pub range: Option<(f64, f64)>,
    /// The coordinate frame this feature's values are expressed in, when the
    /// role is an absolute pose.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<FrameRef>,
    /// Where this feature's numbers come from: `sensed`, `estimated` or
    /// `privileged` (see [`PROVENANCES`](super::PROVENANCES)).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<FrameRef>,
    /// The body part this feature belongs to; see [`ImageTag::part`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub part: Option<String>,
    /// The axis names of this feature in the order the env emits them, one
    /// per element of the space leaf (checked at `join`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub labels: Option<Vec<String>>,
    /// Openness (`open`) or closedness (`close`) for a gripper reading
    /// (`proprio/gripper_pos`); see `Polarity`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polarity: Option<Polarity>,
    /// The SI size of one unit of these values (1.0 for radians or metres).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::spec::num::de_opt_number"
    )]
    pub unit: Option<f64>,
    /// Unrecognized additive fields, retained for round-trip (see [`ImageTag`]).
    #[serde(flatten)]
    pub unknown: BTreeMap<String, serde_json::Value>,
}

/// A text entry's semantics (typically the task instruction).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextTag {
    pub role: String,
    /// Unrecognized additive fields, retained for round-trip (see [`ImageTag`]).
    #[serde(flatten)]
    pub unknown: BTreeMap<String, serde_json::Value>,
}

impl ImageTag {
    /// An `hwc`, upright camera tagged `role`.
    pub fn new(role: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            layout: ImageLayout::default(),
            upside_down: false,
            part: None,
            unknown: BTreeMap::new(),
        }
    }
}

impl StateTag {
    /// A state feature tagged `role`, with nothing else declared.
    pub fn new(role: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            encoding: None,
            range: None,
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

impl TextTag {
    /// A text feature tagged `role`.
    pub fn new(role: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            unknown: BTreeMap::new(),
        }
    }
}

impl Default for Field {
    /// A role-less field of `dim` 0: set `dim`, and `role` unless it is a skip.
    fn default() -> Self {
        Self {
            role: None,
            dim: 0,
            encoding: None,
            range: None,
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

impl Field {
    /// A field of `dim` elements carrying `role`, every other field at its default.
    pub fn new(role: impl Into<String>, dim: u32) -> Self {
        Self {
            role: Some(role.into()),
            dim,
            ..Self::default()
        }
    }
}

#[derive(Deserialize)]
struct FieldWire {
    #[serde(default)]
    role: Option<String>,
    #[serde(deserialize_with = "crate::spec::num::de_count")]
    dim: u32,
    #[serde(default)]
    encoding: Option<AcceptSet<RotationEncoding>>,
    #[serde(default, deserialize_with = "crate::spec::num::de_opt_range")]
    range: Option<(f64, f64)>,
    #[serde(default)]
    frame: Option<FrameRef>,
    #[serde(default)]
    provenance: Option<FrameRef>,
    #[serde(default)]
    part: Option<String>,
    #[serde(default)]
    labels: Option<Vec<String>>,
    #[serde(default)]
    polarity: Option<Polarity>,
    #[serde(default, deserialize_with = "crate::spec::num::de_opt_number")]
    unit: Option<f64>,
    /// Unrecognized additive fields, captured instead of hard-erroring so a
    /// newer writer's field survives an older reader; the publish gate rejects
    /// a bare one.
    #[serde(flatten)]
    unknown: BTreeMap<String, serde_json::Value>,
}

impl TryFrom<FieldWire> for Field {
    type Error = String;

    fn try_from(wire: FieldWire) -> Result<Self, Self::Error> {
        if wire.dim < 1 {
            return Err(format!("state field dim must be >= 1, got {}", wire.dim));
        }
        if wire.role.is_none()
            && (wire.encoding.is_some()
                || wire.range.is_some()
                || wire.frame.is_some()
                || wire.provenance.is_some()
                || wire.part.is_some()
                || wire.labels.is_some()
                || wire.polarity.is_some()
                || wire.unit.is_some())
        {
            return Err(
                "a role-less field (a skip) cannot carry an encoding, range, frame, \
                 provenance, part, labels, polarity or unit"
                    .to_owned(),
            );
        }
        let locus = format!("state field {:?}", wire.role);
        crate::spec::conventions::check_unit(wire.unit, &locus)?;
        if let Some(labels) = &wire.labels {
            crate::spec::labels::check_labels(labels, &locus)?;
            if labels.len() != wire.dim as usize {
                return Err(format!(
                    "{locus}: declares dim {} but names {} labels; one label per element",
                    wire.dim,
                    labels.len()
                ));
            }
        }
        Ok(Field {
            role: wire.role,
            dim: wire.dim,
            encoding: wire.encoding,
            range: wire.range,
            frame: wire.frame,
            provenance: wire.provenance,
            part: wire.part,
            labels: wire.labels,
            polarity: wire.polarity,
            unit: wire.unit,
            unknown: wire.unknown,
        })
    }
}

/// One contiguous field of a flat numeric observation leaf.
///
/// The observation-side mirror of [`Actuator`](super::action::Actuator): `dim >= 1`
/// elements carrying a `role`, at an offset implied by order within a [`SplitLayout`]. A
/// field with no `role` is a skip: it takes up width but produces no feature.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "FieldWire")]
pub struct Field {
    #[serde(default)]
    pub role: Option<String>,
    pub dim: u32,
    #[serde(default)]
    pub encoding: Option<AcceptSet<RotationEncoding>>,
    #[serde(default)]
    pub range: Option<(f64, f64)>,
    /// The coordinate frame this field's values are expressed in; see
    /// [`StateTag::frame`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<FrameRef>,
    /// Where this field's numbers come from; see [`StateTag::provenance`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<FrameRef>,
    /// The body part this field belongs to; see [`ImageTag::part`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub part: Option<String>,
    /// The axis names of this field, `dim` of them; see [`StateTag::labels`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub labels: Option<Vec<String>>,
    /// Unrecognized additive fields, retained for round-trip (see [`ImageTag`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polarity: Option<Polarity>,
    /// The SI size of one unit of these values (1.0 for radians or metres).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::spec::num::de_opt_number"
    )]
    pub unit: Option<f64>,
    #[serde(flatten)]
    pub unknown: BTreeMap<String, serde_json::Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SplitLayoutWire {
    fields: Vec<Field>,
}

impl TryFrom<SplitLayoutWire> for SplitLayout {
    type Error = String;

    fn try_from(wire: SplitLayoutWire) -> Result<Self, Self::Error> {
        if wire.fields.is_empty() {
            return Err("a state layout needs at least one field".to_owned());
        }
        let mut seen = std::collections::BTreeSet::new();
        for field in &wire.fields {
            if let Some(role) = field.role.as_deref()
                && !seen.insert((
                    role,
                    field.part.as_deref(),
                    field.provenance.as_ref().map(FrameRef::as_str),
                ))
            {
                return Err(match &field.part {
                    Some(part) => format!(
                        "a state layout declares role {role:?} under part {part:?} more than once"
                    ),
                    None => format!("a state layout declares role {role:?} more than once"),
                });
            }
        }
        Ok(SplitLayout {
            fields: wire.fields,
        })
    }
}

/// An ordered split of one flat numeric observation leaf into role fields.
///
/// Field offsets accumulate in order, and the widths must sum to the leaf width. Use it
/// when an env returns a flat `Box` whose fixed index ranges mean different things.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "SplitLayoutWire")]
pub struct SplitLayout {
    pub fields: Vec<Field>,
}

impl SplitLayout {
    /// A split into `fields`, in order.
    pub fn new(fields: impl IntoIterator<Item = Field>) -> Self {
        Self {
            fields: fields.into_iter().collect(),
        }
    }
}

/// One observation *leaf*: the semantics of a single space leaf, tagged by the
/// kind of leaf it describes.
///
/// A malformed payload of a known `type` is an error; an unknown `type` parses as
/// [`Unknown`](ObsLeaf::Unknown) and round-trips verbatim. It produces no feature, and
/// resolution fails only if a model input references its `role`.
#[derive(Debug, Clone, PartialEq)]
pub enum ObsLeaf {
    Image(ImageTag),
    State(StateTag),
    Split(SplitLayout),
    Text(TextTag),
    /// An observation kind this core does not define. `role` is the raw object's
    /// top-level `role` string, if any (without one it cannot be referenced); `raw`
    /// re-serializes unchanged.
    Unknown {
        kind: String,
        role: Option<String>,
        raw: serde_json::Value,
    },
}

leaf_codec! {
    leaf: ObsLeaf,
    known_ref: ObsLeafKnownRef,
    missing_type_msg: "an observation leaf needs a string \"type\"",
    lift_role: yes,
    variants: {
        Image(ImageTag) = "image",
        State(StateTag) = "state",
        Split(SplitLayout) = "split",
        Text(TextTag) = "text",
    }
}

/// A node in the recursive env observation tree: a leaf, a `Dict` of named
/// sub-nodes, or a `Tuple` of positional sub-nodes.
///
/// The container type is the space's: a `Dict` node maps a `Dict` space, a `Tuple` node a
/// `Tuple` space, and a single-leaf observation is a bare [`Leaf`](ObsNode::Leaf). On the
/// wire a JSON array is a `Tuple`, an object whose `"type"` is a string is a `Leaf`, and
/// any other object is a `Dict`, so a `Dict` child may not be named `"type"`.
#[derive(Debug, Clone, PartialEq)]
pub enum ObsNode {
    Leaf(ObsLeaf),
    Dict(BTreeMap<String, ObsNode>),
    Tuple(Vec<ObsNode>),
}

impl From<ObsLeaf> for ObsNode {
    fn from(leaf: ObsLeaf) -> Self {
        ObsNode::Leaf(leaf)
    }
}

macro_rules! obs_leaf_from {
    ($($tag:ident => $variant:ident),+ $(,)?) => {$(
        impl From<$tag> for ObsLeaf {
            fn from(tag: $tag) -> Self {
                ObsLeaf::$variant(tag)
            }
        }

        impl From<$tag> for ObsNode {
            fn from(tag: $tag) -> Self {
                ObsNode::Leaf(ObsLeaf::$variant(tag))
            }
        }
    )+};
}

obs_leaf_from!(ImageTag => Image, StateTag => State, SplitLayout => Split, TextTag => Text);

impl TreeNode for ObsNode {
    type Leaf = ObsLeaf;

    const KIND: &'static str = "observation";

    fn from_shape(shape: NodeShape<<Self as TreeNode>::Leaf, Self>) -> Self {
        match shape {
            NodeShape::Leaf(leaf) => ObsNode::Leaf(leaf),
            NodeShape::Dict(map) => ObsNode::Dict(map),
            NodeShape::Tuple(items) => ObsNode::Tuple(items),
        }
    }
}

impl Serialize for ObsNode {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            ObsNode::Leaf(leaf) => leaf.serialize(serializer),
            ObsNode::Dict(map) => map.serialize(serializer),
            ObsNode::Tuple(items) => items.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for ObsNode {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserialize_node(deserializer)
    }
}

/// The env-side tags: the recursive observation tree plus the action layout. Space leaves
/// the tree does not reach are allowed and carry no semantics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EnvTags {
    pub observation: ObsNode,
    pub action: Action,
}

#[cfg(test)]
mod tests;
