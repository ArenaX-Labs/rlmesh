//! Tags say what a leaf means. Its widths, dtypes and bounds come from the space.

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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageTag {
    pub role: String,
    #[serde(default)]
    pub layout: ImageLayout,
    #[serde(default)]
    pub upside_down: bool,
    /// For a role that repeats on a body: any name both sides spell the same.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub part: Option<String>,
    /// Kept so that they survive an older build, and refused where the tags are published or
    /// resolved.
    #[serde(flatten)]
    pub unknown: BTreeMap<String, serde_json::Value>,
}

/// `range` only stands in where the space is unbounded; one that disagrees with finite bounds is
/// refused.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StateTag {
    pub role: String,
    #[serde(default)]
    pub encoding: Option<AcceptSet<RotationEncoding>>,
    #[serde(default, deserialize_with = "crate::spec::num::de_opt_range")]
    pub range: Option<(f64, f64)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<FrameRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<FrameRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub part: Option<String>,
    /// In the order the env emits them, one per element.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub labels: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polarity: Option<Polarity>,
    /// The SI size of one unit of these values (0.0174533 for degrees).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::spec::num::de_opt_number"
    )]
    pub unit: Option<f64>,
    #[serde(flatten)]
    pub unknown: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextTag {
    pub role: String,
    #[serde(flatten)]
    pub unknown: BTreeMap<String, serde_json::Value>,
}

impl ImageTag {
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
    pub fn new(role: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            unknown: BTreeMap::new(),
        }
    }
}

impl Default for Field {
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

/// One slice of a [`SplitLayout`], placed by the widths before it. Without a role it is a skip.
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<FrameRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<FrameRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub part: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub labels: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polarity: Option<Polarity>,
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "SplitLayoutWire")]
pub struct SplitLayout {
    pub fields: Vec<Field>,
}

impl SplitLayout {
    pub fn new(fields: impl IntoIterator<Item = Field>) -> Self {
        Self {
            fields: fields.into_iter().collect(),
        }
    }
}

/// An unknown `type` is refused only when a model input asks for its `role`.
#[derive(Debug, Clone, PartialEq)]
pub enum ObsLeaf {
    Image(ImageTag),
    State(StateTag),
    Split(SplitLayout),
    Text(TextTag),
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

/// An array is a Tuple, an object with a string `"type"` a leaf, any other object a Dict, so no
/// Dict key may be named `type`.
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EnvTags {
    pub observation: ObsNode,
    pub action: Action,
}

#[cfg(test)]
mod tests;
