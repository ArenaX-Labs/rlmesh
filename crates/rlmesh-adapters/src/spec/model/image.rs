use std::collections::BTreeMap;
use std::fmt;

use serde::de::{self, SeqAccess, Visitor};
use serde::ser::SerializeSeq;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::spec::layouts::ImageLayout;
use crate::spec::{AcceptSet, FitMode};

fn default_uint8() -> String {
    "uint8".to_owned()
}

fn default_bilinear() -> String {
    "bilinear".to_owned()
}

pub const CROP_MODES: [&str; 2] = ["zoom", "slice"];

pub const CHANNEL_ORDERS: [&str; 2] = ["rgb", "bgr"];

fn default_zoom() -> String {
    "zoom".to_owned()
}

fn default_rgb() -> String {
    "rgb".to_owned()
}

fn is_zoom(mode: &str) -> bool {
    mode == "zoom"
}

fn is_rgb(order: &str) -> bool {
    order == "rgb"
}

#[derive(Debug, Clone, PartialEq, Default)]
pub enum Normalize {
    #[default]
    Off,
    Unit,
    Range(f64, f64),
}

impl Normalize {
    pub fn range(&self) -> Option<(f64, f64)> {
        match self {
            Normalize::Off => None,
            Normalize::Unit => Some((0.0, 1.0)),
            Normalize::Range(low, high) => Some((*low, *high)),
        }
    }
}

impl Serialize for Normalize {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Normalize::Off => serializer.serialize_bool(false),
            Normalize::Unit => serializer.serialize_bool(true),
            Normalize::Range(low, high) => {
                let mut seq = serializer.serialize_seq(Some(2))?;
                seq.serialize_element(low)?;
                seq.serialize_element(high)?;
                seq.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for Normalize {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct NormalizeVisitor;

        impl<'de> Visitor<'de> for NormalizeVisitor {
            type Value = Normalize;

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str("a bool or a normalize range [min, max]")
            }

            fn visit_bool<E: de::Error>(self, value: bool) -> Result<Normalize, E> {
                Ok(if value {
                    Normalize::Unit
                } else {
                    Normalize::Off
                })
            }

            fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Normalize, A::Error> {
                let (low, high) = crate::spec::num::RangeVisitor.visit_seq(seq)?;
                Ok(Normalize::Range(low, high))
            }
        }

        deserializer.deserialize_any(NormalizeVisitor)
    }
}

pub(crate) const MAX_STACK: u32 = 64;

/// A black frame goes through the plan like any other: under `normalize = [-1, 1]` it is `-1.0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StackPad {
    #[default]
    First,
    Black,
}

impl StackPad {
    fn is_first(&self) -> bool {
        matches!(self, StackPad::First)
    }
}

fn de_stack<'de, D>(deserializer: D) -> Result<u32, D::Error>
where
    D: serde::Deserializer<'de>,
{
    crate::spec::num::de_bounded_count(deserializer, "stack", MAX_STACK)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Image {
    pub role: String,
    /// For a role that repeats on a body. `None` takes the env's only camera of the role.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub part: Option<String>,
    #[serde(default, deserialize_with = "crate::spec::num::de_opt_count")]
    pub height: Option<u32>,
    #[serde(default, deserialize_with = "crate::spec::num::de_opt_count")]
    pub width: Option<u32>,
    #[serde(default)]
    pub layout: ImageLayout,
    /// Another count at the env is refused: nothing converts between RGB and grayscale.
    #[serde(
        default,
        deserialize_with = "crate::spec::num::de_opt_count",
        skip_serializing_if = "Option::is_none"
    )]
    pub channels: Option<u32>,
    #[serde(default = "default_uint8")]
    pub dtype: String,
    #[serde(default)]
    pub normalize: Normalize,
    #[serde(default, deserialize_with = "crate::spec::num::de_count")]
    pub lead_dims: u32,
    #[serde(default)]
    pub upside_down: bool,
    #[serde(default = "default_bilinear")]
    pub resample: String,
    /// Off, a target larger than the env's camera is refused.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub allow_upscale: bool,
    /// For a target of another aspect ratio, in preference order: the first that does not enlarge
    /// the frame, unless `allow_upscale` is set. Without one such a target is refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit: Option<AcceptSet<FitMode>>,
    /// Without the camera the frame is filled, which needs `height`, `width` and `channels`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub optional: bool,
    /// The raw 8-bit level, before the normalisation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fill: Option<u8>,
    #[serde(
        default = "crate::spec::num::default_one",
        deserialize_with = "de_stack",
        skip_serializing_if = "crate::spec::num::is_one"
    )]
    pub stack: u32,
    /// Of each side, in `(0, 1]`.
    #[serde(
        default,
        deserialize_with = "crate::spec::num::de_opt_unit_fraction",
        skip_serializing_if = "Option::is_none"
    )]
    pub crop: Option<f64>,
    /// The same box by area: the side is its square root.
    #[serde(
        default,
        deserialize_with = "crate::spec::num::de_opt_unit_fraction",
        skip_serializing_if = "Option::is_none"
    )]
    pub crop_area: Option<f64>,
    /// `zoom` samples the box straight onto the target, as PIL's `resize(box=...)`; `slice` cuts
    /// whole pixels first and resizes those.
    #[serde(default = "default_zoom", skip_serializing_if = "is_zoom")]
    pub crop_mode: String,
    /// A JPEG round trip of the upright frame, before the crop and the resize, for a model trained
    /// on stored JPEGs.
    #[serde(
        default,
        deserialize_with = "crate::spec::num::de_opt_jpeg_quality",
        skip_serializing_if = "Option::is_none"
    )]
    pub jpeg_quality: Option<u8>,
    /// `bgr` swaps after the crop and the resize and before the cast.
    #[serde(default = "default_rgb", skip_serializing_if = "is_rgb")]
    pub channel_order: String,
    /// What the model was trained against, checked against the env's camera and never resized to.
    #[serde(
        default,
        deserialize_with = "crate::spec::num::de_opt_count_pair",
        skip_serializing_if = "Option::is_none"
    )]
    pub render: Option<(u32, u32)>,
    /// Steps back from the current one, oldest first, ending at `0`. `None` is the last `stack`
    /// frames.
    #[serde(
        default,
        deserialize_with = "crate::spec::num::de_offsets",
        skip_serializing_if = "Option::is_none"
    )]
    pub offsets: Option<Vec<i32>>,
    #[serde(default, skip_serializing_if = "StackPad::is_first")]
    pub stack_pad: StackPad,
    #[serde(flatten)]
    pub unknown: BTreeMap<String, serde_json::Value>,
}

impl Image {
    pub fn new(role: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            part: None,
            height: None,
            width: None,
            layout: ImageLayout::default(),
            channels: None,
            dtype: default_uint8(),
            normalize: Normalize::default(),
            lead_dims: 0,
            upside_down: false,
            resample: default_bilinear(),
            allow_upscale: false,
            fit: None,
            optional: false,
            fill: None,
            stack: 1,
            crop: None,
            crop_area: None,
            crop_mode: default_zoom(),
            jpeg_quality: None,
            channel_order: default_rgb(),
            render: None,
            offsets: None,
            stack_pad: StackPad::default(),
            unknown: BTreeMap::new(),
        }
    }
}

#[cfg(test)]
mod tests;
