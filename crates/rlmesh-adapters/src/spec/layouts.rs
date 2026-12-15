use rlmesh_protocol::spec::controller::ImageLayout as Layout;
use rlmesh_protocol::spec::plan::Fit;
use serde::{Deserialize, Serialize};

/// Axis layout of an image value.
///
/// A closed vocabulary, like [`RotationEncoding`](crate::spec::RotationEncoding): a new layout
/// is a breaking spec change, not an additive value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ImageLayout {
    #[default]
    Hwc,
    Chw,
}

impl ImageLayout {
    /// Every layout, for consumers exporting the vocabulary.
    pub const ALL: [Self; 2] = [Self::Hwc, Self::Chw];

    /// Wire/display name (matches the JSON form).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hwc => "hwc",
            Self::Chw => "chw",
        }
    }
}

impl From<ImageLayout> for Layout {
    fn from(layout: ImageLayout) -> Self {
        match layout {
            ImageLayout::Hwc => Layout::Hwc,
            ImageLayout::Chw => Layout::Chw,
        }
    }
}

impl crate::spec::accept_set::WireVocab for ImageLayout {
    fn from_wire(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|layout| layout.as_str() == name)
    }

    fn as_wire(self) -> &'static str {
        self.as_str()
    }
}

/// How a resize reconciles a target whose aspect ratio differs from the source.
///
/// A model may declare a preference list ([`AcceptSet`](crate::spec::AcceptSet)); per env, the
/// resolver picks the first mode that needs no disallowed upscale, falling back to `Stretch`.
/// When the aspects already match, every mode is the same uniform scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitMode {
    /// Resize each axis independently to the target (distorts aspect).
    Stretch,
    /// Uniformly scale to cover the target, then center-crop (drops edges).
    Crop,
    /// Uniformly scale to fit within the target, then center-pad with zeros.
    Pad,
}

impl FitMode {
    /// Every fit mode, in the natural preference order (least surprising first).
    pub const ALL: [Self; 3] = [Self::Stretch, Self::Crop, Self::Pad];

    /// Wire/display name (matches the JSON form).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stretch => "stretch",
            Self::Crop => "crop",
            Self::Pad => "pad",
        }
    }
}

impl From<FitMode> for Fit {
    fn from(mode: FitMode) -> Self {
        match mode {
            FitMode::Stretch => Fit::Stretch,
            FitMode::Crop => Fit::Crop,
            FitMode::Pad => Fit::Pad,
        }
    }
}

impl crate::spec::accept_set::WireVocab for FitMode {
    fn from_wire(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|mode| mode.as_str() == name)
    }

    fn as_wire(self) -> &'static str {
        self.as_str()
    }
}

#[cfg(test)]
mod tests {
    use super::ImageLayout;

    #[test]
    fn known_vocab_roundtrips_and_serde_matches_as_str() {
        for layout in ImageLayout::ALL {
            let json = serde_json::to_string(&layout).expect("serialize");
            assert_eq!(json.trim_matches('"'), layout.as_str());
            let back: ImageLayout = serde_json::from_str(&json).expect("deserialize");
            assert_eq!(back, layout);
        }
    }

    #[test]
    fn unknown_layout_is_rejected() {
        assert!(serde_json::from_str::<ImageLayout>("\"nhwc\"").is_err());
    }
}
