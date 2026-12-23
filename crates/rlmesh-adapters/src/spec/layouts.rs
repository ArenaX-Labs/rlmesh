use rlmesh_protocol::spec::controller::ImageLayout as Layout;
use rlmesh_protocol::spec::plan::Fit;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ImageLayout {
    #[default]
    Hwc,
    Chw,
}

impl ImageLayout {
    pub const ALL: [Self; 2] = [Self::Hwc, Self::Chw];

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

/// With equal aspect ratios all three are the same scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitMode {
    Stretch,
    Crop,
    Pad,
}

impl FitMode {
    pub const ALL: [Self; 3] = [Self::Stretch, Self::Crop, Self::Pad];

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
