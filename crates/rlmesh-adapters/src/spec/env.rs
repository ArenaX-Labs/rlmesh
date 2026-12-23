mod image;
mod state;
mod text;

use crate::path::NodePath;

use super::action::Action;

pub use image::EnvImage;
pub use state::EnvState;
pub use text::EnvText;

#[derive(Debug, Clone, PartialEq)]
pub enum EnvFeature {
    Image(EnvImage),
    State(EnvState),
    Text(EnvText),
}

#[derive(Debug, Clone, PartialEq)]
pub struct UnknownFeature {
    pub source: NodePath,
    pub role: Option<String>,
    pub kind: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EnvFeatures {
    pub observation: Vec<EnvFeature>,
    pub action: Action,
    pub unknown: Vec<UnknownFeature>,
    pub advisories: Vec<crate::advisory::Advisory>,
}
