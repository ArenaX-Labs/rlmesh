use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TextContainer {
    #[default]
    Str,
    List,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Text {
    pub role: String,
    #[serde(default)]
    pub container: TextContainer,
    /// `None` leaves the input out of the payload when the env has no such text.
    #[serde(default)]
    pub fill: Option<String>,
    #[serde(flatten)]
    pub unknown: BTreeMap<String, serde_json::Value>,
}

impl Text {
    pub fn new(role: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            container: TextContainer::default(),
            fill: None,
            unknown: BTreeMap::new(),
        }
    }
}
