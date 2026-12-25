use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Custom {
    /// A `module:callable`, or `host:<key>` for a callable of this process. Nothing here runs it.
    pub transform: String,
    #[serde(flatten)]
    pub unknown: BTreeMap<String, serde_json::Value>,
}

impl Custom {
    pub fn new(transform: impl Into<String>) -> Self {
        Self {
            transform: transform.into(),
            unknown: BTreeMap::new(),
        }
    }
}
