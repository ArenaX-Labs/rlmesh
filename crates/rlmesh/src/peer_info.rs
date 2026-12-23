#![allow(missing_docs)]

use std::collections::HashMap;
use std::sync::RwLock;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PeerInfoOverride {
    pub language: String,
    pub language_version: String,
    pub package_version: String,
    pub os: String,
    pub os_version: String,
    pub arch: String,
    pub framework_versions: HashMap<String, String>,
    pub extra: HashMap<String, String>,
}

static PEER_INFO_OVERRIDE: RwLock<Option<PeerInfoOverride>> = RwLock::new(None);

pub fn set_peer_info_override(info: PeerInfoOverride) {
    if let Ok(mut guard) = PEER_INFO_OVERRIDE.write() {
        *guard = Some(info);
    }
}

pub fn peer_info_override() -> Option<PeerInfoOverride> {
    PEER_INFO_OVERRIDE
        .read()
        .ok()
        .and_then(|guard| guard.clone())
}
