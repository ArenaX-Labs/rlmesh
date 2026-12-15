//! The runtime identity a non-Rust host reports about itself.

use std::collections::HashMap;
use std::sync::RwLock;

/// Advisory runtime identity supplied by a non-Rust host (e.g. the Python SDK)
/// to describe itself.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PeerInfoOverride {
    /// Implementation language, e.g. `"python"`.
    pub language: String,
    /// Language runtime version, e.g. `"3.11.4"`.
    pub language_version: String,
    /// Package/build version of the host SDK.
    pub package_version: String,
    /// Operating system, e.g. `"linux"`, `"macos"`.
    pub os: String,
    /// OS version/release.
    pub os_version: String,
    /// CPU architecture, e.g. `"x86_64"`.
    pub arch: String,
    /// High-value framework versions for debugging (e.g. `{"numpy":"1.26.4"}`).
    pub framework_versions: HashMap<String, String>,
    /// Additional advisory key/value diagnostics.
    pub extra: HashMap<String, String>,
}

static PEER_INFO_OVERRIDE: RwLock<Option<PeerInfoOverride>> = RwLock::new(None);

/// Install (or replace) the process-wide [`PeerInfoOverride`].
pub fn set_peer_info_override(info: PeerInfoOverride) {
    if let Ok(mut guard) = PEER_INFO_OVERRIDE.write() {
        *guard = Some(info);
    }
}

/// The installed process-wide [`PeerInfoOverride`], if any.
pub fn peer_info_override() -> Option<PeerInfoOverride> {
    PEER_INFO_OVERRIDE
        .read()
        .ok()
        .and_then(|guard| guard.clone())
}

/// Edit the process-wide [`PeerInfoOverride`] in place, starting from an empty
/// one when none is installed, so a host can add one field (e.g. an
/// [`extra`](PeerInfoOverride::extra) key) without clobbering the rest.
pub fn update_peer_info_override(edit: impl FnOnce(&mut PeerInfoOverride)) {
    if let Ok(mut guard) = PEER_INFO_OVERRIDE.write() {
        edit(guard.get_or_insert_with(PeerInfoOverride::default));
    }
}
