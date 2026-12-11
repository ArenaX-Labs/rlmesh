//! Pairing a machine with a host over the network: [`pair`],
//! [`PairService`], [`HostFile`], [`paired_credential`].

use std::path::PathBuf;

use rlmesh_session_core::crypto::StaticKeypair;

use crate::wire::PairInfo;

mod machine;
pub use machine::{HostFile, PairService, pair, paired_credential};

/// A machine rlmeshd approved: what it stores.
pub struct Paired {
    /// rlmeshd's answer, its host key checked against the one XX
    /// authenticated.
    pub info: PairInfo,
    /// The key this machine attaches with from now on.
    pub device: StaticKeypair,
}

/// Where a paired machine keeps its host files: `rlmesh/hosts` in
/// `$XDG_CONFIG_HOME`, else in `~/.config` (on every OS).
pub fn hosts_dir() -> Option<PathBuf> {
    let config = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|dir| !dir.is_empty())
        .map(PathBuf::from)
        .or_else(|| dirs::home_dir().map(|home| home.join(".config")))?;
    Some(config.join("rlmesh").join("hosts"))
}
