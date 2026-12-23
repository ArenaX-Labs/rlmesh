use std::path::PathBuf;

use rlmesh_protocol::crypto::StaticKeypair;

use crate::wire::PairInfo;

mod machine;
pub use machine::{HostFile, PairService, pair, paired_credential};

pub struct Paired {
    /// Its host key is checked against the one the XX handshake authenticated.
    pub info: PairInfo,
    pub device: StaticKeypair,
}

/// The same place on every OS.
pub fn hosts_dir() -> Option<PathBuf> {
    let config = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|dir| !dir.is_empty())
        .map(PathBuf::from)
        .or_else(|| dirs::home_dir().map(|home| home.join(".config")))?;
    Some(config.join("rlmesh").join("hosts"))
}
