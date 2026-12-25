use std::net::SocketAddr;

use rlmesh_protocol::auth::AddressKey;
use rlmesh_protocol::auth::Credential;
use zeroize::Zeroizing;

use crate::address::host_keys::filed_key;
use crate::address::hosting::local_hosts;
use crate::error::SessionError;
use crate::transport::LinkAuth;
use crate::wire::{CtlError, CtlStatus};

fn paired(base: SocketAddr) -> Option<Credential> {
    crate::pairing::hosts_dir().and_then(|dir| crate::pairing::paired_credential(&dir, base))
}

/// A key file this user may not trust is an error, never passed over.
pub fn credential(base: SocketAddr, key: Option<&AddressKey>) -> Result<Credential, SessionError> {
    let filed = match key.cloned().or_else(|| hosted_key(base)) {
        Some(key) => Some(key),
        None => filed_key(base)?.map(|filed| filed.key),
    };
    let filed = match filed {
        Some(key) => Some(key),
        None if base.ip().is_loopback() => daemon_key()?,
        None => None,
    };
    filed
        .map(|key| key.credential())
        .or_else(|| paired(base))
        .ok_or_else(|| {
            SessionError::Rejected(CtlError::new(
                CtlStatus::Unauthenticated,
                format!(
                    "no key for the session at {base}: join with the address its host printed \
                     (it ends in #key), run `rlmesh host` on this machine, or pair this machine with \
                     the robot's (rlmesh pair HOST)"
                ),
            ))
        })
}

/// Never rlmeshd's key, which gates no link. A host that is not the key's owner learns nothing:
/// the link answers a nonce with an HMAC.
pub fn link_auth(base: SocketAddr, key: Option<&AddressKey>) -> Option<LinkAuth> {
    let key = key
        .cloned()
        .or_else(|| hosted_key(base))
        .or_else(|| filed_key(base).ok().flatten().map(|filed| filed.key))?;
    Some(LinkAuth {
        password: key.link_password(),
        dictionary: None,
    })
}

pub(super) fn hosted_key(base: SocketAddr) -> Option<AddressKey> {
    local_hosts()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&base)
        .map(|(_, key)| key.clone())
}

pub const STATE_DIR_VAR: &str = "RLMESH_STATE_DIR";

pub const LOCAL_KEY: &str = "local.key";

pub fn daemon_dir() -> Option<std::path::PathBuf> {
    if let Some(dir) = std::env::var_os(STATE_DIR_VAR) {
        return Some(dir.into());
    }
    let dir = dirs::state_dir().or_else(dirs::data_local_dir)?;
    Some(dir.join("rlmesh").join("daemon"))
}

/// A key file that does not parse is an error, never passed over for another credential.
fn daemon_key() -> Result<Option<AddressKey>, SessionError> {
    let Some(path) = daemon_dir().map(|dir| dir.join(LOCAL_KEY)) else {
        return Ok(None);
    };
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => Zeroizing::new(text),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(SessionError::Config(format!(
                "rlmeshd's key {}: {err}",
                path.display()
            )));
        }
    };
    text.parse()
        .map(Some)
        .map_err(|err| SessionError::Config(format!("rlmeshd's key {}: {err}", path.display())))
}

/// Renamed into place, so nobody reads half of it.
pub fn write_private(path: &std::path::Path, contents: &[u8]) -> std::io::Result<()> {
    let dir = path
        .parent()
        .ok_or_else(|| std::io::Error::other("no directory"))?;
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(dir)?;
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let partial = dir.join(format!(".{name}.{}.partial", std::process::id()));
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    std::io::Write::write_all(&mut options.open(&partial)?, contents)?;
    std::fs::rename(&partial, path)
}
