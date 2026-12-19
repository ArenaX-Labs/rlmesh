//! The payload protection level of a pair channel, by name and from the environment.

use std::net::IpAddr;

use crate::crypto::Security;
use crate::error::SessionError;

/// The level a pair server offers when its options name none: `integrity` or `encrypted`
/// (unset: as [`default_protection`] decides for the address it binds).
pub const PROTECTION_VAR: &str = "RLMESH_PAIR_PROTECTION";

/// The lowest level a pair client accepts when its options name none: `integrity` or
/// `encrypted` (unset: integrity).
pub const MIN_PROTECTION_VAR: &str = "RLMESH_PAIR_MIN_PROTECTION";

/// The name of `level`: `integrity` (nobody can alter or forge a message) or `encrypted`
/// (nobody on the network can read observations and actions either).
pub fn protection_name(level: Security) -> &'static str {
    match level {
        Security::Mac => "integrity",
        Security::Seal => "encrypted",
    }
}

/// The level a pair server bound at `ip` offers when neither its options nor
/// [`PROTECTION_VAR`] name one: integrity on loopback, where only this machine reaches it, and
/// encrypted on any other address, the unspecified (wildcard) one included.
pub fn default_protection(ip: IpAddr) -> Security {
    if ip.is_loopback() {
        Security::Mac
    } else {
        Security::Seal
    }
}

/// The level named `text` (`integrity` or `encrypted`, any case).
///
/// # Errors
/// [`SessionError::Config`] for another word.
pub fn parse_protection(text: &str) -> Result<Security, SessionError> {
    match text.trim().to_ascii_lowercase().as_str() {
        "integrity" => Ok(Security::Mac),
        "encrypted" => Ok(Security::Seal),
        other => Err(SessionError::Config(format!(
            "unknown payload protection {other:?}: use integrity or encrypted"
        ))),
    }
}

/// The level the environment variable `var` names (`None`: unset or empty).
///
/// # Errors
/// [`SessionError::Config`] naming the variable when it names no level.
pub fn protection_from_env(var: &str) -> Result<Option<Security>, SessionError> {
    match std::env::var(var) {
        Ok(text) if !text.trim().is_empty() => parse_protection(&text)
            .map(Some)
            .map_err(|err| SessionError::Config(format!("{var}: {err}"))),
        _ => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_level_reads_by_its_name_and_names_itself() {
        for level in [Security::Mac, Security::Seal] {
            assert_eq!(parse_protection(protection_name(level)).unwrap(), level);
        }
        assert_eq!(parse_protection(" Encrypted ").unwrap(), Security::Seal);
        let err = parse_protection("seal").unwrap_err().to_string();
        assert!(err.contains("integrity or encrypted"), "{err}");
    }

    #[test]
    fn a_server_defaults_to_integrity_on_loopback_and_encrypted_elsewhere() {
        for (ip, level) in [
            ("127.0.0.1", Security::Mac),
            ("127.3.2.1", Security::Mac),
            ("::1", Security::Mac),
            ("0.0.0.0", Security::Seal),
            ("::", Security::Seal),
            ("10.0.0.7", Security::Seal),
            ("fe80::1", Security::Seal),
        ] {
            assert_eq!(default_protection(ip.parse().unwrap()), level, "{ip}");
        }
    }
}
