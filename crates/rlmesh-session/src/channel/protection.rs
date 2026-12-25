use std::net::IpAddr;

use crate::crypto::Security;
use crate::error::SessionError;

use super::suites::env_text;

pub const PROTECTION_VAR: &str = "RLMESH_PAIR_PROTECTION";

pub const MIN_PROTECTION_VAR: &str = "RLMESH_PAIR_MIN_PROTECTION";

pub fn protection_name(level: Security) -> &'static str {
    match level {
        Security::Mac => "integrity",
        Security::Seal => "encrypted",
    }
}

pub(super) fn default_protection(ip: IpAddr) -> Security {
    if ip.is_loopback() {
        Security::Mac
    } else {
        Security::Seal
    }
}

pub fn parse_protection(text: &str) -> Result<Security, SessionError> {
    match text.trim().to_ascii_lowercase().as_str() {
        "integrity" => Ok(Security::Mac),
        "encrypted" => Ok(Security::Seal),
        other => Err(SessionError::Config(format!(
            "unknown payload protection {other:?}: use integrity or encrypted"
        ))),
    }
}

pub fn protection_from_env(var: &str) -> Result<Option<Security>, SessionError> {
    env_text(var)?
        .map(|text| {
            parse_protection(&text).map_err(|err| SessionError::Config(format!("{var}: {err}")))
        })
        .transpose()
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
