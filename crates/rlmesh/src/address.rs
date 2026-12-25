use crate::{Error, Result};
use std::{fmt, str::FromStr};

pub(crate) fn env_address(text: &str) -> String {
    rlmesh_session::address::defaulting_participant(text, rlmesh_session::address::DEFAULT_ENV)
}

pub(crate) fn bare_port(text: &str) -> Option<String> {
    let port = text.trim();
    (!port.is_empty() && port.bytes().all(|b| b.is_ascii_digit())).then(|| {
        format!(
            "{port:?} is a bare port, which names no host: write \":{port}\" for this machine's \
             port {port} (or \"host:{port}\")"
        )
    })
}

/// Why `text` is no address of a program called something like `name`, and what to write.
pub fn refusal(text: &str, name: &str) -> Option<String> {
    if is_v2(text) {
        return None;
    }
    if let Some(why) = bare_port(text) {
        return Some(why);
    }
    let shown = redact(text.trim());
    let named = rlmesh_session::address::defaulting_participant(&shown, name);
    Some(if shown.contains("://") {
        format!(
            "{shown:?} has a scheme, as addresses of RLMesh 0.1 had: write \"host:port/{name}\", \
             with 0.2 on both sides"
        )
    } else if named != shown {
        format!("{shown:?} names no program there: write {named:?}, with the name it serves under")
    } else if let Some(host) = lone_host(&shown) {
        format!("{shown:?} has no port: write \"{host}:7447/{name}\", with the server's port")
    } else {
        format!("{shown:?} is no address: write \"host:port/{name}\", with a port of at most 65535")
    })
}

fn lone_host(text: &str) -> Option<String> {
    if text.parse::<std::net::Ipv6Addr>().is_ok() {
        return Some(format!("[{text}]"));
    }
    let bracketed = text.starts_with('[') && text.ends_with(']');
    (bracketed || !text.is_empty() && !text.contains(':')).then(|| text.to_string())
}

pub(crate) fn is_v2(text: &str) -> bool {
    let text = text.trim();
    if let Some((scheme, _)) = text.split_once("://")
        && !matches!(scheme, "rlmesh" | "lockstep")
    {
        return false;
    }
    rlmesh_session::address::is_v2_address(text)
}

pub(crate) fn redact(text: &str) -> String {
    rlmesh_session::address::redact(text)
}

/// A remote session participant address. `Display` and `Debug` leave its
/// key out; [`as_str`](Self::as_str) keeps it for dialing.
#[derive(Clone, PartialEq, Eq)]
pub enum ConnectAddress {
    /// A robot or model in a session (`:0/env`, `host:port/session/name`).
    Lockstep(String),
}
impl ConnectAddress {
    /// Parse a session participant address.
    pub fn parse(value: impl AsRef<str>) -> Result<Self> {
        let value = value.as_ref();
        if let Some(why) = refusal(value, rlmesh_session::address::DEFAULT_ENV) {
            return Err(Error::invalid_argument(why));
        }
        Ok(Self::Lockstep(value.to_string()))
    }

    /// Parse an env's participant address, where a lone `host:port` is
    /// short for `host:port/env`.
    pub fn env(value: impl AsRef<str>) -> Result<Self> {
        Self::parse(env_address(value.as_ref()))
    }
    /// The participant address as a string.
    pub fn as_str(&self) -> String {
        match self {
            Self::Lockstep(value) => value.clone(),
        }
    }
}
impl fmt::Display for ConnectAddress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&redact(&self.as_str()))
    }
}
impl fmt::Debug for ConnectAddress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lockstep(value) => f.debug_tuple("Lockstep").field(&redact(value)).finish(),
        }
    }
}
impl FromStr for ConnectAddress {
    type Err = Error;
    fn from_str(value: &str) -> Result<Self> {
        Self::parse(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn v1_endpoints_require_a_01_runner() {
        for address in [
            "tcp://host:1",
            "unix:///tmp/env.sock",
            "https://host",
            "https://host:443#key/env",
            "tcp://host:1#key/env",
            "unix:///tmp/env.sock#key/env",
        ] {
            for parsed in [ConnectAddress::parse(address), ConnectAddress::env(address)] {
                let why = parsed.unwrap_err().to_string();
                assert!(why.contains("RLMesh 0.1") && !why.contains("key"), "{why}");
            }
        }
        for address in [":0/env", "host:7447/env", "env"] {
            assert!(ConnectAddress::parse(address).is_ok());
            assert!(ConnectAddress::env(address).is_ok());
        }
    }

    #[test]
    fn a_lone_host_and_port_is_an_envs_address() {
        for (short, full) in [
            ("127.0.0.1:5555", "127.0.0.1:5555/env"),
            (":0", ":0/env"),
            ("lab:7447", "lab:7447/env"),
        ] {
            assert_eq!(ConnectAddress::env(short).unwrap().as_str(), full);
            let why = ConnectAddress::parse(short).unwrap_err().to_string();
            assert!(why.contains(&format!("write {full:?}")), "{why}");
        }
    }

    #[test]
    fn a_host_without_a_port_is_told_what_is_missing() {
        assert_eq!(
            ConnectAddress::env("127.0.0.1").unwrap_err().to_string(),
            "\"127.0.0.1\" has no port: write \"127.0.0.1:7447/env\", with the server's port"
        );
        for host in ["::1", "[::1]"] {
            let why = ConnectAddress::env(host).unwrap_err().to_string();
            assert!(why.contains("no port: write \"[::1]:7447/env\""), "{why}");
        }
    }

    #[test]
    fn a_wrong_port_is_not_called_a_missing_one() {
        for text in ["127.0.0.1:99999", "127.0.0.1:abc", "127.0.0.1:5555:5", ""] {
            assert_eq!(
                ConnectAddress::env(text).unwrap_err().to_string(),
                format!(
                    "{text:?} is no address: write \"host:port/env\", with a port of at most 65535"
                )
            );
        }
    }

    #[test]
    fn a_bare_port_names_the_host_it_needs() {
        for parsed in [ConnectAddress::parse("5555"), ConnectAddress::env("5555")] {
            let why = parsed.unwrap_err().to_string();
            assert!(
                why.contains("bare port") && why.contains("\":5555\""),
                "{why}"
            );
        }
    }
}
