use alloc::string::{String, ToString};

use rlmesh_protocol::auth::AddressKey;
use rlmesh_protocol::wire::{ParticipantId, SessionId};

/// The session a host address without one names.
pub const DEFAULT_SESSION: &str = "default";
/// The tenant every local session runs in.
pub const TENANT: &str = "local";

/// A parsed address.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Address {
    /// The host's IP or name.
    pub host: String,
    /// Its port, which every traffic class dials.
    pub port: u16,
    /// The session's name or UUID.
    pub session: String,
    /// The session's key.
    pub key: AddressKey,
    /// A participant name, when the address carries one.
    pub name: Option<String>,
}

/// A host address, `host:port` (an IPv6 host keeps its brackets, as a Zenoh locator wants
/// it), or `None`: the one port every traffic class dials.
pub fn host_port(text: &str) -> Option<(String, u16)> {
    let (host, port) = text.rsplit_once(':')?;
    let port: u16 = port.parse().ok()?;
    if host.is_empty() || port == 0 {
        return None;
    }
    Some((host.to_string(), port))
}

/// Why an address was refused: its key's own reason (an unknown critical extension names its
/// tag), or a shape that is not `host:port[/session]#key[/name]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AddressError {
    /// Not `host:port[/session]#key[/name]`.
    Shape,
    /// The session is neither a name of `[A-Za-z0-9._-]` nor a UUID, or its name starts with
    /// `_`, which is reserved.
    Session,
    /// The key after `#` was refused.
    Key(rlmesh_protocol::auth::address::AddressKeyError),
}

impl core::fmt::Display for AddressError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Shape => f.write_str("not host:port[/session]#key[/name]"),
            Self::Session => {
                f.write_str("a session is a name of [A-Za-z0-9._-], not starting with _, or a UUID")
            }
            Self::Key(err) => write!(f, "the key after #: {err}"),
        }
    }
}

/// Parses `text`, or why it is not an address with its key.
///
/// # Errors
/// [`AddressError`].
pub fn parse(text: &str) -> Result<Address, AddressError> {
    let shape = parse_shape(text).ok_or(AddressError::Shape)?;
    let (host, port, session, key, name) = shape;
    let named = !session.starts_with('_') && ParticipantId::new(&session).is_ok();
    if !named && session.parse::<SessionId>().is_err() {
        return Err(AddressError::Session);
    }
    Ok(Address {
        host,
        port,
        session,
        key: key.parse().map_err(AddressError::Key)?,
        name,
    })
}

#[allow(clippy::type_complexity)]
fn parse_shape(text: &str) -> Option<(String, u16, String, &str, Option<String>)> {
    let text = text.trim();
    let text = text.strip_prefix("rlmesh://").unwrap_or(text);
    let (place, keyed) = text.split_once('#')?;
    let (key, name) = match keyed.split_once('/') {
        Some((key, name)) if !name.is_empty() => (key, Some(name.to_string())),
        Some(_) => return None,
        None => (keyed, None),
    };
    let (hostport, session) = match place.split_once('/') {
        Some((hostport, session)) if !session.is_empty() => (hostport, session),
        Some(_) => return None,
        None => (place, DEFAULT_SESSION),
    };
    let (host, port) = host_port(hostport)?;
    Some((host, port, session.to_string(), key, name))
}

#[cfg(test)]
mod tests {
    use rlmesh_protocol::auth::address::base32;

    use super::*;

    fn key() -> String {
        alloc::format!("{}.{}", base32(&[1; 32]), base32(&[2; 32]))
    }

    #[test]
    fn a_host_address_names_the_default_session() {
        let a = parse(&alloc::format!("192.168.1.20:7447#{}", key())).unwrap();
        assert_eq!(
            (a.host.as_str(), a.port, a.session.as_str(), a.name),
            ("192.168.1.20", 7447, DEFAULT_SESSION, None)
        );
        assert_eq!(a.key, key().parse().unwrap());
    }

    #[test]
    fn a_session_and_a_name_are_read() {
        let a = parse(&alloc::format!(
            "rlmesh://h.local:9000/bench-3#{}/eyes",
            key()
        ))
        .unwrap();
        assert_eq!(
            (
                a.host.as_str(),
                a.port,
                a.session.as_str(),
                a.name.as_deref()
            ),
            ("h.local", 9000, "bench-3", Some("eyes"))
        );
    }

    #[test]
    fn anything_else_is_refused() {
        for bad in [
            "192.168.1.20:7447".to_string(),
            alloc::format!("192.168.1.20#{}", key()),
            alloc::format!(":7447#{}", key()),
            alloc::format!("h:0#{}", key()),
            alloc::format!("h:7447/#{}", key()),
            alloc::format!("h:7447#{}/", key()),
            "h:7447#notakey".to_string(),
        ] {
            assert!(parse(&bad).is_err(), "{bad}");
        }
        for session in ["bench/3", "_hosts", "be nch"] {
            let bad = alloc::format!("h:7447/{session}#{}", key());
            assert_eq!(parse(&bad), Err(AddressError::Session), "{bad}");
        }
        let highest = alloc::format!("h:65535/{}#{}", SessionId::named("a"), key());
        assert_eq!(parse(&highest).unwrap().port, 65535);
    }

    #[test]
    fn a_key_with_an_unknown_critical_extension_is_refused_by_its_tag_and_a_non_critical_kept() {
        let critical = alloc::format!("h:7447#{}.crl/eyes", key());
        let err = parse(&critical).unwrap_err();
        assert!(alloc::format!("{err}").contains("\"rl\""), "{err}");
        let kept = parse(&alloc::format!("h:7447#{}.naa/eyes", key())).unwrap();
        assert_eq!(kept.key.extensions().len(), 1);
        assert_eq!(parse("nope"), Err(AddressError::Shape));
    }
}
