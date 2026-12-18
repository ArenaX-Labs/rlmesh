use alloc::string::{String, ToString};

use rlmesh_protocol::auth::AddressKey;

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

/// The highest port a host listens on: the datagram port sits above it.
const MAX_PORT: u16 = u16::MAX - 3;

/// A host address, `host:port` (an IPv6 host keeps its brackets, as a Zenoh locator wants
/// it), or `None`: the one port every traffic class dials.
pub fn host_port(text: &str) -> Option<(String, u16)> {
    let (host, port) = text.rsplit_once(':')?;
    let port: u16 = port.parse().ok()?;
    if host.is_empty() || port == 0 || port > MAX_PORT {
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
    /// The key after `#` was refused.
    Key(rlmesh_protocol::auth::address::AddressKeyError),
}

impl core::fmt::Display for AddressError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Shape => f.write_str("not host:port[/session]#key[/name]"),
            Self::Key(err) => write!(f, "the key after #: {err}"),
        }
    }
}

/// Parses `text`, or why it is not an address with its key.
///
/// # Errors
/// [`AddressError`].
pub fn parse_checked(text: &str) -> Result<Address, AddressError> {
    let shape = parse_shape(text).ok_or(AddressError::Shape)?;
    let (host, port, session, key, name) = shape;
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
    let (place, keyed) = text.trim().split_once('#')?;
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

/// Parses `text`, or `None` when it isn't an address with its key ([`parse_checked`] says why).
pub fn parse(text: &str) -> Option<Address> {
    parse_checked(text).ok()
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
        let a = parse(&alloc::format!("h.local:9000/bench-3#{}/eyes", key())).unwrap();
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
            alloc::format!("h:65534#{}", key()),
            alloc::format!("h:7447/#{}", key()),
            alloc::format!("h:7447#{}/", key()),
            "h:7447#notakey".to_string(),
        ] {
            assert_eq!(parse(&bad), None, "{bad}");
        }
    }

    #[test]
    fn a_key_with_an_unknown_critical_extension_is_refused_by_its_tag_and_a_non_critical_kept() {
        let critical = alloc::format!("h:7447#{}.crl/eyes", key());
        let err = parse_checked(&critical).unwrap_err();
        assert!(alloc::format!("{err}").contains("\"rl\""), "{err}");
        let kept = parse_checked(&alloc::format!("h:7447#{}.naa/eyes", key())).unwrap();
        assert_eq!(kept.key.extensions().len(), 1);
        assert_eq!(parse_checked("nope"), Err(AddressError::Shape));
    }
}
