//! ```text
//! participant address  [rlmesh://][host/][session/]participant
//! session address      [rlmesh://][host/][session]
//! ```
//!
//! A first segment with a port, a dot or brackets, or `localhost`, is a host. A key may follow
//! the session, `127.0.0.1:7447/bench-3#{key}/arm`: its holder attaches as device `local`, so
//! nothing prints it but an invite.

mod credentials;
mod host_keys;
mod hosting;

pub(crate) use host_keys::KeyFile;
pub(crate) use hosting::{open_listener_tuned, open_one_link, or_not_session, taken};

pub use credentials::{LOCAL_KEY, STATE_DIR_VAR, credential, daemon_dir, link_auth, write_private};
pub use hosting::{
    HostingOptions, Placed, connect, host_at, host_at_with, open_listener, place, place_with,
};

use std::fmt;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, ToSocketAddrs};
use std::str::FromStr;
use std::time::Duration;

pub use rlmesh_protocol::auth::AddressKey;
use rlmesh_protocol::auth::address::{base32, unbase32};
use rlmesh_protocol::auth::{Credential, HostIdentity};
use zeroize::Zeroizing;

use crate::address::credentials::hosted_key;
use crate::address::host_keys::filed_key;
use crate::address::hosting::{listening, local_host, local_host_keyed, open_client};
use crate::clock::SystemMonotonicClock;
use crate::error::SessionError;
use crate::participant::{Participant, ParticipantConfig};
#[cfg(doc)]
use crate::server::SessionServer;
use crate::transport::{LinkAuth, Transport};
use crate::wire::{CtlError, CtlStatus, ParticipantId, PriorityClass, Role, SessionId, TenantId};

pub const DEFAULT_PORT: u16 = 7447;
pub const PORT_VAR: &str = "RLMESH_PORT";

pub fn well_known_port() -> Result<u16, SessionError> {
    match std::env::var_os(PORT_VAR) {
        Some(port) => port
            .to_string_lossy()
            .trim()
            .parse()
            .map_err(|_| SessionError::Config(format!("{PORT_VAR}={port:?} is not a port"))),
        None => Ok(DEFAULT_PORT),
    }
}
pub const DEFAULT_SESSION: &str = "default";
pub const TENANT: &str = "local";
pub const SCHEME: &str = "rlmesh://";
pub const LEASE_GRACE: Duration = Duration::from_millis(250);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostName {
    /// Empty for `:7447`; an IPv6 without its brackets.
    pub name: String,
    pub port: Option<u16>,
}

impl fmt::Display for HostName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.name.contains(':') {
            write!(f, "[{}]", self.name)?;
        } else {
            f.write_str(&self.name)?;
        }
        match self.port {
            Some(port) => write!(f, ":{port}"),
            None => Ok(()),
        }
    }
}

pub const HOST_IDENTITY_VAR: &str = "RLMESH_HOST_IDENTITY";

/// The text is `{static}.{sign}.{local}`, each base32: a secret.
pub fn launch_identity() -> Result<(Zeroizing<String>, AddressKey), SessionError> {
    let mut secrets = Zeroizing::new([[0_u8; 32]; 3]);
    for secret in secrets.iter_mut() {
        rlmesh_protocol::crypto::Rng::fill_bytes(&mut crate::host::OsRng, secret)
            .map_err(|err| SessionError::Config(err.to_string()))?;
    }
    let text = Zeroizing::new(secrets.iter().map(base32).collect::<Vec<_>>().join("."));
    let [mut noise, mut sign, mut local] = *secrets;
    let identity = HostIdentity::from_secrets(&mut noise, &mut sign, &mut local);
    Ok((text, AddressKey::of(&identity)))
}

pub fn identity_key(identity: &str) -> Result<AddressKey, SessionError> {
    Ok(AddressKey::of(&host_identity(identity)?))
}

pub fn launched_address(identity: &str, session: &str) -> Result<Address, SessionError> {
    let mut address = Address::session(session)?;
    if address.host.is_none() {
        return Err(invalid(session, "names no host (host:port[/session])"));
    }
    if address.key.is_some() {
        return Err(invalid(session, "carries a key already"));
    }
    address.key = Some(identity_key(identity)?);
    Ok(address)
}

pub(crate) fn launched_identity() -> Result<Option<HostIdentity>, SessionError> {
    let Some(text) = std::env::var_os(HOST_IDENTITY_VAR) else {
        return Ok(None);
    };
    host_identity(&Zeroizing::new(text.into_string().unwrap_or_default())).map(Some)
}

fn host_identity(text: &str) -> Result<HostIdentity, SessionError> {
    let bad = || {
        SessionError::Config(format!(
            "a host identity ({HOST_IDENTITY_VAR}) is {{static}}.{{sign}}.{{local}}, each base32"
        ))
    };
    let mut parts = text.trim().split('.').map(unbase32);
    let (Some(Some(noise)), Some(Some(sign)), Some(Some(local)), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(bad());
    };
    let (mut noise, mut sign, mut local) = (
        Zeroizing::new(noise),
        Zeroizing::new(sign),
        Zeroizing::new(local),
    );
    Ok(HostIdentity::from_secrets(
        &mut noise, &mut sign, &mut local,
    ))
}

/// `Display` and `Debug` leave the key out; [`Address::invite`] has it.
#[derive(Clone, PartialEq, Eq)]
pub struct Address {
    pub host: Option<HostName>,
    pub session: Option<String>,
    pub participant: Option<String>,
    pub key: Option<AddressKey>,
    pub insecure: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Placement {
    /// This machine's well-known port: joined when something listens there, else hosted here.
    Local,
    Host(SocketAddr),
    Join(String, u16),
}

fn invalid(text: &str, why: impl fmt::Display) -> SessionError {
    let text = redact(text);
    SessionError::Config(format!("address {text:?}: {why}"))
}

/// The key is a credential: logs and errors show this.
pub fn redact(text: &str) -> String {
    match text.split_once('#') {
        Some((before, rest)) => {
            let after = &rest[rest.find('/').unwrap_or(rest.len())..];
            format!("{before}#…{after}")
        }
        None => text.to_string(),
    }
}

/// A key's extensions go with it, however short: by themselves they do not look like a secret.
pub fn redact_text(text: &str) -> String {
    const SECRET_LEN: usize = 52;
    let secret = |run: &str| {
        run.len() >= SECRET_LEN
            && run
                .chars()
                .all(|c| c.is_ascii_alphabetic() || ('2'..='7').contains(&c))
    };
    let word = |c: char| c.is_ascii_alphanumeric() || c == '.';
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find(word) {
        out.push_str(&rest[..start]);
        rest = &rest[start..];
        let end = rest.find(|c: char| !word(c)).unwrap_or(rest.len());
        let token = &rest[..end];
        let runs: Vec<&str> = token.split('.').collect();
        let keyed = runs.len() > 2 && secret(runs[0]) && secret(runs[1]);
        if keyed || runs.iter().all(|run| secret(run)) {
            out.push('…');
        } else {
            let shown: Vec<&str> = runs
                .into_iter()
                .map(|run| if secret(run) { "…" } else { run })
                .collect();
            out.push_str(&shown.join("."));
        }
        rest = &rest[end..];
    }
    out.push_str(rest);
    out
}

fn is_host(segment: &str) -> bool {
    segment == "localhost"
        || segment.starts_with('[')
        || segment.contains(':')
        || segment.contains('.')
}

fn host_name(text: &str, segment: &str) -> Result<HostName, SessionError> {
    let port = |port: &str| {
        port.parse::<u16>()
            .map_err(|_| invalid(text, format!("port {port:?}")))
    };
    if let Some(rest) = segment.strip_prefix('[') {
        let (name, after) = rest
            .split_once(']')
            .ok_or_else(|| invalid(text, "an unclosed ["))?;
        let port = match after {
            "" => None,
            after => Some(port(after.strip_prefix(':').ok_or_else(|| {
                invalid(text, "a bracketed host takes :port after the ]")
            })?)?),
        };
        return Ok(HostName {
            name: name.to_string(),
            port,
        });
    }
    match segment.rsplit_once(':') {
        Some((name, _)) if name.contains(':') => {
            Err(invalid(text, "bracket an IPv6 host ([fe80::1]:7447)"))
        }
        Some((name, p)) => Ok(HostName {
            name: name.to_string(),
            port: Some(port(p)?),
        }),
        None => Ok(HostName {
            name: segment.to_string(),
            port: None,
        }),
    }
}

fn lockstep_upgrade(text: &str, rest: &str) -> SessionError {
    let segments: Vec<&str> = rest.split('/').collect();
    let new = match segments.as_slice() {
        [base, _tenant, session, robot] => format!("{base}/{session}/{robot}"),
        [base, robot] => format!("{base}/{robot}"),
        _ => "[host/][session/]participant".to_string(),
    };
    let (text, new) = (redact(text), redact(&new));
    SessionError::Config(format!(
        "address {text:?}: lockstep:// addresses are gone; use {new:?}"
    ))
}

fn tenant_upgrade(text: &str, new: String) -> SessionError {
    invalid(text, format!("the tenant left addresses; use {new:?}"))
}

impl Address {
    pub fn participant(text: &str) -> Result<Self, SessionError> {
        Self::parse(text, true)
    }

    pub fn session(text: &str) -> Result<Self, SessionError> {
        Self::parse(text, false)
    }

    fn parse(text: &str, participant: bool) -> Result<Self, SessionError> {
        let trimmed = text.trim();
        if let Some(rest) = trimmed.strip_prefix("lockstep://") {
            return Err(lockstep_upgrade(text, rest));
        }
        let (body, key) = split_key(trimmed.strip_prefix(SCHEME).unwrap_or(trimmed));
        let key = match key {
            Some(key) => Some(key.parse::<AddressKey>().map_err(|err| match err {
                rlmesh_protocol::auth::address::AddressKeyError::Malformed => {
                    invalid(text, "the key after # is not {secret}.{host key}")
                }
                other => invalid(text, format!("the key after #: {other}")),
            })?),
            None => None,
        };
        let body = body.as_str();
        let mut segments: Vec<&str> = if body.is_empty() {
            Vec::new()
        } else {
            body.split('/').collect()
        };
        if segments.iter().any(|s| s.is_empty()) {
            return Err(invalid(text, "an empty segment"));
        }
        let host = match segments.first() {
            Some(first) if is_host(first) => {
                let host = host_name(text, first)?;
                segments.remove(0);
                Some(host)
            }
            _ => None,
        };
        let prefix = host.as_ref().map(|h| format!("{h}/")).unwrap_or_default();
        let (session, name) = match (participant, segments.as_slice()) {
            (true, [name]) => (None, Some(*name)),
            (true, [session, name]) => (Some(*session), Some(*name)),
            (true, []) => {
                return Err(invalid(
                    text,
                    "names no participant ([host/][session/]participant)",
                ));
            }
            (true, [_tenant, session, name]) if host.is_some() => {
                return Err(tenant_upgrade(text, format!("{prefix}{session}/{name}")));
            }
            (false, []) => (None, None),
            (false, [session]) => (Some(*session), None),
            (false, [_tenant, session]) if host.is_some() => {
                return Err(tenant_upgrade(text, format!("{prefix}{session}")));
            }
            (true, _) => {
                return Err(invalid(text, "expected [host/][session/]participant"));
            }
            (false, _) => return Err(invalid(text, "expected [host/][session]")),
        };
        if let Some(session) = session
            && session.parse::<SessionId>().is_err()
        {
            ParticipantId::new(session)
                .map_err(|_| invalid(text, "a session is a name of [A-Za-z0-9._-] or a UUID"))?;
        }
        if session.is_some_and(|s| s.starts_with('_')) {
            return Err(invalid(text, "session names starting with _ are reserved"));
        }
        if let Some(name) = name {
            ParticipantId::new(name).map_err(|e| invalid(text, e))?;
        }
        Ok(Self {
            insecure: false,
            host,
            session: session.map(str::to_string),
            participant: name.map(str::to_string),
            key,
        })
    }

    pub fn session_name(&self) -> &str {
        self.session.as_deref().unwrap_or(DEFAULT_SESSION)
    }

    pub fn session_id(&self) -> SessionId {
        session_id(self.session_name())
    }

    pub fn joining(&self) -> Result<SessionAddress, SessionError> {
        let base = match self.placement() {
            Placement::Local => SocketAddr::from((Ipv4Addr::LOCALHOST, well_known_port()?)),
            Placement::Host(base) => joinable(base),
            Placement::Join(host, port) => resolve(&self.text(false), &host, port)?,
        };
        Ok(SessionAddress {
            key: self.key.clone(),
            ..SessionAddress::new(base, self.session_name())?
        })
    }

    pub fn placement(&self) -> Placement {
        let Some(host) = &self.host else {
            return Placement::Local;
        };
        let local_ip = match host.name.as_str() {
            "" | "localhost" => Some(IpAddr::from(Ipv4Addr::LOCALHOST)),
            name => name
                .parse::<IpAddr>()
                .ok()
                .filter(|ip| ip.is_loopback() || ip.is_unspecified()),
        };
        match (local_ip, host.port) {
            (Some(ip), Some(port)) => Placement::Host(SocketAddr::new(ip, port)),
            (Some(_), None) => Placement::Local,
            (None, port) => Placement::Join(host.name.clone(), port.unwrap_or(DEFAULT_PORT)),
        }
    }
}

pub fn session_id(name: &str) -> SessionId {
    name.parse().unwrap_or_else(|_| SessionId::named(name))
}

impl Address {
    fn text(&self, full: bool) -> String {
        let mut segments = Vec::new();
        if let Some(host) = &self.host {
            segments.push(host.to_string());
        }
        if let Some(session) = &self.session {
            segments.push(session.clone());
        }
        if let Some(key) = &self.key {
            let key = if full { key.to_string() } else { "…".into() };
            match segments.last_mut() {
                Some(last) => *last = format!("{last}#{key}"),
                None => segments.push(format!("#{key}")),
            }
        }
        if let Some(name) = &self.participant {
            segments.push(name.clone());
        }
        segments.join("/")
    }

    /// With its key: a credential.
    pub fn invite(&self) -> String {
        self.text(true)
    }
}

impl fmt::Display for Address {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text(false))
    }
}

impl fmt::Debug for Address {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Address").field(&self.text(false)).finish()
    }
}

fn split_key(text: &str) -> (String, Option<&str>) {
    match text.split_once('#') {
        Some((before, rest)) => {
            let (key, after) = rest.split_at(rest.find('/').unwrap_or(rest.len()));
            (format!("{before}{after}"), Some(key))
        }
        None => (text.to_string(), None),
    }
}

/// An old `lockstep://` address counts as v2, so it meets its upgrade error.
pub fn is_v2_address(text: &str) -> bool {
    let (text, key) = split_key(text.trim());
    if key.is_some() {
        return true;
    }
    let text = text.as_str();
    if text.starts_with(SCHEME) || text.starts_with("lockstep://") {
        return true;
    }
    if text.contains("://") || text.is_empty() {
        return false;
    }
    match text.split_once('/') {
        Some(_) => true,
        None => !is_host(text) && !text.bytes().all(|b| b.is_ascii_digit()),
    }
}

pub const DEFAULT_ENV: &str = "env";

/// `host:port` is short for `host:port/{name}`. In a session address it is that host's default
/// session.
pub fn defaulting_participant(text: &str, name: &str) -> String {
    let trimmed = text.trim();
    let body = trimmed.strip_prefix(SCHEME).unwrap_or(trimmed);
    if body.contains("://") {
        return text.to_string();
    }
    let (body, _) = split_key(body);
    let lone_host_and_port = !body.contains('/')
        && is_host(&body)
        && host_name(&body, &body).is_ok_and(|host| host.port.is_some());
    if lone_host_and_port {
        format!("{trimmed}/{name}")
    } else {
        text.to_string()
    }
}

/// `Display` and `Debug` leave the key out; [`SessionAddress::invite`] has it.
#[derive(Clone, PartialEq, Eq)]
pub struct SessionAddress {
    pub base: SocketAddr,
    pub tenant: TenantId,
    pub name: String,
    pub session: SessionId,
    pub key: Option<AddressKey>,
    /// A paired machine's device key, used before any other.
    pub credential: Option<Credential>,
}

const LOCAL_HOST_TRY: Duration = Duration::from_millis(500);

impl SessionAddress {
    pub fn new(base: SocketAddr, name: &str) -> Result<Self, SessionError> {
        Ok(Self {
            base,
            tenant: TenantId::new(TENANT)?,
            name: name.to_string(),
            session: session_id(name),
            key: None,
            credential: None,
        })
    }

    pub fn credential(&self) -> Result<Credential, SessionError> {
        if let Some(credential) = self.credential.clone() {
            return Ok(credential);
        }
        credential(self.base, self.key.as_ref())
    }

    /// With its key: a credential.
    pub fn invite(&self) -> String {
        self.text(true)
    }

    pub fn link_auth(&self) -> Option<LinkAuth> {
        link_auth(self.base, self.key.as_ref())
    }

    pub fn participant_invite(&self, participant: &str) -> String {
        format!("{}/{participant}", self.invite())
    }

    fn text(&self, full: bool) -> String {
        let host = HostName {
            name: self.base.ip().to_string(),
            port: Some(self.base.port()),
        };
        let mut text = if self.name == DEFAULT_SESSION {
            host.to_string()
        } else {
            format!("{host}/{}", self.name)
        };
        match &self.key {
            Some(key) if full => text.push_str(&format!("#{key}")),
            Some(_) => text.push_str("#…"),
            None => {}
        }
        text
    }
}

fn resolve(text: &str, host: &str, port: u16) -> Result<SocketAddr, SessionError> {
    let unresolved = |kind, why: String| {
        SessionError::Io(std::io::Error::new(
            kind,
            format!("address {:?}: host {host:?}: {why}", redact(text)),
        ))
    };
    (host, port)
        .to_socket_addrs()
        .map_err(|e| unresolved(e.kind(), e.to_string()))?
        .next()
        .ok_or_else(|| unresolved(std::io::ErrorKind::NotFound, "resolves to nothing".into()))
}

pub(crate) fn joinable(base: SocketAddr) -> SocketAddr {
    if base.ip().is_unspecified() {
        SocketAddr::from((Ipv4Addr::LOCALHOST, base.port()))
    } else {
        base
    }
}

impl FromStr for SessionAddress {
    type Err = SessionError;

    fn from_str(text: &str) -> Result<Self, SessionError> {
        Address::session(text)?.joining()
    }
}

impl fmt::Display for SessionAddress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text(false))
    }
}

impl fmt::Debug for SessionAddress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("SessionAddress")
            .field(&self.text(false))
            .finish()
    }
}

impl SessionAddress {
    /// On `CLOCK_MONOTONIC`, so capture times line up with this machine's other processes.
    pub async fn join(
        &self,
        id: &str,
        roles: Vec<Role>,
        priority: PriorityClass,
        host_timeout: Duration,
    ) -> Result<Participant, SessionError> {
        self.join_declaring(id, roles, priority, host_timeout, String::new())
            .await
    }

    pub async fn join_declaring(
        &self,
        id: &str,
        roles: Vec<Role>,
        priority: PriorityClass,
        host_timeout: Duration,
        workflow_edition: String,
    ) -> Result<Participant, SessionError> {
        self.join_with(id, roles, priority, host_timeout, |config| {
            config.workflow_edition = workflow_edition;
        })
        .await
    }

    fn awaits_host_key(&self) -> bool {
        self.credential.is_none()
            && self.key.is_none()
            && local_host(self.base).is_none()
            && self.filed().is_none()
    }

    fn hosted_here(&self) -> Option<Transport> {
        match &self.key {
            Some(key) => local_host_keyed(self.base, key),
            None => local_host(self.base),
        }
    }

    pub async fn reachable(&self, within: Duration) -> bool {
        if self.hosted_here().is_some() {
            return true;
        }
        let deadline = tokio::time::Instant::now() + within;
        loop {
            if tokio::time::timeout_at(deadline, listening(self.base))
                .await
                .unwrap_or(false)
            {
                return true;
            }
            if tokio::time::Instant::now() >= deadline {
                return false;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    fn filed(&self) -> Option<std::path::PathBuf> {
        if self.credential.is_some() || self.key.is_some() || hosted_key(self.base).is_some() {
            return None;
        }
        filed_key(self.base).ok().flatten().map(|filed| filed.path)
    }

    fn refused_filed(&self, err: SessionError) -> SessionError {
        match (err, self.filed()) {
            (SessionError::Rejected(refusal), Some(path))
                if refusal.status == CtlStatus::Unauthenticated =>
            {
                SessionError::Rejected(CtlError::new(
                    CtlStatus::Unauthenticated,
                    format!(
                        "the session host at {} refused the key on file for it ({}): the key on \
                         file is not this host's, but that of one that listened there before. \
                         Join with the address this host printed (it ends in #key), or remove \
                         the file",
                        self.base,
                        path.display()
                    ),
                ))
            }
            (err, _) => err,
        }
    }

    pub async fn join_with(
        &self,
        id: &str,
        roles: Vec<Role>,
        priority: PriorityClass,
        host_timeout: Duration,
        finish: impl FnOnce(&mut ParticipantConfig),
    ) -> Result<Participant, SessionError> {
        let deadline = crate::clock::deadline_after(host_timeout);
        let probe_after = tokio::time::Instant::now() + hosting::PROBE_AFTER;
        let mut probed = false;
        while self.base.ip().is_loopback() && tokio::time::Instant::now() < deadline {
            let waiting = match self.credential() {
                Ok(_) => self.awaits_host_key() && !listening(self.base).await,
                Err(err @ SessionError::Rejected(_))
                    if !probed && tokio::time::Instant::now() >= probe_after =>
                {
                    probed = true;
                    if let SessionError::NotSession(why) = or_not_session(self.base, err).await {
                        return Err(SessionError::NotSession(why));
                    }
                    true
                }
                Err(SessionError::Rejected(_)) => true,
                Err(err) => return Err(err),
            };
            if !waiting {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        if let Err(err) = self.credential() {
            return Err(or_not_session(self.base, err).await);
        }
        self.attach_by(deadline, host_timeout, id, roles, priority, finish)
            .await
            .map_err(|err| self.refused_filed(err))
    }

    async fn attach_by(
        &self,
        deadline: tokio::time::Instant,
        host_timeout: Duration,
        id: &str,
        roles: Vec<Role>,
        priority: PriorityClass,
        finish: impl FnOnce(&mut ParticipantConfig),
    ) -> Result<Participant, SessionError> {
        let transport = self.link(deadline, host_timeout).await?;
        let mut config = ParticipantConfig::new(
            self.tenant.clone(),
            self.session,
            ParticipantId::new(id)?,
            roles,
            priority,
        );
        config.clock = SystemMonotonicClock.shared();
        config.host_timeout = deadline.saturating_duration_since(tokio::time::Instant::now());
        finish(&mut config);
        config.credential = Some(self.credential()?);
        let control = transport.control().clone();
        let client = config.id.clone();
        let attached = Participant::attach(transport, config);
        let pair = self.pair_server_refusal(&control, client);
        tokio::select! {
            attached = attached => attached.map_err(|err| match err {
                SessionError::NotServed(why) => SessionError::NotServed(format!(
                    "the host at {} cannot serve session {:?}: {why}",
                    self.base, self.name
                )),
                other => other,
            }),
            refusal = pair => Err(refusal),
        }
    }

    /// Resolves only when a pair server answers here.
    async fn pair_server_refusal(
        &self,
        control: &zenoh::Session,
        client: ParticipantId,
    ) -> SessionError {
        use crate::wire::{ChannelHandshake, Profile, codec, keys::SessionKeys};
        tokio::time::sleep(hosting::PROBE_AFTER).await;
        let probe = codec::encode_channel_handshake(&ChannelHandshake {
            client,
            noise: Vec::new(),
            profile: Profile::Session,
            pair_revision: 0,
            wire_revision: crate::wire::version::WIRE_REVISION,
            server: None,
            suite: 0,
            offered_suites: Vec::new(),
        });
        let key = SessionKeys::new(&self.tenant, self.session).handshake();
        if let Ok(replies) = control
            .get(key)
            .payload(probe)
            .timeout(Duration::from_millis(500))
            .await
        {
            while let Ok(reply) = replies.recv_async().await {
                let Ok(sample) = reply.result() else {
                    continue;
                };
                if let Ok(Err(refusal)) =
                    codec::decode_handshake_reply(&sample.payload().to_bytes())
                    && refusal.status == CtlStatus::Incompatible
                {
                    return hosting::taken_by(self.base, &refusal.message);
                }
            }
        }
        std::future::pending().await
    }
}

impl SessionAddress {
    pub async fn link(
        &self,
        deadline: tokio::time::Instant,
        waited: Duration,
    ) -> Result<Transport, SessionError> {
        loop {
            if let Some(transport) = self.hosted_here() {
                return Ok(transport);
            }
            let starting = self.base.ip().is_loopback() && self.awaits_host_key();
            let until = if starting {
                deadline.min(tokio::time::Instant::now() + LOCAL_HOST_TRY)
            } else {
                deadline
            };
            match open_client(self.base, self.link_auth(), until, false).await {
                Err(
                    SessionError::Zenoh(_) | SessionError::Rejected(_) | SessionError::Timeout(..),
                ) if until < deadline => {}
                Err(SessionError::Zenoh(_)) => {
                    return Err(SessionError::Timeout(
                        waited,
                        format!("the session host at {}", self.base),
                    ));
                }
                other => return other,
            }
        }
    }
}

#[cfg(test)]
mod tests;
