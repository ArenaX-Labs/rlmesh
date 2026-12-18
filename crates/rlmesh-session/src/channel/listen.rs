//! Addresses: a pair server listening at an address of its own, and a client dialling one.
//!
//! A server listens as an embedded session host does ([`crate::address::host_at`]): on
//! loopback unless it is `insecure` or its launcher passed it a host identity
//! ([`HOST_IDENTITY_VAR`](crate::address::HOST_IDENTITY_VAR)), every link gated by the
//! password its key derives on loopback and when launched, and its address carries the key.
//! It admits the `local` device of that key, which every holder of the address attaches as, and
//! the keys [`ListenOptions::admit`] adds.

use std::collections::HashMap;
use std::net::{Ipv4Addr, SocketAddr};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::Duration;

use super::Error;
use super::client::{Connection, DialOptions};
use super::core::{Address as ChannelAddress, Clients, Policy, ServerConfig};
use super::server::{Handler, Serving};
use crate::address::{
    Address, AddressKey, HOST_IDENTITY_VAR, KeyFile, Placement, SessionAddress, TENANT, joinable,
    launched_identity, open_listener, open_one_link, well_known_port,
};
use crate::auth::HostIdentity;
use crate::crypto::Security;
use crate::error::SessionError;
use crate::host::OsRng;
use crate::transport::Transport;
use crate::wire::{ChannelLimits, ParticipantId, ServerKind, TenantId};

/// How a server started by [`listen`] runs. The default listens on loopback and admits only
/// holders of its address, with the core's defaults.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ListenOptions {
    /// Listen beyond loopback with no link gate: anyone who can reach the port may try the
    /// handshake, which still admits only the keys below.
    pub insecure: bool,
    /// Client static keys admitted besides the address's `local` device (paired devices).
    pub admit: Vec<[u8; 32]>,
    /// The payload level it offers (`None`: the core's default).
    pub security: Option<Security>,
    /// The limits it states (`None`: the core's defaults).
    pub limits: Option<ChannelLimits>,
    /// How many clients it serves at once (`None`: exclusive for an env, shared for a model).
    pub policy: Option<Policy>,
}

pub(super) struct Listening {
    pub(super) address: SessionAddress,
    server: String,
    transport: Transport,
    key_file: Option<KeyFile>,
}

impl Listening {
    pub(super) fn invite(&self) -> String {
        self.address.participant_invite(&self.server)
    }

    pub(super) async fn close(mut self) {
        forget(self.address.base);
        self.key_file.take();
        let _ = self.transport.close().await;
    }
}

impl Drop for Listening {
    fn drop(&mut self) {
        forget(self.address.base);
        self.key_file.take();
        let transport = self.transport.clone();
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            runtime.spawn(async move {
                let _ = transport.close().await;
            });
        }
    }
}

type Servers = HashMap<SocketAddr, (Transport, AddressKey)>;

fn servers() -> &'static Mutex<Servers> {
    static SERVERS: OnceLock<Mutex<Servers>> = OnceLock::new();
    SERVERS.get_or_init(Default::default)
}

fn forget(base: SocketAddr) {
    servers()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .remove(&base);
}

fn in_process(base: SocketAddr) -> Option<(Transport, AddressKey)> {
    servers()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&base)
        .cloned()
}

fn config_error(address: &str, why: impl std::fmt::Display) -> Error {
    Error::Session(SessionError::Config(format!(
        "pair address {:?}: {why}",
        crate::address::redact(address)
    )))
}

fn channel_address(
    address: &str,
    parsed: &Address,
    kind: ServerKind,
) -> Result<ChannelAddress, Error> {
    let name = parsed
        .participant
        .as_deref()
        .ok_or_else(|| config_error(address, "names no server (host:port[/session]/name)"))?;
    Ok(ChannelAddress {
        tenant: TenantId::new(TENANT).map_err(SessionError::from)?,
        session: parsed.session_id(),
        server: ParticipantId::new(name).map_err(SessionError::from)?,
        kind,
    })
}

/// Serves `handler` as the pair server `address` names (`[host:port/][session/]name`), as
/// `kind`, listening on a port of its own: the address's local port (`:0`, or none for an
/// OS-assigned one), or the well-known port when it names no host.
///
/// # Errors
/// [`Error::Session`] for an address that names another machine or a key, a listener that
/// cannot bind, or a non-loopback address without `insecure` or a launched identity.
pub async fn listen<H: Handler>(
    address: &str,
    kind: ServerKind,
    handler: H,
    options: ListenOptions,
) -> Result<Serving, Error> {
    let parsed = Address::participant(address)?;
    if parsed.key.is_some() {
        return Err(config_error(
            address,
            "carries a key: a server draws its own, and its invite carries it",
        ));
    }
    let channel = channel_address(address, &parsed, kind)?;
    let base = match parsed.placement() {
        Placement::Local => SocketAddr::from((Ipv4Addr::LOCALHOST, well_known_port()?)),
        Placement::Host(base) => base,
        Placement::Join(host, port) => {
            return Err(config_error(
                address,
                format!("a pair server listens on this machine, not on {host}:{port}"),
            ));
        }
    };
    let launched = launched_identity()?;
    let was_launched = launched.is_some();
    if !base.ip().is_loopback() && !options.insecure && !was_launched {
        return Err(config_error(
            address,
            format!(
                "a pair server listens on loopback only, not {base}, unless its launcher passes \
                 it a host identity ({HOST_IDENTITY_VAR}) or it is insecure"
            ),
        ));
    }
    let gated = base.ip().is_loopback() || was_launched;
    let identity = match launched {
        Some(identity) => identity,
        None => HostIdentity::generate(&mut OsRng)
            .map_err(|err| SessionError::Config(err.to_string()))?,
    };
    let password = gated.then(|| identity.link_password());
    let (transport, base) = open_listener(base, password.as_ref()).await?;
    let key = AddressKey::of(&identity);
    let session = SessionAddress {
        key: Some(key.clone()),
        ..SessionAddress::new(joinable(base), parsed.session_name())?
    };
    let mut admitted = vec![identity.local_public()];
    admitted.extend(options.admit.iter().copied());
    let mut config = ServerConfig::new(channel, Clients::Only(admitted));
    if let Some(security) = options.security {
        config.security = security;
    }
    if let Some(limits) = options.limits {
        config.limits = limits;
    }
    if let Some(policy) = options.policy {
        config.policy = policy;
    }
    let server_name = config.address.server.to_string();
    let mut serving = Serving::start(
        &transport,
        identity.static_keypair().clone(),
        config,
        handler,
    )
    .await?;
    servers()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(session.base, (transport.clone(), key.clone()));
    let key_file = (base.ip().is_loopback() && !was_launched)
        .then(|| KeyFile::write(session.base, &key))
        .flatten();
    serving.listening = Some(Listening {
        address: session,
        server: server_name,
        transport,
        key_file,
    });
    Ok(serving)
}

/// Dials the pair server `address` names (`host:port[/session]/name`, or a server's invite), expecting
/// `kind`: one link, the handshake and the hello. The key comes from the address, else from a
/// server this process runs there, else as a session's credential does
/// ([`crate::address::credential`]).
///
/// # Errors
/// [`Error::Busy`] when an exclusive server serves another client, [`Error::NotChannel`] when a
/// robot session host answers there, [`Error::NoServer`] when nothing answers in time,
/// [`Error::Channel`] when the server fails a check or the handshake fails, and
/// [`Error::Session`] for the address, the credential or the link.
pub async fn connect(
    address: &str,
    kind: ServerKind,
    options: DialOptions,
) -> Result<Connection, Error> {
    let parsed = Address::participant(address)?;
    let channel = channel_address(address, &parsed, kind)?;
    let mut session = parsed.joining()?;
    let here = in_process(session.base);
    if session.key.is_none() {
        session.key = here.as_ref().map(|(_, key)| key.clone());
    }
    let mut credential = session.credential()?;
    if let Some(identity) = &options.identity {
        credential = crate::auth::Credential::new(identity.clone(), *credential.host_static());
    }
    let deadline = tokio::time::Instant::now() + options.timeout;
    let ridden = here
        .filter(|(_, key)| options.ride && session.key.as_ref() == Some(key))
        .map(|(transport, _)| transport);
    let (transport, owned) = match ridden {
        Some(transport) => (transport, false),
        None => (
            open_one_link(session.base, session.link_auth(), deadline)
                .await
                .map_err(|err| match err {
                    SessionError::Zenoh(_) => Error::NoServer {
                        what: session.to_string(),
                        waited: options.timeout,
                    },
                    other => Error::Session(other),
                })?,
            true,
        ),
    };
    let dialled = format!("{session}/{}", channel.server);
    Connection::open(
        transport,
        owned,
        channel,
        &credential,
        &dialled,
        deadline,
        options,
    )
    .await
}

/// How long [`connect`] waits for a server by default.
pub const DIAL_TIMEOUT: Duration = Duration::from_secs(10);
