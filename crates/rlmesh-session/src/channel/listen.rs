//! Addresses: a pair server listening at an address of its own, and a client dialling one.
//!
//! A server listens as an embedded session host does ([`crate::address::host_at`]): on
//! loopback unless it is `insecure` or its launcher passed it a host identity
//! ([`HOST_IDENTITY_VAR`](crate::address::HOST_IDENTITY_VAR)), every link gated by the
//! password its key derives on loopback and when launched, and its address carries the key.
//! It admits the `local` device of that key, which every holder of the address attaches as, and
//! the keys [`ListenOptions::admit`] adds.

use std::collections::{HashMap, HashSet};
use std::net::{Ipv4Addr, SocketAddr};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::Duration;

use super::Error;
use super::client::{Connection, DialOptions};
use super::core::{
    Address as ChannelAddress, Clients, DEFAULT_MAX_MESSAGE_BYTES, Policy, ServerConfig,
};
use super::protection::{PROTECTION_VAR, default_protection, protection_from_env};
use super::server::{Handler, Serving};
use crate::address::{
    Address, AddressKey, HOST_IDENTITY_VAR, KeyFile, Placement, SessionAddress, TENANT, joinable,
    launched_identity, open_listener_tuned, open_one_link, well_known_port,
};
use crate::auth::HostIdentity;
use crate::crypto::Security;
use crate::crypto::sealed::OVERHEAD;
use crate::crypto::suite::Suites;
use crate::error::SessionError;
use crate::host::OsRng;
use crate::transport::{Transport, TransportTuning};
use crate::wire::version::session_participant_at_pair;
use crate::wire::{ChannelLimits, ParticipantId, ServerKind, SessionKeys, TenantId};
use tracing::warn;
use zenoh::sample::SampleKind;

/// How a server started by [`listen`] runs. The default listens on loopback and admits only
/// holders of its address, with the core's defaults.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ListenOptions {
    /// Listen beyond loopback with no link gate: anyone who can reach the port may try the
    /// handshake, which still admits only the keys below.
    pub insecure: bool,
    /// Client static keys admitted besides the address's `local` device (paired devices).
    pub admit: Vec<[u8; 32]>,
    /// The payload level it offers (`None`: as [`PROTECTION_VAR`](super::PROTECTION_VAR) names,
    /// else as [`default_protection`](super::default_protection) decides for the address it
    /// binds: integrity on loopback, encrypted elsewhere).
    pub security: Option<Security>,
    /// The limits it states (`None`: the core's defaults).
    pub limits: Option<ChannelLimits>,
    /// How many clients it serves at once (`None`: exclusive for an env, shared for a model).
    pub policy: Option<Policy>,
    /// How many handshakes it holds unconfirmed at once, at most
    /// [`MAX_CANDIDATES`](super::core::MAX_CANDIDATES) (`None`: as its policy suits, see
    /// [`Policy::candidates`]). A hello under one dropped for a newer one is answered with the
    /// hint to dial again.
    pub pending_handshakes: Option<usize>,
    /// Features it states in its accept; a client that requires one it lacks refuses it.
    pub supports: Vec<String>,
    /// Features it states its clients must implement; a client lacking one refuses it, and its
    /// hello is refused `INCOMPATIBLE` should it not.
    pub requires: Vec<String>,
    /// The crypto suites it allows (`None`: as [`SUITES_VAR`](super::SUITES_VAR) names, else
    /// classical only). A client is accepted only on the best suite both allow.
    pub suites: Option<Suites>,
    /// Run even though every allowed suite has a post-quantum key exchange and payloads are
    /// integrity-only, which such a key exchange does not protect.
    pub post_quantum_integrity: bool,
}

pub(super) struct Listening {
    pub(super) address: SessionAddress,
    server: String,
    transport: Transport,
    key_file: Option<KeyFile>,
    _session_participants: zenoh::pubsub::Subscriber<()>,
}

impl Listening {
    pub(super) fn invite(&self) -> String {
        self.address.participant_invite(&self.server)
    }

    pub(super) async fn drained(&self, deadline: tokio::time::Instant) -> bool {
        self.transport.drained(deadline).await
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

/// The most session participants a server warns of; past it, it stays silent.
const MAX_SESSION_WARNINGS: usize = 64;

/// Warns of each participant whose liveliness token appears at this pair server's address: a
/// pair client declares none, so such a driver dials it as a robot session and waits for a
/// host that never answers, and its build cannot say why.
async fn warn_session_participants(
    transport: &Transport,
    address: &ChannelAddress,
) -> Result<zenoh::pubsub::Subscriber<()>, Error> {
    let keys = SessionKeys::new(&address.tenant, address.session);
    let (server, kind) = (address.server.to_string(), address.kind);
    let warned = Mutex::new(HashSet::new());
    let subscriber = transport
        .control()
        .liveliness()
        .declare_subscriber(keys.participants())
        .history(true)
        .callback(move |sample| {
            if sample.kind() != SampleKind::Put {
                return;
            }
            let Some(participant) = keys.participant_of(sample.key_expr().as_str()) else {
                return;
            };
            let mut warned = warned.lock().unwrap_or_else(PoisonError::into_inner);
            if warned.len() < MAX_SESSION_WARNINGS && warned.insert(participant.clone()) {
                warn!(
                    "{}",
                    session_participant_at_pair(participant.as_str(), &server, kind)
                );
            }
        })
        .await
        .map_err(SessionError::from)?;
    Ok(subscriber)
}

/// The slowest link, in bytes a second, over which a pair's largest message is pushed before
/// Zenoh gives up on the link.
const FLOOR_RATE: u64 = 1 << 20;
/// Zenoh's own wait for one blocking message, kept as a margin on top of the transfer.
const BLOCK_MARGIN: Duration = Duration::from_secs(5);
/// The longest a pair's link waits on one message, whatever its limit.
const MAX_BLOCK_WAIT: Duration = Duration::from_secs(600);
/// Room for Zenoh's own framing of a request (its key, source and extensions).
const ZENOH_FRAMING: usize = 64 << 10;

/// How long a pair's link lets one message of `limit` bytes take to be pushed: the transfer at
/// [`FLOOR_RATE`] and a margin, at most [`MAX_BLOCK_WAIT`].
pub(super) fn block_wait(limit: u32) -> Duration {
    let sealed = u64::from(limit) + OVERHEAD as u64;
    let transfer = Duration::from_millis(sealed.saturating_mul(1000) / FLOOR_RATE);
    (BLOCK_MARGIN + transfer).min(MAX_BLOCK_WAIT)
}

/// How long past a peer's last authenticated message its link moving bytes still counts as the
/// peer heard: the time its link lets one message of `limit` bytes take to be pushed.
pub(super) fn hold_ns(limit: u32) -> u64 {
    u64::try_from(block_wait(limit).as_nanos()).unwrap_or(u64::MAX)
}

/// The largest message a pair server's link reassembles for a request limit of `limit`.
fn receive_limit(limit: u32) -> usize {
    (limit as usize).saturating_add(OVERHEAD + ZENOH_FRAMING)
}

/// A pair server's link settings: room on its sends for its largest message on a slow link,
/// and nothing over its request limit reassembled.
pub(super) fn server_tuning(limit: u32) -> TransportTuning {
    TransportTuning {
        block_wait: Some(block_wait(limit)),
        max_message_bytes: Some(receive_limit(limit)),
        ..TransportTuning::default()
    }
}

/// A pair client's link settings: it learns the server's limit only in the accept, after the
/// link is up, so its sends get room for the default limit and the answers it takes are bounded
/// only by Zenoh.
pub(super) fn client_tuning() -> TransportTuning {
    TransportTuning {
        block_wait: Some(block_wait(DEFAULT_MAX_MESSAGE_BYTES)),
        ..TransportTuning::default()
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
/// cannot bind, a non-loopback address without `insecure` or a launched identity, a
/// [`PROTECTION_VAR`] that names no level, a [`SUITES_VAR`](super::SUITES_VAR) that names an
/// unknown suite, or post-quantum suites only with integrity-only payloads
/// ([`check_suite_policy`](super::check_suite_policy)).
pub async fn listen<H: Handler>(
    address: &str,
    kind: ServerKind,
    handler: H,
    options: ListenOptions,
) -> Result<Serving, Error> {
    let parsed = Address::participant(address)?;
    let security = match options.security {
        Some(security) => Some(security),
        None => protection_from_env(PROTECTION_VAR)?,
    };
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
    let limit = options
        .limits
        .map_or(DEFAULT_MAX_MESSAGE_BYTES, |limits| limits.max_message_bytes);
    let (transport, base) =
        open_listener_tuned(base, password.as_ref(), server_tuning(limit)).await?;
    let key = AddressKey::of(&identity);
    let session = SessionAddress {
        key: Some(key.clone()),
        ..SessionAddress::new(joinable(base), parsed.session_name())?
    };
    let mut admitted = vec![identity.local_public()];
    admitted.extend(options.admit.iter().copied());
    let mut config = ServerConfig::new(channel, Clients::Only(admitted));
    config.security = security.unwrap_or_else(|| default_protection(base.ip()));
    if let Some(limits) = options.limits {
        config.limits = limits;
    }
    if let Some(policy) = options.policy {
        config.policy = policy;
        config.candidates = policy.candidates();
    }
    if let Some(pending) = options.pending_handshakes {
        config.candidates = pending;
    }
    config.supports.clone_from(&options.supports);
    config.requires.clone_from(&options.requires);
    config.suites = super::allowed_suites(options.suites.as_ref())?;
    config.post_quantum_integrity = options.post_quantum_integrity;
    let server_name = config.address.server.to_string();
    let session_participants = warn_session_participants(&transport, &config.address).await?;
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
        _session_participants: session_participants,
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
/// [`Error::Session`] for the address, the credential, the link, a
/// [`SUITES_VAR`](super::SUITES_VAR) that names an unknown suite, or post-quantum suites only
/// while accepting integrity-only payloads ([`check_suite_policy`](super::check_suite_policy)).
pub async fn connect(
    address: &str,
    kind: ServerKind,
    options: DialOptions,
) -> Result<Connection, Error> {
    let deadline = tokio::time::Instant::now() + options.timeout;
    let mut options = options;
    options.suites = Some(super::allowed_suites(options.suites.as_ref())?);
    super::client::check_dial_policy(&options)?;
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
    let ridden = here
        .filter(|(_, key)| {
            options.ride && session.key.as_ref().is_some_and(|k| k.same_credential(key))
        })
        .map(|(transport, _)| transport);
    let (transport, owned) = match ridden {
        Some(transport) => (transport, false),
        None => (
            open_one_link(session.base, session.link_auth(), deadline, client_tuning())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pairs_link_waits_for_its_largest_message_at_the_floor_rate_up_to_a_cap() {
        let default = block_wait(DEFAULT_MAX_MESSAGE_BYTES);
        assert!(default >= Duration::from_secs(69), "{default:?}");
        assert!(default < Duration::from_secs(70), "{default:?}");
        assert_eq!(block_wait(0), BLOCK_MARGIN);
        assert_eq!(block_wait(u32::MAX), MAX_BLOCK_WAIT);
        let server = server_tuning(DEFAULT_MAX_MESSAGE_BYTES);
        assert_eq!(server.block_wait, Some(default));
        assert_eq!(
            server.max_message_bytes,
            Some(DEFAULT_MAX_MESSAGE_BYTES as usize + OVERHEAD + ZENOH_FRAMING)
        );
        assert_eq!(client_tuning().max_message_bytes, None);
        assert_eq!(TransportTuning::default().max_message_bytes, None);
        assert_eq!(client_tuning().block_wait, Some(default));
        assert_eq!(
            TransportTuning::default().block_wait,
            None,
            "a robot session's links keep Zenoh's wait"
        );
    }
}
