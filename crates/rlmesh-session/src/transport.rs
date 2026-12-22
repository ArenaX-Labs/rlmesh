//! The transport: one Zenoh session per traffic class.
//!
//! A congested link must never delay control. Zenoh multiplexes every priority
//! of one session over one link per peer, so a camera filling the socket buffer
//! would delay heartbeats, lease renewals and commands behind it. A
//! participant's [`Transport`] therefore opens one Zenoh client session per
//! [`TrafficClass`], each its own connection to the host, so each class can
//! only starve itself:
//!
//! | Class | Zenoh priority | Reliability | Congestion | Express | Carries |
//! |---|---|---|---|---|---|
//! | [`TrafficClass::Control`] | RealTime | reliable | BLOCK | yes | liveliness, `ctl`, the authority state, device views, key deliveries, heartbeats and echoes (those five DROP), chunks of `priority: control` parts |
//! | [`TrafficClass::Realtime`] | InteractiveHigh | best effort | DROP | yes | small state samples, chunks, `_applied` |
//! | [`TrafficClass::Data`] | Data | best effort; reliable for events | DROP; BLOCK for events | no | small custom kinds, events, history replies |
//! | [`TrafficClass::Bulk`] | DataLow | best effort | DROP | no | cameras, depth, large custom kinds |
//!
//! The host listens on one port with one session, which every class session
//! of every participant dials. Each key belongs to one class, so each class
//! session subscribes only its own class's keys. [`stream_qos`] applies these
//! settings per publisher; in a virtual-clock session every data stream is
//! reliable with BLOCK. Heartbeats, echoes
//! and the host's state, views and key deliveries are DROP: a stale timing
//! sample is worthless, the echo is sent from a transport callback that must
//! never block, and the host's broadcasts are resent until they land.
//!
//! [`Layout::Shared`] uses one session for every class instead (the host's
//! listener, in-process tests, Unix sockets); priorities are still set
//! on every message.

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak};
use std::time::Duration;

use crate::wire::codec::Encoded;
use crate::wire::{ChannelPriority, ClockMode, StreamSpec};
use bytes::Bytes;
use tracing::{debug, warn};
use zenoh::bytes::ZBytes;
use zenoh::internal::runtime::{Runtime, RuntimeBuilder, ZRuntime};
use zenoh::qos::{CongestionControl, Priority, Reliability};
use zenoh::session::ZenohId;

use crate::error::SessionError;

mod links;

pub use links::GuardLimits;
pub(crate) use links::LinkProbe;
use links::{Cut, LinkGuard};

const CLOSE_STEP: Duration = Duration::from_secs(1);

/// A traffic class: a separate Zenoh session in [`Layout::PerClass`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TrafficClass {
    /// Session control and `priority: control` parts.
    Control,
    /// Small state samples, chunks and `_applied`.
    Realtime,
    /// Events, small custom kinds and history replies.
    Data,
    /// Cameras, depth and large custom kinds.
    Bulk,
}

impl TrafficClass {
    /// Every class, in session order.
    pub const ALL: [Self; 4] = [Self::Control, Self::Realtime, Self::Data, Self::Bulk];

    /// The class a channel priority rides.
    pub fn of(priority: ChannelPriority) -> Self {
        match priority {
            ChannelPriority::Control => Self::Control,
            ChannelPriority::Realtime => Self::Realtime,
            ChannelPriority::Data => Self::Data,
            ChannelPriority::Bulk => Self::Bulk,
        }
    }

    fn index(self) -> usize {
        self as usize
    }

    /// The class's name ("control", "realtime", "data", "bulk").
    pub fn name(self) -> &'static str {
        match self {
            Self::Control => "control",
            Self::Realtime => "realtime",
            Self::Data => "data",
            Self::Bulk => "bulk",
        }
    }

    /// The class's QoS.
    pub fn qos(self) -> ClassQos {
        let (priority, reliability, congestion, express) = match self {
            Self::Control => (
                Priority::RealTime,
                Reliability::Reliable,
                CongestionControl::Block,
                true,
            ),
            Self::Realtime => (
                Priority::InteractiveHigh,
                Reliability::BestEffort,
                CongestionControl::Drop,
                true,
            ),
            Self::Data => (
                Priority::Data,
                Reliability::BestEffort,
                CongestionControl::Drop,
                false,
            ),
            Self::Bulk => (
                Priority::DataLow,
                Reliability::BestEffort,
                CongestionControl::Drop,
                false,
            ),
        };
        ClassQos {
            priority,
            reliability,
            congestion,
            express,
        }
    }
}

/// How one publisher's messages travel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClassQos {
    /// The Zenoh priority.
    pub priority: Priority,
    /// Reliable or best effort.
    pub reliability: Reliability,
    /// What a full queue does.
    pub congestion: CongestionControl,
    /// Skip batching.
    pub express: bool,
}

/// The QoS of a stream's publisher: its class's, except that events are
/// reliable with BLOCK, and so is every stream in a virtual-clock session.
pub fn stream_qos(spec: &StreamSpec, clock: ClockMode) -> ClassQos {
    let mut qos = TrafficClass::of(spec.priority).qos();
    if spec.event || clock == ClockMode::Virtual {
        qos.reliability = Reliability::Reliable;
        qos.congestion = CongestionControl::Block;
    }
    qos
}

pub(crate) async fn declare_publisher(
    transport: &Transport,
    class: TrafficClass,
    key: String,
    qos: ClassQos,
) -> Result<zenoh::pubsub::Publisher<'static>, crate::SessionError> {
    Ok(transport
        .session(class)
        .declare_publisher(key)
        .priority(qos.priority)
        .reliability(qos.reliability)
        .congestion_control(qos.congestion)
        .express(qos.express)
        .await?)
}

pub(crate) const HEARTBEAT_CONGESTION: CongestionControl = CongestionControl::Drop;
pub(crate) const CONTROL_CONGESTION: CongestionControl = CongestionControl::Block;
pub(crate) const RESENT_CONGESTION: CongestionControl = CongestionControl::Drop;
pub(crate) const CONTROL_PRIORITY: Priority = Priority::RealTime;

/// The Zenoh priority a stream's class maps to.
pub fn zenoh_priority(priority: ChannelPriority) -> Priority {
    TrafficClass::of(priority).qos().priority
}

/// Where one session listens and what it dials.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Endpoints {
    /// Zenoh endpoints to listen on (`tcp/0.0.0.0:7447`).
    pub listen: Vec<String>,
    /// Zenoh endpoints to connect to.
    pub connect: Vec<String>,
}

/// How classes map onto Zenoh sessions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Layout {
    /// One session for every class.
    Shared(Endpoints),
    /// One session per class, in [`TrafficClass::ALL`] order. Listening
    /// nowhere, each joins as a client (see [`TransportConfig::per_class_tcp`]).
    PerClass([Endpoints; 4]),
}

/// Link settings applied to every session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransportTuning {
    /// The Zenoh transport lease this side advertises: how long the other
    /// end keeps a link on which this side has gone silent. Zenoh's default
    /// is 10 s; session heartbeats are the real liveness signal, so sessions
    /// keep it short. It does not bound how long this side keeps a peer:
    /// that is the peer's own advertised lease.
    pub lease: Duration,
    /// Keep-alives per lease period.
    pub keep_alive: u32,
    /// How long a DROP message waits for a free transmit batch before it is
    /// dropped (Zenoh's default, 1 ms, stalls a 1 kHz publisher on a
    /// congested link). `None` keeps Zenoh's default.
    pub drop_wait: Option<Duration>,
    /// Join as a Zenoh client: listen nowhere and reach everyone through
    /// the host dialed, which routes for its clients. A peer (the default)
    /// talks to the other peers directly, once the gossip of the peers it
    /// dials tells it where they listen.
    pub client: bool,
    /// How long a client's open keeps dialing a host that does not listen
    /// yet before it fails; `None` fails at once, as Zenoh clients do.
    pub connect_timeout: Option<Duration>,
    /// How long one link's open (its handshake, once the TCP connection is
    /// up) may take before Zenoh gives up on it; `None` keeps Zenoh's 10 s.
    pub open_timeout: Option<Duration>,
    /// The embedded host's link gate (Zenoh `usrpwd`).
    pub link: Option<LinkAuth>,
    /// How long one reliable message may wait to be queued before Zenoh closes the link;
    /// `None` keeps Zenoh's 5 s. The wait covers the whole message, not each batch, so a
    /// large message on a slow link needs at least its size over the link's rate.
    pub block_wait: Option<Duration>,
    /// The largest message this side reassembles from a link's fragments; `None` keeps Zenoh's
    /// 1 GiB. Zenoh drops a larger one fragment by fragment, never buffering it whole.
    pub max_message_bytes: Option<usize>,
    /// When a listener's guard cuts a link it accepted.
    pub guard: GuardLimits,
    /// Lets a [`Layout::Shared`] transport open more Zenoh sessions on its one link: a pair's
    /// client asks through one after another.
    pub more_sessions: bool,
    /// The bytes of receive buffers each link keeps for reuse; `None` keeps Zenoh's 64 KiB, one
    /// buffer. A message that needs more allocates and zeroes the rest each time.
    pub receive_buffers: Option<usize>,
}

/// The `usrpwd` gate of an embedded host's links: the password
/// comes from the session's key ([`crate::auth::address::link_password`]),
/// so only its holders link to the host at all.
#[derive(Clone, PartialEq, Eq)]
pub struct LinkAuth {
    /// The password this side presents.
    pub password: zeroize::Zeroizing<String>,
    /// A host's `user:password` file, which every link it accepts must
    /// match. Zenoh reads it at open: the caller may delete it then.
    pub dictionary: Option<PathBuf>,
}

impl std::fmt::Debug for LinkAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LinkAuth")
            .field("dictionary", &self.dictionary)
            .finish_non_exhaustive()
    }
}

/// The `usrpwd` user every link of an embedded host presents.
pub const LINK_USER: &str = "rlmesh";

impl Default for TransportTuning {
    fn default() -> Self {
        Self {
            lease: Duration::from_secs(1),
            keep_alive: 4,
            drop_wait: None,
            client: false,
            connect_timeout: None,
            open_timeout: None,
            link: None,
            block_wait: None,
            max_message_bytes: None,
            guard: GuardLimits::default(),
            more_sessions: false,
            receive_buffers: None,
        }
    }
}

/// Everything [`Transport::open`] needs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransportConfig {
    /// How classes map onto sessions.
    pub layout: Layout,
    /// Link settings.
    pub tuning: TransportTuning,
}

fn tcp(addr: SocketAddr) -> String {
    format!("tcp/{addr}")
}

impl TransportConfig {
    /// One session for every class.
    pub fn shared(listen: &[&str], connect: &[&str]) -> Self {
        Self {
            layout: Layout::Shared(Endpoints {
                listen: listen.iter().map(ToString::to_string).collect(),
                connect: connect.iter().map(ToString::to_string).collect(),
            }),
            tuning: TransportTuning::default(),
        }
    }

    /// A session host's listener: one session on TCP `listen` (port 0: the
    /// OS picks it), which every class of every participant dials
    /// ([`Self::per_class_tcp`]).
    pub fn host_tcp(listen: SocketAddr) -> Self {
        Self::shared(&[&tcp(listen)], &[])
    }

    /// A participant's link to the host listening at `host`: one client
    /// session per class, each its own TCP connection to that one port. The
    /// usual way to join a session off-host.
    pub fn per_class_tcp(host: SocketAddr) -> Self {
        Self {
            layout: Layout::PerClass(std::array::from_fn(|_| Endpoints {
                listen: Vec::new(),
                connect: vec![tcp(host)],
            })),
            tuning: TransportTuning {
                client: true,
                ..TransportTuning::default()
            },
        }
    }

    /// The same layout with other tuning.
    #[must_use]
    pub fn with_tuning(mut self, tuning: TransportTuning) -> Self {
        self.tuning = tuning;
        self
    }
}

/// Transmit batches each link may queue for [`TrafficClass::Realtime`]
/// traffic (Zenoh's most, against its default of 2), so a burst of express
/// samples is not dropped. Batches are allocated as a burst first needs them
/// and kept: up to 1 MiB per link with 64 KiB TCP batches. The other classes
/// keep Zenoh's 2.
pub const REALTIME_QUEUE_BATCHES: usize = 16;

/// The links a listener keeps open at once, where Zenoh's default is 1,000:
/// a participant holds one per traffic class, and a lockstep driver one more.
/// It handshakes with as many at once, where Zenoh's default is 100: a link
/// counts as handshaking until the listener has admitted it, by when its
/// participant is dialing the next, and one that arrives beyond the limit is
/// closed without an answer, which a participant cannot tell from a refused
/// key.
const LISTENER_LINKS: usize = 8192;

/// Raises this process's open-file limit, 1,024 by default on Linux, to the
/// sockets of a listener's links and a quarter as many again; macOS allows a
/// process as few as 10,240.
#[cfg(unix)]
#[allow(unsafe_code)]
pub(crate) fn allow_listener_files() {
    let wanted = (LISTENER_LINKS + LISTENER_LINKS / 4) as libc::rlim_t;
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `limit` is a valid `rlimit` for both calls.
    unsafe {
        if libc::getrlimit(libc::RLIMIT_NOFILE, &raw mut limit) == 0 && limit.rlim_cur < wanted {
            limit.rlim_cur = wanted.min(limit.rlim_max);
            libc::setrlimit(libc::RLIMIT_NOFILE, &raw const limit);
        }
    }
}

fn queue_name(priority: Priority) -> &'static str {
    match priority {
        Priority::RealTime => "real_time",
        Priority::InteractiveHigh => "interactive_high",
        Priority::InteractiveLow => "interactive_low",
        Priority::DataHigh => "data_high",
        Priority::Data => "data",
        Priority::DataLow => "data_low",
        Priority::Background => "background",
    }
}

/// A peer-mode Zenoh config (client mode when `tuning.client`, which listens
/// nowhere): multicast scouting off, so it listens on `listen` and dials
/// `connect` and nothing else (sessions on one host never discover each
/// other by accident).
pub fn zenoh_config(
    endpoints: &Endpoints,
    tuning: &TransportTuning,
) -> Result<zenoh::Config, SessionError> {
    let mut config = zenoh::Config::default();
    let set = |config: &mut zenoh::Config, key: &str, value: String| {
        config
            .insert_json5(key, &value)
            .map_err(|err| SessionError::Config(format!("zenoh {key}: {err}")))
    };
    let list = |items: &[String]| {
        let quoted: Vec<String> = items.iter().map(|item| format!("{item:?}")).collect();
        format!("[{}]", quoted.join(","))
    };
    let (mode, listen) = if tuning.client {
        ("\"client\"", list(&[]))
    } else {
        ("\"peer\"", list(&endpoints.listen))
    };
    set(&mut config, "mode", mode.into())?;
    set(&mut config, "scouting/multicast/enabled", "false".into())?;
    set(&mut config, "listen/endpoints", listen)?;
    set(&mut config, "connect/endpoints", list(&endpoints.connect))?;
    if !tuning.client && !endpoints.listen.is_empty() {
        for limit in ["max_sessions", "accept_pending"] {
            set(
                &mut config,
                &format!("transport/unicast/{limit}"),
                LISTENER_LINKS.to_string(),
            )?;
        }
    }
    if let (true, Some(timeout)) = (tuning.client, tuning.connect_timeout) {
        let timeout_ms = u64::try_from(timeout.as_millis())
            .unwrap_or(u64::MAX)
            .max(1);
        set(&mut config, "connect/timeout_ms", timeout_ms.to_string())?;
        set(
            &mut config,
            "connect/retry",
            "{period_init_ms:100,period_max_ms:1000}".into(),
        )?;
    }
    if let Some(timeout) = tuning.open_timeout {
        let timeout_ms = u64::try_from(timeout.as_millis())
            .unwrap_or(u64::MAX)
            .max(1);
        set(
            &mut config,
            "transport/unicast/open_timeout",
            timeout_ms.to_string(),
        )?;
    }
    let lease_ms = u64::try_from(tuning.lease.as_millis())
        .unwrap_or(u64::MAX)
        .max(1);
    set(&mut config, "transport/link/tx/lease", lease_ms.to_string())?;
    set(
        &mut config,
        "transport/link/tx/keep_alive",
        tuning.keep_alive.max(1).to_string(),
    )?;
    set(
        &mut config,
        &format!(
            "transport/link/tx/queue/size/{}",
            queue_name(TrafficClass::Realtime.qos().priority)
        ),
        REALTIME_QUEUE_BATCHES.to_string(),
    )?;
    if let Some(wait) = tuning.drop_wait {
        set(
            &mut config,
            "transport/link/tx/queue/congestion_control/drop/wait_before_drop",
            wait.as_micros().to_string(),
        )?;
    }
    if let Some(wait) = tuning.block_wait {
        set(
            &mut config,
            "transport/link/tx/queue/congestion_control/block/wait_before_close",
            i64::try_from(wait.as_micros())
                .unwrap_or(i64::MAX)
                .to_string(),
        )?;
    }
    if let Some(max) = tuning.max_message_bytes {
        set(
            &mut config,
            "transport/link/rx/max_message_size",
            max.to_string(),
        )?;
    }
    if let Some(bytes) = tuning.receive_buffers {
        set(
            &mut config,
            "transport/link/rx/buffer_size",
            bytes.to_string(),
        )?;
    }
    if let Some(link) = &tuning.link {
        set(
            &mut config,
            "transport/auth/usrpwd/user",
            format!("{LINK_USER:?}"),
        )?;
        let password = zeroize::Zeroizing::new(format!("{:?}", link.password.as_str()));
        set(
            &mut config,
            "transport/auth/usrpwd/password",
            password.to_string(),
        )?;
        if let Some(dictionary) = &link.dictionary {
            set(
                &mut config,
                "transport/auth/usrpwd/dictionary_file",
                format!("{:?}", dictionary.display().to_string()),
            )?;
        }
    }
    Ok(config)
}

/// The open Zenoh sessions of one participant (or host), by class. Cheap to
/// clone: sessions are shared handles.
#[derive(Clone)]
pub struct Transport {
    sessions: Arc<Sessions>,
    shared: bool,
    client: bool,
    /// The link gate it presented, if any ([`Self::link`]).
    link: Option<LinkAuth>,
    /// The sessions of a session host this process runs, which its own
    /// participants ride (see [`Self::is_in_process`]).
    in_process: bool,
    /// What watches the links its listeners accepted, if it listens.
    guard: Option<Arc<LinkGuard>>,
    /// The first endpoint its control session dials, without its protocol
    /// (`10.0.0.2:7500`), if any ([`Self::dialed`]).
    dialed: Option<String>,
}

impl std::fmt::Debug for Transport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Transport")
            .field("shared", &self.shared)
            .field(
                "zids",
                &self
                    .sessions
                    .all()
                    .iter()
                    .map(|s| s.zid().to_string())
                    .collect::<Vec<_>>(),
            )
            .finish()
    }
}

impl Transport {
    /// Opens the sessions `config` describes, off the calling thread (see
    /// [`off_thread`]).
    ///
    /// # Errors
    /// [`SessionError::Forked`] in a process forked from one that had opened a session.
    pub async fn open(config: &TransportConfig) -> Result<Self, SessionError> {
        refuse_forked_child()?;
        match tokio::runtime::Handle::try_current() {
            Ok(runtime) if multi_thread(&runtime) => {
                let config = config.clone();
                off_thread(move || runtime.block_on(Self::open_here(&config))).await?
            }
            _ => Self::open_here(config).await,
        }
    }

    async fn open_here(config: &TransportConfig) -> Result<Self, SessionError> {
        match &config.layout {
            Layout::Shared(endpoints) => {
                let zenoh = zenoh_config(endpoints, &config.tuning)?;
                let sessions = if config.tuning.more_sessions {
                    Sessions::open(zenoh).await?
                } else {
                    Sessions::shared(zenoh::open(zenoh).await?, None)
                };
                let opened = Self::from_sessions(sessions);
                debug!(zid = %opened.control().zid(), "transport open (shared)");
                let guard = guard(std::slice::from_ref(opened.control()), config).await;
                Ok(Self {
                    client: config.tuning.client,
                    link: config.tuning.link.clone(),
                    guard,
                    dialed: first_dialed(endpoints),
                    ..opened
                })
            }
            Layout::PerClass(classes) => {
                let tuning = TransportTuning {
                    client: config.tuning.client
                        || classes.iter().all(|class| class.listen.is_empty()),
                    ..config.tuning.clone()
                };
                let mut opened = Vec::with_capacity(4);
                for (class, endpoints) in TrafficClass::ALL.iter().zip(classes) {
                    let session = zenoh::open(zenoh_config(endpoints, &tuning)?).await?;
                    debug!(class = class.name(), zid = %session.zid(), "transport open");
                    opened.push(session);
                }
                let guard = guard(&opened, config).await;
                let sessions: [zenoh::Session; 4] = opened
                    .try_into()
                    .map_err(|_| SessionError::Config("four class sessions".into()))?;
                Ok(Self {
                    sessions: Arc::new(Sessions::of(sessions, None)),
                    shared: false,
                    client: tuning.client,
                    link: config.tuning.link.clone(),
                    in_process: false,
                    guard,
                    dialed: first_dialed(&classes[TrafficClass::Control.index()]),
                })
            }
        }
    }

    /// Wraps one already-open session for every class.
    pub fn from_session(session: zenoh::Session) -> Self {
        Self::from_sessions(Sessions::shared(session, None))
    }

    fn from_sessions(sessions: Sessions) -> Self {
        Self {
            sessions: Arc::new(sessions),
            shared: true,
            client: false,
            link: None,
            in_process: false,
            guard: None,
            dialed: None,
        }
    }

    /// Whether every class shares one session.
    pub fn is_shared(&self) -> bool {
        self.shared
    }

    /// Whether these are the sessions of a session host this process runs,
    /// ridden by a participant of it: it opens no links of its own (no
    /// lease a starved process could let lapse) and closes none.
    pub fn is_in_process(&self) -> bool {
        self.in_process
    }

    pub(crate) fn ridden(&self) -> Self {
        Self {
            in_process: true,
            ..self.clone()
        }
    }

    /// Whether it joined as a Zenoh client (see [`TransportTuning::client`]).
    pub fn is_client(&self) -> bool {
        self.client
    }

    /// The link gate it opened with ([`TransportTuning::link`]): what
    /// another link of this participant to its host presents.
    pub fn link(&self) -> Option<&LinkAuth> {
        self.link.as_ref()
    }

    pub(crate) fn dialed(&self) -> Option<&str> {
        self.dialed.as_deref().filter(|_| !self.in_process)
    }

    /// The session of `class`.
    pub fn session(&self, class: TrafficClass) -> &zenoh::Session {
        &self.sessions.all()[class.index()]
    }

    /// The control session.
    pub fn control(&self) -> &zenoh::Session {
        self.session(TrafficClass::Control)
    }

    /// Another session on this transport's one link, with its Zenoh id, open until its lease is
    /// dropped or the transport closes. `None` once that happened, or when it was not opened for
    /// it ([`TransportTuning::more_sessions`]).
    pub(crate) fn another_session(&self) -> Option<(zenoh::Session, SessionLease)> {
        let mut more = self.sessions.more();
        let more = more.as_mut()?;
        let session = zenoh::Wait::wait(zenoh::session::init(more.runtime.clone().into())).ok()?;
        more.last += 1;
        more.open.insert(more.last, session.clone());
        let lease = SessionLease {
            sessions: Arc::downgrade(&self.sessions),
            id: more.last,
        };
        Some((session, lease))
    }

    /// The session a channel priority rides.
    pub fn for_priority(&self, priority: ChannelPriority) -> &zenoh::Session {
        self.session(TrafficClass::of(priority))
    }

    /// Waits, up to `deadline`, until the links it accepted have had their peers acknowledge
    /// what they hold now, or are gone: whether they all did. True at once where it accepts
    /// none or cannot see its links.
    pub(crate) async fn drained(&self, deadline: tokio::time::Instant) -> bool {
        match &self.guard {
            Some(guard) => guard.drained(deadline).await,
            None => true,
        }
    }

    /// The control session's TCP links: each peer's Zenoh id, and the local and peer
    /// addresses.
    fn tcp_links(&self) -> impl Iterator<Item = (ZenohId, SocketAddr, SocketAddr)> {
        let address = |locator: &zenoh::config::Locator| {
            (locator.protocol().as_str() == "tcp")
                .then(|| locator.address().as_str().parse::<SocketAddr>().ok())
                .flatten()
        };
        zenoh::Wait::wait(self.control().info().links())
            .filter_map(move |link| Some((*link.zid(), address(link.src())?, address(link.dst())?)))
    }

    /// When each peer's link it accepted was last seen carrying bytes from the peer, for the
    /// links it can see.
    pub(crate) fn links_alive(&self) -> HashMap<ZenohId, std::time::Instant> {
        let mut alive = HashMap::new();
        let Some(guard) = self.guard.as_ref().filter(|guard| guard.sees()) else {
            return alive;
        };
        let links: Vec<_> = self
            .tcp_links()
            .map(|(peer, local, remote)| (peer, (local, remote)))
            .collect();
        for (peer, at) in guard.alive(links) {
            let latest = alive.entry(peer).or_insert(at);
            *latest = (*latest).max(at);
        }
        alive
    }

    /// A probe on its control session's TCP link to `peer`, where it can see it.
    pub(crate) fn link_probe(&self, peer: ZenohId) -> Option<LinkProbe> {
        self.tcp_links()
            .filter(|(zid, _, _)| *zid == peer)
            .find_map(|(_, local, remote)| LinkProbe::find(local, remote))
    }

    /// Closes every session (once each, in the shared layout).
    ///
    /// The close of a transport with further sessions returns within a second and leaves the
    /// rest to Zenoh. A listening transport's close returns within 3 s whatever its peers do:
    /// the sessions close on a thread of their own, a link still holding bytes
    /// after a second is cut at the socket, every remaining link after another,
    /// and after a third the close returns and leaves Zenoh to finish.
    pub async fn close(&self) -> Result<(), SessionError> {
        let sessions: &[zenoh::Session] = if self.shared {
            &self.sessions.all()[..1]
        } else {
            self.sessions.all()
        };
        let more = self.sessions.more().take();
        let Some(guard) = &self.guard else {
            if more.is_some() {
                let (done, closed) = tokio::sync::oneshot::channel();
                let sessions = sessions.to_vec();
                close_apart(move || {
                    let _ = done.send(close_in_order(&sessions, more));
                });
                // A send that waits on a dead link holds Zenoh's close, which goes on by itself.
                let closed = tokio::time::timeout(CLOSE_STEP, closed).await;
                return closed
                    .map_or(Ok(()), |closed| closed.unwrap_or(Ok(())))
                    .map_err(SessionError::from);
            }
            for session in sessions {
                session.close().await?;
            }
            return Ok(());
        };
        let (done, mut closed) = tokio::sync::oneshot::channel();
        let sessions = sessions.to_vec();
        std::thread::Builder::new()
            .name("rlmesh-close".into())
            .spawn(move || {
                let _ = done.send(close_in_order(&sessions, more));
            })?;
        for force in [Some(Cut::Waiting), Some(Cut::All), None] {
            if let Ok(result) = tokio::time::timeout(CLOSE_STEP, &mut closed).await {
                return match result {
                    Ok(closed) => closed.map_err(SessionError::from),
                    Err(_) => Ok(()),
                };
            }
            match force {
                Some(which) => {
                    let cut = guard.cut(which);
                    warn!(
                        cut,
                        ?which,
                        "links still open {CLOSE_STEP:?} into closing: cut"
                    );
                }
                None => warn!("Zenoh did not finish closing: left to it"),
            }
        }
        Ok(())
    }
}

fn first_dialed(endpoints: &Endpoints) -> Option<String> {
    let endpoint = endpoints.connect.first()?;
    let address = endpoint
        .split_once('/')
        .map_or(endpoint.as_str(), |(_, a)| a);
    Some(address.to_string())
}

struct Sessions {
    /// Taken only by drop.
    classes: Option<[zenoh::Session; 4]>,
    more: Mutex<Option<MoreSessions>>,
}

/// What [`Transport::another_session`] opens sessions on, and those that are open. Dropping it
/// closes them and the runtime, which nothing else does: it blocks on Zenoh.
struct MoreSessions {
    runtime: Runtime,
    open: HashMap<u64, zenoh::Session>,
    last: u64,
}

impl Sessions {
    fn of(classes: [zenoh::Session; 4], runtime: Option<Runtime>) -> Self {
        Self {
            classes: Some(classes),
            more: Mutex::new(runtime.map(|runtime| MoreSessions {
                runtime,
                open: HashMap::new(),
                last: 0,
            })),
        }
    }

    fn shared(session: zenoh::Session, runtime: Option<Runtime>) -> Self {
        let class = || session.clone();
        Self::of([class(), class(), class(), class()], runtime)
    }

    /// What [`zenoh::open`] does, keeping the runtime, which closing the session then leaves
    /// open: dropping what this returns, or a failed start, closes both. A link it dials
    /// belongs to the runtime this runs on: never the caller's, which may be blocked while the
    /// link must stay up, but Zenoh's receiving one, so what arrives wakes the thread that
    /// reads it and not another that passes it on.
    async fn open(config: zenoh::Config) -> Result<Self, SessionError> {
        let opening = ZRuntime::RX.spawn(async move {
            let mut runtime = RuntimeBuilder::new(config).build().await?;
            let session = zenoh::session::init(runtime.clone().into()).await?;
            let sessions = Self::shared(session, Some(runtime.clone()));
            runtime.start().await?;
            Ok(sessions)
        });
        opening
            .await
            .map_err(|err| SessionError::Zenoh(format!("opening a session failed: {err}").into()))?
    }

    fn all(&self) -> &[zenoh::Session; 4] {
        self.classes
            .as_ref()
            .unwrap_or_else(|| unreachable!("taken only by drop"))
    }

    fn more(&self) -> MutexGuard<'_, Option<MoreSessions>> {
        self.more.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Drop for MoreSessions {
    fn drop(&mut self) {
        use zenoh::Wait;
        for session in self.open.values() {
            let _ = session.close().wait();
        }
        let _ = self.runtime.close().wait();
    }
}

/// Closes `sessions`, then the sessions and the runtime `more` holds, whatever fails before.
fn close_in_order(
    sessions: &[zenoh::Session],
    more: Option<MoreSessions>,
) -> Result<(), zenoh::Error> {
    let closed = sessions
        .iter()
        .try_for_each(|session| zenoh::Wait::wait(session.close()));
    drop(more);
    closed
}

/// Runs `close`, which blocks on Zenoh, on a thread of its own rather than the runtime's blocking
/// pool: a pool that is shutting down drops what it is handed in place, holding a lock Zenoh's
/// close then takes.
pub(crate) fn close_apart(close: impl FnOnce() + Send + 'static) {
    let _ = std::thread::Builder::new()
        .name("rlmesh-close".into())
        .spawn(close);
}

impl Drop for Sessions {
    fn drop(&mut self) {
        let (classes, more) = (self.classes.take(), self.more().take());
        close_apart(move || {
            drop(classes);
            drop(more);
        });
    }
}

/// Keeps one of a transport's further sessions open ([`Transport::another_session`]).
pub(crate) struct SessionLease {
    sessions: Weak<Sessions>,
    id: u64,
}

impl Drop for SessionLease {
    /// It may run on a thread of Zenoh's, so it takes no lock there: another thread may hold it
    /// while it opens a session.
    fn drop(&mut self) {
        let Some(sessions) = self.sessions.upgrade() else {
            return;
        };
        let id = self.id;
        close_apart(move || {
            let ended = sessions
                .more()
                .as_mut()
                .and_then(|more| more.open.remove(&id));
            if let Some(session) = ended {
                let _ = zenoh::Wait::wait(session.close());
            }
        });
    }
}

/// Runs `work`, which blocks on Zenoh, on the blocking pool and waits for
/// it.
///
/// Zenoh resolves an open (and a close, and a few state queries) with a nested
/// `block_on` on the calling thread; on a thread already blocking on a future
/// that nested call steals the outer one's wakeups, and a future waiting on
/// them is never polled again. A blocking-pool thread runs no other future.
pub async fn off_thread<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, SessionError> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|err| SessionError::Zenoh(format!("a blocking Zenoh call failed: {err}").into()))
}

fn multi_thread(runtime: &tokio::runtime::Handle) -> bool {
    runtime.runtime_flavor() != tokio::runtime::RuntimeFlavor::CurrentThread
}

static OPENED_IN: OnceLock<u32> = OnceLock::new();

/// Refuses to go on in a process forked from one that opened a session: the child inherits the
/// runtimes' state but none of their threads, so whatever it awaits would wait forever. Call it
/// before the first await of anything that connects.
///
/// # Errors
/// [`SessionError::Forked`] in a process forked from one that had opened a session.
pub fn refuse_forked_child() -> Result<(), SessionError> {
    refuse_if_forked(&OPENED_IN, std::process::id())
}

fn refuse_if_forked(opened_in: &OnceLock<u32>, pid: u32) -> Result<(), SessionError> {
    if *opened_in.get_or_init(|| pid) == pid {
        Ok(())
    } else {
        Err(SessionError::Forked)
    }
}

/// Opens a Zenoh session off the calling thread (see [`off_thread`]).
///
/// # Errors
/// [`SessionError::Forked`] in a process forked from one that had opened a session.
pub async fn open_session(config: zenoh::Config) -> Result<zenoh::Session, SessionError> {
    refuse_forked_child()?;
    off_thread(move || zenoh::Wait::wait(zenoh::open(config)))
        .await?
        .map_err(SessionError::from)
}

async fn guard(sessions: &[zenoh::Session], config: &TransportConfig) -> Option<Arc<LinkGuard>> {
    let listens = match &config.layout {
        Layout::Shared(endpoints) => !endpoints.listen.is_empty(),
        Layout::PerClass(classes) => classes.iter().any(|c| !c.listen.is_empty()),
    };
    if config.tuning.client || !listens {
        return None;
    }
    let mut ports = Vec::new();
    for session in sessions {
        for locator in session.info().locators().await {
            if locator.protocol().as_str() == "tcp"
                && let Ok(addr) = locator.address().as_str().parse::<SocketAddr>()
            {
                ports.push(addr.port());
            }
        }
    }
    LinkGuard::start(ports, config.tuning.guard).map(Arc::new)
}

/// `n` `tcp/127.0.0.1:{port}` endpoints on ports that were free a moment
/// ago, for tests and demos. The OS picks them and they are released before
/// Zenoh binds them, so another process could race for one.
pub fn free_local_tcp_endpoints(n: usize) -> Result<Vec<String>, SessionError> {
    let listeners = (0..n)
        .map(|_| std::net::TcpListener::bind("127.0.0.1:0"))
        .collect::<Result<Vec<_>, _>>()?;
    listeners.iter().map(|l| Ok(tcp(l.local_addr()?))).collect()
}

/// A port on `ip` that was free a moment ago for TCP and UDP both (a host
/// listens on TCP and offers boards UDP on the same number). Same race as
/// [`free_local_tcp_endpoints`].
pub fn free_local_base(ip: IpAddr) -> Result<SocketAddr, SessionError> {
    for _ in 0..64 {
        let tcp = std::net::TcpListener::bind(SocketAddr::new(ip, 0))?;
        let addr = tcp.local_addr()?;
        if std::net::UdpSocket::bind(addr).is_ok() {
            return Ok(addr);
        }
    }
    Err(SessionError::Config("no free local port".into()))
}

/// Opens a session host's listener on a free local port (for tests and
/// demos): the address is what peers dial.
pub async fn open_local_listener(ip: IpAddr) -> Result<(Transport, SocketAddr), SessionError> {
    let mut last = SessionError::Config("no free local port".into());
    for _ in 0..16 {
        let base = free_local_base(ip)?;
        match Transport::open(&TransportConfig::host_tcp(base)).await {
            Ok(transport) => return Ok((transport, base)),
            Err(err) => last = err,
        }
    }
    Err(last)
}

/// An encoded message as one `ZBytes`, gathering its segments without
/// copying them.
pub fn frame_zbytes(encoded: Encoded) -> ZBytes {
    segmented_payload(encoded.segments)
}

struct ZOwner(ZBytes);

impl AsRef<[u8]> for ZOwner {
    fn as_ref(&self) -> &[u8] {
        self.0.slices().next().unwrap_or(&[])
    }
}

/// A received payload as [`Bytes`]: zero-copy when it is one contiguous
/// slice (every payload that crossed a link), one copy otherwise (an
/// in-process delivery of a gathered frame).
pub fn payload_bytes(payload: &ZBytes) -> Bytes {
    let mut slices = payload.slices();
    match (slices.next(), slices.next()) {
        (None, _) => Bytes::new(),
        (Some(_), None) => Bytes::from_owner(ZOwner(payload.clone())),
        (Some(_), Some(_)) => Bytes::from(payload.to_bytes().into_owned()),
    }
}

/// A payload of `segments` in order, none of them copied.
pub fn segmented_payload(segments: Vec<Bytes>) -> ZBytes {
    let mut writer = ZBytes::writer();
    for segment in segments {
        writer.append(ZBytes::from(segment));
    }
    writer.finish()
}

#[cfg(test)]
mod tests;
