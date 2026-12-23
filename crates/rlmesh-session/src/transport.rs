//! Zenoh sends every priority of a session over one link, where a camera would delay heartbeats,
//! lease renewals and commands: so each traffic class gets a session, and a link, of its own.

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak};
use std::time::Duration;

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

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TrafficClass {
    Control,
    Realtime,
    Data,
    Bulk,
}

impl TrafficClass {
    pub const ALL: [Self; 4] = [Self::Control, Self::Realtime, Self::Data, Self::Bulk];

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

    pub fn name(self) -> &'static str {
        match self {
            Self::Control => "control",
            Self::Realtime => "realtime",
            Self::Data => "data",
            Self::Bulk => "bulk",
        }
    }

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClassQos {
    pub priority: Priority,
    pub reliability: Reliability,
    pub congestion: CongestionControl,
    pub express: bool,
}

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

/// The echo is sent from a callback that must never block, and a late one is worthless.
pub(crate) const HEARTBEAT_CONGESTION: CongestionControl = CongestionControl::Drop;
pub(crate) const CONTROL_CONGESTION: CongestionControl = CongestionControl::Block;
pub(crate) const RESENT_CONGESTION: CongestionControl = CongestionControl::Drop;
pub(crate) const CONTROL_PRIORITY: Priority = Priority::RealTime;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Endpoints {
    pub listen: Vec<String>,
    pub connect: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Layout {
    Shared(Endpoints),
    PerClass([Endpoints; 4]),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransportTuning {
    /// How long the other end keeps a link on which this side is silent, not how long this side
    /// keeps a peer. A robot session's heartbeats say who lives, so it is short there.
    pub lease: Duration,
    pub keep_alive: u32,
    /// Zenoh's default of 1 ms stalls a 1 kHz publisher on a congested link.
    pub drop_wait: Option<Duration>,
    /// Listen nowhere and reach everyone through the host dialed.
    pub client: bool,
    /// `None` fails at once when the host does not listen yet.
    pub connect_timeout: Option<Duration>,
    pub open_timeout: Option<Duration>,
    pub link: Option<LinkAuth>,
    /// Counted over the whole message, not each batch: a large one needs its size over the link's
    /// rate.
    pub block_wait: Option<Duration>,
    /// Zenoh drops a larger one fragment by fragment, never buffering it whole.
    pub max_message_bytes: Option<usize>,
    pub guard: GuardLimits,
    pub more_sessions: bool,
    pub receive_buffers: Option<usize>,
}

#[derive(Clone, PartialEq, Eq)]
pub struct LinkAuth {
    pub password: zeroize::Zeroizing<String>,
    /// Zenoh reads it at open: the caller may delete it then.
    pub dictionary: Option<PathBuf>,
}

impl std::fmt::Debug for LinkAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LinkAuth")
            .field("dictionary", &self.dictionary)
            .finish_non_exhaustive()
    }
}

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

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransportConfig {
    pub layout: Layout,
    pub tuning: TransportTuning,
}

fn tcp(addr: SocketAddr) -> String {
    format!("tcp/{addr}")
}

impl TransportConfig {
    pub fn shared(listen: &[&str], connect: &[&str]) -> Self {
        Self {
            layout: Layout::Shared(Endpoints {
                listen: listen.iter().map(ToString::to_string).collect(),
                connect: connect.iter().map(ToString::to_string).collect(),
            }),
            tuning: TransportTuning::default(),
        }
    }

    pub fn host_tcp(listen: SocketAddr) -> Self {
        Self::shared(&[&tcp(listen)], &[])
    }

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

    #[must_use]
    pub fn with_tuning(mut self, tuning: TransportTuning) -> Self {
        self.tuning = tuning;
        self
    }
}

/// Zenoh's most, so a burst of express samples is not dropped.
pub const REALTIME_QUEUE_BATCHES: usize = 16;

/// A link over Zenoh's limit is closed without an answer, which a participant cannot tell from a
/// refused key.
const LISTENER_LINKS: usize = 8192;

/// Linux allows 1,024 by default, macOS as few as 10,240.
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

/// No scouting, so sessions on one host never discover each other by accident.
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

#[derive(Clone)]
pub struct Transport {
    sessions: Arc<Sessions>,
    shared: bool,
    client: bool,
    link: Option<LinkAuth>,
    in_process: bool,
    guard: Option<Arc<LinkGuard>>,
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

    pub fn is_shared(&self) -> bool {
        self.shared
    }

    /// It opens no link of its own, so no lease a starved process could let lapse.
    pub fn is_in_process(&self) -> bool {
        self.in_process
    }

    pub(crate) fn ridden(&self) -> Self {
        Self {
            in_process: true,
            ..self.clone()
        }
    }

    pub fn is_client(&self) -> bool {
        self.client
    }

    pub fn link(&self) -> Option<&LinkAuth> {
        self.link.as_ref()
    }

    pub(crate) fn dialed(&self) -> Option<&str> {
        self.dialed.as_deref().filter(|_| !self.in_process)
    }

    pub fn session(&self, class: TrafficClass) -> &zenoh::Session {
        &self.sessions.all()[class.index()]
    }

    pub fn control(&self) -> &zenoh::Session {
        self.session(TrafficClass::Control)
    }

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

    pub fn for_priority(&self, priority: ChannelPriority) -> &zenoh::Session {
        self.session(TrafficClass::of(priority))
    }

    pub(crate) async fn drained(&self, deadline: tokio::time::Instant) -> bool {
        match &self.guard {
            Some(guard) => guard.drained(deadline).await,
            None => true,
        }
    }

    fn tcp_links(&self) -> impl Iterator<Item = (ZenohId, SocketAddr, SocketAddr)> {
        let address = |locator: &zenoh::config::Locator| {
            (locator.protocol().as_str() == "tcp")
                .then(|| locator.address().as_str().parse::<SocketAddr>().ok())
                .flatten()
        };
        zenoh::Wait::wait(self.control().info().links())
            .filter_map(move |link| Some((*link.zid(), address(link.src())?, address(link.dst())?)))
    }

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

    pub(crate) fn link_probe(&self, peer: ZenohId) -> Option<LinkProbe> {
        self.tcp_links()
            .filter(|(zid, _, _)| *zid == peer)
            .find_map(|(_, local, remote)| LinkProbe::find(local, remote))
    }

    /// A listener's close returns within 3 s whatever its peers do: it cuts their links at the
    /// socket.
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
    classes: Option<[zenoh::Session; 4]>,
    more: Mutex<Option<MoreSessions>>,
}

/// Dropping it blocks on Zenoh.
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

    /// A dialled link lives on the runtime this runs on: not the caller's, which may be blocked,
    /// but Zenoh's receiving one, so what arrives wakes the thread that reads it.
    async fn open(config: zenoh::Config) -> Result<Self, SessionError> {
        let opening = ZRuntime::RX.spawn(async move {
            let mut runtime = RuntimeBuilder::new(config).build().await?;
            let session = zenoh::session::init(runtime.clone().into()).await?;
            // Before the start: a failed one then closes the session and the runtime.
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

/// Drops `more` though a close before it failed: nothing else closes its runtime.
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

/// A blocking pool that is shutting down drops what it is handed in place, holding a lock Zenoh's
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

pub(crate) struct SessionLease {
    sessions: Weak<Sessions>,
    id: u64,
}

impl Drop for SessionLease {
    /// It may run on a thread of Zenoh's, and another may hold the lock while it opens a session.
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

/// Zenoh opens and closes in a nested `block_on`, which on a thread already blocking on a future
/// steals that future's wakeups.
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

/// A forked child has the runtimes' state but none of their threads, so whatever it awaits waits
/// forever. Call it before the first await of anything that connects.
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

/// They are released before Zenoh binds them, so another process could take one.
pub fn free_local_tcp_endpoints(n: usize) -> Result<Vec<String>, SessionError> {
    let listeners = (0..n)
        .map(|_| std::net::TcpListener::bind("127.0.0.1:0"))
        .collect::<Result<Vec<_>, _>>()?;
    listeners.iter().map(|l| Ok(tcp(l.local_addr()?))).collect()
}

/// A host offers boards UDP on the number of its TCP port.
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

struct ZOwner(ZBytes);

impl AsRef<[u8]> for ZOwner {
    fn as_ref(&self) -> &[u8] {
        self.0.slices().next().unwrap_or(&[])
    }
}

pub fn payload_bytes(payload: &ZBytes) -> Bytes {
    let mut slices = payload.slices();
    match (slices.next(), slices.next()) {
        (None, _) => Bytes::new(),
        (Some(_), None) => Bytes::from_owner(ZOwner(payload.clone())),
        (Some(_), Some(_)) => Bytes::from(payload.to_bytes().into_owned()),
    }
}

pub fn segmented_payload(segments: Vec<Bytes>) -> ZBytes {
    let mut writer = ZBytes::writer();
    for segment in segments {
        writer.append(ZBytes::from(segment));
    }
    writer.finish()
}

#[cfg(test)]
mod tests;
