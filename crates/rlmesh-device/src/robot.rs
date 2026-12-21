use alloc::boxed::Box;
use alloc::collections::{BTreeMap, VecDeque};
use alloc::string::String;
use alloc::vec::Vec;

use rlmesh_protocol::auth::{Credential, Link};
use rlmesh_protocol::crypto::handshake::IkInitiator;
use rlmesh_protocol::wire::{
    ChannelId, ChannelPriority, Command, CtlStatus, DeviceView, Epoch, Health, Heartbeat, Mode,
    PartSpec, ParticipantId, Reason, ReasonCode, SessionId, SessionKeys, TenantId, TimingSample,
};

mod ctl;
mod datagram;
mod edge;
mod lifecycle;
mod publish;
mod receive;
mod rest;

use self::ctl::{Asked, Pending};
use self::datagram::DatagramLink;
use self::edge::Edge;
use self::publish::{Outlet, Published};
use self::rest::Rest;

pub use self::datagram::{PROBE_FIRST_MS, PROBE_LANE, PROBE_MS, PathTime};
pub use self::edge::Tick;
pub use self::publish::{PublishError, Publishing, Streamed, UNDEMANDED_HZ};
pub use self::receive::{Dropped, Received};

/// How long a query waits for its reply before the transport gives up.
pub const QUERY_MS: u32 = 2000;
/// The pause before starting over after a failure.
pub const RETRY_MS: u32 = 1000;
/// With no heartbeat echo and no valid signed state for this long, the host counts as lost.
pub const HOST_LOST_MS: u32 = 5000;
/// How long past its timeout a query may go unreported before the robot counts it over: a
/// transport whose read task is stuck never reports it.
pub const QUERY_MARGIN_MS: u32 = 500;
/// With no reply from the host for this long, a failure also has the transport drop and
/// reopen its links: nothing else revives a link whose peer is gone.
pub const LINK_LOST_MS: u32 = HOST_LOST_MS;
const MAX_BACKOFF_MS: u32 = 30_000;
const CTL_TRIES: u8 = 3;
const GET_KEYS_MS: u64 = 250;
const CTL_QUEUE_MAX: usize = 16;
/// The longest message a robot takes: what zenoh-pico reassembles at most (`Z_FRAG_MAX_SIZE`,
/// as boards are built).
pub const MAX_RECEIVED: usize = 4096;

/// The control class: the first of a robot's class sessions.
pub const CLASS_CONTROL: u8 = 0;

/// Subscription ids, for [`Robot::sample`]: `host/view/{id}`, this robot's signed device
/// view.
pub const SUB_VIEW: u8 = 0;
/// `p/{id}/hb/echo`.
pub const SUB_ECHO: u8 = 2;
/// `p/{id}/keys`.
pub const SUB_KEYS: u8 = 3;
/// `estop/*`: every member's e-stop signal.
pub const SUB_ESTOP: u8 = 4;
/// The commands of part `i` (in the map's order) are `SUB_COMMANDS + i`.
pub const SUB_COMMANDS: u8 = 5;
/// `p/{id}/view`: this robot's device view sealed under its `k_down`, from a host that seals
/// it ([`VIEW_DEVICE_SEALED`](rlmesh_protocol::wire::version::VIEW_DEVICE_SEALED)).
pub const SUB_VIEW_SEALED: u8 = 255;

/// What a robot needs to join.
#[derive(Debug, Clone)]
pub struct Config {
    /// The session's tenant (`local` for an embedded host).
    pub tenant: TenantId,
    /// The session.
    pub session: SessionId,
    /// This robot's participant id and display name.
    pub name: ParticipantId,
    /// Its device key and the host's static key.
    pub credential: Credential,
    /// The robot's map, as authored JSON.
    pub robot_json: String,
    /// The heartbeat period.
    pub heartbeat_ms: u32,
    /// The host's address: its IP or name, and its port.
    pub host: (String, u16),
}

/// Why a [`Config`] can't make a robot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigError {
    Map(String),
    Heartbeat,
}

impl core::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Map(why) => write!(f, "the robot's map: {why}"),
            Self::Heartbeat => f.write_str("the heartbeat period is 0"),
        }
    }
}

/// What the transport is asked to do, on traffic class `class` (0 control, 1 realtime, 2
/// data, 3 bulk: a session each, to the address's port).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    Subscribe {
        class: u8,
        sub: u8,
        key: String,
    },
    Unsubscribe {
        sub: u8,
    },
    Token {
        class: u8,
        key: String,
    },
    Query {
        class: u8,
        id: u32,
        timeout_ms: u32,
        key: String,
        payload: Option<Vec<u8>>,
    },
    Reset,
    Reconnect,
    Publish {
        class: u8,
        key: String,
        payload: Vec<u8>,
    },
    DatagramOpen {
        port: u16,
    },
    Datagram {
        lane: String,
        payload: Vec<u8>,
    },
    DatagramClose,
}

/// Where the robot is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Host,
    Handshake,
    Attach,
    Declare,
    Running,
    Retry,
}

/// Why the robot last started over.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fault {
    NoReply,
    Handshake,
    Refused(CtlStatus, String),
    HostLost,
    Internal,
}

impl core::fmt::Display for Fault {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NoReply => f.write_str("no reply from the host"),
            Self::Handshake => {
                f.write_str("the host there has another key: copy the address it prints again")
            }
            Self::Refused(_, why) => write!(f, "the host refused: {why}"),
            Self::HostLost => f.write_str("lost the host"),
            Self::Internal => f.write_str("internal error"),
        }
    }
}

fn copied(payload: &[u8]) -> Option<Vec<u8>> {
    let mut copy = Vec::new();
    copy.try_reserve_exact(payload.len()).ok()?;
    copy.extend_from_slice(payload);
    Some(copy)
}

struct Routes {
    view: String,
    sealed_view: String,
    echo: String,
    heartbeat: String,
}

impl Routes {
    fn new(keys: &SessionKeys, me: &ParticipantId) -> Self {
        Self {
            view: keys.host_view(me),
            sealed_view: keys.participant_view(me),
            echo: keys.heartbeat_echo(me),
            heartbeat: keys.heartbeat(me),
        }
    }
}

/// The robot.
pub struct Robot {
    config: Config,
    keys: SessionKeys,
    routes: Routes,
    backoff_ms: u32,
    refused_ms: u32,
    paths: Vec<String>,
    phase: Phase,
    out: Vec<Action>,
    started: bool,
    next_query: u32,
    waiting: Option<Asked>,
    initiator: Option<IkInitiator>,
    link: Option<Link>,
    checker_due: bool,
    sealed_seen: bool,
    sealed_views: u64,
    signed_views: u64,
    dropped: [[u64; Dropped::ALL.len()]; 4],
    pending: Option<Pending>,
    queue: VecDeque<Command>,
    hint: Option<Fault>,
    view: Option<DeviceView>,
    spare: Option<DeviceView>,
    views: u64,
    observed_ns: i64,
    parts: Vec<PartSpec>,
    samples: Vec<Option<Published>>,
    applied_streams: Vec<Option<Published>>,
    command_keys: Vec<String>,
    edges: Vec<Edge>,
    edge_of: Vec<Option<usize>>,
    rest: Vec<Rest>,
    refused_before: Vec<u64>,
    attaches: u32,
    subscribed: Vec<bool>,
    seqs: BTreeMap<ChannelId, Outlet>,
    fault: Option<Fault>,
    retry_at: u64,
    next_heartbeat: u64,
    last_heard: u64,
    echoes: u64,
    heartbeat_seq: u64,
    previous: Option<TimingSample>,
    generation: u32,
    last_get_keys: Option<u64>,
    ticked: Vec<Option<u64>>,
    tick_periods: Vec<u64>,
    /// Where each part's command ends, without the wire's padding.
    command_len: Vec<Option<usize>>,
    accepted: u64,
    last_accepted: u64,
    applied: u64,
    estop: Option<Reason>,
    latches: u64,
    last_code: ReasonCode,
    datagram_wanted: bool,
    datagram: Option<DatagramLink>,
    path_time: PathTime,
    beat: Heartbeat,
    unsent: u64,
    streamed: Vec<[Streamed; 2]>,
}

impl core::fmt::Debug for Robot {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Robot")
            .field("name", &self.config.name)
            .field("phase", &self.phase)
            .field("fault", &self.fault)
            .finish_non_exhaustive()
    }
}

fn ns(now_us: u64) -> i64 {
    i64::try_from(now_us.saturating_mul(1000)).unwrap_or(i64::MAX)
}

fn class_of(priority: ChannelPriority) -> u8 {
    match priority {
        ChannelPriority::Control => 0,
        ChannelPriority::Realtime => 1,
        ChannelPriority::Data => 2,
        ChannelPriority::Bulk => 3,
    }
}

impl Robot {
    /// A robot that starts joining on the first [`Self::poll`], built in its allocation: it
    /// is too large for a board's stack.
    ///
    /// # Errors
    /// [`ConfigError`]: a map the host would refuse, checked here first.
    pub fn new(config: Config) -> Result<Box<Self>, ConfigError> {
        if config.heartbeat_ms == 0 {
            return Err(ConfigError::Heartbeat);
        }
        crate::heap::room();
        let parts = crate::map::parts(&config.robot_json)
            .ok_or_else(|| ConfigError::Map(String::from("not a JSON object of parts")))?;
        if let Some(part) = parts.iter().find(|p| p.commanded && p.safe.is_none()) {
            let why = alloc::format!("{}: a commanded part needs a safe behaviour", part.path);
            return Err(ConfigError::Map(why));
        }
        let rest = rest::of(&parts);
        let paths: Vec<String> = parts.into_iter().map(|p| p.path).collect();
        let keys = SessionKeys::new(&config.tenant, config.session);
        let routes = Routes::new(&keys, &config.name);
        let name = config.name.clone();
        let robot = Box::<Self>::new_uninit();
        Ok(Box::write(
            robot,
            Self {
                subscribed: alloc::vec![false; paths.len()],
                edge_of: alloc::vec![None; paths.len()],
                ticked: alloc::vec![None; paths.len()],
                streamed: alloc::vec![[Streamed::default(); 2]; paths.len()],
                paths,
                rest,
                config,
                keys,
                routes,
                backoff_ms: RETRY_MS,
                refused_ms: RETRY_MS,
                phase: Phase::Host,
                out: Vec::with_capacity(16),
                started: false,
                next_query: 0,
                waiting: None,
                initiator: None,
                link: None,
                checker_due: false,
                sealed_seen: false,
                sealed_views: 0,
                signed_views: 0,
                dropped: [[0; Dropped::ALL.len()]; 4],
                pending: None,
                queue: VecDeque::new(),
                hint: None,
                view: None,
                spare: None,
                views: 0,
                observed_ns: 0,
                parts: Vec::new(),
                samples: Vec::new(),
                applied_streams: Vec::new(),
                command_keys: Vec::new(),
                edges: Vec::new(),
                refused_before: Vec::new(),
                attaches: 0,
                seqs: BTreeMap::new(),
                fault: None,
                retry_at: 0,
                next_heartbeat: 0,
                last_heard: 0,
                echoes: 0,
                heartbeat_seq: 0,
                previous: None,
                generation: 0,
                last_get_keys: None,
                tick_periods: Vec::new(),
                command_len: Vec::new(),
                accepted: 0,
                last_accepted: 0,
                applied: 0,
                estop: None,
                latches: 0,
                last_code: ReasonCode::EstopLocal,
                datagram_wanted: true,
                datagram: None,
                path_time: PathTime::default(),
                beat: Heartbeat {
                    participant: name,
                    epoch: Epoch(0),
                    mode: Mode::Disarmed,
                    seq: 0,
                    t1_ns: 0,
                    previous: None,
                    last_seq_seen: Vec::new(),
                    last_chunk_accepted: 0,
                    last_chunk_applied: 0,
                    queue_depth: 0,
                    health: Health::Ok,
                    rejected: Vec::new(),
                    clock_refused: Vec::new(),
                    chunk_timing: Vec::new(),
                    chunks_accepted: 0,
                    datagram: None,
                },
                unsent: 0,
            },
        ))
    }

    /// Where it is.
    pub fn phase(&self) -> Phase {
        self.phase
    }

    /// Why it last started over, if it has.
    pub fn fault(&self) -> Option<&Fault> {
        self.fault.as_ref()
    }

    /// Where it connects: a host and its port (every class dials it).
    pub fn host(&self) -> (&str, u16) {
        (&self.config.host.0, self.config.host.1)
    }

    /// This attach's generation (0 before the first).
    pub fn generation(&self) -> u32 {
        self.generation
    }

    /// The map's part paths, in its order: the indices every call takes.
    pub fn paths(&self) -> &[String] {
        &self.paths
    }

    /// The index of `path` in the map.
    pub fn part(&self, path: &str) -> Option<usize> {
        self.paths.iter().position(|p| p == path)
    }

    /// The index in the map of the part with `channel`, once running.
    pub fn part_of(&self, channel: ChannelId) -> Option<usize> {
        self.parts.iter().position(|p| p.channel == channel)
    }

    /// Attaches the host accepted, in any session: one more each time the robot joined again.
    pub fn attaches(&self) -> u32 {
        self.attaches
    }
}

#[cfg(test)]
mod tests;
