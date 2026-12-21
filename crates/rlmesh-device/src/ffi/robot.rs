use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::ffi::{CStr, c_char, c_int};

use rlmesh_protocol::wire::{
    CtlStatus, EdgeMode, LATE_BUCKETS, Mode, ParticipantId, ReasonCode, SessionId, TenantId,
};

use super::{
    CRng, RLMESH_DEVICE_ERR_ARG, RLMESH_DEVICE_ERR_CONFIG, RLMESH_DEVICE_ERR_INVALID,
    RLMESH_DEVICE_ERR_NO_MEMORY, RLMESH_DEVICE_ERR_NOT_READY, RLMESH_DEVICE_OK, Random,
};
use rlmesh_protocol::crypto::{Checked, SignedChecker};

use crate::address;
use rlmesh_protocol::edge::Rejection;

use crate::robot::{
    Action, Config, Dropped, Fault, MAX_RECEIVED, Phase, PublishError, Received, Robot,
};

/// `rlmesh_device_robot_config_t`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RlmeshDeviceRobotConfig {
    /// The address the host printed, with its key.
    pub address: *const c_char,
    /// This robot's name; null takes the address's.
    pub name: *const c_char,
    /// The robot's map, as authored JSON.
    pub robot_json: *const c_char,
    /// The heartbeat period; 0 is refused.
    pub heartbeat_ms: u32,
    /// Cryptographic randomness, for the handshake.
    pub random: Option<Random>,
}

/// `rlmesh_device_action_t`'s kinds: subscribe.
pub const RLMESH_DEVICE_SUBSCRIBE: u8 = 1;
/// Declare a liveliness token.
pub const RLMESH_DEVICE_TOKEN: u8 = 2;
/// Query a key.
pub const RLMESH_DEVICE_QUERY: u8 = 3;
/// Publish.
pub const RLMESH_DEVICE_PUBLISH: u8 = 4;
/// Drop every subscription and token: the robot starts over.
pub const RLMESH_DEVICE_RESET: u8 = 5;
/// Close every session to the host, however healthy it looks: replies stopped.
pub const RLMESH_DEVICE_RECONNECT: u8 = 6;
/// Open the datagram socket to the host on UDP `port`.
pub const RLMESH_DEVICE_DATAGRAM_OPEN: u8 = 7;
/// Send `payload` on the datagram socket, in place of one not yet sent on lane `key`.
pub const RLMESH_DEVICE_DATAGRAM: u8 = 8;
/// Close the datagram socket.
pub const RLMESH_DEVICE_DATAGRAM_CLOSE: u8 = 9;
pub const RLMESH_DEVICE_UNSUBSCRIBE: u8 = 10;

/// `rlmesh_device_action_t`: borrowed from the robot until the next call on it.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RlmeshDeviceAction {
    /// `RLMESH_DEVICE_SUBSCRIBE`, `_TOKEN`, `_QUERY` or `_PUBLISH`.
    pub kind: u8,
    /// The traffic class: a session of its own to the host's port.
    pub class: u8,
    /// A subscription's id, for `rlmesh_device_robot_sample`.
    pub sub: u8,
    /// Whether a query carries `payload`.
    pub has_payload: u8,
    /// A query's id, for `_reply` and `_query_done`.
    pub query_id: u32,
    /// How long a query waits for replies.
    pub timeout_ms: u32,
    /// The key expression, NUL-terminated.
    pub key: *const c_char,
    /// A query's or publication's payload.
    pub payload: *const u8,
    /// Its length.
    pub payload_len: usize,
    /// `RLMESH_DEVICE_DATAGRAM_OPEN`'s UDP port.
    pub port: u16,
}

/// `rlmesh_device_robot_status_t`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RlmeshDeviceRobotStatus {
    /// 0 reading the host, 1 handshake, 2 attach, 3 declaring its parts, 4 running, 5 waiting
    /// to retry.
    pub phase: u8,
    /// Why it last started over: 0 not since it last joined, 1 no reply (none its signed state), 2 the handshake
    /// failed (another host's key), 3 refused (`refused_status`, the proto's `CtlStatus`
    /// number), 4 the host lost, 5 internal.
    pub fault: u8,
    /// The host's status code for a refusal.
    pub refused_status: u8,
    /// The session mode: 0 none yet, 1 disarmed, 2 armed, 3 active, 4 safe, 5 e-stop.
    pub mode: u8,
    /// This attach's generation.
    pub generation: u32,
    /// The authority epoch.
    pub epoch: u64,
    /// Heartbeat echoes received.
    pub echoes: u64,
    /// Command chunks the edges accepted.
    pub chunks_accepted: u64,
    /// The e-stop latch: 0 clear, 1 this robot's own stop, 2 a member's signal.
    pub estop: u8,
    /// Why the edges last refused a chunk, this attach: 0 none, or the code
    /// `rlmesh_device_refusal_name` names.
    pub last_refusal: u8,
    /// Chunks the edges refused, this attach.
    pub chunks_refused: u64,
}

/// No part: `rlmesh_device_tick_t.part` and the handover's.
pub const RLMESH_DEVICE_NO_PART: u8 = 0xFF;

/// `rlmesh_device_tick_t`: borrowed from the robot until the next call on it.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RlmeshDeviceTick {
    /// The edge mode: 0 idle, 1 driving, 2 hold, 3 safe, 4 e-stop.
    pub mode: u8,
    /// The part it concerns (the active or last-driven member of the group), or
    /// `RLMESH_DEVICE_NO_PART`.
    pub part: u8,
    /// Whether `value` is an action to dispatch to `part`.
    pub has_action: u8,
    /// A handover between members starts: switch the control mode from `handover_from` to
    /// `handover_to`, then call `rlmesh_device_robot_handover_done`.
    pub handover: u8,
    /// The handover's parts.
    pub handover_from: u8,
    /// The handover's parts.
    pub handover_to: u8,
    /// The action, ending at the command's last field (`Robot::tick`).
    pub value: *const u8,
    /// Its length.
    pub value_len: usize,
    /// The declared safe behaviour to run now (`"hold"`, `"stop"`, ...), NUL-terminated, or
    /// null.
    pub safe: *const c_char,
}

/// `rlmesh_device_chunk_timing_t`: how one commanded part's chunks arrived this attach.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RlmeshDeviceChunkTiming {
    /// Chunks that reached its edge, whatever became of them.
    pub received: u64,
    /// Chunks it accepted.
    pub accepted: u64,
    /// Gaps in the seqs of accepted chunks under one lease token.
    pub lost: u32,
    /// Accepted chunks by lateness on arrival against their first slot: `[0, 1)` ms, `[1,
    /// 2)`, `[2, 4)`, ...
    pub late_ms: [u32; LATE_BUCKETS],
    /// The latest any accepted chunk arrived, in microseconds.
    pub late_max_us: u32,
    /// The longest time between two accepted chunks, in microseconds.
    pub gap_max_us: u32,
}

/// `rlmesh_device_robot_t`: the robot, its randomness, and what the caller borrows from it.
pub struct DeviceRobot {
    robot: Box<Robot>,
    rng: CRng,
    queue: VecDeque<Action>,
    host: Vec<u8>,
    key: Vec<u8>,
    payload: Vec<u8>,
    value: Vec<u8>,
    safe: Vec<u8>,
}

unsafe fn text<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        return None;
    }
    // SAFETY: per the contract.
    unsafe { CStr::from_ptr(p) }.to_str().ok()
}

fn nul(text: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len() + 1);
    out.extend_from_slice(text.as_bytes());
    out.push(0);
    out
}

/// A new robot, joining on the first `rlmesh_device_robot_next`.
///
/// # Safety
/// `config` and `out` are null or valid; the config's strings are null or
/// NUL-terminated.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_new(
    config: *const RlmeshDeviceRobotConfig,
    out: *mut *mut DeviceRobot,
) -> c_int {
    // SAFETY: null or valid per the contract.
    let Some(c) = (unsafe { config.as_ref() }) else {
        return RLMESH_DEVICE_ERR_ARG;
    };
    let Some(random) = c.random.filter(|_| !out.is_null()) else {
        return RLMESH_DEVICE_ERR_ARG;
    };
    // SAFETY: the config's strings, per the contract.
    let robot = match unsafe { checked(c) }.map(Robot::new) {
        Ok(Ok(robot)) => robot,
        Ok(Err(_)) => return RLMESH_DEVICE_ERR_CONFIG,
        Err((code, _)) => return code,
    };
    let host = nul(robot.host().0);
    let safe = Vec::with_capacity(robot.longest_safe() + 1);
    let robot = Box::new(DeviceRobot {
        robot,
        rng: CRng(random),
        queue: VecDeque::with_capacity(16),
        host,
        key: Vec::new(),
        payload: Vec::new(),
        value: Vec::new(),
        safe,
    });
    // SAFETY: checked non-null; valid for a write per the contract.
    unsafe { out.write(Box::into_raw(robot)) };
    RLMESH_DEVICE_OK
}

unsafe fn checked(c: &RlmeshDeviceRobotConfig) -> Result<Config, (c_int, String)> {
    // SAFETY: per the contract.
    let (address, name, json) = unsafe { (text(c.address), text(c.name), text(c.robot_json)) };
    let (Some(address), Some(json)) = (address, json) else {
        let why = "it takes an address and a map";
        return Err((RLMESH_DEVICE_ERR_ARG, why.into()));
    };
    let invalid = |why: String| (RLMESH_DEVICE_ERR_CONFIG, why);
    let target =
        address::parse(address).map_err(|err| invalid(alloc::format!("the address: {err}")))?;
    let Some(name) = name.map(String::from).or(target.name) else {
        return Err((RLMESH_DEVICE_ERR_ARG, "the robot has no name".into()));
    };
    let named = |err| invalid(alloc::format!("the name: {err}"));
    let name = ParticipantId::new(name).map_err(named)?;
    let session = target.session.parse::<SessionId>();
    Ok(Config {
        tenant: TenantId::new(address::TENANT).map_err(named)?,
        session: session.unwrap_or_else(|_| SessionId::named(&target.session)),
        name,
        credential: target.key.credential(),
        robot_json: json.into(),
        heartbeat_ms: c.heartbeat_ms,
        host: (target.host, target.port),
    })
}

unsafe fn say(why: &str, out: *mut c_char, len: usize) {
    if out.is_null() || len == 0 {
        return;
    }
    let mut end = why.len().min(len - 1);
    while !why.is_char_boundary(end) {
        end -= 1;
    }
    // SAFETY: `out` is valid for `len` bytes per the contract, and `end` is below `len`.
    unsafe {
        core::ptr::copy_nonoverlapping(why.as_ptr(), out.cast(), end);
        out.add(end).write(0);
    }
}

/// Why `rlmesh_device_robot_new` refuses `config`, as text into `out` (cut to `len` bytes, NUL
/// included): empty when it does not.
///
/// # Safety
/// As `rlmesh_device_robot_new` for `config`; `out` null or valid for `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_config_error(
    config: *const RlmeshDeviceRobotConfig,
    out: *mut c_char,
    len: usize,
) {
    // SAFETY: per the contract.
    let unseeded = unsafe { config.as_ref() }.is_some_and(|c| c.random.is_none());
    // SAFETY: per the contract.
    let why = match unsafe { config.as_ref().map(|c| checked(c)) } {
        None => "no config".into(),
        Some(_) if unseeded => "no source of randomness".into(),
        Some(Err((_, why))) => why,
        Some(Ok(config)) => {
            Robot::new(config).map_or_else(|err| err.to_string(), |_| String::new())
        }
    };
    // SAFETY: per the contract.
    unsafe { say(&why, out, len) };
}

/// Why the robot last started over, as text into `out` (cut to `len` bytes, NUL included):
/// empty when it has not since it last joined. A refusal carries the host's own words, which name both builds when
/// they speak different wire revisions.
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`; `out` null or valid for `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_fault(
    robot: *const DeviceRobot,
    out: *mut c_char,
    len: usize,
) {
    // SAFETY: per the contract.
    let fault = unsafe { robot.as_ref() }.and_then(|r| r.robot.fault());
    let why = fault.map(ToString::to_string).unwrap_or_default();
    // SAFETY: per the contract.
    unsafe { say(&why, out, len) };
}

/// Frees a robot from `rlmesh_device_robot_new`; null is a no-op.
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`, and not used after.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_free(robot: *mut DeviceRobot) {
    if !robot.is_null() {
        // SAFETY: from `Box::into_raw`, per the contract.
        drop(unsafe { Box::from_raw(robot) });
    }
}

unsafe fn robot_mut<'a>(robot: *mut DeviceRobot) -> Option<&'a mut DeviceRobot> {
    // SAFETY: per the contract.
    unsafe { robot.as_mut() }
}

/// The host to connect to, NUL-terminated (owned by the robot), and in `*port` its port,
/// which every class dials.
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`; `port` null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_host(
    robot: *const DeviceRobot,
    port: *mut u16,
) -> *const c_char {
    // SAFETY: per the contract.
    let Some(r) = (unsafe { robot.as_ref() }) else {
        return core::ptr::null();
    };
    if !port.is_null() {
        // SAFETY: checked non-null; valid per the contract.
        unsafe { port.write(r.robot.host().1) };
    }
    r.host.as_ptr().cast()
}

/// The index of the part at `path` in the robot's map, which every part argument takes, or
/// -1.
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`; `path` null or
/// NUL-terminated.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_part(
    robot: *const DeviceRobot,
    path: *const c_char,
) -> c_int {
    // SAFETY: per the contract.
    let (Some(r), Some(path)) = (unsafe { robot.as_ref() }, unsafe { text(path) }) else {
        return -1;
    };
    r.robot
        .part(path)
        .and_then(|i| c_int::try_from(i).ok())
        .unwrap_or(-1)
}

/// Runs the robot's timers and hands out its next action: 1 with `*out` written (valid until
/// the next call on `robot`), 0 when there is none for now.
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`; `out` null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_next(
    robot: *mut DeviceRobot,
    now_us: u64,
    out: *mut RlmeshDeviceAction,
) -> c_int {
    // SAFETY: per the contract.
    let Some(r) = (unsafe { robot_mut(robot) }) else {
        return RLMESH_DEVICE_ERR_ARG;
    };
    if out.is_null() {
        return RLMESH_DEVICE_ERR_ARG;
    }
    if r.queue.is_empty() {
        r.robot.poll_into(now_us, &mut r.queue);
    }
    let Some(action) = r.queue.pop_front() else {
        return 0;
    };
    let mut port = 0;
    let (kind, class, sub, query_id, timeout_ms, key, payload) = match action {
        Action::Subscribe { class, sub, key } => {
            (RLMESH_DEVICE_SUBSCRIBE, class, sub, 0, 0, key, None)
        }
        Action::Unsubscribe { sub } => {
            (RLMESH_DEVICE_UNSUBSCRIBE, 0, sub, 0, 0, String::new(), None)
        }
        Action::Token { class, key } => (RLMESH_DEVICE_TOKEN, class, 0, 0, 0, key, None),
        Action::Query {
            class,
            id,
            timeout_ms,
            key,
            payload,
        } => {
            r.robot.query_sent(id, now_us);
            (RLMESH_DEVICE_QUERY, class, 0, id, timeout_ms, key, payload)
        }
        Action::Publish {
            class,
            key,
            payload,
        } => (RLMESH_DEVICE_PUBLISH, class, 0, 0, 0, key, Some(payload)),
        Action::Reset => (RLMESH_DEVICE_RESET, 0, 0, 0, 0, String::new(), None),
        Action::Reconnect => (RLMESH_DEVICE_RECONNECT, 0, 0, 0, 0, String::new(), None),
        Action::DatagramOpen { port: udp } => {
            port = udp;
            (RLMESH_DEVICE_DATAGRAM_OPEN, 0, 0, 0, 0, String::new(), None)
        }
        Action::Datagram { lane, payload } => {
            (RLMESH_DEVICE_DATAGRAM, 0, 0, 0, 0, lane, Some(payload))
        }
        Action::DatagramClose => (
            RLMESH_DEVICE_DATAGRAM_CLOSE,
            0,
            0,
            0,
            0,
            String::new(),
            None,
        ),
    };
    r.key.clear();
    if r.key.try_reserve(key.len() + 1).is_ok() {
        r.key.extend_from_slice(key.as_bytes());
    } else {
        r.key = key.into_bytes();
    }
    r.key.push(0);
    let has_payload = payload.is_some();
    r.payload = payload.unwrap_or_default();
    // SAFETY: checked non-null; valid for a write per the contract.
    unsafe {
        out.write(RlmeshDeviceAction {
            kind,
            class,
            sub,
            has_payload: u8::from(has_payload),
            query_id,
            timeout_ms,
            key: r.key.as_ptr().cast(),
            payload: r.payload.as_ptr(),
            payload_len: r.payload.len(),
            port,
        });
    }
    1
}

/// A datagram from the host on the socket `RLMESH_DEVICE_DATAGRAM_OPEN` opened (at most 1472
/// bytes: anything longer is dropped unread).
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`; `data` valid for
/// `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_datagram(
    robot: *mut DeviceRobot,
    data: *const u8,
    len: usize,
    now_us: u64,
) -> c_int {
    // SAFETY: per the contract.
    let (Some(r), Some(data)) = (unsafe { robot_mut(robot) }, unsafe { bytes(data, len) }) else {
        return RLMESH_DEVICE_ERR_ARG;
    };
    r.robot.datagram(data, now_us);
    RLMESH_DEVICE_OK
}

/// Whether `data` is a chunk datagram, and its route and statistics sequence, into `*route`
/// and `*seq`: 1, or 0 for anything else.
///
/// # Safety
/// `data` valid for `len` bytes; `route` and `seq` null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_datagram_lane(
    data: *const u8,
    len: usize,
    route: *mut u16,
    seq: *mut u32,
) -> c_int {
    // SAFETY: per the contract.
    let Some(data) = (unsafe { bytes(data, len) }) else {
        return 0;
    };
    let Ok((header, _)) = rlmesh_protocol::datagram::Header::parse(data) else {
        return 0;
    };
    if header.kind != rlmesh_protocol::datagram::Kind::Chunk {
        return 0;
    }
    // SAFETY: null or valid for a write, per the contract.
    unsafe {
        if let Some(route) = route.as_mut() {
            *route = header.route;
        }
        if let Some(seq) = seq.as_mut() {
            *seq = header.seq;
        }
    }
    1
}

/// A datagram it asked to send failed (the socket refused it or would not open; not one that
/// would only have blocked): the robot opens the socket again, at most once a second.
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_datagram_failed(
    robot: *mut DeviceRobot,
    now_us: u64,
) -> c_int {
    // SAFETY: per the contract.
    let Some(r) = (unsafe { robot_mut(robot) }) else {
        return RLMESH_DEVICE_ERR_ARG;
    };
    r.robot.datagram_failed(now_us);
    RLMESH_DEVICE_OK
}

/// Whether the robot takes the host's datagram path when offered (`on` nonzero, the default)
/// or keeps every part on the session's links (0), from its next attach.
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_use_datagram(
    robot: *mut DeviceRobot,
    on: c_int,
) -> c_int {
    // SAFETY: per the contract.
    let Some(r) = (unsafe { robot_mut(robot) }) else {
        return RLMESH_DEVICE_ERR_ARG;
    };
    r.robot.use_datagram(on != 0);
    RLMESH_DEVICE_OK
}

/// `rlmesh_device_datagram_stats_t`: the robot's end of the host's datagram path this attach.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RlmeshDeviceDatagramStats {
    /// The path carries realtime parts now.
    pub active: u8,
    /// They are on the session's links now, though the host offered it.
    pub fell_back: u8,
    /// Times they went back to the session's links, over every attach.
    pub fallbacks: u32,
    /// Datagrams sent (samples and probes).
    pub sent: u64,
    /// Chunk datagrams received that opened.
    pub received: u64,
    /// Gaps in the host's statistics sequence, and datagrams that arrived after a later one.
    pub lost: u64,
    /// Arrived after a later one.
    pub reordered: u64,
    /// Received but unreadable, or failed to open.
    pub unopened: u64,
    /// Times they came back to the path in the same attach, over every attach.
    pub returns: u32,
    /// Milliseconds running with them on the path, and on the session's links, over every
    /// attach.
    pub datagram_ms: u64,
    pub session_ms: u64,
}

/// The robot's end of the datagram path this attach, into `*out`:
/// `RLMESH_DEVICE_ERR_NOT_READY` when the host offered none (or the robot does not take it).
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`; `out` null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_datagram_stats(
    robot: *const DeviceRobot,
    out: *mut RlmeshDeviceDatagramStats,
) -> c_int {
    // SAFETY: per the contract.
    let Some(r) = (unsafe { robot.as_ref() }) else {
        return RLMESH_DEVICE_ERR_ARG;
    };
    if out.is_null() {
        return RLMESH_DEVICE_ERR_ARG;
    }
    let Some(s) = r.robot.datagram_stats() else {
        return RLMESH_DEVICE_ERR_NOT_READY;
    };
    let time = r.robot.path_time();
    // SAFETY: checked non-null; valid for a write per the contract.
    unsafe {
        out.write(RlmeshDeviceDatagramStats {
            active: u8::from(s.active),
            fell_back: u8::from(!s.active),
            fallbacks: time.fallbacks,
            sent: s.sent,
            received: s.received,
            lost: s.lost,
            reordered: s.reordered,
            unopened: s.unopened,
            returns: time.returns,
            datagram_ms: time.datagram_us / 1000,
            session_ms: time.session_us / 1000,
        });
    }
    RLMESH_DEVICE_OK
}

unsafe fn bytes<'a>(data: *const u8, len: usize) -> Option<&'a [u8]> {
    if data.is_null() {
        return (len == 0).then_some(&[]);
    }
    // SAFETY: per the contract.
    Some(unsafe { core::slice::from_raw_parts(data, len) })
}

/// One reply to query `query_id`.
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`; `data` valid for
/// `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_reply(
    robot: *mut DeviceRobot,
    query_id: u32,
    data: *const u8,
    len: usize,
    now_us: u64,
) -> c_int {
    // SAFETY: per the contract.
    let (Some(r), Some(data)) = (unsafe { robot_mut(robot) }, unsafe { bytes(data, len) }) else {
        return RLMESH_DEVICE_ERR_ARG;
    };
    r.robot.reply(query_id, data, now_us, &mut r.rng);
    RLMESH_DEVICE_OK
}

/// Query `query_id` is over: every reply has arrived, or it timed out.
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_query_done(
    robot: *mut DeviceRobot,
    query_id: u32,
    now_us: u64,
) -> c_int {
    // SAFETY: per the contract.
    let Some(r) = (unsafe { robot_mut(robot) }) else {
        return RLMESH_DEVICE_ERR_ARG;
    };
    r.robot.query_done(query_id, now_us);
    RLMESH_DEVICE_OK
}

/// A sample on subscription `sub`, received on key `key` (`key_len` bytes, UTF-8: an e-stop
/// signal names its sender in it).
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`; `key` valid for
/// `key_len` bytes and `data` for `len`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_sample(
    robot: *mut DeviceRobot,
    sub: u8,
    key: *const c_char,
    key_len: usize,
    data: *const u8,
    len: usize,
    now_us: u64,
) -> c_int {
    // SAFETY: per the contract.
    let (Some(r), Some(key), Some(data)) = (
        unsafe { robot_mut(robot) },
        unsafe { bytes(key.cast(), key_len) },
        unsafe { bytes(data, len) },
    ) else {
        return RLMESH_DEVICE_ERR_ARG;
    };
    let Ok(key) = core::str::from_utf8(key) else {
        return RLMESH_DEVICE_ERR_ARG;
    };
    if data.len() > MAX_RECEIVED {
        r.robot.drop_received(sub, Dropped::TooLarge);
        return RLMESH_DEVICE_OK;
    }
    let mut copy = Vec::new();
    if copy.try_reserve_exact(data.len()).is_err() {
        r.robot.drop_received(sub, Dropped::NoMemory);
        return RLMESH_DEVICE_OK;
    }
    copy.extend_from_slice(data);
    r.robot.sample(sub, key, &mut copy, now_us);
    RLMESH_DEVICE_OK
}

/// Microseconds from `now_us` until the robot next has something to do without new input
/// (`Robot::next_due`): 0 when that is now, `UINT64_MAX` when nothing is scheduled.
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_next_due(
    robot: *const DeviceRobot,
    now_us: u64,
) -> u64 {
    // SAFETY: per the contract.
    let Some(r) = (unsafe { robot.as_ref() }) else {
        return 0;
    };
    if !r.queue.is_empty() {
        return 0;
    }
    r.robot
        .next_due()
        .map_or(u64::MAX, |due| due.saturating_sub(now_us))
}

/// Whether the transport should still check signed views for this robot (1) or drop them
/// unchecked (0): not once its link has taken a sealed view.
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_wants_signed_views(
    robot: *const DeviceRobot,
) -> c_int {
    // SAFETY: per the contract.
    unsafe { robot.as_ref() }.map_or(1, |r| c_int::from(r.robot.wants_signed_views()))
}

/// Sealed views taken, signed views taken, and views refused, over every attach; any out-
/// pointer may be null.
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`; each pointer null or
/// valid for a write.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_view_counts(
    robot: *const DeviceRobot,
    sealed: *mut u64,
    signed: *mut u64,
    refused: *mut u64,
) -> c_int {
    // SAFETY: per the contract.
    let Some(r) = (unsafe { robot.as_ref() }) else {
        return RLMESH_DEVICE_ERR_ARG;
    };
    let (s, g, f) = r.robot.view_counts();
    for (out, value) in [(sealed, s), (signed, g), (refused, f)] {
        if !out.is_null() {
            // SAFETY: per the contract.
            unsafe { out.write(value) };
        }
    }
    RLMESH_DEVICE_OK
}

/// `rlmesh_device_checker_t`: a verifier of a robot's signed broadcasts.
#[derive(Debug)]
pub struct DeviceChecker(SignedChecker);

/// `rlmesh_device_checked_t`: a signed broadcast a checker verified.
#[derive(Debug)]
pub struct DeviceChecked(Checked);

/// The verifier for the robot's current link, once per link (the caller frees it with
/// `_checker_free`); null when there is no new one.
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_take_checker(
    robot: *mut DeviceRobot,
) -> *mut DeviceChecker {
    // SAFETY: per the contract.
    let Some(r) = (unsafe { robot_mut(robot) }) else {
        return core::ptr::null_mut();
    };
    match r.robot.take_checker() {
        Some(checker) => Box::into_raw(Box::new(DeviceChecker(checker))),
        None => core::ptr::null_mut(),
    }
}

/// Frees a checker; null is a no-op.
///
/// # Safety
/// `checker` is null or from `rlmesh_device_robot_take_checker`, and not used
/// after.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_checker_free(checker: *mut DeviceChecker) {
    if !checker.is_null() {
        // SAFETY: from `Box::into_raw`, per the contract.
        drop(unsafe { Box::from_raw(checker) });
    }
}

/// Verifies a signed broadcast received on `key`: the verified message, for
/// `_robot_sample_checked`, or null when it isn't the host's.
///
/// # Safety
/// `checker` is null or from `rlmesh_device_robot_take_checker`; `key` valid
/// for `key_len` bytes and `data` for `len`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_checker_check(
    checker: *mut DeviceChecker,
    key: *const c_char,
    key_len: usize,
    data: *const u8,
    len: usize,
) -> *mut DeviceChecked {
    // SAFETY: per the contract.
    let (Some(c), Some(key), Some(data)) = (
        unsafe { checker.as_mut() },
        unsafe { bytes(key.cast(), key_len) },
        unsafe { bytes(data, len) },
    ) else {
        return core::ptr::null_mut();
    };
    let Ok(key) = core::str::from_utf8(key) else {
        return core::ptr::null_mut();
    };
    let mut copy = Vec::new();
    if data.len() > MAX_RECEIVED
        || !crate::heap::room()
        || copy.try_reserve_exact(data.len()).is_err()
    {
        return core::ptr::null_mut();
    }
    copy.extend_from_slice(data);
    match c.0.check(key, copy) {
        Ok(checked) => Box::into_raw(Box::new(DeviceChecked(checked))),
        Err(_) => core::ptr::null_mut(),
    }
}

/// Frees a verified message nobody will take; null is a no-op.
///
/// # Safety
/// `checked` is null or from `rlmesh_device_checker_check`, and not used
/// after.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_checked_free(checked: *mut DeviceChecked) {
    if !checked.is_null() {
        // SAFETY: from `Box::into_raw`, per the contract.
        drop(unsafe { Box::from_raw(checked) });
    }
}

/// A sample on subscription `sub` that a checker verified, consumed here.
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`; `checked` null or from
/// `rlmesh_device_checker_check`, and not used after.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_sample_checked(
    robot: *mut DeviceRobot,
    sub: u8,
    checked: *mut DeviceChecked,
    now_us: u64,
) -> c_int {
    if checked.is_null() {
        return RLMESH_DEVICE_ERR_ARG;
    }
    // SAFETY: from `Box::into_raw`, per the contract.
    let checked = unsafe { Box::from_raw(checked) };
    // SAFETY: per the contract.
    let Some(r) = (unsafe { robot_mut(robot) }) else {
        return RLMESH_DEVICE_ERR_ARG;
    };
    r.robot.sample_checked(sub, &checked.0, now_us);
    RLMESH_DEVICE_OK
}

/// Latches this robot's e-stop for its own stop (an e-stop pin, `ESTOP_LOCAL`, `reason` NUL-
/// terminated or null): every part stops at once, with or without a host, and the host is
/// told.
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`; `reason` null or
/// NUL-terminated.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_estop(
    robot: *mut DeviceRobot,
    reason: *const c_char,
    now_us: u64,
) -> c_int {
    // SAFETY: per the contract.
    let Some(r) = (unsafe { robot_mut(robot) }) else {
        return RLMESH_DEVICE_ERR_ARG;
    };
    // SAFETY: per the contract.
    let reason = unsafe { text(reason) }.unwrap_or("e-stop pin");
    r.robot.estop(reason, now_us);
    RLMESH_DEVICE_OK
}

/// Clears the e-stop latch, whoever set it: the only way to.
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_clear_estop(robot: *mut DeviceRobot) -> c_int {
    // SAFETY: per the contract.
    let Some(r) = (unsafe { robot_mut(robot) }) else {
        return RLMESH_DEVICE_ERR_ARG;
    };
    r.robot.clear_estop();
    RLMESH_DEVICE_OK
}

fn part_u8(part: Option<usize>) -> u8 {
    part.and_then(|p| u8::try_from(p).ok())
        .unwrap_or(RLMESH_DEVICE_NO_PART)
}

/// Leaves the session because the sketch asked to: the caller closes the transport first. A
/// part the robot drove answers `rlmesh_device_robot_tick` with its safe behaviour from now
/// on, and `rlmesh_device_robot_next` would join again.
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_leave(robot: *mut DeviceRobot) -> c_int {
    // SAFETY: per the contract.
    let Some(r) = (unsafe { robot_mut(robot) }) else {
        return RLMESH_DEVICE_ERR_ARG;
    };
    r.robot.leave();
    r.queue.clear();
    RLMESH_DEVICE_OK
}

/// Makes `robot` take over from `before`, the robot it replaces on the same motors: a part
/// `before` drove runs its safe behaviour first, and a latched e-stop stays latched. Call it
/// after `rlmesh_device_robot_leave(before)` and before `robot`'s first
/// `rlmesh_device_robot_next`; `before` stays the caller's to free.
///
/// # Safety
/// `robot` and `before` are null or from `rlmesh_device_robot_new`, and not the same robot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_follow(
    robot: *mut DeviceRobot,
    before: *const DeviceRobot,
) -> c_int {
    if core::ptr::eq(robot, before) {
        return RLMESH_DEVICE_ERR_ARG;
    }
    // SAFETY: per the contract, and two robots.
    let (Some(r), Some(before)) = (unsafe { robot_mut(robot) }, unsafe { before.as_ref() }) else {
        return RLMESH_DEVICE_ERR_ARG;
    };
    r.robot.follow(&before.robot);
    RLMESH_DEVICE_OK
}

/// One control tick of part `part`'s command group: 1 with `*out` written (valid until the
/// next call on `robot`) when there is something to do (an action, a safe behaviour to run,
/// or a handover), 0 when there is nothing. `RLMESH_DEVICE_ERR_NOT_READY` is for a part that
/// takes no commands, or one nothing has driven yet while the robot isn't running: a latched
/// e-stop, and a part that was driven, always get their safe behaviour (`Robot::tick`).
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`; `out` null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_tick(
    robot: *mut DeviceRobot,
    part: u8,
    now_us: u64,
    out: *mut RlmeshDeviceTick,
) -> c_int {
    // SAFETY: per the contract.
    let Some(r) = (unsafe { robot_mut(robot) }) else {
        return RLMESH_DEVICE_ERR_ARG;
    };
    if out.is_null() {
        return RLMESH_DEVICE_ERR_ARG;
    }
    let Some(tick) = r.robot.tick(usize::from(part), now_us) else {
        return RLMESH_DEVICE_ERR_NOT_READY;
    };
    let edge = &tick.tick;
    if edge.action.is_none() && edge.safe_behavior.is_none() && edge.handover.is_none() {
        return 0;
    }
    r.value.clear();
    if let Some(action) = &edge.action {
        r.value.extend_from_slice(&action.value);
    }
    r.safe.clear();
    if let Some(safe) = &edge.safe_behavior {
        r.safe.extend_from_slice(safe.as_bytes());
        r.safe.push(0);
    }
    let member = |channel| r.robot.part_of(channel);
    let (handover_from, handover_to) = edge
        .handover
        .as_ref()
        .map_or((RLMESH_DEVICE_NO_PART, RLMESH_DEVICE_NO_PART), |h| {
            (part_u8(member(h.from)), part_u8(member(h.to)))
        });
    let mode = match edge.mode {
        EdgeMode::Idle => 0,
        EdgeMode::Driving => 1,
        EdgeMode::Hold => 2,
        EdgeMode::Safe => 3,
        EdgeMode::Estop => 4,
    };
    // SAFETY: checked non-null; valid for a write per the contract.
    unsafe {
        out.write(RlmeshDeviceTick {
            mode,
            part: part_u8(tick.part),
            has_action: u8::from(edge.action.is_some()),
            handover: u8::from(edge.handover.is_some()),
            handover_from,
            handover_to,
            value: r.value.as_ptr(),
            value_len: r.value.len(),
            safe: if r.safe.is_empty() {
                core::ptr::null()
            } else {
                r.safe.as_ptr().cast()
            },
        });
    }
    1
}

/// The robot finished the handover of `part`'s group (it switched its control mode and
/// neutralised the old member's target): the group may dispatch again.
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_handover_done(
    robot: *mut DeviceRobot,
    part: u8,
) -> c_int {
    // SAFETY: per the contract.
    let Some(r) = (unsafe { robot_mut(robot) }) else {
        return RLMESH_DEVICE_ERR_ARG;
    };
    r.robot.handover_done(usize::from(part));
    RLMESH_DEVICE_OK
}

/// Publishes a sample of part `part`: `value` in its packed layout, with or without the padding
/// after its last field, captured at `capture_us` (this board's clock).
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`; `value` valid for
/// `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_publish(
    robot: *mut DeviceRobot,
    part: u8,
    capture_us: u64,
    value: *const u8,
    len: usize,
    now_us: u64,
) -> c_int {
    // SAFETY: per the contract.
    let (Some(r), Some(value)) = (unsafe { robot_mut(robot) }, unsafe { bytes(value, len) }) else {
        return RLMESH_DEVICE_ERR_ARG;
    };
    match r
        .robot
        .publish(usize::from(part), capture_us, value, now_us)
    {
        Ok(()) => RLMESH_DEVICE_OK,
        Err(PublishError::UnknownPart) => RLMESH_DEVICE_ERR_ARG,
        Err(PublishError::NotReady) => RLMESH_DEVICE_ERR_NOT_READY,
        Err(PublishError::Invalid) => RLMESH_DEVICE_ERR_INVALID,
        Err(PublishError::NoMemory) => RLMESH_DEVICE_ERR_NO_MEMORY,
    }
}

fn status_code(status: CtlStatus) -> u8 {
    match status {
        CtlStatus::InvalidRequest => 2,
        CtlStatus::NotAttached => 3,
        CtlStatus::Forbidden => 4,
        CtlStatus::InvalidTransition => 5,
        CtlStatus::EstopLatched => 6,
        CtlStatus::StaleEpoch => 7,
        CtlStatus::StaleToken => 8,
        CtlStatus::LeaseBusy => 9,
        CtlStatus::UnknownPath => 10,
        CtlStatus::Unsupported => 11,
        CtlStatus::Incompatible => 12,
        CtlStatus::GroupBusy => 13,
        CtlStatus::NotBound => 14,
        CtlStatus::NotReady => 15,
        CtlStatus::Unauthenticated => 16,
        CtlStatus::NotAuthorized => 17,
        CtlStatus::Expired => 18,
        CtlStatus::NotPresent => 19,
        CtlStatus::Busy => 20,
    }
}

const _: () = assert!(Rejection::ALL.len() == 17);
const _: () = assert!(Dropped::ALL.len() == 6);

fn refusal_code(reason: Rejection) -> u8 {
    u8::try_from(reason.index() + 1).unwrap_or(0)
}

fn refusal(code: u8) -> Option<Rejection> {
    Rejection::ALL
        .get(usize::from(code.checked_sub(1)?))
        .copied()
}

/// The name of a refusal's code (1 to `RLMESH_DEVICE_REFUSALS`), static and NUL-terminated,
/// or null for any other.
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_device_refusal_name(code: u8) -> *const c_char {
    let Some(reason) = refusal(code) else {
        return core::ptr::null();
    };
    let name = match reason {
        Rejection::Malformed => c"malformed",
        Rejection::WrongChannel => c"wrong_channel",
        Rejection::Estop => c"estop",
        Rejection::StaleEpoch => c"stale_epoch",
        Rejection::NoLease => c"no_lease",
        Rejection::StaleToken => c"stale_token",
        Rejection::WrongSource => c"wrong_source",
        Rejection::WrongBinding => c"wrong_binding",
        Rejection::LeaseExpired => c"lease_expired",
        Rejection::StaleSeq => c"stale_seq",
        Rejection::Expired => c"expired",
        Rejection::TooOld => c"too_old",
        Rejection::Empty => c"empty",
        Rejection::InvalidValue => c"invalid_value",
        Rejection::NoClockMapping => c"no_clock_mapping",
        Rejection::ClockUncertain => c"clock_uncertain",
        Rejection::Unauthenticated => c"unauthenticated",
    };
    name.as_ptr()
}

/// The name of a drop reason's code (1 to `RLMESH_DEVICE_DROPPED`), static and NUL-
/// terminated, or null for any other.
#[unsafe(no_mangle)]
pub extern "C" fn rlmesh_device_dropped_name(code: u8) -> *const c_char {
    let Some(why) = dropped(code) else {
        return core::ptr::null();
    };
    let name = match why {
        Dropped::Unopened => c"unopened",
        Dropped::Replayed => c"replayed",
        Dropped::Malformed => c"malformed",
        Dropped::TooLarge => c"too_large",
        Dropped::NoMemory => c"no_memory",
        Dropped::Stale => c"stale",
    };
    name.as_ptr()
}

fn dropped(code: u8) -> Option<Dropped> {
    Dropped::ALL.get(usize::from(code.checked_sub(1)?)).copied()
}

/// What the robot received and dropped for drop reason `code`, over every attach: `what` 0
/// for its views, 1 for replies, 2 for chunks that did not open, 3 for anything else; 0 for
/// any other `what` or code.
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_dropped(
    robot: *const DeviceRobot,
    what: u8,
    code: u8,
) -> u64 {
    // SAFETY: per the contract.
    let Some(r) = (unsafe { robot.as_ref() }) else {
        return 0;
    };
    let what = match what {
        0 => Received::View,
        1 => Received::Reply,
        2 => Received::Chunk,
        3 => Received::Other,
        _ => return 0,
    };
    dropped(code).map_or(0, |why| r.robot.dropped(what, why))
}

/// Chunks refused this attach for the refusal `code`; 0 for any other code.
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_refusals(robot: *const DeviceRobot, code: u8) -> u64 {
    // SAFETY: per the contract.
    let Some(r) = (unsafe { robot.as_ref() }) else {
        return 0;
    };
    refusal(code).map_or(0, |reason| r.robot.refusals(reason))
}

/// Chunks refused for the refusal `code` over every attach, this one included; `code` 0
/// counts every reason, and any other code past them 0.
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_refusals_total(
    robot: *const DeviceRobot,
    code: u8,
) -> u64 {
    // SAFETY: per the contract.
    let Some(r) = (unsafe { robot.as_ref() }) else {
        return 0;
    };
    if code == 0 {
        return r.robot.chunks_refused_total();
    }
    refusal(code).map_or(0, |reason| r.robot.refusals_total(reason))
}

/// Attaches the host accepted, in any session: one more each time the robot joined again.
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_attaches(robot: *const DeviceRobot) -> u32 {
    // SAFETY: per the contract.
    unsafe { robot.as_ref() }.map_or(0, |r| r.robot.attaches())
}

/// Heartbeats and samples the robot skipped sending for want of memory.
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_unsent(robot: *const DeviceRobot) -> u64 {
    // SAFETY: per the contract.
    unsafe { robot.as_ref() }.map_or(0, |r| r.robot.unsent())
}

/// One part's streams as they are published (`rlmesh_device_publishing_t`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RlmeshDevicePublishing {
    pub state_offered: u64,
    pub state_sent: u64,
    pub applied_offered: u64,
    pub applied_sent: u64,
    pub state_hz: f32,
    pub applied_hz: f32,
}

/// Part `part`'s streams as they are published, into `*out`: `RLMESH_DEVICE_ERR_ARG` for a
/// part the map doesn't have.
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`; `out` null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_publishing(
    robot: *const DeviceRobot,
    part: u8,
    out: *mut RlmeshDevicePublishing,
) -> c_int {
    // SAFETY: per the contract.
    let Some(r) = (unsafe { robot.as_ref() }) else {
        return RLMESH_DEVICE_ERR_ARG;
    };
    if out.is_null() {
        return RLMESH_DEVICE_ERR_ARG;
    }
    let Some(p) = r.robot.publishing(usize::from(part)) else {
        return RLMESH_DEVICE_ERR_ARG;
    };
    #[allow(clippy::cast_possible_truncation)]
    let hz = |rate: Option<f64>| rate.map_or(0.0, |hz| hz as f32);
    // SAFETY: checked non-null; valid for a write per the contract.
    unsafe {
        out.write(RlmeshDevicePublishing {
            state_offered: p.state.offered,
            state_sent: p.state.sent,
            applied_offered: p.applied.offered,
            applied_sent: p.applied.sent,
            state_hz: hz(p.state_hz),
            applied_hz: hz(p.applied_hz),
        });
    }
    RLMESH_DEVICE_OK
}

/// How part `part`'s chunks arrived this attach, into `*out`.
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`; `out` null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_chunk_timing(
    robot: *const DeviceRobot,
    part: u8,
    out: *mut RlmeshDeviceChunkTiming,
) -> c_int {
    // SAFETY: per the contract.
    let Some(r) = (unsafe { robot.as_ref() }) else {
        return RLMESH_DEVICE_ERR_ARG;
    };
    if out.is_null() {
        return RLMESH_DEVICE_ERR_ARG;
    }
    let Some(t) = r.robot.chunk_timing(usize::from(part)) else {
        return RLMESH_DEVICE_ERR_NOT_READY;
    };
    // SAFETY: checked non-null; valid for a write per the contract.
    unsafe {
        out.write(RlmeshDeviceChunkTiming {
            received: t.received,
            accepted: t.accepted,
            lost: t.lost,
            late_ms: t.late_ms,
            late_max_us: t.late_max_us,
            gap_max_us: t.gap_max_us,
        });
    }
    RLMESH_DEVICE_OK
}

/// Where the robot is.
///
/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`; `out` null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_status(
    robot: *const DeviceRobot,
    out: *mut RlmeshDeviceRobotStatus,
) -> c_int {
    // SAFETY: per the contract.
    let Some(r) = (unsafe { robot.as_ref() }) else {
        return RLMESH_DEVICE_ERR_ARG;
    };
    if out.is_null() {
        return RLMESH_DEVICE_ERR_ARG;
    }
    let robot = &r.robot;
    let phase = match robot.phase() {
        Phase::Host => 0,
        Phase::Handshake => 1,
        Phase::Attach => 2,
        Phase::Declare => 3,
        Phase::Running => 4,
        Phase::Retry => 5,
    };
    let (fault, refused_status) = match robot.fault() {
        None => (0, 0),
        Some(Fault::NoReply) => (1, 0),
        Some(Fault::Handshake) => (2, 0),
        Some(Fault::Refused(status, _)) => (3, status_code(*status)),
        Some(Fault::HostLost) => (4, 0),
        Some(Fault::Internal) => (5, 0),
    };
    let (mode, epoch) = robot.view().map_or((0, 0), |s| {
        let mode = match s.mode {
            Mode::Disarmed => 1,
            Mode::Armed => 2,
            Mode::Active => 3,
            Mode::Safe => 4,
            Mode::Estop => 5,
        };
        (mode, s.epoch.0)
    });
    // SAFETY: checked non-null; valid for a write per the contract.
    unsafe {
        out.write(RlmeshDeviceRobotStatus {
            phase,
            fault,
            refused_status,
            mode,
            generation: robot.generation(),
            epoch,
            echoes: robot.echoes(),
            chunks_accepted: robot.chunks_accepted(),
            estop: match robot.estop_reason().map(|r| r.code) {
                None => 0,
                Some(ReasonCode::EstopSignal) => 2,
                Some(_) => 1,
            },
            last_refusal: robot.last_refusal().map_or(0, refusal_code),
            chunks_refused: robot.chunks_refused(),
        });
    }
    RLMESH_DEVICE_OK
}

#[cfg(test)]
mod tests;
