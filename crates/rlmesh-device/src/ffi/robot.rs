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

use crate::address;
use rlmesh_protocol::edge::Rejection;

use crate::robot::{
    Action, Config, Dropped, Fault, MAX_RECEIVED, Phase, PublishError, Received, Robot,
};

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RlmeshDeviceRobotConfig {
    pub address: *const c_char,
    pub name: *const c_char,
    pub robot_json: *const c_char,
    pub heartbeat_ms: u32,
    pub random: Option<Random>,
}

pub const RLMESH_DEVICE_SUBSCRIBE: u8 = 1;
pub const RLMESH_DEVICE_TOKEN: u8 = 2;
pub const RLMESH_DEVICE_QUERY: u8 = 3;
pub const RLMESH_DEVICE_PUBLISH: u8 = 4;
pub const RLMESH_DEVICE_RESET: u8 = 5;
pub const RLMESH_DEVICE_RECONNECT: u8 = 6;
pub const RLMESH_DEVICE_DATAGRAM_OPEN: u8 = 7;
pub const RLMESH_DEVICE_DATAGRAM: u8 = 8;
pub const RLMESH_DEVICE_DATAGRAM_CLOSE: u8 = 9;
pub const RLMESH_DEVICE_UNSUBSCRIBE: u8 = 10;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RlmeshDeviceAction {
    pub kind: u8,
    pub class: u8,
    pub sub: u8,
    pub has_payload: u8,
    pub query_id: u32,
    pub timeout_ms: u32,
    pub key: *const c_char,
    pub payload: *const u8,
    pub payload_len: usize,
    pub port: u16,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RlmeshDeviceRobotStatus {
    pub phase: u8,
    pub fault: u8,
    pub refused_status: u8,
    pub mode: u8,
    pub generation: u32,
    pub epoch: u64,
    pub echoes: u64,
    pub chunks_accepted: u64,
    pub estop: u8,
    pub last_refusal: u8,
    pub chunks_refused: u64,
}

pub const RLMESH_DEVICE_NO_PART: u8 = 0xFF;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RlmeshDeviceTick {
    pub mode: u8,
    pub part: u8,
    pub has_action: u8,
    pub handover: u8,
    pub handover_from: u8,
    pub handover_to: u8,
    pub value: *const u8,
    pub value_len: usize,
    pub safe: *const c_char,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RlmeshDeviceChunkTiming {
    pub received: u64,
    pub accepted: u64,
    pub lost: u32,
    pub late_ms: [u32; LATE_BUCKETS],
    pub late_max_us: u32,
    pub gap_max_us: u32,
}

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

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RlmeshDeviceDatagramStats {
    pub active: u8,
    pub fell_back: u8,
    pub fallbacks: u32,
    pub sent: u64,
    pub received: u64,
    pub lost: u64,
    pub reordered: u64,
    pub unopened: u64,
    pub returns: u32,
    pub datagram_ms: u64,
    pub session_ms: u64,
}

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

/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_attaches(robot: *const DeviceRobot) -> u32 {
    // SAFETY: per the contract.
    unsafe { robot.as_ref() }.map_or(0, |r| r.robot.attaches())
}

/// # Safety
/// `robot` is null or from `rlmesh_device_robot_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rlmesh_device_robot_unsent(robot: *const DeviceRobot) -> u64 {
    // SAFETY: per the contract.
    unsafe { robot.as_ref() }.map_or(0, |r| r.robot.unsent())
}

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
