use core::sync::atomic::{AtomicU64, Ordering};

use rlmesh_protocol::auth::address::base32;

use super::*;

static DRAWN: AtomicU64 = AtomicU64::new(0);

#[test]
fn a_refused_status_is_the_number_the_host_sends() {
    use rlmesh_protocol::wire::codec::encode_view_reply;
    use rlmesh_protocol::wire::{CtlError, ViewReply};
    for status in [
        CtlStatus::InvalidRequest,
        CtlStatus::NotAttached,
        CtlStatus::Forbidden,
        CtlStatus::InvalidTransition,
        CtlStatus::EstopLatched,
        CtlStatus::StaleEpoch,
        CtlStatus::StaleToken,
        CtlStatus::LeaseBusy,
        CtlStatus::UnknownPath,
        CtlStatus::Unsupported,
        CtlStatus::Incompatible,
        CtlStatus::GroupBusy,
        CtlStatus::NotBound,
        CtlStatus::NotReady,
        CtlStatus::Unauthenticated,
        CtlStatus::NotAuthorized,
        CtlStatus::Expired,
        CtlStatus::NotPresent,
        CtlStatus::Busy,
    ] {
        let wire = encode_view_reply(&ViewReply {
            result: Err(CtlError::new(status, "")),
            view: None,
            leases: Vec::new(),
            request_id: 0,
            keys: Vec::new(),
        });
        assert_eq!(wire[..2], [0x08, status_code(status)], "{status:?}");
    }
}

unsafe extern "C" fn random(buf: *mut u8, len: usize) -> c_int {
    for i in 0..len {
        let n = DRAWN
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15);
        unsafe { buf.add(i).write((n >> 56) as u8) };
    }
    0
}

const MAP: &CStr = c"{\"eyes\": {\"kind\": \"joints\", \"names\": [\"pan\", \"tilt\"], \"fields\": [\"pos\"], \"hz\": 50, \"command\": \"position\", \"safe\": \"hold\"}}";

fn address(tail: &str) -> Vec<u8> {
    let mut text = alloc::format!(
        "10.0.0.2:7447#{}.{}{tail}",
        base32(&[1; 32]),
        base32(&[2; 32])
    )
    .into_bytes();
    text.push(0);
    text
}

fn config(address: &[u8], name: Option<&CStr>, map: &CStr) -> RlmeshDeviceRobotConfig {
    RlmeshDeviceRobotConfig {
        address: address.as_ptr().cast(),
        name: name.map_or(core::ptr::null(), CStr::as_ptr),
        robot_json: map.as_ptr(),
        heartbeat_ms: 50,
        random: Some(random),
    }
}

fn empty_action() -> RlmeshDeviceAction {
    RlmeshDeviceAction {
        kind: 0,
        class: 0,
        sub: 0,
        has_payload: 0,
        query_id: 0,
        timeout_ms: 0,
        key: core::ptr::null(),
        payload: core::ptr::null(),
        payload_len: 0,
        port: 0,
    }
}

#[test]
fn a_robot_through_the_c_abi_asks_for_its_subscriptions_then_the_host() {
    let addr = address("");
    let mut robot = core::ptr::null_mut();
    let rc = unsafe { rlmesh_device_robot_new(&config(&addr, Some(c"eyes"), MAP), &mut robot) };
    assert_eq!(rc, RLMESH_DEVICE_OK);
    let mut port = 0;
    let host = unsafe { CStr::from_ptr(rlmesh_device_robot_host(robot, &mut port)) };
    assert_eq!((host.to_str().unwrap(), port), ("10.0.0.2", 7447));
    assert_eq!(
        unsafe { rlmesh_device_robot_part(robot, c"eyes".as_ptr()) },
        0
    );
    assert_eq!(
        unsafe { rlmesh_device_robot_part(robot, c"nose".as_ptr()) },
        -1
    );

    let mut kinds = Vec::new();
    let mut keys = Vec::new();
    let mut action = empty_action();
    while unsafe { rlmesh_device_robot_next(robot, 0, &mut action) } == 1 {
        kinds.push((action.kind, action.class, action.sub, action.has_payload));
        let key = unsafe { CStr::from_ptr(action.key) };
        keys.push(String::from(key.to_str().unwrap()));
    }
    assert_eq!(
        kinds,
        [
            (RLMESH_DEVICE_SUBSCRIBE, 0, 0, 0),
            (RLMESH_DEVICE_SUBSCRIBE, 0, 255, 0),
            (RLMESH_DEVICE_SUBSCRIBE, 0, 2, 0),
            (RLMESH_DEVICE_SUBSCRIBE, 0, 3, 0),
            (RLMESH_DEVICE_SUBSCRIBE, 0, 4, 0),
            (RLMESH_DEVICE_TOKEN, 0, 0, 0),
            (RLMESH_DEVICE_QUERY, 0, 0, 0),
        ]
    );
    assert!(keys[0].ends_with("/host/view/eyes"), "{keys:?}");
    assert!(keys[1].ends_with("/p/eyes/view"), "{keys:?}");
    assert!(keys[6].ends_with("/host/state"), "{keys:?}");
    assert!(keys[3].ends_with("/p/eyes/keys"), "{keys:?}");
    assert!(keys[4].ends_with("/estop/*"), "{keys:?}");
    assert_eq!(action.query_id, 1);

    let mut status = RlmeshDeviceRobotStatus::default();
    assert_eq!(
        unsafe { rlmesh_device_robot_status(robot, &mut status) },
        RLMESH_DEVICE_OK
    );
    assert_eq!((status.phase, status.fault, status.mode), (0, 0, 0));
    let rc = unsafe { rlmesh_device_robot_reply(robot, 1, b"plain".as_ptr(), 5, 10) };
    assert_eq!(rc, RLMESH_DEVICE_OK);
    unsafe { rlmesh_device_robot_status(robot, &mut status) };
    assert_eq!((status.phase, status.fault), (0, 0));
    let rc = unsafe { rlmesh_device_robot_query_done(robot, 1, 10) };
    assert_eq!(rc, RLMESH_DEVICE_OK);
    unsafe { rlmesh_device_robot_status(robot, &mut status) };
    assert_eq!((status.phase, status.fault), (5, 1));
    let mut tick = core::mem::MaybeUninit::<RlmeshDeviceTick>::uninit();
    let rc = unsafe { rlmesh_device_robot_tick(robot, 0, 10, tick.as_mut_ptr()) };
    assert_eq!(rc, RLMESH_DEVICE_ERR_NOT_READY);
    let value = [0_u8; 8];
    let rc = unsafe { rlmesh_device_robot_publish(robot, 0, 10, value.as_ptr(), 8, 10) };
    assert_eq!(rc, RLMESH_DEVICE_ERR_NOT_READY);
    let rc = unsafe { rlmesh_device_robot_publish(robot, 9, 10, value.as_ptr(), 8, 10) };
    assert_eq!(rc, RLMESH_DEVICE_ERR_ARG);
    assert_eq!(
        unsafe { rlmesh_device_robot_estop(robot, c"pin".as_ptr(), 20) },
        RLMESH_DEVICE_OK
    );
    unsafe { rlmesh_device_robot_status(robot, &mut status) };
    assert_eq!(status.estop, 1);
    assert_eq!(
        unsafe { rlmesh_device_robot_clear_estop(robot) },
        RLMESH_DEVICE_OK
    );
    unsafe { rlmesh_device_robot_status(robot, &mut status) };
    assert_eq!(status.estop, 0);
    unsafe { rlmesh_device_robot_free(robot) };
}

#[test]
fn every_refusal_has_a_name_and_a_code_past_them_has_none() {
    let name = |code| {
        let name = rlmesh_device_refusal_name(code);
        (!name.is_null()).then(|| unsafe { CStr::from_ptr(name) }.to_str().unwrap())
    };
    assert_eq!(name(0), None);
    assert_eq!(name(1), Some("malformed"));
    assert_eq!(name(6), Some("stale_token"));
    let last = u8::try_from(Rejection::ALL.len()).unwrap();
    assert_eq!(name(last), Some("unauthenticated"));
    assert_eq!(name(last + 1), None);
    for reason in Rejection::ALL {
        assert!(name(refusal_code(reason)).is_some(), "{reason:?}");
    }
    assert_eq!(
        unsafe { rlmesh_device_robot_refusals(core::ptr::null(), 1) },
        0
    );
    assert_eq!(
        unsafe { rlmesh_device_robot_refusals_total(core::ptr::null(), 0) },
        0
    );
    assert_eq!(
        unsafe { rlmesh_device_robot_attaches(core::ptr::null()) },
        0
    );
}

#[test]
fn a_query_is_timed_from_when_it_is_handed_out() {
    let addr = address("");
    let mut robot = core::ptr::null_mut();
    let rc = unsafe { rlmesh_device_robot_new(&config(&addr, Some(c"eyes"), MAP), &mut robot) };
    assert_eq!(rc, RLMESH_DEVICE_OK);
    let mut action = empty_action();
    let sent = 3_000_000;
    assert_eq!(
        unsafe { rlmesh_device_robot_next(robot, 0, &mut action) },
        1
    );
    while action.kind != RLMESH_DEVICE_QUERY {
        assert_eq!(
            unsafe { rlmesh_device_robot_next(robot, sent, &mut action) },
            1
        );
    }
    let timeout = u64::from(crate::robot::QUERY_MS + crate::robot::QUERY_MARGIN_MS) * 1000;
    let mut status = RlmeshDeviceRobotStatus::default();
    unsafe { rlmesh_device_robot_next(robot, sent + timeout - 1, &mut action) };
    unsafe { rlmesh_device_robot_status(robot, &mut status) };
    assert_eq!((status.phase, status.fault), (0, 0), "still waiting");
    unsafe { rlmesh_device_robot_next(robot, sent + timeout, &mut action) };
    unsafe { rlmesh_device_robot_status(robot, &mut status) };
    assert_eq!((status.phase, status.fault), (5, 1), "over");
    unsafe { rlmesh_device_robot_free(robot) };
}

#[test]
fn the_name_can_come_from_the_address() {
    let addr = address("/eyes");
    let mut robot = core::ptr::null_mut();
    let rc = unsafe { rlmesh_device_robot_new(&config(&addr, None, MAP), &mut robot) };
    assert_eq!(rc, RLMESH_DEVICE_OK);
    unsafe { rlmesh_device_robot_free(robot) };
    let addr = address("");
    let rc = unsafe { rlmesh_device_robot_new(&config(&addr, None, MAP), &mut robot) };
    assert_eq!(rc, RLMESH_DEVICE_ERR_ARG, "no name anywhere");
}

#[test]
fn a_robot_config_is_checked() {
    let mut robot = core::ptr::null_mut();
    let addr = address("");
    let rc = unsafe {
        rlmesh_device_robot_new(&config(b"10.0.0.2:7447\0", Some(c"eyes"), MAP), &mut robot)
    };
    assert_eq!(rc, RLMESH_DEVICE_ERR_CONFIG, "no key");
    let rc =
        unsafe { rlmesh_device_robot_new(&config(&addr, Some(c"not/a/name"), MAP), &mut robot) };
    assert_eq!(rc, RLMESH_DEVICE_ERR_CONFIG);
    let rc = unsafe {
        rlmesh_device_robot_new(&config(&addr, Some(c"eyes"), c"[\"eyes\"]"), &mut robot)
    };
    assert_eq!(rc, RLMESH_DEVICE_ERR_CONFIG, "not a map of parts");
    let mut no_beat = config(&addr, Some(c"eyes"), MAP);
    no_beat.heartbeat_ms = 0;
    let rc = unsafe { rlmesh_device_robot_new(&no_beat, &mut robot) };
    assert_eq!(rc, RLMESH_DEVICE_ERR_CONFIG);
    let mut no_rng = config(&addr, Some(c"eyes"), MAP);
    no_rng.random = None;
    let rc = unsafe { rlmesh_device_robot_new(&no_rng, &mut robot) };
    assert_eq!(rc, RLMESH_DEVICE_ERR_ARG);
    assert!(robot.is_null());
    unsafe { rlmesh_device_robot_free(core::ptr::null_mut()) };
}

fn said(say: impl FnOnce(*mut c_char, usize)) -> String {
    let mut out = [1_u8; 200];
    say(out.as_mut_ptr().cast(), out.len());
    let text = CStr::from_bytes_until_nul(&out).expect("a NUL");
    String::from(text.to_str().expect("UTF-8"))
}

#[test]
fn a_refused_config_says_why() {
    let addr = address("");
    let why = |config: &RlmeshDeviceRobotConfig| {
        said(|out, len| unsafe { rlmesh_device_config_error(config, out, len) })
    };
    assert_eq!(why(&config(&addr, Some(c"eyes"), MAP)), "");
    let unkeyed = config(b"10.0.0.2:7447\0", Some(c"eyes"), MAP);
    assert_eq!(
        why(&unkeyed),
        "the address: not host:port[/session]#key[/name]"
    );
    let mut newer = addr.clone();
    newer.truncate(addr.len() - 1);
    newer.extend(b".crl\0");
    assert!(why(&config(&newer, Some(c"eyes"), MAP)).contains("use a newer build"));
    assert!(why(&config(&addr, Some(c"a b"), MAP)).starts_with("the name: "));
    let unsafe_map = c"{\"wheel\": {\"command\": \"velocity\"}}";
    let wheel = why(&config(&addr, Some(c"eyes"), unsafe_map));
    assert_eq!(
        wheel,
        "the robot's map: wheel: a commanded part needs a safe behaviour"
    );
    let cut = &mut [1_u8; 4];
    unsafe { rlmesh_device_config_error(&unkeyed, cut.as_mut_ptr().cast(), cut.len()) };
    assert_eq!(cut, b"the\0");
}

#[test]
fn a_fault_says_what_the_host_said() {
    let addr = address("");
    let mut robot = core::ptr::null_mut();
    let rc = unsafe { rlmesh_device_robot_new(&config(&addr, Some(c"eyes"), MAP), &mut robot) };
    assert_eq!(rc, RLMESH_DEVICE_OK);
    let fault = |robot: *const DeviceRobot| {
        said(|out, len| unsafe { rlmesh_device_robot_fault(robot, out, len) })
    };
    assert_eq!(fault(robot), "");
    let refusal = rlmesh_protocol::wire::version::participant_revision_mismatch("eyes", 3)
        .expect("another revision");
    let device = unsafe { &mut *robot };
    device
        .robot
        .fail(Fault::Refused(CtlStatus::Incompatible, refusal), 1);
    let said = fault(robot);
    assert!(said.starts_with("the host refused: participant eyes speaks session wire revision 3"));
    unsafe { rlmesh_device_robot_free(robot) };
}
