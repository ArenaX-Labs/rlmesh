//! Runs under Node: `mise run test:javascript:wasm`.
#![cfg(target_arch = "wasm32")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;

use bytes::Bytes;
use js_sys::{Array, Float64Array, Reflect, Uint8Array};
use rlmesh_protocol::spec::normalise;
use rlmesh_protocol::wire::codec;
use rlmesh_protocol::wire::version::SPEC_VERSION;
use rlmesh_protocol::wire::{
    Applied, AuthoritySnapshot, BindingRecord, ChannelId, ClockMapping, ClockMode, Command,
    CtlError, CtlReply, CtlStatus, EdgeMode, Epoch, Fingerprint, HeartbeatEcho, LastStop, Lease,
    LeaseToken, Mode, PartSpec, ParticipantId, PriorityClass, Reason, ReasonCode, Sample,
    SessionId, gateway,
};
use rlmesh_wasm::*;
use wasm_bindgen::JsValue;
use wasm_bindgen_test::*;

const ROBOT: &str = r#"{
    "arm": {"kind": "joints", "count": 7, "fields": ["pos", "vel"], "hz": 1000,
            "command": "position", "safe": "hold", "hold_max_ms": 100,
            "max_age_ms": 50},
    "gripper": {"kind": "gripper", "hz": 100, "command": "position", "safe": "hold"},
    "scene/cam": {"kind": "camera", "width": 640, "height": 480, "hz": 20,
                  "encoding": "jpeg", "quality": 85}
}"#;
const SESSION: &str = "0192f3a4-5b6c-7d8e-9f00-112233445566";
const MS: i64 = 1_000_000;
const T0: f64 = 1_700_000_000_000.0;

fn get(o: &JsValue, k: &str) -> JsValue {
    Reflect::get(o, &JsValue::from_str(k)).unwrap()
}

fn id(s: &str) -> ParticipantId {
    ParticipantId::new(s).unwrap()
}

fn parts() -> Vec<PartSpec> {
    let mut parts = normalise(&id("arm7"), SPEC_VERSION, ROBOT).unwrap();
    for (i, p) in parts.iter_mut().enumerate() {
        p.channel = ChannelId(10 * (i as u32 + 1));
        p.applied_channel = p
            .command
            .as_ref()
            .map(|_| ChannelId(10 * (i as u32 + 1) + 1));
    }
    parts
}

fn mapping(who: &str, offset_ns: i64) -> ClockMapping {
    ClockMapping {
        participant: id(who),
        offset_ns,
        error_ns: 100_000,
        rtt_ns: 200_000,
        sample_ns: 0,
        drift_bound_ppm: 100.0,
    }
}

fn snapshot(revision: u64, leases: Vec<Lease>) -> AuthoritySnapshot {
    AuthoritySnapshot {
        session: SESSION.parse::<SessionId>().unwrap(),
        epoch: Epoch(1),
        revision,
        mode: Mode::Active,
        estop_latched: false,
        roster: Vec::new(),
        leases,
        clocks: vec![mapping("arm7", 0), mapping("web-1", 0)],
        host_ns: (T0 as i64) * MS + revision as i64,
        parts: parts(),
        protocol_minor: 0,
        supports: Vec::new(),
        clock_mode: ClockMode::Wall,
        tick_ns: 0,
        bindings: vec![BindingRecord {
            participant: id("web-1"),
            fingerprint: Fingerprint::from(0xabcd),
            revision: 1,
            table_json: "{}".into(),
            channels: vec![ChannelId(10), ChannelId(20)],
            replan_hz: 0.0,
            contracts: Vec::new(),
            grids: Vec::new(),
        }],
        contract: BTreeMap::new(),
        demands: Vec::new(),
        mode_reason: Reason::default(),
        ended: Vec::new(),
        last_stop: LastStop::default(),
        held: Vec::new(),
        left: Vec::new(),
    }
}

fn lease(channel: u32, holder: &str, token: u64, expires_ns: i64) -> Lease {
    Lease {
        channel: ChannelId(channel),
        holder: id(holder),
        priority: PriorityClass::Operator,
        token: LeaseToken(token),
        ttl_ns: 250 * MS as u64,
        granted_ns: 0,
        expires_ns,
        binding: Fingerprint::from(0xabcd),
        key_id: 0,
    }
}

fn sample_frame(sub: u32, sample: &Sample) -> Vec<u8> {
    gateway::sample(sub, &codec::encode_sample(sample).segments.concat())
}

fn joints(seq: u64, capture_ms: f64, value: f32) -> Sample {
    // pos [7] f32 at 0, vel [7] f32 at 32 (fields are 8-aligned), stride 64.
    let mut payload = vec![0_u8; 64];
    for i in 0..7 {
        payload[4 * i..4 * i + 4].copy_from_slice(&(value + i as f32).to_le_bytes());
        payload[32 + 4 * i..36 + 4 * i].copy_from_slice(&(value + 7.0 + i as f32).to_le_bytes());
    }
    Sample {
        channel: ChannelId(10),
        epoch: Epoch(1),
        seq,
        capture_ns: (capture_ms * 1e6) as i64,
        publish_ns: (capture_ms * 1e6) as i64 + 50_000,
        tick: 0,
        payload: Bytes::from(payload),
        applied: None,
    }
}

fn control_frame(tag: u8, body: &[u8]) -> Vec<u8> {
    gateway::tagged(tag, body)
}

fn text(o: &JsValue, k: &str) -> String {
    get(o, k).as_string().unwrap_or_default()
}

fn list(o: &JsValue, k: &str) -> Vec<JsValue> {
    Array::from(&get(o, k)).iter().collect()
}

#[wasm_bindgen_test]
fn samples_decode_to_what_a_page_reads_and_the_receive_rules_drop_the_rest() {
    let mut s = Streams::new();
    assert!(s.add_stream("arm7/arm").is_err(), "no snapshot yet");
    s.set_state(&codec::encode_state(&snapshot(1, Vec::new())))
        .unwrap();
    s.set_clock(0.0);
    s.add_stream("arm7/arm").unwrap();
    let sample = s
        .decode(sample_frame(0, &joints(2, T0, 0.5)), T0 + 0.25)
        .unwrap();
    assert_eq!(get(&sample, "seq").as_f64(), Some(2.0));
    assert_eq!(get(&sample, "capturedAt").as_f64(), Some(T0));
    assert!((get(&sample, "ageMs").as_f64().unwrap() - 0.25).abs() < 1e-3);
    assert_eq!(text(&sample, "format"), "numbers");
    let values: Float64Array = get(&sample, "data").into();
    assert_eq!((values.length(), values.get_index(3)), (14, 3.5));
    s.set_clock(5.0);
    let shifted = s.decode(sample_frame(0, &joints(3, T0, 0.5)), T0).unwrap();
    assert_eq!(get(&shifted, "capturedAt").as_f64(), Some(T0 - 5.0));

    let mut short = joints(4, T0, 0.0);
    short.payload = Bytes::from_static(&[0; 8]);
    for refused in [
        sample_frame(0, &joints(2, T0, 0.0)),
        sample_frame(0, &short),
        sample_frame(9, &joints(1, T0, 0.0)),
    ] {
        assert!(s.decode(refused, T0).unwrap().is_undefined());
    }
}

#[wasm_bindgen_test]
fn images_and_applied_samples_carry_their_format_and_mode() {
    let mut s = Streams::new();
    s.set_state(&codec::encode_state(&snapshot(1, Vec::new())))
        .unwrap();
    s.add_stream("arm7/scene/cam").unwrap();
    s.add_stream("arm7/arm/_applied").unwrap();
    let mut cam = joints(1, T0, 0.0);
    cam.channel = ChannelId(30);
    cam.payload = Bytes::from(vec![7_u8; 50_000]);
    let image = s.decode(sample_frame(0, &cam), T0).unwrap();
    assert_eq!(text(&image, "format"), "jpeg");
    assert_eq!(get(&image, "width").as_f64(), Some(640.0));
    assert_eq!(Uint8Array::from(get(&image, "data")).length(), 50_000);
    let mut applied = joints(1, T0, 1.0);
    applied.channel = ChannelId(11);
    applied.payload = applied.payload.slice(..32);
    applied.applied = Some(Applied {
        made_safe: None,
        mode: EdgeMode::Hold,
        present: true,
        lease_token: LeaseToken(5),
        chunk_seq: 3,
        action_index: 0,
        reason: ReasonCode::Unspecified,
    });
    let applied = s.decode(sample_frame(1, &applied), T0).unwrap();
    assert_eq!(text(&applied, "mode"), "hold");
}

/// A page compares `session.mode` and a sample's `mode` with these.
#[wasm_bindgen_test]
fn a_page_reads_these_words_for_a_mode() {
    let words = [
        (Mode::Disarmed, "disarmed"),
        (Mode::Armed, "armed"),
        (Mode::Active, "active"),
        (Mode::Safe, "safe"),
        (Mode::Estop, "estop"),
    ];
    for (mode, word) in words {
        let mut c = ControlSession::new();
        c.set_participant("web-1").unwrap();
        let mut state = snapshot(1, Vec::new());
        state.mode = mode;
        let state = control_frame(gateway::STATE, &codec::encode_state(&state));
        assert_eq!(text(&c.on_frame(state, T0).unwrap(), "mode"), word);
    }

    let mut s = Streams::new();
    s.set_state(&codec::encode_state(&snapshot(1, Vec::new())))
        .unwrap();
    s.add_stream("arm7/arm/_applied").unwrap();
    let words = ["idle", "driving", "hold", "safe", "estop"];
    for (seq, (mode, word)) in (1..).zip(EdgeMode::ALL.into_iter().zip(words)) {
        let mut sample = joints(seq, T0, 1.0);
        sample.channel = ChannelId(11);
        sample.payload = sample.payload.slice(..32);
        sample.applied = Some(Applied {
            present: true,
            ..Applied::absent(mode)
        });
        let sample = s.decode(sample_frame(0, &sample), T0).unwrap();
        assert_eq!(text(&sample, "mode"), word);
    }
}

#[wasm_bindgen_test]
fn garbage_is_an_error_never_a_panic() {
    let mut s = Streams::new();
    assert!(s.set_state(&[0xff; 3]).is_err());
    s.set_state(&codec::encode_state(&snapshot(1, Vec::new())))
        .unwrap();
    s.add_stream("arm7/arm").unwrap();
    for bytes in [
        vec![],
        vec![0xff; 3],
        vec![gateway::SAMPLE, 0, 0, 0, 0, 0, 0xff, 0xff],
    ] {
        assert!(s.decode(bytes, T0).is_err());
    }
    let mut c = ControlSession::new();
    for bytes in [vec![], vec![gateway::STATE, 0xff, 0xff], vec![0x7f, 1, 2]] {
        assert!(c.on_frame(bytes, T0).is_err());
    }
    assert!(c.set_participant("not an id").is_err());
    assert!(c.request_lease("arm7/arm", T0).is_err(), "not connected");
}

/// A session attached as `web-1`, its clock 2 ms behind the host's.
fn attached() -> ControlSession {
    let mut c = ControlSession::new();
    assert!(c.heartbeat(T0).is_err(), "no heartbeat before the hello");
    c.set_participant("web-1").unwrap();
    let state = codec::encode_state(&snapshot(1, Vec::new()));
    let event = c
        .on_frame(control_frame(gateway::STATE, &state), T0)
        .unwrap();
    assert_eq!(text(&event, "mode"), "active");
    assert_eq!(get(&event, "bound").as_bool(), Some(true));
    assert!(c.offset_ms(T0).is_nan());
    let sent = c.heartbeat(T0).unwrap();
    let sent = codec::decode_heartbeat(&sent[1..]).unwrap();
    let t1_ns = sent.t1_ns;
    let echo = HeartbeatEcho {
        seq: sent.seq,
        t1_ns,
        t2_ns: t1_ns + 2 * MS + 100_000,
        t3_ns: t1_ns + 2 * MS + 110_000,
        epoch: Epoch(1),
    };
    let foreign = HeartbeatEcho { t1_ns: 7, ..echo };
    for (echo, known) in [(foreign, false), (echo, true)] {
        let bytes = control_frame(gateway::ECHO, &codec::encode_echo(&echo));
        c.on_frame(bytes, T0 + 0.21).unwrap();
        assert_eq!(!c.offset_ms(T0).is_nan(), known);
    }
    assert!((c.offset_ms(T0) - 2.0).abs() < 1e-3);
    let next = codec::decode_heartbeat(&c.heartbeat(T0 + 50.0).unwrap()[1..]).unwrap();
    assert_eq!(next.previous.map(|p| p.seq), Some(sent.seq));
    c
}

fn command(request: &[u8]) -> Command {
    codec::decode_request(&request[5..]).unwrap().command
}

fn grant(c: &mut ControlSession, path: &str, granted: Lease, held: &[Lease], revision: u64) {
    let request = c.request_lease(path, T0 + 1.0).unwrap();
    assert!(matches!(
        command(&request),
        Command::GrantLease { ref channels, binding, .. }
            if channels == &[granted.channel] && binding == Fingerprint::from(0xabcd)
    ));
    let leases = held.iter().cloned().chain([granted.clone()]).collect();
    let reply = CtlReply {
        request_id: 0,
        result: Ok(()),
        state: snapshot(revision, leases),
        leases: vec![granted],
        keys: Vec::new(),
    };
    let id = gateway::read_id(&request).unwrap();
    let bytes = gateway::with_id(gateway::REPLY, id, &codec::encode_reply(&reply));
    let event = c.on_frame(bytes, T0 + 1.5).unwrap();
    assert_eq!(get(&event, "request").as_f64(), Some(f64::from(id)));
    assert!(get(&event, "error").is_undefined());
    assert!(c.holds(path, T0 + 2.0));
}

#[wasm_bindgen_test]
fn a_command_is_timed_in_the_session_clock_and_a_lapsed_lease_sends_none() {
    let mut c = attached();
    assert!(c.command("arm7/arm", &[0.1; 7], 10.0, T0).is_err());
    let expires = (T0 as i64) * MS + 1_000 * MS;
    grant(&mut c, "arm7/arm", lease(10, "web-1", 42, expires), &[], 2);
    let sent = c.command("arm7/arm", &[0.1; 7], 10.0, T0 + 2.0).unwrap();
    assert_eq!(sent[0], gateway::CHUNK);
    let chunk = codec::decode_chunk(Bytes::from(sent).slice(1..)).unwrap();
    assert_eq!(
        (chunk.lease_token, chunk.count, chunk.source.as_str()),
        (LeaseToken(42), 2, "web-1")
    );
    assert_eq!(chunk.binding, Fingerprint::from(0xabcd));
    assert_eq!(chunk.actions.len(), 64, "two actions of 7 f32, 8-aligned");
    assert_eq!(chunk.dt_ns, 10 * MS as u64);
    assert!((chunk.t0_ns - ((T0 + 2.0) as i64 * MS + 2 * MS)).abs() < 1_000);
    assert_eq!(chunk.valid_until_ns, chunk.t0_ns + 20 * MS);
    assert!(c.command("arm7/arm", &[0.1; 3], 10.0, T0 + 2.0).is_err());

    assert!(c.expired(T0 + 500.0).is_empty());
    let late = T0 + 1_000.0;
    assert!(c.command("arm7/arm", &[0.1; 7], 10.0, late).is_err());
    assert_eq!(c.expired(late), ["arm7/arm"], "the host may still list it");
    assert!(!c.holds("arm7/arm", late));
}

#[wasm_bindgen_test]
fn a_lease_ends_when_preempted_released_or_forgotten() {
    let mut c = attached();
    let expires = (T0 as i64) * MS + 10_000 * MS;
    let (arm, grip) = (
        lease(10, "web-1", 7, expires),
        lease(20, "web-1", 8, expires),
    );
    grant(&mut c, "arm7/arm", arm.clone(), &[], 2);
    grant(&mut c, "arm7/gripper", grip.clone(), &[arm], 3);
    let mut taken = lease(10, "supervisor", 9, expires);
    taken.priority = PriorityClass::Safety;
    let state = codec::encode_state(&snapshot(4, vec![taken, grip]));
    let event = c
        .on_frame(control_frame(gateway::STATE, &state), T0 + 3.0)
        .unwrap();
    let revoked = list(&event, "revoked");
    assert_eq!(revoked.len(), 1);
    assert_eq!(text(&revoked[0], "path"), "arm7/arm");
    assert!(text(&revoked[0], "reason").contains("preempted by supervisor"));
    assert_eq!(text(&list(&event, "parts")[0], "holder"), "supervisor");
    assert!(c.holds("arm7/gripper", T0 + 3.0));
    let release = c.release("arm7/gripper").unwrap().unwrap();
    assert!(matches!(
        command(&release),
        Command::ReleaseLease {
            token: LeaseToken(8),
            ..
        }
    ));
    assert!(c.command("arm7/gripper", &[0.0], 20.0, T0 + 4.0).is_err());
    c.forget("arm7/arm");
    assert!(c.lease_paths().is_empty());
}

#[wasm_bindgen_test]
fn a_refusal_carries_its_code_and_each_verb_its_command() {
    let mut c = attached();
    let request = c.request_lease("arm7/arm", T0 + 1.0).unwrap();
    let reply = CtlReply {
        request_id: 0,
        result: Err(CtlError::new(CtlStatus::LeaseBusy, "held by safety")),
        state: snapshot(2, Vec::new()),
        leases: Vec::new(),
        keys: Vec::new(),
    };
    let id = gateway::read_id(&request).unwrap();
    let bytes = gateway::with_id(gateway::REPLY, id, &codec::encode_reply(&reply));
    let event = c.on_frame(bytes, T0 + 2.0).unwrap();
    assert_eq!(text(&event, "error"), "held by safety");
    assert_eq!(text(&event, "code"), "LeaseBusy");
    assert!(!c.holds("arm7/arm", T0 + 2.0));
    assert!(c.lease_paths().is_empty());

    assert!(get(&event, "again").is_undefined());

    let request = c.request_lease("arm7/arm", T0 + 3.0).unwrap();
    let mut state = snapshot(3, Vec::new());
    state.bindings[0].fingerprint = Fingerprint::from(0xef01);
    let stale = CtlReply { state, ..reply };
    let id = gateway::read_id(&request).unwrap();
    let bytes = gateway::with_id(gateway::REPLY, id, &codec::encode_reply(&stale));
    let event = c.on_frame(bytes, T0 + 4.0).unwrap();
    assert_eq!(text(&event, "again"), "arm7/arm");

    assert_eq!(command(&c.verb("arm", "").unwrap()), Command::Arm);
    assert_eq!(command(&c.verb("disarm", "").unwrap()), Command::Disarm);
    assert_eq!(
        command(&c.verb("rearm", "arm7").unwrap()),
        Command::Rearm {
            robot: ParticipantId::new("arm7").unwrap()
        }
    );
    let estop = command(&c.verb("estop", "smoke").unwrap());
    assert!(matches!(estop, Command::Estop { reason, .. } if reason == "smoke"));
    assert!(c.verb("launch", "").is_err());
}

#[wasm_bindgen_test]
fn a_part_says_how_it_is_read_and_commanded() {
    let event = {
        let mut c = ControlSession::new();
        let state = codec::encode_state(&snapshot(1, Vec::new()));
        c.on_frame(control_frame(gateway::STATE, &state), T0)
            .unwrap()
    };
    let parts = list(&event, "parts");
    let paths: Vec<String> = parts.iter().map(|p| text(p, "path")).collect();
    assert_eq!(paths, ["arm7/arm", "arm7/gripper", "arm7/scene/cam"]);
    let bulk: Vec<_> = parts.iter().map(|p| get(p, "bulk").as_bool()).collect();
    assert_eq!(bulk, [Some(false), Some(false), Some(true)]);
    let vel = &list(&parts[0], "fields")[1];
    assert_eq!(text(vel, "name"), "vel");
    assert_eq!(get(vel, "length").as_f64(), Some(7.0));
    assert_eq!(text(&get(&parts[0], "command"), "mode"), "position");
    assert!(get(&parts[2], "command").is_undefined());
}

fn given_back(c: &mut ControlSession) -> Vec<u64> {
    let frames = c.orphans(T0 + 5.0).unwrap();
    let token = |frame: &Uint8Array| match command(&frame.to_vec()) {
        Command::ReleaseLease { token, .. } => token.0,
        other => panic!("{other:?}"),
    };
    frames.iter().map(token).collect()
}

#[wasm_bindgen_test]
fn a_lease_nothing_here_holds_is_given_back_once() {
    let mut c = attached();
    let expires = (T0 as i64) * MS + 10_000 * MS;
    let mine = lease(10, "web-1", 7, expires);
    grant(&mut c, "arm7/arm", mine, &[], 2);
    assert!(given_back(&mut c).is_empty(), "held");
    let state = |revision, token| {
        let leases = vec![lease(10, "web-1", token, expires)];
        control_frame(
            gateway::STATE,
            &codec::encode_state(&snapshot(revision, leases)),
        )
    };
    c.forget("arm7/arm");
    c.on_frame(state(3, 7), T0 + 3.0).unwrap();
    assert_eq!(given_back(&mut c), [7]);
    assert!(given_back(&mut c).is_empty());

    c.request_lease("arm7/arm", T0 + 4.0).unwrap();
    c.on_frame(state(4, 9), T0 + 5.0).unwrap();
    assert!(given_back(&mut c).is_empty(), "the answer is on its way");
    c.release("arm7/arm").unwrap();
    assert_eq!(given_back(&mut c), [9], "nobody waits for it any more");
}

#[wasm_bindgen_test]
fn a_lease_issued_again_goes_on_under_its_new_token_and_binding() {
    let mut c = attached();
    let expires = (T0 as i64) * MS + 1_000 * MS;
    grant(&mut c, "arm7/arm", lease(10, "web-1", 7, expires), &[], 2);
    let mut again = lease(10, "web-1", 8, expires);
    again.binding = Fingerprint::from(0xef01);
    let state = codec::encode_state(&snapshot(3, vec![again]));
    let event = c
        .on_frame(control_frame(gateway::STATE, &state), T0 + 3.0)
        .unwrap();
    assert!(list(&event, "revoked").is_empty());
    assert!(given_back(&mut c).is_empty());
    let sent = c.command("arm7/arm", &[0.1; 7], 10.0, T0 + 4.0).unwrap();
    let chunk = codec::decode_chunk(Bytes::from(sent).slice(1..)).unwrap();
    assert_eq!(
        (chunk.lease_token, chunk.binding),
        (LeaseToken(8), Fingerprint::from(0xef01))
    );
    // The host's expiry, less the 2 ms its clock is ahead and the error of that estimate.
    assert!(c.holds("arm7/arm", T0 + 996.0));
    assert_eq!(c.expired(T0 + 998.0), ["arm7/arm"]);
}

#[wasm_bindgen_test]
fn a_part_declared_again_needs_a_new_subscription() {
    let mut s = Streams::new();
    let first = snapshot(1, Vec::new());
    assert!(
        s.set_state(&codec::encode_state(&first))
            .unwrap()
            .is_empty()
    );
    s.add_stream("arm7/arm").unwrap();
    s.add_stream("arm7/gripper").unwrap();
    let mut second = snapshot(2, Vec::new());
    second.parts[0].channel = ChannelId(77);
    let again = s.set_state(&codec::encode_state(&second)).unwrap();
    assert_eq!(again, ["arm7/arm"]);
}
