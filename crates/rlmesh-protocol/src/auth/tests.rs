use super::*;
use crate::authority::Access;
use crate::crypto::sealed::{Kind, OpenError};
use crate::crypto::signed::SignedError;
use crate::crypto::testing::TestRng;
use crate::prelude::*;
use crate::wire::codec;
use crate::wire::error::{Unread, WireError};
use crate::wire::heartbeat::{Heartbeat, HeartbeatEcho};
use crate::wire::{
    ActionChunk, Applied, ChannelId, Command, CtlError, CtlReply, CtlStatus, DeviceView, EdgeMode,
    Epoch, Fingerprint, HistoryQuery, IssuedKey, KeyBytes, KeyPurpose, LeaseToken, LockstepOp,
    LockstepRequest, LockstepResponse, LockstepResult, ParticipantId, Sample, SampleBatch,
    SampleMeta, Security, ViewReply,
};

fn pid(id: &str) -> ParticipantId {
    ParticipantId::new(id).expect("id")
}

fn host() -> (HostIdentity, HostAuth) {
    let identity = HostIdentity::generate(&mut TestRng::new(1)).expect("identity");
    let mut auth = HostAuth::new(&identity, "local", "demo", 7);
    let laptop = Credential::local(&[9; 32], [0; 32]);
    auth.enroll(*laptop.device_public(), "laptop-josh");
    (identity, auth)
}

fn handshake(
    identity: &HostIdentity,
    auth: &mut HostAuth,
    credential: &Credential,
    name: &str,
) -> Result<(Attached, Candidate), CtlError> {
    let mut rng = TestRng::new(3);
    let (initiator, request) = credential
        .start(&mut rng, "local", "demo", 7, &pid(name))
        .expect("start");
    let (msg2, candidate) = auth.handshake(&mut rng, identity, &request, &Access::default())?;
    Ok((finish(initiator, &msg2).expect("finish"), candidate))
}

#[test]
fn a_host_admits_only_its_own_wire_revision_and_refuses_another_by_name() {
    use crate::wire::version::WIRE_REVISION;
    let (identity, mut auth) = host();
    let credential = identity.local_credential();
    let mut rng = TestRng::new(3);
    for (revision, admitted) in [
        (WIRE_REVISION, true),
        (0, false),
        (1, false),
        (WIRE_REVISION + 1, false),
    ] {
        let (initiator, mut request) = credential
            .start(&mut rng, "local", "demo", 7, &pid("eye-3"))
            .expect("start");
        assert_eq!(
            request.wire_revision, WIRE_REVISION,
            "a hello carries this build's"
        );
        request.wire_revision = revision;
        match auth.handshake(&mut rng, &identity, &request, &Access::default()) {
            Ok((msg2, _)) => {
                assert!(admitted, "revision {revision} admitted");
                let attached = finish(initiator, &msg2).expect("finish");
                assert_eq!(attached.accept.wire_revision, WIRE_REVISION);
            }
            Err(refusal) => {
                assert!(
                    !admitted,
                    "revision {revision} refused: {}",
                    refusal.message
                );
                assert_eq!(refusal.status, CtlStatus::Incompatible);
                assert!(
                    refusal.message.starts_with(&format!(
                        "participant eye-3 speaks session wire revision {revision} "
                    )),
                    "{}",
                    refusal.message
                );
            }
        }
    }
}

#[test]
fn a_link_seals_verbs_and_heartbeats_and_takes_only_the_hosts_replies_and_broadcasts() {
    let (identity, mut auth) = host();
    let (attached, mut candidate) =
        handshake(&identity, &mut auth, &identity.local_credential(), "robot").expect("handshake");
    assert_eq!(attached.accept.device, LOCAL_DEVICE);
    assert_eq!(attached.accept.host_instance, 7);
    assert_eq!(attached.accept.generation, candidate.generation);
    let mut link = Link::new(pid("robot"), attached);

    let (id, mut msg) = link.request("ctl", None, &Command::Arm).expect("seal");
    assert!(link.unanswered(id));
    let opened = candidate.up.open("ctl", &mut msg).expect("open");
    let request = codec::decode_request(opened.body).expect("request");
    assert_eq!((request.request_id, request.command), (1, Command::Arm));
    let snapshot = crate::authority::Authority::new(
        crate::wire::SessionId::named("demo"),
        crate::authority::AuthorityConfig::default(),
    )
    .snapshot(Vec::new(), 0);
    let reply = |request_id| CtlReply {
        result: Ok(()),
        state: snapshot.clone(),
        leases: Vec::new(),
        request_id,
        keys: Vec::new(),
    };
    let mut sealed = candidate
        .down
        .seal(Kind::CtlReply, "ctl", &codec::encode_reply(&reply(id)))
        .expect("seal");
    assert_eq!(
        link.reply("ctl", &mut sealed.clone(), id, 0).expect("ours"),
        ReplyOutcome::Answer(Box::new(reply(id)))
    );
    assert!(
        matches!(
            link.reply("ctl", &mut sealed, id, 0),
            Err(LinkError::Open(OpenError::Replayed(_)))
        ),
        "a replay is dropped"
    );
    let mut again = link.resend("ctl", id, None, &Command::Arm).expect("seal");
    let retried = codec::decode_request(candidate.up.open("ctl", &mut again).expect("open").body);
    assert_eq!(retried.expect("request").request_id, id);
    assert!(!link.unanswered(id), "answered");
    let (lost, _) = link.request("ctl", None, &Command::Arm).expect("seal");
    for _ in 0..63 {
        let (next, _) = link.request("ctl", None, &Command::Arm).expect("seal");
        let mut sealed = candidate
            .down
            .seal(Kind::CtlReply, "ctl", &codec::encode_reply(&reply(next)))
            .expect("seal");
        link.reply("ctl", &mut sealed, next, 0).expect("answered");
    }
    assert!(matches!(
        link.request("ctl", None, &Command::Arm),
        Err(LinkError::Outstanding(id)) if id == lost
    ));
    assert!(link.unanswered(lost));
    let mut late = candidate
        .down
        .seal(Kind::CtlReply, "ctl", &codec::encode_reply(&reply(lost)))
        .expect("seal");
    link.reply("ctl", &mut late, lost, 0)
        .expect("the retry's answer");
    assert!(!link.unanswered(lost));
    assert!(link.request("ctl", None, &Command::Arm).is_ok());
    let refusal = CtlError::new(CtlStatus::Unauthenticated, "superseded");
    let mut plain = codec::encode_reply(&CtlReply {
        result: Err(refusal.clone()),
        ..reply(id)
    });
    assert_eq!(
        link.reply("ctl", &mut plain, id, 0).expect("a hint"),
        ReplyOutcome::Hint(refusal)
    );
    assert!(matches!(
        link.reply("ctl", &mut codec::encode_reply(&reply(id)), id, 0),
        Err(LinkError::Open(_))
    ));

    let heartbeat = Heartbeat {
        participant: pid("robot"),
        epoch: Epoch(1),
        mode: crate::wire::Mode::Disarmed,
        seq: 1,
        t1_ns: 5,
        previous: None,
        last_seq_seen: Vec::new(),
        last_chunk_accepted: 0,
        last_chunk_applied: 0,
        queue_depth: 0,
        health: crate::wire::heartbeat::Health::Ok,
        rejected: Vec::new(),
        clock_refused: Vec::new(),
        chunk_timing: Vec::new(),
        chunks_accepted: 0,
        datagram: None,
    };
    let mut hb = link.heartbeat("hb", &heartbeat).expect("seal");
    assert_eq!(
        candidate.up.open("hb", &mut hb).expect("open").header.kind,
        Kind::Heartbeat
    );
    let echo = HeartbeatEcho {
        seq: 1,
        t1_ns: 5,
        t2_ns: 6,
        t3_ns: 7,
        epoch: Epoch(1),
    };
    let mut sealed = candidate
        .down
        .seal(Kind::HeartbeatEcho, "echo", &codec::encode_echo(&echo))
        .expect("seal");
    assert_eq!(link.echo("echo", &mut sealed).expect("echo"), echo);

    let mut signer = identity.signer(7);
    let body = codec::encode_state(&snapshot);
    let first = signer
        .sign(crate::crypto::SignedKind::AuthorityState, "state", &body)
        .expect("sign");
    let second = signer
        .sign(crate::crypto::SignedKind::AuthorityState, "state", &body)
        .expect("sign");
    let mut verifier = link.host_verifier();
    assert!(link.state("state", &second).is_ok());
    let stale = link.state("state", &first).expect_err("stale");
    assert!(
        matches!(stale, LinkError::Signed(SignedError::Stale(1))),
        "{stale:?}"
    );
    assert!(
        open_state(&mut verifier, "state", &first).is_ok(),
        "its own floor"
    );
    let unsigned = link.state("state", &body).expect_err("unsigned");
    assert!(
        matches!(unsigned, LinkError::Signed(SignedError::Version(_))),
        "{unsigned:?}"
    );
    let stranger =
        identity
            .signer(8)
            .sign(crate::crypto::SignedKind::AuthorityState, "state", &body);
    let another = link
        .state("state", &stranger.expect("sign"))
        .expect_err("another instance");
    assert!(
        matches!(another, LinkError::Signed(SignedError::WrongInstance(8))),
        "{another:?}"
    );

    let key = "s/demo/host/view/robot";
    let view = DeviceView::of(&snapshot, &pid("robot"));
    let body = codec::encode_view(&view);
    let older = signer
        .sign(crate::crypto::SignedKind::DeviceView, key, &body)
        .expect("sign");
    let newer = signer
        .sign(crate::crypto::SignedKind::DeviceView, key, &body)
        .expect("sign");
    assert_eq!(link.open_view(key, &newer).expect("verified"), view);
    for (msg, why) in [(&older, "stale"), (&newer, "replayed")] {
        let err = link.open_view(key, msg).expect_err(why);
        assert!(
            matches!(err, LinkError::Signed(SignedError::Stale(_))),
            "{why}: {err:?}"
        );
    }
    let mut forger = HostIdentity::generate(&mut TestRng::new(3))
        .expect("identity")
        .signer(7);
    forger.set_next(100);
    let forged = forger
        .sign(crate::crypto::SignedKind::DeviceView, key, &body)
        .expect("sign");
    let err = link
        .open_view(key, &forged)
        .expect_err("another host's key");
    assert!(
        matches!(err, LinkError::Signed(SignedError::BadSignature)),
        "{err:?}"
    );
    let state = signer
        .sign(crate::crypto::SignedKind::AuthorityState, key, &body)
        .expect("sign");
    let err = link.open_view(key, &state).expect_err("not a view");
    assert!(
        matches!(err, LinkError::Signed(SignedError::UnknownKind(kind))
            if kind == crate::crypto::SignedKind::AuthorityState.as_u8()),
        "{err:?}"
    );
    let other = "s/demo/host/view/arm";
    let misnamed = signer
        .sign(crate::crypto::SignedKind::DeviceView, other, &body)
        .expect("sign");
    let err = link
        .open_view(other, &misnamed)
        .expect_err("another robot's");
    assert!(
        matches!(
            err,
            LinkError::Wire(WireError::Malformed {
                message: "device view",
                ..
            })
        ),
        "{err:?}"
    );
}

#[test]
fn unknown_keys_stale_instances_and_taken_names_are_refused() {
    let (identity, mut auth) = host();
    let stranger = Credential::local(&[4; 32], *identity.static_public());
    let err = handshake(&identity, &mut auth, &stranger, "robot").expect_err("unknown");
    assert_eq!(err.status, CtlStatus::Unauthenticated);
    let other = HostIdentity::generate(&mut TestRng::new(2)).expect("other");
    let stale = Credential::local(identity.local_secret(), *other.static_public());
    let err = handshake(&identity, &mut auth, &stale, "robot").expect_err("stale");
    assert_eq!(err.status, CtlStatus::Unauthenticated);
    let (_, local) =
        handshake(&identity, &mut auth, &identity.local_credential(), "eye-3").expect("local");
    auth.take_effect(&local.participant, &local.device, local.generation);
    let laptop = Credential::local(&[9; 32], *identity.static_public());
    let err = handshake(&identity, &mut auth, &laptop, "eye-3").expect_err("taken");
    assert_eq!(err.status, CtlStatus::NotAuthorized);
    assert!(err.message.contains("belongs to device local"), "{err}");
    handshake(&identity, &mut auth, &identity.local_credential(), "eye-3")
        .expect("the name's own device");
    handshake(&identity, &mut auth, &laptop, "viewer").expect("another name is free");
}

#[test]
fn a_pinned_name_admits_only_its_device_until_unpinned() {
    let (identity, mut auth) = host();
    let laptop = Credential::local(&[9; 32], *identity.static_public());
    let local = identity.local_credential();
    let pin = Pin {
        device: "laptop-josh".into(),
    };
    assert_eq!(auth.pin(&pid("arm"), Some(pin.clone())), None);
    let err = handshake(&identity, &mut auth, &local, "arm").expect_err("pinned elsewhere");
    assert_eq!(err.status, CtlStatus::NotAuthorized);
    let (_, candidate) = handshake(&identity, &mut auth, &laptop, "arm").expect("its device");
    let err = auth
        .may_take_effect(&pid("arm"), LOCAL_DEVICE, candidate.generation)
        .expect_err("pinned elsewhere");
    assert_eq!(err.status, CtlStatus::NotAuthorized);
    auth.may_take_effect(
        &candidate.participant,
        &candidate.device,
        candidate.generation,
    )
    .expect("its device");
    assert_eq!(auth.pin(&pid("arm"), None), Some(pin));
    handshake(&identity, &mut auth, &local, "arm").expect("unpinned, the name is free");
}

#[test]
fn only_a_newer_generation_takes_effect() {
    let (identity, mut auth) = host();
    let local = identity.local_credential();
    let (_, older) = handshake(&identity, &mut auth, &local, "controller").expect("first");
    let (_, newer) = handshake(&identity, &mut auth, &local, "controller").expect("second");
    assert!(newer.generation > older.generation);
    assert!(
        newer.up_key_id > older.up_key_id + 1,
        "key ids are never reused"
    );
    let take = |auth: &HostAuth, c: &Candidate| {
        auth.may_take_effect(&c.participant, &c.device, c.generation)
    };
    take(&auth, &newer).expect("newer");
    auth.take_effect(&newer.participant, &newer.device, newer.generation);
    let err = take(&auth, &older).expect_err("superseded");
    assert_eq!(err.status, CtlStatus::Unauthenticated);
    assert_eq!(auth.current(&pid("controller")), Some(newer.generation));
}

#[test]
fn the_request_window_answers_retries_from_its_cache_and_expires_old_ids() {
    use Admit::{Done, Execute, Expired, Pending};
    enum Op {
        Ask(u64, Admit<'static, &'static str>),
        Begin(u64),
        Complete(u64, &'static str),
    }
    use Op::{Ask, Begin, Complete};
    for (case, ops) in [
        (
            "ids start at 1, 64 fit and one inside the window keeps the floor",
            vec![
                Ask(0, Expired),
                Ask(1, Execute),
                Complete(1, "one"),
                Ask(1, Done(&"one")),
                Ask(64, Execute),
                Ask(1, Done(&"one")),
                Ask(65, Execute),
                Ask(1, Expired),
                Complete(65, "sixty-five"),
                Ask(200, Execute),
                Ask(65, Expired),
                Ask(137, Execute),
                Ask(136, Expired),
            ],
        ),
        (
            "a far id moves the floor to just below it",
            vec![
                Ask(65, Execute),
                Ask(100, Execute),
                Ask(36, Expired),
                Ask(37, Execute),
            ],
        ),
        (
            "a retry of a request still executing joins it",
            vec![
                Ask(3, Execute),
                Begin(3),
                Ask(3, Pending),
                Complete(3, "three"),
                Ask(3, Done(&"three")),
            ],
        ),
    ] {
        let mut window = RequestWindow::default();
        for (step, op) in ops.into_iter().enumerate() {
            match op {
                Ask(id, want) => assert_eq!(window.admit(id), want, "{case}: step {step}"),
                Begin(id) => window.begin(id),
                Complete(id, reply) => window.complete(id, reply),
            }
        }
    }
}

fn linked_pair() -> (Link, Link, Candidate) {
    let (identity, mut auth) = host();
    let local = identity.local_credential();
    let (robot, candidate) = handshake(&identity, &mut auth, &local, "robot").expect("robot");
    let (controller, _) =
        handshake(&identity, &mut auth, &local, "controller").expect("controller");
    (
        Link::new(pid("robot"), robot),
        Link::new(pid("controller"), controller),
        candidate,
    )
}

fn delivered(link: &Link, id: u32, purpose: KeyPurpose, sender: &str, send: bool) -> IssuedKey {
    IssuedKey {
        key_id: id,
        purpose,
        sender: Some(pid(sender)),
        robot: Some(pid("robot")),
        channels: vec![ChannelId(3)],
        token: LeaseToken(5),
        version: 1,
        key: KeyBytes([id as u8; 32]),
        send,
        security: Security::Mac,
        generation: link.accept().generation,
    }
}

#[test]
fn a_links_samples_chunks_and_lockstep_reach_the_other_side_under_delivered_keys() {
    let (mut robot, mut controller, _) = linked_pair();
    for (id, purpose, sender, sending) in [
        (20, KeyPurpose::Stream, "robot", true),
        (21, KeyPurpose::Command, "controller", false),
        (22, KeyPurpose::LockstepReply, "robot", true),
    ] {
        let at_robot = delivered(&robot, id, purpose, sender, sending);
        let at_controller = delivered(&controller, id, purpose, sender, !sending);
        robot.keyring_mut().install(&at_robot, 0).expect("robot");
        controller
            .keyring_mut()
            .install(&at_controller, 0)
            .expect("controller");
    }
    let sample = Sample {
        channel: ChannelId(3),
        epoch: Epoch(1),
        seq: 1,
        capture_ns: 0,
        publish_ns: 0,
        tick: 0,
        payload: bytes::Bytes::from_static(b"wrench!!"),
        applied: None,
    };
    let sealed = robot.seal_sample("d", &sample, false).expect("seal");
    assert_eq!(
        controller
            .open_sample("d", sealed, &pid("robot"), false)
            .expect("open"),
        sample
    );

    let token = LeaseToken(5);
    let request = LockstepRequest {
        request_id: 1,
        op: LockstepOp::Probe,
    };
    let sealed = controller
        .seal_lockstep_request("l", &pid("robot"), token, &request)
        .expect("seal");
    let (opened, opened_token) = robot.open_lockstep_request("l", sealed).expect("open");
    assert_eq!((opened, opened_token), (request, token));

    let response = LockstepResponse {
        request_id: 1,
        result: LockstepResult::Probe,
    };
    let sealed = robot
        .seal_lockstep_response("l", token, &response)
        .expect("seal");
    assert_eq!(
        controller
            .open_lockstep_response("l", sealed, &pid("robot"), token)
            .expect("open"),
        response
    );

    let chunk = ActionChunk {
        channel: ChannelId(3),
        epoch: Epoch(1),
        lease_token: token,
        seq: 1,
        source: pid("controller"),
        binding: Fingerprint::default(),
        based_on: Vec::new(),
        t0_ns: 0,
        dt_ns: 1,
        replace_from_ns: 0,
        valid_until_ns: 1,
        count: 1,
        actions: bytes::Bytes::from_static(b"a"),
        publish_ns: 0,
        tick: 0,
    };
    let sealed = controller
        .seal_chunk("c", &pid("robot"), &chunk)
        .expect("seal");
    assert_eq!(robot.open_chunk("c", sealed).expect("open"), chunk);
    let other_token = ActionChunk {
        lease_token: LeaseToken(6),
        ..chunk
    };
    assert!(matches!(
        controller.seal_chunk("c", &pid("robot"), &other_token),
        Err(LinkError::Key(_))
    ));
}

#[test]
fn a_history_reply_is_the_hosts_page_for_this_query_or_an_event_streams_last_sample() {
    let (mut robot, mut controller, mut candidate) = linked_pair();
    let at_robot = delivered(&robot, 20, KeyPurpose::Stream, "robot", true);
    let at_controller = delivered(&controller, 20, KeyPurpose::Stream, "robot", false);
    robot.keyring_mut().install(&at_robot, 0).expect("robot");
    controller
        .keyring_mut()
        .install(&at_controller, 0)
        .expect("controller");
    let sample = Sample {
        channel: ChannelId(3),
        epoch: Epoch(1),
        seq: 4,
        capture_ns: 10,
        publish_ns: 11,
        tick: 0,
        payload: bytes::Bytes::from_static(b"wrench!!"),
        applied: None,
    };
    let applied = Sample {
        applied: Some(Applied::absent(EdgeMode::Driving)),
        ..sample.clone()
    };
    for (key, sample, is_applied) in [("d", &sample, false), ("d/_applied", &applied, true)] {
        let sealed = robot.seal_sample(key, sample, is_applied).expect("seal");
        let page = controller
            .history_page("h", key, sealed, 7, &pid("robot"))
            .expect("a page of one");
        assert_eq!(
            page,
            SampleBatch {
                channel: ChannelId(3),
                epoch: Epoch(1),
                publish_ns: 11,
                samples: vec![SampleMeta {
                    seq: 4,
                    capture_ns: 10,
                    tick: 0,
                    applied: sample.applied,
                }],
                payload: sample.payload.clone(),
                truncated: false,
                gaps: Vec::new(),
                request_id: 7,
            },
            "{key}"
        );
    }

    let page = |request_id| SampleBatch {
        channel: ChannelId(3),
        epoch: Epoch(1),
        publish_ns: 11,
        samples: vec![SampleMeta {
            seq: 4,
            capture_ns: 10,
            tick: 0,
            applied: None,
        }],
        payload: bytes::Bytes::from_static(b"wrench!!"),
        truncated: true,
        gaps: Vec::new(),
        request_id,
    };
    let mut sealed = |kind, request_id| {
        let body = codec::encode_batch(&page(request_id)).expect("encode");
        candidate
            .down
            .seal(kind, "h", &body.to_vec())
            .expect("seal")
    };
    let ours = sealed(Kind::HistoryPage, 7);
    let other = sealed(Kind::HistoryPage, 8);
    let not_a_page = sealed(Kind::CtlReply, 7);
    assert_eq!(
        robot
            .history_page("h", "d", ours, 7, &pid("robot"))
            .expect("the host's page"),
        page(7)
    );
    assert!(matches!(
        robot.history_page("h", "d", other, 7, &pid("robot")),
        Err(LinkError::OtherQuery(8))
    ));
    assert!(matches!(
        robot.history_page("h", "d", not_a_page, 7, &pid("robot")),
        Err(LinkError::Open(OpenError::WrongKind(Kind::CtlReply)))
    ));
}

#[test]
fn history_query_ids_count_up_from_one_under_k_up() {
    let (mut robot, _, mut candidate) = linked_pair();
    let query = HistoryQuery {
        epoch: Epoch(1),
        after_seq: 0,
        until_seq: None,
        limit: None,
        request_id: 0,
    };
    for want in 1..=3 {
        let (id, mut sealed) = robot.history_query("h", query).expect("seal");
        assert_eq!(id, want);
        let opened = candidate.up.open("h", &mut sealed).expect("open");
        let decoded = codec::decode_history_query(opened.body).expect("query");
        assert_eq!(decoded.request_id, want);
    }
}

#[test]
fn only_an_unauthenticated_plain_refusal_is_a_hint() {
    let (mut robot, _, _) = linked_pair();
    let snapshot = crate::authority::Authority::new(
        crate::wire::SessionId::named("demo"),
        crate::authority::AuthorityConfig::default(),
    )
    .snapshot(Vec::new(), 0);
    let unauthenticated = CtlError::new(CtlStatus::Unauthenticated, "superseded");
    let other = CtlError::new(CtlStatus::NotAuthorized, "not you");
    let reply = |error: &CtlError| {
        codec::encode_reply(&CtlReply {
            result: Err(error.clone()),
            state: snapshot.clone(),
            leases: Vec::new(),
            request_id: 1,
            keys: Vec::new(),
        })
    };
    let view_reply = |error: &CtlError| {
        codec::encode_view_reply(&ViewReply {
            result: Err(error.clone()),
            view: None,
            leases: Vec::new(),
            request_id: 1,
            keys: Vec::new(),
        })
    };
    assert_eq!(
        robot
            .reply("ctl", &mut reply(&unauthenticated), 1, 0)
            .expect("a hint"),
        ReplyOutcome::Hint(unauthenticated.clone())
    );
    assert!(matches!(
        robot.reply("ctl", &mut reply(&other), 1, 0),
        Err(LinkError::Open(_))
    ));
    assert_eq!(
        robot
            .reply_view("ctl", &mut view_reply(&unauthenticated), 1, 0)
            .expect("a hint"),
        ReplyOutcome::Hint(unauthenticated)
    );
    assert!(matches!(
        robot.reply_view("ctl", &mut view_reply(&other), 1, 0),
        Err(LinkError::Open(_))
    ));
}

#[test]
fn a_links_debug_output_never_shows_a_delivered_keys_bytes() {
    let (mut robot, _, _) = linked_pair();
    let key = IssuedKey {
        key: KeyBytes([0xa7; 32]),
        ..delivered(&robot, 20, KeyPurpose::Stream, "robot", true)
    };
    robot.keyring_mut().install(&key, 0).expect("install");
    crate::crypto::assert_redacted(&robot, &[0xa7; 32]);
}

#[test]
fn an_unenrolled_device_is_refused_and_the_others_stay() {
    let (identity, mut auth) = host();
    let laptop = Credential::local(&[9; 32], *identity.static_public());
    handshake(&identity, &mut auth, &laptop, "viewer").expect("enrolled");
    auth.unenroll("laptop-josh");
    let err = handshake(&identity, &mut auth, &laptop, "viewer").expect_err("revoked");
    assert_eq!(err.status, CtlStatus::Unauthenticated);
    handshake(&identity, &mut auth, &identity.local_credential(), "robot").expect("local stays");
}

#[test]
fn a_host_id_is_a_stable_name_of_its_keys() {
    let identity = || HostIdentity::from_secrets(&mut [6; 32], &mut [7; 32], &mut [8; 32]);
    let id = identity().host_id();
    assert!(id.starts_with("rlm-") && id.len() == 10, "{id}");
    assert!(id[4..].bytes().all(|b| b.is_ascii_hexdigit()), "{id}");
    assert_eq!(identity().host_id(), id);
    let other = HostIdentity::from_secrets(&mut [1; 32], &mut [7; 32], &mut [8; 32]);
    assert_ne!(other.host_id(), id);
}

#[test]
fn stored_secrets_rebuild_the_same_identity() {
    let identity = HostIdentity::generate(&mut TestRng::new(1)).expect("identity");
    let (mut noise, mut sign) = ([0; 32], [0; 32]);
    identity.write_secrets(&mut noise, &mut sign);
    let mut local = *identity.local_secret();
    let again = HostIdentity::from_secrets(&mut noise, &mut sign, &mut local);
    assert_eq!(again.static_public(), identity.static_public());
    assert_eq!(
        again.signer(7).verifying_key(),
        identity.signer(7).verifying_key()
    );
}

#[test]
fn a_host_identitys_debug_output_never_shows_its_secrets() {
    let identity = HostIdentity::from_secrets(&mut [6; 32], &mut [7; 32], &mut [8; 32]);
    for secret in [[6; 32], [7; 32], [8; 32]] {
        crate::crypto::assert_redacted(&identity, &secret);
    }
}

#[test]
fn credentials_are_equal_only_for_the_same_device_and_host() {
    let credential = Credential::local(&[9; 32], [1; 32]);
    assert_eq!(credential, Credential::local(&[9; 32], [1; 32]));
    assert_ne!(
        credential,
        Credential::local(&[8; 32], [1; 32]),
        "another device"
    );
    assert_ne!(
        credential,
        Credential::local(&[9; 32], [2; 32]),
        "another host"
    );
}

#[test]
fn a_credentials_debug_output_never_shows_its_private_key() {
    let device = crate::crypto::StaticKeypair::from_private(&mut [5; 32]);
    crate::crypto::assert_redacted(&Credential::new(device, [1; 32]), &[5; 32]);
}

#[test]
fn a_view_reply_answers_its_own_request_and_names_any_other() {
    let (mut robot, _, mut candidate) = linked_pair();
    let answer = |request_id| {
        codec::encode_view_reply(&ViewReply {
            result: Ok(()),
            view: None,
            leases: Vec::new(),
            request_id,
            keys: Vec::new(),
        })
    };
    let mut ours = candidate
        .down
        .seal(Kind::CtlReply, "ctl", &answer(1))
        .expect("seal");
    assert!(matches!(
        robot.reply_view("ctl", &mut ours, 1, 0),
        Ok(ReplyOutcome::Answer(reply)) if reply.request_id == 1
    ));
    let mut other = candidate
        .down
        .seal(Kind::CtlReply, "ctl", &answer(2))
        .expect("seal");
    assert_eq!(
        robot.reply_view("ctl", &mut other, 1, 0).expect("other"),
        ReplyOutcome::Other(2)
    );
}

#[test]
fn a_sealed_view_opens_only_for_its_robot_generation_key_and_expression() {
    let (identity, mut auth) = host();
    let local = identity.local_credential();
    let (attached, mut first) = handshake(&identity, &mut auth, &local, "robot").expect("first");
    let mut link = Link::new(pid("robot"), attached);
    let key = "rlmesh/v2/local/s/demo/p/robot/view";
    let snapshot = crate::authority::Authority::new(
        crate::wire::SessionId::named("demo"),
        crate::authority::AuthorityConfig::default(),
    )
    .snapshot(Vec::new(), 0);
    let view = |robot: &str, generation: u32, revision: u64| DeviceView {
        robot: pid(robot),
        generation,
        revision,
        ..DeviceView::of(&snapshot, &pid(robot))
    };
    let seal = |candidate: &mut Candidate, view: &DeviceView| {
        candidate
            .down
            .seal(Kind::DeviceView, key, &codec::encode_view(view))
            .expect("seal")
    };

    let open = |link: &mut Link, key: &str, msg: &mut [u8]| {
        let mut into = DeviceView::of(&snapshot, &pid("other"));
        link.open_sealed_view_into(key, msg, &mut into)?;
        Ok::<_, LinkError>(into)
    };

    let generation = first.generation;
    let mut msg = seal(&mut first, &view("robot", generation, 3));
    let replay = msg.clone();
    let opened = open(&mut link, key, &mut msg).expect("open");
    assert_eq!((opened.revision, opened.generation), (3, generation));
    let mut again = replay;
    let err = open(&mut link, key, &mut again).expect_err("replayed");
    assert!(
        matches!(err, LinkError::Open(OpenError::Replayed(_))),
        "{err:?}"
    );
    let not_ours = |err: LinkError| {
        matches!(
            err,
            LinkError::Wire(WireError::Unread {
                message: "device view",
                why: Unread::Malformed(_)
            })
        )
    };
    let mut other = seal(&mut first, &view("eyes", generation, 4));
    let err = open(&mut link, key, &mut other).expect_err("eyes");
    assert!(not_ours(err), "another robot's");
    let mut later = seal(&mut first, &view("robot", generation + 1, 5));
    let err = open(&mut link, key, &mut later).expect_err("later");
    assert!(not_ours(err), "another generation's");
    let mut moved = seal(&mut first, &view("robot", generation, 6));
    let err = open(&mut link, "rlmesh/v2/local/s/demo/p/eyes/view", &mut moved).expect_err("moved");
    assert!(matches!(err, LinkError::Open(OpenError::Auth)), "{err:?}");
    let mut reply = first
        .down
        .seal(
            Kind::CtlReply,
            key,
            &codec::encode_view(&view("robot", generation, 7)),
        )
        .expect("seal");
    let err = open(&mut link, key, &mut reply).expect_err("a reply");
    assert!(
        matches!(err, LinkError::Open(OpenError::WrongKind(Kind::CtlReply))),
        "{err:?}"
    );

    let (attached, mut second) = handshake(&identity, &mut auth, &local, "robot").expect("second");
    let mut relinked = Link::new(pid("robot"), attached);
    let mut stale = seal(&mut first, &view("robot", generation, 8));
    let err = open(&mut relinked, key, &mut stale).expect_err("an old generation's key");
    assert!(
        matches!(err, LinkError::Open(OpenError::WrongKey(_))),
        "{err:?}"
    );
    let renewed = second.generation;
    let mut fresh = seal(&mut second, &view("robot", renewed, 9));
    assert_eq!(
        open(&mut relinked, key, &mut fresh)
            .expect("fresh")
            .revision,
        9
    );
}
