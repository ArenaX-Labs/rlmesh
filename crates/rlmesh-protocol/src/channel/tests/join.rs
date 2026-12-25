use super::*;
use crate::auth::{Credential, HostAuth, HostIdentity};
use crate::authority::Access;
use crate::crypto::handshake::IkResponder;
use crate::wire::channel::{ChannelAccept, ChannelHandshake, Profile};
use crate::wire::codec;
use crate::wire::version::{PAIR_REVISION, WIRE_REVISION};

fn ended(events: &[ServerEvent]) -> Vec<(u32, EndReason, Vec<u64>)> {
    events
        .iter()
        .filter_map(|e| match e {
            ServerEvent::Ended {
                generation,
                reason,
                cancelled,
            } => Some((*generation, *reason, cancelled.clone())),
            _ => None,
        })
        .collect()
}

#[test]
fn a_replayed_msg1_makes_a_candidate_that_never_goes_live_and_disturbs_nothing() {
    let mut rig = Rig::new(ServerKind::Env);
    let config = rig.client_config("driver");
    let (client, msg1) = rig.dial(2, config);
    let mut client = client.expect("joined");
    let hello = client.hello(rig.now).expect("hello");
    let (_, got) = rig.send(&hello.message);
    rig.take(&mut client, &got);
    assert!(client.is_open());

    let replayed = rig.server.handshake(&mut rig.rng, &msg1, rig.now);
    assert_eq!(
        replayed.result,
        Ok(2),
        "msg 1 carries no freshness: a candidate"
    );
    assert_eq!(rig.server.live(), vec![1]);
    assert_eq!(rig.server.candidates(), 1);

    let mut forged = hello.message.clone();
    forged[3..7].copy_from_slice(&3_u32.to_le_bytes());
    let (events, got) = rig.send(&forged);
    assert!(got.finished && got.messages.is_empty());
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, ServerEvent::Opened { .. }))
    );
    assert_eq!(rig.server.counters().unauthenticated, 1);

    let out = client.request(step(1), rig.now).expect("request");
    let (events, _) = rig.send(&out.message);
    assert_eq!(runs(&events), vec![(1, out.request_id)]);

    rig.now += DEFAULT_HANDSHAKE_TIMEOUT_NS;
    assert!(
        rig.server
            .tick(rig.now)
            .iter()
            .all(|e| !matches!(e, ServerEvent::Ended { .. }))
    );
    assert_eq!(rig.server.candidates(), 0);
    assert_eq!(rig.server.counters().candidates_expired, 1);
    assert_eq!(rig.server.live(), vec![1]);
}

#[test]
fn a_newer_connection_of_the_same_client_supersedes_and_the_old_ones_requests_are_dropped() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut old = rig.join(2, "driver");
    let running = old.request(step(1), rig.now).expect("request");
    rig.send(&running.message);

    let config = rig.client_config("driver");
    let mut new = rig.dial(2, config).0.expect("joined");
    assert_eq!(rig.server.live(), vec![1], "a candidate changes nothing");
    let hello = new.hello(rig.now).expect("hello");
    let (events, got) = rig.send(&hello.message);
    assert_eq!(
        ended(&events),
        vec![(1, EndReason::Superseded(2), vec![running.request_id])]
    );
    assert!(
        answered(&events, QueryId(2)).finished,
        "the old query is finished"
    );
    rig.take(&mut new, &got);
    assert_eq!(rig.server.live(), vec![2]);

    assert!(
        rig.server
            .reply(1, running.request_id, Ok(frame(1)), true, rig.now)
            .is_empty()
    );
    let late = old.request(step(2), rig.now).expect("request");
    let (events, got) = rig.send(&late.message);
    assert!(runs(&events).is_empty() && got.finished && got.messages.is_empty());
    assert_eq!(rig.server.counters().unknown_key, 1);

    let out = new.request(step(1), rig.now).expect("request");
    let (events, _) = rig.send(&out.message);
    assert_eq!(runs(&events), vec![(2, out.request_id)]);
}

#[test]
fn a_second_client_is_refused_busy_by_an_exclusive_server_and_admitted_by_a_shared_one() {
    let mut rig = Rig::new(ServerKind::Env);
    let _first = rig.join(2, "driver");
    let config = rig.client_config("other");
    let mut second = rig.dial(3, config).0.expect("handshake");
    let hello = second.hello(rig.now).expect("hello");
    let (_, got) = rig.send(&hello.message);
    assert!(got.finished);
    match second.open(got.messages[0].clone(), rig.now) {
        Err(ChannelError::Refused(err)) => assert_eq!(err.status, CtlStatus::Busy),
        other => panic!("{other:?}"),
    }
    assert!(!second.is_open());
    assert_eq!(rig.server.live(), vec![1]);
    assert_eq!(rig.server.candidates(), 0, "its candidate is dropped");

    let mut shared = Rig::new(ServerKind::Model);
    let a = shared.join(2, "driver");
    let b = shared.join(3, "other");
    assert_eq!(shared.server.live(), vec![a.generation(), b.generation()]);

    let mut config = ServerConfig::new(address(ServerKind::Model), Clients::Any);
    config.policy = Policy::Shared { max: 1 };
    let mut full = Rig::with(config);
    full.join(2, "driver");
    let config = full.client_config("other");
    let mut third = full.dial(3, config).0.expect("handshake");
    let hello = third.hello(full.now).expect("hello");
    let (_, got) = full.send(&hello.message);
    assert!(matches!(
        third.open(got.messages[0].clone(), full.now),
        Err(ChannelError::Refused(err)) if err.status == CtlStatus::Busy
    ));
}

#[test]
fn a_server_refuses_a_key_it_does_not_accept() {
    let config = ServerConfig::new(
        address(ServerKind::Env),
        Clients::Only(vec![*keypair(2).public()]),
    );
    let mut rig = Rig::with(config);
    rig.join(2, "driver");
    let config = rig.client_config("driver");
    match rig.dial(3, config).0 {
        Err(ChannelError::Refused(err)) => assert_eq!(err.status, CtlStatus::Unauthenticated),
        other => panic!("{other:?}"),
    }
}

#[test]
fn the_server_bounds_its_candidates_and_drops_the_oldest() {
    let mut rig = Rig::new(ServerKind::Env);
    let config = rig.client_config("driver");
    let (first, _) = rig.dial_with(100, 2, config.clone());
    let mut first = first.expect("joined");
    for draw in 0..DEFAULT_CANDIDATES as u8 {
        rig.dial_with(101 + draw, 2, config.clone())
            .0
            .expect("joined");
    }
    assert_eq!(rig.server.candidates(), DEFAULT_CANDIDATES);
    assert_eq!(rig.server.counters().candidates_evicted, 1);
    let hello = first.hello(rig.now).expect("hello");
    let (_, got) = rig.send(&hello.message);
    assert!(got.finished);
    let [hint] = got.messages.as_slice() else {
        panic!("one hint: {got:?}");
    };
    assert!(matches!(
        first.open(hint.clone(), rig.now),
        Err(ChannelError::Open(_))
    ));
    let hint = read_retry_hint(hint).expect("the hint to redial");
    assert_eq!(hint.status, CtlStatus::Expired);
    assert!(hint.message.contains("dial again"), "{hint:?}");
    assert_eq!(rig.server.counters().retry_hints, 1);
    assert_eq!(rig.server.counters().unknown_key, 0);

    let (_, again) = rig.send(&hello.message);
    assert!(again.finished && again.messages.is_empty(), "one hint each");
    assert_eq!(rig.server.counters().unknown_key, 1);
    assert_eq!(rig.server.counters().retry_hints, 1);
}

#[test]
fn only_a_hello_under_an_evicted_candidate_is_hinted_and_a_redial_joins() {
    let mut config = ServerConfig::new(address(ServerKind::Model), Clients::Any);
    config.candidates = 1;
    let mut rig = Rig::with(config);
    let mut evicted = rig.dial(2, rig.client_config("a")).0.expect("handshake");
    let mut holder = rig.dial(3, rig.client_config("b")).0.expect("handshake");
    assert_eq!(rig.server.counters().candidates_evicted, 1);
    let request = evicted.seal_bytes(Kind::ChannelRequest, b"not a hello");
    let (_, got) = rig.send(&request);
    assert!(got.finished && got.messages.is_empty(), "{got:?}");
    let hello = evicted.hello(rig.now).expect("hello");
    let (_, got) = rig.send(&hello.message);
    assert_eq!(got.messages.len(), 1);
    assert!(read_retry_hint(&got.messages[0]).is_some());

    let hello = holder.hello(rig.now).expect("hello");
    let (_, got) = rig.send(&hello.message);
    assert_eq!(
        rig.take(&mut holder, &got),
        vec![Incoming::Welcome {
            generation: holder.generation()
        }]
    );
    let redialled = rig.join(2, "a");
    assert_eq!(
        rig.server.live(),
        vec![holder.generation(), redialled.generation()]
    );
}

#[test]
fn a_shared_server_holds_four_handshakes_for_each_connection_it_may_hold() {
    let env = ServerConfig::new(address(ServerKind::Env), Clients::Any);
    assert_eq!(env.candidates, DEFAULT_CANDIDATES);
    let model = ServerConfig::new(address(ServerKind::Model), Clients::Any);
    assert_eq!(model.candidates, 4 * DEFAULT_MAX_SHARED);
    assert_eq!(Policy::Shared { max: 1 }.candidates(), DEFAULT_CANDIDATES);
    assert_eq!(
        Policy::Shared { max: usize::MAX }.candidates(),
        MAX_CANDIDATES
    );
}

#[test]
fn a_client_reads_only_a_small_expired_refusal_as_the_hint_to_redial() {
    let hint = retry_hint(&pid("policy"));
    assert_eq!(
        read_retry_hint(&hint).map(|h| h.status),
        Some(CtlStatus::Expired)
    );
    let busy = codec::encode_handshake_reply(&Err(CtlError::new(CtlStatus::Busy, "busy")));
    assert!(read_retry_hint(&busy).is_none());
    let noise = codec::encode_handshake_reply(&Ok(vec![1; 48]));
    assert!(read_retry_hint(&noise).is_none());
    let long = codec::encode_handshake_reply(&Err(CtlError::new(
        CtlStatus::Expired,
        "x".repeat(2 * MAX_HINT_BYTES),
    )));
    assert!(read_retry_hint(&long).is_none());
    assert!(read_retry_hint(b"\xff\xff").is_none());
}

#[test]
fn a_replayed_msg1_neither_spends_ids_nor_evicts_a_pending_candidate() {
    let mut rig = Rig::new(ServerKind::Env);
    let config = rig.client_config("driver");
    let mut pending = rig.dial(2, config).0.expect("handshake");
    let other = rig.client_config("other");
    let (handshake, msg1) = ClientHandshake::start(
        &mut TestRng::new(3),
        &keypair(3),
        keypair(1).public(),
        other,
    )
    .expect("start");
    let first = rig.server.handshake(&mut rig.rng, &msg1, rig.now);
    for _ in 0..2 * DEFAULT_CANDIDATES {
        rig.now += 1;
        let again = rig.server.handshake(&mut rig.rng, &msg1, rig.now);
        assert_eq!(again, first, "the same answer, no new candidate");
    }
    assert_eq!(rig.server.candidates(), 2);
    assert_eq!(rig.server.counters().candidates_evicted, 0);
    handshake
        .finish(&first.reply, rig.now)
        .expect("the answer still joins");
    let hello = pending.hello(rig.now).expect("hello");
    let (events, got) = rig.send(&hello.message);
    assert!(
        events
            .iter()
            .any(|e| matches!(e, ServerEvent::Opened { .. }))
    );
    assert_eq!(
        rig.take(&mut pending, &got),
        vec![Incoming::Welcome { generation: 1 }]
    );
    let config = rig.client_config("third");
    assert_eq!(rig.dial(4, config).0.expect("handshake").generation(), 3);

    rig.now += DEFAULT_HANDSHAKE_TIMEOUT_NS - 2 * DEFAULT_CANDIDATES as u64;
    rig.server.tick(rig.now);
    assert_eq!(
        rig.server.candidates(),
        1,
        "a replay does not extend its candidate"
    );
}

#[test]
fn an_older_pending_candidate_never_opens_once_a_newer_one_of_the_client_is_live() {
    for end in [false, true] {
        let mut rig = Rig::new(ServerKind::Env);
        let config = rig.client_config("driver");
        let mut older = rig.dial_with(20, 2, config.clone()).0.expect("handshake");
        let mut newer = rig.dial_with(21, 2, config).0.expect("handshake");
        let hello = newer.hello(rig.now).expect("hello");
        let (_, got) = rig.send(&hello.message);
        rig.take(&mut newer, &got);
        assert_eq!(rig.server.live(), vec![2]);
        assert_eq!(rig.server.candidates(), 0, "the older candidate is dropped");
        if end {
            rig.server.peer_lost(2);
        }
        let hello = older.hello(rig.now).expect("hello");
        let (events, got) = rig.send(&hello.message);
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, ServerEvent::Opened { .. } | ServerEvent::Ended { .. })),
            "{events:?}"
        );
        assert!(got.finished && got.messages.is_empty());
    }

    let mut rig = Rig::new(ServerKind::Env);
    let config = rig.client_config("driver");
    let mut older = rig.dial_with(20, 2, config.clone()).0.expect("handshake");
    let mut newer = rig.dial_with(21, 2, config).0.expect("handshake");
    let hello = older.hello(rig.now).expect("hello");
    let (_, got) = rig.send(&hello.message);
    rig.take(&mut older, &got);
    let hello = newer.hello(rig.now).expect("hello");
    let (events, got) = rig.send(&hello.message);
    assert_eq!(
        ended(&events),
        vec![(1, EndReason::Superseded(2), Vec::new())]
    );
    rig.take(&mut newer, &got);
    assert_eq!(rig.server.live(), vec![2]);
}

#[test]
fn an_identity_is_a_key_and_a_name() {
    let mut rig = Rig::new(ServerKind::Env);
    let _driver = rig.join(2, "driver");
    for (key, name) in [(2, "second-driver"), (3, "driver")] {
        let config = rig.client_config(name);
        let mut other = rig.dial_with(30, key, config).0.expect("handshake");
        let hello = other.hello(rig.now).expect("hello");
        let (events, got) = rig.send(&hello.message);
        assert!(ended(&events).is_empty(), "{events:?}");
        match other.open(got.messages[0].clone(), rig.now) {
            Err(ChannelError::Refused(err)) => assert_eq!(err.status, CtlStatus::Busy),
            other => panic!("{other:?}"),
        }
        assert_eq!(rig.server.live(), vec![1]);
    }

    let mut shared = Rig::new(ServerKind::Model);
    let a = shared.join(2, "driver");
    let config = shared.client_config("driver");
    let mut b = shared.dial_with(31, 2, config).0.expect("handshake");
    let hello = b.hello(shared.now).expect("hello");
    let (events, got) = shared.send(&hello.message);
    assert!(ended(&events).is_empty());
    shared.take(&mut b, &got);
    assert_eq!(shared.server.live(), vec![a.generation(), b.generation()]);
}

#[test]
fn a_server_refuses_a_hello_lacking_a_feature_the_server_requires() {
    let mut config = ServerConfig::new(address(ServerKind::Env), Clients::Any);
    config.requires = vec!["frame.fixed".into()];
    config.supports = vec!["frame.fixed".into()];
    let mut rig = Rig::with(config);
    let mut config = rig.client_config("driver");
    config.supports = vec!["frame.fixed".into()];
    let mut client = rig.dial(2, config).0.expect("handshake");
    let bare = client.seal_raw(&crate::wire::channel::ChannelRequest::new(
        1,
        crate::wire::channel::ChannelOp::Hello(crate::wire::channel::ChannelHello {
            supports: Vec::new(),
            requires: Vec::new(),
            build: String::new(),
            pair_revision: crate::wire::version::PAIR_REVISION,
        }),
    ));
    let (_, got) = rig.send(&bare);
    let reply = client.open_raw(got.messages[0].clone());
    let err = reply.result.expect_err("refused");
    assert_eq!(err.status, CtlStatus::Incompatible);
    assert!(err.message.contains("frame.fixed"), "{}", err.message);
    assert!(rig.server.live().is_empty());
}

#[test]
fn a_pair_ignores_the_session_wire_revision_on_both_sides() {
    for revision in [0, WIRE_REVISION + 1] {
        let mut rig = Rig::new(ServerKind::Env);
        let config = rig.client_config("driver");
        let (handshake, msg1) = ClientHandshake::start(
            &mut TestRng::new(2),
            &keypair(2),
            keypair(1).public(),
            config,
        )
        .expect("start");
        let mut request = codec::decode_channel_handshake(&msg1).expect("decode");
        request.wire_revision = revision;
        let answer = rig.server.handshake(
            &mut rig.rng,
            &codec::encode_channel_handshake(&request),
            rig.now,
        );
        assert_eq!(answer.result, Ok(1), "{revision}");
        handshake.finish(&answer.reply, rig.now).expect("joins");
        let config = ClientConfig::new(address(ServerKind::Env), pid("driver"));
        accepted_by_hand(config, |a| a.wire_revision = revision).expect("accepts");
    }
}

fn refused_at_handshake(rig: &mut Rig, request: &ChannelHandshake) -> CtlError {
    let answer = rig.server.handshake(
        &mut rig.rng,
        &codec::encode_channel_handshake(request),
        rig.now,
    );
    let err = answer.result.expect_err("refused");
    assert_eq!(
        codec::decode_handshake_reply(&answer.reply).expect("decode"),
        Err(err.clone())
    );
    err
}

#[test]
fn a_server_refuses_another_profile_or_pair_revision_naming_both() {
    let mut rig = Rig::new(ServerKind::Env);
    let config = rig.client_config("driver");
    let (_, msg1) = ClientHandshake::start(
        &mut TestRng::new(2),
        &keypair(2),
        keypair(1).public(),
        config,
    )
    .expect("start");
    let request = codec::decode_channel_handshake(&msg1).expect("decode");
    let session = ChannelHandshake {
        profile: Profile::Session,
        ..request.clone()
    };
    let err = refused_at_handshake(&mut rig, &session);
    assert_eq!(err.status, CtlStatus::Incompatible);
    assert!(
        err.message.contains("(an env) is served here"),
        "{}",
        err.message
    );
    let later = ChannelHandshake {
        pair_revision: PAIR_REVISION + 1,
        ..request
    };
    let err = refused_at_handshake(&mut rig, &later);
    assert_eq!(err.status, CtlStatus::Incompatible);
    assert!(
        err.message
            .contains(&format!("pair revision {}", PAIR_REVISION + 1))
            && err
                .message
                .contains(&format!("pair revision {PAIR_REVISION}")),
        "{}",
        err.message
    );
    assert_eq!(rig.server.candidates(), 0);
}

#[test]
fn a_server_refuses_a_hello_requiring_a_feature_it_lacks() {
    let mut rig = Rig::new(ServerKind::Env);
    let config = rig.client_config("driver");
    let mut client = rig.dial(2, config).0.expect("joined");
    client.hello_mut().requires = vec!["stream.chunks".into()];
    let hello = client.hello(rig.now).expect("hello");
    let (_, got) = rig.send(&hello.message);
    match client.open(got.messages[0].clone(), rig.now) {
        Err(ChannelError::Refused(err)) => {
            assert_eq!(err.status, CtlStatus::Incompatible);
            assert!(err.message.contains("stream.chunks"), "{}", err.message);
        }
        other => panic!("{other:?}"),
    }
    assert!(rig.server.live().is_empty());
}

pub(super) fn accepted_by_hand(
    config: ClientConfig,
    change: impl FnOnce(&mut ChannelAccept),
) -> Result<ChannelClient, ChannelError> {
    let server = keypair(1);
    let (handshake, msg1) = ClientHandshake::start(
        &mut TestRng::new(2),
        &keypair(2),
        server.public(),
        config.clone(),
    )
    .expect("start");
    let request = codec::decode_channel_handshake(&msg1).expect("decode");
    let suite = config.chosen().expect("a chosen suite");
    let prologue = config
        .address
        .prologue(&config.name, suite.id(), &config.suites.ids())
        .expect("prologue");
    let responder = IkResponder::read_request_suite(
        suite,
        &mut TestRng::new(3),
        &server,
        &prologue,
        &request.noise,
    )
    .expect("msg 1");
    let mut accept = ChannelAccept {
        profile: Profile::Pair,
        server_kind: Some(config.address.kind),
        generation: 1,
        up_key_id: 1,
        down_key_id: 2,
        security: Some(Security::Mac),
        limits: Some(DEFAULT_LIMITS),
        supports: Vec::new(),
        requires: Vec::new(),
        pair_revision: PAIR_REVISION,
        wire_revision: WIRE_REVISION,
        suites: vec![1],
    };
    change(&mut accept);
    let (msg2, _) = responder
        .accept(&codec::encode_channel_accept(&accept))
        .expect("msg 2");
    handshake.finish(&codec::encode_handshake_reply(&Ok(msg2)), 0)
}

fn incompatible(joined: Result<ChannelClient, ChannelError>) -> String {
    match joined {
        Err(ChannelError::Incompatible(why)) => why,
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_client_refuses_an_accept_failing_its_checks_naming_both_values() {
    let config = ClientConfig::new(address(ServerKind::Env), pid("driver"));
    assert!(accepted_by_hand(config.clone(), |_| {}).is_ok());
    let why = incompatible(accepted_by_hand(config.clone(), |a| {
        a.profile = Profile::Session
    }));
    assert!(why.contains("Session") && why.contains("Pair"), "{why}");
    let why = incompatible(accepted_by_hand(config.clone(), |a| {
        a.pair_revision = PAIR_REVISION + 1;
    }));
    assert!(
        why.contains(&format!("pair revision {}", PAIR_REVISION + 1))
            && why.contains(&format!("pair revision {PAIR_REVISION}")),
        "{why}"
    );
    let why = incompatible(accepted_by_hand(config.clone(), |a| {
        a.server_kind = Some(ServerKind::Model);
    }));
    assert!(
        why.contains("serves a model") && why.contains("dialled an env"),
        "{why}"
    );
    let why = incompatible(accepted_by_hand(config.clone(), |a| {
        a.requires = vec!["stream.chunks".into()];
    }));
    assert!(why.contains("stream.chunks"), "{why}");
    let why = incompatible(accepted_by_hand(config.clone(), |a| {
        a.limits = Some(ChannelLimits {
            idle_timeout_ms: MIN_IDLE_TIMEOUT_MS - 1,
            ..DEFAULT_LIMITS
        });
    }));
    assert!(why.contains("4999 ms"), "{why}");
    let mut strict = config;
    strict.min_security = Security::Seal;
    let why = incompatible(accepted_by_hand(strict.clone(), |_| {}));
    assert!(why.contains("MAC") && why.contains("SEAL"), "{why}");
    let mut supported = strict;
    supported.supports = vec!["stream.chunks".into()];
    let joined = accepted_by_hand(supported, |a| {
        a.security = Some(Security::Seal);
        a.requires = vec!["stream.chunks".into()];
    })
    .expect("a level above the minimum and a feature it has");
    assert_eq!(joined.accept().security, Some(Security::Seal));
}

#[test]
fn a_client_refuses_the_wrong_server_kind_and_a_level_under_its_minimum_from_a_real_server() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut config = rig.client_config("driver");
    config.address.kind = ServerKind::Model;
    let why = incompatible(rig.dial(2, config).0);
    assert!(
        why.contains("serves an env") && why.contains("dialled a model"),
        "{why}"
    );
    let mut config = rig.client_config("driver");
    config.min_security = Security::Seal;
    let why = incompatible(rig.dial(2, config).0);
    assert!(why.contains("MAC (integrity only)"), "{why}");
}

#[test]
fn a_session_handshake_and_a_pair_handshake_never_authenticate_with_each_other() {
    let server = keypair(1);
    let mut rig = Rig::new(ServerKind::Env);
    let address = address(ServerKind::Env);
    let (tenant, session) = (address.tenant.as_str(), address.session.to_string());

    let participant = Credential::local(&[9; 32], *server.public());
    let (_, request) = participant
        .start(&mut TestRng::new(4), tenant, &session, 7, &pid("driver"))
        .expect("start");
    let err = refused_at_handshake(
        &mut rig,
        &codec::decode_channel_handshake(&codec::encode_handshake_request(&request))
            .expect("decode"),
    );
    assert_eq!(
        err.status,
        CtlStatus::Incompatible,
        "no profile: a session handshake"
    );
    let posing = ChannelHandshake {
        client: request.participant.clone(),
        noise: request.noise.clone(),
        profile: Profile::Pair,
        pair_revision: PAIR_REVISION,
        wire_revision: WIRE_REVISION,
        server: None,
        suite: 1,
        offered_suites: vec![1],
    };
    let err = refused_at_handshake(&mut rig, &posing);
    assert_eq!(err.status, CtlStatus::Unauthenticated, "{}", err.message);

    let identity = HostIdentity::generate(&mut TestRng::new(5)).expect("identity");
    let mut host = HostAuth::new(&identity, tenant, &session, 7);
    host.enroll(*keypair(2).public(), "laptop");
    let config = ClientConfig::new(address.clone(), pid("driver"));
    let (_, msg1) = ClientHandshake::start(
        &mut TestRng::new(2),
        &keypair(2),
        identity.static_public(),
        config,
    )
    .expect("start");
    let request = codec::decode_handshake_request(&msg1).expect("a session host reads it");
    let err = host
        .handshake(
            &mut TestRng::new(6),
            &identity,
            &request,
            &Access::default(),
        )
        .expect_err("refused");
    assert_eq!(err.status, CtlStatus::Unauthenticated, "{}", err.message);

    let laptop = Credential::new(keypair(2), *identity.static_public());
    let (_, request) = laptop
        .start(&mut TestRng::new(2), tenant, &session, 7, &pid("driver"))
        .expect("start");
    assert!(
        host.handshake(
            &mut TestRng::new(6),
            &identity,
            &request,
            &Access::default()
        )
        .is_ok(),
        "the same keys join under the session's prologue"
    );
}

fn handshake_bytes(participant: &[u8], noise: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for (tag, field) in [(0x0a, participant), (0x12, noise)] {
        out.push(tag);
        let mut len = field.len();
        while len >= 0x80 {
            out.push((len as u8) | 0x80);
            len >>= 7;
        }
        out.push(len as u8);
        out.extend_from_slice(field);
    }
    out.extend([0x20, 2, 0x28, PAIR_REVISION as u8, 0x38, 1, 0x42, 1, 1]);
    out
}

#[test]
fn a_server_bounds_a_handshake_before_decoding_it_and_reflects_none_of_it() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut refused = |request: Vec<u8>| {
        let answer = rig.server.handshake(&mut rig.rng, &request, rig.now);
        answer.result.expect_err("refused")
    };
    let err = refused(handshake_bytes(
        b"driver",
        &[7; MAX_HANDSHAKE_REQUEST_BYTES],
    ));
    assert_eq!(err.status, CtlStatus::InvalidRequest);
    assert!(err.message.contains("16384"), "{}", err.message);

    let err = refused(handshake_bytes(b"driver", &[7; 97]));
    assert_eq!(err.status, CtlStatus::InvalidRequest);
    assert!(err.message.contains("97"), "{}", err.message);

    let err = refused(handshake_bytes(&[b'!'; 300], &[7; 96]));
    assert_eq!(err.status, CtlStatus::InvalidRequest);
    assert!(
        !err.message.contains("!!") && err.message.len() < 100,
        "{}",
        err.message
    );
    assert_eq!(rig.server.candidates(), 0);
}

#[test]
fn a_client_bounds_the_handshake_reply_before_decoding_it() {
    let rig = Rig::new(ServerKind::Env);
    let (handshake, _) = ClientHandshake::start(
        &mut TestRng::new(2),
        &keypair(2),
        keypair(1).public(),
        rig.client_config("driver"),
    )
    .expect("start");
    let reply = codec::encode_handshake_reply(&Err(CtlError::new(
        CtlStatus::Busy,
        "x".repeat(MAX_HANDSHAKE_REPLY_BYTES),
    )));
    assert!(matches!(
        handshake.finish(&reply, 0),
        Err(ChannelError::Wire(_))
    ));
}

#[test]
fn a_server_refuses_a_hello_of_another_pair_revision_naming_both() {
    let mut rig = Rig::new(ServerKind::Env);
    let config = rig.client_config("driver");
    let mut client = rig.dial(2, config).0.expect("handshake");
    let hello = client.seal_raw(&crate::wire::channel::ChannelRequest::new(
        1,
        crate::wire::channel::ChannelOp::Hello(crate::wire::channel::ChannelHello {
            pair_revision: PAIR_REVISION + 1,
            ..crate::wire::channel::ChannelHello::default()
        }),
    ));
    let (events, got) = rig.send(&hello);
    assert!(runs(&events).is_empty());
    let err = client
        .open_raw(got.messages[0].clone())
        .result
        .expect_err("refused");
    assert_eq!(err.status, CtlStatus::Incompatible);
    assert!(
        err.message
            .contains(&format!("pair revision {}", PAIR_REVISION + 1))
            && err
                .message
                .contains(&format!("pair revision {PAIR_REVISION}")),
        "{}",
        err.message
    );
    assert!(rig.server.live().is_empty());
}

#[test]
fn a_server_refuses_a_handshake_for_another_server_before_any_key_exchange() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut elsewhere = rig.client_config("driver");
    elsewhere.address.server = pid("policy");
    let (_, msg1) = ClientHandshake::start(
        &mut TestRng::new(2),
        &keypair(2),
        keypair(1).public(),
        elsewhere,
    )
    .expect("start");
    assert_eq!(
        codec::decode_channel_handshake(&msg1)
            .expect("decode")
            .server,
        Some(pid("policy"))
    );
    let answer = rig.server.handshake(&mut rig.rng, &msg1, rig.now);
    let err = answer.result.expect_err("refused");
    assert_eq!(err.status, CtlStatus::Unauthenticated);
    assert!(
        err.message.contains("this is cartpole, not policy")
            && err.message.contains("names another server"),
        "{}",
        err.message
    );
    assert_eq!(
        codec::decode_handshake_reply(&answer.reply).expect("decode"),
        Err(err)
    );
    let counters = rig.server.counters();
    assert_eq!((counters.elsewhere, counters.refused_handshakes), (1, 0));
    assert_eq!(rig.server.candidates(), 0);

    let config = rig.client_config("driver");
    let (_, msg1) = ClientHandshake::start(
        &mut TestRng::new(3),
        &keypair(3),
        keypair(1).public(),
        config,
    )
    .expect("start");
    let mut unnamed = codec::decode_channel_handshake(&msg1).expect("decode");
    assert_eq!(unnamed.server, Some(pid("cartpole")));
    unnamed.server = None;
    let answer = rig.server.handshake(
        &mut rig.rng,
        &codec::encode_channel_handshake(&unnamed),
        rig.now,
    );
    assert!(answer.result.is_ok(), "{:?}", answer.result);
}

#[test]
fn a_client_refuses_a_server_lacking_a_feature_it_requires_and_ignores_ones_it_does_not_know() {
    use crate::wire::version::{PAIR_ENV_DESCRIBE, pair_client_features, pair_server_features};
    let mut config = ClientConfig::new(address(ServerKind::Env), pid("driver"));
    config.supports = pair_client_features();
    config.requires = vec![PAIR_ENV_DESCRIBE.to_string(), "stream.exchange".to_string()];
    let err = accepted_by_hand(config.clone(), |a| {
        a.supports = pair_server_features(ServerKind::Env);
    })
    .expect_err("refused");
    assert!(
        matches!(&err, ChannelError::Incompatible(why) if why.contains("\"stream.exchange\"") && !why.contains("[\"env.describe\", \"stream")),
        "{err:?}"
    );

    config.requires = vec![PAIR_ENV_DESCRIBE.to_string()];
    accepted_by_hand(config.clone(), |a| {
        a.supports = pair_server_features(ServerKind::Env);
        a.supports.push("later.feature".into());
    })
    .expect("an unknown feature is ignored");
    let err = accepted_by_hand(config, |a| {
        a.supports = pair_server_features(ServerKind::Model);
    })
    .expect_err("a model has no env describe");
    assert!(
        matches!(&err, ChannelError::Incompatible(why) if why.contains(PAIR_ENV_DESCRIBE)),
        "{err:?}"
    );
}
