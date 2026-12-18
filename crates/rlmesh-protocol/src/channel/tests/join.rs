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
    let (first, _) = rig.dial(2, config.clone());
    let mut first = first.expect("joined");
    for _ in 0..DEFAULT_CANDIDATES {
        rig.dial(2, config.clone()).0.expect("joined");
    }
    assert_eq!(rig.server.candidates(), DEFAULT_CANDIDATES);
    assert_eq!(rig.server.counters().candidates_evicted, 1);
    let hello = first.hello(rig.now).expect("hello");
    let (_, got) = rig.send(&hello.message);
    assert!(got.finished && got.messages.is_empty());
    assert_eq!(rig.server.counters().unknown_key, 1);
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
    assert!(err.message.contains("Session"), "{}", err.message);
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
    let mut config = rig.client_config("driver");
    config.requires = vec!["stream.chunks".into()];
    let mut client = rig.dial(2, config).0.expect("joined");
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

fn accepted_by_hand(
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
    let prologue = config.address.prologue(&config.name).expect("prologue");
    let responder =
        IkResponder::read_request(&mut TestRng::new(3), &server, &prologue, &request.noise)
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
    out.extend([0x20, 2, 0x28, PAIR_REVISION as u8]);
    out
}

#[test]
fn a_server_bounds_a_handshake_before_decoding_it_and_reflects_none_of_it() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut refused = |request: Vec<u8>| {
        let answer = rig.server.handshake(&mut rig.rng, &request, rig.now);
        answer.result.expect_err("refused")
    };
    let err = refused(handshake_bytes(b"driver", &[7; 4096]));
    assert_eq!(err.status, CtlStatus::InvalidRequest);
    assert!(err.message.contains("512"), "{}", err.message);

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
