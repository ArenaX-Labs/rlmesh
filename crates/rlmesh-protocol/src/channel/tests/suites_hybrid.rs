use super::*;
use crate::crypto::suite::{self, CLASSICAL_ID, HYBRID_EXPERIMENTAL_ID, Suite, Suites};
use crate::wire::channel::ChannelAccept;
use crate::wire::codec;

const HYBRID: Suite = Suite::HybridMlKem768Experimental;

fn both() -> Suites {
    Suites::new([Suite::Classical, HYBRID]).expect("suites")
}

fn only(suite: Suite) -> Suites {
    Suites::new([suite]).expect("suites")
}

fn rig(allowed: Suites) -> Rig {
    let mut config = ServerConfig::new(address(ServerKind::Env), Clients::Any);
    config.suites = allowed;
    config.security = crate::crypto::Security::Seal;
    Rig::with(config)
}

fn client(rig: &Rig, allowed: Suites, guess: Option<Suite>) -> ClientConfig {
    let mut config = rig.client_config("driver");
    config.suites = allowed;
    config.suite = guess;
    config.min_security = crate::crypto::Security::Seal;
    config
}

/// Dials as a client would: once, then once more with the suite a refusal points to.
fn dial_with_one_redial(
    rig: &mut Rig,
    config: ClientConfig,
) -> Result<ChannelClient, ChannelError> {
    let start = |config: ClientConfig| {
        ClientHandshake::start(
            &mut TestRng::new(2),
            &keypair(2),
            keypair(1).public(),
            config,
        )
        .expect("start")
    };
    let (handshake, msg1) = start(config.clone());
    let answer = rig.server.handshake(&mut rig.rng, &msg1, rig.now);
    match handshake.redial_suite(&answer.reply) {
        Some(next) => {
            let (handshake, msg1) = start(ClientConfig {
                suite: Some(next),
                ..config
            });
            let answer = rig.server.handshake(&mut rig.rng, &msg1, rig.now);
            handshake.finish(&answer.reply, rig.now)
        }
        None => handshake.finish(&answer.reply, rig.now),
    }
}

#[test]
fn peers_allowing_the_hybrid_suite_settle_on_it_by_rank() {
    let mut rig = rig(both());
    let config = client(&rig, both(), None);
    let joined = rig.dial(2, config).0.expect("joined");
    assert_eq!(joined.suite(), HYBRID);
    assert_eq!(
        joined.accept().suites,
        [CLASSICAL_ID, HYBRID_EXPERIMENTAL_ID]
    );
    assert!(HYBRID.rank() > Suite::Classical.rank());
}

#[test]
fn a_hybrid_guess_at_a_classical_server_is_refused_and_one_redial_lands_on_classical() {
    let mut rig = rig(Suites::default());
    let config = client(&rig, both(), None);
    let joined = dial_with_one_redial(&mut rig, config).expect("joined");
    assert_eq!(joined.suite(), Suite::Classical, "the server allows fewer");
}

#[test]
fn a_classical_guess_at_a_hybrid_server_is_refused_and_one_redial_lands_on_hybrid() {
    let mut rig = rig(both());
    let config = client(&rig, both(), Some(Suite::Classical));
    let (handshake, msg1) = ClientHandshake::start(
        &mut TestRng::new(2),
        &keypair(2),
        keypair(1).public(),
        config.clone(),
    )
    .expect("start");
    let answer = rig.server.handshake(&mut rig.rng, &msg1, rig.now);
    let err = answer.result.clone().expect_err("refused");
    assert_eq!(err.status, CtlStatus::Incompatible);
    assert!(
        err.message.contains("best both allow is x25519-mlkem768"),
        "{}",
        err.message
    );
    assert_eq!(handshake.redial_suite(&answer.reply), Some(HYBRID));
    assert_eq!(
        dial_with_one_redial(&mut rig, config)
            .expect("joined")
            .suite(),
        HYBRID
    );
}

#[test]
fn a_forged_refusal_steering_a_hybrid_pair_to_classical_ends_in_failure() {
    let mut rig = rig(both());
    let config = client(&rig, both(), None);
    let (handshake, _) = ClientHandshake::start(
        &mut TestRng::new(2),
        &keypair(2),
        keypair(1).public(),
        config.clone(),
    )
    .expect("start");
    let forged = codec::encode_handshake_refusal_with_suites(
        &CtlError::new(CtlStatus::Incompatible, "this server allows classical only"),
        &[CLASSICAL_ID],
    );
    let steered = handshake
        .redial_suite(&forged)
        .expect("a hint is followed once");
    assert_eq!(steered, Suite::Classical);
    let (_, msg1) = ClientHandshake::start(
        &mut TestRng::new(3),
        &keypair(2),
        keypair(1).public(),
        ClientConfig {
            suite: Some(steered),
            ..config
        },
    )
    .expect("start");
    let answer = rig.server.handshake(&mut rig.rng, &msg1, rig.now);
    let err = answer
        .result
        .expect_err("the real server refuses the weaker suite");
    assert_eq!(err.status, CtlStatus::Incompatible);
    assert_eq!(rig.server.candidates(), 0);
}

#[test]
fn a_server_requiring_the_hybrid_suite_refuses_a_classical_only_client_by_name() {
    let mut rig = rig(only(HYBRID));
    let config = client(&rig, Suites::default(), None);
    let err = dial_with_one_redial(&mut rig, config).expect_err("refused");
    match err {
        ChannelError::Refused(refusal) => {
            assert_eq!(refusal.status, CtlStatus::Incompatible);
            assert!(
                refusal.message.contains("share none"),
                "{}",
                refusal.message
            );
            assert!(
                refusal
                    .message
                    .contains("allows [x25519-mlkem768-hfs-experimental]"),
                "{}",
                refusal.message
            );
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_client_requiring_the_hybrid_suite_is_refused_by_a_classical_only_server_by_name() {
    let mut rig = rig(Suites::default());
    let config = client(&rig, only(HYBRID), None);
    match dial_with_one_redial(&mut rig, config).expect_err("refused") {
        ChannelError::Refused(refusal) => {
            assert_eq!(refusal.status, CtlStatus::Incompatible);
            assert!(
                refusal.message.contains("allows [classical]"),
                "{}",
                refusal.message
            );
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_hybrid_client_refuses_an_accept_that_shows_classical_was_steered() {
    let rig = rig(both());
    let config = client(&rig, both(), Some(Suite::Classical));
    let joined = super::join::accepted_by_hand(config, |accept: &mut ChannelAccept| {
        accept.suites = vec![CLASSICAL_ID, HYBRID_EXPERIMENTAL_ID];
        accept.security = Some(crate::crypto::Security::Seal);
    });
    match joined {
        Err(ChannelError::Incompatible(why)) => {
            assert!(why.contains("steered"), "{why}");
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_hybrid_msg1_replayed_under_the_classical_id_is_refused_by_its_length() {
    let mut rig = rig(both());
    let config = client(&rig, both(), None);
    let (_, msg1) = ClientHandshake::start(
        &mut TestRng::new(2),
        &keypair(2),
        keypair(1).public(),
        config,
    )
    .expect("start");
    let mut replay = codec::decode_channel_handshake(&msg1).expect("decode");
    assert_eq!(replay.noise.len(), 1296);
    replay.suite = CLASSICAL_ID;
    replay.offered_suites = vec![CLASSICAL_ID];
    let answer = rig.server.handshake(
        &mut rig.rng,
        &codec::encode_channel_handshake(&replay),
        rig.now,
    );
    let err = answer.result.expect_err("refused");
    assert!(
        err.message.contains("a classical msg 1 is 96"),
        "{}",
        err.message
    );
}

#[test]
fn a_hybrid_only_list_with_integrity_payloads_needs_the_explicit_override() {
    let pq = only(HYBRID);
    assert!(pq.requires_post_quantum());
    assert!(suite::check_policy(&pq, false, false).is_err());
    assert_eq!(suite::check_policy(&pq, false, true), Ok(()));
    assert_eq!(suite::check_policy(&pq, true, false), Ok(()));
    assert_eq!(
        suite::check_policy(&both(), false, false),
        Ok(()),
        "classical is allowed"
    );
}

#[test]
fn an_experimental_hybrid_suite_is_never_in_a_default_list() {
    assert!(!Suites::default().contains(HYBRID));
    assert_eq!(HYBRID.stability(), crate::crypto::Stability::Experimental);
    assert!(HYBRID.id() >= 0x8000_0000);
    assert_eq!(
        Suites::parse("classical, x25519-mlkem768-hfs-experimental").expect("named"),
        both()
    );
}

#[test]
fn hybrid_only_cores_refuse_integrity_payloads_without_the_override() {
    let mut config = ServerConfig::new(address(ServerKind::Env), Clients::Any);
    config.suites = only(HYBRID);
    config.security = crate::crypto::Security::Mac;
    assert!(config.check().is_err());
    let mut server_rig = Rig::with(config.clone());
    let client_config = client(&server_rig, both(), Some(HYBRID));
    let (_, msg1) = ClientHandshake::start(
        &mut TestRng::new(2),
        &keypair(2),
        keypair(1).public(),
        client_config,
    )
    .expect("start");
    let answer = server_rig
        .server
        .handshake(&mut server_rig.rng, &msg1, server_rig.now);
    assert_eq!(
        answer.result.expect_err("refused").status,
        CtlStatus::Unsupported
    );
    config.post_quantum_integrity = true;
    assert_eq!(config.check(), Ok(()));

    let rig = rig(both());
    let mut dial = client(&rig, only(HYBRID), None);
    dial.min_security = crate::crypto::Security::Mac;
    assert!(matches!(dial.chosen(), Err(ChannelError::Incompatible(_))));
    dial.post_quantum_integrity = true;
    assert_eq!(dial.chosen().expect("allowed"), HYBRID);
}

#[test]
fn a_hybrid_guess_outside_the_clients_own_list_never_starts() {
    let rig = rig(both());
    let config = client(&rig, Suites::default(), Some(HYBRID));
    assert!(
        matches!(config.chosen(), Err(ChannelError::Incompatible(why)) if why.contains("leave out"))
    );
    assert!(matches!(
        ClientHandshake::start(
            &mut TestRng::new(2),
            &keypair(2),
            keypair(1).public(),
            config
        ),
        Err(ChannelError::Incompatible(_))
    ));
}

#[test]
fn only_a_refusal_over_suites_points_a_redial_at_another_suite() {
    let rig = rig(both());
    let config = client(&rig, both(), Some(HYBRID));
    let (handshake, _) = ClientHandshake::start(
        &mut TestRng::new(2),
        &keypair(2),
        keypair(1).public(),
        config,
    )
    .expect("start");
    let naming = |status: CtlStatus| {
        codec::encode_handshake_refusal_with_suites(&CtlError::new(status, "no"), &[CLASSICAL_ID])
    };
    assert_eq!(
        handshake.redial_suite(&naming(CtlStatus::Incompatible)),
        Some(Suite::Classical)
    );
    for status in [
        CtlStatus::Busy,
        CtlStatus::Unauthenticated,
        CtlStatus::Expired,
    ] {
        assert_eq!(handshake.redial_suite(&naming(status)), None, "{status:?}");
    }
}
