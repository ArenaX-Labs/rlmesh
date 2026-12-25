use super::*;
use crate::crypto::noise::Ephemeral;
use crate::crypto::sealed::{Kind, SealError};
use crate::crypto::testing::{Broken, TestRng};

fn keys() -> (StaticKeypair, StaticKeypair) {
    (
        StaticKeypair::from_private(&mut [1; 32]),
        StaticKeypair::from_private(&mut [2; 32]),
    )
}

fn prologue_for(participant: &str) -> Vec<u8> {
    prologue("acme", "demo", 9, participant).unwrap()
}

#[test]
fn prologue_is_the_exact_bytes() {
    let p = prologue("t", "ss", 0x0102, "p").unwrap();
    let mut want = vec![19, 0];
    want.extend_from_slice(b"rlmesh/v2 handshake");
    want.extend_from_slice(&[1, 0, b't', 2, 0, b's', b's']);
    want.extend_from_slice(&[2, 1, 0, 0, 0, 0, 0, 0]);
    want.extend_from_slice(&[1, 0, b'p']);
    assert_eq!(p, want);
    assert_eq!(prologue(&"x".repeat(65_536), "s", 0, "p"), Err(LpTooLong));
}

#[test]
fn completes_and_both_sides_talk() {
    let (participant, host) = keys();
    let p = prologue_for("arm");
    let (init, msg1) =
        IkInitiator::start(&mut TestRng::new(1), &participant, host.public(), &p).unwrap();
    assert_eq!(msg1.len(), Suite::Classical.msg1_len());
    let resp = IkResponder::read_request(&mut TestRng::new(2), &host, &p, &msg1).unwrap();
    assert_eq!(resp.initiator_static(), participant.public());
    let (msg2, host_keys) = resp.accept(b"accept").unwrap();
    assert_eq!(msg2.len(), Suite::Classical.msg2_overhead() + 6);
    let (accept, keys) = init.finish(&msg2).unwrap();
    assert_eq!(accept, b"accept");
    assert_eq!(keys.handshake_hash(), host_keys.handshake_hash());
    assert!(keys.up.ct_eq(&host_keys.up) && keys.down.ct_eq(&host_keys.down));
    assert!(!keys.up.ct_eq(&keys.down));

    let (mut p_tx, mut p_rx) = keys.into_participant(10, 11);
    let (mut h_tx, mut h_rx) = host_keys.into_host(10, 11);
    let ctl = "rlmesh/v2/acme/s/demo/ctl";
    let mut up = p_tx.seal(Kind::CtlRequest, ctl, b"attach").unwrap();
    assert_eq!(h_rx.open(ctl, &mut up).unwrap().body, b"attach");
    let mut down = h_tx.seal(Kind::CtlReply, ctl, b"ok").unwrap();
    assert_eq!(p_rx.open(ctl, &mut down).unwrap().body, b"ok");
    assert_eq!(
        p_tx.seal(Kind::CtlReply, ctl, b""),
        Err(SealError::WrongKind(Kind::CtlReply))
    );
    assert_eq!(
        h_tx.seal(Kind::CtlRequest, ctl, b""),
        Err(SealError::WrongKind(Kind::CtlRequest))
    );
    assert!(p_tx.seal(Kind::Heartbeat, ctl, b"").is_ok());
    assert!(h_tx.seal(Kind::HeartbeatEcho, ctl, b"").is_ok());
}

#[test]
fn the_wrong_prologue_fails() {
    let (participant, host) = keys();
    let (_, msg1) = IkInitiator::start(
        &mut TestRng::new(1),
        &participant,
        host.public(),
        &prologue_for("arm"),
    )
    .unwrap();
    for other in [
        prologue_for("arm2"),
        prologue("acme", "demo", 10, "arm").unwrap(),
    ] {
        assert_eq!(
            IkResponder::read_request(&mut TestRng::new(2), &host, &other, &msg1).unwrap_err(),
            HandshakeError::Rejected
        );
    }
}

#[test]
fn the_wrong_responder_static_fails() {
    let (participant, host) = keys();
    let impostor = StaticKeypair::from_private(&mut [3; 32]);
    let p = prologue_for("arm");
    let (_, msg1) =
        IkInitiator::start(&mut TestRng::new(1), &participant, host.public(), &p).unwrap();
    assert_eq!(
        IkResponder::read_request(&mut TestRng::new(2), &impostor, &p, &msg1).unwrap_err(),
        HandshakeError::Rejected
    );
    let (init, _) =
        IkInitiator::start(&mut TestRng::new(1), &participant, host.public(), &p).unwrap();
    let (_, msg1_imp) =
        IkInitiator::start(&mut TestRng::new(1), &participant, impostor.public(), &p).unwrap();
    let resp = IkResponder::read_request(&mut TestRng::new(2), &impostor, &p, &msg1_imp).unwrap();
    let (msg2, _) = resp.accept(b"").unwrap();
    assert_eq!(init.finish(&msg2).unwrap_err(), HandshakeError::Rejected);
}

#[test]
fn a_low_order_participant_static_is_refused() {
    let (_, host) = keys();
    let p = prologue_for("arm");
    let mut attacker = noise::testing::builder(Suite::Classical.noise(), [4; 32])
        .local_private_key(&noise::testing::MARKER)
        .and_then(|b| b.remote_public_key(host.public()))
        .and_then(|b| b.prologue(&p))
        .and_then(|b| b.build_initiator())
        .unwrap();
    let msg1 = noise::write(&mut attacker, &[], Suite::Classical.msg1_len()).unwrap();
    assert_eq!(
        &msg1[..32],
        &crate::crypto::StaticKeypair::from_private(&mut [4; 32]).public()[..]
    );
    assert_eq!(
        IkResponder::read_request(&mut TestRng::new(2), &host, &p, &msg1).unwrap_err(),
        HandshakeError::LowOrder
    );
}

#[test]
fn a_low_order_ephemeral_is_refused() {
    let (participant, host) = keys();
    let p = prologue_for("arm");
    let (_, mut msg1) =
        IkInitiator::start(&mut TestRng::new(1), &participant, host.public(), &p).unwrap();
    msg1[..32].fill(0);
    assert_eq!(
        IkResponder::read_request(&mut TestRng::new(2), &host, &p, &msg1).unwrap_err(),
        HandshakeError::LowOrder
    );
}

#[test]
fn tampered_messages_fail() {
    let (participant, host) = keys();
    let p = prologue_for("arm");
    let (init, msg1) =
        IkInitiator::start(&mut TestRng::new(1), &participant, host.public(), &p).unwrap();
    for at in [0, 40, msg1.len() - 1] {
        let mut bad = msg1.clone();
        bad[at] ^= 1;
        assert_eq!(
            IkResponder::read_request(&mut TestRng::new(2), &host, &p, &bad).unwrap_err(),
            HandshakeError::Rejected,
            "byte {at}"
        );
    }
    assert_eq!(
        IkResponder::read_request(&mut TestRng::new(2), &host, &p, &msg1[..50]).unwrap_err(),
        HandshakeError::Malformed
    );
    let resp = IkResponder::read_request(&mut TestRng::new(2), &host, &p, &msg1).unwrap();
    let (mut msg2, _) = resp.accept(b"accept").unwrap();
    let last = msg2.len() - 1;
    msg2[last] ^= 1;
    assert_eq!(init.finish(&msg2).unwrap_err(), HandshakeError::Rejected);
}

#[test]
fn rejects_a_payload_in_msg1() {
    let (participant, host) = keys();
    let p = prologue_for("arm");
    let ephemeral = Ephemeral::draw(&mut TestRng::new(1)).unwrap();
    let mut hs = noise::builder(Suite::Classical.noise(), &ephemeral)
        .unwrap()
        .local_private_key(participant.private())
        .and_then(|b| b.remote_public_key(host.public()))
        .and_then(|b| b.prologue(&p))
        .and_then(|b| b.build_initiator())
        .unwrap();
    let msg1 = noise::write(&mut hs, b"x", Suite::Classical.msg1_len()).unwrap();
    assert_eq!(
        IkResponder::read_request(&mut TestRng::new(2), &host, &p, &msg1).unwrap_err(),
        HandshakeError::UnexpectedPayload
    );
}

#[test]
fn a_failing_rng_fails_the_handshake() {
    let (participant, host) = keys();
    let p = prologue_for("arm");
    assert_eq!(
        IkInitiator::start(&mut Broken, &participant, host.public(), &p).unwrap_err(),
        HandshakeError::Rng
    );
}

#[test]
fn rejects_an_oversized_accept() {
    let (participant, host) = keys();
    let p = prologue_for("arm");
    let (_, msg1) =
        IkInitiator::start(&mut TestRng::new(1), &participant, host.public(), &p).unwrap();
    let resp = IkResponder::read_request(&mut TestRng::new(2), &host, &p, &msg1).unwrap();
    assert_eq!(
        resp.accept(&vec![0; 65_535]).unwrap_err(),
        HandshakeError::PayloadTooLong
    );
}

#[test]
fn handshake_state_never_prints_a_static_secret() {
    let (participant, host) = keys();
    let p = prologue_for("arm");
    let (init, msg1) =
        IkInitiator::start(&mut TestRng::new(1), &participant, host.public(), &p).unwrap();
    let resp = IkResponder::read_request(&mut TestRng::new(2), &host, &p, &msg1).unwrap();
    crate::crypto::assert_redacted(&init, &[1; 32]);
    crate::crypto::assert_redacted(&resp, &[2; 32]);
}

#[test]
fn the_pair_prologue_is_the_exact_bytes() {
    let p = pair_prologue("t", "ss", "env", "d", 1, &[1, 77]).unwrap();
    let mut want = vec![19, 0];
    want.extend_from_slice(b"rlmesh/v2 handshake");
    want.extend_from_slice(&[1, 0, b't', 2, 0, b's', b's']);
    want.extend_from_slice(&[4, 0, b'p', b'a', b'i', b'r']);
    want.extend_from_slice(&[3, 0, b'e', b'n', b'v', 1, 0, b'd']);
    want.extend_from_slice(&[4, 0, 1, 0, 0, 0]);
    want.extend_from_slice(&[8, 0, 1, 0, 0, 0, 77, 0, 0, 0]);
    assert_eq!(p, want);
    assert_eq!(
        pair_prologue("t", "s", &"x".repeat(65_536), "d", 1, &[1]),
        Err(LpTooLong)
    );
}

#[test]
fn pair_keys_carry_only_the_pair_kinds_at_the_accepted_level() {
    let (client, server) = keys();
    let p = pair_prologue("acme", "demo", "env", "driver", 1, &[1]).unwrap();
    let (init, msg1) =
        IkInitiator::start(&mut TestRng::new(1), &client, server.public(), &p).unwrap();
    let resp = IkResponder::read_request(&mut TestRng::new(2), &server, &p, &msg1).unwrap();
    let (msg2, server_keys) = resp.accept(b"").unwrap();
    let (_, client_keys) = init.finish(&msg2).unwrap();
    let (mut c_tx, mut c_rx) = client_keys.into_pair_client(3, 4, Security::Mac);
    let (mut s_tx, mut s_rx) = server_keys.into_pair_server(3, 4, Security::Mac);
    let key = "rlmesh/v2/acme/s/demo/l/env";
    let mut up = c_tx.seal(Kind::ChannelRequest, key, b"step").unwrap();
    let opened = s_rx.open(key, &mut up).unwrap();
    assert!(!opened.encrypted());
    let mut control = c_tx.seal(Kind::ChannelControl, key, b"hello").unwrap();
    assert!(s_rx.open(key, &mut control).unwrap().encrypted());
    let mut down = s_tx.seal(Kind::ChannelNotice, key, b"welcome").unwrap();
    assert!(c_rx.open(key, &mut down).unwrap().encrypted());
    assert_eq!(
        c_tx.seal(Kind::ChannelReply, key, b""),
        Err(SealError::WrongKind(Kind::ChannelReply))
    );
    assert_eq!(
        c_tx.seal(Kind::CtlRequest, key, b""),
        Err(SealError::WrongKind(Kind::CtlRequest))
    );
    assert_eq!(
        s_tx.seal(Kind::ChannelRequest, key, b""),
        Err(SealError::WrongKind(Kind::ChannelRequest))
    );
}
