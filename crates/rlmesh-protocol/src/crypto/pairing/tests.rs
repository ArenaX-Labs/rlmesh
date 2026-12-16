use super::*;
use crate::crypto::sealed::{Kind, OpenError, SealError};
use crate::crypto::testing::TestRng;

const PAIR: &str = "rlmeshd/pair";
const EXCHANGE: [u8; 16] = [0x5a; 16];

fn statics() -> (StaticKeypair, StaticKeypair) {
    (
        StaticKeypair::from_private(&mut [5; 32]),
        StaticKeypair::from_private(&mut [6; 32]),
    )
}

fn handshake() -> (PairLink, PairLink) {
    let (laptop, daemon) = statics();
    let (init, xx1) = PairInitiator::start(&mut TestRng::new(1), &laptop, &EXCHANGE).unwrap();
    assert_eq!(xx1.len(), XX1_LEN);
    let (resp, xx2) = PairResponder::start(&mut TestRng::new(2), &daemon, &EXCHANGE, &xx1).unwrap();
    assert_eq!(xx2.len(), XX2_LEN);
    let (l, xx3) = init.finish(&xx2).unwrap();
    assert_eq!(xx3.len(), XX3_LEN);
    let d = resp.finish(&xx3).unwrap();
    assert_eq!(l.remote_static(), daemon.public());
    assert_eq!(d.remote_static(), laptop.public());
    (l, d)
}

#[test]
fn the_prologue_binds_the_exchange() {
    let mut want = vec![14, 0];
    want.extend_from_slice(b"rlmesh/v2 pair");
    want.extend_from_slice(&EXCHANGE);
    assert_eq!(prologue(&EXCHANGE), want);

    let (laptop, daemon) = statics();
    let (init, xx1) = PairInitiator::start(&mut TestRng::new(1), &laptop, &EXCHANGE).unwrap();
    let (_, xx2) = PairResponder::start(&mut TestRng::new(2), &daemon, &[0; 16], &xx1).unwrap();
    assert_eq!(init.finish(&xx2).unwrap_err().1, HandshakeError::Rejected);
}

#[test]
fn pairs_and_both_sides_show_the_same_code() {
    let (mut l, mut d) = handshake();
    assert_eq!(l.handshake_hash(), d.handshake_hash());
    let h = *d.handshake_hash();

    let mut daemon = DaemonCommit::new(&mut TestRng::new(3), &h).unwrap();
    let mut commit = d
        .sender
        .seal(Kind::PairCommit, PAIR, daemon.commitment().unwrap())
        .unwrap();
    let c: [u8; 32] = l
        .receiver
        .open(PAIR, &mut commit)
        .unwrap()
        .body
        .try_into()
        .unwrap();

    let laptop = LaptopCommit::new(&mut TestRng::new(4), &h, &c).unwrap();
    let mut nonce = l
        .sender
        .seal(Kind::PairNonce, PAIR, laptop.nonce())
        .unwrap();
    let ni: [u8; 32] = d
        .receiver
        .open(PAIR, &mut nonce)
        .unwrap()
        .body
        .try_into()
        .unwrap();

    let (nr, daemon_sas) = daemon.reveal(&ni).unwrap();
    assert_eq!(
        daemon.reveal(&ni).unwrap().1,
        daemon_sas,
        "a retry gets the same answer"
    );
    let laptop_sas = laptop.check_reveal(&nr).unwrap();
    assert_eq!(laptop_sas, daemon_sas);
    assert!(laptop_sas.value() < 1_000_000);
    assert_eq!(laptop_sas.to_string().len(), 6);
}

#[test]
fn a_reveal_that_does_not_match_the_commitment_fails() {
    let h = [9u8; 32];
    let daemon = DaemonCommit::new(&mut TestRng::new(3), &h).unwrap();
    let c = *daemon.commitment().unwrap();
    let laptop = LaptopCommit::new(&mut TestRng::new(4), &h, &c).unwrap();
    let mut nr = daemon.nr;
    nr[31] ^= 1;
    assert_eq!(laptop.check_reveal(&nr), Err(PairingError::RevealMismatch));
    let other = LaptopCommit::new(&mut TestRng::new(4), &[8u8; 32], &c).unwrap();
    assert_eq!(
        other.check_reveal(&daemon.nr),
        Err(PairingError::RevealMismatch)
    );
    assert!(laptop.check_reveal(&daemon.nr).is_ok());
}

#[test]
fn a_changed_nonce_aborts_for_good() {
    let mut daemon = DaemonCommit::new(&mut TestRng::new(3), &[9u8; 32]).unwrap();
    daemon.reveal(&[1; 32]).unwrap();
    assert_eq!(daemon.reveal(&[2; 32]), Err(PairingError::NonceChanged));
    assert_eq!(
        daemon.reveal(&[1; 32]),
        Err(PairingError::Aborted),
        "even the first Ni"
    );
    assert_eq!(daemon.commitment(), Err(PairingError::Aborted));
}

#[test]
fn the_sas_is_the_documented_reduction() {
    assert_eq!(Sas(42).to_string(), "000042");
    let (h, ni, nr) = ([1u8; 32], [2u8; 32], [3u8; 32]);
    let digest = hash_labelled(SAS_LABEL, &[&h, &ni, &nr]).unwrap();
    let first = u64::from_le_bytes(digest[..8].try_into().unwrap());
    assert_eq!(u64::from(sas(&h, &ni, &nr).value()), first % 1_000_000);
}

#[test]
fn the_link_carries_pairing_kinds_only_one_way_per_key() {
    let (mut l, mut d) = handshake();
    for kind in [Kind::PairCommit, Kind::PairReveal] {
        assert_eq!(
            l.sender.seal(kind, PAIR, b"x"),
            Err(SealError::WrongKind(kind))
        );
    }
    assert_eq!(
        d.sender.seal(Kind::PairNonce, PAIR, b"x"),
        Err(SealError::WrongKind(Kind::PairNonce))
    );
    assert_eq!(
        l.sender.seal(Kind::CtlRequest, PAIR, b"x"),
        Err(SealError::WrongKind(Kind::CtlRequest))
    );
    let mut wait = l.sender.seal(Kind::PairWait, PAIR, b"").unwrap();
    assert_eq!(
        l.receiver.open(PAIR, &mut wait.clone()),
        Err(OpenError::WrongKey(LAPTOP_KEY_ID))
    );
    assert!(d.receiver.open(PAIR, &mut wait).is_ok());
}

#[test]
fn a_forged_xx3_leaves_the_daemon_ready_for_the_real_one() {
    let (laptop, daemon) = statics();
    let (init, xx1) = PairInitiator::start(&mut TestRng::new(1), &laptop, &EXCHANGE).unwrap();
    let (resp, xx2) = PairResponder::start(&mut TestRng::new(2), &daemon, &EXCHANGE, &xx1).unwrap();
    let (l, xx3) = init.finish(&xx2).unwrap();
    let mut garbage = xx3.clone();
    garbage[10] ^= 1;
    let (resp, err) = resp.finish(&garbage).unwrap_err();
    assert_eq!(err, HandshakeError::Rejected);
    let (resp, err) = resp.finish(&[0; 3]).unwrap_err();
    assert_eq!(err, HandshakeError::Malformed);
    let d = resp.finish(&xx3).unwrap();
    assert_eq!(d.handshake_hash(), l.handshake_hash());
}

#[test]
fn a_forged_xx2_leaves_the_laptop_ready_for_the_real_one() {
    let (laptop, daemon) = statics();
    let (init, xx1) = PairInitiator::start(&mut TestRng::new(1), &laptop, &EXCHANGE).unwrap();
    let (resp, xx2) = PairResponder::start(&mut TestRng::new(2), &daemon, &EXCHANGE, &xx1).unwrap();
    let mut garbage = xx2.clone();
    garbage[50] ^= 1;
    let (init, err) = init.finish(&garbage).unwrap_err();
    assert_eq!(err, HandshakeError::Rejected);
    let (l, xx3) = init.finish(&xx2).unwrap();
    assert_eq!(
        resp.finish(&xx3).unwrap().handshake_hash(),
        l.handshake_hash()
    );
}

#[test]
fn a_low_order_daemon_static_is_refused_by_the_laptop() {
    let (laptop, _) = statics();
    let (init, xx1) = PairInitiator::start(&mut TestRng::new(1), &laptop, &EXCHANGE).unwrap();
    let p = prologue(&EXCHANGE);
    let mut attacker = noise::testing::builder(PATTERN, [7; 32])
        .local_private_key(&noise::testing::MARKER)
        .and_then(|b| b.prologue(&p))
        .and_then(|b| b.build_responder())
        .unwrap();
    noise::read_empty(&mut attacker, &xx1).unwrap();
    let xx2 = noise::write(&mut attacker, &[], XX2_LEN).unwrap();
    assert_eq!(init.finish(&xx2).unwrap_err().1, HandshakeError::LowOrder);
}

#[test]
fn a_low_order_laptop_static_is_refused_by_the_daemon() {
    let (_, daemon) = statics();
    let p = prologue(&EXCHANGE);
    let mut attacker = noise::testing::builder(PATTERN, [7; 32])
        .local_private_key(&noise::testing::MARKER)
        .and_then(|b| b.prologue(&p))
        .and_then(|b| b.build_initiator())
        .unwrap();
    let xx1 = noise::write(&mut attacker, &[], XX1_LEN).unwrap();
    let (resp, xx2) = PairResponder::start(&mut TestRng::new(2), &daemon, &EXCHANGE, &xx1).unwrap();
    noise::read_empty(&mut attacker, &xx2).unwrap();
    let xx3 = noise::write(&mut attacker, &[], XX3_LEN).unwrap();
    assert_eq!(resp.finish(&xx3).unwrap_err().1, HandshakeError::LowOrder);
}

#[test]
fn pairing_state_never_prints_a_secret() {
    let (laptop, daemon) = statics();
    let (init, xx1) = PairInitiator::start(&mut TestRng::new(1), &laptop, &EXCHANGE).unwrap();
    let (resp, _) = PairResponder::start(&mut TestRng::new(2), &daemon, &EXCHANGE, &xx1).unwrap();
    crate::crypto::assert_redacted(&init, &[5; 32]);
    crate::crypto::assert_redacted(&resp, &[6; 32]);
    let (link, _) = handshake();
    crate::crypto::assert_redacted(&link, &[5; 32]);
    crate::crypto::assert_redacted(&link, &[6; 32]);
    let commit = DaemonCommit::new(&mut TestRng::new(3), link.handshake_hash()).unwrap();
    crate::crypto::assert_redacted(&commit, &commit.nr);
}
