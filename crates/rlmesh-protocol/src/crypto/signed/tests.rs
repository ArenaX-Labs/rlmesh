use super::*;

const STATE: &str = "rlmesh/v2/acme/s/demo/host/state";
const TICK: &str = "rlmesh/v2/acme/s/demo/host/tick";

#[test]
fn a_checker_verifies_and_the_receiver_takes_what_it_checked() {
    let mut tx = host();
    let mut rx = SignedReceiver::new(&tx.verifying_key(), 77).unwrap();
    let mut checker = rx.checker();
    let msg = tx
        .sign(SignedKind::AuthorityState, STATE, b"state")
        .unwrap();
    let checked = checker.check(STATE, msg).unwrap();
    let taken = rx.take(STATE, &checked).unwrap();
    assert_eq!(taken.body, b"state");
    assert_eq!(rx.last(SignedKind::AuthorityState), Some(1));
}

#[test]
fn a_checker_refuses_what_verify_refuses() {
    let mut tx = host();
    let rx = SignedReceiver::new(&tx.verifying_key(), 77).unwrap();
    let mut checker = rx.checker();
    let mut forged = tx
        .sign(SignedKind::AuthorityState, STATE, b"state")
        .unwrap();
    forged[HEADER_LEN] ^= 1;
    assert_eq!(checker.check(STATE, forged), Err(SignedError::BadSignature));
    let msg = tx
        .sign(SignedKind::AuthorityState, STATE, b"state")
        .unwrap();
    assert_eq!(
        checker.check(TICK, msg.clone()),
        Err(SignedError::BadSignature),
        "signed for another key expression"
    );
    checker.check(STATE, msg.clone()).unwrap();
    assert!(matches!(
        checker.check(STATE, msg),
        Err(SignedError::Stale(_))
    ));
}

#[test]
fn a_receiver_holds_a_checked_broadcast_to_its_key_instance_expression_and_floor() {
    let mut tx = host();
    let mut rx = SignedReceiver::new(&tx.verifying_key(), 77).unwrap();
    let mut checker = rx.checker();
    let msg = tx
        .sign(SignedKind::AuthorityState, STATE, b"state")
        .unwrap();
    let checked = checker.check(STATE, msg).unwrap();

    assert_eq!(rx.take(TICK, &checked), Err(SignedError::BadSignature));
    let other = SignedSender::new(&[9; 32], 7);
    let mut stranger = SignedReceiver::new(&other.verifying_key(), 7).unwrap();
    assert_eq!(
        stranger.take(STATE, &checked),
        Err(SignedError::BadSignature)
    );
    let mut restarted = SignedReceiver::new(&tx.verifying_key(), 99).unwrap();
    assert!(matches!(
        restarted.take(STATE, &checked),
        Err(SignedError::WrongInstance(_))
    ));

    rx.take(STATE, &checked).unwrap();
    assert!(matches!(
        rx.take(STATE, &checked),
        Err(SignedError::Stale(_))
    ));
}

fn host() -> SignedSender {
    SignedSender::new(&[3; 32], 77)
}

#[test]
fn verifies_and_counts_across_both_kinds() {
    let mut tx = host();
    let mut rx = SignedReceiver::new(&tx.verifying_key(), 77).unwrap();
    let a = tx
        .sign(SignedKind::AuthorityState, STATE, b"state")
        .unwrap();
    let b = tx.sign(SignedKind::VirtualTick, TICK, b"tick").unwrap();
    let v = rx.verify(STATE, &a).unwrap();
    assert_eq!(v.body, b"state");
    assert_eq!(v.header.seq, 1);
    assert_eq!(rx.verify(TICK, &b).unwrap().header.seq, 2);
    assert_eq!(rx.last(SignedKind::AuthorityState), Some(1));
}

#[test]
fn rejects_another_host_instance() {
    let mut tx = host();
    let mut rx = SignedReceiver::new(&tx.verifying_key(), 76).unwrap();
    let msg = tx.sign(SignedKind::AuthorityState, STATE, b"s").unwrap();
    assert_eq!(rx.verify(STATE, &msg), Err(SignedError::WrongInstance(77)));
}

#[test]
fn rejects_a_seq_not_above_the_last_for_its_kind() {
    let mut tx = host();
    let mut rx = SignedReceiver::new(&tx.verifying_key(), 77).unwrap();
    let s1 = tx.sign(SignedKind::AuthorityState, STATE, b"1").unwrap();
    let t2 = tx.sign(SignedKind::VirtualTick, TICK, b"2").unwrap();
    let s3 = tx.sign(SignedKind::AuthorityState, STATE, b"3").unwrap();
    assert!(rx.verify(STATE, &s3).is_ok());
    assert_eq!(rx.verify(STATE, &s1), Err(SignedError::Stale(1)));
    assert_eq!(
        rx.verify(STATE, &s3),
        Err(SignedError::Stale(3)),
        "a repeat"
    );
    assert!(rx.verify(TICK, &t2).is_ok());
}

#[test]
fn rejects_a_bad_signature_or_changed_bytes() {
    let mut tx = host();
    let mut rx = SignedReceiver::new(&tx.verifying_key(), 77).unwrap();
    let msg = tx.sign(SignedKind::AuthorityState, STATE, b"body").unwrap();
    for at in 10..msg.len() {
        let mut bad = msg.clone();
        bad[at] ^= 1;
        assert_eq!(
            rx.verify(STATE, &bad),
            Err(SignedError::BadSignature),
            "byte {at}"
        );
    }
    assert_eq!(
        rx.verify(TICK, &msg),
        Err(SignedError::BadSignature),
        "another key expression"
    );
    let mut kind = msg.clone();
    kind[1] = SignedKind::VirtualTick.as_u8();
    assert_eq!(rx.verify(STATE, &kind), Err(SignedError::BadSignature));
    let mut other =
        SignedReceiver::new(&SignedSender::new(&[4; 32], 77).verifying_key(), 77).unwrap();
    assert_eq!(
        other.verify(STATE, &msg),
        Err(SignedError::BadSignature),
        "another key"
    );
    assert!(rx.verify(STATE, &msg).is_ok());
}

#[test]
fn rejects_bad_headers() {
    let mut tx = host();
    let mut rx = SignedReceiver::new(&tx.verifying_key(), 77).unwrap();
    let msg = tx.sign(SignedKind::AuthorityState, STATE, b"").unwrap();
    let mut bad = msg.clone();
    bad[0] = 0;
    assert_eq!(rx.verify(STATE, &bad), Err(SignedError::Version(0)));
    for kind in [0, 19, 24] {
        let mut bad = msg.clone();
        bad[1] = kind;
        assert_eq!(rx.verify(STATE, &bad), Err(SignedError::UnknownKind(kind)));
    }
    assert_eq!(
        rx.verify(STATE, &msg[..msg.len() - 1]),
        Err(SignedError::Truncated)
    );
}

#[test]
fn every_kind_has_its_own_window() {
    let mut tx = host();
    let mut rx = SignedReceiver::new(&tx.verifying_key(), 77).unwrap();
    let kinds = [
        SignedKind::AuthorityState,
        SignedKind::VirtualTick,
        SignedKind::DeviceView,
        SignedKind::HostHealth,
    ];
    let signed: Vec<_> = kinds
        .iter()
        .map(|&kind| (kind, tx.sign(kind, STATE, b"").unwrap()))
        .collect();
    for (kind, msg) in signed.iter().rev() {
        assert_eq!(rx.verify(STATE, msg).unwrap().header.kind, *kind);
        assert!(matches!(rx.verify(STATE, msg), Err(SignedError::Stale(_))));
    }
    assert_eq!(kinds.len(), KINDS);
}

#[test]
fn rejects_a_weak_or_invalid_host_key() {
    let mut identity = [0u8; 32];
    identity[0] = 1;
    assert_eq!(
        SignedReceiver::new(&identity, 1).unwrap_err(),
        SignedError::BadKey
    );
    let bad = (2u8..=255)
        .map(|y| {
            let mut b = [0u8; 32];
            b[0] = y;
            b
        })
        .find(|b| VerifyingKey::from_bytes(b).is_err())
        .unwrap();
    assert_eq!(
        SignedReceiver::new(&bad, 1).unwrap_err(),
        SignedError::BadKey
    );
}

#[test]
fn seq_exhaustion_stops_signing() {
    let mut tx = host();
    tx.set_next(u64::MAX);
    assert!(tx.sign(SignedKind::VirtualTick, TICK, b"").is_ok());
    assert_eq!(
        tx.sign(SignedKind::VirtualTick, TICK, b""),
        Err(SignError::SeqExhausted)
    );
}

#[test]
fn rejects_a_key_expression_over_lp_max() {
    let mut tx = host();
    let long = "k".repeat(super::super::lp::LP_MAX + 1);
    assert_eq!(
        tx.sign(SignedKind::VirtualTick, &long, b""),
        Err(SignError::KeyExprTooLong)
    );
    let mut rx = SignedReceiver::new(&tx.verifying_key(), 77).unwrap();
    let msg = tx.sign(SignedKind::VirtualTick, TICK, b"").unwrap();
    assert_eq!(rx.verify(&long, &msg), Err(SignedError::KeyExprTooLong));
    assert_eq!(
        rx.verify(TICK, &msg).unwrap().header.seq,
        1,
        "the failed sign used no seq"
    );
}
