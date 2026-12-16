use super::*;

const KEYEXPR: &str = "rlmesh/v2/acme/s/demo/p/arm/ctl";

fn pair(security: Security) -> (SealSender, SealReceiver) {
    (
        SealSender::new(42, Key::from_bytes([7; 32]), KindSet::ALL, security),
        SealReceiver::new(42, Key::from_bytes([7; 32]), KindSet::ALL, security),
    )
}

#[test]
fn round_trips_at_each_level() {
    let (mut tx, mut rx) = pair(Security::Mac);
    let mut msg = tx.seal(Kind::CtlRequest, KEYEXPR, b"attach").unwrap();
    assert_eq!(msg.len(), OVERHEAD + 6);
    assert_ne!(
        &msg[HEADER_LEN..HEADER_LEN + 6],
        b"attach",
        "always encrypted"
    );
    let opened = rx.open(KEYEXPR, &mut msg).unwrap();
    assert_eq!(opened.body, b"attach");
    assert_eq!(
        opened.header,
        Header {
            encrypted: true,
            kind: Kind::CtlRequest,
            key_id: 42,
            seq: 1
        }
    );

    let mut msg = tx.seal(Kind::EstopSignal, KEYEXPR, b"stop").unwrap();
    assert_eq!(&msg[HEADER_LEN..HEADER_LEN + 4], b"stop", "in clear");
    let opened = rx.open(KEYEXPR, &mut msg).unwrap();
    assert_eq!(opened.body, b"stop");
    assert!(!opened.encrypted());
    assert_eq!(opened.header.seq, 1, "one counter per kind");

    for body in [&[][..], &[5u8; 1000][..]] {
        let mut msg = tx.seal(Kind::Sample, KEYEXPR, body).unwrap();
        assert!(!Header::parse(&msg).unwrap().encrypted);
        assert_eq!(rx.open(KEYEXPR, &mut msg).unwrap().body, body);
    }
    let (mut tx, mut rx) = pair(Security::Seal);
    for body in [&[][..], &[5u8; 1000][..]] {
        let mut msg = tx.seal(Kind::Sample, KEYEXPR, body).unwrap();
        assert!(Header::parse(&msg).unwrap().encrypted);
        assert_eq!(rx.open(KEYEXPR, &mut msg).unwrap().body, body);
    }
    let mut msg = tx.seal(Kind::EstopSignal, KEYEXPR, b"stop").unwrap();
    assert!(
        !rx.open(KEYEXPR, &mut msg).unwrap().encrypted(),
        "13 stays integrity only"
    );
}

#[test]
fn counters_are_dense_per_kind() {
    let (mut tx, _) = pair(Security::Mac);
    let seqs: Vec<u64> = [Kind::Sample, Kind::Sample, Kind::Applied, Kind::Sample]
        .into_iter()
        .map(|k| {
            Header::parse(&tx.seal(k, KEYEXPR, b"").unwrap())
                .unwrap()
                .seq
        })
        .collect();
    assert_eq!(seqs, [1, 2, 1, 3]);
}

#[test]
fn rejects_bad_headers() {
    let (mut tx, mut rx) = pair(Security::Seal);
    let good = tx.seal(Kind::Sample, KEYEXPR, b"x").unwrap();

    let mut msg = good.clone();
    msg[0] = 2;
    assert_eq!(rx.open(KEYEXPR, &mut msg), Err(OpenError::Version(2)));
    for flags in [0b10, 0b11, 0x80] {
        let mut msg = good.clone();
        msg[1] = flags;
        assert_eq!(rx.open(KEYEXPR, &mut msg), Err(OpenError::Flags(flags)));
    }
    for kind in [0, 22, 23, 255] {
        let mut msg = good.clone();
        msg[2] = kind;
        assert_eq!(
            rx.open(KEYEXPR, &mut msg),
            Err(OpenError::UnknownKind(kind))
        );
    }
    assert_eq!(
        rx.open(KEYEXPR, &mut good.clone()[..OVERHEAD - 1]),
        Err(OpenError::Truncated)
    );
    assert!(rx.open(KEYEXPR, &mut good.clone()).is_ok());
}

#[test]
fn rejects_a_flag_that_does_not_match_the_kinds_level() {
    let (mut tx, mut rx) = pair(Security::Seal);
    let mut msg = tx.seal(Kind::KeyDelivery, KEYEXPR, b"x").unwrap();
    msg[1] = 0;
    assert_eq!(
        rx.open(KEYEXPR, &mut msg),
        Err(OpenError::Protection(Kind::KeyDelivery))
    );
    let mut msg = tx.seal(Kind::EstopSignal, KEYEXPR, b"x").unwrap();
    msg[1] = FLAG_ENCRYPTED;
    assert_eq!(
        rx.open(KEYEXPR, &mut msg),
        Err(OpenError::Protection(Kind::EstopSignal))
    );
}

#[test]
fn rejects_a_configured_kind_at_the_wrong_security() {
    let key = || Key::from_bytes([7; 32]);
    let mut sign = SealSender::new(1, key(), KindSet::ALL, Security::Mac);
    let mut seal = SealSender::new(1, key(), KindSet::ALL, Security::Seal);
    let mut want_seal = SealReceiver::new(1, key(), KindSet::ALL, Security::Seal);
    let mut want_sign = SealReceiver::new(1, key(), KindSet::ALL, Security::Mac);
    for kind in [
        Kind::ActionChunk,
        Kind::Sample,
        Kind::Applied,
        Kind::LockstepRequest,
        Kind::LockstepReply,
    ] {
        let mut clear = sign.seal(kind, KEYEXPR, b"x").unwrap();
        assert_eq!(
            want_seal.open(KEYEXPR, &mut clear),
            Err(OpenError::Protection(kind))
        );
        let mut sealed = seal.seal(kind, KEYEXPR, b"x").unwrap();
        assert_eq!(
            want_sign.open(KEYEXPR, &mut sealed),
            Err(OpenError::Protection(kind))
        );
    }
}

#[test]
fn rejects_a_kind_outside_the_keys_scope() {
    let key = || Key::from_bytes([7; 32]);
    let mut tx = SealSender::new(1, key(), KindSet::PAIRING, Security::Seal);
    assert_eq!(
        tx.seal(Kind::CtlRequest, KEYEXPR, b"x"),
        Err(SealError::WrongKind(Kind::CtlRequest))
    );
    let mut any = SealSender::new(1, key(), KindSet::ALL, Security::Mac);
    let mut rx = SealReceiver::new(
        1,
        key(),
        KindSet::of(&[Kind::Sample, Kind::Applied]),
        Security::Mac,
    );
    let mut msg = any.seal(Kind::ActionChunk, KEYEXPR, b"x").unwrap();
    assert_eq!(
        rx.open(KEYEXPR, &mut msg),
        Err(OpenError::WrongKind(Kind::ActionChunk))
    );
    let mut msg = any.seal(Kind::Applied, KEYEXPR, b"x").unwrap();
    assert!(rx.open(KEYEXPR, &mut msg).is_ok());
    assert_eq!(
        KindSet::of_const(&[8, 9]),
        KindSet::of(&[Kind::Sample, Kind::Applied])
    );
    assert_eq!(KindSet::of_const(&[0, 22, 8]), KindSet::of(&[Kind::Sample]));
}

#[test]
fn rejects_the_wrong_key() {
    for security in [Security::Mac, Security::Seal] {
        let mut tx = SealSender::new(42, Key::from_bytes([7; 32]), KindSet::ALL, security);
        let mut rx = SealReceiver::new(42, Key::from_bytes([8; 32]), KindSet::ALL, security);
        let mut msg = tx.seal(Kind::Sample, KEYEXPR, b"x").unwrap();
        assert_eq!(rx.open(KEYEXPR, &mut msg), Err(OpenError::Auth));
        let mut other = SealReceiver::new(43, Key::from_bytes([7; 32]), KindSet::ALL, security);
        let mut msg = tx.seal(Kind::Sample, KEYEXPR, b"x").unwrap();
        assert_eq!(other.open(KEYEXPR, &mut msg), Err(OpenError::WrongKey(42)));
    }
}

#[test]
fn rejects_the_wrong_key_expression() {
    for security in [Security::Mac, Security::Seal] {
        let (mut tx, mut rx) = pair(security);
        let msg = tx.seal(Kind::Sample, KEYEXPR, b"x").unwrap();
        for other in [
            "rlmesh/v2/acme/s/demo/p/arm/ctX",
            "",
            "rlmesh/v2/acme/s/demo/p/arm/ctl/",
        ] {
            assert_eq!(
                rx.open(other, &mut msg.clone()),
                Err(OpenError::Auth),
                "{other}"
            );
        }
        assert!(rx.open(KEYEXPR, &mut msg.clone()).is_ok());
    }
}

#[test]
fn rejects_any_tampered_byte() {
    for (kind, security) in [
        (Kind::Sample, Security::Mac),
        (Kind::Sample, Security::Seal),
        (Kind::CtlReply, Security::Mac),
    ] {
        let (mut tx, mut rx) = pair(security);
        let msg = tx.seal(kind, KEYEXPR, b"body!").unwrap();
        for at in 7..msg.len() {
            let mut bad = msg.clone();
            bad[at] ^= 0x10;
            assert_eq!(
                rx.open(KEYEXPR, &mut bad),
                Err(OpenError::Auth),
                "byte {at}"
            );
        }
        let mut bad = msg.clone();
        bad[2] = if kind == Kind::Sample {
            Kind::Applied
        } else {
            Kind::KeyDelivery
        }
        .as_u8();
        assert_eq!(rx.open(KEYEXPR, &mut bad), Err(OpenError::Auth));
        let mut bad = msg.clone();
        bad[3] ^= 1;
        assert_eq!(rx.open(KEYEXPR, &mut bad), Err(OpenError::WrongKey(43)));
        assert!(rx.open(KEYEXPR, &mut msg.clone()).is_ok());
    }
}

#[test]
fn rejects_replays() {
    let (mut tx, mut rx) = pair(Security::Mac);
    let msgs: Vec<Vec<u8>> = (0..70)
        .map(|_| tx.seal(Kind::Sample, KEYEXPR, b"s").unwrap())
        .collect();
    assert!(rx.open(KEYEXPR, &mut msgs[3].clone()).is_ok());
    assert!(rx.open(KEYEXPR, &mut msgs[1].clone()).is_ok());
    assert_eq!(
        rx.open(KEYEXPR, &mut msgs[1].clone()),
        Err(Replayed(2).into())
    );
    assert!(rx.open(KEYEXPR, &mut msgs[69].clone()).is_ok());
    assert!(rx.open(KEYEXPR, &mut msgs[5].clone()).is_ok());
    assert_eq!(
        rx.open(KEYEXPR, &mut msgs[4].clone()),
        Err(Replayed(5).into())
    );
    let mut applied = tx.seal(Kind::Applied, KEYEXPR, b"a").unwrap();
    assert!(rx.open(KEYEXPR, &mut applied).is_ok());
}

#[test]
fn a_forgery_does_not_move_the_window() {
    let (mut tx, mut rx) = pair(Security::Mac);
    let mut far = tx.seal(Kind::Sample, KEYEXPR, b"x").unwrap();
    far[7..15].copy_from_slice(&1000u64.to_le_bytes());
    assert_eq!(rx.open(KEYEXPR, &mut far), Err(OpenError::Auth));
    let mut next = tx.seal(Kind::Sample, KEYEXPR, b"y").unwrap();
    assert!(rx.open(KEYEXPR, &mut next).is_ok());
}

#[test]
fn seq_exhaustion_stops_the_flow() {
    let (mut tx, mut rx) = pair(Security::Mac);
    tx.set_next(Kind::Sample, u64::MAX);
    let mut last = tx.seal(Kind::Sample, KEYEXPR, b"x").unwrap();
    assert_eq!(Header::parse(&last).unwrap().seq, u64::MAX);
    assert!(rx.open(KEYEXPR, &mut last).is_ok());
    assert_eq!(
        tx.seal(Kind::Sample, KEYEXPR, b"x"),
        Err(SealError::SeqExhausted(Kind::Sample))
    );
    let mut out = vec![9];
    assert_eq!(
        tx.seal_to(Kind::Sample, KEYEXPR, b"x", &mut out),
        Err(SealError::SeqExhausted(Kind::Sample))
    );
    assert_eq!(out, [9], "unchanged on error");
    assert!(tx.seal(Kind::Applied, KEYEXPR, b"x").is_ok());
}

#[test]
fn rejects_a_key_expression_over_lp_max() {
    let (mut tx, mut rx) = pair(Security::Seal);
    let long = "k".repeat(super::super::lp::LP_MAX + 1);
    assert_eq!(
        tx.seal(Kind::Sample, &long, b"x"),
        Err(SealError::KeyExprTooLong)
    );
    let mut msg = tx.seal(Kind::Sample, KEYEXPR, b"x").unwrap();
    assert_eq!(rx.open(&long, &mut msg), Err(OpenError::KeyExprTooLong));
    assert_eq!(Header::parse(&msg).unwrap().seq, 1);
}
