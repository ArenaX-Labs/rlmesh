use super::*;
use crate::crypto::handshake::IkInitiator;
use crate::crypto::suite::{CLASSICAL_ID, Suite, Suites};
use crate::wire::channel::{ChannelAccept, ChannelHandshake, Profile};
use crate::wire::codec;
use crate::wire::version::{PAIR_REVISION, WIRE_REVISION};

const NEWER: u32 = 77;

/// A handshake request whose prologue binds `bound` (suite, offer) and whose fields say `sent`,
/// as a newer peer or an attacker on the path would make it.
fn crafted(
    rig: &Rig,
    bound: (u32, &[u32]),
    sent: (u32, &[u32]),
    noise_len: Option<usize>,
) -> Vec<u8> {
    let address = rig.server.config().address.clone();
    let prologue = address
        .prologue(&pid("driver"), bound.0, bound.1)
        .expect("prologue");
    let (_, mut noise) = IkInitiator::start_suite(
        Suite::Classical,
        &mut TestRng::new(3),
        &keypair(3),
        keypair(1).public(),
        &prologue,
    )
    .expect("msg 1");
    if let Some(len) = noise_len {
        noise.resize(len, 0);
    }
    codec::encode_channel_handshake(&ChannelHandshake {
        client: pid("driver"),
        noise,
        profile: Profile::Pair,
        pair_revision: PAIR_REVISION,
        wire_revision: WIRE_REVISION,
        server: Some(address.server),
        suite: sent.0,
        offered_suites: sent.1.to_vec(),
    })
}

fn answer(rig: &mut Rig, request: &[u8]) -> HandshakeAnswer {
    rig.server.handshake(&mut rig.rng, request, rig.now)
}

fn refusal(rig: &mut Rig, request: &[u8]) -> (CtlError, Vec<u32>) {
    let answer = answer(rig, request);
    let err = answer.result.expect_err("refused");
    (err, codec::decode_handshake_reply_suites(&answer.reply))
}

#[test]
fn a_client_and_a_server_agree_on_the_classical_suite_and_both_report_it() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    assert_eq!(client.suite(), Suite::Classical);
    assert_eq!(client.accept().suites, [CLASSICAL_ID]);
    let generation = client.generation();
    assert_eq!(rig.server.suite(generation), Some(Suite::Classical));
    let call = client.request(step(1), rig.now).expect("call");
    let (events, _) = rig.send(&call.message);
    assert_eq!(runs(&events), [(generation, call.request_id)]);
}

#[test]
fn a_server_reports_the_suite_and_level_of_a_connection_as_it_opens() {
    let mut rig = Rig::new(ServerKind::Model);
    let config = rig.client_config("driver");
    let mut client = rig.dial(2, config).0.expect("joined");
    let hello = client.hello(rig.now).expect("hello");
    let (events, _) = rig.send(&hello.message);
    let opened = events.iter().find_map(|e| match e {
        ServerEvent::Opened {
            suite, security, ..
        } => Some((*suite, *security)),
        _ => None,
    });
    assert_eq!(opened, Some((Suite::Classical, DEFAULT_SECURITY)));
}

#[test]
fn an_unset_suite_is_refused_naming_the_servers_suites_never_read_as_classical() {
    let mut rig = Rig::new(ServerKind::Env);
    let request = crafted(&rig, (CLASSICAL_ID, &[CLASSICAL_ID]), (0, &[]), None);
    let (err, named) = refusal(&mut rig, &request);
    assert_eq!(err.status, CtlStatus::Incompatible);
    assert!(err.message.contains("names no suite"), "{}", err.message);
    assert!(err.message.contains("[classical]"), "{}", err.message);
    assert_eq!(named, [CLASSICAL_ID]);
    let request = crafted(&rig, (CLASSICAL_ID, &[CLASSICAL_ID]), (0, &[1]), None);
    assert_eq!(
        refusal(&mut rig, &request).0.status,
        CtlStatus::Incompatible
    );
    assert_eq!(rig.server.candidates(), 0);
}

#[test]
fn a_reordered_duplicated_oversized_or_choice_lacking_offer_is_refused() {
    let mut rig = Rig::new(ServerKind::Env);
    let nine: Vec<u32> = (1..=9).collect();
    for offer in [&[NEWER, 1][..], &[1, 1, NEWER], &[0, 1], &nine, &[NEWER]] {
        let request = crafted(&rig, (1, &[1, NEWER]), (1, offer), None);
        let (err, named) = refusal(&mut rig, &request);
        assert_eq!(
            err.status,
            CtlStatus::InvalidRequest,
            "{offer:?}: {}",
            err.message
        );
        assert!(named.is_empty(), "a malformed offer gets no hint");
    }
    assert_eq!(rig.server.candidates(), 0);
}

#[test]
fn a_stripped_offer_fails_the_handshake() {
    let mut rig = Rig::new(ServerKind::Env);
    let request = crafted(&rig, (1, &[1, NEWER]), (1, &[1]), None);
    let (err, _) = refusal(&mut rig, &request);
    assert_eq!(err.status, CtlStatus::Unauthenticated, "{}", err.message);
    assert_eq!(rig.server.candidates(), 0);
}

#[test]
fn a_rewritten_choice_is_refused_or_fails_the_handshake() {
    let mut rig = Rig::new(ServerKind::Env);
    let request = crafted(&rig, (1, &[1, NEWER]), (NEWER, &[1, NEWER]), None);
    let (err, named) = refusal(&mut rig, &request);
    assert_eq!(err.status, CtlStatus::Incompatible);
    assert!(
        err.message.contains("best both allow is classical"),
        "{}",
        err.message
    );
    assert_eq!(named, [CLASSICAL_ID]);
    let request = crafted(&rig, (NEWER, &[1, NEWER]), (1, &[1, NEWER]), None);
    assert_eq!(
        refusal(&mut rig, &request).0.status,
        CtlStatus::Unauthenticated
    );
    assert_eq!(rig.server.candidates(), 0);
}

#[test]
fn an_unknown_suite_from_a_newer_client_is_refused_readably_and_classical_from_its_offer_joins() {
    let mut rig = Rig::new(ServerKind::Env);
    let request = crafted(&rig, (NEWER, &[1, NEWER]), (NEWER, &[1, NEWER]), Some(1300));
    let (err, named) = refusal(&mut rig, &request);
    assert_eq!(err.status, CtlStatus::Incompatible);
    assert!(err.message.contains("suite 77"), "{}", err.message);
    assert!(
        err.message.contains("allows [classical]"),
        "{}",
        err.message
    );
    assert_eq!(named, [CLASSICAL_ID]);

    let request = crafted(&rig, (1, &[1, NEWER]), (1, &[1, NEWER]), None);
    let answer = answer(&mut rig, &request);
    assert!(answer.result.is_ok(), "{:?}", answer.result);
    assert_eq!(rig.server.candidates(), 1);
}

#[test]
fn a_replayed_msg1_under_another_suite_or_offer_neither_joins_nor_draws_the_stored_answer() {
    let mut rig = Rig::new(ServerKind::Env);
    let genuine = crafted(&rig, (1, &[1]), (1, &[1]), None);
    let first = answer(&mut rig, &genuine);
    assert!(first.result.is_ok());
    for sent in [(1, &[1, NEWER][..]), (NEWER, &[1, NEWER]), (0, &[1])] {
        let mut replay = codec::decode_channel_handshake(&genuine).expect("decode");
        replay.suite = sent.0;
        replay.offered_suites = sent.1.to_vec();
        let replayed = answer(&mut rig, &codec::encode_channel_handshake(&replay));
        assert!(replayed.result.is_err(), "{sent:?}");
        assert_ne!(replayed.reply, first.reply);
    }
    assert_eq!(rig.server.candidates(), 1);
    assert_eq!(
        answer(&mut rig, &genuine).reply,
        first.reply,
        "the exact copy coalesces"
    );
}

#[test]
fn the_suite_rule_comes_after_the_revision_and_before_the_msg1_length() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut request =
        codec::decode_channel_handshake(&crafted(&rig, (1, &[1]), (0, &[]), Some(5))).unwrap();
    request.pair_revision = PAIR_REVISION + 1;
    let (err, _) = refusal(&mut rig, &codec::encode_channel_handshake(&request));
    assert!(err.message.contains("pair revision"), "{}", err.message);
    let request = crafted(&rig, (1, &[1]), (0, &[]), Some(5));
    let (err, _) = refusal(&mut rig, &request);
    assert!(err.message.contains("names no suite"), "{}", err.message);
    for len in [95, 97, 1296] {
        let request = crafted(&rig, (1, &[1]), (1, &[1]), Some(len));
        let (err, _) = refusal(&mut rig, &request);
        assert_eq!(err.status, CtlStatus::InvalidRequest);
        assert!(
            err.message
                .contains(&format!("msg 1 is {len} bytes; a classical msg 1 is 96")),
            "{}",
            err.message
        );
    }
}

#[test]
fn a_request_up_to_the_bound_is_read_and_one_byte_more_is_refused_unread() {
    let mut rig = Rig::new(ServerKind::Env);
    let fill = |rig: &Rig, total: usize| {
        let base = crafted(rig, (1, &[1]), (1, &[1]), None).len();
        let mut len = 96 + total - base;
        loop {
            let request = crafted(rig, (1, &[1]), (1, &[1]), Some(len));
            match request.len().cmp(&total) {
                core::cmp::Ordering::Equal => return request,
                core::cmp::Ordering::Greater => len -= 1,
                core::cmp::Ordering::Less => len += 1,
            }
        }
    };
    let at_bound = fill(&rig, MAX_HANDSHAKE_REQUEST_BYTES);
    let (err, _) = refusal(&mut rig, &at_bound);
    assert!(
        err.message.contains("a classical msg 1 is 96"),
        "read: {}",
        err.message
    );
    let over = fill(&rig, MAX_HANDSHAKE_REQUEST_BYTES + 1);
    let (err, _) = refusal(&mut rig, &over);
    assert!(err.message.contains("over 16384 bytes"), "{}", err.message);
}

#[test]
fn a_classical_only_client_takes_no_hint_outside_or_equal_to_its_one_suite() {
    let rig = Rig::new(ServerKind::Env);
    let (handshake, _) = ClientHandshake::start(
        &mut TestRng::new(2),
        &keypair(2),
        keypair(1).public(),
        rig.client_config("driver"),
    )
    .expect("start");
    assert_eq!(handshake.suite(), Suite::Classical);
    let refusal = CtlError::new(CtlStatus::Incompatible, "no");
    for named in [&[NEWER][..], &[1], &[1, NEWER], &[]] {
        let forged = codec::encode_handshake_refusal_with_suites(&refusal, named);
        assert_eq!(handshake.redial_suite(&forged), None, "{named:?}");
    }
    let busy =
        codec::encode_handshake_refusal_with_suites(&CtlError::new(CtlStatus::Busy, "no"), &[1]);
    assert_eq!(handshake.redial_suite(&busy), None);
}

#[test]
fn a_client_refuses_an_accept_whose_suites_show_its_choice_was_steered() {
    let rig = Rig::new(ServerKind::Env);
    let config = rig.client_config("driver");
    for (suites, ok) in [
        (vec![1], true),
        (vec![1, NEWER], true),
        (vec![NEWER], false),
        (Vec::new(), false),
        (vec![NEWER, 1], false),
        (vec![1, 1], false),
        (vec![0, 1], false),
        ((1..=9).collect(), false),
    ] {
        let joined = super::join::accepted_by_hand(config.clone(), |accept: &mut ChannelAccept| {
            accept.suites.clone_from(&suites);
        });
        match (joined, ok) {
            (Ok(client), true) => assert_eq!(client.suite(), Suite::Classical),
            (Err(ChannelError::Incompatible(why)), false) => {
                assert!(why.contains("suite") || why.contains("suites"), "{why}");
            }
            (Err(ChannelError::Wire(err)), false) if suites.len() > 8 => {
                assert!(err.to_string().contains("too many"), "{err}");
            }
            (other, _) => panic!("{suites:?}: {other:?}"),
        }
    }
}

#[test]
fn a_client_choosing_a_suite_in_its_list_starts_with_it() {
    let rig = Rig::new(ServerKind::Env);
    let mut config = rig.client_config("driver");
    config.suites = Suites::default();
    config.suite = Some(Suite::Classical);
    assert_eq!(config.chosen().expect("in the list"), Suite::Classical);
    assert!(
        ClientHandshake::start(
            &mut TestRng::new(2),
            &keypair(2),
            keypair(1).public(),
            config
        )
        .is_ok()
    );
}

#[test]
fn a_reply_ranks_msg2_then_a_suite_refusal_then_other_refusals_then_not_this_server() {
    let refusal = |status: CtlStatus| CtlError::new(status, "no");
    let msg2 = codec::encode_handshake_reply(&Ok(vec![1, 2, 3]));
    let suites = codec::encode_handshake_refusal_with_suites(
        &refusal(CtlStatus::Incompatible),
        &[CLASSICAL_ID],
    );
    let busy = codec::encode_handshake_reply(&Err(refusal(CtlStatus::Busy)));
    let revision = codec::encode_handshake_reply(&Err(refusal(CtlStatus::Incompatible)));
    let elsewhere = codec::encode_handshake_reply(&Err(refusal(CtlStatus::Unauthenticated)));
    let ranks: Vec<Option<u8>> = [&msg2, &suites, &busy, &revision, &elsewhere]
        .iter()
        .map(|r| handshake_reply_rank(r))
        .collect();
    assert_eq!(ranks, [Some(0), Some(1), Some(2), Some(2), Some(3)]);
    assert_eq!(handshake_reply_rank(b"\xff\xff"), None);
    assert_eq!(
        handshake_reply_rank(&vec![0; MAX_HANDSHAKE_REPLY_BYTES + 1]),
        None
    );
}

#[test]
fn a_server_not_named_answers_only_that_it_is_not_the_server_whatever_else_is_wrong() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut request =
        codec::decode_channel_handshake(&crafted(&rig, (1, &[1]), (0, &[]), Some(5))).unwrap();
    request.server = Some(pid("policy"));
    request.pair_revision = PAIR_REVISION + 1;
    let answer = answer(&mut rig, &codec::encode_channel_handshake(&request));
    let err = answer.result.expect_err("refused");
    assert_eq!(err.status, CtlStatus::Unauthenticated);
    assert!(
        err.message.contains("names another server"),
        "{}",
        err.message
    );
    assert!(codec::decode_handshake_reply_suites(&answer.reply).is_empty());
    assert_eq!(rig.server.counters().elsewhere, 1);
    let mut huge = codec::encode_channel_handshake(&request);
    huge.resize(MAX_HANDSHAKE_REQUEST_BYTES + 1, 0);
    let (err, _) = refusal(&mut rig, &huge);
    assert!(
        err.message.contains("over 16384 bytes"),
        "the size bound comes first"
    );
}

#[test]
fn an_offer_of_too_many_ids_is_refused_before_it_is_read_packed_or_not() {
    let mut rig = Rig::new(ServerKind::Env);
    let base = crafted(&rig, (1, &[1]), (1, &[1]), None);
    let mut packed = pb_without_offer(&base);
    let ids: Vec<u8> = (1..=2000u32).flat_map(|_| [1u8]).collect();
    packed.push(8 << 3 | 2);
    push_varint(&mut packed, ids.len() as u64);
    packed.extend(&ids);
    let mut unpacked = pb_without_offer(&base);
    for _ in 0..2000 {
        unpacked.extend([8 << 3, 1]);
    }
    let mut segments = pb_without_offer(&base);
    for _ in 0..3 {
        segments.extend([8 << 3 | 2, 3, 1, 2, 3]);
    }
    for request in [packed, unpacked, segments] {
        assert!(request.len() <= MAX_HANDSHAKE_REQUEST_BYTES);
        let (err, _) = refusal(&mut rig, &request);
        assert_eq!(err.status, CtlStatus::InvalidRequest);
        assert!(err.message.contains("too many"), "{}", err.message);
        assert!(
            codec::decode_handshake_request(&request).is_err(),
            "the session decoder too"
        );
    }
}

fn pb_without_offer(request: &[u8]) -> Vec<u8> {
    let mut decoded = codec::decode_channel_handshake(request).unwrap();
    decoded.offered_suites.clear();
    decoded.suite = 1;
    codec::encode_channel_handshake(&decoded)
}

fn push_varint(out: &mut Vec<u8>, mut n: u64) {
    while n >= 0x80 {
        out.push((n as u8) | 0x80);
        n >>= 7;
    }
    out.push(n as u8);
}

#[test]
fn a_server_holds_at_most_its_bound_of_candidates_and_states_bounded_features() {
    let mut config = ServerConfig::new(address(ServerKind::Model), Clients::Any);
    config.candidates = 5000;
    let server = ChannelServer::new(keypair(1), config.clone());
    assert_eq!(server.config().candidates, MAX_CANDIDATES);
    config.supports = (0..=MAX_FEATURES).map(|i| format!("f{i}")).collect();
    assert!(config.check().unwrap_err().contains("at most 32"));
    config.supports = vec!["x".repeat(MAX_FEATURE_BYTES + 1)];
    assert!(config.check().unwrap_err().contains("at most 128"));
    let mut rig = Rig::with(config);
    let request = crafted(&rig, (1, &[1]), (1, &[1]), None);
    let (err, _) = refusal(&mut rig, &request);
    assert_eq!(
        err.status,
        CtlStatus::Unsupported,
        "a misconfigured server refuses every handshake"
    );
}
