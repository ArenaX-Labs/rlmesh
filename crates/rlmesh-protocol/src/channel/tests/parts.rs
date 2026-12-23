use super::*;
use crate::testing::failing_from;
use crate::wire::channel::{ChannelBody, ChannelPart, ChannelReply};
use crate::wire::version::PAIR_PARTS;

/// An answer whose whole reply, as the last to request 2 and its only one, is `len` bytes.
fn answer(len: usize) -> Answer {
    let of = |n: usize| {
        let bytes = (0..n).map(|i| (i % 251) as u8).collect::<Vec<_>>();
        Answer::Env(LockstepResponse {
            request_id: 0,
            result: LockstepResult::Frame(Bytes::from(bytes)),
        })
    };
    let mut n = len;
    while whole(&of(n)).len() != len {
        n = n + len - whole(&of(n)).len();
    }
    of(n)
}

fn whole(answer: &Answer) -> Vec<u8> {
    codec::encode_channel_reply(&ChannelReply {
        request_id: 2,
        result: Ok(Some(ChannelBody::Answer(answer.clone()))),
        index: 0,
        last: true,
    })
}

fn rig(security: Security) -> (Rig, ChannelClient) {
    let mut config = ServerConfig::new(address(ServerKind::Env), Clients::Any);
    config.security = security;
    let mut rig = Rig::with(config);
    let client = rig.join(2, "driver");
    (rig, client)
}

/// Request 2, sent and running.
fn ask(rig: &mut Rig, client: &mut ChannelClient) -> QueryId {
    let out = client.request(step(1), rig.now).expect("request");
    assert_eq!(out.request_id, 2);
    let (events, _) = rig.send(&out.message);
    assert_eq!(runs(&events), vec![(1, 2)]);
    QueryId(rig.next_query)
}

fn answers(rig: &mut Rig, query: QueryId, answer: &Answer, last: bool) -> Answered {
    let events = rig.server.reply(1, 2, Ok(answer.clone()), last, rig.now);
    answered(&events, query)
}

/// What one message of request 2 was: its index, and the answer it completed.
fn took(incoming: Incoming) -> (u32, Option<(Answer, bool)>) {
    match incoming {
        Incoming::Part { index, .. } => (index, None),
        Incoming::Joined {
            index,
            last,
            answer,
            ..
        } => (index, Some((answer.answer().expect("an answer"), last))),
        Incoming::Reply {
            index,
            last,
            result,
            ..
        } => (index, Some((result.expect("answered"), last))),
        other => panic!("not an answer: {other:?}"),
    }
}

/// The replies in `events`, in order, not sealed.
fn messages(events: &[ServerEvent]) -> Vec<Outgoing> {
    events
        .iter()
        .filter_map(|event| match event {
            ServerEvent::Send { message, .. } => Some(message.clone()),
            _ => None,
        })
        .collect()
}

fn part(index: u32, last: bool, part: ChannelPart) -> ChannelReply {
    ChannelReply {
        request_id: 2,
        result: Ok(Some(ChannelBody::Part(part))),
        index,
        last,
    }
}

/// `whole` cut into parts of `sizes`, and what is left in one more.
fn cut(whole: &[u8], sizes: &[usize]) -> Vec<ChannelReply> {
    let mut rest = Bytes::copy_from_slice(whole);
    let mut parts: Vec<Bytes> = sizes.iter().map(|size| rest.split_to(*size)).collect();
    parts.push(rest);
    let count = parts.len();
    parts
        .into_iter()
        .zip(0_u32..)
        .map(|(data, n)| {
            let more = (n as usize) + 1 < count;
            let size = if n == 0 { whole.len() as u64 } else { 0 };
            part(n, !more, ChannelPart { data, more, size })
        })
        .collect()
}

fn part_of(reply: &mut ChannelReply) -> &mut ChannelPart {
    match &mut reply.result {
        Ok(Some(ChannelBody::Part(part))) => part,
        other => panic!("not a part: {other:?}"),
    }
}

#[test]
fn an_answer_of_one_parts_size_goes_as_before_and_one_byte_more_in_two_parts() {
    for security in [Security::Mac, Security::Seal] {
        let (mut rig, mut client) = rig(security);
        let query = ask(&mut rig, &mut client);
        let fits = answer(PART_BYTES);
        assert_eq!(whole(&fits).len(), PART_BYTES);
        let got = answers(&mut rig, query, &fits, true);
        assert_eq!(got.messages.len(), 1);
        if security == Security::Mac {
            use crate::crypto::sealed::{HEADER_LEN, TAG_LEN};
            let body = &got.messages[0][HEADER_LEN..HEADER_LEN + PART_BYTES];
            assert!(body == whole(&fits), "the bytes it had before parts");
            assert_eq!(got.messages[0].len(), HEADER_LEN + PART_BYTES + TAG_LEN);
        }
        let taken = rig.take(&mut client, &got).pop().expect("one");
        assert!(matches!(taken, Incoming::Reply { .. }));
        assert_eq!(took(taken), (0, Some((fits, true))));

        let (mut rig, mut client) = self::rig(security);
        let query = ask(&mut rig, &mut client);
        let over = answer(PART_BYTES + 1);
        let got = answers(&mut rig, query, &over, true);
        assert_eq!((got.messages.len(), got.finished), (2, true));
        let taken: Vec<_> = rig.take(&mut client, &got).into_iter().map(took).collect();
        assert_eq!(taken, vec![(0, None), (1, Some((over, true)))]);
        assert!(client.in_flight().is_empty());
    }
}

#[test]
fn cutting_and_keeping_parts_copies_no_large_slab_and_reading_them_copies_each_once() {
    let (mut rig, mut client) = rig(Security::Mac);
    let query = ask(&mut rig, &mut client);
    let large = answer(3 * PART_BYTES);
    // Every allocation of this size or more would fail.
    let small = 64 << 10;
    let messages: Vec<Vec<Bytes>> = failing_from(small, || {
        let events = rig.server.reply(1, 2, Ok(large.clone()), true, rig.now);
        events
            .iter()
            .filter_map(|event| match event {
                ServerEvent::Send {
                    query: q, message, ..
                } if *q == query => Some(message.seal_segments().expect("seal")),
                _ => None,
            })
            .collect()
    });
    assert_eq!(messages.len(), 3);
    let joined = failing_from(small, || {
        let mut last = None;
        for message in messages {
            let inbound = client.inbound_received(Box::new(message)).open();
            last = Some(client.take(inbound, rig.now).expect("takes"));
        }
        last.expect("a last part")
    });
    let Incoming::Joined { answer, .. } = joined else {
        panic!("not joined: {joined:?}");
    };
    assert_eq!(answer.answer().expect("an answer"), large);
}

#[test]
fn a_client_joins_parts_of_any_size() {
    let answer = answer(100_000);
    let whole = whole(&answer);
    for sizes in [
        &[][..],
        &[1],
        &[1, 1, 1, 70_000, 5],
        &[90_000],
        &[99_999],
        &[65_536],
    ] {
        for security in [Security::Mac, Security::Seal] {
            let (mut rig, mut client) = rig(security);
            ask(&mut rig, &mut client);
            for (n, reply) in cut(&whole, sizes).iter().enumerate() {
                let msg = Bytes::from(rig.server.seal_raw(1, reply));
                // As a transport hands it over: in buffers cut anywhere.
                let msg: Vec<Bytes> = (0..msg.len())
                    .step_by(7_001)
                    .map(|at| msg.slice(at..(at + 7_001).min(msg.len())))
                    .collect();
                let inbound = client.inbound_received(Box::new(msg)).open();
                let taken = took(client.take(inbound, rig.now).expect("takes"));
                let done = (n == sizes.len()).then(|| (answer.clone(), true));
                assert_eq!(taken, (n as u32, done), "{sizes:?}");
            }
        }
    }
}

#[test]
fn a_lost_repeated_or_swapped_part_never_makes_a_wrong_answer() {
    let (mut rig, mut client) = rig(Security::Mac);
    let query = ask(&mut rig, &mut client);
    let large = answer(3 * PART_BYTES);
    let mut parts = answers(&mut rig, query, &large, true).messages;
    let first = parts.remove(0);
    assert_eq!(
        took(client.open(first.clone(), rig.now).expect("opens")),
        (0, None)
    );
    let gap = client.open(parts[1].clone(), rig.now);
    assert!(
        matches!(
            gap,
            Err(ChannelError::Gap {
                request_id: 2,
                expected: 1,
                got: 2
            })
        ),
        "{gap:?}"
    );
    assert!(
        matches!(client.open(first, rig.now), Err(ChannelError::Open(_))),
        "the same message again is a replay"
    );
    // A retry repeats the first part under a seal of its own.
    let again = client.retry(2, rig.now).expect("retry");
    let (_, got) = rig.send(&again);
    let taken = rig.take(&mut client, &got);
    assert_eq!(
        taken[0],
        Incoming::Duplicate {
            request_id: 2,
            index: 0
        }
    );
    let taken: Vec<_> = taken.into_iter().skip(1).map(took).collect();
    assert_eq!(taken, vec![(1, None), (2, Some((large, true)))]);
}

#[test]
fn a_wrong_part_ends_the_call() {
    let small = answer(1_000);
    let whole = whole(&small);
    type Spoil = fn(&mut Vec<ChannelReply>);
    let wrong: &[(&str, Spoil)] = &[
        ("no size", |p| part_of(&mut p[0]).size = 0),
        ("with a size", |p| part_of(&mut p[1]).size = 1_000),
        ("999 bytes", |p| part_of(&mut p[0]).size = 999),
        ("1001 bytes", |p| part_of(&mut p[0]).size = 1_001),
        ("over the limit", |p| {
            part_of(&mut p[0]).size = MAX_ANSWER_BYTES as u64 + 1;
        }),
        ("over the limit", |p| part_of(&mut p[0]).size = u64::MAX),
        ("hold 400, the last included", |p| {
            part_of(&mut p[0]).more = false;
        }),
        ("1000, with more to come", |p| {
            let last = part_of(&mut p[2]);
            last.more = true;
            p[2].last = false;
        }),
        ("hold 400, with more to come", |p| {
            part_of(&mut p[1]).data = Bytes::new();
        }),
        ("a last part with more to come", |p| p[1].last = true),
        ("between another's parts", |p| {
            p[1].result = Ok(Some(ChannelBody::Answer(frame(1))));
        }),
        ("no answer", |p| {
            p[1].result = Ok(None);
        }),
    ];
    for (why, spoil) in wrong {
        let (mut rig, mut client) = rig(Security::Mac);
        ask(&mut rig, &mut client);
        let mut parts = cut(&whole, &[400, 300]);
        spoil(&mut parts);
        let failed = parts.iter().find_map(|reply| {
            let msg = rig.server.seal_raw(1, reply);
            match client.open(msg, rig.now) {
                Ok(Incoming::Part { .. }) => None,
                Ok(other) => panic!("{why}: {other:?}"),
                Err(err) => Some(err),
            }
        });
        let failed = failed.expect(why);
        assert!(matches!(failed, ChannelError::Wire(_)), "{why}: {failed:?}");
        assert!(failed.to_string().contains(why), "{why}: {failed}");
    }
}

#[test]
fn parts_that_join_to_no_answer_of_the_server_fail_when_read() {
    let model = ChannelReply {
        request_id: 2,
        result: Ok(Some(ChannelBody::Answer(Answer::Model(
            Box::new(crate::wire::ModelReply::Done),
            None,
        )))),
        index: 0,
        last: true,
    };
    let nested = part(0, true, ChannelPart::default());
    let bodies = [
        vec![0xff; 50],
        codec::encode_channel_reply(&model),
        codec::encode_channel_reply(&nested),
    ];
    for body in bodies {
        let (mut rig, mut client) = rig(Security::Mac);
        ask(&mut rig, &mut client);
        let msg = rig.server.seal_raw(1, &cut(&body, &[])[0]);
        let Ok(Incoming::Joined { answer, .. }) = client.open(msg, rig.now) else {
            panic!("its parts are right");
        };
        assert!(answer.answer().is_err());
    }
}

#[test]
fn a_description_in_parts_keeps_its_limits() {
    use crate::wire::codec::MAX_DESCRIPTION_ENTRIES;
    use prost::encoding::{WireType, encode_key, encode_varint};
    let field = |tag: u32, body: &[u8]| {
        let mut out = Vec::new();
        encode_key(tag, WireType::LengthDelimited, &mut out);
        encode_varint(body.len() as u64, &mut out);
        out.extend_from_slice(body);
        out
    };
    // Empty parts of an env's description, one more than it may list.
    let parts = field(1, &[]).repeat(MAX_DESCRIPTION_ENTRIES + 1);
    let mut whole = vec![0x08, 2, 0x10, 1, 0x28, 1];
    whole.extend(field(20, &field(6, &parts)));
    let (mut rig, mut client) = rig(Security::Mac);
    ask(&mut rig, &mut client);
    let mut joined = None;
    for reply in cut(&whole, &[1_000, 100_000]) {
        let msg = rig.server.seal_raw(1, &reply);
        joined = Some(client.open(msg, rig.now).expect("opens"));
    }
    let Some(Incoming::Joined { answer, .. }) = joined else {
        panic!("not joined: {joined:?}");
    };
    let refused = answer.answer().expect_err("over the limit").to_string();
    assert!(refused.contains("more than 65536 parts"), "{refused}");
}

#[test]
fn a_joined_answer_is_read_from_its_body_alone() {
    let answer = answer(1_000);
    let odd = codec::encode_channel_reply(&ChannelReply {
        request_id: 77,
        result: Ok(Some(ChannelBody::Answer(answer.clone()))),
        index: 9,
        last: false,
    });
    let (mut rig, mut client) = rig(Security::Mac);
    ask(&mut rig, &mut client);
    let mut taken = Vec::new();
    for reply in cut(&odd, &[10]) {
        let msg = rig.server.seal_raw(1, &reply);
        taken.push(took(client.open(msg, rig.now).expect("opens")));
    }
    assert_eq!(taken, vec![(0, None), (1, Some((answer, true)))]);
}

#[test]
fn a_retry_after_some_parts_returns_the_answer_once_and_runs_nothing_again() {
    let (mut rig, mut client) = rig(Security::Mac);
    let query = ask(&mut rig, &mut client);
    let large = answer(2 * PART_BYTES + 5);
    let first = answers(&mut rig, query, &large, true);
    assert_eq!(first.messages.len(), 3);
    for msg in &first.messages[..2] {
        client.open(msg.clone(), rig.now).expect("opens");
    }
    let again = client.retry(2, rig.now).expect("retry");
    let (events, got) = rig.send(&again);
    assert!(runs(&events).is_empty(), "the step ran once");
    assert!(got.finished);
    let answered: Vec<_> = rig
        .take(&mut client, &got)
        .into_iter()
        .filter(|incoming| !matches!(incoming, Incoming::Duplicate { .. }))
        .map(took)
        .collect();
    assert_eq!(answered, vec![(2, Some((large, true)))]);
    let late = client.open(first.messages[2].clone(), rig.now);
    assert!(matches!(late, Ok(Incoming::Stray { request_id: 2 })));
}

#[test]
fn a_part_that_claims_a_gibibyte_reserves_nothing_for_it() {
    let (mut rig, mut client) = rig(Security::Mac);
    ask(&mut rig, &mut client);
    let data = Bytes::from_static(b"a few bytes");
    let size = MAX_ANSWER_BYTES as u64;
    let more = true;
    let msg = rig
        .server
        .seal_raw(1, &part(0, false, ChannelPart { data, more, size }));
    let taken = failing_from(4 << 10, || client.open(msg, rig.now));
    assert_eq!(
        taken.expect("opens"),
        Incoming::Part {
            request_id: 2,
            index: 0
        }
    );
}

#[test]
fn an_interim_answer_in_parts_keeps_its_place_between_whole_ones() {
    let (mut rig, mut client) = rig(Security::Mac);
    let query = ask(&mut rig, &mut client);
    let large = answer(PART_BYTES + 100);
    let mut got = Vec::new();
    for (answer, last) in [
        (frame(1), false),
        (large.clone(), false),
        (frame(2), false),
        (large.clone(), true),
    ] {
        got.extend(answers(&mut rig, query, &answer, last).messages);
    }
    // A working notice may come between two parts of an answer.
    let notice = ChannelReply {
        request_id: 2,
        result: Ok(Some(ChannelBody::Working)),
        index: 2,
        last: false,
    };
    got.insert(2, rig.server.seal_raw(1, &notice));
    let mut taken = Vec::new();
    for msg in got {
        match client.open(msg, rig.now).expect("opens") {
            Incoming::Working { request_id: 2 } => {}
            incoming => taken.push(took(incoming)),
        }
    }
    assert_eq!(
        taken,
        vec![
            (0, Some((frame(1), false))),
            (1, None),
            (2, Some((large.clone(), false))),
            (3, Some((frame(2), false))),
            (4, None),
            (5, Some((large, true))),
        ]
    );
}

#[test]
fn a_refusal_between_two_parts_ends_the_request() {
    let (mut rig, mut client) = rig(Security::Mac);
    ask(&mut rig, &mut client);
    let parts = cut(&whole(&answer(1_000)), &[400]);
    let first = rig.server.seal_raw(1, &parts[0]);
    client.open(first, rig.now).expect("opens");
    let refused = ChannelReply {
        request_id: 2,
        result: Err(CtlError::new(CtlStatus::Expired, "no longer kept")),
        index: 0,
        last: true,
    };
    let refused = rig.server.seal_raw(1, &refused);
    let taken = client.open(refused, rig.now).expect("opens");
    assert_eq!(refusal(&[taken]), CtlStatus::Expired);
    assert!(client.in_flight().is_empty());
}

#[test]
fn parts_not_yet_sent_are_unwanted_once_their_request_or_connection_is_gone() {
    let large = answer(PART_BYTES + 9);
    let unwanted: [fn(&mut Rig, &mut ChannelClient); 3] = [
        |rig, client| {
            let cancel = client.cancel(2, rig.now).expect("cancel");
            rig.send(&cancel.message);
        },
        |rig, client| {
            let close = client.close(rig.now).expect("close");
            rig.send(&close.message);
        },
        |rig, _| {
            rig.server.peer_lost(1);
        },
    ];
    for end in unwanted {
        for last in [true, false] {
            let (mut rig, mut client) = rig(Security::Mac);
            ask(&mut rig, &mut client);
            let whole = messages(&rig.server.reply(1, 2, Ok(frame(1)), false, rig.now));
            let parts = messages(&rig.server.reply(1, 2, Ok(large.clone()), last, rig.now));
            assert_eq!(parts.len(), 2);
            assert!(parts.iter().all(Outgoing::is_wanted));
            end(&mut rig, &mut client);
            assert!(!parts.iter().any(Outgoing::is_wanted));
            assert!(whole[0].is_wanted(), "only parts are dropped");
        }
    }
}

#[test]
fn a_retry_replaces_the_parts_still_waiting_to_be_sent() {
    let large = answer(PART_BYTES + 9);
    for last in [true, false] {
        let (mut rig, mut client) = rig(Security::Mac);
        ask(&mut rig, &mut client);
        let first = messages(&rig.server.reply(1, 2, Ok(large.clone()), last, rig.now));
        let again = client.retry(2, rig.now).expect("retry");
        let second = messages(&rig.send(&again).0);
        assert_eq!((first.len(), second.len()), (2, 2));
        assert!(!first.iter().any(Outgoing::is_wanted));
        assert!(second.iter().all(Outgoing::is_wanted));
        if !last {
            let next = messages(&rig.server.reply(1, 2, Ok(large.clone()), true, rig.now));
            assert!(second.iter().chain(&next).all(Outgoing::is_wanted));
        }
    }
}

#[test]
fn an_answer_in_parts_takes_indexes_a_request_must_have_left() {
    let large = answer(2 * PART_BYTES + 1);
    for (next, last, sent) in [
        (u32::MAX - 2, true, 3),
        (u32::MAX - 1, true, 1),
        (u32::MAX - 3, false, 3),
        (u32::MAX - 2, false, 1),
    ] {
        let (mut rig, mut client) = rig(Security::Mac);
        let query = ask(&mut rig, &mut client);
        rig.server.set_next_index(1, 2, next);
        let got = answers(&mut rig, query, &large, last);
        assert_eq!(got.messages.len(), sent, "{next} {last}");
        assert_eq!(got.finished, last || sent == 1);
    }
}

#[test]
fn an_answer_too_large_to_keep_is_not_sent_again() {
    let mut config = ServerConfig::new(address(ServerKind::Env), Clients::Any);
    config.reply_window_bytes = PART_BYTES;
    let mut rig = Rig::with(config);
    let mut client = rig.join(2, "driver");
    let query = ask(&mut rig, &mut client);
    let got = answers(&mut rig, query, &answer(PART_BYTES + 1), true);
    assert_eq!(got.messages.len(), 2);
    client
        .open(got.messages[0].clone(), rig.now)
        .expect("opens");
    let again = client.retry(2, rig.now).expect("retry");
    let (events, got) = rig.send(&again);
    assert!(runs(&events).is_empty());
    assert_eq!(refusal(&rig.take(&mut client, &got)), CtlStatus::Expired);
}

#[test]
fn a_client_that_cannot_join_parts_is_refused_by_name() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut old = rig.client_config("driver");
    old.supports.retain(|feature| feature != PAIR_PARTS);
    let refused = rig.dial(2, old).0.expect_err("refused at the accept");
    assert!(
        matches!(&refused, ChannelError::Incompatible(why) if why.contains(PAIR_PARTS)),
        "{refused:?}"
    );
    // One that does not check the accept is refused at its hello.
    let config = rig.client_config("driver");
    let mut client = rig.dial(2, config).0.expect("joined");
    client.hello_mut().supports.clear();
    let hello = client.hello(rig.now).expect("hello");
    let (_, got) = rig.send(&hello.message);
    let refused = client.open(got.messages[0].clone(), rig.now);
    assert!(
        matches!(&refused, Err(ChannelError::Refused(err))
            if err.status == CtlStatus::Incompatible && err.message.contains(PAIR_PARTS)),
        "{refused:?}"
    );
}
