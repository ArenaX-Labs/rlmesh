use super::*;
use crate::wire::ModelRequest;

fn big_frame() -> Answer {
    Answer::Env(LockstepResponse {
        request_id: 0,
        result: LockstepResult::Frame(bytes::Bytes::from(vec![7; 512 << 10])),
    })
}

fn outgoing(events: &[ServerEvent], query: QueryId) -> Outgoing {
    events
        .iter()
        .find_map(|e| match e {
            ServerEvent::Send {
                query: q, message, ..
            } if *q == query => Some(message.clone()),
            _ => None,
        })
        .expect("a reply")
}

#[test]
fn a_reply_is_sealed_after_the_server_has_answered_another_connection() {
    for security in [Security::Mac, Security::Seal] {
        sealed_later(security);
    }
}

fn sealed_later(security: Security) {
    let mut config = ServerConfig::new(address(ServerKind::Env), Clients::Any);
    config.policy = Policy::Shared { max: 2 };
    config.security = security;
    let mut rig = Rig::with(config);
    let mut large = rig.join(2, "driver");
    let mut small = rig.join(3, "other");

    let big = large.request(step(1), rig.now).expect("request");
    let big_query = QueryId(rig.next_query + 1);
    rig.send(&big.message);
    let events = rig
        .server
        .reply(1, big.request_id, Ok(big_frame()), true, rig.now);
    let unsealed = outgoing(&events, big_query);

    let quick = small.request(step(1), rig.now).expect("request");
    let (events, _) = rig.send(&quick.message);
    assert_eq!(runs(&events), vec![(2, quick.request_id)]);
    let events = rig
        .server
        .reply(2, quick.request_id, Ok(frame(1)), true, rig.now);
    let got = answered(&events, QueryId(rig.next_query));
    assert!(matches!(
        rig.take(&mut small, &got)[..],
        [Incoming::Reply { last: true, .. }]
    ));

    let sealed = unsealed.seal().expect("seal");
    assert_eq!(
        unsealed.seal().expect("seal"),
        sealed,
        "sealing again: the same bytes"
    );
    assert_eq!(sealed.len(), unsealed.sealed_len());
    let joined: Vec<u8> = unsealed
        .seal_segments()
        .expect("seal")
        .iter()
        .flat_map(|b| b.iter().copied())
        .collect();
    assert_eq!(joined, sealed);
    assert_eq!(
        large.open(sealed, rig.now).expect("opens"),
        Incoming::Reply {
            request_id: big.request_id,
            index: 0,
            last: true,
            result: Ok(big_frame()),
        }
    );
}

#[test]
fn a_request_is_opened_outside_the_server_and_taken_once() {
    let mut rig = Rig::new(ServerKind::Model);
    let mut client = rig.join(2, "driver");
    let first = client
        .request(Operation::Model(ModelRequest::Describe), rig.now)
        .expect("request");
    let pending = rig.server.inbound(Box::new(first.message.clone()));
    let copy = rig.server.inbound(Box::new(first.message.clone())).open();
    let second = client
        .request(Operation::Model(ModelRequest::Describe), rig.now)
        .expect("request");
    let (events, _) = rig.send(&second.message);
    assert_eq!(runs(&events), vec![(1, second.request_id)]);

    let opened = pending.open();
    let events = rig.receive(QueryId(90), opened);
    assert_eq!(runs(&events), vec![(1, first.request_id)]);
    let events = rig.receive(QueryId(91), copy);
    assert_eq!(events, vec![ServerEvent::Finish { query: QueryId(91) }]);
    assert_eq!(
        rig.server.counters().unauthenticated,
        1,
        "the copy is a replay"
    );

    let late = client
        .request(Operation::Model(ModelRequest::Describe), rig.now)
        .expect("request");
    let opened = rig.server.inbound(Box::new(late.message)).open();
    rig.server.peer_lost(1);
    let events = rig.receive(QueryId(92), opened);
    assert_eq!(events, vec![ServerEvent::Finish { query: QueryId(92) }]);
    assert_eq!(rig.server.counters().unknown_key, 1);
}

#[test]
fn a_client_seals_and_opens_outside_its_state() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let prepared = client.prepare_request(step(1), rig.now).expect("prepare");
    assert_eq!(client.in_flight(), vec![prepared.request_id]);
    let later = client.prepare_request(step(2), rig.now).expect("prepare");
    assert!(later.request_id > prepared.request_id);
    let query = QueryId(rig.next_query + 1);
    let (events, _) = rig.send(&prepared.message.seal().expect("seal"));
    assert_eq!(runs(&events), vec![(1, prepared.request_id)]);
    let events = rig
        .server
        .reply(1, prepared.request_id, Ok(frame(2)), true, rig.now);
    let reply = outgoing(&events, query).seal().expect("seal");
    let inbound = client.inbound(Box::new(reply.clone())).open();
    let copy = client.inbound(Box::new(reply)).open();
    assert_eq!(
        client.take(inbound, rig.now).expect("takes"),
        Incoming::Reply {
            request_id: prepared.request_id,
            index: 0,
            last: true,
            result: Ok(frame(2)),
        }
    );
    assert!(
        matches!(client.take(copy, rig.now), Err(ChannelError::Open(_))),
        "the copy is a replay"
    );

    let again = client
        .prepare_retry(later.request_id, rig.now)
        .expect("retry");
    assert_ne!(
        again.seal().expect("seal"),
        later.message.seal().expect("seal")
    );
}

fn frame_of(answer: &Answer) -> &bytes::Bytes {
    match answer {
        Answer::Env(LockstepResponse {
            result: LockstepResult::Frame(frame),
            ..
        }) => frame,
        other => panic!("not a frame: {other:?}"),
    }
}

fn pieces(msg: &[bytes::Bytes], cut: usize) -> Vec<bytes::Bytes> {
    let whole = bytes::Bytes::from(msg.concat());
    (0..whole.len())
        .step_by(cut)
        .map(|at| whole.slice(at..(at + cut).min(whole.len())))
        .collect()
}

#[test]
fn a_large_answer_is_sealed_and_resent_sharing_its_frame() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let out = client.request(step(1), rig.now).expect("request");
    let query = QueryId(rig.next_query + 1);
    rig.send(&out.message);
    let answer = big_frame();
    let shared = frame_of(&answer).as_ptr();
    let events = rig
        .server
        .reply(1, out.request_id, Ok(answer), true, rig.now);
    let sealed = outgoing(&events, query).seal_segments().expect("seal");
    assert!(
        sealed.iter().any(|segment| segment.as_ptr() == shared),
        "the frame is a segment of the sealed answer, not a copy"
    );
    let again = client.retry(out.request_id, rig.now).expect("retry");
    let resent = QueryId(rig.next_query + 1);
    let (events, _) = rig.send(&again);
    let sealed = outgoing(&events, resent).seal_segments().expect("seal");
    assert!(
        sealed.iter().any(|segment| segment.as_ptr() == shared),
        "the window keeps the frame shared"
    );
}

#[test]
fn a_reply_opened_from_its_segments_is_the_reply() {
    for security in [Security::Mac, Security::Seal] {
        let mut config = ServerConfig::new(address(ServerKind::Env), Clients::Any);
        config.security = security;
        let mut rig = Rig::with(config);
        let mut client = rig.join(2, "driver");
        let out = client.request(step(1), rig.now).expect("request");
        let query = QueryId(rig.next_query + 1);
        rig.send(&out.message);
        let events = rig
            .server
            .reply(1, out.request_id, Ok(big_frame()), true, rig.now);
        let sealed = outgoing(&events, query).seal_segments().expect("seal");
        let inbound = client.inbound(Box::new(pieces(&sealed, 1000)));
        assert_eq!(inbound.kind(), Some(crate::crypto::Kind::ChannelReply));
        let Ok(Incoming::Reply {
            last: true,
            result: Ok(answer),
            ..
        }) = client.take(inbound.open(), rig.now)
        else {
            panic!("{security:?}: not the answer");
        };
        assert_eq!(frame_of(&answer), frame_of(&big_frame()), "{security:?}");
        if security == Security::Mac {
            assert_eq!(
                frame_of(&answer).as_ptr() as usize % crate::segments::ALIGN,
                0,
                "a large slab lands aligned"
            );
        }
    }
}

#[test]
fn a_request_opened_from_its_segments_runs_as_the_request() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let operation = Operation::Env(LockstepRequest {
        request_id: 0,
        op: LockstepOp::Step(LockstepStep {
            step: 1,
            commands: vec![crate::wire::PartValues {
                channel: crate::wire::ChannelId(1),
                payload: bytes::Bytes::from(vec![3; 1 << 20]),
            }],
            ..LockstepStep::default()
        }),
    });
    let prepared = client
        .prepare_request(operation.clone(), rig.now)
        .expect("request");
    let sealed = prepared.message.seal_segments().expect("seal");
    let inbound = rig.server.inbound(Box::new(pieces(&sealed, 4096)));
    let events = rig.receive(QueryId(rig.next_query + 1), inbound.open());
    let [ServerEvent::Run { operation: ran, .. }] = &events[..] else {
        panic!("not run: {events:?}");
    };
    assert_eq!(ran, &operation);
}
