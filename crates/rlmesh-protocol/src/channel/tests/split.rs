use super::*;
use crate::wire::ModelRequest;

fn big_frame() -> Answer {
    Answer::Env(LockstepResponse {
        request_id: 0,
        result: LockstepResult::Frame(bytes::Bytes::from(vec![7; 1 << 20])),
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
    let pending = rig.server.inbound(first.message.clone());
    let copy = rig.server.inbound(first.message.clone()).open();
    let second = client
        .request(Operation::Model(ModelRequest::Describe), rig.now)
        .expect("request");
    let (events, _) = rig.send(&second.message);
    assert_eq!(runs(&events), vec![(1, second.request_id)]);

    let opened = pending.open();
    let events = rig.server.receive_inbound(QueryId(90), opened, rig.now);
    assert_eq!(runs(&events), vec![(1, first.request_id)]);
    let events = rig.server.receive_inbound(QueryId(91), copy, rig.now);
    assert_eq!(events, vec![ServerEvent::Finish { query: QueryId(91) }]);
    assert_eq!(
        rig.server.counters().unauthenticated,
        1,
        "the copy is a replay"
    );

    let late = client
        .request(Operation::Model(ModelRequest::Describe), rig.now)
        .expect("request");
    let opened = rig.server.inbound(late.message).open();
    rig.server.peer_lost(1);
    let events = rig.server.receive_inbound(QueryId(92), opened, rig.now);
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
    let inbound = client.inbound(reply).open();
    assert_eq!(
        client.take(inbound, rig.now).expect("takes"),
        Incoming::Reply {
            request_id: prepared.request_id,
            index: 0,
            last: true,
            result: Ok(frame(2)),
        }
    );

    let again = client
        .prepare_retry(later.request_id, rig.now)
        .expect("retry");
    assert_ne!(
        again.seal().expect("seal"),
        later.message.seal().expect("seal")
    );
}
