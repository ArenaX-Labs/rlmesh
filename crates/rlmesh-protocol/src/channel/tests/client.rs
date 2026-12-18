use super::*;
use crate::wire::ModelReply;
use crate::wire::channel::{ChannelBody, ChannelReply};

fn reply(
    request_id: u64,
    result: Result<Option<ChannelBody>, CtlError>,
    index: u32,
    last: bool,
) -> ChannelReply {
    ChannelReply {
        request_id,
        result,
        index,
        last,
        sent_ns: 0,
    }
}

fn malformed(opened: Result<Incoming, ChannelError>) -> bool {
    matches!(opened, Err(ChannelError::Wire(_)))
}

#[test]
fn a_handler_error_after_a_lost_answer_is_a_gap_not_the_end() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let out = client.request(step(1), rig.now).expect("request");
    let query = QueryId(rig.next_query + 1);
    rig.send(&out.message);
    let first = rig
        .server
        .reply(1, out.request_id, Ok(frame(1)), false, rig.now);
    let error = CtlError::new(CtlStatus::Unsupported, "the env failed");
    let second = rig
        .server
        .reply(1, out.request_id, Err(error.clone()), true, rig.now);
    let second = answered(&second, query).messages.remove(0);
    assert!(matches!(
        client.open(second, rig.now),
        Err(ChannelError::Gap {
            expected: 0,
            got: 1,
            ..
        })
    ));
    assert_eq!(client.in_flight(), vec![out.request_id]);
    let first = answered(&first, query).messages.remove(0);
    assert!(matches!(
        client.open(first, rig.now),
        Ok(Incoming::Reply {
            index: 0,
            last: false,
            ..
        })
    ));
    let again = client.retry(out.request_id, rig.now).expect("retry");
    let (_, got) = rig.send(&again);
    assert_eq!(
        rig.take(&mut client, &got),
        vec![
            Incoming::Duplicate {
                request_id: out.request_id,
                index: 0
            },
            Incoming::Reply {
                request_id: out.request_id,
                index: 1,
                last: true,
                result: Err(error),
            }
        ]
    );
    assert!(client.in_flight().is_empty());
}

#[test]
fn a_refusal_of_a_retry_with_nothing_kept_ends_the_request_whatever_its_index() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let out = client.request(step(1), rig.now).expect("request");
    rig.send(&out.message);
    let got = answered(
        &rig.server
            .reply(1, out.request_id, Ok(frame(1)), false, rig.now),
        QueryId(rig.next_query),
    );
    rig.take(&mut client, &got);
    let expired = rig.server.seal_raw(
        1,
        &reply(
            out.request_id,
            Err(CtlError::new(CtlStatus::Expired, "not kept")),
            0,
            true,
        ),
    );
    assert!(matches!(
        client.open(expired, rig.now),
        Ok(Incoming::Reply {
            last: true,
            result: Err(_),
            ..
        })
    ));
    assert!(client.in_flight().is_empty());
}

#[test]
fn a_client_refuses_replies_of_the_wrong_shape_without_touching_the_request() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let out = client.request(step(1), rig.now).expect("request");
    let id = out.request_id;
    let model = ChannelBody::Answer(Answer::Model(Box::new(ModelReply::Done), None));
    for bad in [
        reply(id, Ok(Some(ChannelBody::Working)), 0, true),
        reply(id, Ok(Some(model)), 0, true),
        reply(id, Ok(None), 0, true),
        reply(id, Ok(Some(ChannelBody::Welcome(1))), 0, true),
        reply(id, Ok(Some(ChannelBody::Answer(frame(1)))), u32::MAX, false),
    ] {
        let msg = rig.server.seal_raw(1, &bad);
        assert!(malformed(client.open(msg, rig.now + SECOND)), "{bad:?}");
        assert_eq!(client.in_flight(), vec![id]);
    }
    let poll = client
        .poll(rig.now + SECOND + DEFAULT_IDLE_TIMEOUT_MS as u64 * 1_000_000 - 1)
        .expect("poll");
    assert!(
        !poll.silent,
        "a reply that authenticates shows the server alive, whatever its shape"
    );
    let last = rig.server.seal_raw(
        1,
        &reply(id, Ok(Some(ChannelBody::Answer(frame(1)))), 0, true),
    );
    assert!(matches!(
        client.open(last, rig.now),
        Ok(Incoming::Reply {
            last: true,
            index: 0,
            ..
        })
    ));
    assert!(!client.in_flight().contains(&id));

    let keep = poll.keep_alive.expect("keep");
    let unfinished = rig
        .server
        .seal_raw(1, &reply(keep.request_id, Ok(None), 0, false));
    assert!(malformed(client.open(unfinished, rig.now)));
    assert!(client.in_flight().contains(&keep.request_id));
}

#[test]
fn a_hello_needs_this_connections_welcome_as_its_last_reply() {
    let mut rig = Rig::new(ServerKind::Env);
    let config = rig.client_config("driver");
    let mut client = rig.dial(2, config).0.expect("handshake");
    let hello = client.hello(rig.now).expect("hello");
    rig.send(&hello.message);
    let interim = rig.server.seal_raw(
        1,
        &reply(
            hello.request_id,
            Ok(Some(ChannelBody::Welcome(1))),
            0,
            false,
        ),
    );
    assert!(malformed(client.open(interim, rig.now)));
    let working = rig.server.seal_raw(
        1,
        &reply(hello.request_id, Ok(Some(ChannelBody::Working)), 0, false),
    );
    assert!(malformed(client.open(working, rig.now)));
    assert!(!client.is_open() && client.in_flight() == vec![hello.request_id]);
    let other = rig.server.seal_raw(
        1,
        &reply(hello.request_id, Ok(Some(ChannelBody::Welcome(9))), 0, true),
    );
    assert!(malformed(client.open(other, rig.now)));
    assert!(matches!(
        client.request(step(1), rig.now),
        Err(ChannelError::Closed)
    ));
}

#[test]
fn a_client_at_the_last_request_id_must_reconnect() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    client.set_next_id(u64::MAX - 1);
    let out = client.request(step(1), rig.now).expect("the last id");
    assert_eq!(out.request_id, u64::MAX - 1);
    assert!(matches!(
        client.request(step(2), rig.now),
        Err(ChannelError::Seal(crate::crypto::SealError::SeqExhausted(
            _
        )))
    ));
    assert_eq!(client.in_flight(), vec![u64::MAX - 1]);
}
#[test]
fn a_deadline_past_the_clock_never_falls_due() {
    let mut rig = Rig::new(ServerKind::Env);
    rig.now = u64::MAX - 1;
    let mut client = rig.join(2, "driver");
    assert_eq!(client.next_deadline(), None);
    assert_eq!(client.poll(u64::MAX).expect("poll"), Poll::default());
    assert_eq!(client.next_deadline(), None);
    assert_eq!(rig.server.next_deadline(), None);
    assert!(rig.server.tick(u64::MAX).is_empty());
}
