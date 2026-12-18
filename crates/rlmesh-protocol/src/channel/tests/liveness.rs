use super::*;

const IDLE: u64 = DEFAULT_IDLE_TIMEOUT_MS as u64 * 1_000_000;
const QUARTER: u64 = IDLE / 4;

#[test]
fn the_idle_timeout_closes_a_silent_connection_and_frees_the_server() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let out = client.request(step(1), rig.now).expect("request");
    rig.send(&out.message);
    let heard = rig.now;
    assert_eq!(rig.server.next_deadline(), Some(heard + QUARTER));
    rig.now = heard + IDLE - 1;
    let events = rig.server.tick(rig.now);
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, ServerEvent::Ended { .. }))
    );
    rig.now = heard + IDLE;
    let events = rig.server.tick(rig.now);
    assert!(events.contains(&ServerEvent::Ended {
        generation: 1,
        reason: EndReason::Idle,
        cancelled: vec![out.request_id],
    }));
    assert!(rig.server.live().is_empty());
    assert_eq!(rig.server.next_deadline(), None);
    rig.join(3, "other");
}

#[test]
fn keep_alives_hold_an_idle_connection() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let start = rig.now;
    assert_eq!(client.next_deadline(), Some(start + QUARTER));
    assert_eq!(
        client.poll(start + QUARTER - 1).expect("poll"),
        Poll::default()
    );
    for n in 1..=12 {
        rig.now = start + n * QUARTER;
        let poll = client.poll(rig.now).expect("poll");
        assert!(poll.timed_out.is_empty());
        let keep = poll.keep_alive.expect("a keep-alive each quarter");
        assert!(
            client.poll(rig.now).expect("poll").keep_alive.is_none(),
            "one only"
        );
        let (events, got) = rig.send(&keep.message);
        assert!(
            events
                .iter()
                .all(|e| !matches!(e, ServerEvent::Ended { .. }))
        );
        assert_eq!(
            rig.take(&mut client, &got),
            vec![Incoming::Ack {
                request_id: keep.request_id,
                result: Ok(())
            }]
        );
        assert!(rig.server.tick(rig.now).is_empty());
    }
    assert_eq!(rig.server.live(), vec![1]);
    let busy = rig.now;
    let out = client.request(step(1), busy).expect("request");
    rig.send(&out.message);
    assert!(
        client
            .poll(busy + QUARTER - 1)
            .expect("poll")
            .keep_alive
            .is_none(),
        "a request counts as traffic"
    );
}

#[test]
fn working_notices_hold_a_slow_request() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let out = client.request(step(1), rig.now).expect("request");
    let query = QueryId(rig.next_query + 1);
    rig.send(&out.message);
    let start = rig.now;
    for n in 1..=8 {
        rig.now = start + n * QUARTER;
        let events = rig.server.tick(rig.now);
        let got = answered(&events, query);
        assert_eq!(got.messages.len(), 1, "one notice per quarter: {events:?}");
        assert!(!got.finished);
        assert_eq!(
            rig.take(&mut client, &got),
            vec![Incoming::Working {
                request_id: out.request_id
            }]
        );
        let poll = client.poll(rig.now).expect("poll");
        assert!(poll.timed_out.is_empty(), "a notice holds the request");
        if let Some(keep) = poll.keep_alive {
            let (_, got) = rig.send(&keep.message);
            rig.take(&mut client, &got);
        }
    }
    let events = rig
        .server
        .reply(1, out.request_id, Ok(frame(3)), true, rig.now);
    assert!(matches!(
        rig.take(&mut client, &answered(&events, query))[..],
        [Incoming::Reply { last: true, .. }]
    ));
}

#[test]
fn a_request_with_no_reply_and_no_notice_for_the_idle_timeout_times_out_once() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let out = client.request(step(1), rig.now).expect("request");
    assert_eq!(
        client.poll(rig.now + IDLE - 1).expect("poll").timed_out,
        Vec::<u64>::new()
    );
    assert_eq!(
        client.poll(rig.now + IDLE).expect("poll").timed_out,
        vec![out.request_id]
    );
    let later = client.poll(rig.now + 2 * IDLE).expect("poll");
    assert!(!later.timed_out.contains(&out.request_id), "reported once");
    assert!(client.in_flight().contains(&out.request_id));
    let retried = rig.now + 2 * IDLE;
    client.retry(out.request_id, retried).expect("retry");
    assert_eq!(
        client.next_deadline(),
        Some(retried + QUARTER),
        "a retry counts as traffic"
    );
    let mut timed_out = Vec::new();
    for n in 1..=8 {
        rig.now = retried + n * QUARTER;
        let poll = client.poll(rig.now).expect("poll");
        if let Some(keep) = poll.keep_alive {
            let (_, got) = rig.send(&keep.message);
            rig.take(&mut client, &got);
        }
        timed_out.extend(
            poll.timed_out
                .into_iter()
                .filter(|id| *id == out.request_id)
                .map(|id| (n, id)),
        );
    }
    assert_eq!(
        timed_out,
        vec![(4, out.request_id)],
        "a retry restarts its timeout: once, a full idle timeout later"
    );
}

#[test]
fn a_lost_peer_ends_its_connection() {
    let mut rig = Rig::new(ServerKind::Model);
    let a = rig.join(2, "driver");
    let b = rig.join(3, "other");
    let events = rig.server.peer_lost(a.generation());
    assert_eq!(
        events,
        vec![ServerEvent::Ended {
            generation: a.generation(),
            reason: EndReason::PeerLost,
            cancelled: Vec::new(),
        }]
    );
    assert_eq!(rig.server.live(), vec![b.generation()]);
    assert!(rig.server.peer_lost(a.generation()).is_empty());
}

#[test]
fn an_idle_server_and_client_send_nothing_unasked() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let start = rig.now;
    let mut sent = 0;
    for ms in (0..=QUARTER / 1_000_000).step_by(250) {
        rig.now = start + ms * 1_000_000;
        assert!(rig.server.tick(rig.now).is_empty());
        sent += usize::from(client.poll(rig.now).expect("poll").keep_alive.is_some());
    }
    assert_eq!(sent, 1, "one keep-alive per quarter of the idle timeout");
}

#[test]
fn an_idle_connection_ends_before_a_late_call_a_late_answer_or_another_hello() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let running = client.request(step(1), rig.now).expect("request");
    let query = QueryId(rig.next_query + 1);
    rig.send(&running.message);
    let late = client.request(step(2), rig.now).expect("request");
    rig.now += IDLE;
    let (events, got) = rig.send(&late.message);
    assert!(runs(&events).is_empty(), "{events:?}");
    assert!(events.contains(&ServerEvent::Ended {
        generation: 1,
        reason: EndReason::Idle,
        cancelled: vec![running.request_id],
    }));
    assert!(answered(&events, query).finished);
    assert!(got.finished && got.messages.is_empty());

    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let running = client.request(step(1), rig.now).expect("request");
    let query = QueryId(rig.next_query + 1);
    rig.send(&running.message);
    rig.now += IDLE;
    let events = rig
        .server
        .reply(1, running.request_id, Ok(frame(1)), true, rig.now);
    assert_eq!(
        events,
        vec![
            ServerEvent::Finish { query },
            ServerEvent::Ended {
                generation: 1,
                reason: EndReason::Idle,
                cancelled: vec![running.request_id],
            }
        ]
    );

    let mut rig = Rig::new(ServerKind::Env);
    rig.join(2, "driver");
    rig.now += IDLE;
    let config = rig.client_config("other");
    let mut other = rig.dial(3, config).0.expect("handshake");
    let hello = other.hello(rig.now).expect("hello");
    let (events, got) = rig.send(&hello.message);
    assert!(events.contains(&ServerEvent::Ended {
        generation: 1,
        reason: EndReason::Idle,
        cancelled: Vec::new(),
    }));
    assert_eq!(
        rig.take(&mut other, &got),
        vec![Incoming::Welcome { generation: 2 }]
    );
}

fn terminal(events: &[ServerEvent], query: QueryId) -> usize {
    events
        .iter()
        .filter(|e| match e {
            ServerEvent::Send {
                query: q,
                last: true,
                ..
            }
            | ServerEvent::Finish { query: q } => *q == query,
            _ => false,
        })
        .count()
}

fn exhausted_end(events: &[ServerEvent]) -> bool {
    events.iter().any(|e| {
        matches!(
            e,
            ServerEvent::Ended {
                reason: EndReason::Exhausted,
                ..
            }
        )
    })
}

#[test]
fn an_exhausted_sender_ends_the_connection_and_each_query_once() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let out = client.request(step(1), rig.now).expect("request");
    let query = QueryId(rig.next_query + 1);
    rig.send(&out.message);
    rig.server.exhaust(1, Kind::ChannelNotice);
    let mut events = rig.server.tick(rig.now + QUARTER);
    assert!(exhausted_end(&events), "{events:?}");
    events.extend(rig.server.tick(rig.now + 2 * QUARTER));
    events.extend(
        rig.server
            .reply(1, out.request_id, Ok(frame(1)), true, rig.now),
    );
    assert_eq!(terminal(&events, query), 1, "{events:?}");
    assert!(rig.server.live().is_empty());

    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let out = client.request(step(1), rig.now).expect("request");
    let first = QueryId(rig.next_query + 1);
    rig.send(&out.message);
    rig.server
        .reply(1, out.request_id, Ok(frame(1)), false, rig.now);
    rig.server
        .reply(1, out.request_id, Ok(frame(2)), false, rig.now);
    rig.server.exhaust(1, Kind::ChannelReply);
    let again = client.retry(out.request_id, rig.now).expect("retry");
    let retry = QueryId(rig.next_query + 1);
    let (mut events, _) = rig.send(&again);
    assert!(exhausted_end(&events), "{events:?}");
    events.extend(
        rig.server
            .reply(1, out.request_id, Ok(frame(3)), true, rig.now),
    );
    assert_eq!(terminal(&events, first), 1, "{events:?}");
    assert_eq!(terminal(&events, retry), 1, "{events:?}");

    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let out = client.request(step(1), rig.now).expect("request");
    let query = QueryId(rig.next_query + 1);
    rig.send(&out.message);
    rig.server.exhaust(1, Kind::ChannelReply);
    let events = rig
        .server
        .reply(1, out.request_id, Ok(frame(1)), true, rig.now);
    assert!(exhausted_end(&events), "{events:?}");
    assert_eq!(terminal(&events, query), 1, "{events:?}");
}

#[test]
fn the_last_reply_index_is_kept_for_a_final_reply() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let out = client.request(step(1), rig.now).expect("request");
    let query = QueryId(rig.next_query + 1);
    rig.send(&out.message);
    rig.server.set_next_index(1, out.request_id, u32::MAX);
    let events = rig
        .server
        .reply(1, out.request_id, Ok(frame(1)), false, rig.now);
    assert!(events.contains(&ServerEvent::Cancel {
        generation: 1,
        request_id: out.request_id
    }));
    let got = answered(&events, query);
    assert!(got.finished, "{events:?}");
    let reply = client.open_raw(got.messages[0].clone());
    assert_eq!((reply.index, reply.last), (u32::MAX, true));
    assert!(reply.result.is_err());
    assert!(
        rig.server
            .reply(1, out.request_id, Ok(frame(2)), false, rig.now)
            .is_empty()
    );
}
