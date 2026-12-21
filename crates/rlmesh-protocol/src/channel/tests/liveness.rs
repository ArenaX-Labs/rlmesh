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
fn a_connection_that_hears_nothing_for_the_idle_timeout_falls_silent_and_closes() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let heard = rig.now;
    let first = client.request(step(1), rig.now).expect("request");
    let second = client.request(step(2), rig.now).expect("request");
    for message in [&first.message, &second.message] {
        rig.send(message);
    }
    assert_eq!(client.next_deadline(), Some(heard + QUARTER));
    for n in 1..4 {
        let poll = client.poll(heard + n * QUARTER).expect("poll");
        assert!(!poll.silent && poll.timed_out.is_empty());
        let keep = poll.keep_alive.expect("keep-alives go out");
        rig.now = heard + n * QUARTER;
        rig.send(&keep.message);
    }
    assert_eq!(client.next_deadline(), Some(heard + IDLE));
    assert!(!client.poll(heard + IDLE - 1).expect("poll").silent);
    let poll = client.poll(heard + IDLE).expect("poll");
    assert!(poll.silent);
    assert_eq!(
        poll.timed_out
            .iter()
            .filter(|id| **id <= 3)
            .copied()
            .collect::<Vec<_>>(),
        vec![first.request_id, second.request_id],
        "every call fails together"
    );
    assert!(!client.is_open());
    assert!(client.in_flight().is_empty());
    assert_eq!(client.next_deadline(), None);
    assert_eq!(
        client.poll(heard + 2 * IDLE).expect("poll"),
        Poll::default()
    );
    let close = poll.close.expect("a close, best effort");
    rig.now = heard + IDLE;
    let (events, _) = rig.send(&close.message);
    assert!(events.contains(&ServerEvent::Ended {
        generation: 1,
        reason: EndReason::Closed,
        cancelled: vec![first.request_id, second.request_id],
    }));
}

#[test]
fn an_idle_connection_whose_keep_alives_go_unanswered_closes() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let heard = rig.now;
    let mut sent = 0;
    for n in 1..4 {
        sent += usize::from(
            client
                .poll(heard + n * QUARTER)
                .expect("poll")
                .keep_alive
                .is_some(),
        );
    }
    assert_eq!(sent, 3);
    let poll = client.poll(heard + IDLE).expect("poll");
    assert!(poll.silent && poll.keep_alive.is_none());
    assert!(!client.is_open());
}

#[test]
fn any_authenticated_message_holds_the_connection_and_nothing_else_does() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let out = client.request(step(1), rig.now).expect("request");
    let query = QueryId(rig.next_query + 1);
    rig.send(&out.message);
    let mut heard = rig.now;
    for n in 1..=12 {
        rig.now = heard + QUARTER;
        let poll = client.poll(rig.now).expect("poll");
        assert!(!poll.silent, "round {n}");
        match n % 3 {
            0 => {
                let keep = poll.keep_alive.expect("keep");
                let (_, got) = rig.send(&keep.message);
                rig.take(&mut client, &got);
            }
            1 => {
                let events = rig.server.tick(rig.now);
                rig.take(&mut client, &answered(&events, query));
            }
            _ => {
                let stray = rig.server.seal_raw(
                    1,
                    &crate::wire::channel::ChannelReply {
                        request_id: 9_999,
                        result: Ok(None),
                        index: 0,
                        last: true,
                        sent_ns: rig.now,
                    },
                );
                assert_eq!(
                    client.open(stray, rig.now).expect("opens"),
                    Incoming::Stray { request_id: 9_999 }
                );
            }
        }
        heard = rig.now;
    }
    let mut forged = rig.server.seal_raw(
        1,
        &crate::wire::channel::ChannelReply {
            request_id: out.request_id,
            result: Ok(Some(crate::wire::channel::ChannelBody::Working)),
            index: 0,
            last: false,
            sent_ns: rig.now,
        },
    );
    let at = forged.len() - 1;
    forged[at] ^= 1;
    assert!(client.open(forged, heard + IDLE - 1).is_err());
    assert!(client.poll(heard + IDLE).expect("poll").silent);
}

#[test]
fn a_call_past_its_deadline_is_cancelled_though_working_notices_hold_it() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let out = client.request(step(1), rig.now).expect("request");
    let query = QueryId(rig.next_query + 1);
    rig.send(&out.message);
    let start = rig.now;
    let deadline = start + 2 * IDLE;
    client
        .set_deadline(out.request_id, deadline)
        .expect("deadline");
    assert!(matches!(
        client.set_deadline(out.request_id + 1, deadline),
        Err(ChannelError::UnknownRequest(_))
    ));
    let mut n = 1;
    while start + n * QUARTER < deadline {
        rig.now = start + n * QUARTER;
        let events = rig.server.tick(rig.now);
        rig.take(&mut client, &answered(&events, query));
        let poll = client.poll(rig.now).expect("poll");
        assert!(poll.expired.is_empty() && !poll.silent);
        if let Some(keep) = poll.keep_alive {
            let (_, got) = rig.send(&keep.message);
            rig.take(&mut client, &got);
        }
        n += 1;
    }
    assert_eq!(client.next_deadline(), Some(deadline));
    rig.now = deadline;
    let poll = client.poll(rig.now).expect("poll");
    let [expired] = &poll.expired[..] else {
        panic!("one call expired: {poll:?}");
    };
    assert_eq!(expired.request_id, out.request_id);
    assert!(!client.in_flight().contains(&out.request_id));
    let cancel = expired.cancel.clone().expect("a cancel");
    let (events, got) = rig.send(&cancel.message);
    assert!(events.contains(&ServerEvent::Cancel {
        generation: 1,
        request_id: out.request_id
    }));
    assert!(matches!(
        rig.take(&mut client, &got)[..],
        [Incoming::Ack { result: Ok(()), .. }]
    ));
    assert!(client.is_open(), "the connection stays open");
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

#[test]
fn a_link_seen_moving_holds_both_sides_and_the_idle_timeout_counts_from_its_last_motion() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let heard = rig.now;
    let generation = client.generation();
    client.request(step(1), heard).expect("request");
    let mut last = heard;
    for n in 1..=12 {
        rig.now = heard + n * QUARTER;
        let poll = client.poll(rig.now).expect("poll");
        assert!(!poll.silent, "round {n}");
        assert!(
            poll.keep_alive.is_some(),
            "keep-alives still go out, unanswered"
        );
        assert!(rig.server.tick(rig.now).is_empty(), "round {n}");
        last = rig.now - QUARTER / 2;
        client.peer_active(last, u64::MAX);
        rig.server.peer_active(&[(generation, last)], u64::MAX);
    }
    client.peer_active(heard, u64::MAX);
    rig.server.peer_active(&[(generation, heard)], u64::MAX);
    rig.server
        .peer_active(&[(generation + 1, last + IDLE)], u64::MAX);
    assert!(!client.poll(last + IDLE - 1).expect("poll").silent);
    assert!(rig.server.tick(last + IDLE - 1).is_empty());
    assert!(client.poll(last + IDLE).expect("poll").silent);
    assert!(rig.server.tick(last + IDLE).contains(&ServerEvent::Ended {
        generation,
        reason: EndReason::Idle,
        cancelled: Vec::new(),
    }));
    client.peer_active(last + IDLE, u64::MAX);
    assert!(!client.is_open() && client.next_deadline().is_none());
}

#[test]
fn link_motion_holds_a_connection_only_so_long_past_the_last_authenticated_message() {
    const HOLD: u64 = 3 * QUARTER;
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let start = rig.now;
    let generation = client.generation();
    assert_eq!(rig.server.peer_active(&[], HOLD), Some(start + IDLE));
    rig.now = start + QUARTER;
    let keep = client.poll(rig.now).expect("poll").keep_alive.expect("due");
    let (_, got) = rig.send(&keep.message);
    rig.take(&mut client, &got);
    let heard = rig.now;
    client.request(step(1), heard).expect("request");
    let moving = heard + 10 * IDLE;
    client.peer_active(moving, HOLD);
    assert_eq!(
        rig.server.peer_active(&[(generation, moving)], HOLD),
        Some(heard + HOLD + IDLE),
        "credited up to the hold past the keep-alive, never to the motion"
    );
    let silent = heard + HOLD + IDLE;
    let mut at = heard;
    while at + QUARTER < silent {
        at += QUARTER;
        assert!(!client.poll(at).expect("poll").silent, "{at}");
    }
    assert!(!client.poll(silent - 1).expect("poll").silent);
    assert!(rig.server.tick(silent - 1).is_empty());
    assert!(client.poll(silent).expect("poll").silent);
    assert!(rig.server.tick(silent).contains(&ServerEvent::Ended {
        generation,
        reason: EndReason::Idle,
        cancelled: Vec::new(),
    }));
}

#[test]
fn link_motion_holds_a_client_whose_only_call_expired() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let heard = rig.now;
    let out = client.request(step(1), heard).expect("request");
    client
        .set_deadline(out.request_id, heard + QUARTER / 2)
        .expect("deadline");
    let poll = client.poll(heard + QUARTER / 2).expect("poll");
    assert_eq!(poll.expired.len(), 1, "{poll:?}");
    assert!(!client.in_flight().contains(&out.request_id));
    let mut last = heard;
    for n in 1..=8 {
        rig.now = heard + n * QUARTER;
        assert!(!client.poll(rig.now).expect("poll").silent, "quarter {n}");
        last = rig.now - QUARTER / 2;
        client.peer_active(last, u64::MAX);
    }
    assert!(!client.poll(last + IDLE - 1).expect("poll").silent);
    assert!(client.poll(last + IDLE).expect("poll").silent);
}

#[test]
fn a_server_credits_each_connection_only_with_its_own_links_motion() {
    let mut rig = Rig::new(ServerKind::Model);
    let a = rig.join(2, "driver").generation();
    let b = rig.join(3, "other").generation();
    let start = rig.now;
    let moved = start + IDLE / 2;
    let seen = [(b + 7, moved + 1), (a, moved), (a, start + 1)];
    assert_eq!(
        rig.server.peer_active(&seen, u64::MAX),
        Some(start + IDLE),
        "the first to fall idle is the one whose link did not move"
    );
    assert!(rig.server.tick(start + IDLE).contains(&ServerEvent::Ended {
        generation: b,
        reason: EndReason::Idle,
        cancelled: Vec::new(),
    }));
    assert_eq!(rig.server.live(), vec![a]);
    assert_eq!(rig.server.peer_active(&[], u64::MAX), Some(moved + IDLE));
    assert!(rig.server.tick(moved + IDLE - 1).is_empty());
    assert!(rig.server.tick(moved + IDLE).contains(&ServerEvent::Ended {
        generation: a,
        reason: EndReason::Idle,
        cancelled: Vec::new(),
    }));
}
