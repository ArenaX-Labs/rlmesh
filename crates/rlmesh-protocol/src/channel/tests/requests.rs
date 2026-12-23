use super::*;
use crate::crypto::Kind;
use crate::wire::ModelRequest;
use crate::wire::channel::{ChannelOp, ChannelRequest};

fn answer(rig: &mut Rig, generation: u32, request_id: u64, byte: u8, last: bool) -> Answered {
    let events = rig
        .server
        .reply(generation, request_id, Ok(frame(byte)), last, rig.now);
    let query = events
        .iter()
        .find_map(|e| match e {
            ServerEvent::Send { query, .. } => Some(*query),
            _ => None,
        })
        .expect("a reply");
    answered(&events, query)
}

#[test]
fn a_retried_request_gets_its_first_reply_and_never_runs_twice() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let out = client.request(step(1), rig.now).expect("request");
    let (events, _) = rig.send(&out.message);
    assert_eq!(runs(&events).len(), 1);
    let lost = answer(&mut rig, 1, out.request_id, 7, true);
    assert!(lost.finished);

    for _ in 0..4 {
        rig.now += DEFAULT_IDLE_TIMEOUT_MS as u64 * 250_000;
        let poll = client.poll(rig.now).expect("poll");
        assert!(!poll.silent, "acknowledged keep-alives hold the connection");
        let keep = poll.keep_alive.expect("a keep-alive");
        let (_, got) = rig.send(&keep.message);
        rig.take(&mut client, &got);
    }
    assert_eq!(client.in_flight(), vec![out.request_id]);
    let again = client.retry(out.request_id, rig.now).expect("retry");
    assert_ne!(again, out.message, "a new sequence number");
    let (events, got) = rig.send(&again);
    assert!(runs(&events).is_empty(), "not run again: {events:?}");
    assert!(got.finished);
    assert_eq!(
        rig.take(&mut client, &got),
        vec![Incoming::Reply {
            request_id: out.request_id,
            index: 0,
            last: true,
            result: Ok(frame(7)),
        }]
    );
    let (_, got) = rig.send(&again);
    assert!(
        got.finished && got.messages.is_empty(),
        "the replayed copy is dropped"
    );
    assert_eq!(rig.server.counters().unauthenticated, 1);
}

#[test]
fn a_retry_of_a_running_request_attaches_to_it() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let out = client.request(step(1), rig.now).expect("request");
    let first_query = QueryId(rig.next_query + 1);
    rig.send(&out.message);
    let first = answer(&mut rig, 1, out.request_id, 1, false);
    assert!(!first.finished);
    let taken = rig.take(&mut client, &first);
    assert!(matches!(
        taken[..],
        [Incoming::Reply {
            index: 0,
            last: false,
            ..
        }]
    ));

    let again = client.retry(out.request_id, rig.now).expect("retry");
    let (events, got) = rig.send(&again);
    assert!(runs(&events).is_empty());
    assert!(
        answered(&events, first_query).finished,
        "the first query is let go"
    );
    assert!(!got.finished);
    assert_eq!(
        rig.take(&mut client, &got),
        vec![Incoming::Duplicate {
            request_id: out.request_id,
            index: 0
        }]
    );
    let rest = answer(&mut rig, 1, out.request_id, 2, true);
    assert!(rest.finished);
    assert_eq!(
        rig.take(&mut client, &rest),
        vec![Incoming::Reply {
            request_id: out.request_id,
            index: 1,
            last: true,
            result: Ok(frame(2)),
        }]
    );
}

#[test]
fn a_request_older_than_the_reply_window_is_stale() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let first = client.request(step(0), rig.now).expect("request");
    rig.send(&first.message);
    answer(&mut rig, 1, first.request_id, 0, true);
    for n in 1..=DEFAULT_REPLY_WINDOW {
        let out = client
            .request(step(u64::from(n)), rig.now)
            .expect("request");
        rig.send(&out.message);
        let got = answer(&mut rig, 1, out.request_id, 0, true);
        rig.take(&mut client, &got);
    }
    let again = client.retry(first.request_id, rig.now).expect("retry");
    let (events, got) = rig.send(&again);
    assert!(runs(&events).is_empty());
    let status = refusal(&rig.take(&mut client, &got));
    assert_eq!(status, CtlStatus::Expired);
    assert!(client.in_flight().is_empty());
}

#[test]
fn the_reply_window_holds_by_bytes_too() {
    let mut config = ServerConfig::new(address(ServerKind::Env), Clients::Any);
    config.reply_window_bytes = 200;
    let mut rig = Rig::with(config);
    let mut client = rig.join(2, "driver");
    let big = |byte| {
        Answer::Env(LockstepResponse {
            request_id: 0,
            result: LockstepResult::Frame(bytes::Bytes::from(vec![byte; 120])),
        })
    };
    let mut ids = Vec::new();
    for byte in 1..=2 {
        let out = client.request(step(1), rig.now).expect("request");
        rig.send(&out.message);
        rig.server
            .reply(1, out.request_id, Ok(big(byte)), true, rig.now);
        ids.push(out.request_id);
    }
    let evicted = client.retry(ids[0], rig.now).expect("retry");
    let (events, got) = rig.send(&evicted);
    assert!(runs(&events).is_empty());
    assert_eq!(refusal(&rig.take(&mut client, &got)), CtlStatus::Expired);
    let kept = client.retry(ids[1], rig.now).expect("retry");
    let (_, got) = rig.send(&kept);
    assert_eq!(
        rig.take(&mut client, &got),
        vec![Incoming::Reply {
            request_id: ids[1],
            index: 0,
            last: true,
            result: Ok(big(2)),
        }]
    );
}

#[test]
fn a_client_refuses_the_other_kind_before_sealing_anything() {
    let mut rig = Rig::new(ServerKind::Model);
    let mut client = rig.join(2, "driver");
    for operation in [step(1), Operation::EnvDescribe] {
        assert!(matches!(
            client.request(operation, rig.now),
            Err(ChannelError::WrongServer(ServerKind::Model))
        ));
    }
    assert!(client.in_flight().is_empty());
    let describe = client
        .request(Operation::Model(ModelRequest::Describe), rig.now)
        .expect("request");
    assert_eq!(describe.request_id, 2, "no id was spent on a refusal");
    let (events, _) = rig.send(&describe.message);
    assert_eq!(runs(&events), vec![(1, describe.request_id)]);
}

fn hand_sealed(rig: &mut Rig, client: &mut ChannelClient, id: u64, op: ChannelOp) -> CtlStatus {
    let msg = client.seal_raw(&ChannelRequest::new(id, op));
    let (events, got) = rig.send(&msg);
    assert!(runs(&events).is_empty(), "{events:?}");
    let reply = client.open_raw(got.messages[0].clone());
    assert!(reply.last);
    reply.result.expect_err("refused").status
}

#[test]
fn a_server_refuses_an_operation_of_the_other_kind_unrun() {
    let mut rig = Rig::new(ServerKind::Model);
    let mut client = rig.join(2, "driver");
    assert_eq!(
        hand_sealed(&mut rig, &mut client, 2, ChannelOp::Call(step(1))),
        CtlStatus::Unsupported
    );

    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let describe = ChannelOp::Call(Operation::Model(ModelRequest::Describe));
    assert_eq!(
        hand_sealed(&mut rig, &mut client, 2, describe),
        CtlStatus::Unsupported
    );
}

#[test]
fn a_cancelled_request_is_stopped_and_its_late_reply_dropped() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let out = client.request(step(1), rig.now).expect("request");
    let query = QueryId(rig.next_query + 1);
    rig.send(&out.message);
    let cancel = client.cancel(out.request_id, rig.now).expect("cancel");
    let (events, got) = rig.send(&cancel.message);
    assert!(events.contains(&ServerEvent::Cancel {
        generation: 1,
        request_id: out.request_id
    }));
    assert!(answered(&events, query).finished);
    assert_eq!(
        rig.take(&mut client, &got),
        vec![Incoming::Ack {
            request_id: cancel.request_id,
            result: Ok(())
        }]
    );
    assert!(
        rig.server
            .reply(1, out.request_id, Ok(frame(1)), true, rig.now)
            .is_empty()
    );
    assert!(client.in_flight().is_empty());
}

#[test]
fn a_close_ends_the_connection_at_once_and_frees_an_exclusive_server() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let running = client.request(step(1), rig.now).expect("request");
    rig.send(&running.message);
    let close = client.close(rig.now).expect("close");
    let (events, got) = rig.send(&close.message);
    assert!(got.finished);
    assert!(events.contains(&ServerEvent::Ended {
        generation: 1,
        reason: EndReason::Closed,
        cancelled: vec![running.request_id],
    }));
    assert!(rig.server.live().is_empty());
    assert!(matches!(
        client.request(step(2), rig.now),
        Err(ChannelError::Closed)
    ));
    rig.join(3, "other");
}

#[test]
fn a_request_over_the_size_limit_is_refused_unrun() {
    let mut config = ServerConfig::new(address(ServerKind::Env), Clients::Any);
    config.limits.max_message_bytes = 64;
    let mut rig = Rig::with(config);
    let mut client = rig.join(2, "driver");
    let big = Operation::Env(LockstepRequest {
        request_id: 0,
        op: LockstepOp::Step(LockstepStep {
            commands: vec![crate::wire::PartValues {
                channel: crate::wire::ChannelId(1),
                payload: bytes::Bytes::from(vec![0; 100]),
            }],
            ..LockstepStep::default()
        }),
    });
    let out = client.request(big, rig.now).expect("request");
    let (events, got) = rig.send(&out.message);
    assert!(runs(&events).is_empty());
    assert_eq!(
        refusal(&rig.take(&mut client, &got)),
        CtlStatus::InvalidRequest
    );
}

#[test]
fn a_client_sends_nothing_before_the_welcome_and_takes_answers_in_order() {
    let mut rig = Rig::new(ServerKind::Env);
    let config = rig.client_config("driver");
    let mut client = rig.dial(2, config).0.expect("joined");
    assert!(matches!(
        client.request(step(1), rig.now),
        Err(ChannelError::NotOpen)
    ));
    let hello = client.hello(rig.now).expect("hello");
    assert!(matches!(client.hello(rig.now), Err(ChannelError::NotOpen)));
    let (_, got) = rig.send(&hello.message);
    rig.take(&mut client, &got);
    let out = client.request(step(1), rig.now).expect("request");
    assert!(out.request_id > hello.request_id);
    rig.send(&out.message);
    let first = rig
        .server
        .reply(1, out.request_id, Ok(frame(1)), false, rig.now);
    let second = rig
        .server
        .reply(1, out.request_id, Ok(frame(2)), true, rig.now);
    let query = QueryId(rig.next_query);
    let second = answered(&second, query).messages.remove(0);
    assert!(matches!(
        client.open(second, rig.now),
        Err(ChannelError::Gap {
            expected: 0,
            got: 1,
            ..
        })
    ));
    let first = answered(&first, query).messages.remove(0);
    assert!(matches!(
        client.open(first, rig.now),
        Ok(Incoming::Reply {
            index: 0,
            last: false,
            ..
        })
    ));
}

fn small_limit() -> Rig {
    let mut config = ServerConfig::new(address(ServerKind::Env), Clients::Any);
    config.limits.max_message_bytes = 64;
    Rig::with(config)
}

fn big_step() -> Operation {
    Operation::Env(LockstepRequest {
        request_id: 0,
        op: LockstepOp::Step(LockstepStep {
            commands: vec![crate::wire::PartValues {
                channel: crate::wire::ChannelId(1),
                payload: bytes::Bytes::from(vec![0; 100]),
            }],
            ..LockstepStep::default()
        }),
    })
}

#[test]
fn an_oversized_request_is_refused_by_its_id_without_decoding_the_rest() {
    let mut rig = small_limit();
    let mut client = rig.join(2, "driver");
    let mut body = vec![0x08, 5, 0xa2, 0x01, 100];
    body.extend([0xff; 100]);
    let msg = client.seal_bytes(Kind::ChannelRequest, &body);
    let (events, got) = rig.send(&msg);
    assert!(runs(&events).is_empty());
    assert_eq!(got.messages.len(), 1, "answered, not dropped: {events:?}");
    let reply = client.open_raw(got.messages[0].clone());
    assert_eq!(reply.request_id, 5);
    assert_eq!(
        reply.result.expect_err("refused").status,
        CtlStatus::InvalidRequest
    );
    assert_eq!(rig.server.counters().malformed, 0);
}

#[test]
fn an_oversized_retry_leaves_the_running_request_its_query() {
    let mut rig = small_limit();
    let mut client = rig.join(2, "driver");
    let out = client.request(step(1), rig.now).expect("request");
    let first = QueryId(rig.next_query + 1);
    rig.send(&out.message);
    let msg = client.seal_raw(&ChannelRequest::new(
        out.request_id,
        ChannelOp::Call(big_step()),
    ));
    let (events, got) = rig.send(&msg);
    assert!(
        !answered(&events, first).finished,
        "the running query is kept"
    );
    let refused = client.open_raw(got.messages[0].clone());
    assert_eq!(
        refused.result.expect_err("refused").status,
        CtlStatus::InvalidRequest
    );
    let events = rig
        .server
        .reply(1, out.request_id, Ok(frame(1)), true, rig.now);
    assert!(answered(&events, first).finished, "{events:?}");
}

#[test]
fn an_oversized_hello_is_refused_before_it_supersedes_anything() {
    let mut rig = small_limit();
    rig.join(2, "driver");
    let mut config = rig.client_config("driver");
    config.build = "x".repeat(100);
    let mut again = rig.dial(2, config).0.expect("handshake");
    let hello = again.hello(rig.now).expect("hello");
    let (events, got) = rig.send(&hello.message);
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, ServerEvent::Ended { .. } | ServerEvent::Opened { .. })),
        "{events:?}"
    );
    match again.open(got.messages[0].clone(), rig.now) {
        Err(ChannelError::Refused(err)) => assert_eq!(err.status, CtlStatus::InvalidRequest),
        other => panic!("{other:?}"),
    }
    assert_eq!(rig.server.live(), vec![1]);
    assert_eq!(rig.server.candidates(), 0);
}

#[test]
fn the_largest_limit_takes_requests() {
    let mut config = ServerConfig::new(address(ServerKind::Env), Clients::Any);
    config.limits.max_message_bytes = u32::MAX;
    let mut rig = Rig::with(config);
    let mut client = rig.join(2, "driver");
    let out = client.request(big_step(), rig.now).expect("request");
    let (events, _) = rig.send(&out.message);
    assert_eq!(runs(&events), vec![(1, out.request_id)]);
}

#[test]
fn a_retry_takes_the_query_only_from_an_older_attempt() {
    for retry_first in [false, true] {
        let mut rig = Rig::new(ServerKind::Env);
        let mut client = rig.join(2, "driver");
        let out = client.request(step(1), rig.now).expect("request");
        let again = client.retry(out.request_id, rig.now).expect("retry");
        let (early, late) = if retry_first {
            (&again, &out.message)
        } else {
            (&out.message, &again)
        };
        let (q_early, q_late) = (QueryId(rig.next_query + 1), QueryId(rig.next_query + 2));
        let (events, _) = rig.send(early);
        assert_eq!(runs(&events), vec![(1, out.request_id)]);
        let (events, _) = rig.send(late);
        assert!(runs(&events).is_empty());
        let keeper = if retry_first {
            assert_eq!(
                events,
                vec![ServerEvent::Finish { query: q_late }],
                "the delayed first attempt is finished alone"
            );
            q_early
        } else {
            assert_eq!(events, vec![ServerEvent::Finish { query: q_early }]);
            q_late
        };
        let events = rig
            .server
            .reply(1, out.request_id, Ok(frame(1)), true, rig.now);
        assert!(
            matches!(&events[..], [ServerEvent::Send { query, last: true, .. }] if *query == keeper),
            "{events:?}"
        );
    }
}

#[test]
fn the_server_refuses_calls_over_its_in_flight_bound_unrun() {
    let mut config = ServerConfig::new(address(ServerKind::Model), Clients::Any);
    config.limits.max_in_flight = 2;
    let mut rig = Rig::with(config);
    let mut client = rig.join(2, "driver");
    assert_eq!(client.limits().max_in_flight, 2);
    for _ in 0..2 {
        let out = client
            .request(Operation::Model(ModelRequest::Describe), rig.now)
            .expect("request");
        assert_eq!(runs(&rig.send(&out.message).0).len(), 1);
    }
    let third = client
        .request(Operation::Model(ModelRequest::Describe), rig.now)
        .expect("request");
    let (events, got) = rig.send(&third.message);
    assert!(runs(&events).is_empty());
    assert_eq!(refusal(&rig.take(&mut client, &got)), CtlStatus::Busy);
}

#[test]
fn a_running_request_keeps_a_bounded_prefix_and_a_retry_past_it_is_expired() {
    let mut config = ServerConfig::new(address(ServerKind::Env), Clients::Any);
    config.reply_window_bytes = 200;
    let mut rig = Rig::with(config);
    let mut client = rig.join(2, "driver");
    let big = |byte| {
        Answer::Env(LockstepResponse {
            request_id: 0,
            result: LockstepResult::Frame(bytes::Bytes::from(vec![byte; 120])),
        })
    };
    let out = client.request(step(1), rig.now).expect("request");
    let first = QueryId(rig.next_query + 1);
    rig.send(&out.message);
    for byte in 1..=2 {
        let events = rig
            .server
            .reply(1, out.request_id, Ok(big(byte)), false, rig.now);
        rig.take(&mut client, &answered(&events, first));
    }
    let again = client.retry(out.request_id, rig.now).expect("retry");
    let (events, got) = rig.send(&again);
    assert!(!answered(&events, first).finished, "{events:?}");
    assert_eq!(got.messages.len(), 1, "no prefix resent: {events:?}");
    assert_eq!(
        client
            .open_raw(got.messages[0].clone())
            .result
            .expect_err("refused")
            .status,
        CtlStatus::Expired
    );
    let events = rig
        .server
        .reply(1, out.request_id, Ok(big(3)), true, rig.now);
    assert!(answered(&events, first).finished);
    let again = client.seal_raw(&ChannelRequest::new(
        out.request_id,
        ChannelOp::Call(step(1)),
    ));
    let (events, got) = rig.send(&again);
    assert!(runs(&events).is_empty());
    assert_eq!(
        client
            .open_raw(got.messages[0].clone())
            .result
            .expect_err("refused")
            .status,
        CtlStatus::Expired
    );
}

#[test]
fn a_result_too_large_to_keep_still_moves_the_reply_window() {
    let mut config = ServerConfig::new(address(ServerKind::Env), Clients::Any);
    config.limits.reply_window = 1;
    config.reply_window_bytes = 200;
    let mut rig = Rig::with(config);
    let mut client = rig.join(2, "driver");
    let small = client.request(step(1), rig.now).expect("request");
    rig.send(&small.message);
    rig.server
        .reply(1, small.request_id, Ok(frame(1)), true, rig.now);
    let large = client.request(step(2), rig.now).expect("request");
    rig.send(&large.message);
    let huge = Answer::Env(LockstepResponse {
        request_id: 0,
        result: LockstepResult::Frame(bytes::Bytes::from(vec![0; 300])),
    });
    rig.server
        .reply(1, large.request_id, Ok(huge), true, rig.now);
    for id in [small.request_id, large.request_id] {
        let again = client.retry(id, rig.now).expect("retry");
        let (events, got) = rig.send(&again);
        assert!(runs(&events).is_empty());
        assert_eq!(
            refusal(&rig.take(&mut client, &got)),
            CtlStatus::Expired,
            "{id}"
        );
    }
}

#[test]
fn an_env_describe_runs_on_an_env_and_is_refused_by_a_model() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let out = client
        .request(Operation::EnvDescribe, rig.now)
        .expect("request");
    let (events, _) = rig.send(&out.message);
    assert!(events.contains(&ServerEvent::Run {
        generation: 1,
        request_id: out.request_id,
        operation: Operation::EnvDescribe,
    }));

    let mut rig = Rig::new(ServerKind::Model);
    let mut client = rig.join(2, "driver");
    assert!(matches!(
        client.request(Operation::EnvDescribe, rig.now),
        Err(ChannelError::WrongServer(ServerKind::Model))
    ));
    let msg = client.seal_raw(&ChannelRequest::new(
        2,
        ChannelOp::Call(Operation::EnvDescribe),
    ));
    let (events, got) = rig.send(&msg);
    assert!(runs(&events).is_empty());
    let reply = client.open_raw(got.messages[0].clone());
    assert_eq!(
        reply.result.expect_err("refused").status,
        CtlStatus::Unsupported
    );
}

fn predict(rows: &[usize]) -> Operation {
    Operation::Model(ModelRequest::Predict(
        rows.iter()
            .map(|&bytes| crate::wire::ModelGroup {
                route: "route".into(),
                observation: vec![bytes::Bytes::from(vec![7; bytes])],
                ..crate::wire::ModelGroup::default()
            })
            .collect(),
    ))
}

#[test]
fn a_call_counts_its_request_with_its_id_at_its_widest() {
    let calls = [
        (ServerKind::Env, step(1)),
        (ServerKind::Env, big_step()),
        (ServerKind::Model, predict(&[])),
        (ServerKind::Model, predict(&[0, 3])),
        (ServerKind::Model, predict(&[300, 70_000])),
    ];
    for (kind, operation) in calls {
        let request = |id| ChannelRequest::new(id, ChannelOp::Call(operation.clone()));
        let len = |id| PlainMessage::new(codec::ChannelMessage::request(&request(id))).len();
        let widest = len(u64::MAX);
        assert_eq!(call_len(&operation), widest, "{operation:?}");
        for id in [1, 5, 300, u64::MAX - 1] {
            assert!(len(id) <= widest);
            assert_eq!(counted_len(len(id), id), widest);
        }
        let mut config = ServerConfig::new(address(kind), Clients::Any);
        config.limits.max_message_bytes = u32::try_from(widest).unwrap();
        // The limit covers the hello too, so one with no features fits it.
        config.requires.clear();
        let mut rig = Rig::with(config);
        rig.now = 3 * SECOND;
        let mut bare = rig.client_config("driver");
        bare.supports.clear();
        let mut client = rig.join_as(2, bare);
        let prepared = client
            .prepare_request(operation.clone(), rig.now)
            .expect("request");
        assert_eq!(prepared.counted_len(), widest);
        let (events, _) = rig.send(&prepared.message.seal().expect("sealed"));
        assert_eq!(
            runs(&events),
            vec![(1, prepared.request_id)],
            "a server at the count's limit runs it"
        );
    }
}
