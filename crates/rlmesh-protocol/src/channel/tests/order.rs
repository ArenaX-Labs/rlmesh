use super::*;
use crate::wire::ModelRequest;
use crate::wire::channel::{ChannelBody, ChannelOp, ChannelReply, ChannelRequest};

fn describe() -> Operation {
    Operation::Model(ModelRequest::Describe)
}

fn only(client: &mut ChannelClient, got: &Answered) -> ChannelReply {
    assert_eq!(got.messages.len(), 1, "{got:?}");
    client.open_raw(got.messages[0].clone())
}

fn status(reply: &ChannelReply) -> CtlStatus {
    reply.result.clone().expect_err("refused").status
}

#[test]
fn an_env_refuses_a_call_below_the_highest_it_has_seen_unrun() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let first = client.request(step(1), rig.now).expect("request");
    let second = client.request(step(2), rig.now).expect("request");
    let (events, _) = rig.send(&second.message);
    assert_eq!(runs(&events), vec![(1, second.request_id)]);
    let (events, got) = rig.send(&first.message);
    assert!(runs(&events).is_empty(), "{events:?}");
    assert_eq!(status(&only(&mut client, &got)), CtlStatus::Expired);
}

#[test]
fn a_model_runs_calls_out_of_order_once_each_within_its_window() {
    let mut rig = Rig::new(ServerKind::Model);
    let mut client = rig.join(2, "driver");
    let first = client.request(describe(), rig.now).expect("request");
    let second = client.request(describe(), rig.now).expect("request");
    let (events, _) = rig.send(&second.message);
    assert_eq!(runs(&events), vec![(1, second.request_id)]);
    let (events, _) = rig.send(&first.message);
    assert_eq!(runs(&events), vec![(1, first.request_id)]);
    let again = client.retry(first.request_id, rig.now).expect("retry");
    let (events, _) = rig.send(&again);
    assert!(runs(&events).is_empty(), "attached, not run: {events:?}");

    let far = client.seal_raw(&ChannelRequest::new(80, ChannelOp::Call(describe())));
    assert_eq!(runs(&rig.send(&far).0), vec![(1, 80)]);
    let late = client.seal_raw(&ChannelRequest::new(10, ChannelOp::Call(describe())));
    let (events, got) = rig.send(&late);
    assert!(runs(&events).is_empty());
    assert_eq!(status(&only(&mut client, &got)), CtlStatus::Expired);

    let far = client.seal_raw(&ChannelRequest::new(81, ChannelOp::KeepAlive));
    rig.send(&far);
    let late = client.seal_raw(&ChannelRequest::new(11, ChannelOp::KeepAlive));
    let (_, got) = rig.send(&late);
    assert_eq!(status(&only(&mut client, &got)), CtlStatus::Expired);
}

#[test]
fn a_cancel_that_overtakes_its_call_makes_the_call_refused_when_it_arrives() {
    for kind in [ServerKind::Env, ServerKind::Model] {
        let mut rig = Rig::new(kind);
        let mut client = rig.join(2, "driver");
        let operation = match kind {
            ServerKind::Env => step(1),
            ServerKind::Model => describe(),
        };
        let held = client.request(operation, rig.now).expect("request");
        let cancel = client.cancel(held.request_id, rig.now).expect("cancel");
        let (events, got) = rig.send(&cancel.message);
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, ServerEvent::Cancel { .. }))
        );
        assert_eq!(
            rig.take(&mut client, &got),
            vec![Incoming::Ack {
                request_id: cancel.request_id,
                result: Ok(())
            }]
        );
        let (events, got) = rig.send(&held.message);
        assert!(runs(&events).is_empty(), "{kind}: {events:?}");
        assert_eq!(status(&only(&mut client, &got)), CtlStatus::Expired);
    }
}

#[test]
fn a_cancel_after_the_last_reply_leaves_the_completed_result() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let out = client.request(step(1), rig.now).expect("request");
    rig.send(&out.message);
    rig.server
        .reply(1, out.request_id, Ok(frame(4)), true, rig.now);
    let cancel = client.cancel(out.request_id, rig.now).expect("cancel");
    let (events, got) = rig.send(&cancel.message);
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, ServerEvent::Cancel { .. }))
    );
    assert_eq!(only(&mut client, &got).result, Ok(None));
    let again = client.seal_raw(&ChannelRequest::new(
        out.request_id,
        ChannelOp::Call(step(1)),
    ));
    let (events, got) = rig.send(&again);
    assert!(runs(&events).is_empty());
    assert_eq!(
        only(&mut client, &got).result,
        Ok(Some(ChannelBody::Answer(frame(4))))
    );
}

#[test]
fn a_cancel_naming_zero_itself_or_a_later_id_is_refused() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    for (id, target) in [(3, 0), (4, 4), (5, 9)] {
        let msg = client.seal_raw(&ChannelRequest::new(id, ChannelOp::Cancel(target)));
        let (_, got) = rig.send(&msg);
        assert_eq!(
            status(&only(&mut client, &got)),
            CtlStatus::InvalidRequest,
            "cancel {id} of {target}"
        );
    }
    let out = client.request(step(1), rig.now).expect("request");
    assert_eq!(out.request_id, 2);
    let (events, _) = rig.send(&out.message);
    assert_eq!(runs(&events), vec![(1, 2)], "no refused cancel touched it");
}

#[test]
fn keep_alives_and_cancels_neither_move_the_env_order_nor_evict_a_result() {
    let mut config = ServerConfig::new(address(ServerKind::Env), Clients::Any);
    config.limits.reply_window = 1;
    let mut rig = Rig::with(config);
    let mut client = rig.join(2, "driver");
    let held = client.request(step(1), rig.now).expect("request");
    for _ in 0..4 {
        rig.now += 8 * SECOND;
        let keep = client
            .poll(rig.now)
            .expect("poll")
            .keep_alive
            .expect("keep");
        let (_, got) = rig.send(&keep.message);
        rig.take(&mut client, &got);
    }
    let (events, _) = rig.send(&held.message);
    assert_eq!(runs(&events), vec![(1, held.request_id)]);
    rig.server
        .reply(1, held.request_id, Ok(frame(2)), true, rig.now);
    for _ in 0..4 {
        rig.now += 8 * SECOND;
        let keep = client
            .poll(rig.now)
            .expect("poll")
            .keep_alive
            .expect("keep");
        let (_, got) = rig.send(&keep.message);
        rig.take(&mut client, &got);
    }
    let again = client.retry(held.request_id, rig.now).expect("retry");
    let (_, got) = rig.send(&again);
    assert_eq!(
        only(&mut client, &got).result,
        Ok(Some(ChannelBody::Answer(frame(2))))
    );
}

#[test]
fn a_retried_keep_alive_or_cancel_gets_its_first_outcome() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    rig.now += 8 * SECOND;
    let keep = client
        .poll(rig.now)
        .expect("poll")
        .keep_alive
        .expect("keep");
    rig.send(&keep.message);
    let again = client.seal_raw(&ChannelRequest::new(keep.request_id, ChannelOp::KeepAlive));
    let (_, got) = rig.send(&again);
    assert_eq!(only(&mut client, &got).result, Ok(None));

    let out = client.request(step(1), rig.now).expect("request");
    rig.send(&out.message);
    let cancel = client.cancel(out.request_id, rig.now).expect("cancel");
    let (events, _) = rig.send(&cancel.message);
    assert!(
        events
            .iter()
            .any(|e| matches!(e, ServerEvent::Cancel { .. }))
    );
    let again = client.seal_raw(&ChannelRequest::new(
        cancel.request_id,
        ChannelOp::Cancel(out.request_id),
    ));
    let (events, got) = rig.send(&again);
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, ServerEvent::Cancel { .. })),
        "{events:?}"
    );
    assert_eq!(only(&mut client, &got).result, Ok(None));
}

#[test]
fn a_retried_hello_gets_the_welcome_again_and_opens_nothing() {
    let mut rig = Rig::new(ServerKind::Env);
    let config = rig.client_config("driver");
    let mut client = rig.dial(2, config).0.expect("handshake");
    let hello = client.hello(rig.now).expect("hello");
    let (events, _) = rig.send(&hello.message);
    assert!(
        events
            .iter()
            .any(|e| matches!(e, ServerEvent::Opened { .. }))
    );
    let again = client.retry(hello.request_id, rig.now).expect("retry");
    let (events, got) = rig.send(&again);
    assert!(
        events
            .iter()
            .all(|e| !matches!(e, ServerEvent::Opened { .. } | ServerEvent::Ended { .. })),
        "{events:?}"
    );
    assert_eq!(
        rig.take(&mut client, &got),
        vec![Incoming::Welcome { generation: 1 }]
    );
    let second = client.seal_raw(&ChannelRequest::new(
        5,
        ChannelOp::Hello(crate::wire::channel::ChannelHello {
            supports: Vec::new(),
            requires: Vec::new(),
            build: String::new(),
            pair_revision: crate::wire::version::PAIR_REVISION,
        }),
    ));
    let (_, got) = rig.send(&second);
    assert_eq!(status(&only(&mut client, &got)), CtlStatus::InvalidRequest);
    assert_eq!(rig.server.live(), vec![1]);
}
