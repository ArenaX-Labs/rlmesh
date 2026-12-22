use super::*;
use crate::wire::channel::{ChannelOp, ChannelRequest};
use crate::wire::{Epoch, LeaseToken};

const IDLE: u64 = DEFAULT_IDLE_TIMEOUT_MS as u64 * 1_000_000;

#[test]
fn a_request_that_authenticates_but_does_not_decode_is_refused_unsupported_and_counts_as_heard() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let start = rig.now;
    rig.now = start + IDLE - 1;
    let unknown_arm = [0x08, 5, 0xf2, 0x01, 0x00];
    let msg = client.seal_bytes(Kind::ChannelRequest, &unknown_arm);
    let (events, got) = rig.send(&msg);
    assert!(runs(&events).is_empty());
    assert_eq!(got.messages.len(), 1, "answered: {events:?}");
    let reply = client.open_raw(got.messages[0].clone());
    assert_eq!(reply.request_id, 5);
    assert_eq!(
        reply.result.expect_err("refused").status,
        CtlStatus::Unsupported
    );
    assert_eq!(rig.server.counters().malformed, 1);
    assert!(
        rig.server.tick(start + IDLE).is_empty(),
        "the refused request counted as heard"
    );
    assert_eq!(rig.server.live(), vec![1]);
}

#[test]
fn a_pair_ignores_session_authority_fields_and_hands_the_handler_none() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let authority = |op| Operation::Env(LockstepRequest { request_id: 9, op });
    let step = LockstepOp::Step(LockstepStep {
        epoch: Epoch(3),
        lease_token: LeaseToken(4),
        step: 1,
        ..LockstepStep::default()
    });
    let reset = LockstepOp::Reset(crate::wire::LockstepReset {
        epoch: Epoch(3),
        lease_token: LeaseToken(4),
        ..crate::wire::LockstepReset::default()
    });
    for (id, op) in [(2, step), (3, reset)] {
        let request = ChannelRequest {
            epoch: 5,
            lease_token: 6,
            tick: 7,
            ..ChannelRequest::new(id, rig.now, ChannelOp::Call(authority(op)))
        };
        let (events, _) = rig.send(&client.seal_raw(&request));
        let [
            ServerEvent::Run {
                operation: Operation::Env(env),
                ..
            },
        ] = &events[..]
        else {
            panic!("{events:?}");
        };
        assert_eq!(env.request_id, 0);
        match &env.op {
            LockstepOp::Step(step) => {
                assert_eq!((step.epoch, step.lease_token), (Epoch(0), LeaseToken(0)));
                assert_eq!(step.step, 1);
            }
            LockstepOp::Reset(reset) => {
                assert_eq!((reset.epoch, reset.lease_token), (Epoch(0), LeaseToken(0)));
            }
            other => panic!("{other:?}"),
        }
    }
}

#[test]
fn a_message_under_the_wrong_kind_is_dropped_on_each_side() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let call = ChannelRequest::new(2, rig.now, ChannelOp::Call(step(1)));
    let plain = crate::wire::codec::encode_channel_request(&call);
    let msg = client.seal_bytes(Kind::ChannelControl, &plain);
    let (events, got) = rig.send(&msg);
    assert!(runs(&events).is_empty() && got.finished && got.messages.is_empty());
    assert_eq!(rig.server.counters().malformed, 1);

    let out = client.request(step(1), rig.now).expect("request");
    let answer = crate::wire::channel::ChannelReply {
        request_id: out.request_id,
        result: Ok(Some(crate::wire::channel::ChannelBody::Answer(frame(1)))),
        index: 0,
        last: true,
        sent_ns: 0,
    };
    let msg = rig.server.seal_as(1, Kind::ChannelNotice, &answer);
    assert!(matches!(
        client.open(msg, rig.now),
        Err(ChannelError::Wire(_))
    ));
    assert_eq!(client.in_flight(), vec![out.request_id]);
}

#[test]
fn request_id_zero_is_refused_on_a_live_connection_and_at_the_hello() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let zero = client.seal_raw(&ChannelRequest::new(0, rig.now, ChannelOp::Call(step(1))));
    let (events, got) = rig.send(&zero);
    assert!(runs(&events).is_empty());
    let reply = client.open_raw(got.messages[0].clone());
    assert_eq!(
        reply.result.expect_err("refused").status,
        CtlStatus::InvalidRequest
    );

    let config = rig.client_config("driver");
    let mut again = rig.dial_with(40, 2, config).0.expect("handshake");
    let hello = again.seal_raw(&ChannelRequest::new(
        0,
        rig.now,
        ChannelOp::Hello(crate::wire::channel::ChannelHello {
            supports: Vec::new(),
            requires: Vec::new(),
            build: String::new(),
            pair_revision: crate::wire::version::PAIR_REVISION,
        }),
    ));
    let (events, got) = rig.send(&hello);
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, ServerEvent::Opened { .. } | ServerEvent::Ended { .. }))
    );
    let reply = again.open_raw(got.messages[0].clone());
    assert_eq!(
        reply.result.expect_err("refused").status,
        CtlStatus::InvalidRequest
    );
    assert_eq!(rig.server.live(), vec![1]);
}

#[test]
fn a_lost_peer_with_a_call_in_flight_finishes_it_and_drops_its_late_answer() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let out = client.request(step(1), rig.now).expect("request");
    let query = QueryId(rig.next_query + 1);
    rig.send(&out.message);
    let events = rig.server.peer_lost(1);
    assert_eq!(
        events,
        vec![
            ServerEvent::Finish { query },
            ServerEvent::Ended {
                generation: 1,
                reason: EndReason::PeerLost,
                cancelled: vec![out.request_id],
            }
        ]
    );
    assert!(
        rig.server
            .reply(1, out.request_id, Ok(frame(1)), true, rig.now)
            .is_empty()
    );
}

#[test]
fn a_working_notice_after_the_last_reply_is_stray() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let out = client.request(step(1), rig.now).expect("request");
    let query = QueryId(rig.next_query + 1);
    rig.send(&out.message);
    let notice = rig
        .server
        .tick(rig.now + DEFAULT_IDLE_TIMEOUT_MS as u64 * 250_000);
    let notice = answered(&notice, query).messages.remove(0);
    let last = rig
        .server
        .reply(1, out.request_id, Ok(frame(1)), true, rig.now);
    rig.take(&mut client, &answered(&last, query));
    assert_eq!(
        client.open(notice, rig.now).expect("opens"),
        Incoming::Stray {
            request_id: out.request_id
        }
    );
}

/// Field 900 set to 1, which no message here defines.
const LATER_FIELD: [u8; 3] = [0xa0, 0x38, 1];

/// The live connection still runs a call.
fn still_serves(rig: &mut Rig, client: &mut ChannelClient) {
    let out = client.request(step(9), rig.now).expect("request");
    let (events, _) = rig.send(&out.message);
    assert_eq!(runs(&events), vec![(1, out.request_id)]);
}

#[test]
fn an_unknown_field_is_skipped_on_each_side() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let call = ChannelRequest::new(2, rig.now, ChannelOp::Call(step(1)));
    let mut plain = crate::wire::codec::encode_channel_request(&call);
    plain.extend_from_slice(&LATER_FIELD);
    let msg = client.seal_bytes(Kind::ChannelRequest, &plain);
    assert_eq!(runs(&rig.send(&msg).0), vec![(1, 2)]);

    let out = client.request(step(2), rig.now).expect("request");
    let mut plain =
        crate::wire::codec::encode_channel_reply(&crate::wire::channel::ChannelReply {
            request_id: out.request_id,
            result: Ok(Some(crate::wire::channel::ChannelBody::Answer(frame(1)))),
            index: 0,
            last: true,
            sent_ns: 0,
        });
    plain.extend_from_slice(&LATER_FIELD);
    let msg = rig.server.seal_bytes(1, Kind::ChannelReply, &plain);
    assert!(matches!(
        client.open(msg, rig.now),
        Ok(Incoming::Reply { last: true, .. })
    ));
}

#[test]
fn an_unknown_operation_is_refused_unrun_and_the_connection_kept() {
    // Field 9 of an env and of a model request, and control arm 14.
    let env = [0x08, 2, 0xa2, 0x01, 2, 0x4a, 0];
    let model = [0x08, 2, 0xaa, 0x01, 2, 0x4a, 0];
    let control = [0x08, 2, 0x72, 0];
    for (server, kind, body) in [
        (ServerKind::Env, Kind::ChannelRequest, &env[..]),
        (ServerKind::Model, Kind::ChannelRequest, &model[..]),
        (ServerKind::Env, Kind::ChannelControl, &control[..]),
    ] {
        let mut rig = Rig::new(server);
        let mut client = rig.join(2, "driver");
        let msg = client.seal_bytes(kind, body);
        let (events, got) = rig.send(&msg);
        assert!(runs(&events).is_empty());
        let reply = client.open_raw(got.messages[0].clone());
        assert_eq!(
            (reply.request_id, reply.result.expect_err("refused").status),
            (2, CtlStatus::Unsupported)
        );
        assert_eq!(rig.server.live(), vec![1]);
    }
}

#[test]
fn an_unknown_answer_fails_its_call_and_no_other() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    let out = client.request(step(1), rig.now).expect("request");
    rig.send(&out.message);
    let id = u8::try_from(out.request_id).expect("small");
    // Status OK, last, and body arm 22.
    let answer = [0x08, id, 0x10, 1, 0x28, 1, 0xb2, 0x01, 0];
    let msg = rig.server.seal_bytes(1, Kind::ChannelReply, &answer);
    assert!(matches!(
        client.open(msg, rig.now),
        Err(ChannelError::Wire(_))
    ));
    still_serves(&mut rig, &mut client);
}

#[test]
fn an_unknown_envelope_kind_or_version_gets_no_reply() {
    let mut rig = Rig::new(ServerKind::Env);
    let mut client = rig.join(2, "driver");
    for (at, later) in [(0, 2), (2, 28)] {
        let call = ChannelRequest::new(2, rig.now, ChannelOp::Call(step(1)));
        let mut msg = client.seal_raw(&call);
        msg[at] = later;
        let (events, got) = rig.send(&msg);
        assert!(runs(&events).is_empty() && got.messages.is_empty());
    }
    still_serves(&mut rig, &mut client);
}
