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
