#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::time::Duration;

use bytes::Bytes;

use super::*;
use crate::channel::{ListenOptions, handler_fn, listen};
use crate::wire::{ChannelId, LockstepOp, LockstepRequest, LockstepStep, PartValues, ServerKind};

fn large_step() -> Operation {
    Operation::Env(LockstepRequest {
        request_id: 0,
        op: LockstepOp::Step(LockstepStep {
            step: 1,
            commands: vec![PartValues {
                channel: ChannelId(1),
                payload: Bytes::from(vec![7_u8; 8 << 20]),
            }],
            ..LockstepStep::default()
        }),
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_request_dropped_while_it_seals_leaves_the_flight_at_once() {
    let serving = listen(
        "127.0.0.1:0/eval/cartpole",
        ServerKind::Env,
        handler_fn(|_| async { Err(crate::wire::CtlError::new(CtlStatus::Unsupported, "no")) }),
        ListenOptions::default(),
    )
    .await
    .unwrap();
    let client = crate::channel::connect(
        &serving.invite().unwrap(),
        ServerKind::Env,
        DialOptions {
            ride: false,
            ..DialOptions::default()
        },
    )
    .await
    .unwrap();
    let dropped = tokio::time::timeout(Duration::ZERO, client.request(large_step())).await;
    assert!(dropped.is_err(), "the first poll stops at the seal");
    let state = client.inner.lock();
    assert!(
        state.core.in_flight().is_empty(),
        "{:?}",
        state.core.in_flight()
    );
    assert!(state.requests.is_empty());
}
