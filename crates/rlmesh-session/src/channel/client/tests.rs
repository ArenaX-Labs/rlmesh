#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use bytes::Bytes;

use super::*;
use crate::channel::{ListenOptions, handler_fn, listen};
use crate::wire::{
    ChannelId, LockstepOp, LockstepRequest, LockstepResponse, LockstepResult, LockstepStep,
    PartValues, ServerKind,
};

fn step_of(len: usize) -> Operation {
    Operation::Env(LockstepRequest {
        request_id: 0,
        op: LockstepOp::Step(LockstepStep {
            step: 1,
            commands: vec![PartValues {
                channel: ChannelId(1),
                payload: Bytes::from(vec![7_u8; len]),
            }],
            ..LockstepStep::default()
        }),
    })
}

fn large_step() -> Operation {
    step_of(8 << 20)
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

#[test]
fn a_dial_budget_spends_one_total_and_its_suite_redial_once() {
    let budget = DialBudget::new();
    assert!(
        budget.redial_suite(Suite::Classical),
        "the one suite redial"
    );
    assert_eq!(
        budget.suite(),
        Some(Suite::Classical),
        "and the suite it chose is kept"
    );
    assert!(!budget.redial_suite(Suite::Classical), "never twice");
    for _ in 1..DialBudget::MAX_REDIALS {
        assert!(budget.spend());
    }
    assert_eq!(budget.spent(), DialBudget::MAX_REDIALS);
    assert!(!budget.spend(), "every reason shares one budget");
    let spent = DialBudget::new();
    for _ in 0..DialBudget::MAX_REDIALS {
        assert!(spent.spend());
    }
    assert!(
        !spent.redial_suite(Suite::Classical),
        "no suite redial past the budget"
    );
}

/// The queue of calls is held by a request for the whole of its send, so holding it stands
/// for another request's send that has not finished.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_calls_deadline_covers_its_wait_behind_another_requests_send() {
    let ran = Arc::new(AtomicUsize::new(0));
    let counted = ran.clone();
    let serving = listen(
        "127.0.0.1:0/eval/cartpole",
        ServerKind::Env,
        handler_fn(move |_| {
            counted.fetch_add(1, Ordering::SeqCst);
            async {
                Ok(Answer::Env(LockstepResponse {
                    request_id: 0,
                    result: LockstepResult::Frame(Bytes::new()),
                }))
            }
        }),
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

    let sending = client.inner.calls.lock().await;
    let queued = tokio::time::timeout(
        Duration::from_secs(10),
        client.call_within(step_of(16), Duration::from_millis(200)),
    )
    .await
    .expect("the deadline ends the wait in the queue");
    assert!(
        matches!(
            &queued,
            Err(Error::Channel(ChannelError::TimedOut { request_id: 0, .. }))
        ),
        "the call timed out still queued, never sent: {queued:?}"
    );
    {
        let state = client.inner.lock();
        assert!(
            state.core.in_flight().is_empty(),
            "{:?}",
            state.core.in_flight()
        );
        assert!(state.requests.is_empty());
    }

    drop(sending);
    client.call(step_of(16)).await.unwrap();
    assert_eq!(
        ran.load(Ordering::SeqCst),
        1,
        "only the call made once the queue was free reached the env"
    );
}
