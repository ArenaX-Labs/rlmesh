//! Stopping a pair server within one deadline: what ended its serve, and a bounded wait for the
//! calls it was answering.

use std::future::Future;
use std::time::Duration;

use tokio::sync::RwLock;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

/// How long a stopping server waits for the answers its last calls gave to leave.
const REPLY_GRACE: Duration = Duration::from_millis(50);

/// What ended a serve.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Ended {
    /// Its caller asked it to stop.
    Shutdown,
    /// Its server stopped answering on its own, and why.
    Failed(String),
}

/// How often a serve looks for its server's own failure.
const FAILURE_POLL: Duration = Duration::from_millis(500);

/// Resolves, with why, once `serving` stops answering on its own.
// `Serving::failed` holds a watch borrow across an await, so its future is not `Send`.
pub(crate) async fn failure_of(serving: &rlmesh_session::channel::Serving) -> String {
    let mut every = tokio::time::interval(FAILURE_POLL);
    loop {
        every.tick().await;
        if let Some(why) = serving.failure() {
            return why;
        }
    }
}

/// Waits until `shutdown` fires or `failed` (the server's own failure) resolves.
pub(crate) async fn until_stopped(
    shutdown: &CancellationToken,
    failed: impl Future<Output = String>,
) -> Ended {
    tokio::select! {
        () = shutdown.cancelled() => Ended::Shutdown,
        why = failed => Ended::Failed(why),
    }
}

/// Waits, until `deadline`, for the calls in flight to finish (`idle`) and their answers to
/// leave, when any is `busy`: whether every one finished.
pub(crate) async fn drain(idle: impl Future<Output = ()>, busy: bool, deadline: Instant) -> bool {
    if !busy {
        return true;
    }
    if tokio::time::timeout_at(deadline, idle).await.is_err() {
        return false;
    }
    tokio::time::sleep_until(deadline.min(Instant::now() + REPLY_GRACE)).await;
    true
}

/// [`drain`] for calls that hold `order` for reading until they have handed their answer over.
pub(crate) async fn drain_order(order: &RwLock<()>, deadline: Instant) -> bool {
    let busy = order.try_write().is_err();
    drain(async { drop(order.write().await) }, busy, deadline).await
}

/// Runs `closing`, giving up at `deadline`.
pub(crate) async fn by(deadline: Instant, closing: impl Future<Output = ()>) {
    let _ = tokio::time::timeout_at(deadline, closing).await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(start_paused = true)]
    async fn a_drain_gives_up_at_its_deadline_while_a_call_holds_on() {
        let order = RwLock::new(());
        let held = order.read().await;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        let mut drained = std::pin::pin!(drain_order(&order, deadline));
        assert!(futures::poll!(drained.as_mut()).is_pending());
        tokio::time::advance(Duration::from_millis(1_999)).await;
        assert!(futures::poll!(drained.as_mut()).is_pending());
        tokio::time::advance(Duration::from_millis(1)).await;
        assert_eq!(
            futures::poll!(drained.as_mut()),
            std::task::Poll::Ready(false)
        );
        drop(held);
    }

    #[tokio::test(start_paused = true)]
    async fn a_drain_waits_for_a_call_that_finishes_in_time_and_for_its_answer_to_leave() {
        let order = RwLock::new(());
        let held = order.read().await;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        let mut drained = std::pin::pin!(drain_order(&order, deadline));
        assert!(futures::poll!(drained.as_mut()).is_pending());
        drop(held);
        assert!(
            futures::poll!(drained.as_mut()).is_pending(),
            "the answer is still leaving"
        );
        tokio::time::advance(REPLY_GRACE - Duration::from_millis(1)).await;
        assert!(futures::poll!(drained.as_mut()).is_pending());
        tokio::time::advance(Duration::from_millis(1)).await;
        assert_eq!(
            futures::poll!(drained.as_mut()),
            std::task::Poll::Ready(true)
        );
        assert!(
            drain_order(&order, deadline).await,
            "an idle server drains at once"
        );
    }

    #[tokio::test]
    async fn a_serve_ends_on_its_servers_own_failure_as_on_a_shutdown() {
        let shutdown = CancellationToken::new();
        let ended = until_stopped(&shutdown, async { "the serve task ended".to_string() }).await;
        assert_eq!(ended, Ended::Failed("the serve task ended".into()));
        shutdown.cancel();
        assert_eq!(
            until_stopped(&shutdown, std::future::pending()).await,
            Ended::Shutdown
        );
    }
}
