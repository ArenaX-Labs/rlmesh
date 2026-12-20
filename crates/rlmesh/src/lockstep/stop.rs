//! Stopping a pair server within one deadline: what ended its serve, and a bounded wait for the
//! calls it was answering.

use std::future::Future;

use tokio::sync::RwLock;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

/// What ended a serve.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Ended {
    /// Its caller asked it to stop.
    Shutdown,
    /// Its server stopped answering on its own, and why.
    Failed(String),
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

/// Waits, until `deadline`, for the calls in flight to finish (`idle`) when any is `busy`, then
/// for every answer handed over to leave (`flushed`, which keeps to the same deadline): whether
/// both happened.
pub(crate) async fn drain(
    idle: impl Future<Output = ()>,
    busy: bool,
    flushed: impl Future<Output = bool>,
    deadline: Instant,
) -> bool {
    if busy && tokio::time::timeout_at(deadline, idle).await.is_err() {
        return false;
    }
    flushed.await
}

/// [`drain`], once the calls finished also waiting until `deadline` for what was answered to be
/// recorded (`recorded`) while the answers leave, so a client's link that does not drain never
/// costs the recording: whether the calls finished and the answers left.
pub(crate) async fn drain_recorded(
    idle: impl Future<Output = ()>,
    busy: bool,
    flushed: impl Future<Output = bool>,
    recorded: impl Future<Output = ()>,
    deadline: Instant,
) -> bool {
    if busy && tokio::time::timeout_at(deadline, idle).await.is_err() {
        return false;
    }
    tokio::join!(flushed, by(deadline, recorded)).0
}

/// [`drain`] for calls that hold `order` for reading until they have handed their answer over.
pub(crate) async fn drain_order(
    order: &RwLock<()>,
    flushed: impl Future<Output = bool>,
    deadline: Instant,
) -> bool {
    let busy = order.try_write().is_err();
    drain(async { drop(order.write().await) }, busy, flushed, deadline).await
}

/// Runs `closing`, giving up at `deadline`.
pub(crate) async fn by(deadline: Instant, closing: impl Future<Output = ()>) {
    let _ = tokio::time::timeout_at(deadline, closing).await;
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[tokio::test(start_paused = true)]
    async fn a_drain_gives_up_at_its_deadline_while_a_call_holds_on() {
        let order = RwLock::new(());
        let held = order.read().await;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        let mut drained = std::pin::pin!(drain_order(&order, async { true }, deadline));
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
        let (left, leaving) = tokio::sync::oneshot::channel::<bool>();
        let flushed = async move { leaving.await.unwrap_or(false) };
        let mut drained = std::pin::pin!(drain_order(&order, flushed, deadline));
        assert!(futures::poll!(drained.as_mut()).is_pending());
        drop(held);
        assert!(
            futures::poll!(drained.as_mut()).is_pending(),
            "the answer is still leaving"
        );
        left.send(true).unwrap();
        assert_eq!(
            futures::poll!(drained.as_mut()),
            std::task::Poll::Ready(true)
        );
        assert!(
            drain_order(&order, async { true }, deadline).await,
            "an idle server drains once its answers have left"
        );
        assert!(
            !drain_order(&order, async { false }, deadline).await,
            "an answer that never left is not drained"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_stop_records_what_was_answered_though_a_dead_clients_link_never_drains() {
        let deadline = Instant::now() + Duration::from_millis(20);
        let recorded = std::sync::atomic::AtomicBool::new(false);
        let link_never_drains = async {
            tokio::time::sleep_until(deadline).await;
            false
        };
        let record = async {
            tokio::task::yield_now().await;
            recorded.store(true, std::sync::atomic::Ordering::SeqCst);
        };
        let drained = drain_recorded(async {}, false, link_never_drains, record, deadline).await;
        assert!(!drained, "the link did not drain");
        assert!(
            recorded.load(std::sync::atomic::Ordering::SeqCst),
            "the recording does not wait on the link"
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
