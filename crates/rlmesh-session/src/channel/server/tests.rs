#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use tokio::sync::{Semaphore, mpsc, watch};
use tokio_util::sync::CancellationToken;

use super::*;
use crate::channel::{DialOptions, ListenOptions, connect, listen};
use crate::crypto::Security;
use crate::wire::{ModelReply, ModelRequest, ServerKind};

static SEAL_GATE: Mutex<Option<Arc<Semaphore>>> = Mutex::new(None);

/// Holds a large reply before it is sealed while a test has closed the gate.
pub(super) async fn hold_large_seal() {
    let gate = SEAL_GATE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    if let Some(gate) = gate {
        gate.acquire().await.unwrap().forget();
    }
}

fn zid(n: u8) -> ZenohId {
    format!("{n:x}").parse().unwrap()
}

#[test]
fn a_closing_transport_ends_only_the_connections_it_carried() {
    let mut links = Links::default();
    links.opened(zid(1));
    links.opened(zid(2));
    assert!(!links.bind(1, zid(1)));
    assert!(!links.bind(2, zid(2)));
    assert!(!links.bind(3, zid(1)));
    let mut lost = links.closed(zid(1));
    lost.sort_unstable();
    assert_eq!(lost, vec![1, 3]);
    assert_eq!(links.closed(zid(2)), vec![2]);
}

#[test]
fn a_client_that_reconnects_under_its_zenoh_id_keeps_its_new_connection() {
    let mut links = Links::default();
    links.opened(zid(7));
    assert!(!links.bind(1, zid(7)));
    assert_eq!(links.closed(zid(7)), vec![1]);
    links.opened(zid(7));
    assert!(
        !links.bind(2, zid(7)),
        "the hello came on the new transport, which is open"
    );
    links.opened(zid(9));
    assert!(links.closed(zid(9)).is_empty());
    assert_eq!(links.closed(zid(7)), vec![2]);
}

#[test]
fn a_hello_whose_transport_already_closed_is_lost_and_an_unknown_one_is_not_tracked() {
    let mut links = Links::default();
    links.opened(zid(3));
    assert!(links.closed(zid(3)).is_empty());
    assert!(links.bind(1, zid(3)), "its transport is gone");
    assert!(
        !links.bind(2, zid(4)),
        "a transport behind a router is unknown"
    );
    assert!(links.closed(zid(4)).is_empty());
    for n in 10..10 + CLOSED_REMEMBERED as u8 {
        links.opened(zid(n));
        links.closed(zid(n));
    }
    assert!(
        !links.bind(3, zid(3)),
        "only the last closes are remembered"
    );
}

#[test]
fn a_connection_unbound_at_its_end_is_not_ended_again() {
    let mut links = Links::default();
    links.opened(zid(5));
    assert!(!links.bind(1, zid(5)));
    links.unbind(1);
    assert!(links.closed(zid(5)).is_empty());
}

/// A model whose describe answers 8 MiB, telling the test once it has handed that answer
/// over, and whose predict answers at once.
struct Large(Arc<tokio::sync::Notify>);

impl Handler for Large {
    async fn handle(&self, call: Call, answers: Answers) {
        match call.operation {
            Operation::Model(ModelRequest::Describe) => {
                let text = "x".repeat(512 << 10);
                answers.finish(Ok(Answer::Model(
                    Box::new(ModelReply::Described(text)),
                    None,
                )));
                self.0.notify_one();
            }
            _ => answers.finish(Ok(Answer::Model(Box::new(ModelReply::Done), None))),
        }
    }

    fn concurrent(&self) -> bool {
        true
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn another_connections_call_is_answered_while_a_large_answer_waits_to_be_sealed() {
    let gate = Arc::new(Semaphore::new(0));
    *SEAL_GATE.lock().unwrap() = Some(gate.clone());
    let handed = Arc::new(tokio::sync::Notify::new());
    let serving = listen(
        "127.0.0.1:0/eval/policy",
        ServerKind::Model,
        Large(handed.clone()),
        ListenOptions {
            security: Some(Security::Seal),
            ..ListenOptions::default()
        },
    )
    .await
    .unwrap();
    let invite = serving.invite().unwrap();
    let dial = || DialOptions {
        ride: false,
        ..DialOptions::default()
    };
    let large = connect(&invite, ServerKind::Model, dial()).await.unwrap();
    let small = connect(&invite, ServerKind::Model, dial()).await.unwrap();
    let mut big = large
        .request(Operation::Model(ModelRequest::Describe))
        .await
        .unwrap();
    handed.notified().await;
    let answer = tokio::time::timeout(
        Duration::from_secs(30),
        small.call(Operation::Model(ModelRequest::Predict(Vec::new()))),
    )
    .await
    .expect("answered while the large answer is held")
    .unwrap();
    assert_eq!(answer, Answer::Model(Box::new(ModelReply::Done), None));
    let stats = serving.stats();
    assert_eq!(
        stats.sealed,
        stats.replies - 1,
        "every reply but the held one is sealed and sent: {stats:?}"
    );
    gate.add_permits(1);
    let got = big.next().await;
    let Some(Ok(Answer::Model(reply, _))) = got else {
        panic!("no large answer: {:?}", got.map(|r| r.map(|_| ())));
    };
    assert!(matches!(*reply, ModelReply::Described(text) if text.len() == 512 << 10));
    assert_eq!(serving.stats().sealed, serving.stats().replies);
    *SEAL_GATE.lock().unwrap() = None;
}

/// A large request is admitted off the serve loop, after the loop went back to sleep: the loop
/// must then sleep until the call's first working notice, not until the idle timeout. The idle
/// timeout is long, so nothing else wakes the loop while the test looks.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_serve_loop_sleeps_until_a_large_requests_working_notice() {
    let answer = Arc::new(tokio::sync::Notify::new());
    let held = answer.clone();
    let serving = listen(
        "127.0.0.1:0/eval/policy",
        ServerKind::Model,
        crate::channel::handler_fn(move |_| {
            let held = held.clone();
            async move {
                held.notified().await;
                Ok(Answer::Model(Box::new(ModelReply::Done), None))
            }
        }),
        ListenOptions {
            security: Some(Security::Seal),
            limits: Some(crate::wire::ChannelLimits {
                idle_timeout_ms: 600_000,
                ..crate::channel::core::DEFAULT_LIMITS
            }),
            ..ListenOptions::default()
        },
    )
    .await
    .unwrap();
    let client = connect(
        &serving.invite().unwrap(),
        ServerKind::Model,
        DialOptions {
            ride: false,
            ..DialOptions::default()
        },
    )
    .await
    .unwrap();
    let idle = serving.shared.deadline().unwrap();
    let large = ModelRequest::Release {
        route: "x".repeat(8 << 20),
    };
    let mut replies = client.request(Operation::Model(large)).await.unwrap();

    let sleeps = async {
        loop {
            let due = serving.shared.deadline().unwrap();
            let until = *serving.shared.sleeps_until.lock().unwrap();
            if due < idle && until == Some(due) {
                return;
            }
            tokio::task::yield_now().await;
        }
    };
    let slept = tokio::time::timeout(Duration::from_secs(20), sleeps).await;
    assert!(slept.is_ok(), "the loop still sleeps past the notice");
    answer.notify_one();
    assert!(replies.next().await.unwrap().is_ok());
}

#[test]
fn intake_drops_an_oversized_query_and_sheds_past_its_queue_or_byte_budget() {
    let (oversized, shed) = (AtomicU64::new(0), AtomicU64::new(0));
    let dropped = Dropped {
        oversized: &oversized,
        shed: &shed,
    };
    let (queue, mut queued_items) = mpsc::channel(2);
    let queued = Arc::new(AtomicUsize::new(0));
    let budget = (&queued, 100);
    intake(&queue, 1, 101, 100, budget, &dropped);
    assert_eq!(oversized.load(Ordering::Relaxed), 1);
    intake(&queue, 2, 60, 100, budget, &dropped);
    intake(&queue, 3, 60, 100, budget, &dropped);
    assert_eq!(shed.load(Ordering::Relaxed), 1, "over the byte budget");
    intake(&queue, 4, 30, 100, budget, &dropped);
    intake(&queue, 5, 5, 100, budget, &dropped);
    assert_eq!(shed.load(Ordering::Relaxed), 2, "over the queue's length");
    assert_eq!(queued.load(Ordering::Relaxed), 90);
    let (two, two_permit) = queued_items.try_recv().unwrap();
    let (four, four_permit) = queued_items.try_recv().unwrap();
    assert_eq!((two, four), (2, 4));
    assert!(queued_items.try_recv().is_err());
    assert_eq!(
        queued.load(Ordering::Relaxed),
        90,
        "taken off the queue, still held until admitted"
    );
    intake(&queue, 6, 20, 100, budget, &dropped);
    assert_eq!(
        shed.load(Ordering::Relaxed),
        3,
        "the held bytes still count"
    );
    drop(two_permit);
    intake(&queue, 7, 20, 100, budget, &dropped);
    assert_eq!(shed.load(Ordering::Relaxed), 3);
    drop(four_permit);
    drop(queued_items.try_recv().unwrap());
    assert_eq!(queued.load(Ordering::Relaxed), 0);
}

#[test]
fn clear_replies_take_one_of_a_bounded_number_of_slots_until_they_go_out() {
    let replying = Arc::new(AtomicUsize::new(0));
    let slots: Vec<ClearSlot> = (0..MAX_CLEAR_REPLIES)
        .map(|_| ClearSlot::take(&replying).unwrap())
        .collect();
    assert!(ClearSlot::take(&replying).is_none());
    assert_eq!(replying.load(Ordering::Relaxed), MAX_CLEAR_REPLIES);
    drop(slots);
    assert_eq!(replying.load(Ordering::Relaxed), 0);
    assert!(ClearSlot::take(&replying).is_some());
}

#[tokio::test]
async fn a_server_task_that_panics_is_logged_and_stated() {
    let (status, mut watched) = watch::channel(None);
    let cancel = CancellationToken::new();
    supervise("serve", async { panic!("boom") }, status, cancel).await;
    watched.changed().await.unwrap();
    let why = watched.borrow().clone().unwrap();
    assert!(why.contains("serve task panicked: boom"), "{why}");
}

#[tokio::test]
async fn a_server_task_stopped_on_purpose_states_nothing() {
    let (status, watched) = watch::channel(None);
    let cancel = CancellationToken::new();
    cancel.cancel();
    supervise("dispatch", async {}, status, cancel).await;
    assert!(watched.borrow().is_none());
}

#[test]
fn handshakes_past_a_burst_are_paced_at_the_rate() {
    let start = tokio::time::Instant::now();
    let mut rate = HandshakeRate::new(start);
    let burst = (0..200).filter(|_| rate.take(start)).count();
    assert_eq!(burst, HANDSHAKE_BURST as usize);
    let later = start + Duration::from_millis(500);
    let refilled = (0..1000).filter(|_| rate.take(later)).count();
    assert_eq!(
        refilled, HANDSHAKE_BURST as usize,
        "a full bucket holds one burst"
    );
    let then = later + Duration::from_millis(100);
    let paced = (0..1000).filter(|_| rate.take(then)).count();
    assert_eq!(paced, (HANDSHAKE_RATE / 10.0) as usize);
}
