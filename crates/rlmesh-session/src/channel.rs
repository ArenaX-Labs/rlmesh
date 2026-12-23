//! The pair channel on Zenoh: an evaluation's session between one server (an env or a model) and
//! its client, over one link.

use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use zenoh::qos::Priority;

use crate::error::SessionError;
use crate::wire::CtlError;

pub use rlmesh_protocol::channel as core;

mod client;
pub(crate) mod limits;
mod listen;
mod protection;
mod server;
mod suites;
pub(crate) use suites::env_text;

pub use client::{Connection, DialBudget, DialOptions, Replies};
pub use listen::{ListenOptions, connect, listen};
pub use protection::{
    MIN_PROTECTION_VAR, PROTECTION_VAR, default_protection, parse_protection, protection_from_env,
    protection_name,
};
pub use server::{
    Answers, Call, ConnectionInfo, FnHandler, Handler, Serving, ServingStats, handler_fn,
};
pub use suites::{
    PQ_INTEGRITY_VAR, SUITES_VAR, allowed_suites, check_suite_policy, pq_integrity_from_env,
    suites_from_env,
};

/// A reply travels at its query's priority: Zenoh sets no other.
pub const CONTROL_PRIORITY: Priority = Priority::RealTime;
/// Below control, so a keep-alive or a cancel passes a large answer's fragments.
pub const CALL_PRIORITY: Priority = Priority::InteractiveHigh;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Session(#[from] SessionError),
    #[error(transparent)]
    Channel(#[from] core::ChannelError),
    #[error("the server is busy: {}", .0.message)]
    Busy(CtlError),
    #[error("request {request_id} was refused: {refusal}")]
    Refused {
        request_id: u64,
        refusal: CtlError,
    },
    #[error("request {request_id} was refused: the server is at its limit of calls in flight ({})", .refusal.message)]
    Overloaded {
        request_id: u64,
        refusal: CtlError,
    },
    #[error("{0}")]
    NotChannel(String),
    #[error("no pair server answered at {what} within {waited:?}")]
    NoServer {
        what: String,
        waited: Duration,
    },
    #[error(
        "request {request_id}: the server ended it without an answer {attempts} times: it went \
         away or ended this connection"
    )]
    Gone {
        request_id: u64,
        attempts: u32,
    },
    #[error(
        "request {request_id}: nothing from the server for the idle timeout ({idle:?}): it is \
         stuck or unreachable, and the connection is closed"
    )]
    Silent {
        request_id: u64,
        idle: Duration,
    },
    #[error("request {0} was cancelled")]
    Cancelled(u64),
    #[error("the request is {len} bytes, over the server's limit of {limit}")]
    TooLarge {
        len: usize,
        limit: usize,
    },
    #[error("the connection is closed")]
    Closed,
}

impl Error {
    pub(crate) fn refused(request_id: u64, refusal: CtlError) -> Self {
        if refusal.status == crate::wire::CtlStatus::Busy {
            Self::Overloaded {
                request_id,
                refusal,
            }
        } else {
            Self::Refused {
                request_id,
                refusal,
            }
        }
    }
}

fn add_features(own: &mut Vec<String>, more: &[String]) {
    for feature in more {
        if !own.contains(feature) {
            own.push(feature.clone());
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Clock {
    start: tokio::time::Instant,
}

impl Clock {
    pub(crate) fn new() -> Self {
        Self {
            start: tokio::time::Instant::now(),
        }
    }

    pub(crate) fn now_ns(&self) -> u64 {
        u64::try_from(self.start.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }

    pub(crate) fn ns_at(&self, at: std::time::Instant) -> u64 {
        let since = tokio::time::Instant::from_std(at).saturating_duration_since(self.start);
        u64::try_from(since.as_nanos()).unwrap_or(u64::MAX)
    }

    pub(crate) fn instant(&self, ns: u64) -> tokio::time::Instant {
        self.start + Duration::from_nanos(ns)
    }
}

/// Past any call, so a call ends by its answer, its cancel or its connection, never by Zenoh.
pub(crate) const QUERY_TIMEOUT: Duration = Duration::from_secs(7 * 24 * 3600);

pub(crate) struct Payload(pub(crate) zenoh::bytes::ZBytes);

impl core::Received for Payload {
    fn for_each_segment<'a>(&'a self, each: &mut dyn FnMut(&'a [u8])) {
        self.0.slices().for_each(each);
    }
}

pub(crate) const BULK_INLINE: usize = 256 << 10;

/// `None` if `work` panicked.
pub(crate) async fn off_thread<T: Send + 'static>(
    blocking: bool,
    work: impl FnOnce() -> T + Send + 'static,
) -> Option<T> {
    if !blocking {
        return guarded(work);
    }
    tokio::task::spawn_blocking(move || guarded(work))
        .await
        .ok()
        .flatten()
}

fn guarded<T>(work: impl FnOnce() -> T) -> Option<T> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)) {
        Ok(done) => Some(done),
        Err(_) => {
            tracing::error!("a pair message pass panicked; the message is dropped");
            None
        }
    }
}

pub(crate) async fn bulk<T: Send + 'static>(
    len: usize,
    work: impl FnOnce() -> T + Send + 'static,
) -> Option<T> {
    off_thread(len >= BULK_INLINE, work).await
}

/// Kept empty, so a steady flow allocates no queue per arrival.
const KEPT_LANES: usize = 8;

/// Passes run before a message authenticates: this bounds what a stranger can take of the
/// blocking pool.
pub(crate) const MAX_BULK_PASSES: usize = 4;

type Pass<T> = Box<dyn FnOnce() -> T + Send>;

struct Slot<C, T> {
    at: u64,
    context: C,
    done: Option<Option<T>>,
}

/// Admits arrivals in order on each lane: a replay window refuses a message that 64 others
/// overtook. A barrier leaves after everything pushed before it.
pub(crate) struct Sequencer<L, C, T> {
    order: Mutex<Order<L, C, T>>,
    runtime: tokio::runtime::Handle,
}

struct Order<L, C, T> {
    next: u64,
    lanes: HashMap<L, VecDeque<Slot<C, T>>>,
    barriers: VecDeque<(u64, C)>,
    running: usize,
    waiting: VecDeque<(L, u64, Pass<T>)>,
    /// Kept, so a steady flow allocates no list per arrival.
    ready: Vec<(C, Option<T>)>,
}

impl<L, C, T> Sequencer<L, C, T>
where
    L: Copy + Eq + Hash + Send + 'static,
    C: Send + 'static,
    T: Send + 'static,
{
    pub(crate) fn new(runtime: tokio::runtime::Handle) -> Arc<Self> {
        Arc::new(Self {
            order: Mutex::new(Order {
                next: 0,
                lanes: HashMap::new(),
                barriers: VecDeque::new(),
                running: 0,
                waiting: VecDeque::new(),
                ready: Vec::new(),
            }),
            runtime,
        })
    }

    pub(crate) fn push(
        self: &Arc<Self>,
        lane: L,
        context: C,
        len: usize,
        pass: impl FnOnce() -> T + Send + 'static,
        admit: impl Fn(C, Option<T>) + Send + 'static,
    ) {
        let mut order = self.lock();
        let at = order.next;
        order.next += 1;
        let (done, bulk) = if len < BULK_INLINE {
            (Some(guarded(pass)), None)
        } else if order.running < MAX_BULK_PASSES {
            order.running += 1;
            (None, Some((lane, at, Box::new(pass) as Pass<T>)))
        } else {
            order.waiting.push_back((lane, at, Box::new(pass)));
            (None, None)
        };
        let slot = Slot { at, context, done };
        order.lanes.entry(lane).or_default().push_back(slot);
        order.leave(&admit);
        drop(order);
        if let Some(bulk) = bulk {
            let sequencer = self.clone();
            self.runtime
                .spawn_blocking(move || sequencer.run(bulk, &admit));
        }
    }

    pub(crate) fn barrier(&self, context: C, admit: impl Fn(C, Option<T>)) {
        let mut order = self.lock();
        let at = order.next;
        order.next += 1;
        order.barriers.push_back((at, context));
        order.leave(&admit);
    }

    fn run(&self, bulk: (L, u64, Pass<T>), admit: &impl Fn(C, Option<T>)) {
        let mut bulk = Some(bulk);
        while let Some((lane, at, pass)) = bulk {
            let out = guarded(pass);
            let mut order = self.lock();
            let lane = order.lanes.get_mut(&lane);
            if let Some(slot) = lane.and_then(|q| q.iter_mut().find(|s| s.at == at)) {
                slot.done = Some(out);
            }
            bulk = order.waiting.pop_front();
            if bulk.is_none() {
                order.running -= 1;
            }
            order.leave(admit);
        }
    }

    fn lock(&self) -> MutexGuard<'_, Order<L, C, T>> {
        self.order.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<L: Copy + Eq + Hash, C, T> Order<L, C, T> {
    /// Under the order's lock, so two threads never admit out of order.
    fn leave(&mut self, admit: &impl Fn(C, Option<T>)) {
        let mut ready = std::mem::take(&mut self.ready);
        self.ready(&mut ready);
        for (context, passed) in ready.drain(..) {
            admit(context, passed);
        }
        self.ready = ready;
    }

    fn ready(&mut self, out: &mut Vec<(C, Option<T>)>) {
        loop {
            let oldest = self
                .lanes
                .values()
                .filter_map(|q| q.front())
                .map(|s| s.at)
                .min();
            let head = self
                .lanes
                .iter()
                .filter_map(|(lane, q)| {
                    q.front()
                        .filter(|s| s.done.is_some())
                        .map(|s| (s.at, *lane))
                })
                .min_by_key(|(at, _)| *at);
            let barrier = self
                .barriers
                .front()
                .map(|(at, _)| *at)
                .filter(|at| oldest.is_none_or(|oldest| *at < oldest));
            match (head, barrier) {
                (Some((at, lane)), barrier) if barrier.is_none_or(|b| at < b) => {
                    let Some(slot) = self.lanes.get_mut(&lane).and_then(VecDeque::pop_front) else {
                        break;
                    };
                    out.push((slot.context, slot.done.flatten()));
                }
                (_, Some(_)) => {
                    let Some((_, context)) = self.barriers.pop_front() else {
                        break;
                    };
                    out.push((context, None));
                }
                _ => break,
            }
        }
        if self.lanes.len() > KEPT_LANES {
            self.lanes.retain(|_, q| !q.is_empty());
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc::Receiver;

    use super::*;
    use crate::wire::CtlStatus;

    #[test]
    fn a_busy_call_is_an_overload_and_any_other_refusal_a_refusal() {
        let busy = Error::refused(3, CtlError::new(CtlStatus::Busy, "full"));
        assert!(
            matches!(busy, Error::Overloaded { request_id: 3, .. }),
            "{busy:?}"
        );
        let stale = Error::refused(4, CtlError::new(CtlStatus::Expired, "old"));
        assert!(
            matches!(stale, Error::Refused { request_id: 4, .. }),
            "{stale:?}"
        );
    }

    #[tokio::test]
    async fn the_clock_maps_its_readings_back_to_instants() {
        let clock = Clock::new();
        let now = clock.now_ns();
        let at = clock.instant(now);
        let back = at.duration_since(clock.instant(0));
        assert_eq!(u64::try_from(back.as_nanos()).expect("small"), now);
    }

    type Admitted = (u32, Option<u32>);

    type Order = Arc<Sequencer<u8, u32, u32>>;

    fn sequencer() -> (
        Order,
        impl Fn(u32, Option<u32>) + Clone + Send,
        Receiver<Admitted>,
    ) {
        let (tx, rx) = std::sync::mpsc::channel();
        let admit = move |context, passed| tx.send((context, passed)).unwrap();
        (Sequencer::new(tokio::runtime::Handle::current()), admit, rx)
    }

    const SOON: Duration = Duration::from_secs(30);

    #[tokio::test]
    async fn a_sequencer_runs_at_most_its_bound_of_large_passes_at_once_and_keeps_order() {
        let (order, admit, admitted) = sequencer();
        let gate = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let running = Arc::new(AtomicUsize::new(0));
        let total = 3 * MAX_BULK_PASSES as u32;
        for n in 0..total {
            let (gate, running) = (gate.clone(), running.clone());
            let pass = move || {
                let at_once = running.fetch_add(1, Ordering::SeqCst) + 1;
                assert!(at_once <= MAX_BULK_PASSES);
                let (open, opened) = &*gate;
                let mut open = open.lock().unwrap();
                while !*open {
                    open = opened.wait(open).unwrap();
                }
                running.fetch_sub(1, Ordering::SeqCst);
                n
            };
            order.push((n % 2) as u8, n, BULK_INLINE, pass, admit.clone());
        }
        {
            let order = order.lock();
            assert_eq!(order.running, MAX_BULK_PASSES);
            assert_eq!(order.waiting.len(), total as usize - MAX_BULK_PASSES);
        }
        assert!(admitted.try_recv().is_err());
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
        let out: Vec<Admitted> = (0..total)
            .map(|_| admitted.recv_timeout(SOON).unwrap())
            .collect();
        for lane in 0..2 {
            let got: Vec<Admitted> = out.iter().copied().filter(|(n, _)| n % 2 == lane).collect();
            let expected: Vec<Admitted> = (0..total)
                .filter(|n| n % 2 == lane)
                .map(|n| (n, Some(n)))
                .collect();
            assert_eq!(got, expected, "lane {lane} in arrival order");
        }
    }

    #[tokio::test]
    async fn a_sequencer_releases_each_lane_in_arrival_order_and_barriers_after_all_before() {
        let (order, admit, admitted) = sequencer();
        let (open, held) = std::sync::mpsc::channel::<()>();
        let large = move || {
            held.recv().unwrap();
            100
        };
        order.push(1, 10, BULK_INLINE, large, admit.clone());
        order.push(1, 11, 0, || 110, admit.clone());
        order.push(2, 20, 0, || 200, admit.clone());
        order.barrier(30, &admit);
        order.push(2, 21, 0, || 210, admit.clone());
        assert_eq!(
            admitted.try_iter().collect::<Vec<_>>(),
            vec![(20, Some(200)), (21, Some(210))],
            "lane 2 passes lane 1's large one; the barrier waits for what came before it"
        );
        open.send(()).unwrap();
        let rest: Vec<Admitted> = (0..3)
            .map(|_| admitted.recv_timeout(SOON).unwrap())
            .collect();
        assert_eq!(rest, vec![(10, Some(100)), (11, Some(110)), (30, None)]);
        assert!(admitted.try_recv().is_err());
    }

    #[tokio::test]
    async fn a_sequencer_hands_on_an_arrival_whose_pass_panicked_as_none() {
        let (order, admit, admitted) = sequencer();
        order.push(1, 1, 0, || panic!("small"), admit.clone());
        order.push(1, 2, BULK_INLINE, || panic!("large"), admit.clone());
        order.push(1, 3, 0, || 30, admit.clone());
        let out: Vec<Admitted> = (0..3)
            .map(|_| admitted.recv_timeout(SOON).unwrap())
            .collect();
        assert_eq!(out, vec![(1, None), (2, None), (3, Some(30))]);
    }
}
