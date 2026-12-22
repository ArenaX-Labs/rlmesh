//! The pair channel on Zenoh: an evaluation's two-party session between a server (an env or a
//! model) and its client (the driver), over one link.
//!
//! The protocol is [`core`] (`rlmesh_protocol::channel`), sans-IO; this module is its network
//! end. A server declares exactly two queryables, `hs` and its request key (`l/{name}` for an
//! env, `m/{name}` for a model), and nothing else on the wire: no liveliness token, no
//! subscription, no publication. A client opens one Zenoh link, runs the handshake and the
//! hello, and then sends only what it is asked to, plus a keep-alive after a quarter of the idle
//! timeout with nothing else sent.
//!
//! - [`Serving`]: a server, from a [`Transport`] ([`Serving::start`]) or listening at an
//!   address of its own ([`listen`]). Its operations run in a [`Handler`].
//! - [`Connection`]: a client's connection ([`connect`], [`Connection::open`]): requests,
//!   their answers ([`Replies`]), cancel and close.
//!
//! An address is a participant address (`host:port[/session]/name`, keyed as a server's invite
//! prints it, `host:port/session#key/name`): the same grammar, key and
//! link gate as a session host's ([`crate::address`]). A server admits the clients the key
//! admits: the `local` device of the key, as a session host does, and the keys its
//! [`ListenOptions::admit`] adds.
//!
//! Control messages (the handshake, hello, keep-alive, cancel, close, and their replies) travel
//! at [`CONTROL_PRIORITY`], calls and their answers at [`CALL_PRIORITY`]. A reply travels at its
//! query's priority (Zenoh sets no other), so a working notice or a refusal of a call goes at the
//! call's.
//!
//! An answer over [`PART_BYTES`](core::PART_BYTES) travels as several replies, each opened as it
//! comes, off the threads Zenoh receives on, and joined where [`Replies`] hands it over. While
//! its parts cross the link, other connections' messages and this one's control messages go
//! between them; this connection's later answers go after them.
//!
//! A server learns that a client's link closed from Zenoh's own transport events and ends that
//! connection at once ([`core::ChannelServer::peer_lost`]). A client learns that its server went
//! away when a query's replies end without its last, and that it is stuck or unreachable when
//! nothing authenticated comes from it for the idle timeout ([`Error::Silent`]). A handler that
//! hangs while its server stays alive is bounded only by the caller's deadline
//! ([`Connection::request_within`]).
//!
//! A large message holds back every message after it on its link, keep-alives too, for as long
//! as the bytes ahead of them take to cross. So on Linux and macOS each side also counts its
//! peer heard from while the TCP link between them moves several KiB a second, far more than
//! an idle link's keep-alives: a server counts the bytes its client sends, a client the bytes
//! its server sends or takes. Motion counts for at most the time the link lets one message of
//! the size limit take to be pushed past the peer's last authenticated message, so a peer whose
//! link moves but which answers nothing still ends that long plus the idle timeout after it.
//! Elsewhere, and for bytes a proxy or router has already taken, a message that holds the rest
//! back for over three quarters of the idle timeout can end a healthy connection.
//!
//! A link that brings nothing for 10 to 12 s is given up, so a gap of about 5 s is survived.
//! On Linux and macOS a server resets such a link itself, and also one whose peer still sends
//! keep-alives but takes nothing. Elsewhere only Zenoh's 12 s apply. A peer that takes nothing
//! holds a send to it until the wait for that one message runs out: 5 s for a server, whose
//! largest message is a part of an answer, and for a client, whose requests go whole, 5 s and
//! the size limit at 1 MiB/s. If its link closes meanwhile, nothing leaves the process on any
//! link until that wait is over. So a server process killed during a large request on a slow
//! link can still end its client's other connections.
//!
//! [`Transport`]: crate::transport::Transport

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

/// The Zenoh priority of control messages and their replies.
pub const CONTROL_PRIORITY: Priority = Priority::RealTime;
/// The Zenoh priority of calls and their answers: below control, so a keep-alive or a cancel
/// passes a large answer's fragments on the one link.
pub const CALL_PRIORITY: Priority = Priority::InteractiveHigh;

/// Why a pair channel could not connect, serve or answer.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The address, the credential, the link or Zenoh.
    #[error(transparent)]
    Session(#[from] SessionError),
    /// The handshake or a check of the server's accept failed, or a reply was malformed.
    #[error(transparent)]
    Channel(#[from] core::ChannelError),
    /// The server serves another client (`BUSY`): dial again later.
    #[error("the server is busy: {}", .0.message)]
    Busy(CtlError),
    /// The server refused the request.
    #[error("request {request_id} was refused: {refusal}")]
    Refused {
        /// The request.
        request_id: u64,
        /// What the server said.
        refusal: CtlError,
    },
    /// The server holds as many of this connection's calls as it runs at once.
    #[error("request {request_id} was refused: the server is at its limit of calls in flight ({})", .refusal.message)]
    Overloaded {
        /// The request.
        request_id: u64,
        /// What the server said.
        refusal: CtlError,
    },
    /// What answered at the address is not a pair server.
    #[error("{0}")]
    NotChannel(String),
    /// No server answered the handshake in time.
    #[error("no pair server answered at {what} within {waited:?}")]
    NoServer {
        /// What was dialled.
        what: String,
        /// How long it waited.
        waited: Duration,
    },
    /// The request's replies ended without its last one, every time it was sent.
    #[error(
        "request {request_id}: the server ended it without an answer {attempts} times: it went \
         away or ended this connection"
    )]
    Gone {
        /// The request.
        request_id: u64,
        /// How often it was sent.
        attempts: u32,
    },
    /// Nothing authenticated came from the server for the idle timeout (no answer, working
    /// notice or keep-alive acknowledgement), counted from when its link last moved bytes the
    /// client could see if that is later, but never from later than one message of the size
    /// limit may take to be pushed past the last reply: every request in flight fails with
    /// this, and the connection is closed.
    #[error(
        "request {request_id}: nothing from the server for the idle timeout ({idle:?}): it is \
         stuck or unreachable, and the connection is closed"
    )]
    Silent {
        /// The request.
        request_id: u64,
        /// The connection's idle timeout.
        idle: Duration,
    },
    /// The request was cancelled.
    #[error("request {0} was cancelled")]
    Cancelled(u64),
    /// The request is over the connection's size limit; nothing was sent.
    #[error("the request is {len} bytes, over the server's limit of {limit}")]
    TooLarge {
        /// The request's size, as the limit counts it ([`call_len`](core::call_len)).
        len: usize,
        /// The connection's [`max_message_bytes`](crate::wire::ChannelLimits::max_message_bytes).
        limit: usize,
    },
    /// The connection is closed.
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

/// Adds the features of `more` that `own` does not name yet.
fn add_features(own: &mut Vec<String>, more: &[String]) {
    for feature in more {
        if !own.contains(feature) {
            own.push(feature.clone());
        }
    }
}

/// A monotonic clock in nanoseconds since its creation, and the tokio instant of a reading.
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

/// Far beyond any call: a call without a deadline ends by its answer, its cancel or its
/// connection's end, not by Zenoh.
pub(crate) const QUERY_TIMEOUT: Duration = Duration::from_secs(7 * 24 * 3600);

/// A message as Zenoh delivered it, read where it lies.
pub(crate) struct Payload(pub(crate) zenoh::bytes::ZBytes);

/// Slices of a [`Payload`] handed over without a heap list.
const STACK_SLICES: usize = 32;

impl core::Received for Payload {
    fn with_segments(&self, with: &mut dyn FnMut(&[&[u8]])) {
        let mut stack: [&[u8]; STACK_SLICES] = [&[]; STACK_SLICES];
        let mut slices = self.0.slices();
        let mut n = 0;
        for slice in slices.by_ref() {
            if n == STACK_SLICES {
                let mut all = stack.to_vec();
                all.push(slice);
                all.extend(slices);
                return with(&all);
            }
            stack[n] = slice;
            n += 1;
        }
        with(&stack[..n]);
    }

    fn segments(&self) -> Vec<&[u8]> {
        self.0.slices().collect()
    }
}

/// A message at least this large is sealed, opened or sent on a blocking thread.
pub(crate) const BULK_INLINE: usize = 256 << 10;

/// Runs `work` on a blocking thread when `blocking`, else here: `None` if it panicked.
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

/// Runs `work`, a pass over a message of `len` bytes, off the async workers when it is large:
/// `None` if it panicked. Never under the core's lock.
pub(crate) async fn bulk<T: Send + 'static>(
    len: usize,
    work: impl FnOnce() -> T + Send + 'static,
) -> Option<T> {
    off_thread(len >= BULK_INLINE, work).await
}

/// Empty lanes a [`Sequencer`] keeps, so a steady flow allocates no queue per arrival.
const KEPT_LANES: usize = 8;

/// Passes over large messages a [`Sequencer`] runs on blocking threads at once; the rest wait
/// in arrival order. Passes run before a message authenticates, so this bounds what a peer
/// sending unauthenticated messages can take of the blocking pool.
pub(crate) const MAX_BULK_PASSES: usize = 4;

type Pass<T> = Box<dyn FnOnce() -> T + Send>;

struct Slot<C, T> {
    at: u64,
    context: C,
    done: Option<Option<T>>,
}

/// Arrivals that must be admitted in the order they came on each lane (a key and a kind, whose
/// replay window would refuse a message overtaken by 64 others), after a pass over each that
/// runs on a blocking thread when it is large, at most [`MAX_BULK_PASSES`] at once. A barrier
/// leaves once everything that came before it, on any lane, has.
///
/// An arrival is admitted on the thread that brings it, or that ran the pass it waited for.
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
    /// What leaves, kept so a steady flow allocates no list per arrival.
    ready: Vec<(C, Option<T>)>,
}

impl<L, C, T> Sequencer<L, C, T>
where
    L: Copy + Eq + Hash + Send + 'static,
    C: Send + 'static,
    T: Send + 'static,
{
    /// An empty order whose large passes run on `runtime`'s blocking threads.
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

    /// Takes an arrival of `len` bytes on `lane` and its pass, and hands `admit` everything that
    /// may leave, in order: each arrival with its pass's result (`None` if it panicked).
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

    /// Takes a barrier: `admit` gets it, with `None`, after everything pushed before it.
    pub(crate) fn barrier(&self, context: C, admit: impl Fn(C, Option<T>)) {
        let mut order = self.lock();
        let at = order.next;
        order.next += 1;
        order.barriers.push_back((at, context));
        order.leave(&admit);
    }

    /// Runs a pass, then each that waited for a thread.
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
    /// Hands `admit` what may leave now, in order, under the order's lock, so two threads never
    /// admit out of order.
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
