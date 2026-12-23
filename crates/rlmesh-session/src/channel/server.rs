use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::task::{Context, Poll};

use tokio::sync::{Notify, mpsc, watch};
use tokio_util::sync::CancellationToken;
use tracing::{debug, error, info};
use zenoh::Wait;
use zenoh::bytes::ZBytes;
use zenoh::key_expr::KeyExpr;
use zenoh::query::{Query, Queryable};
use zenoh::sample::SampleKind;
use zenoh::session::{TransportEventsListener, ZenohId};

use super::core::{
    ChannelServer, Inbound, Outgoing, QueryId, ServerConfig, ServerCounters, ServerEvent,
};
use super::listen::Listening;
use super::{BULK_INLINE, Clock, Error, Payload, Sequencer, off_thread};
use crate::crypto::sealed::OVERHEAD;
use crate::crypto::{Kind, StaticKeypair};
use crate::error::SessionError;
use crate::host::OsRng;
use crate::transport::{Transport, segmented_payload};
use crate::wire::{Answer, CtlError, CtlStatus, Operation, ParticipantId};

const MAX_HANDSHAKE_BYTES: usize = super::core::MAX_HANDSHAKE_REQUEST_BYTES;
const HANDSHAKE_QUEUE_BYTES: usize = 16 * MAX_HANDSHAKE_BYTES;
/// A peer that stops reading cannot fill the blocking pool with more.
const MAX_CLEAR_REPLIES: usize = 16;

/// For a hello that arrives after its link is gone.
const CLOSED_REMEMBERED: usize = 64;

const HANDSHAKE_QUEUE: usize = 64;
const REQUEST_QUEUE: usize = 1024;
/// In largest requests.
const REQUEST_QUEUE_LARGEST: usize = 4;

#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    pub generation: u32,
    pub request_id: u64,
    pub client: ParticipantId,
    pub operation: Operation,
}

/// A handler that never returns, cancelled or not, holds up every later call unless it is
/// [`concurrent`](Self::concurrent).
pub trait Handler: Send + Sync + 'static {
    fn handle(&self, call: Call, answers: Answers) -> impl Future<Output = ()> + Send;

    /// Otherwise calls run one at a time, across every connection.
    fn concurrent(&self) -> bool {
        false
    }
}

pub struct FnHandler<F> {
    run: F,
    concurrent: bool,
}

impl<F> std::fmt::Debug for FnHandler<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FnHandler")
            .field("concurrent", &self.concurrent)
            .finish_non_exhaustive()
    }
}

pub fn handler_fn<F, Fut>(run: F) -> FnHandler<F>
where
    F: Fn(Call) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<Answer, CtlError>> + Send + 'static,
{
    FnHandler {
        run,
        concurrent: false,
    }
}

impl<F> FnHandler<F> {
    #[must_use]
    pub fn side_by_side(mut self, concurrent: bool) -> Self {
        self.concurrent = concurrent;
        self
    }
}

impl<F, Fut> Handler for FnHandler<F>
where
    F: Fn(Call) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<Answer, CtlError>> + Send + 'static,
{
    fn handle(&self, call: Call, answers: Answers) -> impl Future<Output = ()> + Send {
        let answered = (self.run)(call);
        async move { answers.finish(answered.await) }
    }

    fn concurrent(&self) -> bool {
        self.concurrent
    }
}

/// Dropping it without [`finish`](Self::finish) refuses the call.
pub struct Answers {
    shared: Arc<Shared>,
    generation: u32,
    request_id: u64,
    token: CancellationToken,
    done: bool,
}

impl std::fmt::Debug for Answers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Answers")
            .field("generation", &self.generation)
            .field("request_id", &self.request_id)
            .field("done", &self.done)
            .finish_non_exhaustive()
    }
}

impl Answers {
    pub fn send(&mut self, answer: Answer) -> Result<(), Error> {
        self.answer(Ok(answer), false)
    }

    pub fn finish(mut self, result: Result<Answer, CtlError>) {
        let _ = self.answer(result, true);
    }

    fn answer(&mut self, result: Result<Answer, CtlError>, last: bool) -> Result<(), Error> {
        if self.done {
            return Err(Error::Closed);
        }
        if self.token.is_cancelled() {
            self.done = true;
            return Err(Error::Cancelled(self.request_id));
        }
        self.done = last || result.is_err();
        Shared::reply(
            &self.shared,
            self.generation,
            self.request_id,
            result,
            self.done,
        );
        Ok(())
    }

    pub fn is_cancelled(&self) -> bool {
        self.token.is_cancelled()
    }

    pub async fn cancelled(&self) {
        self.token.cancelled().await;
    }

    pub fn token(&self) -> CancellationToken {
        self.token.clone()
    }
}

impl Drop for Answers {
    fn drop(&mut self) {
        if !self.done && !self.token.is_cancelled() {
            let request_id = self.request_id;
            let _ = self.answer(
                Err(CtlError::new(
                    CtlStatus::Unsupported,
                    format!("the server's handler ended request {request_id} without an answer"),
                )),
                true,
            );
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConnectionInfo {
    pub generation: u32,
    pub client: ParticipantId,
    pub suite: crate::crypto::Suite,
    pub security: crate::crypto::Security,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ServingStats {
    pub handshakes: u64,
    pub requests: u64,
    pub replies: u64,
    pub sealed: u64,
    /// Given to Zenoh, failed, or no longer wanted.
    pub delivered: u64,
    pub oversized: u64,
    pub links_lost: u64,
    pub shed: u64,
    pub faults: u64,
}

struct Job {
    call: Call,
    token: CancellationToken,
}

#[derive(Clone)]
struct Held {
    query: Query,
    call: bool,
}

struct Out {
    query: Query,
    message: Outgoing,
}

/// A client that reconnects keeps its Zenoh id but gets a new transport: the old one's close must
/// not end its new connections.
#[derive(Default)]
struct Links {
    epoch: u64,
    open: HashMap<ZenohId, u64>,
    closed: VecDeque<ZenohId>,
    bound: HashMap<u32, (ZenohId, u64)>,
}

impl Links {
    fn opened(&mut self, zid: ZenohId) {
        self.epoch += 1;
        self.open.insert(zid, self.epoch);
        self.closed.retain(|closed| *closed != zid);
    }

    fn closed(&mut self, zid: ZenohId) -> Vec<u32> {
        let epoch = self.open.remove(&zid);
        if self.closed.len() >= CLOSED_REMEMBERED {
            self.closed.pop_front();
        }
        self.closed.push_back(zid);
        let lost: Vec<u32> = self
            .bound
            .iter()
            .filter(|(_, (link, at))| *link == zid && Some(*at) == epoch)
            .map(|(generation, _)| *generation)
            .collect();
        for generation in &lost {
            self.bound.remove(generation);
        }
        lost
    }

    /// Whether that transport already closed.
    fn bind(&mut self, generation: u32, zid: ZenohId) -> bool {
        match self.open.get(&zid) {
            Some(epoch) => {
                self.bound.insert(generation, (zid, *epoch));
                false
            }
            None => self.closed.contains(&zid),
        }
    }

    fn unbind(&mut self, generation: u32) {
        self.bound.remove(&generation);
    }
}

type LaneKey = (u32, Kind, bool);

struct State {
    core: ChannelServer,
    next_query: u64,
    queries: HashMap<QueryId, Held>,
    running: HashMap<(u32, u64), CancellationToken>,
    links: Links,
    keys: HashMap<u32, u32>,
    lanes: HashMap<LaneKey, mpsc::UnboundedSender<Out>>,
    /// Kept, so a steady flow allocates no list per message.
    events: Vec<ServerEvent>,
    jobs: mpsc::UnboundedSender<Job>,
    stats: ServingStats,
}

pub(super) struct Shared {
    state: Mutex<State>,
    clock: Clock,
    request_key: String,
    reply_key: KeyExpr<'static>,
    shed: AtomicU64,
    oversized: AtomicU64,
    replying: Arc<AtomicUsize>,
    delivered: Notify,
    /// A large request is admitted off the serve loop, and its deadline may be the next.
    admitted: Notify,
    #[cfg(test)]
    sleeps_until: Mutex<Option<tokio::time::Instant>>,
    hold_ns: u64,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn stats(&self) -> ServingStats {
        let mut stats = self.lock().stats;
        stats.shed = self.shed.load(Ordering::Relaxed);
        stats.oversized += self.oversized.load(Ordering::Relaxed);
        stats
    }

    fn reply(
        self: &Arc<Self>,
        generation: u32,
        request_id: u64,
        result: Result<Answer, CtlError>,
        last: bool,
    ) {
        let now = self.clock.now_ns();
        let mut state = self.lock();
        let mut events = std::mem::take(&mut state.events);
        state
            .core
            .reply_into(generation, request_id, result, last, now, &mut events);
        if last {
            state.running.remove(&(generation, request_id));
        }
        route(self, &mut state, &mut events, None);
        state.events = events;
    }

    /// A query without keys or a header has nothing to pass over, so it never waits on a blocking
    /// thread.
    fn arrive(
        self: &Arc<Self>,
        order: &Arc<Sequencer<(u32, Kind), Arrival, Inbound>>,
        query: Query,
        permit: Permit,
    ) {
        let Some(payload) = query.payload().cloned() else {
            return;
        };
        let len = payload.len();
        let source = query.source_info().map(|info| info.source_id().zid());
        let inbound = self
            .lock()
            .core
            .inbound_received(Box::new(Payload(payload)));
        let Some(lane) = inbound.lane() else {
            let arrival = Arrival {
                query,
                source,
                call: false,
                _permit: permit,
            };
            self.admit(arrival, Some(inbound));
            return;
        };
        let call = lane.1 == Kind::ChannelRequest;
        let shared = self.clone();
        order.push(
            lane,
            Arrival {
                query,
                source,
                call,
                _permit: permit,
            },
            len,
            move || inbound.open(),
            move |arrival, inbound| {
                shared.admit(arrival, inbound);
                if len >= BULK_INLINE {
                    shared.admitted.notify_one();
                }
            },
        );
    }

    fn admit(self: &Arc<Self>, arrival: Arrival, inbound: Option<Inbound>) {
        let mut state = self.lock();
        let Some(inbound) = inbound else {
            state.stats.faults += 1;
            return;
        };
        let now = self.clock.now_ns();
        state.next_query += 1;
        let id = QueryId(state.next_query);
        state.queries.insert(
            id,
            Held {
                query: arrival.query,
                call: arrival.call,
            },
        );
        state.stats.requests += 1;
        let mut events = std::mem::take(&mut state.events);
        state
            .core
            .receive_inbound_into(id, inbound, now, &mut events);
        route(self, &mut state, &mut events, arrival.source);
        state.events = events;
    }

    /// `permit` is held until the answer has gone out, so the budget covers every handshake still
    /// held.
    fn handshake(&self, rng: &mut OsRng, query: Query, key: &str, permit: Permit) {
        let Some(payload) = query.payload() else {
            return;
        };
        let request = payload.to_bytes();
        let now = self.clock.now_ns();
        let reply = {
            let mut state = self.lock();
            state.stats.handshakes += 1;
            let answer = state.core.handshake(rng, &request, now);
            if let Err(refusal) = &answer.result {
                debug!(%refusal, "pair handshake refused");
            }
            answer.reply
        };
        self.reply_clear(query, key.to_string(), reply, Some(permit));
    }

    /// From a blocking thread: a peer that stops reading must not hold the serve loop.
    fn reply_clear<K>(&self, query: Query, key: K, reply: Vec<u8>, permit: Option<Permit>)
    where
        K: TryInto<KeyExpr<'static>> + Send + 'static,
        <K as TryInto<KeyExpr<'static>>>::Error: Into<zenoh::Error>,
    {
        let Some(slot) = ClearSlot::take(&self.replying) else {
            self.shed.fetch_add(1, Ordering::Relaxed);
            return;
        };
        tokio::task::spawn_blocking(move || {
            let (_slot, _permit) = (slot, permit);
            if let Err(err) = query.reply(key, ZBytes::from(reply)).express(true).wait() {
                debug!(%err, "pair clear reply not sent");
            }
        });
    }

    /// The links are read outside the state lock, and only when a connection is due to fall idle.
    fn tick(self: &Arc<Self>, transport: &Transport) {
        let now = self.clock.now_ns();
        let bound: Vec<(u32, ZenohId)> = {
            let mut state = self.lock();
            let due = state.core.peer_active(&[], self.hold_ns);
            if due.is_some_and(|at| at <= now) {
                let bound = state.links.bound.iter();
                bound
                    .map(|(generation, (zid, _))| (*generation, *zid))
                    .collect()
            } else {
                Vec::new()
            }
        };
        let seen: Vec<(u32, u64)> = if bound.is_empty() {
            Vec::new()
        } else {
            let alive = transport.links_alive();
            bound
                .iter()
                .filter_map(|(generation, zid)| {
                    Some((*generation, self.clock.ns_at(*alive.get(zid)?)))
                })
                .collect()
        };
        let mut state = self.lock();
        if !seen.is_empty() {
            state.core.peer_active(&seen, self.hold_ns);
        }
        let mut events = state.core.tick(now);
        route(self, &mut state, &mut events, None);
    }

    fn transport(self: &Arc<Self>, zid: ZenohId, open: bool) {
        let mut state = self.lock();
        if open {
            state.links.opened(zid);
            return;
        }
        for generation in state.links.closed(zid) {
            state.stats.links_lost += 1;
            let mut events = state.core.peer_lost(generation);
            route(self, &mut state, &mut events, None);
        }
    }

    fn deadline(&self) -> Option<tokio::time::Instant> {
        self.lock()
            .core
            .next_deadline()
            .map(|ns| self.clock.instant(ns))
    }

    fn stop(&self) {
        let mut state = self.lock();
        for (_, token) in state.running.drain() {
            token.cancel();
        }
        state.queries.clear();
        state.lanes.clear();
    }
}

struct ClearSlot(Arc<AtomicUsize>);

impl ClearSlot {
    fn take(replying: &Arc<AtomicUsize>) -> Option<Self> {
        if replying.fetch_add(1, Ordering::AcqRel) >= MAX_CLEAR_REPLIES {
            replying.fetch_sub(1, Ordering::AcqRel);
            return None;
        }
        Some(Self(replying.clone()))
    }
}

impl Drop for ClearSlot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

pub(super) struct Permit {
    bytes: usize,
    queued: Arc<AtomicUsize>,
}

impl Drop for Permit {
    fn drop(&mut self) {
        self.queued.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

struct Arrival {
    query: Query,
    source: Option<ZenohId>,
    call: bool,
    _permit: Permit,
}

fn route(
    shared: &Arc<Shared>,
    state: &mut State,
    events: &mut Vec<ServerEvent>,
    source: Option<ZenohId>,
) {
    let mut lost = Vec::new();
    for event in events.drain(..) {
        match event {
            ServerEvent::Send {
                query,
                message,
                last,
            } => {
                let held = if last {
                    state.queries.remove(&query)
                } else {
                    state.queries.get(&query).cloned()
                };
                if let Some(held) = held {
                    state.stats.replies += 1;
                    send(shared, state, held, message);
                }
            }
            ServerEvent::Hint { query, reply } => {
                if let Some(held) = state.queries.remove(&query) {
                    shared.reply_clear(held.query, shared.reply_key.clone(), reply, None);
                }
            }
            ServerEvent::Finish { query } => {
                state.queries.remove(&query);
            }
            ServerEvent::Run {
                generation,
                request_id,
                operation,
            } => {
                let Some(client) = state.core.client(generation).map(|(name, _)| name.clone())
                else {
                    continue;
                };
                let token = CancellationToken::new();
                state
                    .running
                    .insert((generation, request_id), token.clone());
                let call = Call {
                    generation,
                    request_id,
                    client,
                    operation,
                };
                let _ = state.jobs.send(Job { call, token });
            }
            ServerEvent::Cancel {
                generation,
                request_id,
            } => {
                if let Some(token) = state.running.remove(&(generation, request_id)) {
                    token.cancel();
                }
            }
            ServerEvent::Ended {
                generation,
                reason,
                cancelled,
            } => {
                for request_id in cancelled {
                    if let Some(token) = state.running.remove(&(generation, request_id)) {
                        token.cancel();
                    }
                }
                state.links.unbind(generation);
                if let Some(key) = state.keys.remove(&generation) {
                    state.lanes.retain(|(lane, _, _), _| *lane != key);
                }
                debug!(generation, ?reason, "pair connection ended");
            }
            ServerEvent::Opened {
                generation,
                client,
                suite,
                security,
                ..
            } => {
                info!(
                    generation,
                    %client,
                    suite = suite.name(),
                    protection = super::protection_name(security),
                    "pair connection opened"
                );
                if let Some(key) = state.core.down_key_id(generation) {
                    state.keys.insert(generation, key);
                }
                if let Some(zid) = source
                    && state.links.bind(generation, zid)
                {
                    lost.push(generation);
                }
            }
        }
    }
    for generation in lost {
        state.stats.links_lost += 1;
        let mut events = state.core.peer_lost(generation);
        route(shared, state, &mut events, None);
    }
}

/// A connection that is not live, as after a refused hello, has no lane.
fn send(shared: &Arc<Shared>, state: &mut State, held: Held, message: Outgoing) {
    let key_id = message.key_id();
    let kind = message.kind();
    let out = Out {
        query: held.query,
        message,
    };
    if !state.keys.values().any(|key| *key == key_id) {
        let shared = shared.clone();
        tokio::spawn(async move { deliver(&shared, out, true).await });
        return;
    }
    let call = held.call && kind == Kind::ChannelNotice;
    let lane = state.lanes.entry((key_id, kind, call)).or_insert_with(|| {
        let (tx, rx) = mpsc::unbounded_channel();
        tokio::spawn(lane(shared.clone(), rx, call));
        tx
    });
    let _ = lane.send(out);
}

/// One at a time, so each kind reaches Zenoh in sequence order. A call's notice may wait behind a
/// large answer, so it goes from a blocking thread.
async fn lane(shared: Arc<Shared>, mut replies: mpsc::UnboundedReceiver<Out>, blocking: bool) {
    while let Some(out) = replies.recv().await {
        deliver(&shared, out, blocking).await;
    }
}

async fn deliver(shared: &Arc<Shared>, out: Out, blocking: bool) {
    let Out { query, message } = out;
    if !message.is_wanted() {
        shared.lock().stats.delivered += 1;
        shared.delivered.notify_waiters();
        return;
    }
    let key = shared.reply_key.clone();
    let large = message.sealed_len() >= BULK_INLINE;
    #[cfg(test)]
    if large {
        tests::hold_large_seal().await;
    }
    let counted = shared.clone();
    let sent = off_thread(blocking || large, move || {
        let segments = message.seal_segments().map_err(|err| err.to_string())?;
        counted.lock().stats.sealed += 1;
        query
            .reply(key, segmented_payload(segments))
            .express(true)
            .wait()
            .map_err(|err| err.to_string())
    })
    .await;
    if let Some(Err(err)) = sent {
        debug!(%err, "pair reply not sealed or not sent");
    }
    shared.lock().stats.delivered += 1;
    shared.delivered.notify_waiters();
}

async fn dispatch<H: Handler>(
    shared: Arc<Shared>,
    handler: Arc<H>,
    mut jobs: mpsc::UnboundedReceiver<Job>,
) {
    let concurrent = handler.concurrent();
    while let Some(Job { call, token }) = jobs.recv().await {
        let answers = Answers {
            shared: shared.clone(),
            generation: call.generation,
            request_id: call.request_id,
            done: token.is_cancelled(),
            token,
        };
        if answers.done {
            continue;
        }
        if concurrent {
            let handler = handler.clone();
            tokio::spawn(async move { handler.handle(call, answers).await });
        } else if CatchUnwind(std::pin::pin!(handler.handle(call, answers)))
            .await
            .is_err()
        {
            error!("a pair handler panicked");
        }
    }
}

const HANDSHAKE_BURST: f64 = 64.0;
/// Every handshake costs Noise work before it authenticates, and Zenoh bounds what a link
/// reassembles only as a whole, not for each key.
const HANDSHAKE_RATE: f64 = 256.0;

struct HandshakeRate {
    tokens: f64,
    last: tokio::time::Instant,
}

impl HandshakeRate {
    fn new(now: tokio::time::Instant) -> Self {
        Self {
            tokens: HANDSHAKE_BURST,
            last: now,
        }
    }

    fn take(&mut self, now: tokio::time::Instant) -> bool {
        let refill = now.duration_since(self.last).as_secs_f64() * HANDSHAKE_RATE;
        self.tokens = (self.tokens + refill).min(HANDSHAKE_BURST);
        self.last = now;
        if self.tokens < 1.0 {
            return false;
        }
        self.tokens -= 1.0;
        true
    }
}

struct Queues {
    handshakes: mpsc::Receiver<(Query, Permit)>,
    requests: mpsc::Receiver<(Query, Permit)>,
    transports: mpsc::UnboundedReceiver<(ZenohId, bool)>,
}

async fn serve(
    shared: Arc<Shared>,
    transport: Transport,
    mut queues: Queues,
    handshake_key: String,
    cancel: CancellationToken,
) {
    let mut rng = OsRng;
    let order = Sequencer::new(tokio::runtime::Handle::current());
    let mut rate = HandshakeRate::new(tokio::time::Instant::now());
    loop {
        let deadline = shared.deadline();
        #[cfg(test)]
        {
            *shared
                .sleeps_until
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = deadline;
        }
        let due = async {
            match deadline {
                Some(at) => tokio::time::sleep_until(at).await,
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            biased;
            () = cancel.cancelled() => break,
            Some((zid, open)) = queues.transports.recv() => shared.transport(zid, open),
            () = due => shared.tick(&transport),
            () = shared.admitted.notified() => {}
            Some((query, permit)) = queues.handshakes.recv() => {
                if rate.take(tokio::time::Instant::now()) {
                    shared.handshake(&mut rng, query, &handshake_key, permit);
                } else {
                    shared.shed.fetch_add(1, Ordering::Relaxed);
                }
            }
            Some((query, permit)) = queues.requests.recv() => {
                shared.arrive(&order, query, permit);
            }
        }
    }
    shared.stop();
}

async fn supervise(
    what: &'static str,
    task: impl Future<Output = ()> + Send + 'static,
    status: watch::Sender<Option<String>>,
    cancel: CancellationToken,
) {
    let ended = CatchUnwind(Box::pin(task)).await;
    if cancel.is_cancelled() {
        return;
    }
    let why = match ended {
        Ok(()) => format!("the pair server's {what} task ended"),
        Err(panic) => {
            let message = panic
                .downcast_ref::<&str>()
                .map(ToString::to_string)
                .or_else(|| panic.downcast_ref::<String>().cloned())
                .unwrap_or_default();
            format!("the pair server's {what} task panicked: {message}")
        }
    };
    error!("{why}; it no longer answers");
    status.send_replace(Some(why));
}

struct CatchUnwind<P>(P);

impl<P> Future for CatchUnwind<Pin<P>>
where
    P: std::ops::DerefMut<Target: Future> + Unpin,
{
    type Output = Result<<P::Target as Future>::Output, Box<dyn std::any::Any + Send>>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let task = self.get_mut().0.as_mut();
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| task.poll(cx))) {
            Ok(Poll::Pending) => Poll::Pending,
            Ok(Poll::Ready(done)) => Poll::Ready(Ok(done)),
            Err(panic) => Poll::Ready(Err(panic)),
        }
    }
}

pub struct Serving {
    shared: Arc<Shared>,
    cancel: CancellationToken,
    tasks: Vec<tokio::task::JoinHandle<()>>,
    entities: Option<Entities>,
    status: watch::Receiver<Option<String>>,
    pub(super) listening: Option<Listening>,
}

struct Entities {
    _handshakes: Queryable<()>,
    _requests: Queryable<()>,
    _transports: TransportEventsListener<()>,
}

impl std::fmt::Debug for Serving {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Serving")
            .field("request_key", &self.shared.request_key)
            .field("live", &self.live())
            .finish_non_exhaustive()
    }
}

struct Dropped<'a> {
    oversized: &'a AtomicU64,
    shed: &'a AtomicU64,
}

fn intake<T>(
    queue: &mpsc::Sender<(T, Permit)>,
    item: T,
    len: usize,
    limit: usize,
    (queued, budget): (&Arc<AtomicUsize>, usize),
    dropped: &Dropped<'_>,
) {
    if len > limit {
        dropped.oversized.fetch_add(1, Ordering::Relaxed);
        return;
    }
    if queued.fetch_add(len, Ordering::Relaxed) + len > budget {
        queued.fetch_sub(len, Ordering::Relaxed);
        dropped.shed.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let permit = Permit {
        bytes: len,
        queued: queued.clone(),
    };
    if queue.try_send((item, permit)).is_err() {
        dropped.shed.fetch_add(1, Ordering::Relaxed);
    }
}

fn payload_len(query: &Query) -> usize {
    query.payload().map_or(0, ZBytes::len)
}

impl Shared {
    fn dropped(&self) -> Dropped<'_> {
        Dropped {
            oversized: &self.oversized,
            shed: &self.shed,
        }
    }
}

impl Serving {
    pub async fn start<H: Handler>(
        transport: &Transport,
        identity: StaticKeypair,
        config: ServerConfig,
        handler: H,
    ) -> Result<Self, Error> {
        let mut config = config;
        config.post_quantum_integrity |= super::pq_integrity_from_env()?;
        config.check().map_err(|why| {
            SessionError::Config(format!("{why} ({}=1 allows it)", super::PQ_INTEGRITY_VAR))
        })?;
        let session = transport.control();
        let handshake_key = config.address.handshake_key();
        let limit = config.limits.max_message_bytes as usize + OVERHEAD;
        let hold_ns = super::limits::hold_ns(config.limits.max_message_bytes);
        let core = ChannelServer::new(identity, config);
        let request_key = core.request_key().to_string();
        let (jobs, job_rx) = mpsc::unbounded_channel();
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                core,
                next_query: 0,
                queries: HashMap::new(),
                running: HashMap::new(),
                links: Links::default(),
                keys: HashMap::new(),
                lanes: HashMap::new(),
                events: Vec::new(),
                jobs,
                stats: ServingStats::default(),
            }),
            clock: Clock::new(),
            request_key: request_key.clone(),
            reply_key: KeyExpr::try_from(request_key.clone()).map_err(SessionError::from)?,
            shed: AtomicU64::new(0),
            oversized: AtomicU64::new(0),
            replying: Arc::new(AtomicUsize::new(0)),
            delivered: Notify::new(),
            admitted: Notify::new(),
            #[cfg(test)]
            sleeps_until: Mutex::default(),
            hold_ns,
        });
        let (transports_tx, transports) = mpsc::unbounded_channel();
        let watched = session
            .info()
            .transport_events_listener()
            .history(true)
            .callback(move |event| {
                let open = event.kind() == SampleKind::Put;
                let _ = transports_tx.send((*event.transport().zid(), open));
            })
            .await
            .map_err(SessionError::from)?;
        let (hs_tx, handshakes) = mpsc::channel(HANDSHAKE_QUEUE);
        let (gate, handshake_bytes) = (shared.clone(), Arc::new(AtomicUsize::new(0)));
        let handshake_queryable = session
            .declare_queryable(&handshake_key)
            .complete(true)
            .callback(move |query| {
                let len = payload_len(&query);
                let queued = (&handshake_bytes, HANDSHAKE_QUEUE_BYTES);
                intake(
                    &hs_tx,
                    query,
                    len,
                    MAX_HANDSHAKE_BYTES,
                    queued,
                    &gate.dropped(),
                );
            })
            .await
            .map_err(SessionError::from)?;
        let (request_tx, requests) = mpsc::channel(REQUEST_QUEUE);
        let budget = limit.saturating_mul(REQUEST_QUEUE_LARGEST);
        let (gate, request_bytes) = (shared.clone(), Arc::new(AtomicUsize::new(0)));
        let request_queryable = session
            .declare_queryable(&request_key)
            .complete(true)
            .callback(move |query| {
                let len = payload_len(&query);
                let queued = (&request_bytes, budget);
                intake(&request_tx, query, len, limit, queued, &gate.dropped());
            })
            .await
            .map_err(SessionError::from)?;
        let cancel = CancellationToken::new();
        let (status_tx, status) = watch::channel(None);
        let queues = Queues {
            handshakes,
            requests,
            transports,
        };
        let tasks = vec![
            tokio::spawn(supervise(
                "serve",
                serve(
                    shared.clone(),
                    transport.clone(),
                    queues,
                    handshake_key,
                    cancel.clone(),
                ),
                status_tx.clone(),
                cancel.clone(),
            )),
            tokio::spawn(supervise(
                "dispatch",
                dispatch(shared.clone(), Arc::new(handler), job_rx),
                status_tx,
                cancel.clone(),
            )),
        ];
        Ok(Self {
            shared,
            cancel,
            tasks,
            entities: Some(Entities {
                _handshakes: handshake_queryable,
                _requests: request_queryable,
                _transports: watched,
            }),
            status,
            listening: None,
        })
    }

    pub fn request_key(&self) -> &str {
        &self.shared.request_key
    }

    pub fn live(&self) -> Vec<u32> {
        self.shared.lock().core.live()
    }

    pub fn client(&self, generation: u32) -> Option<ParticipantId> {
        self.shared
            .lock()
            .core
            .client(generation)
            .map(|(name, _)| name.clone())
    }

    pub fn counters(&self) -> ServerCounters {
        self.shared.lock().core.counters()
    }

    pub fn connections(&self) -> Vec<ConnectionInfo> {
        let state = self.shared.lock();
        let core = &state.core;
        let security = core.config().security;
        core.live()
            .into_iter()
            .filter_map(|generation| {
                let (client, _) = core.client(generation)?;
                Some(ConnectionInfo {
                    generation,
                    client: client.clone(),
                    suite: core.suite(generation)?,
                    security,
                })
            })
            .collect()
    }

    pub fn stats(&self) -> ServingStats {
        self.shared.stats()
    }

    pub fn config(&self) -> ServerConfig {
        self.shared.lock().core.config().clone()
    }

    pub fn failure(&self) -> Option<String> {
        self.status.borrow().clone()
    }

    pub fn failed(&self) -> impl Future<Output = String> + Send + 'static {
        let mut status = self.status.clone();
        async move {
            let why = status
                .wait_for(Option::is_some)
                .await
                .map(|why| why.clone().unwrap_or_default());
            match why {
                Ok(why) => why,
                Err(_) => std::future::pending().await,
            }
        }
    }

    /// Call it before [`close`](Self::close), which drops what has not left.
    pub async fn flush(&self, deadline: tokio::time::Instant) -> bool {
        let handed = self.shared.lock().stats.replies;
        loop {
            let woken = self.shared.delivered.notified();
            tokio::pin!(woken);
            woken.as_mut().enable();
            if self.shared.lock().stats.delivered >= handed {
                break;
            }
            if tokio::time::timeout_at(deadline, woken).await.is_err()
                && self.shared.lock().stats.delivered < handed
            {
                return false;
            }
        }
        // A close resets a link its client has sent to since, discarding what it had not sent.
        match &self.listening {
            Some(listening) => listening.drained(deadline).await,
            None => true,
        }
    }

    /// Holds the key: a credential.
    pub fn invite(&self) -> Option<String> {
        self.listening.as_ref().map(Listening::invite)
    }

    pub fn address(&self) -> Option<&crate::address::SessionAddress> {
        self.listening.as_ref().map(|l| &l.address)
    }

    pub async fn close(mut self) {
        self.halt();
        if let Some(listening) = self.listening.take() {
            listening.close().await;
        }
    }

    fn halt(&mut self) {
        self.cancel.cancel();
        self.entities.take();
        for task in self.tasks.drain(..) {
            task.abort();
        }
        self.shared.stop();
    }
}

impl Drop for Serving {
    fn drop(&mut self) {
        self.halt();
    }
}

#[cfg(test)]
mod tests;
