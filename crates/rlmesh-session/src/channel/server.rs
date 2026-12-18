//! The server's network end: the two queryables, the core's events, the handler's calls.

use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::debug;
use zenoh::bytes::ZBytes;
use zenoh::query::{Query, Queryable};
use zenoh::sample::SampleKind;
use zenoh::session::{TransportEventsListener, ZenohId};

use super::core::{ChannelServer, Outgoing, QueryId, ServerConfig, ServerCounters, ServerEvent};
use super::listen::Listening;
use super::{Clock, Error, bulk};
use crate::crypto::StaticKeypair;
use crate::crypto::sealed::OVERHEAD;
use crate::error::SessionError;
use crate::host::OsRng;
use crate::transport::{Transport, segmented_payload};
use crate::wire::{Answer, CtlError, CtlStatus, Operation, ParticipantId};

/// The most bytes a handshake request may have; a larger one is dropped unread.
const MAX_HANDSHAKE_BYTES: usize = 64 << 10;

/// Transport closes remembered for a hello that arrives after its link is gone.
const CLOSED_REMEMBERED: usize = 64;

/// One operation a [`Handler`] runs.
#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    /// The connection's generation.
    pub generation: u32,
    /// The request.
    pub request_id: u64,
    /// The client's name.
    pub client: ParticipantId,
    /// What to run.
    pub operation: Operation,
}

/// What runs a server's operations.
///
/// A call gets its [`Answers`]: any number of interim answers, then a final one. When the
/// client cancels the call or its connection ends, the call's token fires and its answers are
/// dropped; a handler that ignores it runs to its end.
pub trait Handler: Send + Sync + 'static {
    /// Runs `call`, answering through `answers`.
    fn handle(&self, call: Call, answers: Answers) -> impl Future<Output = ()> + Send;

    /// Whether calls may run side by side (a model); otherwise each waits for the one before
    /// it to return (an env), across every connection.
    fn concurrent(&self) -> bool {
        false
    }
}

/// A [`Handler`] from an async function with one answer per call ([`handler_fn`]).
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

/// A handler that answers each call with what `run` returns, one call at a time.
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
    /// The same handler, its calls run side by side when `concurrent`.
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

/// A call's answers. Dropping it without [`finish`](Self::finish) refuses the call.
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
    /// Sends an interim answer; more follow.
    ///
    /// # Errors
    /// [`Error::Cancelled`] once the call is cancelled, [`Error::Closed`] after the final one.
    pub fn send(&mut self, answer: Answer) -> Result<(), Error> {
        self.answer(Ok(answer), false)
    }

    /// Sends the final answer, or refuses the call.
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
        self.shared
            .reply(self.generation, self.request_id, result, self.done);
        Ok(())
    }

    /// Whether the call was cancelled.
    pub fn is_cancelled(&self) -> bool {
        self.token.is_cancelled()
    }

    /// Resolves when the call is cancelled.
    pub async fn cancelled(&self) {
        self.token.cancelled().await;
    }

    /// The call's cancellation token.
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

/// What a server's transport received and sent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ServingStats {
    /// Handshake queries handed to the core.
    pub handshakes: u64,
    /// Request queries handed to the core.
    pub requests: u64,
    /// Replies handed to their query, to seal and send.
    pub replies: u64,
    /// Replies sealed, outside the core's lock, and given to Zenoh.
    pub sealed: u64,
    /// Queries dropped unread for their size.
    pub oversized: u64,
    /// Connections ended because their client's link closed.
    pub links_lost: u64,
}

struct Job {
    call: Call,
    token: CancellationToken,
}

struct State {
    core: ChannelServer,
    next_query: u64,
    queries: HashMap<QueryId, mpsc::UnboundedSender<Outgoing>>,
    running: HashMap<(u32, u64), CancellationToken>,
    links: HashMap<u32, ZenohId>,
    closed: VecDeque<ZenohId>,
    jobs: mpsc::UnboundedSender<Job>,
    stats: ServingStats,
}

pub(super) struct Shared {
    state: Mutex<State>,
    clock: Clock,
    request_key: String,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn reply(
        &self,
        generation: u32,
        request_id: u64,
        result: Result<Answer, CtlError>,
        last: bool,
    ) {
        let now = self.clock.now_ns();
        let mut state = self.lock();
        let events = state.core.reply(generation, request_id, result, last, now);
        if last {
            state.running.remove(&(generation, request_id));
        }
        route(&mut state, events, None);
    }

    /// Takes one request query. The pass over its body runs between two short holds of the
    /// lock, and queries are taken one at a time in arrival order, so env calls reach the core
    /// in the order they came.
    async fn receive(self: &Arc<Self>, query: Query) {
        let limit = self.lock().core.config().limits.max_message_bytes as usize + OVERHEAD;
        let Some(payload) = query.payload() else {
            return;
        };
        if payload.len() > limit {
            self.lock().stats.oversized += 1;
            return;
        }
        let msg = payload.to_bytes().into_owned();
        let len = msg.len();
        let inbound = self.lock().core.inbound(msg);
        let inbound = bulk(len, move || inbound.open()).await;
        let source = query.source_info().map(|info| info.source_id().zid());
        let (tx, rx) = mpsc::unbounded_channel();
        let now = self.clock.now_ns();
        let mut state = self.lock();
        state.next_query += 1;
        let id = QueryId(state.next_query);
        state.queries.insert(id, tx);
        state.stats.requests += 1;
        let events = state.core.receive_inbound(id, inbound, now);
        route(&mut state, events, source);
        drop(state);
        tokio::spawn(answer_query(self.clone(), query, rx));
    }

    fn handshake(&self, rng: &mut OsRng, query: &Query) -> Option<Vec<u8>> {
        let payload = query.payload()?;
        if payload.len() > MAX_HANDSHAKE_BYTES {
            self.lock().stats.oversized += 1;
            return None;
        }
        let request = payload.to_bytes();
        let now = self.clock.now_ns();
        let mut state = self.lock();
        state.stats.handshakes += 1;
        let answer = state.core.handshake(rng, &request, now);
        if let Err(refusal) = &answer.result {
            debug!(%refusal, "pair handshake refused");
        }
        Some(answer.reply)
    }

    fn tick(&self) {
        let now = self.clock.now_ns();
        let mut state = self.lock();
        let events = state.core.tick(now);
        route(&mut state, events, None);
    }

    fn link_closed(&self, zid: ZenohId) {
        let mut state = self.lock();
        let lost: Vec<u32> = state
            .links
            .iter()
            .filter(|(_, link)| **link == zid)
            .map(|(generation, _)| *generation)
            .collect();
        if state.closed.len() >= CLOSED_REMEMBERED {
            state.closed.pop_front();
        }
        state.closed.push_back(zid);
        for generation in lost {
            state.stats.links_lost += 1;
            let events = state.core.peer_lost(generation);
            route(&mut state, events, None);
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
    }
}

fn route(state: &mut State, events: Vec<ServerEvent>, source: Option<ZenohId>) {
    let mut lost = Vec::new();
    for event in events {
        match event {
            ServerEvent::Send {
                query,
                message,
                last,
            } => {
                if let Some(tx) = state.queries.get(&query) {
                    state.stats.replies += 1;
                    let _ = tx.send(message);
                }
                if last {
                    state.queries.remove(&query);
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
                let token = CancellationToken::new();
                state
                    .running
                    .insert((generation, request_id), token.clone());
                let client = state
                    .core
                    .client(generation)
                    .map(|(name, _)| name.clone())
                    .unwrap_or_else(|| unreachable!("a call runs on a live connection"));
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
                state.links.remove(&generation);
                debug!(generation, ?reason, "pair connection ended");
            }
            ServerEvent::Opened {
                generation, client, ..
            } => {
                debug!(generation, %client, "pair connection opened");
                if let Some(zid) = source {
                    if state.closed.contains(&zid) {
                        lost.push(generation);
                    } else {
                        state.links.insert(generation, zid);
                    }
                }
            }
        }
    }
    for generation in lost {
        state.stats.links_lost += 1;
        let events = state.core.peer_lost(generation);
        route(state, events, None);
    }
}

/// Seals one query's replies, in order and outside the core's lock, and sends them.
async fn answer_query(
    shared: Arc<Shared>,
    query: Query,
    mut replies: mpsc::UnboundedReceiver<Outgoing>,
) {
    while let Some(message) = replies.recv().await {
        let sealed = bulk(message.sealed_len(), move || message.seal_segments()).await;
        let payload = match sealed {
            Ok(segments) => segmented_payload(segments),
            Err(err) => {
                debug!(%err, "pair reply not sealed");
                continue;
            }
        };
        shared.lock().stats.sealed += 1;
        if let Err(err) = query
            .reply(&shared.request_key, payload)
            .express(true)
            .await
        {
            debug!(%err, "pair reply not sent");
        }
    }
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
        let handler = handler.clone();
        let running = tokio::spawn(async move { handler.handle(call, answers).await });
        if !concurrent && let Err(err) = running.await {
            debug!(%err, "a pair handler failed");
        }
    }
}

async fn serve(
    shared: Arc<Shared>,
    mut handshakes: mpsc::UnboundedReceiver<Query>,
    mut requests: mpsc::UnboundedReceiver<Query>,
    mut closed: mpsc::UnboundedReceiver<ZenohId>,
    handshake_key: String,
    cancel: CancellationToken,
) {
    let mut rng = OsRng;
    loop {
        let deadline = shared.deadline();
        let due = async {
            match deadline {
                Some(at) => tokio::time::sleep_until(at).await,
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            () = cancel.cancelled() => break,
            Some(zid) = closed.recv() => shared.link_closed(zid),
            Some(query) = handshakes.recv() => {
                if let Some(reply) = shared.handshake(&mut rng, &query)
                    && let Err(err) = query
                        .reply(&handshake_key, ZBytes::from(reply))
                        .express(true)
                        .await
                {
                    debug!(%err, "pair handshake reply not sent");
                }
            }
            Some(query) = requests.recv() => shared.receive(query).await,
            () = due => shared.tick(),
        }
    }
    shared.stop();
}

/// A pair server on Zenoh: its two queryables and the tasks that drive its core. Dropping it
/// stops serving (as [`close`](Self::close) does, without waiting).
pub struct Serving {
    shared: Arc<Shared>,
    cancel: CancellationToken,
    tasks: Vec<tokio::task::JoinHandle<()>>,
    entities: Option<Entities>,
    pub(super) listening: Option<Listening>,
}

struct Entities {
    _handshakes: Queryable<()>,
    _requests: Queryable<()>,
    _closed: TransportEventsListener<()>,
}

impl std::fmt::Debug for Serving {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Serving")
            .field("request_key", &self.shared.request_key)
            .field("live", &self.live())
            .finish_non_exhaustive()
    }
}

impl Serving {
    /// Serves `config.address` on `transport`'s control session under the static key
    /// `identity`, running each operation in `handler`. It declares the handshake key and the
    /// request key, and watches for its clients' links closing.
    ///
    /// # Errors
    /// [`Error::Session`] when Zenoh refuses a declaration.
    pub async fn start<H: Handler>(
        transport: &Transport,
        identity: StaticKeypair,
        config: ServerConfig,
        handler: H,
    ) -> Result<Self, Error> {
        let session = transport.control();
        let handshake_key = config.address.handshake_key();
        let core = ChannelServer::new(identity, config);
        let request_key = core.request_key().to_string();
        let (jobs, job_rx) = mpsc::unbounded_channel();
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                core,
                next_query: 0,
                queries: HashMap::new(),
                running: HashMap::new(),
                links: HashMap::new(),
                closed: VecDeque::new(),
                jobs,
                stats: ServingStats::default(),
            }),
            clock: Clock::new(),
            request_key: request_key.clone(),
        });
        let (closed_tx, closed_rx) = mpsc::unbounded_channel();
        let closed = session
            .info()
            .transport_events_listener()
            .callback(move |event| {
                if event.kind() == SampleKind::Delete {
                    let _ = closed_tx.send(*event.transport().zid());
                }
            })
            .await
            .map_err(SessionError::from)?;
        let (hs_tx, hs_rx) = mpsc::unbounded_channel();
        let handshakes = session
            .declare_queryable(&handshake_key)
            .complete(true)
            .callback(move |query| {
                let _ = hs_tx.send(query);
            })
            .await
            .map_err(SessionError::from)?;
        let (request_tx, request_rx) = mpsc::unbounded_channel();
        let requests = session
            .declare_queryable(&request_key)
            .complete(true)
            .callback(move |query| {
                let _ = request_tx.send(query);
            })
            .await
            .map_err(SessionError::from)?;
        let cancel = CancellationToken::new();
        let tasks = vec![
            tokio::spawn(serve(
                shared.clone(),
                hs_rx,
                request_rx,
                closed_rx,
                handshake_key,
                cancel.clone(),
            )),
            tokio::spawn(dispatch(shared.clone(), Arc::new(handler), job_rx)),
        ];
        Ok(Self {
            shared,
            cancel,
            tasks,
            entities: Some(Entities {
                _handshakes: handshakes,
                _requests: requests,
                _closed: closed,
            }),
            listening: None,
        })
    }

    /// The key it answers requests on (`l/{name}` or `m/{name}`).
    pub fn request_key(&self) -> &str {
        &self.shared.request_key
    }

    /// The generations of its live connections, oldest first.
    pub fn live(&self) -> Vec<u32> {
        self.shared.lock().core.live()
    }

    /// The name of live connection `generation`'s client.
    pub fn client(&self, generation: u32) -> Option<ParticipantId> {
        self.shared
            .lock()
            .core
            .client(generation)
            .map(|(name, _)| name.clone())
    }

    /// What the core dropped without answering.
    pub fn counters(&self) -> ServerCounters {
        self.shared.lock().core.counters()
    }

    /// What its transport received and sent.
    pub fn stats(&self) -> ServingStats {
        self.shared.lock().stats
    }

    /// Its configuration, as the core holds it (the idle timeout at least the floor).
    pub fn config(&self) -> ServerConfig {
        self.shared.lock().core.config().clone()
    }

    /// Where clients dial it, with the key (a credential), when it listens on an address of its
    /// own ([`super::listen`]).
    pub fn invite(&self) -> Option<String> {
        self.listening.as_ref().map(Listening::invite)
    }

    /// The session address it listens at, when it listens on one of its own.
    pub fn address(&self) -> Option<&crate::address::SessionAddress> {
        self.listening.as_ref().map(|l| &l.address)
    }

    /// Stops serving: undeclares its keys, cancels running calls and closes its own listener.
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
