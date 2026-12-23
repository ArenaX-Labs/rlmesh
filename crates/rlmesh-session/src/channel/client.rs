use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::Duration;

use tokio::sync::{Notify, mpsc};
use tokio::task::JoinHandle;
use tracing::{debug, info, warn};
use zenoh::Wait;
use zenoh::bytes::ZBytes;
use zenoh::cancellation::CancellationToken as Queries;
use zenoh::handlers::FifoChannelHandler;
use zenoh::key_expr::KeyExpr;
use zenoh::qos::{CongestionControl, Priority};
use zenoh::query::{ConsolidationMode, QueryTarget, Reply};
use zenoh::sample::SourceInfo;
use zenoh::session::ZenohId;

use super::core::{
    Address as ChannelAddress, ChannelClient, ChannelError, ClientConfig, ClientHandshake,
    InboundReply, Incoming, Joined, Outgoing, read_retry_hint,
};
use super::limits::SILENCE;
use super::{
    BULK_INLINE, CALL_PRIORITY, CONTROL_PRIORITY, Clock, Error, Payload, QUERY_TIMEOUT, Sequencer,
    add_features, bulk, off_thread,
};
use crate::auth::Credential;
use crate::crypto::suite::{Suite, Suites};
use crate::crypto::{Kind, Security, StaticKeypair};
use crate::error::SessionError;
use crate::host::OsRng;
use crate::transport::{LinkProbe, SessionLease, Transport, close_apart, segmented_payload};
use crate::wire::error::WireError;
use crate::wire::keys::SessionKeys;
use crate::wire::{
    Answer, ChannelAccept, ChannelLimits, CtlError, CtlStatus, Operation, ParticipantId,
};

const HANDSHAKE_ASK: Duration = Duration::from_secs(2);
const CLOSE_WAIT: Duration = Duration::from_secs(1);
const RETRY_BACKOFF: Duration = Duration::from_millis(50);
const LINK_SAMPLE: Duration = Duration::from_millis(250);

/// Zenoh 1.10.1 keeps a task of about 650 bytes for each query until its timeout, though it was
/// answered: only the close of its session ends it. Remove [`Asking`] and
/// [`Transport::another_session`] once Zenoh ends it with the query. Each session leaves about
/// 1.3 KiB until the connection closes.
const QUERIES_PER_SESSION: u32 = 1000;

#[derive(Clone, Debug)]
pub struct DialOptions {
    pub name: Option<ParticipantId>,
    pub timeout: Duration,
    pub min_security: Security,
    pub supports: Vec<String>,
    pub requires: Vec<String>,
    pub build: String,
    pub identity: Option<StaticKeypair>,
    /// Uses the Zenoh session of a server in this process instead of a link of its own.
    pub ride: bool,
    pub retries: u32,
    pub suites: Option<Suites>,
    pub suite: Option<Suite>,
    pub post_quantum_integrity: bool,
    /// Shared by a caller that dials again, so its redials count together.
    pub budget: Option<Arc<DialBudget>>,
}

#[derive(Debug, Default)]
pub struct DialBudget {
    state: Mutex<BudgetState>,
}

#[derive(Debug, Default)]
struct BudgetState {
    redials: u32,
    suite_redialled: bool,
    suite: Option<Suite>,
}

impl DialBudget {
    pub const MAX_REDIALS: u32 = 64;

    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    fn lock(&self) -> MutexGuard<'_, BudgetState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn spend(&self) -> bool {
        let mut state = self.lock();
        if state.redials >= Self::MAX_REDIALS {
            return false;
        }
        state.redials += 1;
        true
    }

    pub fn spent(&self) -> u32 {
        self.lock().redials
    }

    fn redial_suite(&self, suite: Suite) -> bool {
        let mut state = self.lock();
        if state.suite_redialled || state.redials >= Self::MAX_REDIALS {
            return false;
        }
        state.suite_redialled = true;
        state.redials += 1;
        state.suite = Some(suite);
        true
    }

    fn suite(&self) -> Option<Suite> {
        self.lock().suite
    }
}

impl Default for DialOptions {
    fn default() -> Self {
        Self {
            name: None,
            timeout: super::listen::DIAL_TIMEOUT,
            min_security: super::core::DEFAULT_SECURITY,
            supports: Vec::new(),
            requires: Vec::new(),
            build: String::new(),
            identity: None,
            ride: true,
            retries: 2,
            suites: None,
            suite: None,
            post_quantum_integrity: false,
            budget: None,
        }
    }
}

type Delivered = (Result<Arrived, Error>, bool);

/// Parts are joined only when the caller takes the answer, so the copy holds up no other reply.
#[derive(Debug)]
enum Arrived {
    Whole(Answer),
    InParts(Joined),
}

#[derive(Debug, Default)]
struct Mailbox {
    /// The answers not yet taken, and whether it is closed.
    state: Mutex<(VecDeque<Delivered>, bool)>,
    ready: Notify,
}

struct Sink(Arc<Mailbox>);

const MAILBOXES: usize = 16;

impl Mailbox {
    fn empty() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new((VecDeque::with_capacity(1), false)),
            ready: Notify::new(),
        })
    }
}

impl Sink {
    fn fail(&self, error: Error) {
        self.reply(Err(error), true);
    }

    fn reply(&self, answer: Result<Arrived, Error>, last: bool) {
        self.0
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .0
            .push_back((answer, last));
        self.0.ready.notify_one();
    }
}

impl Drop for Sink {
    fn drop(&mut self) {
        self.0
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .1 = true;
        self.0.ready.notify_one();
    }
}

struct Request {
    sink: Sink,
    attempt: u32,
    within: Option<Duration>,
    deadline: Option<tokio::time::Instant>,
}

struct State {
    core: ChannelClient,
    requests: HashMap<u64, Request>,
    mailboxes: Vec<Arc<Mailbox>>,
    replied_ns: u64,
    /// Only an earlier deadline wakes [`keep`].
    due_ns: u64,
}

enum Event {
    Reply { call: Option<u64> },
    Ended { request_id: u64, attempt: u32 },
}

/// Dropped with the query's callback: its replies are over.
struct Ends {
    inner: Weak<Inner>,
    request_id: u64,
    attempt: u32,
    _lease: Option<Arc<SessionLease>>,
}

impl Drop for Ends {
    fn drop(&mut self) {
        let ended = Event::Ended {
            request_id: self.request_id,
            attempt: self.attempt,
        };
        with(&self.inner, |inner| {
            inner
                .order
                .barrier(ended, |event, opened| inner.admit(event, opened));
        });
    }
}

/// The last handle holds a Zenoh session, whose drop waits for Zenoh. A thread Zenoh receives on
/// must not, so the runtime drops it.
fn with(inner: &Weak<Inner>, f: impl FnOnce(&Arc<Inner>)) {
    let Some(inner) = inner.upgrade() else { return };
    f(&inner);
    if let Some(last) = Arc::into_inner(inner) {
        last.runtime.clone().spawn_blocking(move || drop(last));
    }
}

/// Each query's callback holds the lease, so a session outlives every query asked through it.
struct Asking {
    session: zenoh::Session,
    lease: Option<Arc<SessionLease>>,
    queries: u32,
}

impl Asking {
    fn new(transport: &Transport) -> Self {
        let (session, lease) = match transport.another_session() {
            Some((session, lease)) => (session, Some(Arc::new(lease))),
            None => (transport.control().clone(), None),
        };
        Self {
            session,
            lease,
            queries: 0,
        }
    }
}

fn deliver(inner: &Weak<Inner>, call: Option<u64>, reply: &Reply) {
    let Ok(sample) = reply.result() else { return };
    let payload = sample.payload().clone();
    with(inner, |inner| {
        let len = payload.len();
        let inbound = inner
            .lock()
            .core
            .inbound_received(Box::new(Payload(payload)));
        let Some(kind) = inbound.kind() else { return };
        let owner = Arc::downgrade(inner);
        let admit = move |event, opened| with(&owner, |inner| inner.admit(event, opened));
        let event = Event::Reply { call };
        inner
            .order
            .push(kind, event, len, move || inbound.open(), admit);
    });
}

struct Asked {
    request_id: u64,
    attempt: u32,
}

struct Inner {
    state: Mutex<State>,
    /// Held until Zenoh has the query, so calls reach the wire in request-id order.
    calls: tokio::sync::Mutex<()>,
    /// A call query's end leaves after every reply it carried.
    order: Arc<Sequencer<Kind, Event, InboundReply>>,
    runtime: tokio::runtime::Handle,
    controls: mpsc::UnboundedSender<Vec<u8>>,
    /// Cancels every call query at once.
    queries: Queries,
    asking: Mutex<Asking>,
    wake: Arc<Notify>,
    probe: Mutex<Option<LinkProbe>>,
    transport: Transport,
    owned: bool,
    key: String,
    query_key: KeyExpr<'static>,
    clock: Clock,
    idle: Duration,
    hold_ns: u64,
    max_len: usize,
    retries: u32,
}

impl Inner {
    /// A request given up on alone is released by the server, or by its query's timeout.
    fn release(&self) {
        let queries = self.queries.clone();
        self.runtime.spawn(async move {
            let _ = queries.cancel().await;
        });
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn asking(&self) -> MutexGuard<'_, Asking> {
        self.asking.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The successor opens on a blocking thread, so no query waits for it.
    fn ask_through(self: &Arc<Self>) -> (zenoh::Session, Option<Arc<SessionLease>>) {
        let mut asking = self.asking();
        asking.queries = asking.queries.saturating_add(1);
        if asking.queries == QUERIES_PER_SESSION && asking.lease.is_some() {
            let inner = Arc::downgrade(self);
            tokio::task::spawn_blocking(move || {
                if let Some(inner) = inner.upgrade() {
                    let next = Asking::new(&inner.transport);
                    let _before = std::mem::replace(&mut *inner.asking(), next);
                }
            });
        }
        (asking.session.clone(), asking.lease.clone())
    }

    /// A push waits while the link is full, a control message's too, so those and large messages
    /// go from a blocking thread.
    async fn ask(
        self: &Arc<Self>,
        payload: ZBytes,
        len: usize,
        priority: Priority,
        call: Option<Asked>,
        timeout: Duration,
    ) -> Result<(), Error> {
        let blocking = call.is_none() || len >= BULK_INLINE;
        let (session, lease) = self.ask_through();
        let key = self.query_key.clone();
        let queries = self.queries.clone();
        let inner = Arc::downgrade(self);
        let send = move || {
            let get = session
                .get(&key)
                .payload(payload)
                .priority(priority)
                .congestion_control(CongestionControl::Block)
                .express(true)
                .consolidation(ConsolidationMode::None)
                .timeout(timeout);
            match call {
                Some(Asked {
                    request_id,
                    attempt,
                }) => {
                    let ends = Ends {
                        inner,
                        request_id,
                        attempt,
                        _lease: lease,
                    };
                    get.callback(move |reply| deliver(&ends.inner, Some(request_id), &reply))
                        .cancellation_token(queries)
                        .wait()
                }
                None => get
                    .callback(move |reply| {
                        let _lease = &lease;
                        deliver(&inner, None, &reply);
                    })
                    .wait(),
            }
        };
        match off_thread(blocking, send).await {
            Some(Ok(())) => Ok(()),
            Some(Err(err)) => Err(SessionError::from(err).into()),
            None => Err(Error::Closed),
        }
    }

    async fn control(self: &Arc<Self>, message: Vec<u8>) {
        let len = message.len();
        if let Err(err) = self
            .ask(
                ZBytes::from(message),
                len,
                CONTROL_PRIORITY,
                None,
                self.idle,
            )
            .await
        {
            debug!(%err, "a pair control message not sent");
        }
    }

    fn wants(&self, request_id: u64) -> bool {
        self.lock().requests.contains_key(&request_id)
    }

    fn give_up(self: &Arc<Self>, request_id: u64, error: Error) {
        let now = self.clock.now_ns();
        let (request, cancel) = {
            let mut state = self.lock();
            let request = state.requests.remove(&request_id);
            let cancel = state.core.cancel(request_id, now).ok();
            state.core.forget(request_id);
            (request, cancel)
        };
        if let Some(request) = request {
            request.sink.fail(error);
        }
        if let Some(cancel) = cancel {
            let _ = self.controls.send(cancel.message);
        }
    }

    fn admit(self: &Arc<Self>, event: Event, opened: Option<InboundReply>) {
        match (event, opened) {
            (Event::Reply { call }, Some(inbound)) => self.take(call, inbound),
            (Event::Reply { .. }, None) => {}
            (
                Event::Ended {
                    request_id,
                    attempt,
                },
                _,
            ) => self.ended(request_id, attempt),
        }
    }

    fn take(self: &Arc<Self>, call: Option<u64>, inbound: InboundReply) {
        let now = self.clock.now_ns();
        let mut state = self.lock();
        let taken = state.core.take(inbound, now);
        if taken.is_ok() {
            state.replied_ns = now;
        }
        let answer = match taken {
            Ok(Incoming::Reply {
                request_id,
                last,
                result,
                ..
            }) => {
                let answer = result.map(Arrived::Whole);
                let answer = answer.map_err(|refusal| Error::refused(request_id, refusal));
                Ok((request_id, last, answer))
            }
            Ok(Incoming::Joined {
                request_id,
                last,
                answer,
                ..
            }) => Ok((request_id, last, Ok(Arrived::InParts(answer)))),
            Ok(_) => return,
            Err(err) => Err(err),
        };
        match answer {
            Ok((request_id, last, answer)) => {
                let request = if last {
                    state.requests.remove(&request_id)
                } else {
                    None
                };
                if let Some(request) = request.as_ref().or(state.requests.get(&request_id)) {
                    request.sink.reply(answer, last);
                }
            }
            Err(ChannelError::Closed) => {}
            Err(ChannelError::Open(err)) => debug!(%err, "a pair reply did not open"),
            Err(err) => {
                drop(state);
                if let Some(request_id) = call {
                    self.give_up(request_id, Error::Channel(err));
                }
            }
        }
    }

    fn ended(self: &Arc<Self>, request_id: u64, attempt: u32) {
        let state = self.lock();
        let Some(request) = state.requests.get(&request_id) else {
            return;
        };
        if request.attempt != attempt {
            return;
        }
        let open = state.core.is_open();
        drop(state);
        if !open {
            self.give_up(request_id, Error::Closed);
        } else if attempt > self.retries {
            self.give_up(
                request_id,
                Error::Gone {
                    request_id,
                    attempts: attempt,
                },
            );
        } else {
            self.runtime.spawn(retry(self.clone(), request_id, attempt));
        }
    }

    /// From a quarter of the idle timeout on, a keep-alive waits for its acknowledgement.
    fn watched_from(&self) -> Option<u64> {
        if self
            .probe
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_none()
        {
            return None;
        }
        let state = self.lock();
        let quarter = (self.idle / 4).min(SILENCE);
        let quarter = u64::try_from(quarter.as_nanos()).unwrap_or(u64::MAX);
        state
            .core
            .is_open()
            .then(|| state.replied_ns.saturating_add(quarter))
    }

    fn watch_link(&self) {
        let (seen, silent) = {
            let mut probe = self.probe.lock().unwrap_or_else(PoisonError::into_inner);
            let Some(link) = probe.as_mut() else { return };
            let seen = link.sample(std::time::Instant::now());
            let silent = link.cut_if_silent(SILENCE);
            if silent.is_some() {
                *probe = None;
            }
            (seen, silent)
        };
        if let Some(lasted) = silent {
            warn!(key = %self.key, ?lasted, "a server sent nothing, not even a keep-alive: its link is cut");
        }
        if let Some(at) = seen {
            let at = self.clock.ns_at(at);
            self.lock().core.peer_active(at, self.hold_ns);
        }
    }

    fn tick(&self) {
        let now = self.clock.now_ns();
        let mut sends = Vec::new();
        let mut silent = false;
        {
            let mut state = self.lock();
            let poll = match state.core.poll(now) {
                Ok(poll) => poll,
                Err(err) => {
                    debug!(%err, "pair keep-alive not sealed");
                    return;
                }
            };
            if poll.silent {
                for (request_id, request) in state.requests.drain() {
                    request.sink.fail(Error::Silent {
                        request_id,
                        idle: self.idle,
                    });
                }
                silent = true;
                sends.extend(poll.close.map(|out| out.message));
            }
            for expired in poll.expired {
                if let Some(request) = state.requests.remove(&expired.request_id) {
                    request.sink.fail(Error::Channel(ChannelError::TimedOut {
                        request_id: expired.request_id,
                        after: request.within.unwrap_or_default(),
                    }));
                }
                sends.extend(expired.cancel.map(|out| out.message));
            }
            sends.extend(poll.keep_alive.map(|out| out.message));
        }
        if silent {
            self.release();
        }
        for message in sends {
            let _ = self.controls.send(message);
        }
    }

    async fn request(
        self: &Arc<Self>,
        operation: Operation,
        within: Option<Duration>,
    ) -> Result<Replies, Error> {
        // The deadline runs from the call, so time queued behind another request's send counts.
        let started_ns = self.clock.now_ns();
        let deadline = within.map(|within| tokio::time::Instant::now() + within);
        let order = match (deadline, within) {
            (Some(at), Some(after)) => tokio::time::timeout_at(at, self.calls.lock())
                .await
                .map_err(|_| {
                    Error::Channel(ChannelError::TimedOut {
                        request_id: 0,
                        after,
                    })
                })?,
            _ => self.calls.lock().await,
        };
        let rx = self.lock().mailboxes.pop().unwrap_or_else(Mailbox::empty);
        let tx = Sink(rx.clone());
        let mut sooner = false;
        let prepared = {
            let now = self.clock.now_ns();
            let mut state = self.lock();
            let prepared = state
                .core
                .prepare_request(operation, now)
                .map_err(|err| match err {
                    ChannelError::Closed => Error::Closed,
                    other => Error::Channel(other),
                })?;
            let request_id = prepared.request_id;
            let len = prepared.counted_len();
            if len > self.max_len {
                state.core.forget(request_id);
                return Err(Error::TooLarge {
                    len,
                    limit: self.max_len,
                });
            }
            if let Some(within) = within {
                let at =
                    started_ns.saturating_add(u64::try_from(within.as_nanos()).unwrap_or(u64::MAX));
                state.core.set_deadline(request_id, at)?;
                sooner = at < state.due_ns;
            }
            state.requests.insert(
                request_id,
                Request {
                    sink: tx,
                    attempt: 1,
                    within,
                    deadline,
                },
            );
            prepared
        };
        if sooner {
            self.wake.notify_one();
        }
        let request_id = prepared.request_id;
        let mut unsent = Unsent {
            inner: self,
            request_id,
            sending: false,
            done: false,
        };
        let len = prepared.message.sealed_len();
        let payload = seal(prepared.message).await?;
        unsent.sending = true;
        let asked = Asked {
            request_id,
            attempt: 1,
        };
        if let Err(err) = self
            .ask(
                payload,
                len,
                CALL_PRIORITY,
                Some(asked),
                query_timeout(deadline),
            )
            .await
        {
            unsent.sending = false;
            return Err(err);
        }
        unsent.done = true;
        drop(order);
        Ok(Replies {
            request_id,
            answers: rx,
            inner: Arc::downgrade(self),
            runtime: self.runtime.clone(),
            joining: None,
            ended: false,
        })
    }

    fn cancel(&self, request_id: u64) -> Result<(), Error> {
        let (message, request) = {
            let now = self.clock.now_ns();
            let mut state = self.lock();
            let out = state.core.cancel(request_id, now)?;
            (out.message, state.requests.remove(&request_id))
        };
        if let Some(request) = request {
            request.sink.fail(Error::Cancelled(request_id));
        }
        let _ = self.controls.send(message);
        Ok(())
    }

    fn recycle(&self, mailbox: &Arc<Mailbox>) {
        if Arc::strong_count(mailbox) != 1 {
            return;
        }
        {
            let mut answers = mailbox.state.lock().unwrap_or_else(PoisonError::into_inner);
            answers.0.clear();
            answers.1 = false;
        }
        let mut state = self.lock();
        if state.mailboxes.len() < MAILBOXES {
            state.mailboxes.push(mailbox.clone());
        }
    }

    fn closing(&self) -> Option<Vec<u8>> {
        let now = self.clock.now_ns();
        let mut state = self.lock();
        for (_, request) in state.requests.drain() {
            request.sink.fail(Error::Closed);
        }
        self.release();
        state.core.close(now).ok().map(|out| out.message)
    }

    fn ask_close(&self, message: Vec<u8>) -> Option<FifoChannelHandler<Reply>> {
        self.transport
            .control()
            .get(&self.key)
            .payload(ZBytes::from(message))
            .priority(CONTROL_PRIORITY)
            .express(true)
            .consolidation(ConsolidationMode::None)
            .timeout(CLOSE_WAIT)
            .wait()
            .ok()
    }
}

/// Past the deadline, which ends the call first.
fn query_timeout(deadline: Option<tokio::time::Instant>) -> Duration {
    deadline.map_or(QUERY_TIMEOUT, |at| {
        at.saturating_duration_since(tokio::time::Instant::now()) + CLOSE_WAIT
    })
}

/// A request whose future was dropped before Zenoh had its query.
struct Unsent<'a> {
    inner: &'a Arc<Inner>,
    request_id: u64,
    sending: bool,
    done: bool,
}

impl Drop for Unsent<'_> {
    fn drop(&mut self) {
        if self.done {
            return;
        }
        if self.sending {
            self.inner
                .give_up(self.request_id, Error::Cancelled(self.request_id));
            return;
        }
        let mut state = self.inner.lock();
        state.core.forget(self.request_id);
        state.requests.remove(&self.request_id);
    }
}

/// Outside the core's lock, which every reply and deadline needs.
async fn seal(message: Outgoing) -> Result<ZBytes, Error> {
    match bulk(message.sealed_len(), move || message.seal_segments()).await {
        Some(Ok(segments)) => Ok(segmented_payload(segments)),
        Some(Err(err)) => Err(Error::Channel(ChannelError::Seal(err))),
        None => Err(Error::Closed),
    }
}

/// Under the same id, so the server never runs it twice.
async fn retry(inner: Arc<Inner>, request_id: u64, attempt: u32) {
    tokio::time::sleep(RETRY_BACKOFF * 2_u32.pow(attempt - 1)).await;
    let order = inner.calls.lock().await;
    let prepared = {
        let now = inner.clock.now_ns();
        let mut state = inner.lock();
        let Some(request) = state.requests.get_mut(&request_id) else {
            return;
        };
        if request.attempt != attempt {
            return;
        }
        request.attempt += 1;
        let asked = Asked {
            request_id,
            attempt: attempt + 1,
        };
        let deadline = request.deadline;
        state
            .core
            .prepare_retry(request_id, now)
            .map(|message| (message, asked, deadline))
    };
    let (message, asked, deadline) = match prepared {
        Ok(prepared) => prepared,
        Err(ChannelError::UnknownRequest(_)) => return,
        Err(err) => {
            inner.give_up(request_id, Error::Channel(err));
            return;
        }
    };
    let len = message.sealed_len();
    let payload = match seal(message).await {
        Ok(payload) => payload,
        Err(err) => {
            inner.give_up(request_id, err);
            return;
        }
    };
    debug!(request_id, attempt = attempt + 1, "pair request sent again");
    if let Err(err) = inner
        .ask(
            payload,
            len,
            CALL_PRIORITY,
            Some(asked),
            query_timeout(deadline),
        )
        .await
    {
        inner.give_up(request_id, err);
    }
    drop(order);
}

async fn keep(inner: Weak<Inner>) {
    loop {
        let Some((at, wake)) = inner.upgrade().and_then(|inner| {
            let due_ns = {
                let mut state = inner.lock();
                state.due_ns = state.core.next_deadline()?;
                state.due_ns
            };
            let mut at = inner.clock.instant(due_ns);
            if let Some(from) = inner.watched_from() {
                let from = inner.clock.instant(from);
                let now = tokio::time::Instant::now();
                at = at.min(if from <= now { now + LINK_SAMPLE } else { from });
            }
            Some((at, inner.wake.clone()))
        }) else {
            return;
        };
        tokio::select! {
            () = tokio::time::sleep_until(at) => {}
            () = wake.notified() => continue,
        }
        let Some(inner) = inner.upgrade() else {
            return;
        };
        if inner
            .watched_from()
            .is_some_and(|from| from <= inner.clock.now_ns())
        {
            inner.watch_link();
        }
        inner.tick();
    }
}

/// A full control queue waits here, not in the task that keeps the deadlines.
async fn send_controls(inner: Weak<Inner>, mut messages: mpsc::UnboundedReceiver<Vec<u8>>) {
    while let Some(message) = messages.recv().await {
        let Some(inner) = inner.upgrade() else {
            return;
        };
        inner.control(message).await;
    }
}

/// Dropping it closes the connection in the background.
pub struct Connection {
    inner: Arc<Inner>,
    accept: ChannelAccept,
    suite: Suite,
    keeper: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for Connection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Connection")
            .field("key", &self.inner.key)
            .field("generation", &self.accept.generation)
            .finish_non_exhaustive()
    }
}

fn client_name(options: &DialOptions) -> Result<ParticipantId, Error> {
    if let Some(name) = &options.name {
        return Ok(name.clone());
    }
    let mut bytes = [0_u8; 4];
    crate::crypto::Rng::fill_bytes(&mut OsRng, &mut bytes)
        .map_err(|err| SessionError::Config(err.to_string()))?;
    let suffix: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    Ok(ParticipantId::new(format!("driver-{suffix}")).map_err(SessionError::from)?)
}

/// Anyone can send a refusal, which is clear, so it never displaces the server's msg 2.
async fn handshake_reply(replies: FifoChannelHandler<Reply>) -> Option<Vec<u8>> {
    let mut best: Option<(u8, Vec<u8>)> = None;
    while let Ok(reply) = replies.recv_async().await {
        let Ok(sample) = reply.result() else {
            continue;
        };
        let bytes = sample.payload().to_bytes().into_owned();
        match super::core::handshake_reply_rank(&bytes) {
            Some(0) => return Some(bytes),
            Some(rank) if best.as_ref().is_none_or(|(held, _)| rank < *held) => {
                best = Some((rank, bytes));
            }
            _ => {}
        }
    }
    best.map(|(_, bytes)| bytes)
}

enum Hello {
    Welcomed(Option<ZenohId>),
    Unanswered,
    Redial(CtlError),
}

async fn hello(
    session: &zenoh::Session,
    core: &mut ChannelClient,
    clock: &Clock,
    deadline: tokio::time::Instant,
) -> Result<Hello, Error> {
    let hello = core.hello(clock.now_ns())?;
    let querier = session
        .declare_querier(core.request_key())
        .await
        .map_err(SessionError::from)?;
    let replies = session
        .get(core.request_key())
        .payload(ZBytes::from(hello.message))
        .priority(CONTROL_PRIORITY)
        .express(true)
        .consolidation(ConsolidationMode::None)
        .source_info(SourceInfo::new(querier.id(), 0))
        .timeout(deadline.saturating_duration_since(tokio::time::Instant::now()))
        .await
        .map_err(SessionError::from)?;
    drop(querier);
    while let Ok(reply) = replies.recv_async().await {
        let Ok(sample) = reply.result() else {
            continue;
        };
        let payload = sample.payload();
        match core.open(payload.to_bytes().into_owned(), clock.now_ns()) {
            Ok(Incoming::Welcome { .. }) => {
                return Ok(Hello::Welcomed(reply.replier_id().map(|id| id.zid())));
            }
            Err(ChannelError::Refused(refusal)) if refusal.status == CtlStatus::Busy => {
                return Err(Error::Busy(refusal));
            }
            Err(ChannelError::Open(_)) => {
                if let Some(hint) = read_retry_hint(&payload.to_bytes()) {
                    return Ok(Hello::Redial(hint));
                }
            }
            Ok(_) => {}
            Err(err) => return Err(err.into()),
        }
    }
    Ok(Hello::Unanswered)
}

pub(super) fn check_dial_policy(options: &DialOptions) -> Result<bool, Error> {
    let suites = super::allowed_suites(options.suites.as_ref())?;
    let allow = options.post_quantum_integrity || super::pq_integrity_from_env()?;
    super::check_suite_policy(&suites, options.min_security, allow)?;
    Ok(allow)
}

/// Random, so clients dropped together spread out.
fn redial_pause(redials: u32) -> Duration {
    let mut byte = [0_u8; 1];
    let drawn = crate::crypto::Rng::fill_bytes(&mut OsRng, &mut byte).map_or(0, |()| byte[0]);
    Duration::from_millis(20 + u64::from(drawn) * 80 / 255) * redials.clamp(1, 4)
}

async fn session_host_at(
    session: &zenoh::Session,
    address: &ChannelAddress,
    within: Duration,
) -> bool {
    if within.is_zero() {
        return false;
    }
    let key = SessionKeys::new(&address.tenant, address.session).host_liveliness();
    let Ok(replies) = session
        .liveliness()
        .get(key)
        .timeout(within.min(Duration::from_millis(500)))
        .await
    else {
        return false;
    };
    let mut any = false;
    while let Ok(reply) = replies.recv_async().await {
        any |= reply.result().is_ok();
    }
    any
}

impl Connection {
    pub async fn open(
        transport: Transport,
        owned: bool,
        address: ChannelAddress,
        credential: &Credential,
        dialled: &str,
        deadline: tokio::time::Instant,
        options: DialOptions,
    ) -> Result<Self, Error> {
        let dialled = &crate::address::redact_text(dialled);
        let clock = Clock::new();
        let session = transport.control().clone();
        let mut config = ClientConfig::new(address.clone(), client_name(&options)?);
        config.min_security = options.min_security;
        add_features(&mut config.supports, &options.supports);
        config.requires.clone_from(&options.requires);
        config.build.clone_from(&options.build);
        config.suites = super::allowed_suites(options.suites.as_ref())?;
        config.post_quantum_integrity = check_dial_policy(&options)?;
        let budget = options.budget.clone().unwrap_or_default();
        config.suite = budget.suite().or(options.suite);
        let handshake_key = address.handshake_key();
        let waited = options.timeout;
        let no_server = || Error::NoServer {
            what: dialled.to_string(),
            waited,
        };
        let left = || deadline.saturating_duration_since(tokio::time::Instant::now());
        let (core, server) = loop {
            if left().is_zero() {
                return Err(no_server());
            }
            let (handshake, request) = ClientHandshake::start(
                &mut OsRng,
                credential.device(),
                credential.host_static(),
                config.clone(),
            )?;
            let reply = loop {
                let ask = left();
                if ask.is_zero() {
                    return Err(no_server());
                }
                let replies = session
                    .get(&handshake_key)
                    .payload(ZBytes::from(request.clone()))
                    .priority(CONTROL_PRIORITY)
                    .express(true)
                    .consolidation(ConsolidationMode::None)
                    .target(QueryTarget::All)
                    .timeout(ask.min(HANDSHAKE_ASK))
                    .await
                    .map_err(SessionError::from)?;
                if let Some(reply) = handshake_reply(replies).await {
                    break reply;
                }
                tokio::time::sleep(left().min(Duration::from_millis(50))).await;
            };
            let redial_suite = handshake.redial_suite(&reply);
            let mut core = match handshake.finish(&reply, clock.now_ns()) {
                Ok(core) => core,
                Err(ChannelError::Refused(refusal))
                    if redial_suite.is_some_and(|next| budget.redial_suite(next)) =>
                {
                    debug!(%refusal, suite = ?redial_suite, "pair server refused the suite; dialling once with another of this client's");
                    config.suite = redial_suite;
                    continue;
                }
                Err(ChannelError::Refused(refusal))
                    if refusal.status == CtlStatus::Unauthenticated
                        && session_host_at(&session, &address, left()).await =>
                {
                    return Err(Error::NotChannel(format!(
                        "{dialled} is a robot session's host, not a pair server: it refused the \
                         pair handshake ({refusal}). Dial the address a pair server printed, or \
                         join the session as a participant"
                    )));
                }
                Err(err) => return Err(err.into()),
            };
            if left().is_zero() {
                return Err(no_server());
            }
            let why = match hello(&session, &mut core, &clock, deadline).await? {
                Hello::Welcomed(server) => break (core, server),
                Hello::Unanswered => "pair hello unanswered; dialling again".to_string(),
                Hello::Redial(hint) => {
                    format!("pair server dropped the handshake ({hint}); dialling again")
                }
            };
            if left().is_zero() || !budget.spend() {
                return Err(no_server());
            }
            let redials = budget.spent();
            debug!(redials, "{why}");
            tokio::time::sleep(left().min(redial_pause(redials))).await;
        };
        let accept = core.accept().clone();
        let limits = core.limits();
        let suite = core.suite();
        info!(
            server = %address.server,
            generation = accept.generation,
            suite = suite.name(),
            protection = accept.security.map_or("unset", super::protection_name),
            "pair connection opened"
        );
        let probe = server.and_then(|server| transport.link_probe(server));
        let runtime = tokio::runtime::Handle::current();
        let (controls, messages) = mpsc::unbounded_channel();
        let query_key =
            KeyExpr::try_from(core.request_key().to_string()).map_err(SessionError::from)?;
        let inner = Arc::new(Inner {
            key: core.request_key().to_string(),
            query_key,
            state: Mutex::new(State {
                core,
                requests: HashMap::new(),
                mailboxes: Vec::new(),
                replied_ns: clock.now_ns(),
                due_ns: 0,
            }),
            calls: tokio::sync::Mutex::new(()),
            order: Sequencer::new(runtime.clone()),
            runtime,
            controls,
            queries: Queries::default(),
            asking: Mutex::new(Asking::new(&transport)),
            wake: Arc::new(Notify::new()),
            probe: Mutex::new(probe),
            transport,
            owned,
            clock,
            idle: Duration::from_millis(u64::from(limits.idle_timeout_ms)),
            hold_ns: super::limits::hold_ns(limits.max_message_bytes),
            max_len: limits.max_message_bytes as usize,
            retries: options.retries,
        });
        tokio::spawn(send_controls(Arc::downgrade(&inner), messages));
        let keeper = tokio::spawn(keep(Arc::downgrade(&inner)));
        Ok(Self {
            inner,
            accept,
            suite,
            keeper: Some(keeper),
        })
    }

    pub fn accept(&self) -> &ChannelAccept {
        &self.accept
    }

    pub fn limits(&self) -> ChannelLimits {
        self.inner.lock().core.limits()
    }

    pub fn generation(&self) -> u32 {
        self.accept.generation
    }

    pub fn security(&self) -> Option<Security> {
        self.accept.security
    }

    pub fn suite(&self) -> Suite {
        self.suite
    }

    pub fn is_open(&self) -> bool {
        self.inner.lock().core.is_open()
    }

    /// Working notices show that the server lives, not that its handler gets on: bound a call
    /// that may hang with [`request_within`](Self::request_within).
    pub async fn request(&self, operation: Operation) -> Result<Replies, Error> {
        self.inner.request(operation, None).await
    }

    /// The deadline covers the wait behind another request's send. One that passes there was
    /// never sent and has request id 0.
    pub async fn request_within(
        &self,
        operation: Operation,
        within: Duration,
    ) -> Result<Replies, Error> {
        self.inner.request(operation, Some(within)).await
    }

    pub async fn call(&self, operation: Operation) -> Result<Answer, Error> {
        last(self.request(operation).await?).await
    }

    pub async fn call_within(
        &self,
        operation: Operation,
        within: Duration,
    ) -> Result<Answer, Error> {
        last(self.request_within(operation, within).await?).await
    }

    pub async fn cancel(&self, request_id: u64) -> Result<(), Error> {
        self.inner.cancel(request_id)
    }

    pub async fn close(mut self) {
        if let Some(keeper) = self.keeper.take() {
            keeper.abort();
        }
        if let Some(message) = self.inner.closing()
            && let Some(replies) = self.inner.ask_close(message)
        {
            let _ = tokio::time::timeout(CLOSE_WAIT, async {
                while replies.recv_async().await.is_ok() {}
            })
            .await;
        }
        if self.inner.owned {
            let _ = self.inner.transport.close().await;
        }
    }
}

async fn last(mut replies: Replies) -> Result<Answer, Error> {
    let mut last = Err(Error::Closed);
    while let Some(answer) = replies.next().await {
        last = Ok(answer?);
    }
    last
}

impl Drop for Connection {
    fn drop(&mut self) {
        if let Some(keeper) = self.keeper.take() {
            keeper.abort();
        }
        let Some(message) = self.inner.closing() else {
            return;
        };
        let inner = self.inner.clone();
        close_apart(move || {
            if let Some(replies) = inner.ask_close(message) {
                while replies.recv().is_ok() {}
            }
        });
    }
}

/// Dropping it before the last answer cancels the request.
#[derive(Debug)]
pub struct Replies {
    request_id: u64,
    answers: Arc<Mailbox>,
    inner: Weak<Inner>,
    runtime: tokio::runtime::Handle,
    /// Kept here, so a caller that stops waiting for it finds it again.
    joining: Option<(JoinHandle<Result<Answer, WireError>>, bool)>,
    ended: bool,
}

impl Replies {
    pub fn request_id(&self) -> u64 {
        self.request_id
    }

    pub async fn next(&mut self) -> Option<Result<Answer, Error>> {
        self.next_reply().await.map(|(answer, _)| answer)
    }

    pub async fn next_reply(&mut self) -> Option<(Result<Answer, Error>, bool)> {
        loop {
            if let Some((joining, last)) = &mut self.joining {
                let (joined, last) = (joining.await, *last);
                self.joining = None;
                let answer = match joined {
                    Ok(answer) => answer.map_err(|err| Error::Channel(err.into())),
                    Err(_) => Err(Error::Closed),
                };
                return Some((answer, last));
            }
            {
                let mut state = self
                    .answers
                    .state
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                match state.0.pop_front() {
                    Some((Ok(Arrived::Whole(answer)), last)) => return Some((Ok(answer), last)),
                    Some((Err(err), last)) => return Some((Err(err), last)),
                    Some((Ok(Arrived::InParts(parts)), last)) => {
                        let joining = self.runtime.spawn_blocking(move || parts.answer());
                        self.joining = Some((joining, last));
                        continue;
                    }
                    None => {}
                }
                if state.1 {
                    self.ended = true;
                    return None;
                }
            }
            self.answers.ready.notified().await;
        }
    }
}

impl Drop for Replies {
    fn drop(&mut self) {
        let Some(inner) = self.inner.upgrade() else {
            return;
        };
        if self.ended || !inner.wants(self.request_id) {
            inner.recycle(&self.answers);
            return;
        }
        let _ = inner.cancel(self.request_id);
    }
}

impl std::fmt::Debug for Inner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Inner")
            .field("key", &self.key)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests;
