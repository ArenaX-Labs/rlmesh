//! The client's network end: one link, the handshake and hello, then requests and their
//! answers, the keep-alive timer, retries, cancel and close.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::Duration;

use tokio::sync::mpsc;
use tracing::debug;
use zenoh::bytes::ZBytes;
use zenoh::handlers::FifoChannelHandler;
use zenoh::qos::{CongestionControl, Priority};
use zenoh::query::{ConsolidationMode, Reply};
use zenoh::sample::SourceInfo;

use super::core::{
    Address as ChannelAddress, ChannelClient, ChannelError, ClientConfig, ClientHandshake,
    Incoming, Outgoing,
};
use super::{CALL_PRIORITY, CONTROL_PRIORITY, Clock, Error, QUERY_TIMEOUT, bulk};
use crate::auth::Credential;
use crate::crypto::sealed::OVERHEAD;
use crate::crypto::{Security, StaticKeypair};
use crate::error::SessionError;
use crate::host::OsRng;
use crate::transport::{Transport, segmented_payload};
use crate::wire::keys::SessionKeys;
use crate::wire::{Answer, ChannelAccept, ChannelLimits, CtlStatus, Operation, ParticipantId};

/// How long one handshake query waits before it is asked again.
const HANDSHAKE_ASK: Duration = Duration::from_secs(2);
/// How long a best-effort close waits for its acknowledgement.
const CLOSE_WAIT: Duration = Duration::from_secs(1);
/// The wait before the first retry of a request whose replies ended early; doubled after.
const RETRY_BACKOFF: Duration = Duration::from_millis(50);

/// How [`connect`](super::connect) dials.
#[derive(Clone, Debug)]
pub struct DialOptions {
    /// The client's name, bound by the handshake (`None`: `driver-` and a random suffix).
    pub name: Option<ParticipantId>,
    /// How long to wait for the server to answer the handshake and the hello.
    pub timeout: Duration,
    /// The lowest payload level it accepts.
    pub min_security: Security,
    /// Features it implements.
    pub supports: Vec<String>,
    /// Features the server must implement.
    pub requires: Vec<String>,
    /// Its build, for the server's logs.
    pub build: String,
    /// A static key of its own (a paired device's) instead of the address's `local` one.
    pub identity: Option<StaticKeypair>,
    /// Ride a server this process runs on its own Zenoh session (no link) rather than dialling
    /// it over TCP.
    pub ride: bool,
    /// How often a request whose replies end without its last is sent again.
    pub retries: u32,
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
        }
    }
}

type Sink = mpsc::UnboundedSender<Result<Answer, Error>>;

struct State {
    core: ChannelClient,
    requests: HashMap<u64, Sink>,
}

struct Inner {
    state: Mutex<State>,
    /// Held from a call's id being drawn until Zenoh has its query, so calls reach the wire
    /// in request-id order.
    calls: tokio::sync::Mutex<()>,
    transport: Transport,
    owned: bool,
    key: String,
    clock: Clock,
    idle: Duration,
    max_len: usize,
    retries: u32,
}

impl Inner {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn session(&self) -> &zenoh::Session {
        self.transport.control()
    }

    async fn ask(
        &self,
        payload: ZBytes,
        priority: Priority,
    ) -> Result<FifoChannelHandler<Reply>, Error> {
        Ok(self
            .session()
            .get(&self.key)
            .payload(payload)
            .priority(priority)
            .congestion_control(CongestionControl::Block)
            .express(true)
            .consolidation(ConsolidationMode::None)
            .timeout(QUERY_TIMEOUT)
            .await
            .map_err(SessionError::from)?)
    }

    fn fail(&self, request_id: u64, error: Error) {
        let mut state = self.lock();
        state.core.forget(request_id);
        if let Some(sink) = state.requests.remove(&request_id) {
            let _ = sink.send(Err(error));
        }
    }

    fn wants(&self, request_id: u64) -> bool {
        self.lock().requests.contains_key(&request_id)
    }

    /// Opens one reply of request `request_id`: whether it was the request's last. The pass
    /// over its body runs between two short holds of the lock.
    async fn take(&self, request_id: u64, msg: Vec<u8>) -> bool {
        let len = msg.len();
        let inbound = self.lock().core.inbound(msg);
        let inbound = bulk(len, move || inbound.open()).await;
        let now = self.clock.now_ns();
        let mut state = self.lock();
        match state.core.take(inbound, now) {
            Ok(Incoming::Reply {
                request_id: id,
                last,
                result,
                ..
            }) => {
                let answer = result.map_err(|refusal| Error::refused(id, refusal));
                if let Some(sink) = state.requests.get(&id) {
                    let _ = sink.send(answer);
                }
                if last {
                    state.requests.remove(&id);
                }
                last && id == request_id
            }
            Ok(Incoming::Stray { request_id: id }) => id == request_id,
            Ok(
                Incoming::Working { .. }
                | Incoming::Duplicate { .. }
                | Incoming::Ack { .. }
                | Incoming::Welcome { .. },
            ) => false,
            Err(ChannelError::Open(err)) => {
                debug!(%err, "a pair reply did not open");
                false
            }
            Err(err) => {
                state.core.forget(request_id);
                if let Some(sink) = state.requests.remove(&request_id) {
                    let _ = sink.send(Err(Error::Channel(err)));
                }
                true
            }
        }
    }

    /// Opens a keep-alive's, a cancel's or a close's replies.
    async fn acknowledged(&self, replies: FifoChannelHandler<Reply>) {
        while let Ok(reply) = replies.recv_async().await {
            if let Ok(sample) = reply.result() {
                let now = self.clock.now_ns();
                let _ = self
                    .lock()
                    .core
                    .open(sample.payload().to_bytes().into_owned(), now);
            }
        }
    }

    async fn control(self: &Arc<Self>, message: Vec<u8>) {
        match self.ask(ZBytes::from(message), CONTROL_PRIORITY).await {
            Ok(replies) => {
                let inner = self.clone();
                tokio::spawn(async move { inner.acknowledged(replies).await });
            }
            Err(err) => debug!(%err, "a pair control message not sent"),
        }
    }
}

/// Seals a call outside the core's lock.
async fn seal(message: Outgoing) -> Result<ZBytes, Error> {
    let sealed = bulk(message.sealed_len(), move || message.seal_segments()).await;
    sealed
        .map(segmented_payload)
        .map_err(|err| Error::Channel(ChannelError::Seal(err)))
}

/// Follows request `request_id` until its last answer: retries it under the same id when its
/// replies end early, and fails it once they have ended early every time.
async fn follow(inner: Arc<Inner>, request_id: u64, mut replies: FifoChannelHandler<Reply>) {
    let mut attempts = 1;
    loop {
        while let Ok(reply) = replies.recv_async().await {
            if let Ok(sample) = reply.result()
                && inner
                    .take(request_id, sample.payload().to_bytes().into_owned())
                    .await
            {
                return;
            }
        }
        if !inner.wants(request_id) {
            return;
        }
        if !inner.lock().core.is_open() {
            inner.fail(request_id, Error::Closed);
            return;
        }
        if attempts > inner.retries {
            inner.fail(
                request_id,
                Error::Gone {
                    request_id,
                    attempts,
                },
            );
            return;
        }
        tokio::time::sleep(RETRY_BACKOFF * 2_u32.pow(attempts - 1)).await;
        let order = inner.calls.lock().await;
        let message = {
            let now = inner.clock.now_ns();
            inner.lock().core.prepare_retry(request_id, now)
        };
        let message = match message {
            Ok(message) => message,
            Err(ChannelError::UnknownRequest(_)) => return,
            Err(err) => {
                inner.fail(request_id, Error::Channel(err));
                return;
            }
        };
        let payload = match seal(message).await {
            Ok(payload) => payload,
            Err(err) => {
                inner.fail(request_id, err);
                return;
            }
        };
        attempts += 1;
        debug!(request_id, attempts, "pair request sent again");
        replies = match inner.ask(payload, CALL_PRIORITY).await {
            Ok(replies) => replies,
            Err(err) => {
                inner.fail(request_id, err);
                return;
            }
        };
        drop(order);
    }
}

/// Sends the keep-alive when it is due and fails the requests that timed out.
async fn keep(inner: Weak<Inner>) {
    loop {
        let Some(deadline) = inner.upgrade().and_then(|inner| {
            let at = inner.lock().core.next_deadline()?;
            Some(inner.clock.instant(at))
        }) else {
            return;
        };
        tokio::time::sleep_until(deadline).await;
        let Some(inner) = inner.upgrade() else {
            return;
        };
        let now = inner.clock.now_ns();
        let poll = {
            let mut state = inner.lock();
            let poll = state.core.poll(now);
            if let Ok(poll) = &poll {
                for request_id in &poll.timed_out {
                    state.core.forget(*request_id);
                    if let Some(sink) = state.requests.remove(request_id) {
                        let _ = sink.send(Err(Error::Silent {
                            request_id: *request_id,
                            idle: inner.idle,
                        }));
                    }
                }
            }
            poll
        };
        match poll {
            Ok(poll) => {
                if let Some(keep_alive) = poll.keep_alive {
                    inner.control(keep_alive.message).await;
                }
            }
            Err(err) => debug!(%err, "pair keep-alive not sealed"),
        }
    }
}

/// A client's connection to a pair server. Dropping it closes the connection, best effort,
/// in the background.
pub struct Connection {
    inner: Arc<Inner>,
    accept: ChannelAccept,
    keeper: Option<tokio::task::JoinHandle<()>>,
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

async fn first_reply(replies: FifoChannelHandler<Reply>) -> Option<Vec<u8>> {
    while let Ok(reply) = replies.recv_async().await {
        if let Ok(sample) = reply.result() {
            return Some(sample.payload().to_bytes().into_owned());
        }
    }
    None
}

async fn session_host_at(session: &zenoh::Session, address: &ChannelAddress) -> bool {
    let key = SessionKeys::new(&address.tenant, address.session).host_liveliness();
    let Ok(replies) = session
        .liveliness()
        .get(key)
        .timeout(Duration::from_millis(500))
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
    /// Joins the pair server at `address` over `transport` (closed with the connection when
    /// `owned`) with `credential`, by `deadline`: the handshake on `hs`, then the hello.
    ///
    /// # Errors
    /// As [`connect`](super::connect).
    pub async fn open(
        transport: Transport,
        owned: bool,
        address: ChannelAddress,
        credential: &Credential,
        dialled: &str,
        deadline: tokio::time::Instant,
        options: DialOptions,
    ) -> Result<Self, Error> {
        let clock = Clock::new();
        let session = transport.control().clone();
        let mut config = ClientConfig::new(address.clone(), client_name(&options)?);
        config.min_security = options.min_security;
        config.supports.clone_from(&options.supports);
        config.requires.clone_from(&options.requires);
        config.build.clone_from(&options.build);
        let (handshake, request) = ClientHandshake::start(
            &mut OsRng,
            credential.device(),
            credential.host_static(),
            config,
        )?;
        let handshake_key = address.handshake_key();
        let waited = options.timeout;
        let no_server = || Error::NoServer {
            what: dialled.to_string(),
            waited,
        };
        let reply = loop {
            let left = deadline.saturating_duration_since(tokio::time::Instant::now());
            if left.is_zero() {
                return Err(no_server());
            }
            let replies = session
                .get(&handshake_key)
                .payload(ZBytes::from(request.clone()))
                .priority(CONTROL_PRIORITY)
                .express(true)
                .consolidation(ConsolidationMode::None)
                .timeout(left.min(HANDSHAKE_ASK))
                .await
                .map_err(SessionError::from)?;
            if let Some(reply) = first_reply(replies).await {
                break reply;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        };
        let mut core = match handshake.finish(&reply, clock.now_ns()) {
            Ok(core) => core,
            Err(ChannelError::Refused(refusal))
                if refusal.status == CtlStatus::Unauthenticated
                    && session_host_at(&session, &address).await =>
            {
                return Err(Error::NotChannel(format!(
                    "{dialled} is a robot session's host, not a pair server: it refused the pair \
                     handshake ({refusal}). Dial the address a pair server printed, or join the \
                     session as a participant"
                )));
            }
            Err(err) => return Err(err.into()),
        };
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
        let mut welcomed = false;
        while let Ok(reply) = replies.recv_async().await {
            let Ok(sample) = reply.result() else {
                continue;
            };
            match core.open(sample.payload().to_bytes().into_owned(), clock.now_ns()) {
                Ok(Incoming::Welcome { .. }) => {
                    welcomed = true;
                    break;
                }
                Err(ChannelError::Refused(refusal)) if refusal.status == CtlStatus::Busy => {
                    return Err(Error::Busy(refusal));
                }
                Err(ChannelError::Open(_)) | Ok(_) => {}
                Err(err) => return Err(err.into()),
            }
        }
        if !welcomed {
            return Err(no_server());
        }
        let accept = core.accept().clone();
        let limits = core.limits();
        let inner = Arc::new(Inner {
            key: core.request_key().to_string(),
            state: Mutex::new(State {
                core,
                requests: HashMap::new(),
            }),
            calls: tokio::sync::Mutex::new(()),
            transport,
            owned,
            clock,
            idle: Duration::from_millis(u64::from(limits.idle_timeout_ms)),
            max_len: limits.max_message_bytes as usize + OVERHEAD,
            retries: options.retries,
        });
        let keeper = tokio::spawn(keep(Arc::downgrade(&inner)));
        Ok(Self {
            inner,
            accept,
            keeper: Some(keeper),
        })
    }

    /// The server's accept.
    pub fn accept(&self) -> &ChannelAccept {
        &self.accept
    }

    /// The connection's limits.
    pub fn limits(&self) -> ChannelLimits {
        self.inner.lock().core.limits()
    }

    /// The connection's generation.
    pub fn generation(&self) -> u32 {
        self.accept.generation
    }

    /// The payload level the server offered.
    pub fn security(&self) -> Option<Security> {
        self.accept.security
    }

    /// Whether the server welcomed the connection and it is not closed.
    pub fn is_open(&self) -> bool {
        self.inner.lock().core.is_open()
    }

    /// Sends `operation`: its answers, the last one ending them.
    ///
    /// # Errors
    /// [`Error::Channel`] for an operation the server's kind does not run or a closed
    /// connection, [`Error::TooLarge`] for one over the server's size limit.
    pub async fn request(&self, operation: Operation) -> Result<Replies, Error> {
        let inner = &self.inner;
        let order = inner.calls.lock().await;
        let (tx, rx) = mpsc::unbounded_channel();
        let prepared = {
            let now = inner.clock.now_ns();
            let mut state = inner.lock();
            let prepared = state
                .core
                .prepare_request(operation, now)
                .map_err(|err| match err {
                    ChannelError::Closed => Error::Closed,
                    other => Error::Channel(other),
                })?;
            let len = prepared.message.sealed_len();
            if len > inner.max_len {
                state.core.forget(prepared.request_id);
                return Err(Error::TooLarge {
                    len,
                    limit: inner.max_len,
                });
            }
            state.requests.insert(prepared.request_id, tx);
            prepared
        };
        let request_id = prepared.request_id;
        let payload = match seal(prepared.message).await {
            Ok(payload) => payload,
            Err(err) => {
                inner.fail(request_id, Error::Closed);
                return Err(err);
            }
        };
        let replies = match inner.ask(payload, CALL_PRIORITY).await {
            Ok(replies) => replies,
            Err(err) => {
                inner.fail(request_id, Error::Closed);
                return Err(err);
            }
        };
        drop(order);
        tokio::spawn(follow(inner.clone(), request_id, replies));
        Ok(Replies {
            request_id,
            answers: rx,
            inner: Arc::downgrade(inner),
            ended: false,
        })
    }

    /// Sends `operation` and waits for its last answer.
    ///
    /// # Errors
    /// As [`request`](Self::request), and the request's own failure.
    pub async fn call(&self, operation: Operation) -> Result<Answer, Error> {
        let mut replies = self.request(operation).await?;
        let mut last = Err(Error::Closed);
        while let Some(answer) = replies.next().await {
            last = Ok(answer?);
        }
        last
    }

    /// Cancels request `request_id`: the server stops running it, and its [`Replies`] end
    /// with [`Error::Cancelled`].
    ///
    /// # Errors
    /// [`Error::Channel`] when it is not in flight or the connection is not open.
    pub async fn cancel(&self, request_id: u64) -> Result<(), Error> {
        self.inner.cancel(request_id).await
    }

    /// Closes the connection: the server frees it at once. Requests in flight end with
    /// [`Error::Closed`].
    pub async fn close(mut self) {
        if let Some(keeper) = self.keeper.take() {
            keeper.abort();
        }
        let message = self.inner.closing();
        if let Some(message) = message
            && let Ok(replies) = self
                .inner
                .ask(ZBytes::from(message), CONTROL_PRIORITY)
                .await
        {
            let _ = tokio::time::timeout(CLOSE_WAIT, self.inner.acknowledged(replies)).await;
        }
        if self.inner.owned {
            let _ = self.inner.transport.close().await;
        }
    }
}

impl Inner {
    async fn cancel(self: &Arc<Self>, request_id: u64) -> Result<(), Error> {
        let message = {
            let now = self.clock.now_ns();
            let mut state = self.lock();
            let out = state.core.cancel(request_id, now)?;
            if let Some(sink) = state.requests.remove(&request_id) {
                let _ = sink.send(Err(Error::Cancelled(request_id)));
            }
            out.message
        };
        self.control(message).await;
        Ok(())
    }

    /// The close to send, best effort, after failing every request in flight.
    fn closing(&self) -> Option<Vec<u8>> {
        let now = self.clock.now_ns();
        let mut state = self.lock();
        for (_, sink) in state.requests.drain() {
            let _ = sink.send(Err(Error::Closed));
        }
        state.core.close(now).ok().map(|out| out.message)
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        if let Some(keeper) = self.keeper.take() {
            keeper.abort();
        }
        let Some(message) = self.inner.closing() else {
            return;
        };
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            let inner = self.inner.clone();
            runtime.spawn(async move {
                if let Ok(replies) = inner.ask(ZBytes::from(message), CONTROL_PRIORITY).await {
                    let _ = tokio::time::timeout(CLOSE_WAIT, inner.acknowledged(replies)).await;
                }
            });
        }
    }
}

/// A request's answers, in order, ending after its last. Dropping it before the last cancels
/// the request, best effort.
#[derive(Debug)]
pub struct Replies {
    request_id: u64,
    answers: mpsc::UnboundedReceiver<Result<Answer, Error>>,
    inner: Weak<Inner>,
    ended: bool,
}

impl Replies {
    /// The request's id.
    pub fn request_id(&self) -> u64 {
        self.request_id
    }

    /// The next answer, or `None` after the last one (or the request's failure).
    pub async fn next(&mut self) -> Option<Result<Answer, Error>> {
        let next = self.answers.recv().await;
        if next.is_none() {
            self.ended = true;
        }
        next
    }
}

impl Drop for Replies {
    fn drop(&mut self) {
        if self.ended {
            return;
        }
        let Some(inner) = self.inner.upgrade() else {
            return;
        };
        if !inner.wants(self.request_id) {
            return;
        }
        let request_id = self.request_id;
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            runtime.spawn(async move {
                let _ = inner.cancel(request_id).await;
            });
        } else {
            inner.fail(request_id, Error::Cancelled(request_id));
        }
    }
}

impl std::fmt::Debug for Inner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Inner")
            .field("key", &self.key)
            .finish_non_exhaustive()
    }
}
