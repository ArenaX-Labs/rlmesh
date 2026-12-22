//! A served model on the pair channel: its server ([`ModelBinding`]), a driver's connection to
//! it ([`ModelConnection`]) and the link its requests go over ([`ModelLink`]).
//!
//! A model server is a pair server of kind model with the shared policy: each driver dials it
//! over one link, runs one handshake and sends sealed requests, pairwise with its own keys.

use rlmesh_session::wire::version::{pair_client_features, pair_server_features};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, PoisonError, Weak};
use std::time::Duration;

use futures::future::BoxFuture;
use rlmesh_session::SessionError;
use rlmesh_session::address::Address;
use rlmesh_session::channel::{
    self, Answers, Call, Connection, DialOptions, ListenOptions, Serving,
};
use rlmesh_session::wire::timing::ns;
use rlmesh_session::wire::{
    Answer, CtlError, CtlStatus, EndpointTiming, ModelReply, ModelRequest, Operation,
    ParticipantId, ServerKind,
};
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;
use tracing::info;

use super::ModelService;
use crate::lockstep::error::GymError;
use crate::lockstep::stop;
use crate::model::handler::ModelHandler;

/// How long a model query waits when the request sets no deadline.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(600);

/// How long a driver redials a model that is at its limit of drivers or ended the dial.
const BUSY_GRACE: Duration = Duration::from_secs(1);
const REDIAL_EVERY: Duration = Duration::from_millis(20);

type Answering =
    Arc<dyn Fn(ModelRequest) -> BoxFuture<'static, (ModelReply, EndpointTiming)> + Send + Sync>;

#[derive(Clone)]
enum Phase {
    Binding,
    Serving(Answering),
    Stopped,
}

/// What a model server's transport has seen, for tests.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModelServerCounts {
    /// Model requests its handler ran.
    pub requests: u64,
}

struct PairModel {
    ready: watch::Receiver<Phase>,
    order: tokio::sync::RwLock<()>,
    requests: AtomicU64,
    /// Each resolved route and the connection that resolved it: the route is released once
    /// that connection ends.
    routes: std::sync::Mutex<HashMap<String, u32>>,
    resolved: tokio::sync::Notify,
    abandoned: watch::Sender<u64>,
}

/// How often a model server with routes looks for routes whose connection ended.
const ROUTE_SWEEP: Duration = Duration::from_secs(1);

impl PairModel {
    fn routes(&self) -> std::sync::MutexGuard<'_, HashMap<String, u32>> {
        self.routes.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Releases the routes of connections that ended, for as long as `serving` serves.
    async fn sweep(&self, serving: Weak<Serving>, answering: Answering) {
        loop {
            if self.routes().is_empty() {
                self.resolved.notified().await;
                continue;
            }
            tokio::time::sleep(ROUTE_SWEEP).await;
            let Some(live) = serving.upgrade().map(|serving| serving.live()) else {
                return;
            };
            let ended: Vec<String> = self
                .routes()
                .iter()
                .filter(|(_, generation)| !live.contains(generation))
                .map(|(route, _)| route.clone())
                .collect();
            for route in ended {
                self.routes().remove(&route);
                let _ = answering(ModelRequest::Release { route }).await;
            }
        }
    }

    async fn until_ready(&self) -> Option<Answering> {
        let mut ready = self.ready.clone();
        let phase = ready
            .wait_for(|phase| !matches!(phase, Phase::Binding))
            .await
            .ok()?
            .clone();
        match phase {
            Phase::Serving(answering) => Some(answering),
            Phase::Binding | Phase::Stopped => None,
        }
    }
}

struct PairHandler(Arc<PairModel>);

impl channel::Handler for PairHandler {
    async fn handle(&self, call: Call, answers: Answers) {
        let arrived = std::time::Instant::now();
        let model = &self.0;
        let answering = tokio::select! {
            ready = model.until_ready() => ready,
            () = answers.cancelled() => return,
        };
        let Some(answering) = answering else {
            answers.finish(Err(CtlError::new(
                CtlStatus::NotReady,
                "the model stopped serving",
            )));
            return;
        };
        let request = match call.operation {
            Operation::Model(request) => request,
            Operation::Env(_) | Operation::EnvDescribe => {
                answers.finish(Err(CtlError::new(
                    CtlStatus::Unsupported,
                    "a model server does not run env requests",
                )));
                return;
            }
        };
        // The answer goes out under the guard, so a stopping server that took the write lock has
        // every answer of its last calls.
        let _order = model.order.read().await;
        model.requests.fetch_add(1, Ordering::Relaxed);
        let route = match &request {
            ModelRequest::Resolve(resolve) => Some(resolve.route.clone()),
            ModelRequest::Release { route } => {
                model.routes().remove(route);
                None
            }
            _ => None,
        };
        let mut answered = std::pin::pin!(answering(request));
        let (reply, mut timing) = tokio::select! {
            done = &mut answered => done,
            () = answers.cancelled() => {
                model.abandoned.send_modify(|n| *n += 1);
                answered.await
            }
        };
        if let (Some(route), ModelReply::Resolved(_)) = (route, &reply) {
            if answers.is_cancelled() {
                // Its driver gave up on the resolve, so nothing will ever release the route.
                let _ = answering(ModelRequest::Release { route }).await;
                return;
            }
            model.routes().insert(route, call.generation);
            model.resolved.notify_one();
        }
        timing.total_ns = ns(arrived.elapsed());
        answers.finish(Ok(Answer::Model(Box::new(reply), Some(timing))));
    }

    fn concurrent(&self) -> bool {
        true
    }
}

/// A served model's pair server, listening from [`bind`](Self::bind) on; it answers once
/// [`serve`](Self::serve) gives it its service.
pub struct ModelBinding {
    serving: Arc<Serving>,
    model: Arc<PairModel>,
    ready: watch::Sender<Phase>,
    name: ParticipantId,
    invite: String,
    requested: String,
}

impl std::fmt::Display for ModelBinding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&rlmesh_session::address::redact(&self.invite))
    }
}

fn config(why: impl std::fmt::Display) -> GymError {
    GymError::Config(why.to_string())
}

impl ModelBinding {
    /// Listens at the participant address `address` (the model's name is its last part) as a
    /// pair server of kind model, which many drivers reach at once.
    ///
    /// # Errors
    /// [`GymError::Config`] for an address that does not parse, names another machine or a
    /// key, or cannot be listened at.
    pub async fn bind(address: &str) -> Result<Self, GymError> {
        Self::bind_with(address, &crate::ServeOptions::default()).await
    }

    /// [`bind`](Self::bind), protecting its drivers' connections as `serve` says: its
    /// `protection` (`None`: as `RLMESH_PAIR_PROTECTION` names, else integrity on a loopback
    /// address and encrypted on any other) and its `suites` (`None`: as `RLMESH_PAIR_SUITES`
    /// names, else classical only).
    ///
    /// # Errors
    /// As [`bind`](Self::bind), and [`GymError::Config`] for a `RLMESH_PAIR_PROTECTION` or
    /// `RLMESH_PAIR_SUITES` that names no level or an unknown suite, or post-quantum suites only
    /// with integrity-only payloads.
    pub async fn bind_with(address: &str, serve: &crate::ServeOptions) -> Result<Self, GymError> {
        Self::bind_limited(address, serve, None).await
    }

    /// [`bind_with`](Self::bind_with), stating `limits` to its drivers (`None`: the defaults).
    pub(crate) async fn bind_limited(
        address: &str,
        serve: &crate::ServeOptions,
        limits: Option<rlmesh_session::wire::ChannelLimits>,
    ) -> Result<Self, GymError> {
        let (protection, suites, post_quantum_integrity) = (
            serve.protection,
            serve.suites.clone(),
            serve.post_quantum_integrity,
        );
        let parsed = Address::participant(address).map_err(config)?;
        let name =
            ParticipantId::new(parsed.participant.clone().unwrap_or_default()).map_err(config)?;
        let (ready, rx) = watch::channel(Phase::Binding);
        let model = Arc::new(PairModel {
            ready: rx,
            order: tokio::sync::RwLock::new(()),
            requests: AtomicU64::new(0),
            routes: std::sync::Mutex::default(),
            resolved: tokio::sync::Notify::new(),
            abandoned: watch::Sender::new(0),
        });
        let (owned, handler) = (address.to_owned(), PairHandler(Arc::clone(&model)));
        let listening = async move {
            let options = ListenOptions {
                supports: pair_server_features(ServerKind::Model),
                security: protection.map(crate::Protection::security),
                suites,
                post_quantum_integrity,
                limits,
                ..ListenOptions::default()
            };
            channel::listen(&owned, ServerKind::Model, handler, options).await
        };
        // Zenoh opens its listener only on a multi-thread runtime, which a caller's may not be.
        let serving = crate::lockstep::session::off_caller(listening)
            .await?
            .map_err(|err| serve_error(err, &name))?;
        let invite = serving
            .invite()
            .ok_or_else(|| GymError::Closed("the model server has no address".into()))?;
        Ok(Self {
            serving: Arc::new(serving),
            model,
            ready,
            name,
            invite,
            requested: address.to_owned(),
        })
    }

    /// The full address drivers reach the model at: an invite, key included.
    pub fn address(&self) -> String {
        self.invite.clone()
    }

    /// What its server has seen, for tests.
    #[doc(hidden)]
    pub fn probe(&self) -> ModelServerProbe {
        ModelServerProbe {
            serving: Arc::downgrade(&self.serving),
            model: Arc::clone(&self.model),
        }
    }

    /// Answers `service` until `shutdown` fires, then stops within `timeout`: it stops
    /// announcing at once, refuses new requests, closes the service (whose requests already
    /// running finish in the background), waits for the answers already given to leave and
    /// stops listening.
    ///
    /// # Errors
    /// [`GymError::Timeout`] when the service's requests did not end by the deadline,
    /// [`GymError::Closed`] when the server stopped answering on its own, and
    /// [`GymError::Config`] when the service's close fails.
    pub async fn serve<H: ModelHandler + 'static>(
        self,
        service: Arc<ModelService<H>>,
        timeout: Duration,
        shutdown: CancellationToken,
    ) -> Result<(), GymError> {
        let Self {
            serving,
            model,
            ready,
            name,
            invite,
            requested,
        } = self;
        service.serving_as(name.as_str(), &invite, Some(&serving.config().suites));
        let answering: Answering = {
            let service = Arc::clone(&service);
            Arc::new(move |request| {
                let service = Arc::clone(&service);
                Box::pin(async move { service.answer(request).await })
            })
        };
        ready.send_replace(Phase::Serving(Arc::clone(&answering)));
        let sweeping = {
            let (model, serving) = (Arc::clone(&model), Arc::downgrade(&serving));
            tokio::spawn(async move { model.sweep(serving, answering).await })
        };
        info!(
            model = %name,
            key = serving.request_key(),
            edition = %service.workflow_edition,
            "model serving on the pair channel"
        );
        let announced =
            crate::binding::Announce::from_env(&requested).ready("model", name.as_str(), &invite);
        let ended = stop::until_stopped(&shutdown, serving.failed()).await;
        sweeping.abort();
        let deadline = tokio::time::Instant::now() + timeout;
        drop(announced);
        ready.send_replace(Phase::Stopped);
        let closed = service
            .close(deadline.saturating_duration_since(tokio::time::Instant::now()))
            .await;
        let drained = stop::drain_order(&model.order, serving.flush(deadline), deadline).await;
        match Arc::try_unwrap(serving) {
            Ok(serving) => stop::by(deadline + CLOSE_GRACE, serving.close()).await,
            Err(serving) => drop(serving),
        }
        if let stop::Ended::Failed(why) = ended {
            return Err(GymError::Closed(why));
        }
        match closed {
            Err(crate::Error::Timeout(..)) => Err(GymError::Timeout(timeout)),
            Err(err) => Err(GymError::Config(err.to_string())),
            Ok(()) if !drained => Err(GymError::Timeout(timeout)),
            Ok(()) => Ok(()),
        }
    }
}

/// How long past its deadline a stopping server waits for its transport to close.
const CLOSE_GRACE: Duration = Duration::from_secs(1);

/// What a model's pair server has seen, for tests.
#[doc(hidden)]
#[derive(Clone)]
pub struct ModelServerProbe {
    serving: Weak<Serving>,
    model: Arc<PairModel>,
}

impl ModelServerProbe {
    /// What its transport received and sent, while it serves.
    pub fn stats(&self) -> Option<channel::ServingStats> {
        self.serving.upgrade().map(|serving| serving.stats())
    }

    /// Its live connections' generations, while it serves.
    pub fn live(&self) -> Vec<u32> {
        self.serving
            .upgrade()
            .map(|serving| serving.live())
            .unwrap_or_default()
    }

    /// The port it listens on.
    pub fn port(&self) -> Option<u16> {
        self.serving
            .upgrade()
            .and_then(|serving| serving.address().map(|address| address.base.port()))
    }

    /// Waits until `count` requests were cancelled while they ran.
    pub async fn until_abandoned(&self, count: u64) {
        let mut abandoned = self.model.abandoned.subscribe();
        let _ = abandoned.wait_for(|n| *n >= count).await;
    }

    /// The routes it holds, each with the connection that resolved it.
    pub fn routes(&self) -> Vec<(String, u32)> {
        let mut routes: Vec<_> = self
            .model
            .routes()
            .iter()
            .map(|(route, generation)| (route.clone(), *generation))
            .collect();
        routes.sort();
        routes
    }

    /// What its handler ran.
    pub fn counts(&self) -> ModelServerCounts {
        ModelServerCounts {
            requests: self.model.requests.load(Ordering::Relaxed),
        }
    }
}

fn gone(model: &ParticipantId) -> GymError {
    GymError::Closed(format!(
        "the served model '{model}' went away before it answered: its server exited or ended \
         this connection (it was idle past its timeout, or the link to it was lost)"
    ))
}

/// A pair channel failure of a model call, as the driver reports it.
fn call_error(err: channel::Error, model: &ParticipantId) -> GymError {
    use channel::Error;
    use channel::core::ChannelError;
    match err {
        Error::Gone { .. } | Error::Closed | Error::Cancelled(_) => gone(model),
        Error::Refused { refusal, .. } if refusal.status == CtlStatus::NotReady => gone(model),
        Error::Session(err) => GymError::Closed(format!(
            "the served model '{model}' cannot be reached on this connection any more: {err}"
        )),
        Error::Channel(ChannelError::Gap { .. }) => GymError::Closed(format!(
            "part of an answer of the served model '{model}' was lost on its way"
        )),
        Error::Silent { idle, .. } => GymError::Closed(format!(
            "the served model '{model}' went silent: nothing from its server for {idle:?}, so its \
             machine or the link to it is down"
        )),
        Error::Overloaded { refusal, .. } => {
            GymError::Session(SessionError::Rejected(CtlError::new(
                CtlStatus::GroupBusy,
                format!(
                    "the served model '{model}' holds as many of this driver's requests as it \
                     runs at once: {}",
                    refusal.message
                ),
            )))
        }
        Error::TooLarge { len, limit } => GymError::Value(format!(
            "a request to the served model '{model}' is {len} bytes, over its server's limit of \
             {limit}"
        )),
        Error::Refused { refusal, .. } => GymError::Refused(format!(
            "the served model '{model}' refused the request: {}",
            refusal.message
        )),
        other => connect_error(other, model, None),
    }
}

/// A pair channel failure of a dial to a model.
fn connect_error(err: channel::Error, model: &ParticipantId, waited: Option<Duration>) -> GymError {
    use channel::Error;
    use channel::core::ChannelError;
    match err {
        Error::Session(err) => GymError::Session(err),
        Error::Busy(refusal) => GymError::Session(SessionError::Rejected(CtlError::new(
            CtlStatus::GroupBusy,
            format!(
                "the served model '{model}' serves as many drivers as it takes: {}",
                refusal.message
            ),
        ))),
        Error::NoServer { what, waited } => GymError::Session(SessionError::Timeout(
            waited,
            format!(
                "model {model} to answer at {}",
                what.split('#').next().unwrap_or(&what)
            ),
        )),
        Error::Channel(ChannelError::Refused(refusal)) => GymError::Config(format!(
            "the model server refused a dial for model '{model}': {}",
            refusal.message
        )),
        Error::Channel(ChannelError::Incompatible(why)) | Error::NotChannel(why) => {
            GymError::Config(why)
        }
        Error::Channel(ChannelError::WrongServer(_)) => GymError::Refused(format!(
            "the served model '{model}' refused the request: a model on the pair channel joins \
             no session and runs no env request"
        )),
        Error::Channel(ChannelError::Closed | ChannelError::NotOpen) => gone(model),
        Error::Channel(ChannelError::TimedOut { after, .. }) => GymError::Timeout(after),
        Error::Channel(other) => GymError::Session(SessionError::Key(other.to_string())),
        Error::Silent { idle, .. } => GymError::Timeout(waited.unwrap_or(idle)),
        other => call_error(other, model),
    }
}

fn serve_error(err: channel::Error, model: &ParticipantId) -> GymError {
    match err {
        channel::Error::Session(SessionError::Config(why)) => GymError::Config(why),
        other => connect_error(other, model, None),
    }
}

/// The driver side's way to a served model: sealed requests on its pair connection.
#[derive(Clone)]
pub struct ModelLink {
    connection: Arc<Connection>,
    model: ParticipantId,
    lost: Arc<AtomicBool>,
    id: u64,
}

impl ModelLink {
    /// Whether the model's server stated `feature` in its accept.
    pub fn supports(&self, feature: &str) -> bool {
        self.connection
            .accept()
            .supports
            .iter()
            .any(|stated| stated == feature)
    }

    /// Sends one request and waits for its reply and what the model measured answering it, up
    /// to `timeout` ([`DEFAULT_TIMEOUT`] when `None`) from this call, queueing behind other
    /// requests included. Past it the request is cancelled on the server and this fails with
    /// [`GymError::Timeout`].
    ///
    /// # Errors
    /// [`GymError::Timeout`] past the deadline, [`GymError::Closed`] when the model went away
    /// or went silent, and a refusal when its server refused the request.
    pub async fn call(
        &self,
        request: ModelRequest,
        timeout: Option<Duration>,
    ) -> Result<(ModelReply, Option<EndpointTiming>), GymError> {
        let timeout = timeout.unwrap_or(DEFAULT_TIMEOUT);
        if self.lost.load(Ordering::Acquire) {
            return Err(gone(&self.model));
        }
        // The channel starts its deadline once the request is sealed; this one covers the wait
        // for the send before that.
        let called = tokio::time::timeout(
            timeout,
            self.connection
                .call_within(Operation::Model(request), timeout),
        )
        .await
        .map_err(|_| GymError::Timeout(timeout))?;
        match called.map_err(|err| call_error(err, &self.model))? {
            Answer::Model(reply, timing) => Ok((*reply, timing)),
            other => Err(GymError::Malformed(format!(
                "{other:?} answers a model request"
            ))),
        }
    }

    /// Whether the connection is still open, as far as this driver knows: not closed, and no
    /// holder found it gone.
    pub fn is_open(&self) -> bool {
        !self.lost.load(Ordering::Acquire) && self.connection.is_open()
    }

    /// Marks the connection gone for every holder, so none sends on it again.
    pub(crate) fn invalidate(&self) {
        self.lost.store(true, Ordering::Release);
    }

    /// This connection's identity in this process: a redial gets another.
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// The most bytes one request may take on this connection, as its server stated.
    pub(crate) fn max_message_bytes(&self) -> u32 {
        self.connection.limits().max_message_bytes
    }
}

/// A driver's connection to a served model.
pub struct ModelConnection {
    /// The link to the model.
    pub link: ModelLink,
}

/// How long one dial waits for the handshake and the hello before it dials again: a server
/// that dropped this dial's pending handshake never answers its hello.
const DIAL_ATTEMPT: Duration = Duration::from_secs(3);

/// Whether the system's `err` is on the way to the server, where a route may still come up. What
/// this process itself lacks is told in words of our own, without the system's error code.
fn may_pass(err: &channel::Error) -> bool {
    matches!(err, channel::Error::Session(SessionError::Io(why)) if why.raw_os_error().is_some())
}

static CONNECTIONS: AtomicU64 = AtomicU64::new(1);

impl ModelConnection {
    /// Dials the model at the participant address `address` as `id`, waiting up to `timeout`
    /// for it to start listening and to welcome the dial. A driver in the model's process uses
    /// its server's transport, with no link of its own, unless
    /// [`IN_PROCESS_WIRE_VAR`](crate::lockstep::pair::IN_PROCESS_WIRE_VAR) is set.
    ///
    /// # Errors
    /// [`GymError::Session`] when no model answers in time or the address or its key is
    /// refused, and [`GymError::Config`] when a robot session's host answers there.
    pub async fn connect(address: &str, id: &str, timeout: Duration) -> Result<Self, GymError> {
        let policy = PairPolicy::resolve(None, false)?;
        let deadline = tokio::time::Instant::now() + timeout;
        Self::connect_by(address, id, deadline, timeout, &policy).await
    }

    async fn connect_by(
        address: &str,
        id: &str,
        deadline: tokio::time::Instant,
        timeout: Duration,
        policy: &PairPolicy,
    ) -> Result<Self, GymError> {
        let parsed = Address::participant(address).map_err(config)?;
        let model =
            ParticipantId::new(parsed.participant.clone().unwrap_or_default()).map_err(config)?;
        let name = ParticipantId::new(id).map_err(config)?;
        MODEL_DIALS.fetch_add(1, Ordering::Relaxed);
        if parsed.key.is_none()
            && let Ok(session) = parsed.joining()
        {
            use crate::lockstep::pair::Keyed;
            match crate::lockstep::pair::keyed_by(&session, deadline).await {
                Keyed::Yes | Keyed::Missing => {}
                Keyed::Expired => {
                    return Err(GymError::Session(SessionError::Timeout(
                        timeout,
                        format!("model {model} to answer at {}", session.base),
                    )));
                }
            }
        }
        let busy_until = deadline.min(tokio::time::Instant::now() + BUSY_GRACE);
        let mut busy = None;
        let budget = channel::DialBudget::new();
        let connection = loop {
            let now = tokio::time::Instant::now();
            let until = match busy {
                Some(_) => busy_until,
                None => deadline.min(now + DIAL_ATTEMPT),
            };
            let attempt = until.saturating_duration_since(now);
            if attempt.is_zero()
                && let Some(refused) = busy.take()
            {
                return Err(refused);
            }
            let options = DialOptions {
                name: Some(name.clone()),
                timeout: attempt,
                ride: !crate::lockstep::pair::in_process_wire(),
                build: format!("rlmesh {}", env!("CARGO_PKG_VERSION")),
                supports: pair_client_features(),
                min_security: policy.min_security,
                suites: Some(policy.suites.clone()),
                post_quantum_integrity: policy.post_quantum_integrity,
                budget: Some(budget.clone()),
                ..DialOptions::default()
            };
            let dialled = channel::connect(address, ServerKind::Model, options).await;
            let now = tokio::time::Instant::now();
            match dialled {
                Ok(connection) => break connection,
                Err(channel::Error::NotChannel(why)) => {
                    return Err(GymError::Config(format!(
                        "no model server at {}: {why}",
                        rlmesh_session::address::redact(address)
                    )));
                }
                Err(err @ (channel::Error::Busy(_) | channel::Error::Gone { .. })) => {
                    let refused = connect_error(err, &model, Some(timeout));
                    if now + REDIAL_EVERY >= busy_until || !budget.spend() {
                        return Err(refused);
                    }
                    busy = Some(refused);
                    tokio::time::sleep(REDIAL_EVERY).await;
                }
                Err(channel::Error::NoServer { what, .. }) => {
                    if let Some(refused) = busy.take_if(|_| now >= busy_until) {
                        return Err(refused);
                    }
                    if now >= deadline || !budget.spend() {
                        let err = channel::Error::NoServer {
                            what,
                            waited: timeout,
                        };
                        return Err(connect_error(err, &model, None));
                    }
                }
                Err(err) if may_pass(&err) && now < deadline && budget.spend() => {}
                Err(err) => return Err(connect_error(err, &model, Some(timeout))),
            }
        };
        Ok(Self {
            link: ModelLink {
                connection: Arc::new(connection),
                model,
                lost: Arc::default(),
                id: CONNECTIONS.fetch_add(1, Ordering::Relaxed),
            },
        })
    }

    /// Closes the connection; the model frees it at once.
    pub async fn close(self) {
        self.link.invalidate();
        if let Ok(connection) = Arc::try_unwrap(self.link.connection) {
            connection.close().await;
        }
    }
}

/// A model dial's pair policy, resolved from its options and the environment: what a shared
/// connection was negotiated under, so a caller with another policy never shares it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PairPolicy {
    suites: rlmesh_session::crypto::Suites,
    min_security: rlmesh_session::crypto::Security,
    post_quantum_integrity: bool,
}

impl PairPolicy {
    /// `suites` (`None`: as `RLMESH_PAIR_SUITES` names, else classical), the least protection
    /// `RLMESH_PAIR_MIN_PROTECTION` names, and the post-quantum integrity override, checked.
    ///
    /// # Errors
    /// [`GymError`] naming the variable for an unknown suite or level, and for post-quantum
    /// suites only beside an integrity-only minimum without the override.
    pub(crate) fn resolve(
        suites: Option<&rlmesh_session::crypto::Suites>,
        post_quantum_integrity: bool,
    ) -> Result<Self, GymError> {
        let suites = channel::allowed_suites(suites)?;
        let min_security = crate::lockstep::pair::least(None)?;
        let post_quantum_integrity = post_quantum_integrity || channel::pq_integrity_from_env()?;
        channel::check_suite_policy(&suites, min_security, post_quantum_integrity)?;
        Ok(Self {
            suites,
            min_security,
            post_quantum_integrity,
        })
    }
}

/// What a shared connection is kept under: the server the address reaches (its host, session
/// and name, and its key's identity, not the key's text, so an ignored extension changes
/// nothing) and the policy the connection was negotiated under.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct SharedKey {
    server: String,
    key: Option<([u8; 32], [u8; 32])>,
    policy: PairPolicy,
}

impl SharedKey {
    fn of(address: &str, policy: &PairPolicy) -> Result<Self, GymError> {
        let parsed = Address::participant(address).map_err(config)?;
        Ok(Self {
            server: format!(
                "{}/{}/{}",
                parsed
                    .host
                    .as_ref()
                    .map(ToString::to_string)
                    .unwrap_or_default(),
                parsed.session_name(),
                parsed.participant.as_deref().unwrap_or_default(),
            ),
            key: parsed.key.as_ref().map(|key| key.identity()),
            policy: policy.clone(),
        })
    }
}

/// A shared dial's failure, and whether it was only its time limit running out.
#[derive(Clone)]
struct Failed {
    error: crate::Error,
    expired: bool,
}

type Dialled = Result<Arc<ModelConnection>, Failed>;

enum Cached {
    Open(Weak<ModelConnection>),
    Dialling(u64, watch::Receiver<Option<Dialled>>),
}

fn cache() -> std::sync::MutexGuard<'static, HashMap<SharedKey, Cached>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<HashMap<SharedKey, Cached>>> =
        std::sync::OnceLock::new();
    CACHE
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

static DIALS_STARTED: AtomicU64 = AtomicU64::new(1);

async fn dial_shared(
    address: String,
    key: SharedKey,
    timeout: Duration,
    dial: u64,
    done: watch::Sender<Option<Dialled>>,
) {
    let id = format!("driver-{}", crate::lockstep::session::uuid_suffix());
    let deadline = tokio::time::Instant::now() + timeout;
    let dialled = ModelConnection::connect_by(&address, &id, deadline, timeout, &key.policy)
        .await
        .map(Arc::new)
        .map_err(|err| Failed {
            expired: matches!(
                err,
                GymError::Timeout(_) | GymError::Session(SessionError::Timeout(..))
            ),
            error: super::link_error(err),
        });
    {
        let mut cache = cache();
        if matches!(cache.get(&key), Some(Cached::Dialling(at, _)) if *at == dial) {
            match &dialled {
                Ok(connection) => {
                    cache.insert(key, Cached::Open(Arc::downgrade(connection)));
                }
                Err(_) => {
                    cache.remove(&key);
                }
            }
        }
    }
    done.send_replace(Some(dialled));
}

/// This process's connection to the model at `address` under `policy`, shared by every driver
/// here that reaches the same server under the same policy: dialled once on the library's
/// runtime (concurrent callers wait on the one dial and share its outcome), and again once it
/// is lost. A caller with another policy gets a connection of its own. It closes when the last
/// holder drops it. The wait, queueing behind a dial another caller started included, ends
/// `timeout` from this call.
///
/// # Errors
/// As [`ModelConnection::connect`], and [`crate::Error::Timeout`] when this caller's own
/// `timeout` passes first, its own dial running out of it included. A dial another caller
/// started that fails, or runs out of that caller's limit while this one has time left, fails
/// this one with the dial's error.
pub(crate) async fn shared(
    address: &str,
    timeout: Duration,
    policy: &PairPolicy,
) -> Result<Arc<ModelConnection>, crate::Error> {
    let deadline = tokio::time::Instant::now() + timeout;
    rlmesh_session::transport::refuse_forked_child()
        .map_err(|err| crate::Error::Runtime(err.to_string()))?;
    let key = SharedKey::of(address, policy).map_err(super::link_error)?;
    let mut pending = {
        let mut cache = cache();
        match cache.get(&key) {
            Some(Cached::Open(open)) => match open.upgrade().filter(|c| c.link.is_open()) {
                Some(connection) => return Ok(connection),
                None => None,
            },
            Some(Cached::Dialling(_, pending)) => Some(pending.clone()),
            None => None,
        }
        .unwrap_or_else(|| {
            let dial = DIALS_STARTED.fetch_add(1, Ordering::Relaxed);
            let (done, pending) = watch::channel(None);
            cache.insert(key.clone(), Cached::Dialling(dial, pending.clone()));
            crate::drive::runtime().spawn(dial_shared(
                address.to_owned(),
                key.clone(),
                timeout,
                dial,
                done,
            ));
            pending
        })
    };
    let waiting = || {
        crate::Error::Timeout(
            timeout,
            Some(format!(
                "the served model at {} to answer",
                rlmesh_session::address::redact(address)
            )),
        )
    };
    match tokio::time::timeout_at(deadline, pending.wait_for(Option::is_some)).await {
        Ok(Ok(dialled)) => match dialled.clone() {
            Some(Ok(connection)) => Ok(connection),
            // A dial's deadline is taken after its dialler's, so its running out is past it too.
            Some(Err(failed)) if failed.expired && tokio::time::Instant::now() >= deadline => {
                Err(waiting())
            }
            Some(Err(failed)) => Err(failed.error),
            None => Err(waiting()),
        },
        Ok(Err(_)) => Err(crate::Error::Connection(
            "the dial to the served model stopped".into(),
        )),
        Err(_) => Err(waiting()),
    }
}

/// Marks `connection` gone for every holder and stops sharing it for `address` under
/// `policy`, once a call found it gone.
pub(crate) fn forget(address: &str, policy: &PairPolicy, connection: &Arc<ModelConnection>) {
    connection.link.invalidate();
    let Ok(key) = SharedKey::of(address, policy) else {
        return;
    };
    let mut cache = cache();
    if let Some(Cached::Open(open)) = cache.get(&key)
        && open.as_ptr() == Arc::as_ptr(connection)
    {
        cache.remove(&key);
    }
}

static MODEL_DIALS: AtomicU64 = AtomicU64::new(0);

/// How many model connections this process started dialling, for tests.
#[doc(hidden)]
pub fn model_dials() -> u64 {
    MODEL_DIALS.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests;
