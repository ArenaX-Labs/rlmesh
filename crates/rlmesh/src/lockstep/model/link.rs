//! A served model on the pair channel: its server ([`ModelBinding`]), a driver's connection to
//! it ([`ModelConnection`]) and the link its requests go over ([`ModelLink`]).
//!
//! A model server is a pair server of kind model with the shared policy: each driver dials it
//! over one link, runs one handshake and sends sealed requests, pairwise with its own keys.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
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
use crate::model::handler::ModelHandler;

/// How long a model query waits when the request sets no deadline.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(600);

/// How long a stopping server waits for the answers its last calls gave to leave.
const REPLY_GRACE: Duration = Duration::from_millis(50);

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
}

impl PairModel {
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

    /// Waits for the calls in flight to be answered, so a stop never drops an answer.
    async fn drain(&self) {
        if self.order.try_write().is_ok() {
            return;
        }
        drop(self.order.write().await);
        tokio::time::sleep(REPLY_GRACE).await;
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
            Operation::Model(ModelRequest::Join { .. } | ModelRequest::Leave { .. }) => {
                answers.finish(Err(CtlError::new(
                    CtlStatus::Unsupported,
                    "a model on the pair channel joins no session",
                )));
                return;
            }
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
        let (reply, mut timing) = answering(request).await;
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
        let parsed = Address::participant(address).map_err(config)?;
        let name =
            ParticipantId::new(parsed.participant.clone().unwrap_or_default()).map_err(config)?;
        let (ready, rx) = watch::channel(Phase::Binding);
        let model = Arc::new(PairModel {
            ready: rx,
            order: tokio::sync::RwLock::new(()),
            requests: AtomicU64::new(0),
        });
        let (owned, handler) = (address.to_owned(), PairHandler(Arc::clone(&model)));
        let listening = async move {
            channel::listen(&owned, ServerKind::Model, handler, ListenOptions::default()).await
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

    /// Answers `service` until `shutdown` fires, then refuses new requests, closes it waiting
    /// up to `timeout` for its accepted requests, and stops listening.
    ///
    /// # Errors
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
        service.serving_as(name.as_str(), invite.clone());
        let answering: Answering = {
            let service = Arc::clone(&service);
            Arc::new(move |request| {
                let service = Arc::clone(&service);
                Box::pin(async move { service.answer(request).await })
            })
        };
        ready.send_replace(Phase::Serving(answering));
        info!(
            model = %name,
            key = serving.request_key(),
            edition = %service.workflow_edition,
            "model serving on the pair channel"
        );
        let announced =
            crate::binding::Announce::from_env(&requested).ready("model", name.as_str(), &invite);
        shutdown.cancelled().await;
        ready.send_replace(Phase::Stopped);
        let closed = service.close(timeout).await;
        model.drain().await;
        match Arc::try_unwrap(serving) {
            Ok(serving) => serving.close().await,
            Err(serving) => drop(serving),
        }
        drop(announced);
        closed.map_err(|e| GymError::Config(e.to_string()))
    }
}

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
    match err {
        Error::Gone { .. } | Error::Closed | Error::Cancelled(_) => gone(model),
        Error::Refused { refusal, .. } if refusal.status == CtlStatus::NotReady => gone(model),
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
            "a request to the served model '{model}' is {len} bytes sealed, over its server's \
             limit of {limit}"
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
}

impl ModelLink {
    /// Sends one request and waits for its reply and what the model measured answering it, up
    /// to `timeout` ([`DEFAULT_TIMEOUT`] when `None`). Past it the request is cancelled on the
    /// server and this fails with [`GymError::Timeout`].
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
        let called = self
            .connection
            .call_within(Operation::Model(request), timeout)
            .await;
        match called.map_err(|err| call_error(err, &self.model))? {
            Answer::Model(reply, timing) => Ok((*reply, timing)),
            other => Err(GymError::Malformed(format!(
                "{other:?} answers a model request"
            ))),
        }
    }

    /// Whether the connection is still open, as far as this driver knows.
    pub fn is_open(&self) -> bool {
        self.connection.is_open()
    }
}

/// A driver's connection to a served model.
pub struct ModelConnection {
    /// The link to the model.
    pub link: ModelLink,
}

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
        let parsed = Address::participant(address).map_err(config)?;
        let model =
            ParticipantId::new(parsed.participant.clone().unwrap_or_default()).map_err(config)?;
        let name = ParticipantId::new(id).map_err(config)?;
        let deadline = tokio::time::Instant::now() + timeout;
        if parsed.key.is_none()
            && let Ok(session) = parsed.joining()
        {
            crate::lockstep::pair::keyed_by(&session, deadline).await;
        }
        let busy_until = tokio::time::Instant::now() + BUSY_GRACE.min(timeout);
        let connection = loop {
            let options = DialOptions {
                name: Some(name.clone()),
                timeout: deadline.saturating_duration_since(tokio::time::Instant::now()),
                ride: !crate::lockstep::pair::in_process_wire(),
                build: format!("rlmesh {}", env!("CARGO_PKG_VERSION")),
                ..DialOptions::default()
            };
            MODEL_DIALS.fetch_add(1, Ordering::Relaxed);
            match channel::connect(address, ServerKind::Model, options).await {
                Ok(connection) => break connection,
                Err(channel::Error::NotChannel(why)) => {
                    return Err(GymError::Config(format!(
                        "no model server at {}: {why}",
                        rlmesh_session::address::redact(address)
                    )));
                }
                Err(channel::Error::Busy(_) | channel::Error::Gone { .. })
                    if tokio::time::Instant::now() < busy_until =>
                {
                    tokio::time::sleep(REDIAL_EVERY).await;
                }
                Err(err) => return Err(connect_error(err, &model, Some(timeout))),
            }
        };
        Ok(Self {
            link: ModelLink {
                connection: Arc::new(connection),
                model,
            },
        })
    }

    /// Closes the connection; the model frees it at once.
    pub async fn close(self) {
        if let Ok(connection) = Arc::try_unwrap(self.link.connection) {
            connection.close().await;
        }
    }
}

type Dialled = Arc<tokio::sync::Mutex<Weak<ModelConnection>>>;

fn dialled() -> &'static std::sync::Mutex<HashMap<String, Dialled>> {
    static DIALLED: std::sync::OnceLock<std::sync::Mutex<HashMap<String, Dialled>>> =
        std::sync::OnceLock::new();
    DIALLED.get_or_init(Default::default)
}

fn slot(address: &str) -> Dialled {
    let mut dialled = dialled().lock().unwrap_or_else(PoisonError::into_inner);
    dialled.retain(|_, slot| {
        Arc::strong_count(slot) > 1 || slot.try_lock().is_ok_and(|held| held.strong_count() > 0)
    });
    Arc::clone(dialled.entry(address.to_owned()).or_default())
}

/// This process's connection to the model at `address`, shared by every driver here that uses
/// it: dialled once (concurrent callers wait on the one dial), and again once it is lost. It
/// closes when the last holder drops it.
///
/// # Errors
/// As [`ModelConnection::connect`].
pub(crate) async fn shared(
    address: &str,
    timeout: Duration,
) -> Result<Arc<ModelConnection>, GymError> {
    let slot = slot(address);
    let mut held = slot.lock().await;
    if let Some(connection) = held.upgrade().filter(|c| c.link.is_open()) {
        return Ok(connection);
    }
    let id = format!("driver-{}", crate::lockstep::session::uuid_suffix());
    let connection = Arc::new(ModelConnection::connect(address, &id, timeout).await?);
    *held = Arc::downgrade(&connection);
    Ok(connection)
}

/// Stops sharing `connection` for `address`, once a call found it gone.
pub(crate) async fn forget(address: &str, connection: &Arc<ModelConnection>) {
    let slot = slot(address);
    let mut held = slot.lock().await;
    if held
        .upgrade()
        .is_some_and(|shared| Arc::ptr_eq(&shared, connection))
    {
        *held = Weak::new();
    }
}

static MODEL_DIALS: AtomicU64 = AtomicU64::new(0);

/// How many model dials this process started, for tests.
#[doc(hidden)]
pub fn model_dials() -> u64 {
    MODEL_DIALS.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests;
