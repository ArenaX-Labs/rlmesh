//! A simulated env on the pair channel ([`rlmesh_session::channel`]): the env serves one
//! driver, which dials it over one link, runs one handshake and sends sealed requests. Nothing
//! runs in the background but the channel's keep-alive. A run's own env in one process is a
//! direct call, with no listener and no handshake.
//!
//! A driver tells a pair server from a robot session's host by dialling the pair first: a
//! session host refuses the pair handshake with [`channel::Error::NotChannel`], and the driver
//! then attaches to the session as before.

use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use rlmesh_session::SessionError;
use rlmesh_session::address::{Address, Placement};
use rlmesh_session::channel::{
    self, Answers, Call, Connection, DialOptions, ListenOptions, Serving,
};
use rlmesh_session::wire::version::{self, ENV_SPEC_VERSION};
use rlmesh_session::wire::{
    Answer, ChannelId, ClockMode, CtlError, CtlStatus, LockstepDescription, LockstepOp,
    LockstepReply, LockstepRequest, LockstepResponse, LockstepResult, Operation, PartLimits,
    ParticipantId, ServerKind,
};
use rlmesh_session::wire::{WireError, codec};
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;
use tracing::info;

use crate::lockstep::client::Keep;
use crate::lockstep::error::{GymError, failure_to_json};
use crate::lockstep::exchange::{
    DirectLink, LockstepHandler, LockstepLink, Request, TickOut, timed,
};
use crate::lockstep::map::GymMap;
use crate::lockstep::served::{GymEnv, Served};
use crate::lockstep::session::{GYM_HZ, LockstepBinding, ServeOptions, env_info, uuid_suffix};
use crate::lockstep::stop;

mod admit;

/// Set to `1` to serve a simulated env over the robot session rather than the pair channel, and
/// a run's in-process env through a session host: the path before the pair, kept so the two can
/// be compared while 0.2 is in pre-release.
#[doc(hidden)]
pub const ENV_OVER_SESSION_VAR: &str = "RLMESH_ENV_OVER_SESSION";

/// Set to `1` to serve a run's in-process env on the pair channel on loopback and dial it,
/// rather than calling it: tests keep the wire exercised in one process.
#[doc(hidden)]
pub const IN_PROCESS_WIRE_VAR: &str = "RLMESH_IN_PROCESS_WIRE";

fn flag(var: &str) -> bool {
    matches!(
        std::env::var(var).as_deref().map(str::trim),
        Ok("1" | "true" | "yes")
    )
}

/// Whether simulated envs are served over the robot session ([`ENV_OVER_SESSION_VAR`]).
#[doc(hidden)]
pub fn env_over_session() -> bool {
    flag(ENV_OVER_SESSION_VAR)
}

/// Whether a run's in-process env is served on the wire ([`IN_PROCESS_WIRE_VAR`]).
#[doc(hidden)]
pub fn in_process_wire() -> bool {
    flag(IN_PROCESS_WIRE_VAR)
}

/// What this process did on the env path, for tests: pair servers listened, pair dials, and
/// in-process envs called directly.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EnvPathCounts {
    /// Pair servers started.
    pub listens: u64,
    /// Pair dials started.
    pub dials: u64,
    /// In-process envs connected by a direct call.
    pub direct: u64,
}

static LISTENS: AtomicU64 = AtomicU64::new(0);
static DIALS: AtomicU64 = AtomicU64::new(0);
static DIRECT: AtomicU64 = AtomicU64::new(0);

/// What this process did on the env path so far.
#[doc(hidden)]
pub fn env_path_counts() -> EnvPathCounts {
    EnvPathCounts {
        listens: LISTENS.load(Ordering::Relaxed),
        dials: DIALS.load(Ordering::Relaxed),
        direct: DIRECT.load(Ordering::Relaxed),
    }
}

#[derive(Clone)]
struct Ready {
    handler: Weak<dyn LockstepHandler>,
    description: Arc<LockstepDescription>,
}

/// Where an env server is: binding (calls wait), serving, or stopped (calls are refused).
#[derive(Clone)]
enum Phase {
    Binding,
    Serving(Ready),
    Stopped,
}

type ReadyRx = watch::Receiver<Phase>;
type ReadyTx = watch::Sender<Phase>;

/// How long a stopping env server waits for its calls in flight when its options name no bound.
const STOP_TIMEOUT: Duration = Duration::from_secs(5);

/// How long past its deadline a stopping server waits for its transport to close.
const CLOSE_GRACE: Duration = Duration::from_secs(1);

/// The in-process host part of a run's local env address: never dialled.
const IN_PROCESS_HOST: &str = "127.0.0.1:0";

struct Slot {
    ready: ReadyRx,
    held: AtomicBool,
}

#[derive(Default)]
struct InProcess {
    reserved: HashSet<String>,
    order: std::collections::VecDeque<String>,
    bound: HashMap<String, Arc<Slot>>,
}

fn in_process() -> &'static Mutex<InProcess> {
    static IN_PROCESS: OnceLock<Mutex<InProcess>> = OnceLock::new();
    IN_PROCESS.get_or_init(Mutex::default)
}

fn lock_in_process() -> std::sync::MutexGuard<'static, InProcess> {
    in_process().lock().unwrap_or_else(PoisonError::into_inner)
}

/// How many reservations a process keeps unbound at most: past it the oldest is dropped, so
/// runs whose setup failed before binding do not grow the table without end.
const RESERVED_AT_MOST: usize = 1024;

/// A fresh session name for a run's env served in this process and called directly: an env
/// bound under it serves no listener, and only a driver in this process reaches it.
pub(crate) fn reserve_in_process() -> String {
    let session = format!("run-{}", uuid_suffix());
    let mut table = lock_in_process();
    if table.reserved.len() >= RESERVED_AT_MOST
        && let Some(oldest) = table.order.pop_front()
    {
        table.reserved.remove(&oldest);
    }
    table.reserved.insert(session.clone());
    table.order.push_back(session.clone());
    format!("{IN_PROCESS_HOST}/{session}")
}

/// Gives back the reservation of `address`, a run's address whose env was never bound.
pub(crate) fn release_reserved(address: &str) {
    let Ok(parsed) = Address::participant(address) else {
        return;
    };
    if let Some(session) = parsed.session.as_deref() {
        let mut table = lock_in_process();
        table.reserved.remove(session);
        table.order.retain(|reserved| reserved != session);
    }
}

/// How many run addresses this process reserved and has not bound yet, for tests.
#[doc(hidden)]
pub fn reserved_in_process() -> usize {
    lock_in_process().reserved.len()
}

/// The table key of a run's in-process address: only the exact keyless placeholder host, so an
/// address of another host, or one with a key, never reaches a local env.
fn in_process_key(address: &Address) -> Option<String> {
    let host = address.host.as_ref()?.to_string();
    if host != IN_PROCESS_HOST || address.key.is_some() {
        return None;
    }
    let session = address.session.as_deref()?;
    let name = address.participant.as_deref()?;
    Some(format!("{session}/{name}"))
}

fn pair_listeners() -> std::sync::MutexGuard<'static, HashMap<SocketAddr, usize>> {
    static LISTENERS: OnceLock<Mutex<HashMap<SocketAddr, usize>>> = OnceLock::new();
    LISTENERS
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

/// Whether a pair env server of this process listens at the session address `session`.
pub fn listening_here(session: &str) -> bool {
    Address::session(session)
        .ok()
        .and_then(|address| address.joining().ok())
        .is_some_and(|session| pair_listeners().contains_key(&session.base))
}

/// Whether the session address `session` names an env of this process: a run's in-process
/// env (with `robot` its name) or a pair env server listening here. A driver reaches either
/// without a session host.
#[doc(hidden)]
pub fn env_here(session: &str, robot: &str) -> bool {
    served_here(&format!("{}/{robot}", session.trim_end_matches('/'))) || listening_here(session)
}

/// A pair env server's entry in the table of this process's listeners, while it lives.
struct Listed(Option<SocketAddr>);

impl Listed {
    fn new(serving: &Serving) -> Self {
        let base = serving.address().map(|address| address.base);
        if let Some(base) = base {
            *pair_listeners().entry(base).or_default() += 1;
        }
        Self(base)
    }
}

impl Drop for Listed {
    fn drop(&mut self) {
        if let Some(base) = self.0 {
            let mut listeners = pair_listeners();
            if let Some(count) = listeners.get_mut(&base) {
                *count -= 1;
                if *count == 0 {
                    listeners.remove(&base);
                }
            }
        }
    }
}

fn take_reserved(address: &Address) -> Option<String> {
    let key = in_process_key(address)?;
    let session = address.session.as_deref()?;
    let mut table = lock_in_process();
    if !table.reserved.remove(session) {
        return None;
    }
    table.order.retain(|reserved| reserved != session);
    Some(key)
}

/// Whether the env at `address` is a run's env bound in this process, called directly.
pub(crate) fn served_here(address: &str) -> bool {
    in_process_slot(address).is_some()
}

fn in_process_slot(address: &str) -> Option<Arc<Slot>> {
    let address = Address::participant(address).ok()?;
    let key = in_process_key(&address)?;
    lock_in_process().bound.get(&key).cloned()
}

/// An env address bound for serving ([`bind_env`]): a pair server listening, a run's env in this
/// process, or (opt-in) a robot session.
pub enum EnvBinding {
    /// A pair server, listening.
    Pair(Box<PairServer>),
    /// A run's env in this process, called directly.
    InProcess(Box<InProcessServer>),
    /// The robot session: an address of a session already running, a recording
    /// (`RLMESH_LOCKSTEP_RECORD`), or [`ENV_OVER_SESSION_VAR`].
    Session(Box<LockstepBinding>),
}

impl std::fmt::Debug for EnvBinding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Pair(server) => f
                .debug_tuple("Pair")
                .field(&rlmesh_session::address::redact(&server.invite))
                .finish(),
            Self::InProcess(server) => f.debug_tuple("InProcess").field(&server.address).finish(),
            Self::Session(binding) => f.debug_tuple("Session").field(binding).finish(),
        }
    }
}

/// A pair server for an env, its handler set once it serves.
pub struct PairServer {
    listed: Listed,
    serving: Arc<Serving>,
    shared: Arc<PairShared>,
    ready: ReadyTx,
    robot: ParticipantId,
    invite: String,
}

/// A run's env in this process.
pub struct InProcessServer {
    key: String,
    address: String,
    robot: ParticipantId,
    ready: ReadyTx,
}

impl Drop for InProcessServer {
    fn drop(&mut self) {
        lock_in_process().bound.remove(&self.key);
    }
}

fn config(why: impl std::fmt::Display) -> GymError {
    GymError::Config(why.to_string())
}

async fn occupied(base: SocketAddr) -> bool {
    if base.port() == 0 {
        return false;
    }
    let probe = match base.ip() {
        ip if ip.is_unspecified() => SocketAddr::from(([127, 0, 0, 1], base.port())),
        _ => base,
    };
    matches!(
        tokio::time::timeout(
            Duration::from_secs(2),
            tokio::net::TcpStream::connect(probe)
        )
        .await,
        Ok(Ok(_))
    )
}

/// Whether serving at `address` joins a session already running: a remote host, or a local
/// port something listens on.
async fn joins_running(address: &Address) -> Result<bool, GymError> {
    Ok(match address.placement() {
        Placement::Join(..) => true,
        Placement::Host(base) => occupied(base).await,
        Placement::Local => {
            let port = rlmesh_session::address::well_known_port()?;
            occupied(SocketAddr::from(([127, 0, 0, 1], port))).await
        }
    })
}

/// Binds an env's participant address for serving. A run's in-process env (an address
/// [`local_run_session`](crate::lockstep::local_run_session) made) is bound in this process
/// with no listener. Any other address listens as a pair server, unless it names a session already
/// running, `record` is set, or [`ENV_OVER_SESSION_VAR`] is: those serve over the robot
/// session ([`crate::lockstep::bind`]).
///
/// # Errors
/// [`GymError::Config`] for an address that does not parse or cannot be listened at, and what
/// [`crate::lockstep::bind`] returns on the session path.
pub async fn bind_env(address: &str, record: bool) -> Result<EnvBinding, GymError> {
    bind_env_with(address, record, &crate::ServeOptions::default()).await
}

/// [`bind_env`], a pair server protecting its driver's connection as `serve` says: its
/// `protection` (`None`: as `RLMESH_PAIR_PROTECTION` names, else integrity on a loopback address
/// and encrypted on any other) and its `suites` (`None`: as `RLMESH_PAIR_SUITES` names, else
/// classical only). An env bound in this process or served over the robot session has no pair
/// connection to protect.
///
/// # Errors
/// As [`bind_env`], and [`GymError::Config`] for a `RLMESH_PAIR_PROTECTION` or
/// `RLMESH_PAIR_SUITES` that names no level or an unknown suite, or post-quantum suites only with
/// integrity-only payloads.
pub async fn bind_env_with(
    address: &str,
    record: bool,
    serve: &crate::ServeOptions,
) -> Result<EnvBinding, GymError> {
    let parsed = Address::participant(address).map_err(config)?;
    let robot =
        ParticipantId::new(parsed.participant.clone().unwrap_or_default()).map_err(config)?;
    // Only the session path records, so a recorded env of a run hosts a session of its own.
    if record && take_reserved(&parsed).is_some() {
        return Ok(EnvBinding::Session(Box::new(
            crate::lockstep::session::bind(address).await?,
        )));
    }
    if let Some(key) = take_reserved(&parsed) {
        let (ready, rx) = watch::channel(Phase::Binding);
        lock_in_process().bound.insert(
            key.clone(),
            Arc::new(Slot {
                ready: rx,
                held: AtomicBool::new(false),
            }),
        );
        return Ok(EnvBinding::InProcess(Box::new(InProcessServer {
            key,
            address: address.to_string(),
            robot,
            ready,
        })));
    }
    if record || env_over_session() || joins_running(&parsed).await? {
        return Ok(EnvBinding::Session(Box::new(
            crate::lockstep::session::bind(address).await?,
        )));
    }
    let (ready, rx) = watch::channel(Phase::Binding);
    let shared = Arc::new(PairShared {
        ready: rx,
        admission: Arc::default(),
        describes: AtomicU64::new(0),
        abandoned: watch::Sender::new(0),
        resets: Mutex::default(),
    });
    let handler = PairEnv(shared.clone());
    LISTENS.fetch_add(1, Ordering::Relaxed);
    let options = ListenOptions {
        supports: version::pair_server_features(ServerKind::Env),
        security: serve.protection.map(crate::Protection::security),
        suites: serve.suites.clone(),
        post_quantum_integrity: serve.post_quantum_integrity,
        ..ListenOptions::default()
    };
    let serving = channel::listen(address, ServerKind::Env, handler, options)
        .await
        .map_err(connect_error)?;
    let invite = serving
        .invite()
        .ok_or_else(|| GymError::Closed("the pair server has no address".into()))?;
    Ok(EnvBinding::Pair(Box::new(PairServer {
        listed: Listed::new(&serving),
        serving: Arc::new(serving),
        shared,
        ready,
        robot,
        invite,
    })))
}

impl EnvBinding {
    /// The crypto suites its listener enforces: `None` for a binding with no pair connection
    /// (an env called in this process, or served over the robot session).
    pub fn pair_suites(&self) -> Option<rlmesh_session::crypto::Suites> {
        match self {
            Self::Pair(server) => Some(server.serving.config().suites),
            Self::InProcess(_) | Self::Session(_) => None,
        }
    }

    /// The full address drivers connect to: an invite, key included, or an in-process env's own
    /// address.
    pub fn address(&self) -> String {
        match self {
            Self::Pair(server) => server.invite.clone(),
            Self::InProcess(server) => server.address.clone(),
            Self::Session(binding) => binding.address(),
        }
    }

    /// Whether it serves over the robot session.
    pub fn is_session(&self) -> bool {
        matches!(self, Self::Session(_))
    }

    /// Stops a binding that never served.
    pub async fn close(self) {
        match self {
            Self::Pair(server) => close_serving(server.serving).await,
            Self::InProcess(_) => {}
            Self::Session(binding) => binding.close().await,
        }
    }

    /// Serves `env` until `shutdown` fires.
    ///
    /// # Errors
    /// [`GymError::Map`] for an env that maps to no robot, and the session path's errors.
    pub async fn serve(
        self,
        env: Arc<dyn Served>,
        options: ServeOptions,
        shutdown: CancellationToken,
    ) -> Result<(), GymError> {
        if options.record.is_some() && !self.is_session() {
            self.close().await;
            return Err(GymError::Config(
                "a recording is made on the robot session: bind the env with `record` set".into(),
            ));
        }
        match self {
            Self::Session(binding) => binding.serve(env, options, shutdown).await,
            Self::Pair(server) => {
                let PairServer {
                    listed,
                    serving,
                    shared,
                    ready,
                    robot,
                    invite,
                } = *server;
                let served = serve_ready(&ready, &robot, env, &options, &shutdown).await;
                let handler = match served {
                    Ok(handler) => handler,
                    Err(err) => {
                        ready.send_replace(Phase::Stopped);
                        close_serving(serving).await;
                        return Err(err);
                    }
                };
                info!(%robot, key = serving.request_key(), "env serving on the pair channel");
                let announced = options
                    .announce
                    .map(|announce| announce.ready("env", robot.as_str(), &invite));
                let ended = stop::until_stopped(&shutdown, serving.failed()).await;
                let within = options.stop_timeout.unwrap_or(STOP_TIMEOUT);
                let deadline = tokio::time::Instant::now() + within;
                drop(announced);
                ready.send_replace(Phase::Stopped);
                let busy = !shared.admission.idle();
                let drained = stop::drain_recorded(
                    shared.admission.until_idle(),
                    busy,
                    serving.flush(deadline),
                    handler.flush(),
                    deadline,
                )
                .await;
                stop::by(deadline + CLOSE_GRACE, close_serving(serving)).await;
                drop(listed);
                match ended {
                    stop::Ended::Failed(why) => Err(GymError::Closed(why)),
                    stop::Ended::Shutdown if !drained => Err(GymError::Timeout(within)),
                    stop::Ended::Shutdown => Ok(()),
                }
            }
            Self::InProcess(server) => {
                let served = serve_ready(&server.ready, &server.robot, env, &options, &shutdown);
                let handler = match served.await {
                    Ok(handler) => handler,
                    Err(err) => {
                        server.ready.send_replace(Phase::Stopped);
                        return Err(err);
                    }
                };
                shutdown.cancelled().await;
                server.ready.send_replace(Phase::Stopped);
                handler.flush().await;
                drop(server);
                Ok(())
            }
        }
    }
}

async fn serve_ready(
    ready: &ReadyTx,
    robot: &ParticipantId,
    env: Arc<dyn Served>,
    options: &ServeOptions,
    shutdown: &CancellationToken,
) -> Result<Arc<dyn LockstepHandler>, GymError> {
    let info = env_info(
        env.as_ref(),
        options.workflow_edition.as_deref(),
        options.driver_defaults.as_ref(),
    );
    let mut map = GymMap::new(info, GYM_HZ)?;
    let description = describe(robot, &mut map)?;
    let handler: Arc<dyn LockstepHandler> =
        Arc::new(GymEnv::new(env, map).stopped_by(shutdown.clone()));
    ready.send_replace(Phase::Serving(Ready {
        handler: Arc::downgrade(&handler),
        description: Arc::new(description),
    }));
    Ok(handler)
}

async fn close_serving(serving: Arc<Serving>) {
    match Arc::try_unwrap(serving) {
        Ok(serving) => serving.close().await,
        Err(serving) => drop(serving),
    }
}

/// What a pair env answers a describe with: `map`'s parts normalised as `robot`'s, channel ids
/// assigned in declaration order as a session host assigns them, and bound into `map`.
///
/// # Errors
/// [`GymError::Map`] when the parts do not normalise or bind.
pub fn describe(robot: &ParticipantId, map: &mut GymMap) -> Result<LockstepDescription, GymError> {
    let mut parts = rlmesh_session::spec::normalise_within(
        robot,
        ENV_SPEC_VERSION,
        &map.robot_json,
        &PartLimits::ENV,
    )
    .map_err(|err| GymError::Map(err.message))?;
    let mut last = 0_u32;
    let mut next = || {
        last += 1;
        ChannelId(last)
    };
    for part in &mut parts {
        part.channel = next();
        part.applied_channel = part.command.as_ref().map(|_| next());
    }
    map.bind_channels(&parts)?;
    let description = LockstepDescription {
        parts,
        spec_version: ENV_SPEC_VERSION,
        clocks: vec![ClockMode::Stepped],
        chunk_ticks: crate::clock::declared_env_chunk(&map.info.contract).map_err(GymError::Map)?,
        tick_hz: crate::clock::declared_tick_hz(&map.info.contract)
            .ok()
            .flatten()
            .unwrap_or(0.0),
        lanes: map.info.contract.num_envs.max(1),
        requires: Vec::new(),
    };
    codec::check_description(&description).map_err(|err| GymError::Map(err.to_string()))?;
    Ok(description)
}

async fn plan_ahead(
    handler: &dyn LockstepHandler,
    plan: rlmesh_session::wire::LockstepPlan,
) -> Result<LockstepResult, GymError> {
    handler.plan(plan).await?;
    Ok(LockstepResult::Obs(Box::default()))
}

/// Plays `play`, its interim replies as `answers`, and returns its last.
async fn stream(
    handler: &dyn LockstepHandler,
    play: rlmesh_session::wire::LockstepPlay,
    answers: &mut Answers,
) -> Result<LockstepResult, GymError> {
    let cancel = answers.token();
    let ticks = handler.play(play, &mut Streamed(answers), &cancel).await?;
    Ok(LockstepResult::Ticks(Box::new(ticks)))
}

/// A play's interim replies, as the channel's answers to its request.
struct Streamed<'a>(&'a mut Answers);

impl TickOut for Streamed<'_> {
    fn send(&mut self, ticks: rlmesh_session::wire::LockstepTicks) -> Result<(), GymError> {
        self.0
            .send(Answer::Env(LockstepResponse {
                request_id: 0,
                result: LockstepResult::Ticks(Box::new(ticks)),
            }))
            .map_err(|err| GymError::Closed(err.to_string()))
    }
}

/// The pair handler of an env. Its calls run in the order they arrive ([`admit`]): lane-scoped
/// requests of a lane endpoint side by side, everything else one at a time.
struct PairEnv(Arc<PairShared>);

struct PairShared {
    ready: ReadyRx,
    admission: Arc<admit::Admission>,
    describes: AtomicU64,
    abandoned: watch::Sender<u64>,
    resets: Mutex<Resets>,
}

/// The lanes the newest connection may step: those whose last reset on it succeeded. It steps no
/// other, since another client, a step this one lost sight of, or a reset that failed halfway may
/// have left the env in the middle of an episode.
#[derive(Default)]
struct Resets {
    generation: u32,
    /// Whether a lane not in `apart` was reset.
    every: bool,
    /// The lanes that are not as `every` says.
    apart: HashSet<u32>,
}

impl Resets {
    /// Connection `generation` has now reset `lanes` of `count` (empty: every lane), or, before a
    /// reset of them runs, has not.
    fn set(&mut self, generation: u32, lanes: &[u32], count: u32, reset: bool) {
        if self.generation != generation {
            *self = Self {
                generation,
                ..Self::default()
            };
        }
        if lanes.is_empty() {
            self.every = reset;
            self.apart.clear();
        }
        for &lane in lanes.iter().filter(|&&lane| lane < count) {
            if reset == self.every {
                self.apart.remove(&lane);
            } else {
                self.apart.insert(lane);
            }
        }
    }

    /// The first of `lanes` (empty: all `count`) that connection `generation` may not step.
    fn missing(&self, generation: u32, lanes: &[u32], count: u32) -> Option<u32> {
        let ours = self.generation == generation;
        let missing = |lane: &u32| !ours || self.every == self.apart.contains(lane);
        match lanes {
            [] if ours && self.every && self.apart.is_empty() => None,
            [] => (0..count).find(missing),
            _ => lanes.iter().copied().find(missing),
        }
    }
}

fn failure(err: &GymError) -> LockstepResult {
    LockstepResult::Failure(
        String::from_utf8_lossy(&failure_to_json(&err.to_failure())).into_owned(),
    )
}

/// What a call asks of the env's handler, taken out of its operation before any await, so a
/// step's task is sized for a step.
enum Work {
    Done(LockstepResult),
    Render(u32),
    Plan(rlmesh_session::wire::LockstepPlan),
    Play(Box<rlmesh_session::wire::LockstepPlay>),
    Request(Request),
}

fn work(op: LockstepOp) -> Work {
    match op {
        LockstepOp::Probe => Work::Done(LockstepResult::Probe),
        LockstepOp::Render(lane) => Work::Render(lane),
        LockstepOp::Plan(plan) => Work::Plan(plan),
        LockstepOp::Play(play) => Work::Play(play),
        LockstepOp::Reset(reset) => Work::Request(Request::Reset(reset)),
        LockstepOp::Step(step) => Work::Request(Request::Step(step)),
    }
}

async fn run(
    handler: &dyn LockstepHandler,
    work: Work,
    arrived: std::time::Instant,
    answers: &mut Answers,
) -> Result<LockstepResult, GymError> {
    let request = match work {
        Work::Done(result) => return Ok(result),
        Work::Render(lane) => {
            let frame = handler.render(lane).await?;
            return Ok(LockstepResult::Frame(frame.unwrap_or_default()));
        }
        // Boxed, so a step's task is not sized for a plan's or a play's state.
        Work::Plan(plan) => return Box::pin(plan_ahead(handler, plan)).await,
        Work::Play(play) => return Box::pin(stream(handler, *play, answers)).await,
        Work::Request(request) => request,
    };
    let reply = timed(handler.handle(request), arrived, Duration::ZERO).await?;
    Ok(LockstepResult::Obs(Box::new(reply)))
}

async fn until_ready(mut ready: ReadyRx) -> Option<Ready> {
    let phase = ready
        .wait_for(|phase| !matches!(phase, Phase::Binding))
        .await
        .ok()?
        .clone();
    match phase {
        Phase::Serving(ready) => Some(ready),
        Phase::Binding | Phase::Stopped => None,
    }
}

fn stopped() -> CtlError {
    CtlError::new(CtlStatus::NotReady, "the env stopped serving")
}

fn not_reset(lane: u32) -> GymError {
    GymError::env(
        crate::ErrorCode::NotReady,
        format!(
            "the env needs a reset before it can step: this connection's last reset of lane {lane} \
             failed, or it has made none"
        ),
        true,
    )
}

impl PairShared {
    fn resets(&self) -> std::sync::MutexGuard<'_, Resets> {
        self.resets.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The lanes `op` runs on beside other lane-scoped calls, `None` when it runs alone:
    /// anything but a lane-scoped request of a lane endpoint, and anything that arrives before
    /// the env serves.
    fn scope(&self, op: &LockstepOp) -> Option<Vec<u32>> {
        let lanes = match op {
            LockstepOp::Step(step) => step.lanes.clone(),
            LockstepOp::Reset(reset) => reset.lanes.clone(),
            LockstepOp::Play(play) => play.lanes.clone(),
            LockstepOp::Plan(plan) => plan.lanes.clone(),
            LockstepOp::Render(lane) => return self.concurrent().then(|| vec![*lane]),
            LockstepOp::Probe => return self.concurrent().then(Vec::new),
        };
        (!lanes.is_empty() && self.concurrent()).then_some(lanes)
    }

    fn concurrent(&self) -> bool {
        match &*self.ready.borrow() {
            Phase::Serving(ready) => ready
                .handler
                .upgrade()
                .is_some_and(|handler| handler.concurrent()),
            Phase::Binding | Phase::Stopped => false,
        }
    }

    /// `work`, or its refusal when it advances a lane that connection `generation` has not reset.
    /// It takes the work: a borrow in the calling task would keep the task's copy while it runs.
    fn reset_first(&self, generation: u32, work: Work, count: u32) -> Work {
        let lanes = match &work {
            Work::Request(Request::Step(step)) => &step.lanes,
            Work::Play(play) => &play.lanes,
            Work::Plan(plan) => &plan.lanes,
            Work::Request(Request::Reset(_)) | Work::Done(_) | Work::Render(_) => return work,
        };
        match self.resets().missing(generation, lanes, count) {
            Some(lane) => Work::Done(failure(&not_reset(lane))),
            None => work,
        }
    }

    /// Runs the reset `work`: its lanes may be stepped again only once it has succeeded.
    async fn reset(
        &self,
        handler: &dyn LockstepHandler,
        (generation, count): (u32, u32),
        work: Work,
        arrived: std::time::Instant,
        answers: &mut Answers,
    ) -> Result<LockstepResult, GymError> {
        let lanes = match &work {
            Work::Request(Request::Reset(reset)) => reset.lanes.clone(),
            _ => Vec::new(),
        };
        self.resets().set(generation, &lanes, count, false);
        let result = run(handler, work, arrived, answers).await;
        if matches!(result, Ok(LockstepResult::Obs(_))) {
            self.resets().set(generation, &lanes, count, true);
        }
        result
    }

    async fn answer(
        &self,
        call: Call,
        mut answers: Answers,
        ticket: Option<admit::Ticket>,
        arrived: std::time::Instant,
    ) {
        let ready = tokio::select! {
            ready = until_ready(self.ready.clone()) => ready,
            () = answers.cancelled() => return,
        };
        let Some(ready) = ready else {
            return self.refuse_stopped(ticket, answers).await;
        };
        let work = match call.operation {
            Operation::EnvDescribe => {
                self.describes.fetch_add(1, Ordering::Relaxed);
                answers.finish(Ok(Answer::EnvDescription(Box::new(
                    (*ready.description).clone(),
                ))));
                return;
            }
            Operation::Model(_) => {
                answers.finish(Err(CtlError::new(
                    CtlStatus::Unsupported,
                    "an env server does not run model requests",
                )));
                return;
            }
            Operation::Env(LockstepRequest { op, .. }) => work(op),
        };
        let Some(ticket) = ticket else {
            return self.refuse_stopped(ticket, answers).await;
        };
        tokio::select! {
            () = ticket.turn() => {}
            () = answers.cancelled() => {
                self.abandoned.send_modify(|n| *n += 1);
                return;
            }
        }
        // A call cancelled or a server stopped while it queued never reaches the env.
        if answers.is_cancelled() {
            self.abandoned.send_modify(|n| *n += 1);
            return;
        }
        let handler = match &*self.ready.borrow() {
            Phase::Serving(ready) => ready.handler.upgrade(),
            Phase::Binding | Phase::Stopped => None,
        };
        let Some(handler) = handler else {
            return self.refuse_stopped(Some(ticket), answers).await;
        };
        let work = self.reset_first(call.generation, work, ready.description.lanes);
        let result = if matches!(work, Work::Request(Request::Reset(_))) {
            // Boxed, so a step's task is not sized for a reset's.
            Box::pin(self.reset(
                handler.as_ref(),
                (call.generation, ready.description.lanes),
                work,
                arrived,
                &mut answers,
            ))
            .await
        } else {
            run(handler.as_ref(), work, arrived, &mut answers).await
        };
        if matches!(result, Err(GymError::Stopped)) {
            return self.refuse_stopped(Some(ticket), answers).await;
        }
        // The answer goes out before the ticket ends, so a stopping server that waits for an
        // idle queue has every answer of its last calls.
        answers.finish(Ok(Answer::Env(LockstepResponse {
            request_id: 0,
            result: result.unwrap_or_else(|err| failure(&err)),
        })));
        drop(ticket);
    }

    async fn refuse_stopped(&self, ticket: Option<admit::Ticket>, answers: Answers) {
        let Some(ticket) = ticket else {
            return answers.finish(Err(stopped()));
        };
        drop(ticket);
        self.abandoned.send_modify(|n| *n += 1);
        // A run ends at its first refusal, so it follows the steps other lanes are still in, as an
        // answer: a refusal of the channel's own may overtake them.
        self.admission.until_idle().await;
        answers.finish(Ok(Answer::Env(LockstepResponse {
            request_id: 0,
            result: failure(&GymError::Stopped),
        })));
    }
}

impl channel::Handler for PairEnv {
    /// Runs in the server's dispatch, one call at a time in the order they arrive: it takes the
    /// call's ticket there and runs the call in a task of its own.
    fn handle(&self, call: Call, answers: Answers) -> impl Future<Output = ()> + Send {
        let arrived = std::time::Instant::now();
        let shared = Arc::clone(&self.0);
        let ticket = match &call.operation {
            Operation::Env(LockstepRequest { op, .. }) => {
                Some(shared.admission.admit(shared.scope(op), call.generation))
            }
            Operation::EnvDescribe | Operation::Model(_) => None,
        };
        tokio::spawn(async move { shared.answer(call, answers, ticket, arrived).await });
        std::future::ready(())
    }
}

/// What a pair env server has seen, for tests.
#[doc(hidden)]
#[derive(Clone)]
pub struct PairProbe {
    serving: Weak<Serving>,
    shared: Arc<PairShared>,
}

impl PairProbe {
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

    /// The name of live connection `generation`'s client.
    pub fn client(&self, generation: u32) -> Option<ParticipantId> {
        self.serving
            .upgrade()
            .and_then(|serving| serving.client(generation))
    }

    /// The port it listens on.
    pub fn port(&self) -> Option<u16> {
        self.serving
            .upgrade()
            .and_then(|serving| serving.address().map(|address| address.base.port()))
    }

    /// Describes it answered.
    pub fn describes(&self) -> u64 {
        self.shared.describes.load(Ordering::Relaxed)
    }

    /// Env calls it dropped unrun because their caller cancelled them or went away while they
    /// queued.
    pub fn abandoned(&self) -> u64 {
        *self.shared.abandoned.borrow()
    }

    /// Waits until it has dropped `count` env calls unrun.
    pub async fn until_abandoned(&self, count: u64) {
        let mut abandoned = self.shared.abandoned.subscribe();
        let _ = abandoned.wait_for(|n| *n >= count).await;
    }

    /// Waits until at least `count` env calls are queued or running.
    pub async fn until_calls(&self, count: usize) {
        self.shared.admission.until(|n| n >= count).await;
    }

    /// Waits, up to `within`, until every reply it has handed over so far is delivered:
    /// whether they all were. True once it stopped serving.
    pub async fn settled(&self, within: std::time::Duration) -> bool {
        match self.serving.upgrade() {
            Some(serving) => serving.flush(tokio::time::Instant::now() + within).await,
            None => true,
        }
    }
}

impl EnvBinding {
    /// A pair server's probe, for tests.
    #[doc(hidden)]
    pub fn pair_probe(&self) -> Option<PairProbe> {
        match self {
            Self::Pair(server) => Some(PairProbe {
                serving: Arc::downgrade(&server.serving),
                shared: server.shared.clone(),
            }),
            Self::InProcess(_) | Self::Session(_) => None,
        }
    }
}

/// A driver's link to a pair env.
pub struct PairLink {
    open: tokio::sync::RwLock<Option<Connection>>,
    closing: CancellationToken,
    robot: ParticipantId,
    plays: bool,
    plans: bool,
    request_limit: u64,
}

fn gone(robot: &ParticipantId) -> GymError {
    GymError::Closed(format!(
        "the served env '{robot}' went away before it answered: its server exited, or ended this \
         connection (it was idle past its timeout, or a driver under this one's id took it over)"
    ))
}

fn closed_client() -> GymError {
    GymError::Closed("the env client is closed".into())
}

fn call_error(err: channel::Error, robot: &ParticipantId) -> GymError {
    use channel::Error;
    use channel::core::ChannelError;
    match err {
        Error::Gone { .. } | Error::Closed | Error::Cancelled(_) => gone(robot),
        Error::Refused { refusal, .. } if refusal.status == CtlStatus::NotReady => gone(robot),
        // It may have run, its answer no longer kept.
        Error::Refused { refusal, .. } if refusal.status == CtlStatus::Expired => {
            GymError::Closed(refusal.message)
        }
        Error::Channel(ChannelError::Gap { .. }) => GymError::Closed(format!(
            "part of an answer of the served env '{robot}' was lost on its way"
        )),
        Error::Silent { idle, .. } => GymError::Closed(format!(
            "the served env '{robot}' went silent: nothing from its server for {idle:?}, so its \
             machine or the link to it is down"
        )),
        Error::Refused { refusal, .. } | Error::Overloaded { refusal, .. } => {
            GymError::Refused(refusal.message)
        }
        Error::Channel(ChannelError::TimedOut { after, .. }) => GymError::Timeout(after),
        Error::Channel(ChannelError::Wire(WireError::Newer(why))) => {
            GymError::Config(format!("env {robot:?}: {why}"))
        }
        other => connect_error(other),
    }
}

/// A pair channel failure as the lockstep path reports it: busy reads as a held lease, so it
/// says the env is held by another driver.
pub(crate) fn connect_error(err: channel::Error) -> GymError {
    use channel::Error;
    use channel::core::ChannelError;
    match err {
        Error::Session(err) => GymError::Session(err),
        Error::Busy(refusal) => GymError::Session(SessionError::Rejected(CtlError::new(
            CtlStatus::LeaseBusy,
            refusal.message,
        ))),
        Error::NoServer { what, waited } => GymError::Session(SessionError::Timeout(
            waited,
            format!(
                "the env server at {}",
                what.split('#').next().unwrap_or(&what)
            ),
        )),
        Error::Channel(ChannelError::Refused(refusal)) => {
            GymError::Session(SessionError::Rejected(refusal))
        }
        Error::Channel(ChannelError::Incompatible(why)) | Error::NotChannel(why) => {
            GymError::Config(why)
        }
        Error::Channel(ChannelError::TimedOut { after, .. }) => GymError::Timeout(after),
        Error::Channel(other) => GymError::Session(SessionError::Key(other.to_string())),
        Error::TooLarge { .. } => GymError::Value(err.to_string()),
        Error::Refused { refusal, .. } | Error::Overloaded { refusal, .. } => {
            GymError::Session(SessionError::Rejected(refusal))
        }
        Error::Silent { idle, .. } => GymError::Timeout(idle),
        Error::Gone { .. } | Error::Cancelled(_) | Error::Closed => {
            GymError::Closed(err.to_string())
        }
    }
}

/// The bound on a remote env call: the caller's, else the remote exchange's default.
fn bound(timeout: Option<Duration>) -> Duration {
    timeout.unwrap_or(crate::lockstep::exchange::DEFAULT_TIMEOUT)
}

impl PairLink {
    /// Sends `op` and waits for its answer, up to `timeout` ([`bound`]) from this call, the wait
    /// for the link included: the only bound on an env call that hangs while its server stays
    /// alive. Past it the call is cancelled on the server and fails with [`GymError::Timeout`].
    async fn ask(
        &self,
        op: LockstepOp,
        timeout: Option<Duration>,
    ) -> Result<LockstepResult, GymError> {
        let within = bound(timeout);
        let deadline = tokio::time::Instant::now() + within;
        let operation = Operation::Env(LockstepRequest { request_id: 0, op });
        let asked = async {
            let open = tokio::select! {
                open = self.open.read() => open,
                () = self.closing.cancelled() => return Err(closed_client()),
            };
            let Some(connection) = open.as_ref() else {
                return Err(closed_client());
            };
            tokio::select! {
                answer = connection.call_within(operation, left(deadline)) => {
                    answer.map_err(|err| call_error(err, &self.robot))
                }
                () = self.closing.cancelled() => Err(closed_client()),
            }
        };
        let answer = match tokio::time::timeout_at(deadline, asked).await {
            Ok(Ok(answer)) => answer,
            Ok(Err(GymError::Timeout(_))) | Err(_) => return Err(GymError::Timeout(within)),
            Ok(Err(err)) => return Err(err),
        };
        match answer {
            Answer::Env(LockstepResponse {
                result: LockstepResult::Failure(json),
                ..
            }) => Err(
                crate::lockstep::exchange::failure(json.as_bytes(), &self.robot).unwrap_or_else(
                    || GymError::Malformed(format!("an env failure that does not read: {json}")),
                ),
            ),
            Answer::Env(LockstepResponse { result, .. }) => Ok(result),
            other => Err(GymError::Malformed(format!(
                "{other:?} answers an env request"
            ))),
        }
    }

    async fn stream(
        &self,
        play: rlmesh_session::wire::LockstepPlay,
        out: &mut (dyn TickOut + '_),
    ) -> Result<rlmesh_session::wire::LockstepTicks, GymError> {
        let open = tokio::select! {
            open = self.open.read() => open,
            () = self.closing.cancelled() => return Err(closed_client()),
        };
        let Some(connection) = open.as_ref() else {
            return Err(closed_client());
        };
        let operation = Operation::Env(LockstepRequest {
            request_id: 0,
            op: LockstepOp::Play(Box::new(play)),
        });
        let mut replies = tokio::select! {
            replies = connection.request(operation) => {
                replies.map_err(|err| call_error(err, &self.robot))?
            }
            () = self.closing.cancelled() => return Err(closed_client()),
        };
        loop {
            let reply = tokio::select! {
                reply = replies.next_reply() => reply,
                () = self.closing.cancelled() => return Err(closed_client()),
            };
            let last = reply.as_ref().is_some_and(|(_, last)| *last);
            let ticks = match reply.map(|(answer, _)| answer) {
                Some(Ok(Answer::Env(LockstepResponse {
                    result: LockstepResult::Ticks(ticks),
                    ..
                }))) => *ticks,
                Some(Ok(Answer::Env(LockstepResponse {
                    result: LockstepResult::Failure(json),
                    ..
                }))) => {
                    return Err(
                        crate::lockstep::exchange::failure(json.as_bytes(), &self.robot)
                            .unwrap_or_else(|| {
                                GymError::Malformed(format!(
                                    "an env failure that does not read: {json}"
                                ))
                            }),
                    );
                }
                Some(Ok(other)) => {
                    return Err(GymError::Malformed(format!("{other:?} answers a play")));
                }
                Some(Err(err)) => return Err(call_error(err, &self.robot)),
                None => return Err(gone(&self.robot)),
            };
            if ticks.end.is_some() != last {
                return Err(GymError::Malformed(
                    if last {
                        "a play's last answer carries no end"
                    } else {
                        "a play's answer carries an end before its last answer"
                    }
                    .into(),
                ));
            }
            if last {
                return Ok(ticks);
            }
            out.send(ticks)?;
        }
    }

    /// Closes the link: calls in flight end at once, then the connection closes.
    async fn close(&self) {
        self.closing.cancel();
        let open = self.open.write().await.take();
        if let Some(connection) = open {
            connection.close().await;
        }
    }
}

#[async_trait]
impl LockstepLink for PairLink {
    async fn call(
        &self,
        request: Request,
        timeout: Option<Duration>,
    ) -> Result<LockstepReply, GymError> {
        let op = match request {
            Request::Reset(reset) => LockstepOp::Reset(reset),
            Request::Step(step) => LockstepOp::Step(step),
        };
        match self.ask(op, timeout).await? {
            LockstepResult::Obs(reply) => Ok(*reply),
            other => Err(GymError::Malformed(format!("{other:?} answers a step"))),
        }
    }

    async fn render(
        &self,
        lane: u32,
        timeout: Option<Duration>,
    ) -> Result<Option<Bytes>, GymError> {
        match self.ask(LockstepOp::Render(lane), timeout).await? {
            LockstepResult::Frame(frame) => Ok((!frame.is_empty()).then_some(frame)),
            other => Err(GymError::Malformed(format!("{other:?} answers a render"))),
        }
    }

    fn plays(&self) -> bool {
        self.plays
    }

    fn plans(&self) -> bool {
        self.plans
    }

    fn request_limit(&self) -> u64 {
        self.request_limit
    }

    async fn play(
        &self,
        play: rlmesh_session::wire::LockstepPlay,
        out: &mut (dyn TickOut + '_),
    ) -> Result<rlmesh_session::wire::LockstepTicks, GymError> {
        self.stream(play, out).await
    }

    async fn plan(
        &self,
        plan: rlmesh_session::wire::LockstepPlan,
        timeout: Option<Duration>,
    ) -> Result<(), GymError> {
        match self.ask(LockstepOp::Plan(plan), timeout).await? {
            LockstepResult::Obs(_) => Ok(()),
            other => Err(GymError::Malformed(format!("{other:?} answers a plan"))),
        }
    }
}

/// A pair link's hold: releasing or dropping it closes the link, on the library's runtime, so a
/// release that is itself cancelled still closes it.
struct PairKeep(Option<Arc<PairLink>>);

fn close_off_caller(link: Arc<PairLink>) -> tokio::task::JoinHandle<()> {
    link.closing.cancel();
    crate::drive::runtime().spawn(async move { link.close().await })
}

#[async_trait]
impl Keep for PairKeep {
    async fn release(mut self: Box<Self>) {
        if let Some(link) = self.0.take() {
            let _ = close_off_caller(link).await;
        }
    }
}

impl Drop for PairKeep {
    fn drop(&mut self) {
        if let Some(link) = self.0.take() {
            drop(close_off_caller(link));
        }
    }
}

/// A direct link to a run's env in this process, for one driver's hold: once the hold ends,
/// it and every clone of it refuse to call the env.
struct HeldLink {
    link: DirectLink,
    open: Arc<AtomicBool>,
}

impl HeldLink {
    fn check(&self) -> Result<(), GymError> {
        if self.open.load(Ordering::Acquire) {
            Ok(())
        } else {
            Err(closed_client())
        }
    }
}

#[async_trait]
impl LockstepLink for HeldLink {
    async fn call(
        &self,
        request: Request,
        timeout: Option<Duration>,
    ) -> Result<LockstepReply, GymError> {
        self.check()?;
        self.link.call(request, timeout).await
    }

    async fn render(
        &self,
        lane: u32,
        timeout: Option<Duration>,
    ) -> Result<Option<Bytes>, GymError> {
        self.check()?;
        self.link.render(lane, timeout).await
    }

    fn plays(&self) -> bool {
        self.link.plays()
    }

    fn plans(&self) -> bool {
        self.link.plans()
    }

    fn request_limit(&self) -> u64 {
        self.link.request_limit()
    }

    async fn play(
        &self,
        play: rlmesh_session::wire::LockstepPlay,
        out: &mut (dyn TickOut + '_),
    ) -> Result<rlmesh_session::wire::LockstepTicks, GymError> {
        self.check()?;
        self.link.play(play, out).await
    }

    async fn plan(
        &self,
        plan: rlmesh_session::wire::LockstepPlan,
        timeout: Option<Duration>,
    ) -> Result<(), GymError> {
        self.check()?;
        self.link.plan(plan, timeout).await
    }
}

struct DirectKeep {
    slot: Arc<Slot>,
    open: Arc<AtomicBool>,
}

#[async_trait]
impl Keep for DirectKeep {
    async fn release(self: Box<Self>) {}
}

impl Drop for DirectKeep {
    fn drop(&mut self) {
        // Revoked before the slot frees, so no clone of this hold calls the next driver's env.
        self.open.store(false, Ordering::Release);
        self.slot.held.store(false, Ordering::Release);
    }
}

/// A pair env, or an in-process one, reached by a driver: its link and parts.
pub(crate) struct Paired {
    pub(crate) link: Arc<dyn LockstepLink>,
    pub(crate) keep: Option<Box<dyn Keep>>,
    pub(crate) description: LockstepDescription,
}

/// How long a driver redials an env that serves another driver, as long as a session driver
/// waits for a held lease.
const BUSY_GRACE: Duration = Duration::from_secs(1);
const REDIAL_EVERY: Duration = Duration::from_millis(20);

fn left(deadline: tokio::time::Instant) -> Duration {
    deadline.saturating_duration_since(tokio::time::Instant::now())
}

fn held() -> GymError {
    GymError::Session(SessionError::Rejected(CtlError::new(
        CtlStatus::LeaseBusy,
        "the env serves another driver",
    )))
}

async fn reach_in_process(slot: Arc<Slot>, timeout: Duration) -> Result<Paired, GymError> {
    let ready = tokio::time::timeout(timeout, until_ready(slot.ready.clone()))
        .await
        .map_err(|_| {
            GymError::Session(SessionError::Timeout(
                timeout,
                "the in-process env to serve".into(),
            ))
        })?
        .ok_or(GymError::Stopped)?;
    let busy_until = tokio::time::Instant::now() + BUSY_GRACE.min(timeout);
    while slot
        .held
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        if tokio::time::Instant::now() >= busy_until {
            return Err(held());
        }
        tokio::time::sleep(REDIAL_EVERY).await;
    }
    DIRECT.fetch_add(1, Ordering::Relaxed);
    let open = Arc::new(AtomicBool::new(true));
    Ok(Paired {
        link: Arc::new(HeldLink {
            link: DirectLink::held(ready.handler, Arc::clone(&open)),
            open: Arc::clone(&open),
        }),
        keep: Some(Box::new(DirectKeep { slot, open })),
        description: (*ready.description).clone(),
    })
}

/// Reaches the env at `address` as a pair: in this process by a direct call when a run bound it
/// here, else over the pair channel (`ride` lets a client in the server's process use its Zenoh
/// session). `None` when a robot session's host answers there instead, or something this
/// machine has no key for, which the session path names. Nothing that listens there by the
/// deadline is a timeout.
///
/// The driver dials as `id`, or under a fresh random name: a dial under the name of a live
/// connection supersedes it, so only a caller that names itself takes an env over. A server
/// offering less protection than `options`' minimum ([`least`]) is refused, and the handshake
/// runs one of `options`' suites (`None`: the environment's or classical).
pub(crate) async fn reach(
    address: &str,
    id: Option<&str>,
    timeout: Duration,
    ride: bool,
    options: Option<&crate::lockstep::ConnectOptions>,
) -> Result<Option<Paired>, GymError> {
    let min_security = least(options.and_then(|o| o.min_protection))?;
    let suites = options.and_then(|o| o.suites.clone());
    let post_quantum_integrity = options.is_some_and(|o| o.post_quantum_integrity);
    if let Some(slot) = in_process_slot(address) {
        return reach_in_process(slot, timeout).await.map(Some);
    }
    let deadline = tokio::time::Instant::now() + timeout;
    let parsed = Address::participant(address).map_err(config)?;
    if parsed.key.is_none()
        && let Ok(session) = parsed.joining()
    {
        match keyed_by(&session, deadline).await {
            Keyed::Yes => {}
            Keyed::Missing => return Ok(None),
            Keyed::Expired => {
                return Err(GymError::Session(SessionError::Timeout(
                    timeout,
                    format!("the env server at {} to start", session.base),
                )));
            }
        }
    }
    let robot =
        ParticipantId::new(parsed.participant.clone().unwrap_or_default()).map_err(config)?;
    let name = id.map(ParticipantId::new).transpose().map_err(config)?;
    let busy_until = deadline.min(tokio::time::Instant::now() + BUSY_GRACE);
    let mut busy = None;
    let budget = channel::DialBudget::new();
    let connection = loop {
        // Once refused as busy, redials end with the busy grace, and its refusal is the answer.
        let until = if busy.is_some() { busy_until } else { deadline };
        let attempt = until.saturating_duration_since(tokio::time::Instant::now());
        if attempt.is_zero()
            && let Some(refused) = busy.take()
        {
            return Err(connect_error(refused));
        }
        let options = DialOptions {
            name: name.clone(),
            timeout: attempt,
            ride,
            build: format!("rlmesh {}", env!("CARGO_PKG_VERSION")),
            supports: version::pair_client_features(),
            requires: vec![version::PAIR_ENV_DESCRIBE.to_string()],
            min_security,
            suites: suites.clone(),
            post_quantum_integrity,
            budget: Some(budget.clone()),
            ..DialOptions::default()
        };
        DIALS.fetch_add(1, Ordering::Relaxed);
        match channel::connect(address, ServerKind::Env, options).await {
            Ok(connection) => break connection,
            Err(channel::Error::NotChannel(_)) => return Ok(None),
            Err(err @ (channel::Error::Busy(_) | channel::Error::Gone { .. })) => {
                if tokio::time::Instant::now() + REDIAL_EVERY >= busy_until || !budget.spend() {
                    return Err(connect_error(err));
                }
                busy = Some(err);
                tokio::time::sleep(REDIAL_EVERY).await;
            }
            Err(err @ channel::Error::NoServer { .. }) => {
                return Err(connect_error(busy.take().unwrap_or(err)));
            }
            Err(err) => return Err(connect_error(err)),
        }
    };
    let described =
        tokio::time::timeout(left(deadline), connection.call(Operation::EnvDescribe)).await;
    let description = match described {
        Ok(Ok(Answer::EnvDescription(description))) => *description,
        Ok(Ok(other)) => {
            connection.close().await;
            return Err(GymError::Malformed(format!("{other:?} answers a describe")));
        }
        Ok(Err(err)) => {
            connection.close().await;
            return Err(call_error(err, &robot));
        }
        Err(_) => {
            connection.close().await;
            return Err(GymError::Session(SessionError::Timeout(
                timeout,
                format!("env {robot:?} to describe itself"),
            )));
        }
    };
    let supports = connection.accept().supports.clone();
    if let Err(why) = runnable(&description, &robot, &supports) {
        connection.close().await;
        return Err(GymError::Config(why));
    }
    let request_limit = connection.limits().max_message_bytes.into();
    let link = Arc::new(PairLink {
        open: tokio::sync::RwLock::new(Some(connection)),
        closing: CancellationToken::new(),
        robot,
        plays: supports.iter().any(|f| f == version::PAIR_ENV_PLAY),
        plans: supports.iter().any(|f| f == version::PAIR_ENV_CHUNK),
        request_limit,
    });
    Ok(Some(Paired {
        keep: Some(Box::new(PairKeep(Some(link.clone())))),
        link,
        description,
    }))
}

/// Whether a driver's pair settings can dial at all: its suites resolve (`RLMESH_PAIR_SUITES`
/// included) and pass the post-quantum integrity guard beside its least protection. A robot
/// session never reads them: its handshake is the classical suite whatever they say.
///
/// # Errors
/// The [`GymError`] a pair dial under them would fail with.
pub(crate) fn pair_policy(
    options: Option<&crate::lockstep::ConnectOptions>,
) -> Result<(), GymError> {
    let suites = channel::allowed_suites(options.and_then(|o| o.suites.as_ref()))?;
    let min = least(options.and_then(|o| o.min_protection))?;
    let allow = options.is_some_and(|o| o.post_quantum_integrity);
    channel::check_suite_policy(&suites, min, allow)?;
    Ok(())
}

/// The least protection a driver accepts: `explicit`, else what `RLMESH_PAIR_MIN_PROTECTION`
/// names, else integrity.
pub(crate) fn least(
    explicit: Option<crate::Protection>,
) -> Result<rlmesh_session::crypto::Security, GymError> {
    if let Some(protection) = explicit {
        return Ok(protection.security());
    }
    Ok(channel::protection_from_env(channel::MIN_PROTECTION_VAR)?
        .unwrap_or(channel::core::DEFAULT_SECURITY))
}

/// Why a driver of this build cannot step the env `description` describes one tick per request.
fn runnable(
    description: &LockstepDescription,
    robot: &ParticipantId,
    supports: &[String],
) -> Result<(), String> {
    if !description.clocks.contains(&ClockMode::Stepped) {
        let listed: Vec<&str> = description.clocks.iter().map(|c| clock_name(*c)).collect();
        return Err(format!(
            "env {robot:?} runs under the clocks [{}]; this driver steps an env, which needs the \
             stepped clock: serve it with a build of this release",
            listed.join(", ")
        ));
    }
    if description.chunk_ticks > 1 && !supports.iter().any(|f| f == version::PAIR_ENV_CHUNK) {
        return Err(format!(
            "env {robot:?} wants its actions {} at a time, and its server cannot hand them over \
             ahead: serve it with a build of this release",
            description.chunk_ticks
        ));
    }
    Ok(())
}

fn clock_name(clock: ClockMode) -> &'static str {
    match clock {
        ClockMode::Wall => "wall",
        ClockMode::Virtual => "virtual",
        ClockMode::Stepped => "stepped",
    }
}

/// Whether this machine has the key of a keyless address ([`keyed_by`]).
pub(crate) enum Keyed {
    /// It has it.
    Yes,
    /// It has none: the address names another machine, or what listens there wrote no key
    /// this user can read within [`KEY_FILE_GRACE`]. The session path says what answers there.
    Missing,
    /// Nothing listened there by the deadline.
    Expired,
}

/// How long a keyless address's server may listen before its key file is written.
const KEY_FILE_GRACE: Duration = Duration::from_millis(500);

/// Whether this machine has the key of the keyless address `session`: now, or once a server on
/// loopback that is starting writes its key file, up to `deadline`.
pub(crate) async fn keyed_by(
    session: &rlmesh_session::SessionAddress,
    deadline: tokio::time::Instant,
) -> Keyed {
    let mut listening_since = None;
    loop {
        if session.credential().is_ok() {
            return Keyed::Yes;
        }
        if !session.base.ip().is_loopback() {
            return Keyed::Missing;
        }
        let now = tokio::time::Instant::now();
        let listening = occupied(session.base).await;
        if listening && now >= *listening_since.get_or_insert(now) + KEY_FILE_GRACE {
            return Keyed::Missing;
        }
        if now >= deadline {
            return if listening {
                Keyed::Missing
            } else {
                Keyed::Expired
            };
        }
        tokio::time::sleep_until(deadline.min(tokio::time::Instant::now() + KEY_POLL)).await;
    }
}

/// How often a driver looks for the key file of a loopback server that is starting.
const KEY_POLL: Duration = Duration::from_millis(50);

#[cfg(test)]
mod tests;
