use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use rlmesh_session::SessionError;
use rlmesh_session::address::Address;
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
use crate::lockstep::session::{GYM_HZ, ServeOptions, env_info, uuid_suffix};
use crate::lockstep::stop;

mod admit;

/// Set to `1`, a run's in-process env is served and dialled on loopback: tests keep the wire
/// exercised.
#[doc(hidden)]
pub const IN_PROCESS_WIRE_VAR: &str = "RLMESH_IN_PROCESS_WIRE";

fn flag(var: &str) -> bool {
    matches!(
        std::env::var(var).as_deref().map(str::trim),
        Ok("1" | "true" | "yes")
    )
}

#[doc(hidden)]
pub fn in_process_wire() -> bool {
    flag(IN_PROCESS_WIRE_VAR)
}

#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EnvPathCounts {
    pub listens: u64,
    pub dials: u64,
    pub direct: u64,
}

static LISTENS: AtomicU64 = AtomicU64::new(0);
static DIALS: AtomicU64 = AtomicU64::new(0);
static DIRECT: AtomicU64 = AtomicU64::new(0);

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

#[derive(Clone)]
enum Phase {
    Binding,
    Serving(Ready),
    Stopped,
}

type ReadyRx = watch::Receiver<Phase>;
type ReadyTx = watch::Sender<Phase>;

const STOP_TIMEOUT: Duration = Duration::from_secs(5);

const CLOSE_GRACE: Duration = Duration::from_secs(1);

/// Never dialled.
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

/// Past it the oldest goes: a run whose setup failed before binding may never give its own back.
const RESERVED_AT_MOST: usize = 1024;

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

#[doc(hidden)]
pub fn reserved_in_process() -> usize {
    lock_in_process().reserved.len()
}

/// Only the exact keyless placeholder host, so no other address ever reaches a local env.
fn in_process_key(address: &Address) -> Option<String> {
    let host = address.host.as_ref()?.to_string();
    if host != IN_PROCESS_HOST || address.key.is_some() {
        return None;
    }
    let session = address.session.as_deref()?;
    let name = address.participant.as_deref()?;
    Some(format!("{session}/{name}"))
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

fn in_process_slot(address: &str) -> Option<Arc<Slot>> {
    let address = Address::participant(address).ok()?;
    let key = in_process_key(&address)?;
    lock_in_process().bound.get(&key).cloned()
}

pub enum EnvBinding {
    Pair(Box<PairServer>),
    InProcess(Box<InProcessServer>),
}

impl std::fmt::Debug for EnvBinding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Pair(server) => f
                .debug_tuple("Pair")
                .field(&rlmesh_session::address::redact(&server.invite))
                .finish(),
            Self::InProcess(server) => f.debug_tuple("InProcess").field(&server.address).finish(),
        }
    }
}

pub struct PairServer {
    serving: Arc<Serving>,
    shared: Arc<PairShared>,
    ready: ReadyTx,
    robot: ParticipantId,
    invite: String,
}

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

pub async fn bind_env(address: &str) -> Result<EnvBinding, GymError> {
    bind_env_with(address, &crate::ServeOptions::default()).await
}

pub async fn bind_env_with(
    address: &str,
    serve: &crate::ServeOptions,
) -> Result<EnvBinding, GymError> {
    let parsed = Address::participant(address).map_err(config)?;
    let robot =
        ParticipantId::new(parsed.participant.clone().unwrap_or_default()).map_err(config)?;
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
        serving: Arc::new(serving),
        shared,
        ready,
        robot,
        invite,
    })))
}

impl EnvBinding {
    pub fn pair_suites(&self) -> Option<rlmesh_session::crypto::Suites> {
        match self {
            Self::Pair(server) => Some(server.serving.config().suites),
            Self::InProcess(_) => None,
        }
    }

    pub fn address(&self) -> String {
        match self {
            Self::Pair(server) => server.invite.clone(),
            Self::InProcess(server) => server.address.clone(),
        }
    }

    pub async fn close(self) {
        match self {
            Self::Pair(server) => close_serving(server.serving).await,
            Self::InProcess(_) => {}
        }
    }

    pub async fn serve(
        self,
        env: Arc<dyn Served>,
        options: ServeOptions,
        shutdown: CancellationToken,
    ) -> Result<(), GymError> {
        match self {
            Self::Pair(server) => {
                let PairServer {
                    serving,
                    shared,
                    ready,
                    robot,
                    invite,
                } = *server;
                let served = serve_ready(&ready, &robot, env, &options, &shutdown).await;
                // Held until its calls have drained: the channel's own handle to it is weak.
                let _handler = match served {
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
                let drained = stop::drain(
                    shared.admission.until_idle(),
                    busy,
                    serving.flush(deadline),
                    deadline,
                )
                .await;
                stop::by(deadline + CLOSE_GRACE, close_serving(serving)).await;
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
                drop((handler, server));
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

/// Channel ids go in declaration order, as a session host assigns them.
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

async fn stream(
    handler: &dyn LockstepHandler,
    play: rlmesh_session::wire::LockstepPlay,
    answers: &mut Answers,
) -> Result<LockstepResult, GymError> {
    let cancel = answers.token();
    let ticks = handler.play(play, &mut Streamed(answers), &cancel).await?;
    Ok(LockstepResult::Ticks(Box::new(ticks)))
}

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

struct PairEnv(Arc<PairShared>);

struct PairShared {
    ready: ReadyRx,
    admission: Arc<admit::Admission>,
    describes: AtomicU64,
    abandoned: watch::Sender<u64>,
    resets: Mutex<Resets>,
}

/// A lane steps only after a reset on the newest connection: another client, a lost step or a
/// failed reset may have left it in the middle of an episode.
#[derive(Default)]
struct Resets {
    generation: u32,
    /// Whether the lanes not in `apart` were reset.
    every: bool,
    apart: HashSet<u32>,
}

impl Resets {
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

/// Taken out of the operation before any await, so a step's task is sized for a step.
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
    let reply = timed(handler.handle(request), arrived).await?;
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

    /// `None` runs alone.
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

    /// Takes the work: a borrow would keep the calling task's copy while it runs.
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

    /// Cleared first: a reset that fails halfway leaves its lanes refused.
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
        // Sent before the ticket ends, so a stopping server that waits for an idle queue has every
        // answer.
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
        // A run ends at its first refusal, so this follows the steps other lanes are still in, as
        // an answer: a refusal of the channel's own may overtake them.
        self.admission.until_idle().await;
        answers.finish(Ok(Answer::Env(LockstepResponse {
            request_id: 0,
            result: failure(&GymError::Stopped),
        })));
    }
}

impl channel::Handler for PairEnv {
    /// Takes the ticket in the server's dispatch, so calls queue in the order they arrive.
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

#[doc(hidden)]
#[derive(Clone)]
pub struct PairProbe {
    serving: Weak<Serving>,
    shared: Arc<PairShared>,
}

impl PairProbe {
    pub fn stats(&self) -> Option<channel::ServingStats> {
        self.serving.upgrade().map(|serving| serving.stats())
    }

    pub fn live(&self) -> Vec<u32> {
        self.serving
            .upgrade()
            .map(|serving| serving.live())
            .unwrap_or_default()
    }

    pub fn client(&self, generation: u32) -> Option<ParticipantId> {
        self.serving
            .upgrade()
            .and_then(|serving| serving.client(generation))
    }

    pub fn port(&self) -> Option<u16> {
        self.serving
            .upgrade()
            .and_then(|serving| serving.address().map(|address| address.base.port()))
    }

    pub fn describes(&self) -> u64 {
        self.shared.describes.load(Ordering::Relaxed)
    }

    pub fn abandoned(&self) -> u64 {
        *self.shared.abandoned.borrow()
    }

    pub async fn until_abandoned(&self, count: u64) {
        let mut abandoned = self.shared.abandoned.subscribe();
        let _ = abandoned.wait_for(|n| *n >= count).await;
    }

    pub async fn until_calls(&self, count: usize) {
        self.shared.admission.until(|n| n >= count).await;
    }

    /// True once it stopped serving.
    pub async fn settled(&self, within: std::time::Duration) -> bool {
        match self.serving.upgrade() {
            Some(serving) => serving.flush(tokio::time::Instant::now() + within).await,
            None => true,
        }
    }
}

impl EnvBinding {
    #[doc(hidden)]
    pub fn pair_probe(&self) -> Option<PairProbe> {
        match self {
            Self::Pair(server) => Some(PairProbe {
                serving: Arc::downgrade(&server.serving),
                shared: server.shared.clone(),
            }),
            Self::InProcess(_) => None,
        }
    }
}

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

fn bound(timeout: Option<Duration>) -> Duration {
    timeout.unwrap_or(crate::lockstep::exchange::DEFAULT_TIMEOUT)
}

impl PairLink {
    /// `timeout` includes the wait for the link. It is the only bound on an env call that hangs
    /// while its server lives.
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

/// Closes on the library's runtime, so a release that is itself cancelled still closes the link.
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

/// Once the hold ends, it and every clone of it refuse to call the env.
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

pub(crate) struct Paired {
    pub(crate) link: Arc<dyn LockstepLink>,
    pub(crate) keep: Option<Box<dyn Keep>>,
    pub(crate) description: LockstepDescription,
}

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

/// A dial under the name of a live connection supersedes it, so only a caller that names itself
/// takes an env over.
pub(crate) async fn reach(
    address: &str,
    id: Option<&str>,
    timeout: Duration,
    ride: bool,
    options: Option<&crate::lockstep::ConnectOptions>,
) -> Result<Paired, GymError> {
    let min_security = least(options.and_then(|o| o.min_protection))?;
    let suites = options.and_then(|o| o.suites.clone());
    let post_quantum_integrity = options.is_some_and(|o| o.post_quantum_integrity);
    if let Some(slot) = in_process_slot(address) {
        return reach_in_process(slot, timeout).await;
    }
    let deadline = tokio::time::Instant::now() + timeout;
    let parsed = Address::participant(address).map_err(config)?;
    if parsed.key.is_none()
        && let Ok(session) = parsed.joining()
    {
        match keyed_by(&session, deadline).await {
            Keyed::Yes | Keyed::Missing => {}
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
            Err(channel::Error::NotChannel(_)) => {
                return Err(GymError::Config(format!(
                    "{} is a robot session, and the stepped clock runs an env: drive a robot with \
                     Model.run on the wall clock",
                    rlmesh_session::address::redact(address)
                )));
            }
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
    Ok(Paired {
        keep: Some(Box::new(PairKeep(Some(link.clone())))),
        link,
        description,
    })
}

pub(crate) fn least(
    explicit: Option<crate::Protection>,
) -> Result<rlmesh_session::crypto::Security, GymError> {
    if let Some(protection) = explicit {
        return Ok(protection.security());
    }
    Ok(channel::protection_from_env(channel::MIN_PROTECTION_VAR)?
        .unwrap_or(channel::core::DEFAULT_SECURITY))
}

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

pub(crate) enum Keyed {
    Yes,
    /// Another machine's key, or none this user can read in time: the dial says what is missing.
    Missing,
    Expired,
}

/// A server listens before its key file is written.
const KEY_FILE_GRACE: Duration = Duration::from_millis(500);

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

const KEY_POLL: Duration = Duration::from_millis(50);

#[cfg(test)]
mod tests;
