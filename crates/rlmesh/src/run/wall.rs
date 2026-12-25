//! `Model::run` on the wall clock: one robot, reached on the robot session at its address.
//! `tests/wall_safety.rs` has a test for each rule that keeps it from moving a robot when it should
//! not.

mod agree;
mod finished;
mod meaning;
mod predictor;
mod settings;
mod spec;
mod steps;
mod taken;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use rlmesh_session::SessionError;
use rlmesh_session::address::Placed;
use rlmesh_session::controller::{
    Controller, ControllerConfig, ControllerError, HandedBack, RunConfig, RunError, SendError,
};
pub use rlmesh_session::controller::{Resume, RunMode};
use rlmesh_session::spec::Projection;
pub use rlmesh_session::wire::PriorityClass as Priority;
use rlmesh_session::wire::{PartSpec, ParticipantId, ReasonCode, Role};
use tokio_util::sync::CancellationToken;

use crate::adapters::{Advisory, ModelSpec};
use crate::clock::{ClockKind, ClockSummary, Wall};
use crate::env::signals::{self, SignalScope};
use crate::lifecycle::ShutdownTrigger;
use crate::lockstep::GymError;
use crate::lockstep::robot_env::{Drives, RobotContract, dotted};
use crate::lockstep::session::LockstepAddress;
use crate::model::handler::{ModelHandler, ModelRouteSetup, ResolveOptions, RouteNeeds};
use crate::run::cadence::{CadenceDecl, EnvChunk, Replan, replan_cadence};
use crate::run::hooks::LibraryContext;
use crate::run::{RunHooks, RunResult};
use crate::{Error, Result};

pub use settings::WallRun;
pub(crate) use settings::check_clock_settings;

use predictor::{Route, WallPredictor};
use spec::Controlled;

const WAIT: Duration = Duration::from_secs(10);

const SIGNAL_POLL: Duration = Duration::from_millis(10);

#[derive(Clone, Copy)]
pub(crate) struct WallSettings {
    pub(crate) wall: Wall,
    pub(crate) duration: Option<Duration>,
    pub(crate) mode: RunMode,
    pub(crate) priority: Priority,
    pub(crate) resume: Resume,
}

pub(crate) struct WallCall<'c, 'h> {
    pub(crate) settings: WallSettings,
    pub(crate) hooks: Option<&'c mut (dyn RunHooks + 'h)>,
    pub(crate) cancelled: CancellationToken,
    pub(crate) handler: Box<dyn ModelHandler>,
    pub(crate) declared: CadenceDecl,
    pub(crate) has_chunk: Option<bool>,
    pub(crate) context: Arc<LibraryContext>,
}

pub(crate) fn env_refusal(address: &str) -> Error {
    Error::invalid_argument(format!(
        "{} serves an env, and the wall clock drives a robot: run an env on the stepped clock",
        crate::address::redact(address)
    ))
}

fn lockstep_refusal(error: GymError, address: &str) -> Error {
    match error {
        GymError::Session(SessionError::NotSession(_)) => env_refusal(address),
        other => crate::env::client::lockstep_error(other),
    }
}

struct Reached {
    placed: Placed,
    participant: rlmesh_session::Participant,
    robot: ParticipantId,
    parts: Vec<PartSpec>,
}

async fn reach(address: &str, name: &str, priority: Priority) -> Result<Reached> {
    let (located, mut placed) = LockstepAddress::place(address)
        .await
        .map_err(|e| lockstep_refusal(e, address))?;
    let robot = located.robot.clone();
    let joined = crate::lockstep::session::join(
        &located.session,
        ParticipantId::new(name).map_err(|e| Error::invalid_argument(e.to_string()))?,
        vec![Role::Controller],
        priority,
        WAIT,
    )
    .await;
    let participant = match joined {
        Ok(participant) => participant,
        Err(err) => {
            let _ = placed.close().await;
            return Err(lockstep_refusal(err, address));
        }
    };
    let declared = participant
        .wait_for("the robot's parts", WAIT, |s| {
            s.parts.iter().any(|p| p.owner == robot)
        })
        .await;
    let snapshot = match declared {
        Ok(snapshot) => snapshot,
        Err(err) => {
            let mut there: Vec<String> = participant
                .authority()
                .map(|s| s.parts.iter().map(|p| p.owner.to_string()).collect())
                .unwrap_or_default();
            there.sort();
            there.dedup();
            let _ = participant.detach().await;
            let _ = placed.close().await;
            return Err(Error::Connection(format!(
                "robot {robot} declared no parts in its session ({err}); robots there: {}",
                if there.is_empty() {
                    "none".to_string()
                } else {
                    there.join(", ")
                }
            )));
        }
    };
    let parts: Vec<PartSpec> = snapshot
        .parts
        .iter()
        .filter(|p| p.owner == robot)
        .cloned()
        .collect();
    if crate::lockstep::session::is_gym_env(&parts) {
        let _ = participant.detach().await;
        let _ = placed.close().await;
        return Err(env_refusal(address));
    }
    Ok(Reached {
        placed,
        participant,
        robot,
        parts,
    })
}

fn binding_lines(
    robot: &ParticipantId,
    contract: &RobotContract,
    reads: Option<&[Vec<String>]>,
) -> Vec<String> {
    if contract.roles.is_empty() {
        return vec![format!(
            "robot {robot}'s parts give no roles: the model reads them as they are"
        )];
    }
    let lines = contract.roles.iter().filter_map(|r| {
        let part = format!("{robot}:{} ({}", r.path, r.kind);
        match &r.mode {
            Some(mode) => Some(format!("{} commands {part}, {mode})", r.role)),
            None if !read_at(reads, &r.entry, r.field) => None,
            None => {
                let field = r.field.map(|f| format!(", field {f}")).unwrap_or_default();
                Some(format!("{} is read from {part}{field})", r.role))
            }
        }
    });
    lines.collect()
}

fn read_at(reads: Option<&[Vec<String>]>, entry: &str, field: Option<&str>) -> bool {
    reads.is_none_or(|reads| {
        reads.iter().any(|path| {
            let of = path.get(1).map(String::as_str);
            let whole = field.is_none() || of.is_none() || of == field;
            path.first().is_some_and(|e| e == entry) && whole
        })
    })
}

fn uncovered(contract: &RobotContract, parts: &[PartSpec]) -> Vec<String> {
    let gives = |p: &&PartSpec| {
        let mut roles = contract.roles.iter();
        roles.any(|r| r.mode.is_none() && r.path == p.path.as_str())
    };
    let without = parts.iter().filter(|p| !gives(p));
    without
        .map(|p| format!("{} ({})", p.path, p.kind))
        .collect()
}

fn run_error(error: RunError<Error>) -> Error {
    match error {
        RunError::Predict(error) => error,
        RunError::Send(SendError::Value(why)) => Error::invalid_argument(format!(
            "the model's actions do not fit the robot's parts: {why}"
        )),
        RunError::Send(SendError::Session(error)) => session_error(error),
        RunError::Lost(reason) => Error::Connection(match reason.code {
            ReasonCode::HostLost => "the robot's session ended: its host went away".into(),
            ReasonCode::RobotLost => "the robot was lost: its heartbeats stopped".into(),
            ReasonCode::HolderLost => "the robot's session dropped this run: nothing was heard \
                 of it for a while, as when its process or its network stands still. Start it again"
                .into(),
            _ => format!("the robot's session was lost: {reason}"),
        }),
        RunError::Rebind(why) => Error::Connection(why),
    }
}

fn session_error(error: SessionError) -> Error {
    crate::env::client::lockstep_error(GymError::Session(error))
}

fn wall_run(
    controller: &Controller,
    duration: Duration,
    clamped: u64,
    lost_steps: Option<u64>,
) -> WallRun {
    use rlmesh_session::{DropReason, SkipReason};
    let stats = controller.stats();
    // A wall-clock run reads no window of samples.
    let skips = SkipReason::ALL
        .iter()
        .filter(|reason| **reason != SkipReason::WindowGap);
    WallRun {
        duration,
        starts: stats.starts,
        completions: stats.completions,
        skipped: skips
            .map(|reason| (reason.name().to_string(), stats.skipped(*reason)))
            .collect(),
        chunks_sent: stats.chunks_sent,
        dropped: DropReason::ALL
            .iter()
            .map(|reason| (reason.name().to_string(), stats.dropped(*reason)))
            .collect(),
        refused: Default::default(),
        shadow_predictions: stats.shadow_predictions,
        clamped,
        lost_steps,
        latency_p50: stats.latency_p50,
        latency_p99: stats.latency_p99,
        latency_max: stats.latency_max,
        drifting: stats.drifting,
        parked: stats.parked,
        waited_for: controller.waited_for(),
    }
}

fn release(setup: Option<&Arc<dyn ModelRouteSetup>>, env_id: &str) {
    if let Some(setup) = setup
        && let Err(err) = crate::drive::block_on_library(setup.release_adapter(env_id))
    {
        tracing::debug!("{err}");
    }
}

pub(crate) fn wait<T>(
    cancelled: &CancellationToken,
    future: impl Future<Output = Result<T>>,
) -> Result<T> {
    crate::drive::block_on_library(async {
        let watch = async {
            loop {
                crate::drive::caller_poll();
                if cancelled.is_cancelled() {
                    return;
                }
                tokio::time::sleep(SIGNAL_POLL).await;
            }
        };
        tokio::select! {
            out = future => out,
            () = watch => Err(Error::Cancelled),
        }
    })
}

fn given_back(HandedBack { to, not_to }: &HandedBack) -> String {
    let names = |of: &[ParticipantId]| {
        let names: Vec<String> = of.iter().map(ToString::to_string).collect();
        names.join(", ")
    };
    let to = match (to.is_empty(), not_to.is_empty()) {
        (true, true) => return ", and another run may move it now".into(),
        (true, false) => String::new(),
        (false, _) => format!(" to {}, which may move it now", names(to)),
    };
    match not_to.is_empty() {
        true => to,
        false => format!(
            "{to}, but not to {0}, which this run took them from: start {0} again if it does not \
             go on by itself",
            names(not_to)
        ),
    }
}

impl Signals {
    fn at_which_it_releases(
        controller: &Arc<Controller>,
        cancelled: &CancellationToken,
        mode: RunMode,
    ) -> Self {
        let trigger = ShutdownTrigger::new();
        let is_back = CancellationToken::new();
        let scope = signals::enter_robot(trigger.clone(), is_back.clone());
        let (controller, cancelled) = (Arc::clone(controller), cancelled.clone());
        let signalled = trigger.cancelled_owned();
        let watch = crate::drive::runtime().spawn(async move {
            let _is_back = is_back.drop_guard();
            signalled.await;
            controller.stop();
            cancelled.cancel();
            if mode == RunMode::Shadow {
                return;
            }
            match controller.hand_back().await {
                Ok(back) => tracing::warn!(
                    "interrupted: the robot's parts are given back{}. A second signal ends the \
                     program",
                    given_back(&back)
                ),
                Err(err) => {
                    tracing::warn!(%err, "interrupted: giving the robot's parts back failed")
                }
            }
        });
        Self {
            trigger,
            scope: Some(scope),
            watch: Some(watch),
            told: false,
        }
    }

    /// `cancelled`: whether the run's outcome says so.
    fn run_is_over(&mut self, cancelled: bool) {
        self.told = cancelled && self.scope.as_ref().is_some_and(SignalScope::interrupted);
        self.wait_for_the_release();
    }

    fn wait_for_the_release(&mut self) {
        let Some(watch) = self.watch.take() else {
            return;
        };
        match self.trigger.reason() {
            Some(_) => _ = crate::drive::block_on_library(watch),
            None => watch.abort(),
        }
    }
}

/// Dropped only after the caller's last hook: that passes on every signal that came.
pub(crate) struct Signals {
    trigger: ShutdownTrigger,
    scope: Option<SignalScope>,
    /// On the library's own thread: a `predict` that never returns holds nothing up.
    watch: Option<tokio::task::JoinHandle<()>>,
    told: bool,
}

impl Drop for Signals {
    fn drop(&mut self) {
        self.wait_for_the_release();
        if let Some(scope) = self.scope.take() {
            let interrupted = scope.end(self.told && !std::thread::panicking());
            INTERRUPTED.set(interrupted);
        }
    }
}

async fn close(controller: Arc<Controller>, mut placed: Placed) {
    if let Err(err) = rlmesh_session::sdk::close_controller(controller).await {
        tracing::debug!("{err}");
    }
    let _ = placed.close().await;
}

thread_local! {
    static INTERRUPTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn run_was_interrupted() -> bool {
    INTERRUPTED.get()
}

type Ended = (RunResult, Result<()>, Option<Signals>);

pub(crate) fn run(call: WallCall<'_, '_>, address: &str) -> Ended {
    INTERRUPTED.set(false);
    let name = format!("model-{}", crate::lockstep::session::uuid_suffix());
    let reached = match wait(
        &call.cancelled,
        reach(address, &name, call.settings.priority),
    ) {
        Ok(reached) => reached,
        Err(err) => return (RunResult::default(), Err(err), None),
    };
    match bind(call, reached, &name) {
        Ok(bound) => drive(bound, name),
        Err(err) => (RunResult::default(), Err(err), None),
    }
}

struct Bound<'c, 'h> {
    call: WallCall<'c, 'h>,
    prepared: Prepared,
    controller: Controller,
    placed: Placed,
    advisories: Vec<Advisory>,
    taken: Option<taken::Taken>,
}

fn bind<'c, 'h>(mut call: WallCall<'c, 'h>, reached: Reached, name: &str) -> Result<Bound<'c, 'h>> {
    let Reached {
        mut placed,
        participant,
        robot,
        parts,
    } = reached;
    // From before the model is prepared, so that the robot's first report is in by the time it is.
    let taken = match call.settings.mode {
        RunMode::Shadow => None,
        RunMode::Command => {
            crate::drive::block_on_library(taken::Taken::follow(&participant, &robot))
        }
    };
    let prepared = match prepare(&robot, &parts, &mut call, name) {
        Ok(prepared) => prepared,
        Err(err) => {
            crate::drive::block_on_library(async {
                let _ = participant.detach().await;
                let _ = placed.close().await;
            });
            return Err(err);
        }
    };
    let participant = Arc::new(participant);
    let config = ControllerConfig {
        bind_timeout: WAIT,
        fixed_parts: Some(parts),
        ..ControllerConfig::default()
    };
    let bound = wait(&call.cancelled, async {
        Controller::bind(
            participant.clone(),
            &prepared.controlled.spec,
            &prepared.controlled.options,
            config,
        )
        .await
        .map_err(|err| match err {
            ControllerError::Session(err) => session_error(err),
            err @ ControllerError::Changed(_) => Error::Connection(err.to_string()),
            err => Error::invalid_argument(format!(
                "robot {robot}: its parts cannot carry this model's inputs and actions: {err}"
            )),
        })
    });
    let controller = match bound {
        Ok(controller) => controller,
        Err(err) => {
            release(prepared.setup.as_ref(), &prepared.env_id);
            crate::drive::block_on_library(async {
                if let Ok(participant) = Arc::try_unwrap(participant) {
                    let _ = participant.detach().await;
                }
                let _ = placed.close().await;
            });
            return Err(err);
        }
    };
    let mut advisories = prepared.needs.advisories.clone();
    let reads = prepared.needs.reads.as_deref();
    for line in binding_lines(&robot, &prepared.contract, reads) {
        tracing::info!(robot = %robot, "{line}");
        advisories.push(Advisory::info(line));
    }
    for line in prepared
        .unchecked
        .iter()
        .chain(&controller.binding().warnings)
    {
        tracing::warn!(robot = %robot, "{line}");
        advisories.push(Advisory::caution(line.clone()));
    }
    if let Ok(facade) = crate::EnvContract::from_wire(&prepared.contract.contract) {
        call.context.connect(facade);
    }
    call.context.set_advisories(advisories.clone());
    Ok(Bound {
        call,
        prepared,
        controller,
        placed,
        advisories,
        taken,
    })
}

fn drive(bound: Bound<'_, '_>, name: String) -> Ended {
    let Bound {
        call,
        prepared,
        controller,
        placed,
        mut advisories,
        taken,
    } = bound;
    let WallCall {
        settings,
        hooks,
        cancelled,
        mut handler,
        context,
        ..
    } = call;
    let Prepared {
        contract,
        cadence,
        native_chunk,
        controlled,
        commanded,
        env_id,
        setup,
        ..
    } = prepared;
    let route = Route {
        contract: Arc::new(contract),
        entries: controlled.entries,
        actions: controlled.actions,
        chunk: cadence.chunk,
        env_id: env_id.clone(),
        session_id: name,
    };
    let config = RunConfig {
        duration: settings.duration,
        mode: settings.mode,
        resume: settings.resume,
        hand_back: true,
        refuse_held: true,
    };
    let steps = match settings.mode {
        RunMode::Shadow => None,
        RunMode::Command => crate::drive::block_on_library(steps::Steps::follow(
            controller.participant(),
            &commanded,
            cadence.tick_hz,
        )),
    };
    let controller = Arc::new(controller);
    let cancelled = cancelled.child_token();
    let mut signals = Signals::at_which_it_releases(&controller, &cancelled, settings.mode);
    let stop = || controller.stop();
    let hooks = hooks.filter(|hooks| hooks.observes());
    let mut predictor =
        WallPredictor::new(handler.as_mut(), route, hooks, context, &stop, &cancelled);
    predictor.sent = taken.as_ref().map(taken::Taken::sent);
    let began = Instant::now();
    let ran = controller.run(&mut predictor, config);
    let elapsed = began.elapsed();
    let stop_reason = predictor.stop_reason.take();
    // The signal stops the controller, which may be through before `cancelled` is.
    let interrupted = predictor.interrupted() || signals.trigger.reason().is_some();
    let episode = predictor.episode_id();
    let outcome = match ran {
        Err(error) => Err(run_error(error)),
        Ok(()) if interrupted => Err(Error::Cancelled),
        Ok(()) => Ok(()),
    };
    let clamped = predictor.clamped;
    let lost = steps.as_ref().map(steps::Steps::lost);
    drop(steps);
    let mut wall = wall_run(&controller, elapsed, clamped, lost);
    let mut outcome = outcome;
    if let Some(taken) = taken.filter(|_| wall.chunks_sent > 0 && !interrupted) {
        let reported = crate::drive::block_on_library(taken.end());
        let (took, refused) = reported.unwrap_or((1, BTreeMap::new()));
        let why = match refused.is_empty() {
            true => "it reports neither taking nor refusing one".to_string(),
            false => format!("it refused {}", taken::words(&refused)),
        };
        if took == 0 && outcome.is_ok() {
            outcome = Err(Error::Runtime(format!(
                "the robot took none of the {} chunks this run sent, so the model never moved it: \
                 {why}",
                wall.chunks_sent
            )));
        } else if !refused.is_empty() {
            advisories.push(Advisory::caution(format!(
                "the robot did not play every chunk: {why}"
            )));
        }
        wall.refused = refused;
    }
    signals.run_is_over(matches!(outcome, Err(Error::Cancelled)));
    let forget = async move {
        if let Some(setup) = &setup
            && let Err(err) = setup
                .reset_adapter(&env_id, std::slice::from_ref(&episode))
                .await
        {
            tracing::debug!("{err}");
        }
        if let Err(err) = handler.reset_adapter(&env_id, vec![episode]).await {
            tracing::debug!("{err}");
        }
        if let Some(setup) = &setup
            && let Err(err) = setup.release_adapter(&env_id).await
        {
            tracing::debug!("{err}");
        }
    };
    if interrupted {
        // The model may still be in a predict that never returns, and would answer after it.
        crate::drive::runtime().spawn(forget);
    } else {
        crate::drive::block_on_library(forget);
    }
    crate::drive::block_on_library(close(controller, placed));
    let result = RunResult {
        episodes: Vec::new(),
        telemetry: Vec::new(),
        advisories,
        stop_reason,
        clock: Some(ClockSummary {
            kind: ClockKind::Wall,
            tick_hz: Some(cadence.tick_hz),
            tick_hz_given: cadence.tick_hz_given,
            replan_every: cadence.replan_every,
            model_chunk: native_chunk,
            env_chunk: 1,
            latency: 0,
            note: settings
                .wall
                .max_age_given()
                .map(|age| format!("a start whose inputs are older than {age:?} is skipped")),
            transport: None,
        }),
        wall: Some(wall),
    };
    (result, outcome, Some(signals))
}

struct Prepared {
    contract: RobotContract,
    cadence: spec::Cadence,
    native_chunk: Option<u32>,
    needs: RouteNeeds,
    unchecked: Vec<String>,
    controlled: Controlled,
    commanded: Vec<PartSpec>,
    env_id: String,
    setup: Option<Arc<dyn ModelRouteSetup>>,
}

fn prepare(
    robot: &ParticipantId,
    parts: &[PartSpec],
    call: &mut WallCall<'_, '_>,
    name: &str,
) -> Result<Prepared> {
    let wall = call.settings.wall;
    let shadow = matches!(call.settings.mode, RunMode::Shadow);
    let cancelled = &call.cancelled;
    let handler = call.handler.as_mut();
    let spec = match wait(cancelled, handler.drives())? {
        Drives::Spec(spec) => Some(spec),
        Drives::NoSpec => None,
        Drives::Unknown => {
            return Err(Error::invalid_argument(format!(
                "this model does not say which parts of a robot it drives, so the run commands \
                 none of robot {robot}'s: a model served by an older release or a binding that \
                 does not state its spec cannot tell. Serve it from this release, or run it in \
                 this process"
            )));
        }
    };
    let (named, whole) = agree::agree(robot, parts, spec.as_deref())?;
    let entries: Vec<(String, &PartSpec)> =
        parts.iter().map(|p| (dotted(p.path.as_str()), p)).collect();
    let commanded: Vec<&PartSpec> = entries
        .iter()
        .filter(|(entry, _)| whole.commands.iter().any(|c| c.entry == *entry))
        .map(|(_, p)| *p)
        .collect();
    let timing = spec.as_ref().and_then(|spec| spec.timing.tick_hz);
    let change = Projection::ChangeRate.name();
    let change = spec
        .as_ref()
        .is_some_and(|spec| spec.allow.iter().any(|name| name == change));
    let (tick_hz, changed) = spec::tick_rate(&wall, timing, change, robot.as_str(), &commanded)?;
    let tick_hz_given = wall.tick_hz_given().is_some();
    let replan = match wall.replan_every_span() {
        None => Replan::Model,
        Some(span) => Replan::Ticks(crate::clock::wall_ticks(span, tick_hz)?),
    };
    let replan_every = replan_cadence(
        replan,
        call.declared,
        Some(&mut *handler),
        EnvChunk::Known(1),
    );
    let replan_every = wait(cancelled, replan_every)?.unwrap_or(1);
    let env_id = crate::mint_id();
    let setup = handler.route_setup();
    let settling = Settling {
        robot,
        parts: &named,
        spec: spec.as_deref(),
        setup: setup.as_ref(),
        env_id: &env_id,
        declared: call.declared,
        has_chunk: call.has_chunk,
        cancelled,
    };
    let settled =
        settling
            .settle(whole, replan_every)
            .and_then(|(contract, needs, replan_every, chunk)| {
                let cadence = spec::Cadence {
                    tick_hz,
                    tick_hz_given,
                    replan_every,
                    chunk,
                };
                let read: Vec<(&str, &PartSpec)> = entries
                    .iter()
                    .filter(|(entry, _)| read_by(&needs, entry))
                    .map(|(entry, p)| (entry.as_str(), *p))
                    .collect();
                let paced = spec::paced(robot, &commanded, &cadence, shadow)?;
                let max_age = wall.max_age_given();
                let controlled =
                    spec::controlled(name, robot, &read, &commanded, &cadence, max_age)?;
                Ok((contract, needs, cadence, controlled, paced))
            });
    let (contract, needs, cadence, controlled, paced) = match settled {
        Ok(settled) => settled,
        Err(err) => {
            release(setup.as_ref(), &env_id);
            return Err(err);
        }
    };
    let reads = |entry: &str, field: Option<&str>| read_at(needs.reads.as_deref(), entry, field);
    let mut unchecked = agree::unproven(
        robot,
        parts,
        &contract,
        spec.as_deref(),
        reads,
        cadence.chunk,
        cadence.tick_hz,
    );
    unchecked.extend(changed.into_iter().chain(paced));
    Ok(Prepared {
        native_chunk: needs.native_chunk.or(call.declared.native_chunk),
        contract,
        cadence,
        needs,
        unchecked,
        controlled,
        commanded: commanded.into_iter().cloned().collect(),
        env_id,
        setup,
    })
}

struct Settling<'a> {
    robot: &'a ParticipantId,
    parts: &'a [PartSpec],
    spec: Option<&'a ModelSpec>,
    setup: Option<&'a Arc<dyn ModelRouteSetup>>,
    env_id: &'a str,
    declared: CadenceDecl,
    has_chunk: Option<bool>,
    cancelled: &'a CancellationToken,
}

impl Settling<'_> {
    fn resolve(&self, contract: &RobotContract, chunk: u32) -> Result<RouteNeeds> {
        let Some(setup) = self.setup else {
            return Ok(RouteNeeds::default());
        };
        let options = ResolveOptions {
            execution_horizon: chunk,
            delivers_history: true,
        };
        let resolved = setup.resolve_adapter(self.env_id, &contract.contract, options);
        let needs = wait(self.cancelled, resolved)
            .map_err(|err| hinted(err, self.robot, contract, self.parts))?;
        match &needs.history {
            Some(history) => Err(Error::invalid_argument(format!(
                "the model's inputs {} keep a window of past steps (a stacked image or a \
                 previous action), and the wall clock delivers only each input's latest \
                 sample: use a spec without them, or run the model on the stepped clock \
                 against an env",
                history.keys.join(", ")
            ))),
            None => Ok(needs),
        }
    }

    fn settle(
        &self,
        whole: RobotContract,
        mut replan_every: u32,
    ) -> Result<(RobotContract, RouteNeeds, u32, u32)> {
        let chunk_of = |native: Option<u32>| native.unwrap_or(replan_every).max(replan_every);
        let mut chunk = match self.has_chunk {
            Some(false) => 1,
            _ => chunk_of(self.declared.native_chunk),
        };
        let asked = chunk;
        let mut needs = self.resolve(&whole, chunk)?;
        if needs.chunks.or(self.has_chunk) == Some(false) {
            if replan_every > 1 {
                crate::clock::unchunked_warning(replan_every)?;
            }
            (replan_every, chunk) = (1, 1);
        } else {
            chunk = chunk_of(needs.native_chunk.or(self.declared.native_chunk));
        }
        let reads: Vec<String> = self
            .parts
            .iter()
            .map(|p| dotted(p.path.as_str()))
            .filter(|entry| read_by(&needs, entry))
            .collect();
        let reads: Vec<&str> = reads.iter().map(String::as_str).collect();
        let robot = self.robot.as_str();
        let contract = RobotContract::from_parts(robot, self.parts, self.spec, Some(&reads))
            .map_err(crate::env::client::lockstep_error)?;
        if chunk != asked || reads.len() < self.parts.len() {
            needs = self.resolve(&contract, chunk)?;
        }
        Ok((contract, needs, replan_every, chunk))
    }
}

fn read_by(needs: &RouteNeeds, entry: &str) -> bool {
    needs
        .reads
        .as_ref()
        .is_none_or(|reads| reads.iter().any(|p| p.first().is_some_and(|e| e == entry)))
}

fn hinted(
    err: Error,
    robot: &ParticipantId,
    contract: &RobotContract,
    parts: &[PartSpec],
) -> Error {
    let message = err.to_string();
    if message.contains("NO_ADAPTER") {
        return Error::adapter_resolution(format!(
            "{message}. On a robot, NO_ADAPTER turns off every check of what the model's values mean"
        ));
    }
    let missing = uncovered(contract, parts);
    if err.class() != crate::ErrorClass::AdapterResolutionError
        || !message.contains("but the env offers")
        || missing.is_empty()
    {
        return err;
    }
    Error::adapter_resolution(format!(
        "{message}; robot {robot}'s parts {} give no role: a spec reads them through \
         a custom input",
        missing.join(", ")
    ))
}
