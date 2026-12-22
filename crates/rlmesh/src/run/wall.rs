//! `Model::run` on the wall clock: one robot, reached on the robot session at its address.
//!
//! - The run joins the robot's session as a controller at its priority class, waits for the
//!   robot's parts, and builds the model's env contract from them
//!   ([`RobotContract::from_parts`]): their roles come from the table in
//!   [`part_roles`](crate::lockstep::part_roles).
//! - The model's adapter resolves against that contract through the model's own route
//!   setup, as on the stepped clock. The parts it reads become the controller's inputs, each
//!   at its latest sample and no older than the clock's `max_age`, and the only parts in the
//!   observation the model and the hooks see.
//! - The parts it commands share one grid at the clock's tick rate, and a chunk of the model's
//!   native length.
//! - The session's controller loop runs it.
//!
//! # What keeps a robot from moving when it should not
//!
//! Whatever decides where the robot moves, or how fast, is shown to match or the run is refused
//! before it takes a lease. Each rule has a test of its name in `tests/wall_safety.rs`.
//!
//! | Rule | What the run does | Where |
//! |---|---|---|
//! | `shadow` | A shadow run takes no lease and sends nothing, whatever the robot's state and whoever else runs | session `controller/run.rs` |
//! | `units` | A part's limits, declared in its own unit, reach the model in SI | `part_space::to_si` |
//! | `lease` | A chunk goes out only under the leases held before its observation was read; after a stop or a change of hands it is dropped | session `controller/run.rs` |
//! | `meaning` | A unit, gripper direction and range, frame or reference only one side states is refused, with every one that is open and the lines that would close them | `agree` |
//! | `frame` | A pose frame that differs, or that a spec has no word for, is refused by both names | `agree` |
//! | `changed` | A robot that comes back with its parts declared differently ends the run | session `controller/rebind.rs` |
//! | `rate` | A model that answers several actions per predict needs `tick_hz` | `Settling::settle` |
//! | `held` | A part someone of the same or a higher class holds refuses the run by name; it never waits its turn | session `controller/run.rs` |
//! | `hand back` | As the run ends, each part goes back to whoever it was taken from, and the others are free | session `controller/parking.rs` |
//! | `all or none` | A start needs the lease of every part the run commands; one taken by a higher class stops it on all | session `controller/leases.rs` |
//! | `finite` | A NaN or an infinity anywhere in an action drops the chunk for every part | session `controller/run.rs` |
//! | `class` | A run is never of the `safety` class | `run_route` |
//! | `seen` | The hooks see only what the model reads | `Settling::settle` |
//!
//! What nothing can check is said before the lease: joints whose order the spec does not name,
//! and a model without a spec.

mod agree;
mod predictor;
mod settings;
mod spec;
#[cfg(test)]
mod tests;

use std::sync::Arc;
use std::time::{Duration, Instant};

use rlmesh_session::SessionError;
use rlmesh_session::address::Placed;
use rlmesh_session::controller::{
    Controller, ControllerConfig, ControllerError, RunConfig, RunError, SendError,
};
pub use rlmesh_session::controller::{Resume, RunMode};
pub use rlmesh_session::wire::PriorityClass as Priority;
use rlmesh_session::wire::{PartSpec, ParticipantId, ReasonCode, RobotClock, Role};
use tokio_util::sync::CancellationToken;

use crate::adapters::{Advisory, ModelSpec};
use crate::clock::{ClockKind, ClockSummary, Wall};
use crate::lockstep::GymError;
use crate::lockstep::robot_env::{Drives, RobotContract};
use crate::lockstep::session::LockstepAddress;
use crate::lockstep::view::dotted;
use crate::model::handler::{ModelHandler, ModelRouteSetup, ResolveOptions, RouteNeeds};
use crate::run::cadence::{CadenceDecl, EnvChunk, Replan, replan_cadence};
use crate::run::hooks::LibraryContext;
use crate::run::{RunHooks, RunResult};
use crate::{Error, Result};

pub use settings::WallRun;
pub(crate) use settings::check_clock_settings;

use predictor::{Route, WallPredictor};
use spec::Controlled;

/// How long a wall-clock run waits for its robot's session, its parts and its binding.
const WAIT: Duration = Duration::from_secs(10);

/// How often a wait checks for a signal or a cancel.
const SIGNAL_POLL: Duration = Duration::from_millis(10);

/// The settings of a wall-clock run.
#[derive(Clone, Copy)]
pub(crate) struct WallSettings {
    pub(crate) wall: Wall,
    pub(crate) duration: Option<Duration>,
    pub(crate) mode: RunMode,
    pub(crate) priority: Priority,
    pub(crate) resume: Resume,
}

/// What a wall-clock run is given.
pub(crate) struct WallCall<'c, 'h> {
    pub(crate) settings: WallSettings,
    pub(crate) hooks: Option<&'c mut (dyn RunHooks + 'h)>,
    pub(crate) cancelled: CancellationToken,
    pub(crate) handler: Box<dyn ModelHandler>,
    pub(crate) declared: CadenceDecl,
    pub(crate) has_chunk: Option<bool>,
    pub(crate) context: Arc<LibraryContext>,
}

/// The refusal of an env's address on the wall clock.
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

/// The robot at an address, its session joined and its parts declared.
struct Reached {
    placed: Placed,
    participant: rlmesh_session::Participant,
    robot: ParticipantId,
    parts: Vec<PartSpec>,
}

async fn reach(address: &str, name: &str, priority: Priority) -> Result<Reached> {
    let (located, mut placed) = LockstepAddress::place(address, true)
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
    let lockstep = snapshot
        .roster
        .iter()
        .any(|p| p.id == robot && p.clock() == RobotClock::Lockstep);
    if lockstep || crate::lockstep::session::is_gym_env(&parts) {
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

/// Which part gives each role the model reads, and which part each action role commands: one
/// line each. `reads` is `None` when the model reads every part.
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
    let read = |entry: &str, field: Option<&str>| {
        reads.is_none_or(|reads| {
            reads.iter().any(|path| {
                let of = path.get(1).map(String::as_str);
                path.first().is_some_and(|e| e == entry) && (field.is_none() || of == field)
            })
        })
    };
    let lines = contract.roles.iter().filter_map(|r| {
        let part = format!("{robot}:{} ({}", r.path, r.kind);
        match &r.mode {
            Some(mode) => Some(format!("{} commands {part}, {mode})", r.role)),
            None if !read(&r.entry, r.field) => None,
            None => {
                let field = r.field.map(|f| format!(", field {f}")).unwrap_or_default();
                Some(format!("{} is read from {part}{field})", r.role))
            }
        }
    });
    lines.collect()
}

/// The robot's observed parts no role covers, for the refusal of a spec that asks for a role.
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
            _ => format!("the robot's session was lost: {reason}"),
        }),
        RunError::Rebind(why) => Error::Connection(why),
    }
}

fn session_error(error: SessionError) -> Error {
    crate::env::client::lockstep_error(GymError::Session(error))
}

fn wall_run(controller: &Controller, duration: Duration) -> WallRun {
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
        shadow_predictions: stats.shadow_predictions,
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

/// Drives `future` on the calling thread, polling the caller's signals: `Err(Cancelled)` once
/// the run is cancelled, with the future dropped.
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

async fn close(controller: Controller, mut placed: Placed) {
    if let Err(err) = rlmesh_session::sdk::close_controller(Arc::new(controller)).await {
        tracing::debug!("{err}");
    }
    let _ = placed.close().await;
}

/// Runs `call`'s model against the robot at `address` (see the module docs): what the run
/// counted, and how it ended. Blocks the calling thread.
pub(crate) fn run(call: WallCall<'_, '_>, address: &str) -> (RunResult, Result<()>) {
    let name = format!("model-{}", crate::lockstep::session::uuid_suffix());
    let reached = match wait(
        &call.cancelled,
        reach(address, &name, call.settings.priority),
    ) {
        Ok(reached) => reached,
        Err(err) => return (RunResult::default(), Err(err)),
    };
    match bind(call, reached, &name) {
        Ok(bound) => drive(bound, name),
        Err(err) => (RunResult::default(), Err(err)),
    }
}

/// A model bound to its robot, no lease taken yet.
struct Bound<'c, 'h> {
    call: WallCall<'c, 'h>,
    prepared: Prepared,
    controller: Controller,
    placed: Placed,
    advisories: Vec<Advisory>,
}

fn bind<'c, 'h>(mut call: WallCall<'c, 'h>, reached: Reached, name: &str) -> Result<Bound<'c, 'h>> {
    let Reached {
        mut placed,
        participant,
        robot,
        parts,
    } = reached;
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
        fixed_parts: true,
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
    for line in &prepared.unchecked {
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
    })
}

fn drive(bound: Bound<'_, '_>, name: String) -> (RunResult, Result<()>) {
    let Bound {
        call,
        prepared,
        controller,
        placed,
        advisories,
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
    let stop = || controller.stop();
    let hooks = hooks.filter(|hooks| hooks.observes());
    let mut predictor =
        WallPredictor::new(handler.as_mut(), route, hooks, context, &stop, &cancelled);
    let began = Instant::now();
    let ran = controller.run(&mut predictor, config);
    let elapsed = began.elapsed();
    let stop_reason = predictor.stop_reason.take();
    let interrupted = predictor.interrupted();
    let episode = predictor.episode_id();
    let outcome = match ran {
        Err(error) => Err(run_error(error)),
        Ok(()) if interrupted => Err(Error::Cancelled),
        Ok(()) => Ok(()),
    };
    let wall = wall_run(&controller, elapsed);
    crate::drive::block_on_library(async {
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
    });
    release(setup.as_ref(), &env_id);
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
    (result, outcome)
}

/// What a wall-clock run settles before it binds.
struct Prepared {
    contract: RobotContract,
    cadence: spec::Cadence,
    /// The most actions one predict returns, when the model says.
    native_chunk: Option<u32>,
    needs: RouteNeeds,
    /// What nothing can check, to say before the run takes the robot.
    unchecked: Vec<String>,
    controlled: Controlled,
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
    let whole = RobotContract::from_parts(robot.as_str(), parts, spec.as_deref(), None)
        .map_err(crate::env::client::lockstep_error)?;
    let unchecked = agree::agree(robot, parts, &whole, spec.as_deref())?;
    let entries: Vec<(String, &PartSpec)> =
        parts.iter().map(|p| (dotted(p.path.as_str()), p)).collect();
    let commanded: Vec<&PartSpec> = entries
        .iter()
        .filter(|(entry, _)| whole.commands.iter().any(|c| c.entry == *entry))
        .map(|(_, p)| *p)
        .collect();
    let (tick_hz, tick_hz_given) = spec::tick_rate(&wall, robot.as_str(), &commanded)?;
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
        parts,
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
                if chunk > 1 && !tick_hz_given {
                    return Err(Error::invalid_argument(format!(
                        "this model answers {chunk} actions per predict, and nothing says how far \
                     apart they are: the clock gives no tick_hz, and a spec has no field for it. \
                     Robot {robot} takes commands at {tick_hz} Hz, which is its rate and not the \
                     model's. Give the clock's tick_hz: the rate the model was trained to act at"
                    )));
                }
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
                let max_age = wall.max_age_given();
                let controlled =
                    spec::controlled(name, robot, &read, &commanded, &cadence, max_age)?;
                Ok((contract, needs, cadence, controlled))
            });
    let (contract, needs, cadence, controlled) = match settled {
        Ok(settled) => settled,
        Err(err) => {
            release(setup.as_ref(), &env_id);
            return Err(err);
        }
    };
    Ok(Prepared {
        native_chunk: needs.native_chunk.or(call.declared.native_chunk),
        contract,
        cadence,
        needs,
        unchecked,
        controlled,
        env_id,
        setup,
    })
}

/// What [`settle`](Self::settle) resolves a model's adapter with.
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

    /// Resolves the model's adapter against `whole`: what the route needs, the ticks between
    /// starts and the actions in a chunk. The model is asked for its whole native chunk, so the
    /// robot still has actions to play while the next chunk is predicted. The contract comes
    /// back with only the parts the adapter reads, so nothing sees a part whose sample is not
    /// there.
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

/// Whether a route reads the observation entry `entry`.
fn read_by(needs: &RouteNeeds, entry: &str) -> bool {
    needs
        .reads
        .as_ref()
        .is_none_or(|reads| reads.iter().any(|p| p.first().is_some_and(|e| e == entry)))
}

/// A refused resolve, with the robot's parts no role covers when it is a role that is missing.
fn hinted(
    err: Error,
    robot: &ParticipantId,
    contract: &RobotContract,
    parts: &[PartSpec],
) -> Error {
    let message = err.to_string();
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
