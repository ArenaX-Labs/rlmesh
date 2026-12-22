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
//! - The run commands, and leases, only the parts the model's spec drives, picked by its
//!   output roles; a model without a spec drives every commandable part. They share one grid
//!   at the clock's tick rate, and a chunk of the model's native length. The other parts are
//!   left to another controller, or to their own safe behaviour.
//! - The run states which part gave each role before it takes a lease: one log line per role,
//!   and an info advisory on the result.
//! - The session's controller loop runs it: it takes the leases once the inputs are warm, again
//!   after a lapse, a disarm or a re-arm, parks parts a higher class takes, and hands the parts
//!   it took from a lower class back when the run ends, unless it failed.

mod predictor;
mod settings;
mod spec;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use rlmesh_session::SessionError;
use rlmesh_session::address::Placed;
use rlmesh_session::controller::{
    Controller, ControllerConfig, Resume as SessionResume, RunConfig, RunError,
    RunMode as SessionMode,
};
use rlmesh_session::wire::{PartSpec, ParticipantId, PriorityClass, RobotClock, Role};
use tokio_util::sync::CancellationToken;

use crate::adapters::Advisory;
use crate::clock::{ClockKind, ClockSummary, Wall};
use crate::lockstep::GymError;
use crate::lockstep::part_roles as roles;
use crate::lockstep::robot_env::{ActionTargets, Drives, RobotContract};
use crate::lockstep::session::LockstepAddress;
use crate::lockstep::view::dotted;
use crate::model::handler::{ModelHandler, ModelRouteSetup, ResolveOptions, RouteNeeds};
use crate::run::cadence::{CadenceDecl, EnvChunk, Replan, replan_cadence};
use crate::run::hooks::LibraryContext;
use crate::run::{RunHooks, RunResult};
use crate::{Error, Result};

pub use settings::{Priority, Resume, RunMode, WallRun};
pub(crate) use settings::{SetSettings, check_clock_settings};

use predictor::{Route, Source, WallPredictor};

/// How long a wall-clock run waits for its robot's session, its parts and its binding.
const WAIT: Duration = Duration::from_secs(10);

/// How often a wait checks for a signal or a cancel.
const SIGNAL_POLL: Duration = Duration::from_millis(10);

/// What a wall-clock run is given.
pub(crate) struct WallCall<'c, 'h> {
    pub(crate) wall: Wall,
    pub(crate) duration: Option<Duration>,
    pub(crate) mode: RunMode,
    pub(crate) priority: Priority,
    pub(crate) resume: Resume,
    pub(crate) hooks: Option<&'c mut (dyn RunHooks + 'h)>,
    pub(crate) cancelled: CancellationToken,
    pub(crate) handler: Box<dyn ModelHandler>,
    pub(crate) declared: CadenceDecl,
    pub(crate) has_chunk: Option<bool>,
    pub(crate) context: Arc<LibraryContext>,
}

fn class(priority: Priority) -> PriorityClass {
    match priority {
        Priority::Scripted => PriorityClass::Scripted,
        Priority::Model => PriorityClass::Model,
        Priority::Operator => PriorityClass::Operator,
        Priority::Safety => PriorityClass::Safety,
    }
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
        class(priority),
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

fn role_of(leaf: &rlmesh_adapters::v1::ObsLeaf) -> Option<String> {
    match leaf {
        rlmesh_adapters::v1::ObsLeaf::Image(t) => Some(t.role.clone()),
        rlmesh_adapters::v1::ObsLeaf::State(t) => Some(t.role.clone()),
        rlmesh_adapters::v1::ObsLeaf::Text(t) => Some(t.role.clone()),
        _ => None,
    }
}

/// The roles under one observation entry: one leaf, a field's leaf, or every field's.
fn entry_roles(
    node: Option<&rlmesh_adapters::v1::ObsNode>,
    field: Option<&str>,
) -> Vec<(Option<String>, String)> {
    use rlmesh_adapters::v1::ObsNode;
    match (node, field) {
        (Some(ObsNode::Leaf(leaf)), _) => role_of(leaf).map(|r| (None, r)).into_iter().collect(),
        (Some(ObsNode::Dict(fields)), Some(field)) => match fields.get(field) {
            Some(ObsNode::Leaf(leaf)) => role_of(leaf)
                .map(|r| (Some(field.to_string()), r))
                .into_iter()
                .collect(),
            _ => Vec::new(),
        },
        (Some(ObsNode::Dict(fields)), None) => fields
            .iter()
            .filter_map(|(name, node)| match node {
                ObsNode::Leaf(leaf) => role_of(leaf).map(|r| (Some(name.clone()), r)),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// One role a run bound to a part.
struct BoundRole {
    text: String,
    /// An end-effector role from a pose that is not at an end effector's path: another pose,
    /// such as a base's odometry, binds there too.
    doubtful: bool,
}

fn bound_role(text: String, part: &PartSpec) -> BoundRole {
    let path = part.path.as_str();
    let at_tcp = path.rsplit('/').next() == Some(roles::TCP);
    BoundRole {
        text,
        doubtful: part.kind == "pose" && !at_tcp,
    }
}

/// Which observed part gave each role the model reads, and which part each action role
/// commands: one line each. `reads` is `None` when the model reads every part.
fn binding_lines(
    robot: &ParticipantId,
    contract: &RobotContract,
    parts: &[PartSpec],
    reads: Option<&[Vec<String>]>,
) -> Vec<BoundRole> {
    let Some(tags) = crate::lockstep::map::contract_tags(&contract.contract) else {
        return vec![BoundRole {
            text: format!("robot {robot}'s parts give no roles: the model reads them as they are"),
            doubtful: false,
        }];
    };
    let part_at = |entry: &str| parts.iter().find(|p| dotted(p.path.as_str()) == entry);
    let rlmesh_adapters::v1::ObsNode::Dict(entries) = &tags.observation else {
        return Vec::new();
    };
    let read: Vec<(String, Option<String>)> = match reads {
        Some(reads) => reads
            .iter()
            .filter_map(|path| Some((path.first()?.clone(), path.get(1).cloned())))
            .collect(),
        None => entries.keys().map(|entry| (entry.clone(), None)).collect(),
    };
    let mut lines = Vec::new();
    for (entry, field) in &read {
        let Some(part) = part_at(entry) else {
            continue;
        };
        for (field, role) in entry_roles(entries.get(entry), field.as_deref()) {
            let field = field.map(|f| format!(", field {f}")).unwrap_or_default();
            let text = format!(
                "{role} is read from {robot}:{} ({}{field})",
                part.path, part.kind
            );
            lines.push(bound_role(text, part));
        }
    }
    let mut commands = contract.commands.iter().map(|c| {
        let len: usize = c.fields.iter().map(|f| f.len).sum();
        (c.entry.as_str(), len)
    });
    let mut current = commands.next();
    let mut used = 0;
    for component in &tags.action.components {
        let Some((entry, len)) = current else {
            break;
        };
        if let (Some(role), Some(part)) = (&component.role, part_at(entry)) {
            let text = format!(
                "{role} commands {robot}:{} ({}, {})",
                part.path,
                part.kind,
                part.command.as_ref().map_or("", |c| c.mode.as_str())
            );
            lines.push(bound_role(text, part));
        }
        used += component.dim as usize;
        if used >= len {
            used = 0;
            current = commands.next();
        }
    }
    lines
}

/// The robot's observed parts no role covers, for the refusal of a spec that asks for a role.
fn uncovered(contract: &RobotContract, parts: &[PartSpec]) -> Vec<String> {
    let tagged: Vec<String> = crate::lockstep::map::contract_tags(&contract.contract)
        .map(|tags| match tags.observation {
            rlmesh_adapters::v1::ObsNode::Dict(entries) => entries.into_keys().collect(),
            _ => Vec::new(),
        })
        .unwrap_or_default();
    parts
        .iter()
        .filter(|p| !tagged.contains(&dotted(p.path.as_str())))
        .map(|p| format!("{} ({})", p.path, p.kind))
        .collect()
}

fn run_error(error: RunError<Error>) -> Error {
    match error {
        RunError::Predict(error) => error,
        RunError::Send(error) => Error::invalid_argument(format!(
            "the model's actions do not fit the robot's parts: {error}"
        )),
        RunError::Lost(reason) => {
            Error::Connection(format!("the robot's session was lost: {reason:?}"))
        }
        RunError::Rebind(why) => Error::invalid_argument(why),
    }
}

fn wall_run(stats: &rlmesh_session::RunStats, duration: Duration, period: Duration) -> WallRun {
    use rlmesh_session::SkipReason;
    let skipped: BTreeMap<String, u64> = SkipReason::ALL
        .iter()
        .map(|reason| (reason.name().to_string(), stats.skipped(*reason)))
        .collect();
    let parked = u32::try_from(stats.skipped(SkipReason::Parked)).unwrap_or(u32::MAX);
    WallRun {
        duration,
        starts: stats.starts,
        completions: stats.completions,
        skipped,
        chunks_sent: stats.chunks_sent,
        shadow_predictions: stats.shadow_predictions,
        send_errors: stats.send_errors,
        latency_p50: stats.latency_p50,
        latency_p99: stats.latency_p99,
        latency_max: stats.latency_max,
        drifting: stats.drifting,
        parked: period * parked,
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
    let reached = match wait(&call.cancelled, reach(address, &name, call.priority)) {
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
        .map_err(|err| {
            Error::invalid_argument(format!(
                "robot {robot}: its parts cannot carry this model's inputs and actions: {err}"
            ))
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
    for line in binding_lines(&robot, &prepared.contract, &parts, reads) {
        if line.doubtful {
            let text = format!(
                "{}: its path does not end in {}, so check that it is the end effector's pose",
                line.text,
                roles::TCP
            );
            tracing::warn!(robot = %robot, "{text}");
            advisories.push(Advisory::caution(text));
        } else {
            tracing::info!(robot = %robot, "{}", line.text);
            advisories.push(Advisory::info(line.text));
        }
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
        wall,
        duration,
        mode,
        resume,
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
    let mut config = RunConfig::default()
        .mode(match mode {
            RunMode::Command => SessionMode::Command,
            RunMode::Shadow => SessionMode::Shadow,
        })
        .resume(match resume {
            Resume::Manual => SessionResume::Manual,
            Resume::Auto => SessionResume::Auto,
        })
        .hand_back(true);
    config.duration = duration;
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
    let stats = controller.stats();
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
            note: wall
                .max_age_given()
                .map(|age| format!("a start whose inputs are older than {age:?} is skipped")),
            transport: None,
        }),
        wall: Some(wall_run(&stats, elapsed, cadence.replan_period())),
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
    controlled: Controlled,
    env_id: String,
    setup: Option<Arc<dyn ModelRouteSetup>>,
}

/// The controller spec and bind options, where each observed entry comes from, and each
/// action's commanded entry.
struct Controlled {
    spec: rlmesh_session::spec::ControllerSpec,
    options: rlmesh_session::spec::RunOptions,
    entries: Vec<Source>,
    actions: Vec<(String, String)>,
}

fn prepare(
    robot: &ParticipantId,
    parts: &[PartSpec],
    call: &mut WallCall<'_, '_>,
    name: &str,
) -> Result<Prepared> {
    let WallCall {
        wall,
        handler,
        declared,
        has_chunk,
        cancelled,
        ..
    } = call;
    let targets = match wait(cancelled, handler.drives())? {
        Drives::Spec(targets) => Some(targets),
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
    let whole = RobotContract::from_parts(robot.as_str(), parts, targets.as_ref(), None)
        .map_err(crate::env::client::lockstep_error)?;
    let entries: Vec<(String, &PartSpec)> =
        parts.iter().map(|p| (dotted(p.path.as_str()), p)).collect();
    let commanded: Vec<(&str, &PartSpec)> = entries
        .iter()
        .filter(|(entry, _)| whole.commands.iter().any(|c| c.entry == *entry))
        .map(|(entry, p)| (entry.as_str(), *p))
        .collect();
    let commanded_parts: Vec<&PartSpec> = commanded.iter().map(|(_, p)| *p).collect();
    let (tick_hz, tick_hz_given) = spec::tick_rate(wall, robot.as_str(), &commanded_parts)?;
    let replan = match wall.replan_every_span() {
        None => Replan::Model,
        Some(span) => Replan::Ticks(spec::ticks(span, tick_hz)?),
    };
    let replan_every = wait(
        cancelled,
        replan_cadence(
            replan,
            *declared,
            Some(handler.as_mut()),
            EnvChunk::Known(1),
        ),
    )?
    .unwrap_or(1);
    let env_id = crate::mint_id();
    let setup = handler.route_setup();
    let settled = settle(
        robot,
        parts,
        whole,
        targets.as_ref(),
        setup.as_ref(),
        &env_id,
        replan_every,
        *declared,
        *has_chunk,
        cancelled,
    )
    .and_then(|(contract, needs, replan_every, chunk)| {
        let cadence = spec::Cadence {
            tick_hz,
            tick_hz_given,
            replan_every,
            chunk,
        };
        let period = cadence.replan_period();
        if let Some(age) = wall.max_age_given().filter(|age| *age < period) {
            return Err(Error::invalid_argument(format!(
                "max_age {age:?} is shorter than the {period:?} between starts (every \
                 {replan_every} ticks at {tick_hz} Hz): the robot sends each input once per \
                 start, so give max_age at least that"
            )));
        }
        let read: Vec<(&str, &PartSpec)> = entries
            .iter()
            .filter(|(entry, _)| read_by(&needs, entry))
            .map(|(entry, p)| (entry.as_str(), *p))
            .collect();
        let controlled = spec::controlled(
            name,
            robot,
            &read,
            &commanded,
            &cadence,
            wall.max_age_given(),
        )?;
        Ok((contract, needs, cadence, controlled))
    });
    let (contract, needs, cadence, controlled) = match settled {
        Ok(settled) => settled,
        Err(err) => {
            release(setup.as_ref(), &env_id);
            return Err(err);
        }
    };
    let inputs = controlled
        .inputs
        .into_iter()
        .filter_map(|(input, entry)| {
            let (_, part) = entries.iter().find(|(e, _)| *e == entry)?;
            Some(Source {
                entry,
                input,
                fields: part.fields.clone(),
            })
        })
        .collect();
    Ok(Prepared {
        native_chunk: needs.native_chunk.or(declared.native_chunk),
        contract,
        cadence,
        needs,
        controlled: Controlled {
            spec: controlled.spec,
            options: controlled.options,
            entries: inputs,
            actions: controlled.actions,
        },
        env_id,
        setup,
    })
}

/// Resolves the model's adapter against `contract`: what the route needs, the ticks between
/// starts and the actions in a chunk. The model is asked for its whole native chunk, so the
/// robot still has actions to play while the next chunk is predicted. The contract comes back
/// with only the parts the adapter reads, so nothing sees a part whose sample is not there.
#[allow(clippy::too_many_arguments)]
fn settle(
    robot: &ParticipantId,
    parts: &[PartSpec],
    whole: RobotContract,
    targets: Option<&ActionTargets>,
    setup: Option<&Arc<dyn ModelRouteSetup>>,
    env_id: &str,
    mut replan_every: u32,
    declared: CadenceDecl,
    has_chunk: Option<bool>,
    cancelled: &CancellationToken,
) -> Result<(RobotContract, RouteNeeds, u32, u32)> {
    let resolve = |contract: &RobotContract, chunk: u32| -> Result<RouteNeeds> {
        let Some(setup) = setup else {
            return Ok(RouteNeeds::default());
        };
        let options = ResolveOptions {
            execution_horizon: chunk,
            delivers_history: true,
        };
        let resolved = setup.resolve_adapter(env_id, &contract.contract, options);
        let needs = wait(cancelled, resolved).map_err(|err| hinted(err, robot, contract, parts))?;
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
    };
    let chunk_of = |native: Option<u32>| native.unwrap_or(replan_every).max(replan_every);
    let mut chunk = match has_chunk {
        Some(false) => 1,
        _ => chunk_of(declared.native_chunk),
    };
    let asked = chunk;
    let mut needs = resolve(&whole, chunk)?;
    if needs.chunks.or(has_chunk) == Some(false) {
        if replan_every > 1 {
            crate::clock::unchunked_warning(replan_every)?;
        }
        (replan_every, chunk) = (1, 1);
    } else {
        chunk = chunk_of(needs.native_chunk.or(declared.native_chunk));
    }
    let reads: Vec<&str> = whole_entries(&whole)
        .into_iter()
        .filter(|entry| read_by(&needs, entry))
        .collect();
    let contract = RobotContract::from_parts(robot.as_str(), parts, targets, Some(&reads))
        .map_err(crate::env::client::lockstep_error)?;
    if chunk != asked || reads.len() < parts.len() {
        needs = resolve(&contract, chunk)?;
    }
    Ok((contract, needs, replan_every, chunk))
}

/// Whether a route reads the observation entry `entry`.
fn read_by(needs: &RouteNeeds, entry: &str) -> bool {
    needs
        .reads
        .as_ref()
        .is_none_or(|reads| reads.iter().any(|p| p.first().is_some_and(|e| e == entry)))
}

fn whole_entries(contract: &RobotContract) -> Vec<&str> {
    match contract
        .contract
        .observation_space
        .as_ref()
        .map(|s| &s.spec)
    {
        Some(Some(rlmesh_spaces::SpaceKind::Dict(dict))) => {
            dict.keys.iter().map(String::as_str).collect()
        }
        _ => Vec::new(),
    }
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
