//! `Model::run` on the wall clock: one robot, reached on the robot session at its address.
//!
//! - The run joins the robot's session as a controller at its priority class, waits for the
//!   robot's parts, and builds the model's env contract from them
//!   ([`RobotContract::from_parts`]): their roles come from the table in
//!   [`part_roles`](crate::lockstep::part_roles).
//! - The model's adapter resolves against that contract through the model's own route
//!   setup, as on the stepped clock. The parts it reads become the controller's inputs, each
//!   at its latest sample and no older than the clock's `max_age`; the parts it does not read
//!   are zeros in its observation. Every commanded part is an action, on one grid at the
//!   clock's tick rate, a chunk the model's native length.
//! - The run states which part gave each role before it takes a lease: one log line per role,
//!   and an info advisory on the result.
//! - The session's controller loop runs it: it takes the leases once the inputs are warm, again
//!   after a lapse, a disarm or a re-arm, parks parts a higher class takes, and when the run
//!   ends hands the parts it took from a lower class back.

mod predictor;
mod settings;
mod spec;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use rlmesh_session::SessionError;
use rlmesh_session::controller::{
    Controller, ControllerConfig, Resume as SessionResume, RunConfig, RunError,
    RunMode as SessionMode,
};
use rlmesh_session::wire::{PartSpec, ParticipantId, PriorityClass, RobotClock, Role};
use tokio_util::sync::CancellationToken;

use crate::adapters::Advisory;
use crate::clock::{ClockKind, ClockSummary, Wall};
use crate::lockstep::GymError;
use crate::lockstep::robot_env::RobotContract;
use crate::lockstep::session::LockstepAddress;
use crate::lockstep::view::dotted;
use crate::model::handler::{ModelHandler, ModelRouteSetup, ResolveOptions, RouteNeeds};
use crate::run::cadence::{CadenceDecl, EnvChunk, Replan, replan_cadence};
use crate::run::hooks::LibraryContext;
use crate::run::{Flow, RunContext, RunHooks, RunResult};
use crate::{Error, Result};

pub use settings::{Priority, Resume, RunMode, WallRun};
pub(crate) use settings::{SetSettings, check_clock_settings};

use predictor::{Route, Source, WallPredictor};

/// How long a wall-clock run waits for its robot's session, its parts and its binding.
const WAIT: Duration = Duration::from_secs(10);

/// What a wall-clock run is given.
pub(crate) struct WallCall<'h> {
    pub(crate) wall: Wall,
    pub(crate) duration: Option<Duration>,
    pub(crate) mode: RunMode,
    pub(crate) priority: Priority,
    pub(crate) resume: Resume,
    pub(crate) hooks: Option<&'h mut (dyn RunHooks + 'h)>,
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
        "{} serves an env, and Clock.wall() drives a robot: run an env on Clock.stepped()",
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
    placed: rlmesh_session::address::Placed,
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

/// Which observed part gave each role the model reads, and which part each action role
/// commands: one line each. `reads` is `None` when the model reads every part.
fn binding_lines(
    robot: &ParticipantId,
    contract: &RobotContract,
    parts: &[PartSpec],
    reads: Option<&[Vec<String>]>,
) -> Vec<String> {
    let Some(tags) = crate::lockstep::map::contract_tags(&contract.contract) else {
        return vec![format!(
            "robot {robot}'s parts give no roles: the model reads them as they are"
        )];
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
            lines.push(format!(
                "{role} is read from {robot}:{} ({}{field})",
                part.path, part.kind
            ));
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
            lines.push(format!(
                "{role} commands {robot}:{} ({}, {})",
                part.path,
                part.kind,
                part.command.as_ref().map_or("", |c| c.mode.as_str())
            ));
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
        .filter(|p| !tagged.contains(&dotted(p.path.as_str())) && p.command.is_none())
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
        && let Err(err) = crate::drive::runtime().block_on(setup.release_adapter(env_id))
    {
        tracing::debug!("{err}");
    }
}

/// Runs `call`'s model against the robot at `address` (see the module docs). Blocks the
/// calling thread, which must not be in an async runtime.
pub(crate) fn run(call: WallCall<'_>, address: &str) -> Result<RunResult> {
    let WallCall {
        wall,
        duration,
        mode,
        priority,
        resume,
        mut hooks,
        cancelled,
        mut handler,
        declared,
        has_chunk,
        context,
    } = call;
    let runtime = crate::drive::runtime();
    let name = format!("model-{}", crate::lockstep::session::uuid_suffix());
    let Reached {
        mut placed,
        participant,
        robot,
        parts,
    } = runtime.block_on(reach(address, &name, priority))?;
    let prepared = prepare(
        &robot,
        &parts,
        &wall,
        handler.as_mut(),
        declared,
        has_chunk,
        &name,
    );
    let Prepared {
        contract,
        cadence,
        needs,
        controlled,
        env_id,
        setup,
    } = match prepared {
        Ok(prepared) => prepared,
        Err(err) => {
            runtime.block_on(async {
                let _ = participant.detach().await;
                let _ = placed.close().await;
            });
            return Err(err);
        }
    };
    let bound = runtime.block_on(Controller::bind(
        Arc::new(participant),
        &controlled.spec,
        &controlled.options,
        ControllerConfig {
            bind_timeout: WAIT,
            ..ControllerConfig::default()
        },
    ));
    let controller = match bound {
        Ok(controller) => controller,
        Err(err) => {
            release(setup.as_ref(), &env_id);
            let _ = runtime.block_on(placed.close());
            return Err(Error::invalid_argument(format!(
                "robot {robot}: its parts cannot carry this model's inputs and actions: {err}"
            )));
        }
    };
    let mut advisories = needs.advisories.clone();
    for line in binding_lines(&robot, &contract, &parts, needs.reads.as_deref()) {
        tracing::info!(robot = %robot, "{line}");
        advisories.push(Advisory::info(line));
    }
    if let Ok(facade) = crate::EnvContract::from_wire(&contract.contract) {
        context.connect(facade);
    }
    context.set_advisories(advisories.clone());
    let clock = ClockSummary {
        kind: ClockKind::Wall,
        tick_hz: Some(cadence.tick_hz),
        tick_hz_given: cadence.tick_hz_given,
        replan_every: cadence.replan_every,
        model_chunk: needs.native_chunk.or(declared.native_chunk),
        env_chunk: 1,
        latency: 0,
        note: wall
            .max_age_given()
            .map(|age| format!("a start whose inputs are older than {age:?} is skipped")),
        transport: None,
    };
    let close = |controller: Controller, placed: &mut rlmesh_session::address::Placed| {
        runtime.block_on(async {
            if let Err(err) = rlmesh_session::sdk::close_controller(Arc::new(controller)).await {
                tracing::debug!("{err}");
            }
            let _ = placed.close().await;
        });
    };
    let mut stop_reason = None;
    let mut started = true;
    if let Some(hooks) = hooks.as_deref_mut() {
        let run_context: Arc<dyn RunContext> = context.clone();
        if let Err(err) = hooks.on_run_start(run_context) {
            release(setup.as_ref(), &env_id);
            close(controller, &mut placed);
            return Err(err);
        }
        if let flow @ Flow::Stop(_) = hooks.take_flow() {
            stop_reason = flow.hook_reason();
            started = false;
        }
    }
    let route = Route {
        contract: Arc::new(contract),
        entries: controlled.entries,
        actions: controlled.actions,
        chunk: cadence.chunk,
        env_id: env_id.clone(),
        session_id: name.clone(),
    };
    let began = Instant::now();
    let outcome = if started {
        let stop = || controller.stop();
        let is_cancelled = || {
            crate::drive::caller_poll();
            cancelled.is_cancelled()
        };
        let mut predictor = WallPredictor::new(
            handler.as_mut(),
            route,
            hooks.as_deref_mut(),
            context.clone(),
            &stop,
            &is_cancelled,
        );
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
        let outcome = controller.run(&mut predictor, config);
        stop_reason = predictor.stop_reason.take().or(stop_reason);
        outcome
    } else {
        Ok(())
    };
    let elapsed = began.elapsed();
    let stats = controller.stats();
    release(setup.as_ref(), &env_id);
    close(controller, &mut placed);
    let result = RunResult {
        episodes: Vec::new(),
        telemetry: Vec::new(),
        advisories,
        stop_reason,
        clock: Some(clock),
        wall: Some(wall_run(&stats, elapsed, cadence.replan_period())),
    };
    let outcome = outcome.map_err(run_error).and_then(|()| {
        if cancelled.is_cancelled() {
            Err(Error::Cancelled)
        } else {
            Ok(())
        }
    });
    if let Some(hooks) = hooks {
        let ended = hooks.on_run_end(&result);
        outcome?;
        ended?;
        return Ok(result);
    }
    outcome.map(|()| result)
}

/// What a wall-clock run settles before it binds.
struct Prepared {
    contract: RobotContract,
    cadence: spec::Cadence,
    needs: RouteNeeds,
    controlled: Controlled,
    env_id: String,
    setup: Option<Arc<dyn ModelRouteSetup>>,
}

/// The controller spec and bind options, each observed entry's source and each action's
/// commanded entry.
struct Controlled {
    spec: rlmesh_session::spec::ControllerSpec,
    options: rlmesh_session::spec::RunOptions,
    entries: Vec<(String, Source)>,
    actions: Vec<(String, String)>,
}

fn prepare(
    robot: &ParticipantId,
    parts: &[PartSpec],
    wall: &Wall,
    handler: &mut dyn ModelHandler,
    declared: CadenceDecl,
    has_chunk: Option<bool>,
    name: &str,
) -> Result<Prepared> {
    let runtime = crate::drive::runtime();
    let contract = RobotContract::from_parts(robot.as_str(), parts)
        .map_err(crate::env::client::lockstep_error)?;
    let entries: Vec<(String, &PartSpec)> =
        parts.iter().map(|p| (dotted(p.path.as_str()), p)).collect();
    let commanded: Vec<(&str, &PartSpec)> = entries
        .iter()
        .filter(|(_, p)| p.command.is_some())
        .map(|(entry, p)| (entry.as_str(), *p))
        .collect();
    let commanded_parts: Vec<&PartSpec> = commanded.iter().map(|(_, p)| *p).collect();
    let (tick_hz, tick_hz_given) = spec::tick_rate(wall, robot.as_str(), &commanded_parts)?;
    let replan = match wall.replan_every_span() {
        None => Replan::Model,
        Some(span) => Replan::Ticks(spec::ticks(span, tick_hz)?),
    };
    let mut replan_every = runtime
        .block_on(replan_cadence(
            replan,
            declared,
            Some(&mut *handler),
            EnvChunk::Known(1),
        ))?
        .unwrap_or(1);
    let env_id = crate::mint_id();
    let setup = handler.route_setup();
    let needs = match &setup {
        Some(setup) => runtime
            .block_on(setup.resolve_adapter(
                &env_id,
                &contract.contract,
                ResolveOptions {
                    execution_horizon: replan_every,
                    delivers_history: false,
                },
            ))
            .map_err(|err| {
                let missing = uncovered(&contract, parts);
                if missing.is_empty() {
                    err
                } else {
                    Error::adapter_resolution(format!(
                        "{err}; robot {robot}'s parts {} give no role: a spec reads them \
                         through adapters.Custom",
                        missing.join(", ")
                    ))
                }
            })?,
        None => RouteNeeds::default(),
    };
    let chunks = needs.chunks.or(has_chunk);
    if replan_every > 1 && chunks == Some(false) {
        if let Err(err) = crate::clock::unchunked_warning(replan_every) {
            release(setup.as_ref(), &env_id);
            return Err(err);
        }
        replan_every = 1;
    }
    let native = needs.native_chunk.or(declared.native_chunk);
    let chunk = match chunks {
        Some(false) => 1,
        _ => native.unwrap_or(replan_every).max(replan_every),
    };
    let cadence = spec::Cadence {
        tick_hz,
        tick_hz_given,
        replan_every,
        chunk,
    };
    if let Some(age) = wall.max_age_given()
        && age < cadence.replan_period()
    {
        release(setup.as_ref(), &env_id);
        return Err(Error::invalid_argument(format!(
            "max_age={age:?} is shorter than the {:?} between starts (every {} ticks at {} \
             Hz): a start reads each input as of the start before at worst, so give max_age at \
             least that",
            cadence.replan_period(),
            cadence.replan_every,
            cadence.tick_hz
        )));
    }
    let read: Vec<(&str, &PartSpec)> = entries
        .iter()
        .filter(|(entry, _)| match &needs.reads {
            Some(reads) => reads.iter().any(|path| path.first() == Some(entry)),
            None => true,
        })
        .map(|(entry, p)| (entry.as_str(), *p))
        .collect();
    let controlled = spec::controlled(
        name,
        robot,
        &read,
        &commanded,
        &cadence,
        wall.max_age_given(),
    );
    let spec::Controlled {
        spec,
        options,
        inputs,
        actions,
    } = match controlled {
        Ok(controlled) => controlled,
        Err(err) => {
            release(setup.as_ref(), &env_id);
            return Err(err);
        }
    };
    let sources = entries
        .iter()
        .map(|(entry, part)| {
            let source = match inputs.iter().find(|(_, read)| read == entry) {
                Some((input, _)) => Source::Input(input.clone(), part.fields.clone()),
                None => Source::Zeros(crate::lockstep::part_space::zeros(&part.fields)),
            };
            (entry.clone(), source)
        })
        .collect();
    Ok(Prepared {
        contract,
        cadence,
        needs,
        controlled: Controlled {
            spec,
            options,
            entries: sources,
            actions,
        },
        env_id,
        setup,
    })
}
