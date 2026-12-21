//! `Model::run` on the native runtime loop.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use crate::recorder::artifacts::{ArtifactTap, EpisodeArtifacts};
use crate::run::runtime::{
    ActionReceivedEvent, EpisodeCompletedEvent, EpisodeStartedEvent, HookError,
    ObservationEmittedEvent, RuntimeHooks, SessionFailedEvent, SessionStartedEvent,
    StepCompletedEvent, TelemetrySnapshotEvent,
};
use async_trait::async_trait;
use tokio_util::sync::CancellationToken;

use super::hooks::LibraryContext;
use super::lent::{LentEnv, LentVectorEnv};
use super::options::{check_caps, episode_budget};
use super::results::{self, EpisodeResult, RunResult, StepEvent};
use super::routes::RouteSpec;
use super::targets::{EnvKind, EnvTarget};
use super::{Flow, LoopbackEnv, RunHooks, RunOptions};
use crate::drive::{
    self, CallerPort, CallerSide, CancelWatch, LocalEnv, block_on_caller, caller_channel,
};
use crate::model::local::{LocalRun, drive_local};
use crate::value::{meta_codec, space_codec};
use crate::{EnvServer, Error, MadeEnv, Model, Result, Value};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    Sync,
    Async,
}

impl Mode {
    pub(crate) async fn drive<F: std::future::Future>(
        self,
        future: F,
        queue: &mut drive::CallerQueue,
        side: &mut CallerSide<'_>,
    ) -> F::Output {
        match self {
            Mode::Sync => block_on_caller(future, queue, side),
            Mode::Async => drive::await_on_caller(future, queue, side).await,
        }
    }

    pub(crate) fn call<R>(self, f: impl FnOnce() -> R) -> R {
        match self {
            Mode::Sync => drive::as_caller(f),
            Mode::Async => drive::as_driving(f),
        }
    }
}

pub(crate) enum Driven<'m> {
    Local(&'m Model),
    Served(&'m crate::RemoteModel),
    Random,
    Prepared(crate::binding::model::PreparedModel),
}

type MakeHandler =
    Box<dyn FnOnce(Arc<LibraryContext>) -> Box<dyn crate::model::ModelHandler> + Send>;

pub(crate) async fn run_model(
    model: Driven<'_>,
    env: EnvTarget<'_>,
    options: RunOptions<'_>,
    mode: Mode,
) -> Result<RunResult> {
    run_route(model, env, options, mode, RouteSpec::default()).await
}

pub(crate) async fn run_route(
    mut model: Driven<'_>,
    env: EnvTarget<'_>,
    options: RunOptions<'_>,
    mode: Mode,
    route: RouteSpec,
) -> Result<RunResult> {
    let presentation = match &mut model {
        Driven::Prepared(model) => model.presentation.take(),
        _ => None,
    };
    let _prepared_slot = match &model {
        Driven::Prepared(model) => Some(match &model.run_lease {
            Some(lease) => lease.clone(),
            None => crate::binding::model::claim_run(model.run_gate.clone())?,
        }),
        _ => None,
    };
    let shared = match &model {
        Driven::Local(model) => Some(model.shared()),
        Driven::Served(_) => None,
        Driven::Random | Driven::Prepared(_) => None,
    };
    if let Some(shared) = shared {
        shared.check_not_reentrant("run()")?;
        shared.admit()?;
    }
    let RunOptions {
        episodes,
        seeds,
        max_episode_steps,
        max_episode,
        mut hooks,
        close_env,
        trust_entrypoints,
        instruction,
        view,
        clock,
        trial_index_base,
        cancel,
        suites,
        post_quantum_integrity,
        duration,
        mode: run_mode,
        priority,
        resume,
    } = options;
    let clock = clock.unwrap_or_default();
    super::wall::check_clock_settings(
        &clock,
        &super::wall::SetSettings {
            episodes: episodes.is_some(),
            seeds: seeds.is_some(),
            max_episode_steps: max_episode_steps.is_some(),
            max_episode_seconds: max_episode.is_some(),
            trial_index_base: trial_index_base != 0,
            suites: suites.is_some(),
            post_quantum_integrity,
            close_env,
            view: view.is_some() || presentation.as_ref().is_some_and(|p| p.views()),
            duration: duration.is_some(),
            mode: run_mode.is_some(),
            priority: priority.is_some(),
            resume: resume.is_some(),
        },
    )?;
    let stepped = match clock {
        crate::Clock::Stepped(stepped) => stepped,
        crate::Clock::Wall(wall) => {
            let wall = WallPlan {
                wall,
                duration,
                mode: run_mode.unwrap_or_default(),
                priority: priority.unwrap_or_default(),
                resume: resume.unwrap_or_default(),
                hooks,
                cancel,
                trust_entrypoints,
                instruction,
            };
            return run_wall(model, env, wall, mode, presentation, &route);
        }
    };
    if let Some(view) = view {
        view.validate()?;
        return Err(Error::Type(
            "view= is not supported by the native run loop".into(),
        ));
    }
    let budget = episode_budget(episodes, seeds.as_deref())?;
    let declared = match &model {
        Driven::Prepared(model) => model.cadence,
        Driven::Local(model) => model.shared().decl.cadence(),
        Driven::Served(_) | Driven::Random => super::cadence::CadenceDecl::default(),
    };
    let (declared_edition, has_chunk) = match &model {
        Driven::Prepared(model) => (model.workflow_edition.clone(), model.has_chunk),
        _ => (
            shared.and_then(|s| s.decl.workflow_edition.clone()),
            shared.map(|s| s.decl.has_chunk()),
        ),
    };
    let caps = check_caps(max_episode_steps, max_episode)?;
    let driver = CancellationToken::new();
    let watch = CancelWatch::start(cancel.into_iter().collect(), driver.clone())?;
    // One handler for a served model, so its describe and its routes share one connection.
    let mut served = match &model {
        Driven::Served(model) => {
            served_options(trust_entrypoints, instruction.as_deref())?;
            Some(model.served(model.connect_timeout().unwrap_or(SERVED_CONNECT)))
        }
        _ => None,
    };
    let has_chunk = match &model {
        Driven::Random => Some(false),
        _ => has_chunk,
    };
    let reporter: Option<&mut dyn crate::model::ModelHandler> = match (&mut model, &mut served) {
        (_, Some(served)) => Some(served),
        (Driven::Prepared(model), None) => Some(&mut *model.handler),
        _ => None,
    };
    let derived = crate::run::runtime::ModelClock::derive(stepped, declared, has_chunk, reporter);
    let decided = async {
        tokio::select! {
            derived = derived => derived,
            () = driver.cancelled() => Err(Error::Cancelled),
        }
    };
    let clock = match mode {
        Mode::Sync => drive::block_on_polling(decided),
        Mode::Async => decided.await,
    }?;
    let make_handler: MakeHandler = match model {
        Driven::Prepared(model) => Box::new(move |_| model.handler),
        Driven::Local(model) => {
            let shared = Arc::clone(model.shared());
            let trust = trust_entrypoints.unwrap_or(shared.decl.trust_entrypoints);
            Box::new(move |context| {
                Box::new(crate::model::bridge::engine_handler_configured(
                    shared,
                    trust,
                    instruction,
                    Some(context),
                ))
            })
        }
        Driven::Served(_) => {
            let served = served.unwrap_or_else(|| unreachable!("a served model has its handler"));
            Box::new(move |_| Box::new(served))
        }
        Driven::Random => {
            if trust_entrypoints.is_some() || instruction.is_some() {
                return Err(Error::invalid_argument(
                    "trust_entrypoints and instruction= do not apply to RANDOM_SAMPLE",
                ));
            }
            Box::new(|_| Box::<crate::model::random::RandomSampleHandler>::default())
        }
    };
    let _slot = shared.map(|shared| shared.claim_run()).transpose()?;
    let context = LibraryContext::new();
    context.set_presentation(presentation);
    let relay = hooks
        .is_some()
        .then(|| Arc::new(HookRelay::new(driver.clone(), context.clone())));
    let outcome = async {
        crate::editions::resolve_workflow_edition(declared_edition.as_deref())?;
        clock.plan.warn_known_unchunked()?;
        let ended = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let plan = Plan {
            ended: ended.clone(),
            make_handler,
            budget,
            seeds: seeds.unwrap_or_default(),
            caps,
            close_env,
            clock,
            trial_index_base,
            route,
            pair: (suites, post_quantum_integrity),
        };
        let outcome = run_body(
            plan,
            env,
            hooks.as_deref_mut(),
            Arc::clone(&context),
            relay.clone(),
            driver,
            mode,
        )
        .await;
        match (outcome, hooks) {
            (Ok(result), Some(hooks)) if !ended.load(std::sync::atomic::Ordering::SeqCst) => mode
                .call(|| hooks.on_run_end(&result))
                .inspect_err(|error| {
                    if let Some(relay) = &relay {
                        relay.fail(error.clone());
                    }
                })
                .map(|()| result),
            (Ok(result), _) => Ok(result),
            (Err(err), Some(hooks)) if !ended.load(std::sync::atomic::Ordering::SeqCst) => {
                let partial = RunResult {
                    stop_reason: None,
                    advisories: Vec::new(),
                    episodes: relay
                        .as_ref()
                        .map(|relay| relay.results())
                        .unwrap_or_default(),
                    telemetry: Vec::new(),
                    clock: None,
                    wall: None,
                };
                let _ = mode.call(|| hooks.on_run_end(&partial));
                Err(err)
            }
            (Err(err), _) => Err(err),
        }
    }
    .await;
    let fired = watch.finish(Ok(())).is_err();
    context.set_presentation(None);
    if let Some(error) = relay.as_ref().and_then(|relay| relay.take_error()) {
        Err(error)
    } else if fired {
        Err(Error::Cancelled)
    } else {
        outcome
    }
}

/// What [`run_route`] hands a wall-clock run.
struct WallPlan<'h> {
    wall: crate::clock::Wall,
    duration: Option<std::time::Duration>,
    mode: super::RunMode,
    priority: super::Priority,
    resume: super::Resume,
    hooks: Option<&'h mut dyn RunHooks>,
    cancel: Option<crate::ext::CancelToken>,
    trust_entrypoints: Option<bool>,
    instruction: Option<String>,
}

/// Refuses an address that names no robot session: a v1 endpoint, or a bare port.
fn check_robot_address(address: &str) -> Result<()> {
    if crate::address::bare_port(address).is_some() || !crate::address::is_v2(address) {
        return Err(Error::invalid_argument(format!(
            "{} is not a robot's address: Clock.wall() drives a robot at its session address \
             (Robot.address, or session/robot)",
            crate::address::redact(address)
        )));
    }
    Ok(())
}

/// The robot a wall-clock run dials: an address given as one, never an env to serve. A
/// language target is opened, which applies its run's own settings, and held to its release.
fn wall_target(env: EnvKind<'_>) -> Result<(String, Option<crate::binding::model::OwnedTarget>)> {
    let object = || {
        Error::invalid_argument(
            "Clock.wall() drives a robot at its address (Robot.address, or session/robot), and \
             this is an env object: run an env on Clock.stepped()",
        )
    };
    match env {
        EnvKind::Address(address) => {
            check_robot_address(&address)?;
            Ok((address, None))
        }
        EnvKind::Adapted(adapter) => {
            check_robot_address(&adapter.address().ok_or_else(object)?)?;
            let mut target = crate::binding::model::OwnedTarget::new(adapter, false);
            let (port, _jobs) = caller_channel();
            let opened = target.open(crate::binding::model::caller_port(port))?;
            Ok((opened.address, Some(target)))
        }
        EnvKind::Server(server) => Err(super::wall::env_refusal(server.address())),
        EnvKind::Remote(handle) => Err(super::wall::env_refusal(handle.remote_address())),
        EnvKind::Env(_) | EnvKind::Vector(_) | EnvKind::Factory(_) => Err(object()),
    }
}

fn run_wall(
    model: Driven<'_>,
    env: EnvTarget<'_>,
    plan: WallPlan<'_>,
    mode: Mode,
    presentation: Option<Box<dyn crate::binding::model::Presentation>>,
    route: &RouteSpec,
) -> Result<RunResult> {
    if mode == Mode::Async {
        return Err(Error::invalid_argument(
            "Clock.wall() blocks while it drives the robot, so an async run refuses it: call \
             Model::run from a thread of its own",
        ));
    }
    if route.start.is_some() {
        return Err(Error::invalid_argument(
            "Model.run_routes takes Clock.stepped(): run one robot with Model.run",
        ));
    }
    let (declared, has_chunk, edition) = match &model {
        Driven::Prepared(model) => (
            model.cadence,
            model.has_chunk,
            model.workflow_edition.clone(),
        ),
        Driven::Local(model) => {
            let decl = &model.shared().decl;
            (
                decl.cadence(),
                Some(decl.has_chunk()),
                decl.workflow_edition.clone(),
            )
        }
        Driven::Random => (Default::default(), Some(false), None),
        Driven::Served(_) => (Default::default(), None, None),
    };
    crate::editions::resolve_workflow_edition(edition.as_deref())?;
    let shared = match &model {
        Driven::Local(model) => Some(Arc::clone(model.shared())),
        _ => None,
    };
    let (address, mut target) = wall_target(env.0)?;
    let context = LibraryContext::new();
    context.set_presentation(presentation);
    let handler: Box<dyn crate::model::ModelHandler> = match model {
        Driven::Prepared(model) => model.handler,
        Driven::Local(model) => {
            let shared = Arc::clone(model.shared());
            let trust = plan
                .trust_entrypoints
                .unwrap_or(shared.decl.trust_entrypoints);
            Box::new(crate::model::bridge::engine_handler_configured(
                shared,
                trust,
                plan.instruction,
                Some(context.clone()),
            ))
        }
        Driven::Served(model) => {
            served_options(plan.trust_entrypoints, plan.instruction.as_deref())?;
            Box::new(model.served(model.connect_timeout().unwrap_or(SERVED_CONNECT)))
        }
        Driven::Random => {
            if plan.trust_entrypoints.is_some() || plan.instruction.is_some() {
                return Err(Error::invalid_argument(
                    "trust_entrypoints and instruction= do not apply to RANDOM_SAMPLE",
                ));
            }
            Box::<crate::model::random::RandomSampleHandler>::default()
        }
    };
    let _slot = shared
        .as_ref()
        .map(|shared| shared.claim_run())
        .transpose()?;
    let driver = CancellationToken::new();
    let watch = CancelWatch::start(plan.cancel.into_iter().collect(), driver.clone())?;
    let mut hooks = plan.hooks;
    let opened = match hooks.as_deref_mut() {
        Some(hooks) => {
            let run_context: Arc<dyn super::RunContext> = context.clone();
            hooks.on_run_start(run_context).map(|()| hooks.take_flow())
        }
        None => Ok(Flow::Continue),
    };
    let (result, outcome) = match opened {
        Ok(Flow::Stop(reason)) => (
            RunResult {
                stop_reason: Flow::Stop(reason).hook_reason(),
                ..RunResult::default()
            },
            Ok(()),
        ),
        Ok(_) => super::wall::run(
            super::wall::WallCall {
                wall: plan.wall,
                duration: plan.duration,
                mode: plan.mode,
                priority: plan.priority,
                resume: plan.resume,
                hooks: hooks.as_deref_mut(),
                cancelled: driver,
                handler,
                declared,
                has_chunk,
                context: context.clone(),
            },
            &address,
        ),
        Err(err) => (RunResult::default(), Err(err)),
    };
    let ended = hooks.map_or(Ok(()), |hooks| hooks.on_run_end(&result));
    let _ = watch.finish(Ok(()));
    context.set_presentation(None);
    context.close();
    let released = target.as_mut().map_or(Ok(()), |target| target.release());
    outcome.and(ended).and(released).map(|()| result)
}

pub(crate) const SERVED_CONNECT: std::time::Duration = std::time::Duration::from_secs(30);

pub(crate) fn served_options(
    trust_entrypoints: Option<bool>,
    instruction: Option<&str>,
) -> Result<()> {
    if trust_entrypoints.is_some() {
        return Err(Error::invalid_argument(
            "trust_entrypoints is not supported for a served model: it resolves its own adapter",
        ));
    }
    if instruction.is_some() {
        return Err(Error::invalid_argument(
            "instruction= is not supported for a served model",
        ));
    }
    Ok(())
}

#[derive(Default)]
pub(crate) struct OwnedMadeEnv(pub(crate) Option<MadeEnv>, pub(crate) bool);

impl Drop for OwnedMadeEnv {
    fn drop(&mut self) {
        if self.1 {
            return;
        }
        if let Some(mut env) = self.0.take() {
            let _ = std::thread::Builder::new()
                .name("rlmesh-env-close".into())
                .spawn(move || {
                    let _ = match &mut env {
                        MadeEnv::Env(env) => env.close(),
                        MadeEnv::Vector(env) => env.close(),
                    };
                });
        }
    }
}

struct Plan {
    ended: Arc<std::sync::atomic::AtomicBool>,
    make_handler: MakeHandler,
    budget: u64,
    seeds: Vec<i64>,
    caps: super::options::Caps,
    close_env: bool,
    clock: crate::run::runtime::ModelClock,
    trial_index_base: u64,
    route: RouteSpec,
    pair: (Option<crate::PairSuites>, bool),
}

struct Dial<'e> {
    address: String,
    loopback: Option<EnvServer>,
    shutdown: Option<&'e EnvServer>,
}

async fn run_body(
    plan: Plan,
    env: EnvTarget<'_>,
    mut hooks: Option<&mut (dyn RunHooks + '_)>,
    context: Arc<LibraryContext>,
    relay: Option<Arc<HookRelay>>,
    driver: CancellationToken,
    mode: Mode,
) -> Result<RunResult> {
    if let Some(hooks) = hooks.as_deref_mut() {
        let context: Arc<dyn super::RunContext> = context.clone();
        mode.call(|| hooks.on_run_start(context))?;
        if let flow @ Flow::Stop(_) = hooks.take_flow() {
            return Ok(RunResult {
                stop_reason: flow.hook_reason(),
                ..RunResult::default()
            });
        }
    }
    if plan.budget == 0 {
        return Ok(RunResult::default());
    }
    let (port, mut queue) = caller_channel();
    let mut env = env.0;
    let mut adapted = None;
    let mut over_wire = matches!(env, EnvKind::Address(_));
    let mut adapted_local = false;
    if let EnvKind::Adapted(adapter) = env {
        let mut owned = crate::binding::model::OwnedTarget::new(adapter, plan.close_env);
        let target = mode.call(|| owned.open(crate::binding::model::caller_port(port.clone())))?;
        over_wire = target.close_over_wire;
        adapted_local = target.local;
        env = EnvKind::Address(target.address);
        adapted = Some(owned);
    }
    if let EnvKind::Address(address) = &env {
        super::options::check_address_close(address, plan.close_env && over_wire)?;
    }
    let facts = hooks.as_deref().map(|hooks| HookFacts {
        observes: hooks.observes(),
        transformer: hooks.transforms_actions(),
        env_local: false,
    });
    let remote = match &env {
        EnvKind::Address(address) => Some(Dial {
            address: address.clone(),
            loopback: None,
            shutdown: None,
        }),
        EnvKind::Server(server) => {
            let server: &EnvServer = server;
            Some(Dial {
                address: server.address().to_string(),
                loopback: None,
                shutdown: None,
            })
        }
        EnvKind::Remote(handle) if crate::address::is_v2(handle.remote_address()) => {
            return Err(Error::Type(
                "run(RemoteEnv(address)) is gone in rlmesh 0.2: an open RemoteEnv holds its \
                 env's lease, so close it and pass the address: run(address)"
                    .into(),
            ));
        }
        EnvKind::Remote(handle) => Some(Dial {
            address: handle.remote_address().to_string(),
            loopback: None,
            shutdown: None,
        }),
        _ => None,
    };
    let served = match &env {
        EnvKind::Server(server) if plan.close_env => Some(*server),
        _ => None,
    };
    let mut made = OwnedMadeEnv::default();
    let mut loopback_edition = None;
    if let EnvKind::Factory(factory) = &mut env {
        loopback_edition = Some(factory.local_edition()?);
        made.0 = Some(mode.call(|| factory.make())?);
    }
    let built = made.0.is_some();
    let (mut local, remote_handle) = match (&mut env, &mut made.0) {
        (_, Some(MadeEnv::Env(env))) => (Some(LocalEnv::Env(&mut **env)), None),
        (_, Some(MadeEnv::Vector(env))) => (Some(LocalEnv::Vector(&mut **env)), None),
        (EnvKind::Env(env), None) => (Some(LocalEnv::Env(&mut **env)), None),
        (EnvKind::Vector(env), None) => (Some(LocalEnv::Vector(&mut **env)), None),
        (EnvKind::Remote(handle), None) => (None, Some(&mut **handle)),
        _ => (None, None),
    };
    let dial = match (remote, &local) {
        (Some(dial), _) => Dial {
            shutdown: served,
            ..dial
        },
        (None, Some(local)) => {
            let lent = match local {
                LocalEnv::Env(env) => {
                    LoopbackEnv::Env(Box::new(LentEnv::new(&**env, port.clone())))
                }
                LocalEnv::Vector(env) => {
                    LoopbackEnv::Vector(Box::new(LentVectorEnv::new(&**env, port.clone())))
                }
            };
            let server = EnvServer::loopback(lent, loopback_edition)?;
            server.start()?;
            Dial {
                address: server.address().to_string(),
                loopback: Some(server),
                shutdown: None,
            }
        }
        (None, None) => return Err(Error::Internal("env target without an env".to_string())),
    };
    let is_local = local.is_some() || adapted_local;
    let run = LocalRun {
        address: dial.address.clone(),
        episodes: plan.budget,
        base_seed: plan.route.base_seed,
        seed_key: plan.route.seed_key,
        start: plan.route.start,
        seeds: plan.seeds,
        trial_index_base: Some(plan.trial_index_base),
        max_episode_steps: plan.caps.max_episode_steps,
        max_episode_seconds: plan.caps.max_episode_seconds,
        close_env: plan.close_env && over_wire,
        clock: plan.clock,
        pair: plan.pair,
    };
    let runtime_hooks: Arc<dyn RuntimeHooks> = match &relay {
        Some(relay) => {
            relay.attach(port.clone());
            if let Some(facts) = facts {
                relay.declare(HookFacts {
                    env_local: is_local,
                    ..facts
                });
            }
            Arc::clone(relay) as Arc<dyn RuntimeHooks>
        }
        None => Arc::new(crate::run::runtime::NoopRuntimeHooks),
    };
    let connected = Arc::clone(&context);
    let adapter_context = context.clone();
    let make_handler = plan.make_handler;
    let core = async move {
        let mut handler = make_handler(adapter_context);
        drive_local(&mut handler, run, driver, runtime_hooks, &move |contract| {
            if let Ok(contract) = crate::EnvContract::from_wire(contract) {
                connected.connect(contract);
            }
        })
        .await
    };
    let mut side = CallerSide {
        env: local.take(),
        hooks: drive::lend_hooks(hooks),
    };
    let report = mode
        .drive(core, &mut queue, &mut side)
        .await
        .map_err(|err| match err {
            Error::Runtime(message) | Error::Connection(message)
                if message.contains("active Join session")
                    || message.starts_with(crate::env::client::ENV_HELD) =>
            {
                Error::Runtime(
                    "the target env already has an active session: another driver (an open \
                     RemoteEnv / RemoteVectorEnv, or another run) holds the env's lease. \
                     close() it before run()."
                        .to_string(),
                )
            }
            other => other,
        });
    drop(queue);
    drop(port);
    let mut release: Result<()> = Ok(());
    if let Some(server) = &dial.loopback {
        release = match mode {
            Mode::Sync => server.shutdown(),
            Mode::Async => server.shutdown_async().await,
        };
    }
    if let Some(server) = dial.shutdown {
        let shut = match mode {
            Mode::Sync => server.shutdown(),
            Mode::Async => server.shutdown_async().await,
        };
        release = release.and(shut);
    }
    if is_local && (plan.close_env || built) {
        let closed = match side.env.as_mut() {
            Some(LocalEnv::Env(env)) => mode.call(|| env.close()),
            Some(LocalEnv::Vector(env)) => mode.call(|| env.close()),
            None => Ok(()),
        };
        release = release.and(closed);
    }
    made.1 = true;
    if plan.close_env
        && let Some(handle) = remote_handle
    {
        let shut = match handle.lend() {
            Ok(mut client) => {
                let out = match mode {
                    Mode::Sync => drive::block_on_library(client.close()),
                    Mode::Async => client.close().await,
                };
                handle.give_back(client);
                out.map(|_| ())
            }
            Err(err) => Err(err),
        };
        release = release.and(shut);
    }
    if let Some(target) = &mut adapted {
        release = release.and(mode.call(|| target.release()));
    }
    let outcome = report.and_then(|report| {
        release.map(|()| {
            let mut result = results::from_report(&report);
            if let Some(relay) = &relay {
                relay.annotate(&mut result);
            }
            let local = context.advisories();
            if !local.is_empty() {
                result.advisories = local;
            }
            result
        })
    });
    if side.hooks.is_some() {
        plan.ended.store(true, std::sync::atomic::Ordering::SeqCst);
        let partial = match &outcome {
            Ok(result) => result.clone(),
            Err(_) => RunResult {
                episodes: relay.as_ref().map(|r| r.results()).unwrap_or_default(),
                advisories: context.advisories(),
                ..Default::default()
            },
        };
        let callback = mode.call(|| side.hook(context.id, |hooks| hooks.on_run_end(&partial)));
        match outcome {
            Ok(result) => {
                callback.inspect_err(|error| {
                    if let Some(relay) = &relay {
                        relay.fail(error.clone());
                    }
                })?;
                Ok(result)
            }
            Err(error) => Err(error),
        }
    } else {
        outcome
    }
}

struct Episode {
    index: i64,
    seed: Option<i64>,
    steps: i64,
    reward: f64,
    started: std::time::Instant,
    predict_ms: f64,
    step_ms: f64,
}

fn encode_lanes(values: &[Value], space: &rlmesh_spaces::SpaceSpec) -> Result<Vec<bytes::Bytes>> {
    let values = values
        .iter()
        .map(|value| space_codec::value_to_space(space, value))
        .collect::<Result<Vec<_>>>()?;
    rlmesh_spaces::leaves::encode_leaf_slab(&values, space)
        .map_err(|err| Error::Protocol(err.to_string()))
}

struct Group {
    ids: Vec<String>,
    observations: Vec<Value>,
    actions: Option<Vec<Value>>,
}

/// A transformed action of one env index, waiting for its `action_received`.
pub(super) struct Acted {
    pub(super) episode_ids: Vec<String>,
    pub(super) step: i64,
    pub(super) actions: Vec<Value>,
}

#[derive(Default)]
pub(super) struct RelayState {
    episodes: HashMap<String, Episode>,
    groups: HashMap<i32, Group>,
    results: Vec<EpisodeResult>,
    observed: HashMap<i32, Vec<Value>>,
    pub(super) acted: HashMap<i32, VecDeque<Acted>>,
    success_keys: Vec<String>,
    /// The word for how each env index's last step ended its episode, shown until its next step,
    /// so the first frame of a new episode still shows how the last one ended.
    outcomes: HashMap<i32, &'static str>,
}

/// What hooks and the viewer asked of the loop. A reason is `None` when the viewer asked.
#[derive(Default)]
struct Flows {
    ends: HashMap<String, Option<String>>,
    stop: Option<Option<String>>,
    /// The end reason of each episode the loop ended as asked, by episode id.
    reasons: HashMap<String, String>,
    driver_resets: bool,
    /// The viewer's asks, which take effect at the route's next step.
    viewer: Vec<(String, Flow)>,
}

pub(crate) struct HookRelay {
    port: Mutex<Option<CallerPort>>,
    driver: CancellationToken,
    error: Mutex<Option<Error>>,
    state: Mutex<RelayState>,
    context: Arc<LibraryContext>,
    flows: Mutex<Flows>,
    artifacts: Mutex<Option<ArtifactTap>>,
    facts: Mutex<Option<HookFacts>>,
}

/// What a run's hooks do with it, as they declared before its first reset.
#[derive(Clone, Debug)]
struct HookFacts {
    observes: bool,
    transformer: Option<String>,
    env_local: bool,
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|err| err.into_inner())
}

/// The transformed action `event` carries: the oldest one queued for its env index, episodes and
/// step. Older entries are dropped: their action never reached the env.
pub(super) fn take_acted(
    state: &mut RelayState,
    event: &ActionReceivedEvent,
) -> Option<Vec<Value>> {
    let queue = state.acted.get_mut(&event.env_index)?;
    while let Some(acted) = queue.pop_front() {
        if acted.step == event.step && acted.episode_ids == event.episode_ids {
            return Some(acted.actions);
        }
    }
    None
}

fn decode_lanes(
    leaves: Vec<bytes::Bytes>,
    space: &rlmesh_spaces::SpaceSpec,
    lanes: usize,
) -> Result<Vec<Value>> {
    let values = rlmesh_spaces::leaves::decode_leaf_slab(&leaves, space, lanes)
        .map_err(|err| Error::Protocol(err.to_string()))?;
    values
        .into_iter()
        .map(|value| space_codec::value_from_space(space, value))
        .collect()
}

impl HookRelay {
    fn new(driver: CancellationToken, context: Arc<LibraryContext>) -> HookRelay {
        HookRelay {
            port: Mutex::new(None),
            driver,
            error: Mutex::new(None),
            state: Mutex::new(RelayState::default()),
            context,
            flows: Mutex::default(),
            artifacts: Mutex::default(),
            facts: Mutex::default(),
        }
    }

    /// Takes what the run's hooks declare, and whether the run's env is an object in this
    /// process, for [`RuntimeHooks::stream_needs`].
    fn declare(&self, facts: HookFacts) {
        *lock(&self.facts) = Some(facts);
    }

    async fn record(
        &self,
        feed: impl FnOnce(&mut EpisodeArtifacts) -> Result<()> + Send + 'static,
    ) {
        let Some(tap) = lock(&self.artifacts).clone() else {
            return;
        };
        self.dispatch(move |_| {
            if let Err(err) = feed(&mut lock(&tap)) {
                crate::recorder::artifacts::warn(format!("recorder: {err}"));
            }
            Ok(())
        })
        .await;
    }

    fn attach(&self, port: CallerPort) {
        *lock(&self.port) = Some(port);
    }

    fn take_error(&self) -> Option<Error> {
        lock(&self.error).take()
    }

    fn results(&self) -> Vec<EpisodeResult> {
        std::mem::take(&mut lock(&self.state).results)
    }

    fn fail(&self, err: Error) {
        lock(&self.error).get_or_insert(err);
        self.driver.cancel();
    }

    /// Notes a hook's `flow` for `episode_id`; the first ask for an episode decides.
    fn ask(&self, episode_id: Option<&str>, flow: Flow) {
        self.note(episode_id, flow, false);
    }

    fn note(&self, episode_id: Option<&str>, flow: Flow, viewer: bool) {
        if flow == Flow::Continue {
            return;
        }
        let stops = matches!(flow, Flow::Stop(_));
        let reason = if viewer { None } else { flow.hook_reason() };
        let mut flows = lock(&self.flows);
        if stops {
            flows.stop.get_or_insert(reason);
            return;
        }
        let Some(episode_id) = episode_id else {
            return;
        };
        if !flows.driver_resets {
            if viewer {
                return;
            }
            drop(flows);
            self.fail(Error::Runtime(
                "a run hook ended one episode, but the env resets its own lanes (autoreset), so \
                 the run cannot end one: stop the run instead, or serve the env with autoreset \
                 disabled"
                    .into(),
            ));
            return;
        }
        flows.ends.entry(episode_id.to_string()).or_insert(reason);
    }

    /// `result` with the end reason of each episode the loop ended as asked, and the stop
    /// reason.
    fn annotate(&self, result: &mut RunResult) {
        let state = lock(&self.state);
        let reasons: HashMap<i64, &String> = state
            .results
            .iter()
            .filter_map(|episode| Some((episode.index, episode.end_reason.as_ref()?)))
            .collect();
        for episode in &mut result.episodes {
            episode.end_reason = reasons.get(&episode.index).map(|reason| (*reason).clone());
        }
        result.stop_reason = lock(&self.flows).stop.clone().flatten();
    }

    async fn dispatch(&self, call: impl FnOnce(&mut dyn RunHooks) -> Result<()> + Send + 'static) {
        let _ = self.transform(call).await;
    }

    async fn transform<R: Send + 'static>(
        &self,
        call: impl FnOnce(&mut dyn RunHooks) -> Result<R> + Send + 'static,
    ) -> std::result::Result<Option<R>, HookError> {
        if self.driver.is_cancelled() {
            return Ok(None);
        }
        let Some(port) = lock(&self.port).clone() else {
            return Ok(None);
        };
        let id = self.context.id;
        port.call(move |side| side.hook(id, call))
            .await
            .map_err(|err| self.fatal(err))
    }

    fn fatal(&self, err: Error) -> HookError {
        let message = err.to_string();
        self.fail(err);
        HookError::Message(message)
    }

    fn lanes(&self, episode_ids: &[String]) -> Vec<Option<(i64, i64)>> {
        let state = lock(&self.state);
        episode_ids
            .iter()
            .map(|id| state.episodes.get(id).map(|e| (e.index, e.steps)))
            .collect()
    }

    async fn transform_lanes(
        &self,
        episode_ids: &[String],
        leaves: &[bytes::Bytes],
        space: &rlmesh_spaces::SpaceSpec,
        call: fn(&mut dyn RunHooks, i64, i64, &Value) -> Result<Option<Value>>,
    ) -> std::result::Result<Option<(Vec<Value>, Option<Vec<bytes::Bytes>>)>, HookError> {
        let values = decode_lanes(leaves.to_vec(), space, episode_ids.len())
            .map_err(|err| self.fatal(err))?;
        let lanes = self.lanes(episode_ids);
        if lanes.iter().all(Option::is_none) {
            return Ok(Some((values, None)));
        }
        let out = self
            .transform(move |hooks| {
                let mut changed = false;
                let mut values = values;
                let mut flows = Vec::new();
                for (index, (value, lane)) in values.iter_mut().zip(lanes).enumerate() {
                    let Some((episode, step)) = lane else {
                        continue;
                    };
                    if let Some(replaced) = call(hooks, episode, step, value)? {
                        *value = replaced;
                        changed = true;
                    }
                    match hooks.take_flow() {
                        Flow::Continue => {}
                        flow => flows.push((index, flow)),
                    }
                }
                Ok((values, changed, flows))
            })
            .await?;
        let Some((values, changed, flows)) = out else {
            return Ok(None);
        };
        for (index, flow) in flows {
            self.ask(episode_ids.get(index).map(String::as_str), flow);
        }
        let leaves = changed
            .then(|| encode_lanes(&values, space))
            .transpose()
            .map_err(|err| self.fatal(err))?;
        Ok(Some((values, leaves)))
    }
}

#[async_trait]
impl RuntimeHooks for HookRelay {
    fn stream_needs(
        &self,
        _route: &crate::run::runtime::RuntimeEnvContext,
    ) -> crate::run::runtime::StreamNeeds {
        use crate::run::runtime::StreamNeeds;
        let Some(facts) = lock(&self.facts).clone() else {
            return StreamNeeds::unknown();
        };
        if !facts.observes {
            return StreamNeeds::none();
        }
        let mut needs = StreamNeeds::none();
        needs.every_tick = true;
        needs.ends_episodes = true;
        needs.transforms_actions = facts.transformer;
        needs.reaches_env = facts.env_local;
        needs
    }

    fn directive(&self, episode_id: Option<&str>) -> Flow {
        let mut flows = lock(&self.flows);
        let Some(episode_id) = episode_id else {
            return match flows.stop {
                Some(_) => Flow::Stop(None),
                None => Flow::Continue,
            };
        };
        let (flow, reason) = match (flows.ends.remove(episode_id), &flows.stop) {
            (Some(reason), Some(_)) => (Flow::Stop(None), reason),
            (Some(reason), None) => (Flow::EndEpisode(None), reason),
            (None, Some(reason)) => (Flow::Stop(None), reason.clone()),
            (None, None) => return Flow::Continue,
        };
        if let Some(reason) = reason {
            flows.reasons.insert(episode_id.to_string(), reason);
        }
        flow
    }

    async fn session_started(
        &self,
        event: SessionStartedEvent,
    ) -> std::result::Result<(), HookError> {
        let tap = self.transform(|hooks| Ok(hooks.artifacts())).await?;
        *lock(&self.artifacts) = tap.flatten();
        lock(&self.flows).driver_resets = event.driver_resets;
        lock(&self.state).success_keys = event.success_info_keys.clone();
        self.record(move |artifacts| artifacts.session_started(&event))
            .await;
        Ok(())
    }

    async fn session_failed(
        &self,
        _event: SessionFailedEvent,
    ) -> std::result::Result<(), HookError> {
        self.record(|artifacts| {
            artifacts.abandon();
            Ok(())
        })
        .await;
        Ok(())
    }

    async fn on_telemetry(
        &self,
        event: TelemetrySnapshotEvent,
    ) -> std::result::Result<(), HookError> {
        self.record(move |artifacts| artifacts.telemetry(&event))
            .await;
        Ok(())
    }

    async fn episode_started(
        &self,
        event: EpisodeStartedEvent,
    ) -> std::result::Result<(), HookError> {
        if lock(&self.artifacts).is_some() {
            let recorded = event.clone();
            self.record(move |artifacts| artifacts.episode_started(&recorded))
                .await;
        }
        let index = event.episode_index - 1;
        lock(&self.state).episodes.insert(
            event.episode_id.clone(),
            Episode {
                index,
                seed: event.seed,
                steps: 0,
                reward: 0.0,
                started: std::time::Instant::now(),
                predict_ms: 0.0,
                step_ms: 0.0,
            },
        );
        let seed = event.seed;
        if let Ok(Some(flow)) = self
            .transform(move |hooks| hooks.on_episode_start(index, seed))
            .await
        {
            self.ask(Some(&event.episode_id), flow);
        }
        Ok(())
    }

    async fn observation_emitted(
        &self,
        event: ObservationEmittedEvent,
    ) -> std::result::Result<(), HookError> {
        if lock(&self.artifacts).is_some() {
            let recorded = event.clone();
            self.record(move |artifacts| artifacts.observation(&recorded))
                .await;
        }
        let Some(leaves) = event.observation else {
            return Ok(());
        };
        let observed = lock(&self.state).observed.remove(&event.env_index);
        let decoded = match observed {
            Some(observations) => Ok(observations),
            None => decode_lanes(leaves, &event.observation_space, event.episode_ids.len()),
        };
        match decoded {
            Ok(observations) => {
                let frame = {
                    let state = lock(&self.state);
                    event
                        .episode_ids
                        .first()
                        .and_then(|id| state.episodes.get(id))
                        .zip(observations.first())
                        .map(|(episode, observation)| {
                            (
                                observation.clone(),
                                episode.index,
                                episode.seed,
                                episode.steps,
                                episode.reward,
                                episode.predict_ms,
                                episode.step_ms,
                                episode.started.elapsed().as_secs_f64(),
                                state.outcomes.get(&event.env_index).copied().unwrap_or(""),
                            )
                        })
                };
                if let Some((
                    observation,
                    episode,
                    seed,
                    steps,
                    reward,
                    predict_ms,
                    step_ms,
                    elapsed_s,
                    outcome,
                )) = frame
                {
                    let context = self.context.clone();
                    self.dispatch(move |_hooks| {
                        context.frame(&super::RunFrame {
                            observation: &observation,
                            episode,
                            seed,
                            steps,
                            reward,
                            outcome,
                            predict_ms,
                            step_ms,
                            elapsed_s,
                        })
                    })
                    .await;
                }
                lock(&self.state).groups.insert(
                    event.env_index,
                    Group {
                        ids: event.episode_ids,
                        observations,
                        actions: None,
                    },
                );
            }
            Err(err) => self.fail(err),
        }
        Ok(())
    }

    async fn transform_observation(
        &self,
        event: &ObservationEmittedEvent,
    ) -> std::result::Result<Option<Vec<bytes::Bytes>>, HookError> {
        let Some(leaves) = &event.observation else {
            return Ok(None);
        };
        let out = self
            .transform_lanes(
                &event.episode_ids,
                leaves,
                &event.observation_space,
                |hooks, episode, step, value| hooks.transform_observation(episode, step, value),
            )
            .await?;
        Ok(out.and_then(|(values, leaves)| {
            lock(&self.state).observed.insert(event.env_index, values);
            leaves
        }))
    }

    async fn transform_action(
        &self,
        event: &ActionReceivedEvent,
    ) -> std::result::Result<Option<Vec<bytes::Bytes>>, HookError> {
        let Some(leaves) = &event.action else {
            return Ok(None);
        };
        let out = self
            .transform_lanes(
                &event.episode_ids,
                leaves,
                &event.action_space,
                |hooks, episode, step, value| hooks.transform_action(episode, step, value),
            )
            .await?;
        let declared = lock(&self.facts)
            .as_ref()
            .is_none_or(|facts| facts.transformer.is_some());
        if !declared && out.as_ref().is_some_and(|(_, leaves)| leaves.is_some()) {
            return Err(HookError::Message(
                "a hook's transform_action replaced an action, but the hook did not declare that \
                 it transforms actions (RunHooks::transforms_actions), so the run may have \
                 handed the env actions ahead of it: declare it"
                    .into(),
            ));
        }
        Ok(out.and_then(|(actions, leaves)| {
            lock(&self.state)
                .acted
                .entry(event.env_index)
                .or_default()
                .push_back(Acted {
                    episode_ids: event.episode_ids.clone(),
                    step: event.step,
                    actions,
                });
            leaves
        }))
    }

    async fn action_received(
        &self,
        event: ActionReceivedEvent,
    ) -> std::result::Result<(), HookError> {
        if lock(&self.artifacts).is_some() {
            let recorded = event.clone();
            self.record(move |artifacts| artifacts.action(&recorded))
                .await;
        }
        let acted = take_acted(&mut lock(&self.state), &event);
        let Some(leaves) = event.action else {
            return Ok(());
        };
        let decoded = match acted {
            Some(actions) => Ok(actions),
            None => decode_lanes(leaves, &event.action_space, event.episode_ids.len()),
        };
        match decoded {
            Ok(actions) => {
                if let Some(group) = lock(&self.state).groups.get_mut(&event.env_index) {
                    group.actions = Some(actions);
                }
            }
            Err(err) => self.fail(err),
        }
        Ok(())
    }

    async fn step_completed(
        &self,
        event: StepCompletedEvent,
    ) -> std::result::Result<(), HookError> {
        let viewer = std::mem::take(&mut lock(&self.flows).viewer);
        for (episode_id, flow) in viewer {
            self.note(Some(&episode_id), flow, true);
        }
        if lock(&self.artifacts).is_some() {
            let recorded = event.clone();
            self.record(move |artifacts| artifacts.step(&recorded))
                .await;
        }
        let info = event
            .infos
            .map(meta_codec::metadata_from_wire)
            .unwrap_or_default();
        let mut events = Vec::new();
        let mut finals: Option<Vec<Value>> = None;
        {
            let mut state = lock(&self.state);
            let RelayState {
                episodes,
                groups,
                success_keys,
                outcomes,
                ..
            } = &mut *state;
            let Some(group) = groups.get(&event.env_index) else {
                return Ok(());
            };
            let ended = |lane: usize| {
                event.terminated.get(lane).copied().unwrap_or_default()
                    || event.truncated.get(lane).copied().unwrap_or_default()
            };
            if let Some(leaves) = &event.observation
                && (0..group.ids.len()).any(|lane| {
                    ended(lane) && !event.autoreset_roll.get(lane).copied().unwrap_or(false)
                })
            {
                match decode_lanes(leaves.clone(), &event.observation_space, group.ids.len()) {
                    Ok(values) => finals = Some(values),
                    Err(err) => {
                        drop(state);
                        self.fail(err);
                        return Ok(());
                    }
                }
            }
            for (lane, episode_id) in group.ids.iter().enumerate() {
                let Some(episode) = episodes.get_mut(episode_id) else {
                    continue;
                };
                if event.autoreset_roll.get(lane).copied().unwrap_or(false) {
                    continue;
                }
                let Some(action) = group
                    .actions
                    .as_ref()
                    .and_then(|actions| actions.get(lane))
                    .cloned()
                else {
                    drop(state);
                    self.fail(Error::Internal(
                        "the runtime reported a step without its action".to_string(),
                    ));
                    return Ok(());
                };
                let observation = group.observations.get(lane).cloned().unwrap_or(Value::None);
                events.push((
                    episode_id.clone(),
                    StepEvent {
                        read: super::read::read_fn(self.context.clone(), observation.clone()),
                        episode: episode.index,
                        seed: episode.seed,
                        step: episode.steps,
                        observation,
                        action,
                        reward: event.rewards.get(lane).copied().unwrap_or_default(),
                        terminated: event.terminated.get(lane).copied().unwrap_or_default(),
                        truncated: event.truncated.get(lane).copied().unwrap_or_default(),
                        info: info.clone(),
                        predict_ms: event.predict_ms,
                        step_ms: event.step_ms,
                        final_observation: ended(lane)
                            .then(|| finals.as_ref().and_then(|values| values.get(lane).cloned()))
                            .flatten(),
                    },
                ));
                episode.steps += 1;
                episode.reward += event.rewards.get(lane).copied().unwrap_or_default();
                episode.predict_ms = event.predict_ms;
                episode.step_ms = event.step_ms;
                outcomes.insert(
                    event.env_index,
                    super::bind::outcome_word(
                        event.terminated.get(lane).copied().unwrap_or_default(),
                        event.truncated.get(lane).copied().unwrap_or_default(),
                        &info,
                        success_keys,
                    ),
                );
            }
        }
        for (episode_id, step) in events {
            let context = self.context.clone();
            let asked = self
                .transform(move |hooks| Ok((hooks.on_step(&step)?, context.directive()?)))
                .await;
            if let Ok(Some((flow, viewer))) = asked {
                self.ask(Some(&episode_id), flow);
                if viewer != Flow::Continue {
                    lock(&self.flows).viewer.push((episode_id, viewer));
                }
            }
        }
        Ok(())
    }

    async fn episode_completed(
        &self,
        event: EpisodeCompletedEvent,
    ) -> std::result::Result<(), HookError> {
        let end_reason = {
            let mut flows = lock(&self.flows);
            flows.ends.remove(&event.episode_id);
            flows
                .viewer
                .retain(|(id, flow)| id != &event.episode_id || matches!(flow, Flow::Stop(_)));
            flows.reasons.remove(&event.episode_id)
        };
        if lock(&self.artifacts).is_some() {
            let recorded = event.clone();
            let reason = end_reason.clone();
            self.record(move |artifacts| artifacts.episode_completed(&recorded, reason))
                .await;
        }
        let result = EpisodeResult {
            index: event.episode_index - 1,
            seed: event.seed,
            steps: event.step_count,
            reward: event.cumulative_reward,
            terminated: event.terminated,
            truncated: event.truncated,
            success: event.success,
            duration_s: event.duration_ms as f64 / 1000.0,
            predict_ms: event.predict_ms,
            step_ms: event.step_ms,
            trial: event.trial_index.map(|trial| trial as i64),
            end_reason,
        };
        {
            let mut state = lock(&self.state);
            state.episodes.remove(&event.episode_id);
            state.results.push(result.clone());
        }
        if let Ok(Some(flow)) = self
            .transform(move |hooks| {
                hooks.on_episode_end(&result)?;
                Ok(hooks.take_flow())
            })
            .await
        {
            self.ask(None, flow);
        }
        Ok(())
    }
}
