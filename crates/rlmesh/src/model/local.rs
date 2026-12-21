use std::sync::Arc;
use std::time::Duration;

use crate::editions::DriverDefaults;
use crate::env::client::CLOSE_GRACE;
use crate::run::runtime::{
    EnvPlayRequest, EnvResetRequest, EnvStepRequest, PlayEnded, RuntimeDriver, RuntimeEnv,
    RuntimeEnvReset, RuntimeEnvStep, RuntimeEnvTick, RuntimeError, RuntimeHooks, RuntimeReport,
    RuntimeSessionSpec,
};
use async_trait::async_trait;

use super::handler::ModelHandler;
use crate::lockstep::GymError;
use crate::lockstep::robot_env::RobotContract;
use crate::lockstep::view::{GymView, ViewStep};
use crate::{Error, Result, binding::spaces};

pub(crate) struct LocalRun {
    pub(crate) address: String,
    pub(crate) episodes: u64,
    pub(crate) base_seed: Option<i64>,
    pub(crate) seed_key: Option<String>,
    pub(crate) start: Option<crate::run::routes::RouteStart>,
    pub(crate) seeds: Vec<i64>,
    pub(crate) trial_index_base: Option<u64>,
    pub(crate) max_episode_steps: Option<i64>,
    pub(crate) max_episode_seconds: Option<f64>,
    pub(crate) close_env: bool,
    pub(crate) clock: crate::run::runtime::ModelClock,
    /// The pair suites and post-quantum integrity override of a dial by address.
    pub(crate) pair: (Option<crate::PairSuites>, bool),
}

pub(super) async fn run_local<H>(
    handler: &mut H,
    options: super::worker::RunLocalOptions,
    cancellation: tokio_util::sync::CancellationToken,
    hooks: Arc<dyn RuntimeHooks>,
) -> Result<RuntimeReport>
where
    H: ModelHandler + 'static,
{
    run_local_declared(handler, options, Declared::default(), cancellation, hooks).await
}

/// What a model declares about its chunks, for a run that knows its declaration.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Declared {
    pub(crate) model_chunk: Option<u32>,
    pub(crate) has_chunk: Option<bool>,
}

pub(crate) async fn run_local_declared<H>(
    handler: &mut H,
    options: super::worker::RunLocalOptions,
    declared: Declared,
    cancellation: tokio_util::sync::CancellationToken,
    hooks: Arc<dyn RuntimeHooks>,
) -> Result<RuntimeReport>
where
    H: ModelHandler + 'static,
{
    let episodes = options.episode_budget()?;
    let stepped = match options.clock {
        crate::Clock::Stepped(stepped) => stepped,
        crate::Clock::Wall(wall) => {
            return Err(Error::invalid_argument(format!(
                "{wall} drives a robot through Model.run; this run takes Clock.stepped()"
            )));
        }
    };
    let plan = crate::clock::ClockPlan {
        stepped,
        default_replan: None,
        model_chunk: declared.model_chunk,
        has_chunk: declared.has_chunk,
    };
    plan.check_known()?;
    plan.warn_known_unchunked()?;
    let clock = crate::run::runtime::ModelClock { plan };
    if episodes == 0 {
        return Ok(empty_report());
    }
    let run = LocalRun {
        address: options.env_address.as_str(),
        episodes,
        base_seed: options.base_seed,
        seed_key: None,
        start: None,
        seeds: options.episode_seeds,
        trial_index_base: options.trial_index_base,
        max_episode_steps: options.max_episode_steps,
        max_episode_seconds: options.max_episode_seconds,
        close_env: options.close_env,
        clock,
        pair: (None, false),
    };
    drive_local(handler, run, cancellation, hooks, &|_| {}).await
}

pub(crate) async fn drive_local<H>(
    handler: &mut H,
    mut options: LocalRun,
    cancellation: tokio_util::sync::CancellationToken,
    hooks: Arc<dyn RuntimeHooks>,
    connected: &(dyn Fn(&spaces::EnvContract) + Send + Sync),
) -> Result<RuntimeReport>
where
    H: ModelHandler + 'static,
{
    let start = options.start.take();
    let Route {
        env,
        contract: env_contract,
        num_envs,
        subset_step,
        defaults,
    } = match &start {
        Some(start) => {
            crate::run::routes::connect_with_retry(start.connect_timeout, &cancellation, || {
                connect_env(&options)
            })
            .await?
        }
        None => tokio::select! {
            biased;
            () = cancellation.cancelled() => return Err(Error::Cancelled),
            route = connect_env(&options) => route?,
        },
    };
    if env_contract.action_space.is_none() {
        return Err(Error::Internal(
            "env contract has no action_space; a model cannot encode actions without it"
                .to_string(),
        ));
    }
    connected(&env_contract);
    let env_clock = options.clock.for_env(&env_contract)?;
    let env_id = crate::mint_id();
    let session_id = format!("local-{}", std::process::id());

    let resolved = async {
        let Some(route_setup) = handler.route_setup() else {
            return Ok((env_clock.for_route(None, &mut *handler).await?, Vec::new()));
        };
        let needs = route_setup
            .resolve_adapter(&env_id, &env_contract, env_clock.resolve_options())
            .await?;
        match env_clock.for_route(Some(&needs), &mut *handler).await {
            Ok(clock) => Ok((clock, needs.advisories)),
            Err(refused) => {
                if let Err(err) = route_setup.release_adapter(&env_id).await {
                    tracing::debug!("{err}");
                }
                Err(refused)
            }
        }
    };
    let (clock, advisories) = tokio::select! {
        biased;
        () = cancellation.cancelled() => return Err(Error::Cancelled),
        resolved = resolved => resolved?,
    };

    let spec = RuntimeSessionSpec {
        session_id,
        env_id,
        env_component_id: "local-env".to_string(),
        model_component_id: "local-model".to_string(),
        driver_defaults: defaults,
        env_contract: env_contract.clone(),
        num_envs,
        base_seed: options.base_seed,
        seed_key: options.seed_key.unwrap_or_else(|| env_contract.id.clone()),
        episode_seeds: options.seeds,
        max_episodes: Some(options.episodes),
        trial_index_base: options.trial_index_base,
        max_episode_steps: options.max_episode_steps,
        max_episode_seconds: options.max_episode_seconds,
        close_env_on_end: options.close_env,
        close_model_on_end: false,
        subset_step,
        limits: Default::default(),
    };
    if let Some(start) = start {
        start.arrival.arrive(&cancellation).await;
    }
    let mut closing = env.clone();
    let report = RuntimeDriver::new(spec, env, handler, env_contract, hooks)
        .with_clock(clock)
        .run_with_cancellation_reason(cancellation, "interrupted by the host (signal)")
        .await
        .map_err(run_error)?;
    if let Err(why) = closing.close(CLOSE_GRACE).await {
        tracing::debug!("{why}");
    }
    Ok(RuntimeReport {
        advisories,
        ..report
    })
}

/// A lockstep env connected for the runtime driver
/// ([`LockstepEnv::connect`]): the env, and what the connection learned.
pub struct ConnectedEnv {
    /// The env, for [`RuntimeDriver::new`].
    pub env: LockstepEnv,
    /// Its contract, for [`RuntimeDriver::new`] and
    /// [`RuntimeSessionSpec::env_contract`].
    pub contract: spaces::EnvContract,
    /// Its lanes (at least 1): [`RuntimeSessionSpec::num_envs`].
    pub num_envs: usize,
    /// Its lanes reset and step individually:
    /// [`RuntimeSessionSpec::subset_step`].
    pub subset_step: bool,
    driver_defaults: DriverDefaults,
}

impl ConnectedEnv {
    /// What a run assumes for this env when it does not say otherwise, for
    /// [`RuntimeSessionSpec::driver_defaults`]: what the env published, else
    /// [`DriverDefaults::unpublished`].
    pub fn driver_defaults(&self) -> &DriverDefaults {
        &self.driver_defaults
    }
}

struct Route {
    env: DrivenEnv,
    contract: spaces::EnvContract,
    num_envs: usize,
    subset_step: bool,
    defaults: DriverDefaults,
}

async fn connect_env(options: &LocalRun) -> Result<Route> {
    {
        if let Some(why) = crate::address::bare_port(&options.address) {
            return Err(Error::invalid_argument(format!(
                "Model.run({:?}): {why}",
                options.address
            )));
        }
        if !crate::address::is_v2(&options.address) {
            return Err(Error::invalid_argument(format!(
                "Model.run({:?}): a v1 env endpoint, which rlmesh 0.2 no longer dials; \
                 serve the env at a session address (EnvServer(env, \":0/name\")) and run \
                 against that, or pass the env object itself",
                crate::address::redact(&options.address)
            )));
        }
        if options.close_env {
            return Err(Error::invalid_argument(
                "close_env=True on a session address is gone in rlmesh 0.2: the env belongs \
                 to its serving process; an owner shutdown is server.shutdown() there",
            ));
        }
        // Boxed: held inline, the connect future overflows the stack of a run nested in a hook.
        let connect = crate::lockstep::ConnectOptions {
            suites: options.pair.0.clone(),
            post_quantum_integrity: options.pair.1,
            ..crate::lockstep::ConnectOptions::default()
        };
        let target = Box::pin(crate::lockstep::connect_model(&options.address, connect))
            .await
            .map_err(crate::env::client::lockstep_error)?;
        match target {
            crate::lockstep::ModelTarget::Gym(client) => {
                let connected = LockstepEnv::connected(client)?;
                Ok(Route {
                    env: DrivenEnv::Lockstep(connected.env),
                    contract: connected.contract,
                    num_envs: connected.num_envs,
                    subset_step: connected.subset_step,
                    defaults: connected.driver_defaults,
                })
            }
            crate::lockstep::ModelTarget::Robot { view, robot } => {
                let robot = RobotEnv::new(robot.as_str(), *view)?;
                Ok(Route {
                    contract: robot.contract.contract.clone(),
                    env: DrivenEnv::Robot(robot),
                    num_envs: 1,
                    subset_step: false,
                    defaults: DriverDefaults::unpublished(),
                })
            }
        }
    }
}

#[derive(Clone)]
pub(crate) enum DrivenEnv {
    Lockstep(LockstepEnv),
    Robot(RobotEnv),
}

#[async_trait]
impl RuntimeEnv for DrivenEnv {
    async fn reset(
        &mut self,
        request: EnvResetRequest,
    ) -> std::result::Result<RuntimeEnvReset, RuntimeError> {
        match self {
            Self::Lockstep(env) => env.reset(request).await,
            Self::Robot(env) => env.reset(request).await,
        }
    }

    async fn step(
        &mut self,
        request: EnvStepRequest,
    ) -> std::result::Result<RuntimeEnvStep, RuntimeError> {
        match self {
            Self::Lockstep(env) => env.step(request).await,
            Self::Robot(env) => env.step(request).await,
        }
    }

    async fn close(&mut self, timeout: Duration) -> std::result::Result<(), String> {
        match self {
            Self::Lockstep(env) => env.close(timeout).await,
            Self::Robot(env) => env.close(timeout).await,
        }
    }

    fn plays(&self) -> bool {
        match self {
            Self::Lockstep(env) => env.plays(),
            Self::Robot(env) => env.plays(),
        }
    }

    fn plans(&self) -> bool {
        match self {
            Self::Lockstep(env) => env.plans(),
            Self::Robot(env) => env.plans(),
        }
    }

    fn request_limit(&self) -> u64 {
        match self {
            Self::Lockstep(env) => env.request_limit(),
            Self::Robot(env) => env.request_limit(),
        }
    }

    async fn play(
        &mut self,
        request: EnvPlayRequest,
        ticks: tokio::sync::mpsc::UnboundedSender<RuntimeEnvTick>,
    ) -> std::result::Result<PlayEnded, RuntimeError> {
        match self {
            Self::Lockstep(env) => env.play(request, ticks).await,
            Self::Robot(env) => env.play(request, ticks).await,
        }
    }

    async fn render(
        &mut self,
        lane: u32,
    ) -> std::result::Result<Option<bytes::Bytes>, RuntimeError> {
        match self {
            Self::Lockstep(env) => env.render(lane).await,
            Self::Robot(env) => env.render(lane).await,
        }
    }

    async fn plan(
        &mut self,
        env_indices: Vec<u32>,
        actions: Vec<Vec<bytes::Bytes>>,
    ) -> std::result::Result<(), RuntimeError> {
        match self {
            Self::Lockstep(env) => env.plan(env_indices, actions).await,
            Self::Robot(env) => env.plan(env_indices, actions).await,
        }
    }
}

/// A lockstep env as the driver's env: resets and steps on leaf slabs,
/// the env's own timing reported beside each answer.
#[derive(Clone)]
pub struct LockstepEnv {
    client: crate::lockstep::LockstepClient,
}

impl LockstepEnv {
    /// The env `client` drives.
    pub fn new(client: crate::lockstep::LockstepClient) -> Self {
        Self { client }
    }

    pub(crate) fn client(&self) -> &crate::lockstep::LockstepClient {
        &self.client
    }

    /// Connects to the lockstep env at the participant address `address` for the runtime
    /// driver, checking what `Model.run` checks before it drives one: an autoreset mode and
    /// spaces the driver represents, and edition values it can read.
    ///
    /// # Errors
    /// [`ErrorExt::is_transient`](crate::ext::ErrorExt::is_transient) says
    /// whether retrying can succeed: a host not
    /// listening yet or an env not joined yet is transient; a key the host
    /// refuses, malformed edition values, or a contract the driver
    /// cannot represent is final.
    pub async fn connect(
        address: &str,
        options: crate::lockstep::ConnectOptions,
    ) -> Result<ConnectedEnv> {
        let client = crate::lockstep::connect(address, options)
            .await
            .map_err(crate::env::client::lockstep_error)?;
        Self::connected(client)
    }

    fn connected(client: crate::lockstep::LockstepClient) -> Result<ConnectedEnv> {
        let info = client.info();
        if info.contract.autoreset_mode == spaces::types::AutoresetMode::SameStep {
            return Err(Error::invalid_argument(
                "the runtime driver (Model.run) does not drive a SAME_STEP autoreset env; serve \
                 it with NEXT_STEP or DISABLED autoreset, or drive it with RemoteVectorEnv",
            ));
        }
        refuse_multi_discrete_start(&info.contract)?;
        Ok(ConnectedEnv {
            contract: info.contract.clone(),
            num_envs: (info.contract.num_envs as usize).max(1),
            subset_step: info.subset_step(),
            driver_defaults: info.driver_defaults(),
            env: Self::new(client),
        })
    }

    fn timing(&self) -> (Option<u64>, crate::timing::EndpointPhases) {
        let Some(timing) = self.client.last_timing() else {
            return (None, crate::timing::EndpointPhases::default());
        };
        (
            timing.total_ns,
            crate::timing::EndpointPhases {
                decode_ns: timing.decode_ns.unwrap_or(0),
                user_ns: timing.user_ns.unwrap_or(0),
                encode_ns: timing.encode_ns.unwrap_or(0),
                queue_ns: timing.queue_ns.unwrap_or(0),
                lane_skew_ns: timing.lane_skew_ns,
                ..crate::timing::EndpointPhases::default()
            },
        )
    }
}

#[async_trait]
impl RuntimeEnv for LockstepEnv {
    async fn reset(
        &mut self,
        request: EnvResetRequest,
    ) -> std::result::Result<RuntimeEnvReset, RuntimeError> {
        let (observation, info) = self
            .client
            .reset_leaves(
                &request.env_indices,
                &request.seeds,
                request.options.as_ref(),
                None,
            )
            .await
            .map_err(|e| lockstep_runtime_error("env.reset", e))?;
        let (endpoint_total_ns, phases) = self.timing();
        Ok(RuntimeEnvReset {
            observation,
            infos: info.as_ref().map(lowered),
            endpoint_total_ns,
            phases,
        })
    }

    async fn step(
        &mut self,
        request: EnvStepRequest,
    ) -> std::result::Result<RuntimeEnvStep, RuntimeError> {
        let step = self
            .client
            .step_leaves(&request.env_indices, &request.action, None)
            .await
            .map_err(|e| lockstep_runtime_error("env.step", e))?;
        let (endpoint_total_ns, phases) = self.timing();
        Ok(RuntimeEnvStep {
            observation: step.observation,
            rewards: step.rewards,
            terminated: step.terminated,
            truncated: step.truncated,
            infos: step.info.as_ref().map(lowered),
            endpoint_total_ns,
            phases,
        })
    }

    async fn close(&mut self, timeout: Duration) -> std::result::Result<(), String> {
        tokio::time::timeout(timeout, self.client.close())
            .await
            .map_err(|_| format!("the lockstep driver did not detach within {timeout:?}"))
    }

    fn plays(&self) -> bool {
        self.client.plays()
    }

    fn plans(&self) -> bool {
        self.client.plans()
    }

    fn request_limit(&self) -> u64 {
        self.client.request_limit()
    }

    async fn play(
        &mut self,
        request: EnvPlayRequest,
        ticks: tokio::sync::mpsc::UnboundedSender<RuntimeEnvTick>,
    ) -> std::result::Result<PlayEnded, RuntimeError> {
        let asks = crate::lockstep::PlayAsks {
            observe_every: request.observe_every,
            observe_at: request.observe_at,
            renders: request
                .renders
                .into_iter()
                .map(|(tick, lanes)| rlmesh_session::wire::TickLanes { tick, lanes })
                .collect(),
            max_hold_us: u32::try_from(request.max_hold.as_micros())
                .unwrap_or(u32::MAX)
                .max(1),
            max_reply_bytes: request.max_reply_bytes,
            observe_stop: true,
        };
        let mut out = |tick: crate::lockstep::LeafTick| {
            let timing = tick.timing;
            let phases = crate::timing::EndpointPhases {
                decode_ns: timing.decode_ns.unwrap_or(0),
                user_ns: timing.user_ns.unwrap_or(0),
                encode_ns: timing.encode_ns.unwrap_or(0),
                queue_ns: timing.queue_ns.unwrap_or(0),
                lane_skew_ns: timing.lane_skew_ns,
                ..crate::timing::EndpointPhases::default()
            };
            ticks
                .send(RuntimeEnvTick {
                    offset: tick.offset,
                    observed: tick.observation.is_some(),
                    step: RuntimeEnvStep {
                        observation: tick.observation.unwrap_or_default(),
                        rewards: tick.rewards,
                        terminated: tick.terminated,
                        truncated: tick.truncated,
                        infos: tick.info.as_ref().map(lowered),
                        endpoint_total_ns: timing.total_ns,
                        phases,
                    },
                    renders: tick.renders,
                })
                .map_err(|_| GymError::Closed("the driver stopped reading the play".into()))
        };
        let end = self
            .client
            .play_leaves(
                &request.env_indices,
                request.start,
                &request.actions,
                asks,
                &mut out,
            )
            .await
            .map_err(|e| lockstep_runtime_error("env.play", e))?;
        Ok(PlayEnded {
            played: end.played,
            stop: end.stop,
        })
    }

    async fn render(
        &mut self,
        lane: u32,
    ) -> std::result::Result<Option<bytes::Bytes>, RuntimeError> {
        self.client
            .render(lane, None)
            .await
            .map_err(|e| lockstep_runtime_error("env.render", e))
    }

    async fn plan(
        &mut self,
        env_indices: Vec<u32>,
        actions: Vec<Vec<bytes::Bytes>>,
    ) -> std::result::Result<(), RuntimeError> {
        self.client
            .plan_leaves(&env_indices, &actions, None)
            .await
            .map_err(|e| lockstep_runtime_error("env.plan", e))
    }
}

/// A lockstep robot as the driver's env: one lane, its action vector split
/// over its commanded parts ([`RobotContract`]).
#[derive(Clone)]
pub(crate) struct RobotEnv {
    view: Arc<GymView>,
    contract: Arc<RobotContract>,
    observation: Arc<spaces::SpaceSpec>,
}

impl RobotEnv {
    fn new(robot: &str, view: GymView) -> Result<Self> {
        let contract =
            RobotContract::of(robot, &view).map_err(crate::env::client::lockstep_error)?;
        let observation = contract
            .contract
            .observation_space
            .clone()
            .unwrap_or_default();
        Ok(Self {
            view: Arc::new(view),
            contract: Arc::new(contract),
            observation: Arc::new(observation),
        })
    }

    fn outcome(
        &self,
        operation: &'static str,
        step: ViewStep,
    ) -> std::result::Result<(Vec<bytes::Bytes>, Option<rlmesh_spaces::MetaMap>), RuntimeError>
    {
        let failed =
            |error: Error| RuntimeError::env_rpc_with_recoverability(operation, 0, false, error);
        let lockstep = |e| failed(crate::env::client::lockstep_error(e));
        let info = crate::lockstep::view::info(&step).map_err(lockstep)?;
        let observation = self
            .contract
            .observation(step.observation)
            .map_err(lockstep)?;
        let observation =
            rlmesh_spaces::leaves::encode_leaf_slab(&[observation], &self.observation)
                .map_err(|e| failed(Error::Protocol(e.to_string())))?;
        Ok((observation, Some(lowered(&info))))
    }
}

#[async_trait]
impl RuntimeEnv for RobotEnv {
    async fn reset(
        &mut self,
        request: EnvResetRequest,
    ) -> std::result::Result<RuntimeEnvReset, RuntimeError> {
        let options = crate::env::client::view_options(request.options);
        let step = self
            .view
            .reset(request.seeds.first().map(|s| *s as u64), &options)
            .await
            .map_err(|e| lockstep_runtime_error("env.reset", e))?;
        let (observation, infos) = self.outcome("env.reset", step)?;
        Ok(RuntimeEnvReset {
            observation,
            infos,
            endpoint_total_ns: None,
            phases: crate::timing::EndpointPhases::default(),
        })
    }

    async fn step(
        &mut self,
        request: EnvStepRequest,
    ) -> std::result::Result<RuntimeEnvStep, RuntimeError> {
        let [vector] = request.action.as_slice() else {
            return Err(lockstep_runtime_error(
                "env.step",
                GymError::Value(format!(
                    "{} action leaves, the robot takes one vector",
                    request.action.len()
                )),
            ));
        };
        let actions = self
            .contract
            .actions(vector)
            .map_err(|e| lockstep_runtime_error("env.step", e))?;
        let step = self
            .view
            .step(&actions)
            .await
            .map_err(|e| lockstep_runtime_error("env.step", e))?;
        let (reward, terminated, truncated) = (step.reward, step.terminated, step.truncated);
        let (observation, infos) = self.outcome("env.step", step)?;
        Ok(RuntimeEnvStep {
            observation,
            rewards: vec![reward],
            terminated: vec![terminated],
            truncated: vec![truncated],
            infos,
            endpoint_total_ns: None,
            phases: crate::timing::EndpointPhases::default(),
        })
    }

    async fn close(&mut self, timeout: Duration) -> std::result::Result<(), String> {
        tokio::time::timeout(timeout, self.view.close())
            .await
            .map_err(|_| format!("the lockstep robot's view did not detach within {timeout:?}"))
    }
}

fn lockstep_runtime_error(operation: &'static str, error: GymError) -> RuntimeError {
    let recoverable = error.is_recoverable();
    let source = match error {
        GymError::Env(error) => Error::Environment(error),
        GymError::Timeout(t) => Error::Timeout(t, None),
        GymError::Closed(why) => Error::Connection(why),
        other => Error::Protocol(other.to_string()),
    };
    RuntimeError::env_rpc_with_recoverability(operation, 0, recoverable, source)
}

/// Refuses, before the first reset, a model that cannot be known to compute the chunks an env of
/// `env_chunk` ticks needs ahead.
pub(crate) fn empty_report() -> RuntimeReport {
    RuntimeReport {
        session_id: format!("local-{}", std::process::id()),
        env_id: String::new(),
        total_steps: 0,
        total_episodes: 0,
        episodes: Vec::new(),
        telemetry: crate::run::runtime::telemetry::Snapshot {
            horizon: crate::run::runtime::telemetry::Horizon::Session,
            rows: Vec::new(),
        },
        advisories: Vec::new(),
        clock: None,
        transport: None,
    }
}

fn run_error(error: RuntimeError) -> Error {
    let recoverable = error.is_recoverable();
    let message = error.to_string();
    match error {
        RuntimeError::ModelRpc { source, .. } => source
            .and_then(|source| source.downcast::<Error>().ok())
            .map_or_else(
                || {
                    if recoverable {
                        Error::model_recoverable(message)
                    } else {
                        Error::model(message)
                    }
                },
                |error| *error,
            ),
        RuntimeError::EnvRpc { source, .. } => match source
            .and_then(|source| source.downcast::<Error>().ok())
            .map(|error| *error)
        {
            Some(Error::Connection(_)) => Error::Connection(message),
            Some(error @ Error::Timeout(..)) => error,
            Some(Error::Environment(env)) => {
                Error::Environment(crate::EnvironmentError { message, ..env })
            }
            _ => Error::Environment(crate::EnvironmentError {
                code: crate::ErrorCode::Internal,
                message,
                is_recoverable: recoverable,
                class: None,
            }),
        },
        RuntimeError::OperationTimeout { timeout, .. } => Error::Timeout(timeout, None),
        RuntimeError::Protocol(_) => Error::Protocol(message),
        RuntimeError::InvalidSpec(_) => Error::invalid_argument(message),
        _ => Error::Internal(message),
    }
}

/// An info map with every array as nested lists, the form the driver reads.
fn lowered(info: &rlmesh_spaces::MetaMap) -> rlmesh_spaces::MetaMap {
    info.iter()
        .map(|(key, value)| (key.clone(), value.lowered()))
        .collect()
}

fn refuse_multi_discrete_start(contract: &spaces::EnvContract) -> Result<()> {
    fn check(spec: &spaces::SpaceSpec, path: &str) -> Result<()> {
        match &spec.spec {
            Some(spaces::SpaceKind::MultiDiscrete(md)) if md.has_start() => {
                Err(Error::invalid_argument(format!(
                    "{path}: the run driver does not drive a MultiDiscrete with a \
                     start ({:?}) yet",
                    md.start
                )))
            }
            Some(spaces::SpaceKind::Dict(dict)) => dict
                .keys
                .iter()
                .zip(&dict.spaces)
                .try_for_each(|(key, child)| check(child, &format!("{path}[{key:?}]"))),
            Some(spaces::SpaceKind::Tuple(tuple)) => tuple
                .spaces
                .iter()
                .enumerate()
                .try_for_each(|(i, child)| check(child, &format!("{path}[{i}]"))),
            _ => Ok(()),
        }
    }
    for (name, space) in [
        ("observation_space", &contract.observation_space),
        ("action_space", &contract.action_space),
    ] {
        if let Some(space) = space {
            check(space, name)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use futures::FutureExt;

    use super::*;

    #[tokio::test]
    async fn a_cancelled_run_does_not_wait_for_an_env_that_never_answers() {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let (_, key) = rlmesh_session::address::launch_identity().unwrap();
        let address = format!("{}#{key}/env", listener.local_addr().unwrap());
        let options = super::super::worker::RunLocalOptions::parse(&address).unwrap();
        let cancellation = tokio_util::sync::CancellationToken::new();
        let mut handler = crate::model::random::RandomSampleHandler::default();
        let hooks = Arc::new(crate::run::runtime::NoopRuntimeHooks);
        let run = run_local(&mut handler, options, cancellation.clone(), hooks);
        let mut run = Box::pin(run);
        assert!(run.as_mut().now_or_never().is_none(), "it is connecting");
        cancellation.cancel();
        let ended = run.now_or_never().expect("the run ends at once");
        assert_eq!(ended.unwrap_err(), Error::Cancelled);
    }

    /// A model whose route is never resolved, as when its server does not answer.
    struct Silent(Arc<tokio::sync::Notify>);

    #[async_trait::async_trait]
    impl crate::model::handler::ModelRouteSetup for Silent {
        async fn resolve_adapter(
            &self,
            _: &str,
            _: &spaces::EnvContract,
            _: crate::model::handler::ResolveOptions,
        ) -> Result<crate::model::handler::RouteNeeds> {
            self.0.notify_one();
            std::future::pending().await
        }
    }

    #[async_trait::async_trait]
    impl ModelHandler for Arc<Silent> {
        async fn predict(
            &mut self,
            _: crate::model::types::ModelObservation,
        ) -> Result<Vec<spaces::SpaceValue>> {
            unreachable!("its route never resolves")
        }
        fn route_setup(&self) -> Option<Arc<dyn crate::model::handler::ModelRouteSetup>> {
            Some(self.clone())
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_cancelled_run_does_not_wait_for_a_model_server_that_never_answers() {
        let env = crate::run::tests::Steps::new();
        let server = crate::EnvServer::new(env, crate::EnvServerOptions::default()).unwrap();
        server.start().unwrap();
        let options = super::super::worker::RunLocalOptions::parse(server.address()).unwrap();
        let asked = Arc::new(tokio::sync::Notify::new());
        let mut handler = Arc::new(Silent(asked.clone()));
        let cancellation = tokio_util::sync::CancellationToken::new();
        let hooks = Arc::new(crate::run::runtime::NoopRuntimeHooks);
        let run = run_local(&mut handler, options, cancellation.clone(), hooks);
        let cancel = async {
            asked.notified().await;
            cancellation.cancel();
        };
        let (ended, ()) = tokio::join!(run, cancel);
        assert_eq!(ended.unwrap_err(), Error::Cancelled);
        server.shutdown_async().await.unwrap();
    }
}
