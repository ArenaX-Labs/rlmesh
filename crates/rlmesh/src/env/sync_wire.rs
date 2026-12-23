#![allow(missing_docs)]

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, mpsc};

use async_trait::async_trait;
use rlmesh_spaces::AutoresetMode;
use tokio::sync::oneshot;

use super::batch::{encode_frame, lane_frame, split_lanes, stack_lanes};
use super::error::EnvRuntimeError;
use super::request::{
    CloseRequest, CloseResult, RenderFrame, RenderRequest, RenderResult, ResetRequest, ResetResult,
    StepRequest, StepResult,
};
use super::traits;
use super::types::{
    CloseResult as VectorCloseResult, ResetRequest as VectorResetRequest,
    ResetResult as VectorResetResult, StepRequest as VectorStepRequest,
    StepResult as VectorStepResult,
};
use super::{Env, VectorEnv, VectorSeed};
use crate::binding::spaces;
use crate::specs::EnvContract;
use crate::value::place::{Edge, Place};
use crate::value::{meta_codec, space_codec};
use crate::{Error, ErrorClass, InfoDict, Metadata, Result, Value};

pub const UNKNOWN_ENV_ID: &str = "UnknownEnv-v1";

pub(crate) const AUTORESET_KEY: &str = "autoreset_mode";

pub(crate) fn autoreset_mode(metadata: Option<&Metadata>) -> Result<AutoresetMode> {
    let Some(value) = metadata.and_then(|metadata| metadata.get(AUTORESET_KEY)) else {
        return Ok(AutoresetMode::Disabled);
    };
    match value {
        Value::None => Err(Error::invalid_argument(
            "metadata[\"autoreset_mode\"] is present but None; set it to a gymnasium \
             AutoresetMode enum or one of \"NextStep\"/\"SameStep\"/\"Disabled\", or omit the \
             key entirely to default to DISABLED",
        )),
        Value::Text(mode) => match mode.as_str() {
            "NextStep" => Ok(AutoresetMode::NextStep),
            "Disabled" => Ok(AutoresetMode::Disabled),
            "SameStep" => Ok(AutoresetMode::SameStep),
            other => Err(Error::invalid_argument(format!(
                "unrecognized metadata[\"autoreset_mode\"] {other:?}; expected a gymnasium \
                 AutoresetMode enum or one of \"NextStep\"/\"SameStep\"/\"Disabled\""
            ))),
        },
        other => Err(Error::invalid_argument(format!(
            "metadata[\"autoreset_mode\"] must be a gymnasium AutoresetMode enum or one of \
             \"NextStep\"/\"SameStep\"/\"Disabled\", got {other:?}"
        ))),
    }
}

pub(crate) fn autoreset_word(mode: AutoresetMode) -> &'static str {
    match mode {
        AutoresetMode::NextStep => "NextStep",
        AutoresetMode::SameStep => "SameStep",
        AutoresetMode::Disabled => "Disabled",
    }
}

pub(crate) fn env_contract_of(env: &dyn Env) -> Result<EnvContract> {
    let metadata = env.metadata();
    let autoreset = autoreset_mode(metadata.as_ref())?;
    Ok(EnvContract::new(
        env.id()
            .filter(|id| !id.is_empty())
            .unwrap_or_else(|| UNKNOWN_ENV_ID.to_string()),
        env.observation_space().spec().clone(),
        env.action_space().spec().clone(),
        env.render_mode(),
        1,
        metadata,
        autoreset,
    ))
}

pub(crate) fn vector_contract_of(env: &dyn VectorEnv) -> Result<EnvContract> {
    let metadata = env.metadata();
    let autoreset = autoreset_mode(metadata.as_ref())?;
    Ok(EnvContract::new(
        env.id()
            .filter(|id| !id.is_empty())
            .unwrap_or_else(|| UNKNOWN_ENV_ID.to_string()),
        env.single_observation_space().spec().clone(),
        env.single_action_space().spec().clone(),
        env.render_mode(),
        env.num_envs(),
        metadata,
        autoreset,
    ))
}

pub(crate) fn authored_failure(op: &str, err: &Error) -> EnvRuntimeError {
    let mut source = err;
    while let Error::Attached(attached) = source {
        source = attached.error();
    }
    let (message, recoverable) = match source {
        Error::Environment(env) => (env.message.clone(), env.is_recoverable),
        _ => (err.to_string(), false),
    };
    if message == crate::lockstep::STOPPED_SERVING {
        return EnvRuntimeError::Runtime(message);
    }
    let text = format!("{op} failed: {message}");
    let class = source.class();
    if matches!(
        class,
        ErrorClass::ValueError
            | ErrorClass::TypeError
            | ErrorClass::RuntimeError
            | ErrorClass::OSError
            | ErrorClass::ConnectionError
            | ErrorClass::TimeoutError
    ) {
        return EnvRuntimeError::Raised {
            class: class.name().to_string(),
            message: text,
            recoverable,
        };
    }
    if recoverable {
        EnvRuntimeError::Recoverable(text)
    } else {
        EnvRuntimeError::Runtime(text)
    }
}

fn encode_failure(op: &str, err: Error) -> EnvRuntimeError {
    EnvRuntimeError::Runtime(format!(
        "{op} returned a value the wire cannot carry: {err}"
    ))
}

pub(super) fn observation_misfit(env: &str, space: &spaces::SpaceSpec, err: &Error) -> Error {
    Error::invalid_argument(format!(
        "env {env:?} returned an observation that doesn't fit its declared observation space \
         {space}: {err}"
    ))
}

struct Outgoing {
    env: String,
    space: spaces::SpaceSpec,
    edge: Edge,
}

impl Outgoing {
    fn new(contract: &spaces::EnvContract) -> Arc<Self> {
        Arc::new(Self {
            env: contract.id.clone(),
            space: contract.observation_space.clone().unwrap_or_default(),
            edge: Edge::of_env(contract),
        })
    }

    fn encode(
        &self,
        op: &str,
        observations: &[Value],
    ) -> std::result::Result<Vec<spaces::SpaceValue>, EnvRuntimeError> {
        let encoded = observations
            .iter()
            .map(|value| space_codec::value_at_edge(&self.space, value, Some(&self.edge)))
            .collect::<Result<Vec<_>>>()
            .map_err(|err| self.misfit(op, &err))?;
        for note in self.edge.take_notes() {
            let text = format!("env {:?}: {note}", self.env);
            crate::warnings::warn(crate::WarningCategory::UserWarning, text)
                .map_err(|err| authored_failure(op, &err))?;
        }
        Ok(encoded)
    }

    fn encode_one(
        &self,
        op: &str,
        observation: Value,
    ) -> std::result::Result<Option<spaces::SpaceValue>, EnvRuntimeError> {
        Ok(self.encode(op, &[observation])?.pop())
    }

    fn misfit(&self, op: &str, err: &Error) -> EnvRuntimeError {
        authored_failure(op, &observation_misfit(&self.env, &self.space, err))
    }
}

type Job<T> = Box<dyn FnOnce(&mut T) + Send>;

pub(crate) struct Actor<T> {
    tx: mpsc::Sender<Job<T>>,
}

pub(crate) struct ActorRunner<T> {
    rx: mpsc::Receiver<Job<T>>,
    target: T,
}

impl<T: Send + 'static> Actor<T> {
    pub(crate) fn spawn(
        name: String,
        target: T,
    ) -> Result<(Actor<T>, std::thread::JoinHandle<()>)> {
        let (actor, runner) = Actor::foreground(target);
        let thread = std::thread::Builder::new()
            .name(name)
            .spawn(move || runner.run())
            .map_err(|err| Error::Internal(format!("failed to spawn an env thread: {err}")))?;
        Ok((actor, thread))
    }

    pub(crate) fn foreground(target: T) -> (Actor<T>, ActorRunner<T>) {
        let (tx, rx) = mpsc::channel();
        (Actor { tx }, ActorRunner { rx, target })
    }

    pub(crate) async fn call<R: Send + 'static>(
        &self,
        op: &'static str,
        job: impl FnOnce(&mut T) -> std::result::Result<R, EnvRuntimeError> + Send + 'static,
    ) -> std::result::Result<R, EnvRuntimeError> {
        let (reply, rx) = oneshot::channel();
        let boxed: Job<T> = Box::new(move |target: &mut T| {
            let result = catch_unwind(AssertUnwindSafe(|| job(target)))
                .unwrap_or_else(|_| Err(EnvRuntimeError::Runtime(format!("{op} task panicked"))));
            let _ = reply.send(result);
        });
        self.tx.send(boxed).map_err(|_| {
            EnvRuntimeError::Runtime(format!("{op}: the serving thread has stopped"))
        })?;
        rx.await.unwrap_or_else(|_| {
            Err(EnvRuntimeError::Runtime(format!(
                "{op}: the serving thread has stopped"
            )))
        })
    }
}

impl<T> ActorRunner<T> {
    pub(crate) fn run(mut self) {
        for job in self.rx {
            job(&mut self.target);
        }
    }
}

struct LaneShape {
    outgoing: Arc<Outgoing>,
    action: spaces::SpaceSpec,
    contract: spaces::EnvContract,
}

enum LaneCalls {
    Inline(Box<dyn Env + Send>),
    Relayed(Actor<Box<dyn Env + Send>>),
}

pub(crate) struct SyncLane {
    shape: LaneShape,
    calls: LaneCalls,
}

impl SyncLane {
    pub(crate) fn new(env: Box<dyn Env + Send>, contract: &EnvContract) -> Result<SyncLane> {
        Ok(SyncLane {
            shape: lane_shape(contract)?,
            calls: LaneCalls::Inline(env),
        })
    }

    pub(crate) fn relayed(
        env: Box<dyn Env + Send>,
        contract: &EnvContract,
    ) -> Result<(SyncLane, ActorRunner<Box<dyn Env + Send>>)> {
        let (actor, runner) = Actor::foreground(env);
        Ok((
            SyncLane {
                shape: lane_shape(contract)?,
                calls: LaneCalls::Relayed(actor),
            },
            runner,
        ))
    }

    async fn run<R: Send + 'static>(
        &mut self,
        op: &'static str,
        job: impl FnOnce(&mut Box<dyn Env + Send>) -> std::result::Result<R, EnvRuntimeError>
        + Send
        + 'static,
    ) -> std::result::Result<R, EnvRuntimeError> {
        match &mut self.calls {
            LaneCalls::Inline(env) => catch_unwind(AssertUnwindSafe(|| job(env)))
                .unwrap_or_else(|_| Err(EnvRuntimeError::Runtime(format!("{op} task panicked")))),
            LaneCalls::Relayed(actor) => actor.call(op, job).await,
        }
    }
}

fn lane_shape(contract: &EnvContract) -> Result<LaneShape> {
    let wire = contract.to_wire()?;
    Ok(LaneShape {
        outgoing: Outgoing::new(&wire),
        action: contract.action_space().wire().clone(),
        contract: wire,
    })
}

fn info_to_wire(
    op: &str,
    info: &InfoDict,
) -> std::result::Result<Option<spaces::MetaMap>, EnvRuntimeError> {
    if info.is_empty() {
        return Ok(None);
    }
    meta_codec::metadata_to_wire(info)
        .map(Some)
        .map_err(|err| encode_failure(op, err))
}

fn frame_result(frame: Option<Value>) -> std::result::Result<RenderResult, EnvRuntimeError> {
    let frame = match frame {
        Some(frame) => encode_frame(&frame).map_err(|err| authored_failure("render", &err))?,
        None => None,
    };
    Ok(RenderResult {
        frame: frame.map(|frame| RenderFrame { frame }),
    })
}

#[async_trait]
impl traits::Env for SyncLane {
    fn observation_space(&self) -> &spaces::SpaceSpec {
        &self.shape.outgoing.space
    }

    fn action_space(&self) -> &spaces::SpaceSpec {
        &self.shape.action
    }

    fn env_contract(&self) -> &spaces::EnvContract {
        &self.shape.contract
    }

    async fn reset(
        &mut self,
        req: ResetRequest,
    ) -> std::result::Result<ResetResult, EnvRuntimeError> {
        let outgoing = Arc::clone(&self.shape.outgoing);
        self.run("reset", move |env| {
            let options = req.options.map(meta_codec::metadata_from_wire);
            let (observation, info) = env
                .reset(req.seed, options.as_ref())
                .map_err(|err| authored_failure("reset", &err))?;
            Ok(ResetResult {
                observation: outgoing.encode_one("reset", observation)?,
                info: info_to_wire("reset", &info)?,
                episode_id: None,
            })
        })
        .await
    }

    async fn plan(
        &mut self,
        actions: Vec<spaces::SpaceValue>,
    ) -> std::result::Result<(), EnvRuntimeError> {
        let action_space = self.shape.action.clone();
        self.run("plan", move |env| {
            let actions = actions
                .into_iter()
                .map(|action| space_codec::value_from_space(&action_space, action))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|err| EnvRuntimeError::InvalidValue(err.to_string()))?;
            env.plan(&actions)
                .map_err(|err| authored_failure("plan", &err))
        })
        .await
    }

    async fn step(&mut self, req: StepRequest) -> std::result::Result<StepResult, EnvRuntimeError> {
        let outgoing = Arc::clone(&self.shape.outgoing);
        let action_space = self.shape.action.clone();
        self.run("step", move |env| {
            let action = req
                .action
                .map(|action| space_codec::value_from_space(&action_space, action))
                .transpose()
                .map_err(|err| EnvRuntimeError::InvalidValue(err.to_string()))?;
            let (observation, reward, terminated, truncated, info) = env
                .step(action)
                .map_err(|err| authored_failure("step", &err))?;
            Ok(StepResult {
                observation: outgoing.encode_one("step", observation)?,
                reward,
                terminated,
                truncated,
                info: info_to_wire("step", &info)?,
            })
        })
        .await
    }

    async fn render(
        &mut self,
        _req: RenderRequest,
    ) -> std::result::Result<RenderResult, EnvRuntimeError> {
        self.run("render", |env| {
            frame_result(
                env.render()
                    .map_err(|err| authored_failure("render", &err))?,
            )
        })
        .await
    }

    async fn close(
        &mut self,
        _req: CloseRequest,
    ) -> std::result::Result<CloseResult, EnvRuntimeError> {
        self.run("close", |env| {
            env.close()
                .map(|()| CloseResult)
                .map_err(|err| authored_failure("close", &err))
        })
        .await
    }
}

pub(crate) struct SyncVector {
    actor: Actor<Box<dyn VectorEnv + Send>>,
    outgoing: Arc<Outgoing>,
    action: spaces::SpaceSpec,
    contract: spaces::EnvContract,
    num_envs: usize,
}

impl SyncVector {
    pub(crate) fn new(
        actor: Actor<Box<dyn VectorEnv + Send>>,
        contract: &EnvContract,
    ) -> Result<SyncVector> {
        let wire = contract.to_wire()?;
        Ok(SyncVector {
            actor,
            outgoing: Outgoing::new(&wire),
            action: contract.action_space().wire().clone(),
            contract: wire,
            num_envs: usize::try_from(contract.num_envs()).unwrap_or(usize::MAX),
        })
    }
}

fn vector_observations(
    op: &str,
    outgoing: &Outgoing,
    batch: Value,
    num_envs: usize,
) -> std::result::Result<Vec<spaces::SpaceValue>, EnvRuntimeError> {
    let lanes = split_lanes(
        &outgoing.space,
        batch,
        num_envs,
        &Place::root(Some(&outgoing.edge)),
    )
    .map_err(|err| outgoing.misfit(op, &err))?;
    outgoing.encode(op, &lanes)
}

/// The `final_obs` of a step in Gymnasium's SAME_STEP mode, one entry a lane and `None` for a lane
/// that goes on.
fn encode_finals(
    outgoing: &Outgoing,
    info: &mut crate::InfoDict,
    num_envs: usize,
) -> std::result::Result<(), EnvRuntimeError> {
    let Some(Value::List(lanes)) = info.get_mut("final_obs") else {
        return Ok(());
    };
    if lanes.len() != num_envs {
        return Ok(());
    }
    for last in lanes.iter_mut().filter(|last| **last != Value::None) {
        if let Some(encoded) = outgoing.encode_one("step", std::mem::replace(last, Value::None))? {
            *last = space_codec::value_from_space(&outgoing.space, encoded)
                .map_err(|err| authored_failure("step", &err))?;
        }
    }
    Ok(())
}

fn vector_seed(seeds: Vec<i64>) -> Option<VectorSeed> {
    match seeds.as_slice() {
        [] => None,
        [seed] => Some(VectorSeed::One(*seed)),
        _ => Some(VectorSeed::Each(seeds)),
    }
}

#[async_trait]
impl traits::VectorEnv for SyncVector {
    fn observation_space(&self) -> &spaces::SpaceSpec {
        &self.outgoing.space
    }

    fn steps_off_runtime(&self) -> bool {
        true
    }

    fn action_space(&self) -> &spaces::SpaceSpec {
        &self.action
    }

    fn num_envs(&self) -> usize {
        self.num_envs
    }

    fn env_contract(&self) -> &spaces::EnvContract {
        &self.contract
    }

    async fn reset(
        &mut self,
        req: VectorResetRequest,
    ) -> std::result::Result<VectorResetResult, EnvRuntimeError> {
        let outgoing = Arc::clone(&self.outgoing);
        let num_envs = self.num_envs;
        self.actor
            .call("reset", move |env| {
                let options = req.options.map(meta_codec::metadata_from_wire);
                let (observation, info) = env
                    .reset(vector_seed(req.seeds), options.as_ref())
                    .map_err(|err| authored_failure("reset", &err))?;
                Ok(VectorResetResult {
                    observations: vector_observations("reset", &outgoing, observation, num_envs)?,
                    info: info_to_wire("reset", &info)?,
                    episode_ids: Vec::new(),
                })
            })
            .await
    }

    async fn step(
        &mut self,
        req: VectorStepRequest,
    ) -> std::result::Result<VectorStepResult, EnvRuntimeError> {
        let outgoing = Arc::clone(&self.outgoing);
        let action_space = self.action.clone();
        let num_envs = self.num_envs;
        let same_step = self.contract.autoreset_mode == AutoresetMode::SameStep;
        self.actor
            .call("step", move |env| {
                let lanes = req
                    .actions
                    .into_iter()
                    .map(|action| space_codec::value_from_space(&action_space, action))
                    .collect::<crate::Result<Vec<_>>>()
                    .map_err(|err| EnvRuntimeError::InvalidValue(err.to_string()))?;
                let actions = stack_lanes(&action_space, lanes)
                    .map_err(|err| EnvRuntimeError::InvalidValue(err.to_string()))?;
                let (observation, rewards, terminated, truncated, mut info) = env
                    .step(actions)
                    .map_err(|err| authored_failure("step", &err))?;
                if same_step {
                    encode_finals(&outgoing, &mut info, num_envs)?;
                }
                Ok(VectorStepResult {
                    observations: vector_observations("step", &outgoing, observation, num_envs)?,
                    rewards,
                    terminated,
                    truncated,
                    info: info_to_wire("step", &info)?,
                    completed_episodes: Vec::new(),
                    episode_ids: Vec::new(),
                })
            })
            .await
    }

    async fn render(
        &mut self,
        req: RenderRequest,
    ) -> std::result::Result<RenderResult, EnvRuntimeError> {
        let (lane, lanes) = (req.env_index.unwrap_or(0), self.num_envs);
        self.actor
            .call("render", move |env| {
                let frames = env
                    .render()
                    .map_err(|err| authored_failure("render", &err))?;
                let frame = frames
                    .map(|frames| lane_frame(frames, lane, lanes))
                    .transpose()
                    .map_err(|err| authored_failure("render", &err))?;
                frame_result(frame)
            })
            .await
    }

    async fn close(
        &mut self,
        _req: CloseRequest,
    ) -> std::result::Result<VectorCloseResult, EnvRuntimeError> {
        self.actor
            .call("close", |env| {
                env.close()
                    .map(|()| VectorCloseResult::default())
                    .map_err(|err| authored_failure("close", &err))
            })
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spaces::{Discrete, DiscreteOptions, Space};
    use traits::Env as _;

    struct Panics;

    impl Env for Panics {
        fn observation_space(&self) -> Space {
            Discrete::new(2, DiscreteOptions::default()).unwrap().into()
        }
        fn action_space(&self) -> Space {
            Discrete::new(2, DiscreteOptions::default()).unwrap().into()
        }
        fn reset(
            &mut self,
            _seed: Option<i64>,
            _options: Option<&InfoDict>,
        ) -> Result<(Value, InfoDict)> {
            Ok((Value::Int(0), InfoDict::new()))
        }
        fn step(&mut self, _action: Option<Value>) -> Result<(Value, f64, bool, bool, InfoDict)> {
            panic!("the env's step panicked");
        }
    }

    async fn steps_twice(mut lane: SyncLane) {
        for _ in 0..2 {
            let error = lane.step(StepRequest::default()).await.unwrap_err();
            assert_eq!(
                error,
                EnvRuntimeError::Runtime("step task panicked".to_string())
            );
        }
    }

    #[tokio::test]
    async fn a_panicking_env_callback_is_a_runtime_error_and_the_lane_keeps_serving() {
        let contract = env_contract_of(&Panics).unwrap();
        steps_twice(SyncLane::new(Box::new(Panics), &contract).unwrap()).await;

        let (lane, runner) = SyncLane::relayed(Box::new(Panics), &contract).unwrap();
        let serving = std::thread::spawn(move || runner.run());
        steps_twice(lane).await;
        serving.join().unwrap();
    }
}
