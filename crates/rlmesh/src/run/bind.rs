//! `Binding<'a>`: a model bound to one env and stepped by hand.

use std::sync::Arc;
use std::time::Instant;

use super::hooks::LibraryContext;
use super::lent::{LentEnv, LentVectorEnv};
use super::native::OwnedMadeEnv;
use super::options::{BindOptions, check_horizon};
use super::runtime::telemetry::{Aggregator, Horizon, Source};
use super::runtime::{SRC_TRANSFORM_ACTION, SRC_TRANSFORM_OBS, record_transform};
use super::targets::{EnvKind, EnvTarget, ModelKind, ModelTarget};
use super::{EpisodeResult, LoopbackEnv, RunContext, RunHooks, RunResult, StepEvent};
use crate::drive::{
    CallerPort, CallerQueue, CallerSide, LocalEnv, block_on_caller, caller_channel,
    refuse_in_async_context,
};
use crate::model::handler::ModelHandler;
use crate::value::{meta_codec, space_codec};
use crate::{EnvContract, EnvServer, Error, InfoDict, MadeEnv, Metadata, Result, Value};

enum Local<'a> {
    Borrowed(LocalEnv<'a>),
    Made(OwnedMadeEnv),
}

enum HookSink<'a> {
    Borrowed(&'a mut dyn RunHooks),
    Owned(Box<dyn RunHooks>),
}

impl<'a> std::ops::Deref for HookSink<'a> {
    type Target = dyn RunHooks + 'a;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Borrowed(hooks) => &**hooks,
            Self::Owned(hooks) => &**hooks,
        }
    }
}
impl<'a> std::ops::DerefMut for HookSink<'a> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        match self {
            Self::Borrowed(hooks) => &mut **hooks,
            Self::Owned(hooks) => &mut **hooks,
        }
    }
}

struct Track<'a> {
    hooks: HookSink<'a>,
    success_keys: Vec<String>,
    episodes: Vec<EpisodeResult>,
    index: i64,
    seed: Option<i64>,
    steps: i64,
    reward: f64,
    started: Instant,
    predict_ms: Vec<f64>,
    step_ms: Vec<f64>,
    info: InfoDict,
    last: Value,
    telemetry: Aggregator,
    asked: super::Flow,
    stop_reason: Option<String>,
}

type Transform = fn(&mut dyn RunHooks, i64, i64, &Value) -> Result<Option<Value>>;

impl Track<'_> {
    fn transform(
        &mut self,
        source: Source,
        call: Transform,
        value: &Value,
    ) -> Result<Option<Value>> {
        let started = Instant::now();
        let replaced = call(&mut *self.hooks, self.index, self.steps, value)?;
        if replaced.is_some() {
            record_transform(&mut self.telemetry, source, started.elapsed());
        }
        let flow = self.hooks.take_flow();
        self.ask(flow);
        Ok(replaced)
    }

    /// Notes a hook's `flow`: a stop's reason, and the first ask to end the episode.
    fn ask(&mut self, flow: super::Flow) {
        if let super::Flow::Stop(_) = &flow
            && self.stop_reason.is_none()
        {
            self.stop_reason = flow.clone().hook_reason();
        }
        if self.asked == super::Flow::Continue {
            self.asked = flow;
        }
    }

    /// Why a hook asked to end the episode since the last call, taken.
    fn ended(&mut self) -> Option<String> {
        std::mem::take(&mut self.asked).hook_reason()
    }
}

/// A model bound to one env lane; see [`Model::bind`](crate::Model::bind).
pub struct Binding<'a> {
    inner: Option<crate::model::bind::Binding>,
    contract: Option<EnvContract>,
    context: Arc<LibraryContext>,
    local: Option<Local<'a>>,
    queue: CallerQueue,
    loopback: Option<EnvServer>,
    shutdown: Option<&'a EnvServer>,
    close_env: bool,
    done: Arc<std::sync::atomic::AtomicBool>,
    cancel: tokio_util::sync::CancellationToken,
    track: Option<Track<'a>>,
    adapted: Option<crate::binding::model::OwnedTarget>,
}

impl std::fmt::Debug for Binding<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Binding")
            .field("done", &self.done)
            .field("closed", &self.inner.is_none())
            .finish_non_exhaustive()
    }
}

fn closed_error() -> Error {
    Error::Runtime("the binding is closed".into())
}

impl<'a> Binding<'a> {
    pub(crate) fn create(
        model: ModelTarget<'a>,
        env: EnvTarget<'a>,
        options: BindOptions<'a>,
    ) -> Result<Binding<'a>> {
        refuse_in_async_context("bind")?;
        let BindOptions {
            close_env,
            replan_every: execution_horizon,
            hooks,
            view,
        } = options;
        if view.is_some() {
            return Err(Error::Type(
                "view= is not supported by the native binding loop".into(),
            ));
        }
        let context = LibraryContext::new();
        let beside = match &model.0 {
            ModelKind::Remote(model) => Some(model.address().to_string()),
            _ => None,
        };
        let (handler, execution_horizon): (Box<dyn ModelHandler>, _) = match model.0 {
            ModelKind::Model(model) => {
                let shared = model.shared();
                shared.check_not_reentrant("bind()")?;
                shared.admit()?;
                if let Some(horizon) = execution_horizon {
                    check_horizon(horizon, shared.decl.native_chunk)?;
                }
                let execution_horizon = shared.decl.resolve_horizon(execution_horizon)?;
                check_horizon(execution_horizon, shared.decl.native_chunk)?;
                crate::editions::resolve_workflow_edition(shared.decl.workflow_edition.as_deref())?;
                if execution_horizon > 1 && !shared.decl.has_chunk() {
                    crate::warnings::warn(
                        crate::WarningCategory::UserWarning,
                        format!(
                            "replan_every={execution_horizon} was requested but the model \
                             defines no predict_chunk(); running un-chunked."
                        ),
                    )?;
                }
                let handler = crate::model::bridge::engine_handler_configured(
                    Arc::clone(shared),
                    shared.decl.trust_entrypoints,
                    None,
                    Some(context.clone()),
                );
                (Box::new(handler), execution_horizon)
            }
            ModelKind::Remote(model) => {
                if !crate::address::is_v2(model.address()) {
                    return Err(Error::invalid_argument(format!(
                        "bind: {:?} is a v1 model endpoint, which rlmesh 0.2 no longer dials; \
                         reach a served model by its participant address (e.g. \
                         'lab:7447/openpi')",
                        model.address()
                    )));
                }
                let timeout = model
                    .connect_timeout()
                    .unwrap_or(super::native::SERVED_CONNECT);
                if let Some(horizon) = execution_horizon {
                    check_horizon(horizon, None)?;
                }
                let execution_horizon = match execution_horizon {
                    Some(horizon) => horizon,
                    None => crate::drive::block_on_library(
                        crate::lockstep::ServedModel::default_execution_horizon(
                            model.address(),
                            timeout,
                        ),
                    )?
                    .unwrap_or(1),
                };
                check_horizon(execution_horizon, None)?;
                let handler = model.served(timeout);
                (Box::new(handler), execution_horizon)
            }
            ModelKind::Prepared(model) => {
                if let Some(horizon) = execution_horizon {
                    check_horizon(horizon, model.native_chunk)?;
                }
                let horizon = super::options::resolve_execution_horizon(
                    execution_horizon.map(i128::from),
                    model.execution_horizon.map(i128::from),
                    None,
                    model.native_chunk,
                )?;
                crate::editions::resolve_workflow_edition(model.workflow_edition.as_deref())?;
                if horizon > 1 && model.has_chunk == Some(false) {
                    crate::warnings::warn(
                        crate::WarningCategory::UserWarning,
                        format!(
                            "replan_every={horizon} was requested but the model defines no predict_chunk(); running un-chunked."
                        ),
                    )?;
                }
                (model.handler, horizon)
            }
            ModelKind::Random => {
                let execution_horizon = execution_horizon.unwrap_or(1);
                check_horizon(execution_horizon, None)?;
                (
                    Box::<crate::model::random::RandomSampleHandler>::default(),
                    execution_horizon,
                )
            }
        };
        let (port, queue) = caller_channel();
        let mut binding = Binding {
            inner: None,
            contract: None,
            context,
            local: None,
            queue,
            loopback: None,
            shutdown: None,
            close_env,
            done: Arc::new(std::sync::atomic::AtomicBool::new(true)),
            cancel: tokio_util::sync::CancellationToken::new(),
            track: None,
            adapted: None,
        };
        let mut invite_at = None;
        let address = match env.0 {
            EnvKind::Address(address) => {
                super::options::check_address_close(&address, close_env)?;
                address
            }
            EnvKind::Adapted(adapter) => {
                binding.adapted = Some(crate::binding::model::OwnedTarget::new(adapter, close_env));
                let target = binding
                    .adapted
                    .as_mut()
                    .expect("installed target")
                    .open(crate::binding::model::caller_port(port.clone()))?;
                super::options::check_address_close(
                    &target.address,
                    close_env && target.close_over_wire,
                )?;
                // A served model joins only an env on a session; a pair env has none.
                invite_at = target
                    .invite_at
                    .filter(|_| crate::lockstep::pair::env_over_session());
                target.address
            }

            EnvKind::Server(server) => {
                if close_env {
                    binding.shutdown = Some(server);
                }
                server.address().to_string()
            }
            EnvKind::Remote(_) => {
                return Err(Error::Type(
                    "bind(RemoteEnv(address)) is gone in rlmesh 0.2: an open RemoteEnv holds \
                     its env's lease, so close it and pass the address: bind(address)"
                        .into(),
                ));
            }
            EnvKind::Env(env) => {
                binding.serve(Local::Borrowed(LocalEnv::Env(env)), &port, None, &beside)?
            }
            EnvKind::Vector(env) => {
                binding.serve(Local::Borrowed(LocalEnv::Vector(env)), &port, None, &beside)?
            }
            EnvKind::Factory(mut factory) => {
                let own = factory.local_edition()?;
                let made = OwnedMadeEnv(Some(factory.make()?), false);
                binding.serve(Local::Made(made), &port, Some(own), &beside)?
            }
        };
        let inner = binding.drive(crate::model::bind::Binding::connect(
            handler,
            &address,
            invite_at.as_deref(),
            execution_horizon,
        ))?;
        let contract = EnvContract::from_wire(inner.contract())?;
        binding.context.connect(contract.clone());
        binding.contract = Some(contract);
        binding.inner = Some(inner);
        if let Some(hooks) = hooks {
            binding.attach_hooks(HookSink::Borrowed(hooks))?;
        }
        Ok(binding)
    }

    #[doc(hidden)]
    pub(crate) fn observe(
        &mut self,
        hooks: Box<dyn RunHooks>,
        presentation: Box<dyn crate::binding::model::Presentation>,
    ) -> Result<()> {
        self.context.set_presentation(Some(presentation));
        self.attach_hooks(HookSink::Owned(hooks))
    }

    fn attach_hooks(&mut self, hooks: HookSink<'a>) -> Result<()> {
        let success_keys = self.inner.as_ref().map_or_else(
            || crate::editions::DriverDefaults::unpublished().success_info_keys,
            |inner| inner.driver_defaults().success_info_keys.clone(),
        );
        let track = self.track.insert(Track {
            hooks,
            success_keys,
            episodes: Vec::new(),
            index: -1,
            seed: None,
            steps: 0,
            reward: 0.0,
            started: Instant::now(),
            predict_ms: Vec::new(),
            step_ms: Vec::new(),
            info: InfoDict::new(),
            last: Value::None,
            telemetry: Aggregator::default(),
            asked: super::Flow::Continue,
            stop_reason: None,
        });
        track.hooks.on_run_start(self.context.clone())?;
        let flow = track.hooks.take_flow();
        track.ask(flow);
        track.asked = super::Flow::Continue;
        Ok(())
    }

    fn serve(
        &mut self,
        local: Local<'a>,
        port: &CallerPort,
        edition: Option<String>,
        beside: &Option<String>,
    ) -> Result<String> {
        self.local = Some(local);
        let lent = match self.side().env {
            Some(LocalEnv::Env(env)) => {
                LoopbackEnv::Env(Box::new(LentEnv::new(&*env, port.clone())))
            }
            Some(LocalEnv::Vector(env)) => {
                LoopbackEnv::Vector(Box::new(LentVectorEnv::new(&*env, port.clone())))
            }
            None => return Err(Error::Internal("no local env to serve".into())),
        };
        let server = EnvServer::loopback(lent, edition, beside.as_deref())?;
        server.start()?;
        let address = server.address().to_string();
        self.loopback = Some(server);
        Ok(address)
    }

    fn side(&mut self) -> CallerSide<'_> {
        let env = match &mut self.local {
            Some(Local::Borrowed(LocalEnv::Env(env))) => Some(LocalEnv::Env(&mut **env)),
            Some(Local::Borrowed(LocalEnv::Vector(env))) => Some(LocalEnv::Vector(&mut **env)),
            Some(Local::Made(OwnedMadeEnv(Some(MadeEnv::Env(env)), _))) => {
                Some(LocalEnv::Env(&mut **env))
            }
            Some(Local::Made(OwnedMadeEnv(Some(MadeEnv::Vector(env)), _))) => {
                Some(LocalEnv::Vector(&mut **env))
            }
            _ => None,
        };
        CallerSide { env, hooks: None }
    }

    #[doc(hidden)]
    pub(crate) fn cancellation(&mut self) -> tokio_util::sync::CancellationToken {
        self.cancel = tokio_util::sync::CancellationToken::new();
        self.cancel.clone()
    }

    fn drive<F, T>(&mut self, future: F) -> Result<T>
    where
        F: std::future::Future<Output = Result<T>>,
    {
        let mut queue = std::mem::replace(&mut self.queue, caller_channel().1);
        let cancel = self.cancel.clone();
        let call = async {
            tokio::select! {
                result = future => result,
                _ = cancel.cancelled() => Err(Error::Cancelled),
            }
        };
        let out = block_on_caller(call, &mut queue, &mut self.side());
        self.queue = queue;
        out
    }

    fn engine(&mut self) -> Result<crate::model::bind::Binding> {
        refuse_in_async_context("Binding")?;
        self.inner.take().ok_or_else(closed_error)
    }

    /// Ends the live episode, if any, and starts the next: seeded with
    /// `seed`, with the model's reset options under `options`. Returns its
    /// first observation and the reset's info.
    pub fn reset(
        &mut self,
        seed: Option<i64>,
        options: Option<&InfoDict>,
    ) -> Result<(Value, InfoDict)> {
        let options = options.map(meta_codec::metadata_to_wire).transpose()?;
        if self.inner.is_none() {
            return Err(closed_error());
        }
        self.end_episode(false, true, None)?;
        let mut inner = self.engine()?;
        let out = self.drive(inner.reset(seed, options));
        self.inner = Some(inner);
        let (observation, info) = out?;
        self.done.store(false, std::sync::atomic::Ordering::Release);
        let observation =
            space_codec::value_from_space(self.contract().observation_space().wire(), observation)?;
        let info = info.map_or_else(Metadata::new, meta_codec::metadata_from_wire);
        if let Some(track) = &mut self.track {
            track.index += 1;
            track.seed = seed;
            track.steps = 0;
            track.reward = 0.0;
            track.started = Instant::now();
            track.predict_ms.clear();
            track.step_ms.clear();
            track.info = info.clone();
            track.asked = super::Flow::Continue;
            let flow = track.hooks.on_episode_start(track.index, seed)?;
            track.ask(flow);
        }
        let mut ended = self.track.as_mut().and_then(Track::ended);
        let observation = match ended {
            Some(_) => observation,
            None => self.transform_observation(observation)?,
        };
        ended = ended.or_else(|| self.track.as_mut().and_then(Track::ended));
        if let Some(track) = &mut self.track {
            track.last = observation.clone();
            self.context.frame(&super::RunFrame {
                observation: &observation,
                episode: track.index,
                seed,
                steps: 0,
                reward: 0.0,
                outcome: "",
                predict_ms: 0.0,
                step_ms: 0.0,
                elapsed_s: track.started.elapsed().as_secs_f64(),
            })?;
        }
        if ended.is_some() {
            self.end_episode(false, true, ended)?;
        }
        Ok((observation, info))
    }

    /// One env step under `action`, or the model's when `None`:
    /// `(observation, reward, terminated, truncated, info)`.
    pub fn step(&mut self, action: Option<Value>) -> Result<(Value, f64, bool, bool, InfoDict)> {
        if self.done() {
            return Err(Error::Runtime(
                "the episode ended; reset to start the next".into(),
            ));
        }
        let action = action
            .map(|action| {
                space_codec::value_to_space(self.contract().action_space().wire(), &action)
            })
            .transpose()?;
        let mut inner = self.engine()?;
        let planned = self.drive(inner.act(action));
        self.inner = Some(inner);
        let (action, predict) = planned?;
        let (action, hooked) = self.transform_action(action)?;
        if let Some(track) = &mut self.track
            && let Some(reason) = track.ended()
        {
            let observation = track.last.clone();
            self.end_episode(false, true, Some(reason))?;
            return Ok((observation, 0.0, false, true, InfoDict::new()));
        }
        let mut inner = self.engine()?;
        let out = self.drive(inner.step(&action));
        self.inner = Some(inner);
        let step = out?;
        let mut observation = space_codec::value_from_space(
            self.contract().observation_space().wire(),
            step.observation,
        )?;
        let info = step
            .info
            .map_or_else(Metadata::new, meta_codec::metadata_from_wire);
        let mut truncated = step.truncated;
        let mut reason = None;
        let predict_ms = predict.as_secs_f64() * 1000.0;
        let step_ms = step.env.as_secs_f64() * 1000.0;
        if let Some((track, action)) = self.track.as_mut().zip(hooked) {
            track.steps += 1;
            track.reward += step.reward;
            track.predict_ms.push(predict_ms);
            track.step_ms.push(step_ms);
            track.info = info.clone();
            if self.context.directive()? != super::Flow::Continue {
                truncated = true;
            }
            let context: Arc<dyn RunContext> = self.context.clone();
            let before = std::mem::replace(&mut track.last, Value::None);
            let flow = track.hooks.on_step(&StepEvent {
                read: super::read::read_fn(context, before.clone()),
                episode: track.index,
                seed: track.seed,
                step: track.steps - 1,
                observation: before,
                action,
                reward: step.reward,
                terminated: step.terminated,
                truncated,
                info: info.clone(),
                predict_ms,
                step_ms,
                final_observation: (step.terminated || truncated).then(|| observation.clone()),
            })?;
            track.ask(flow);
            reason = track.ended().filter(|_| !step.terminated && !truncated);
        }
        if reason.is_none() && !step.terminated && !truncated {
            observation = self.transform_observation(observation)?;
            reason = self.track.as_mut().and_then(Track::ended);
        }
        truncated |= reason.is_some();
        let ended = step.terminated || truncated;
        if let Some(track) = &mut self.track {
            track.last = observation.clone();
            self.context.frame(&super::RunFrame {
                observation: &observation,
                episode: track.index,
                seed: track.seed,
                steps: track.steps,
                reward: track.reward,
                outcome: outcome_word(step.terminated, step.truncated, &info, &track.success_keys),
                predict_ms,
                step_ms,
                elapsed_s: track.started.elapsed().as_secs_f64(),
            })?;
        }
        if ended {
            self.end_episode(step.terminated, truncated, reason)?;
        }
        Ok((observation, step.reward, step.terminated, truncated, info))
    }

    /// The hooks' observation in place of `observation`, which the model's
    /// next predict then sees.
    fn transform_observation(&mut self, observation: Value) -> Result<Value> {
        let Some(track) = &mut self.track else {
            return Ok(observation);
        };
        let replaced = track
            .transform(
                SRC_TRANSFORM_OBS,
                |hooks, episode, step, value| hooks.transform_observation(episode, step, value),
                &observation,
            )
            .and_then(|replaced| {
                let Some(replaced) = replaced else {
                    return Ok(observation);
                };
                let space = self
                    .contract
                    .as_ref()
                    .expect("a binding connects at creation")
                    .observation_space();
                let wire = space_codec::value_to_space(space.wire(), &replaced)?;
                self.inner
                    .as_mut()
                    .ok_or_else(closed_error)?
                    .replace_observation(&wire)?;
                Ok(replaced)
            });
        replaced.map_err(|error| self.abort(error))
    }

    /// The hooks' action in place of `action`, and, with hooks, that action
    /// as they see it.
    fn transform_action(
        &mut self,
        action: rlmesh_spaces::SpaceValue,
    ) -> Result<(rlmesh_spaces::SpaceValue, Option<Value>)> {
        let Some(track) = &mut self.track else {
            return Ok((action, None));
        };
        let space = self
            .contract
            .as_ref()
            .expect("a binding connects at creation")
            .action_space()
            .wire();
        let replaced = space_codec::value_from_space(space, action.clone()).and_then(|value| {
            match track.transform(
                SRC_TRANSFORM_ACTION,
                |hooks, episode, step, value| hooks.transform_action(episode, step, value),
                &value,
            )? {
                Some(value) => Ok((space_codec::value_to_space(space, &value)?, Some(value))),
                None => Ok((action, Some(value))),
            }
        });
        replaced.map_err(|error| self.abort(error))
    }

    /// Ends the live episode without a result, as a failed hook ends a run's.
    fn abort(&mut self, error: Error) -> Error {
        if !self.done.swap(true, std::sync::atomic::Ordering::AcqRel)
            && let Ok(mut inner) = self.engine()
        {
            let _ = self.drive(inner.end());
            self.inner = Some(inner);
        }
        error
    }

    fn end_episode(
        &mut self,
        terminated: bool,
        truncated: bool,
        end_reason: Option<String>,
    ) -> Result<()> {
        if self.done.swap(true, std::sync::atomic::Ordering::AcqRel) {
            return Ok(());
        }
        let mut inner = self.engine()?;
        let ended = self.drive(inner.end());
        self.inner = Some(inner);
        ended?;
        let Some(track) = &mut self.track else {
            return Ok(());
        };
        let mean = |values: &[f64]| {
            (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
        };
        let result = EpisodeResult {
            index: track.index,
            seed: track.seed,
            steps: track.steps,
            reward: track.reward,
            terminated,
            truncated,
            success: info_success(&track.success_keys, &track.info),
            duration_s: track.started.elapsed().as_secs_f64(),
            predict_ms: mean(&track.predict_ms),
            step_ms: mean(&track.step_ms),
            trial: None,
            end_reason,
        };
        track.episodes.push(result.clone());
        track.hooks.on_episode_end(&result)
    }

    /// Whether the episode ended (or none started yet).
    pub fn done(&self) -> bool {
        self.done.load(std::sync::atomic::Ordering::Acquire)
    }

    #[doc(hidden)]
    pub(crate) fn done_flag(&self) -> Arc<std::sync::atomic::AtomicBool> {
        self.done.clone()
    }

    #[doc(hidden)]
    pub(crate) fn renderer(&self) -> Result<Arc<dyn Fn() -> Result<Value> + Send + Sync>> {
        Ok(self.inner.as_ref().ok_or_else(closed_error)?.renderer())
    }

    /// The env's contract.
    pub fn contract(&self) -> &EnvContract {
        self.contract
            .as_ref()
            .expect("a binding connects at creation")
    }

    /// The env's render mode (`""` when it declares none).
    pub fn render_mode(&self) -> &str {
        self.contract().render_mode().unwrap_or_default()
    }

    /// Lanes a binding drives: one.
    pub fn num_envs(&self) -> u64 {
        1
    }

    /// Read a role or leaf from an observation.
    pub fn read(&self, observation: &Value, item: impl Into<super::ReadItem>) -> Result<Value> {
        self.context.read(observation, &item.into())
    }

    /// The env's image roles and its `render()` source.
    pub fn frame_sources(&mut self) -> Result<super::FrameSources<'_>> {
        let roles = super::read::image_roles(Some(self.contract()))?;
        let label = super::read::render_label(self.contract(), &roles);
        let render = label
            .as_ref()
            .map(|_| super::RenderFn::new(|| self.render()));
        Ok(super::FrameSources {
            roles,
            render_label: label,
            render,
        })
    }

    /// The env's rendered frame, or `Value::None`.
    pub fn render(&mut self) -> Result<Value> {
        let rendered = match self.side().env {
            Some(LocalEnv::Env(env)) => env.render(),
            Some(LocalEnv::Vector(env)) => env.render(),
            None => {
                let inner = self.engine()?;
                let png = self.drive(inner.render());
                self.inner = Some(inner);
                png?.map(|png| crate::env::client::decode_render_png(&png))
                    .transpose()
            }
        };
        Ok(rendered?.unwrap_or(Value::None))
    }

    /// Ends the episode and releases the env: closes a factory's env (and a
    /// local or served one under `close_env`). Never closes the model;
    /// idempotent.
    pub fn close(&mut self) -> Result<()> {
        let Some(inner) = self.inner.take() else {
            return Ok(());
        };
        refuse_in_async_context("Binding::close")?;
        self.inner = Some(inner);
        let ended = self.end_episode(false, true, None);
        let inner = self.inner.take().ok_or_else(closed_error)?;
        self.context.close();
        let mut result = ended.and(self.drive(inner.close()));
        self.queue = caller_channel().1;
        if let Some(server) = self.loopback.take() {
            result = result.and(server.shutdown());
        }
        if let Some(server) = self.shutdown.take() {
            result = result.and(server.shutdown());
        }
        let closed = match self.local.take() {
            Some(Local::Made(mut made)) => {
                made.1 = true;
                match made.0.take() {
                    Some(MadeEnv::Env(mut env)) => env.close(),
                    Some(MadeEnv::Vector(mut env)) => env.close(),
                    None => Ok(()),
                }
            }
            Some(Local::Borrowed(LocalEnv::Env(env))) if self.close_env => env.close(),
            Some(Local::Borrowed(LocalEnv::Vector(env))) if self.close_env => env.close(),
            _ => Ok(()),
        };
        let mut result = result.and(closed);
        if let Some(mut target) = self.adapted.take() {
            result = result.and(target.release());
        }
        if let Some(mut track) = self.track.take() {
            let episodes = track.episodes;
            result = result.and(track.hooks.on_run_end(&RunResult {
                episodes,
                telemetry: super::results::telemetry_rows(
                    &track.telemetry.snapshot(Horizon::Session),
                ),
                stop_reason: track.stop_reason,
                ..RunResult::default()
            }));
        }
        self.context.set_presentation(None);
        result
    }
}

impl Drop for Binding<'_> {
    fn drop(&mut self) {
        if self.inner.is_none() {
            return;
        }
        if crate::drive::in_async_context() {
            if let Some(inner) = self.inner.take() {
                crate::drive::runtime().spawn(async move {
                    let _ = inner.close().await;
                });
            }
            return;
        }
        let _ = self.close();
    }
}

/// The viewer's word for how a step ended its episode (`""` while it runs).
pub(crate) fn outcome_word(
    terminated: bool,
    truncated: bool,
    info: &InfoDict,
    success_keys: &[String],
) -> &'static str {
    if !terminated && !truncated {
        return "";
    }
    match info_success(success_keys, info) {
        Some(true) => "success",
        Some(false) if terminated => "failure",
        Some(false) => "timeout",
        None if terminated => "done",
        None => "timeout",
    }
}

fn info_success(keys: &[String], info: &InfoDict) -> Option<bool> {
    keys.iter().find_map(|key| match info.get(key.as_str())? {
        Value::Bool(flag) => Some(*flag),
        Value::Int(value) => Some(*value != 0),
        Value::Float(value) => Some(*value != 0.0),
        _ => None,
    })
}
