//! `run`: a model against an environment, with the program's hooks.

use std::time::Duration;

use napi::bindgen_prelude::Either;
use napi::{Result, tokio};
use napi_derive::napi;
use rlmesh::adapters::Image;
use rlmesh::binding::model::served_model;
use rlmesh::clock::{Span, Stepped};
use rlmesh::ext::CancelToken;
use rlmesh::{
    EnvTarget, EpisodeResult, Error, Flow, RunHooks, RunOptions, RunResult, StepEvent, Value,
};
use tokio_util::sync::CancellationToken;

use crate::call::{Callback, ask, blocking};
use crate::env::{CALL_GRACE, NativeEnv};
use crate::errors::{core_err, invalid};
use crate::model::NativeModel;
use crate::value::Js;

/// One step of a run. The values cross only when they are read.
#[napi]
pub struct NativeStep(StepEvent);

#[napi]
impl NativeStep {
    #[napi(getter)]
    pub fn episode(&self) -> i64 {
        self.0.episode
    }
    #[napi(getter)]
    pub fn seed(&self) -> Option<i64> {
        self.0.seed
    }
    #[napi(getter)]
    pub fn step(&self) -> i64 {
        self.0.step
    }
    #[napi(getter)]
    pub fn reward(&self) -> f64 {
        self.0.reward
    }
    #[napi(getter)]
    pub fn terminated(&self) -> bool {
        self.0.terminated
    }
    #[napi(getter)]
    pub fn truncated(&self) -> bool {
        self.0.truncated
    }
    #[napi(getter)]
    pub fn observation(&self) -> Js {
        Js(self.0.observation.clone())
    }
    #[napi(getter)]
    pub fn action(&self) -> Js {
        Js(self.0.action.clone())
    }
    #[napi(getter)]
    pub fn info(&self) -> Js {
        Js(Value::Dict(self.0.info.clone()))
    }

    /// The observation's value under `role`, and its shape when it is an array.
    #[napi]
    pub fn read(&self, role: String) -> Result<Read> {
        let item = if role.starts_with("image/") {
            // Whatever the environment's layout, `[height, width, channels]`.
            Image::new(role.as_str()).into()
        } else {
            role.as_str().into()
        };
        let value = (self.0.read)(&item).map_err(|err| core_err(&err))?;
        let shape = match &value {
            Value::Tensor(tensor) => tensor.shape().iter().map(|n| *n as u32).collect(),
            _ => Vec::new(),
        };
        Ok(Read {
            value: Js(value),
            shape,
        })
    }
}

#[napi(object, object_from_js = false)]
pub struct Read {
    pub value: Js,
    pub shape: Vec<u32>,
}

/// What a hook asked for: `episode` or `run` to end.
#[napi(object, object_to_js = false)]
pub struct Ending {
    pub end: Option<String>,
    pub reason: Option<String>,
}

impl Ending {
    fn flow(self) -> Flow {
        match self.end.as_deref() {
            Some("episode") => Flow::EndEpisode(self.reason),
            Some(_) => Flow::Stop(self.reason),
            None => Flow::Continue,
        }
    }
}

#[napi(object, object_from_js = false)]
pub struct Started {
    pub index: i64,
    pub seed: Option<i64>,
}

#[napi(object, object_to_js = false)]
pub struct NativeHooks {
    pub episode_start: Option<Callback<Started, Ending>>,
    pub step: Option<Callback<NativeStep, Ending>>,
    pub episode_end: Option<Callback<Episode, ()>>,
}

struct Hooks {
    hooks: NativeHooks,
    stop: CancellationToken,
}

/// A hook's own error ends the run. The package rethrows it, so the text here is not seen.
fn thrown(error: crate::call::Thrown) -> Error {
    error.in_model()
}

impl RunHooks for Hooks {
    fn on_episode_start(&mut self, episode: i64, seed: Option<i64>) -> rlmesh::Result<Flow> {
        let Some(hook) = &self.hooks.episode_start else {
            return Ok(Flow::Continue);
        };
        let started = Started {
            index: episode,
            seed,
        };
        let ending = ask(hook, started, &self.stop, Duration::ZERO)?.map_err(thrown)?;
        Ok(ending.flow())
    }

    fn on_step(&mut self, event: &StepEvent) -> rlmesh::Result<Flow> {
        let Some(hook) = &self.hooks.step else {
            return Ok(Flow::Continue);
        };
        let step = NativeStep(event.clone());
        let ending = ask(hook, step, &self.stop, Duration::ZERO)?.map_err(thrown)?;
        Ok(ending.flow())
    }

    fn on_episode_end(&mut self, result: &EpisodeResult) -> rlmesh::Result<()> {
        let Some(hook) = &self.hooks.episode_end else {
            return Ok(());
        };
        ask(hook, result.into(), &self.stop, Duration::ZERO)?.map_err(thrown)
    }
}

#[napi(object, object_from_js = false)]
pub struct Episode {
    pub index: i64,
    pub seed: Option<i64>,
    pub steps: i64,
    pub reward: f64,
    pub terminated: bool,
    pub truncated: bool,
    pub success: Option<bool>,
    pub duration_ms: f64,
    pub predict_ms: Option<f64>,
    pub step_ms: Option<f64>,
    pub end_reason: Option<String>,
}

impl From<&EpisodeResult> for Episode {
    fn from(episode: &EpisodeResult) -> Self {
        Self {
            index: episode.index,
            seed: episode.seed,
            steps: episode.steps,
            reward: episode.reward,
            terminated: episode.terminated,
            truncated: episode.truncated,
            success: episode.success,
            duration_ms: episode.duration_s * 1e3,
            predict_ms: episode.predict_ms,
            step_ms: episode.step_ms,
            end_reason: episode.end_reason.clone(),
        }
    }
}

/// What the run had to put up with between the model and the environment.
#[napi(object, object_from_js = false)]
pub struct Advisory {
    /// `info` or `caution`.
    pub severity: String,
    pub message: String,
}

#[napi(object, object_from_js = false)]
pub struct Results {
    pub episodes: Vec<Episode>,
    pub mean_reward: f64,
    pub success_rate: Option<f64>,
    pub total_steps: i64,
    pub stop_reason: Option<String>,
    pub clock: String,
    pub advisories: Vec<Advisory>,
}

impl From<&RunResult> for Results {
    fn from(result: &RunResult) -> Self {
        Self {
            episodes: result.episodes.iter().map(Into::into).collect(),
            mean_reward: result.mean_reward(),
            success_rate: result.success_rate(),
            total_steps: result.total_steps(),
            stop_reason: result.stop_reason.clone(),
            clock: result
                .clock
                .as_ref()
                .map(|c| c.one_line())
                .unwrap_or_default(),
            advisories: result
                .advisories
                .iter()
                .map(|note| Advisory {
                    severity: note.severity.as_str().to_string(),
                    message: note.message.clone(),
                })
                .collect(),
        }
    }
}

#[napi(object, object_to_js = false)]
pub struct Options {
    /// One for each episode.
    pub seeds: Vec<i64>,
    pub max_episode_steps: Option<u32>,
    pub instruction: Option<String>,
    /// Ticks (`"4"`) or a time (`"100ms"`).
    pub replan_every: Option<String>,
    pub latency: Option<String>,
}

impl Options {
    fn clock(&self) -> rlmesh::Result<rlmesh::Clock> {
        let mut clock = Stepped::default();
        if let Some(every) = &self.replan_every {
            clock = clock.replan_every(every.parse::<Span>()?);
        }
        if let Some(latency) = &self.latency {
            clock = clock.latency(latency.parse::<Span>()?);
        }
        Ok(clock.into())
    }
}

/// Stops a run, from the JS thread.
#[napi]
#[derive(Clone, Default)]
pub struct NativeStop {
    calls: CancellationToken,
    library: CancelToken,
}

#[napi]
impl NativeStop {
    #[napi(constructor)]
    pub fn new() -> Self {
        Self::default()
    }

    #[napi]
    pub fn stop(&self) {
        self.calls.cancel();
        self.library.cancel();
    }
}

/// One side of a run: at an address, or of this program.
enum Side<S, L> {
    Served(S),
    Local(L),
}

/// Runs `model`, one of this program or the address of a served one, against `env`, likewise.
#[napi]
pub async fn run_model(
    model: Either<String, NativeModel>,
    env: Either<String, NativeEnv>,
    options: Options,
    hooks: Option<NativeHooks>,
    stop: &NativeStop,
) -> Result<Results> {
    let (calls, library) = (stop.calls.clone(), stop.library.clone());
    let model = match model {
        Either::A(address) => served_model(&address)
            .map(Side::Served)
            .map_err(|err| core_err(&err))?,
        Either::B(model) => Side::Local(model.into_model(&calls)?),
    };
    let mut env = match env {
        Either::A(address) => Side::Served(address),
        Either::B(env) => {
            let one = env.into_copies(&calls)?.pop();
            Side::Local(one.ok_or_else(|| invalid("an environment with no copies"))?)
        }
    };
    let run_options = RunOptions {
        max_episode_steps: options.max_episode_steps.map(u64::from),
        clock: Some(options.clock().map_err(|err| core_err(&err))?),
        seeds: Some(options.seeds),
        // The copy was made for this run.
        close_env: matches!(env, Side::Local(_)),
        instruction: options.instruction,
        cancel: Some(library),
        ..RunOptions::default()
    };
    // The library waits up to 10 s for a server to answer, whatever its cancel token says. Nothing of
    // this program is open then.
    let (dials, stopped) = (matches!(env, Side::Served(_)), calls.clone());
    let abandoned = async {
        stopped.cancelled().await;
        tokio::time::sleep(CALL_GRACE).await;
    };
    let ran = blocking(move || {
        let mut hooks = hooks.map(|hooks| Hooks { hooks, stop: calls });
        let options = RunOptions {
            hooks: hooks.as_mut().map(|hooks| hooks as &mut dyn RunHooks),
            ..run_options
        };
        let env = match &mut env {
            Side::Served(address) => EnvTarget::from(address.as_str()),
            Side::Local(env) => EnvTarget::from(env),
        };
        match &model {
            Side::Served(model) => rlmesh::run(model, env, options),
            Side::Local(model) => rlmesh::run(model, env, options),
        }
    });
    tokio::select! {
        ran = ran => Ok((&ran?).into()),
        () = abandoned, if dials => Err(core_err(&Error::Cancelled)),
    }
}
