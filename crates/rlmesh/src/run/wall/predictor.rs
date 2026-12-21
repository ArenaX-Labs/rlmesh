//! The model behind a wall-clock run's controller loop: a start's observation becomes the
//! model's, its adapter and chunk predict run, and the flat actions split per commanded part.

use std::sync::Arc;
use std::time::Instant;

use rlmesh_session::cache::Observation;
use rlmesh_session::controller::{Predictor, Step};
use rlmesh_session::spec::apply::{Tensor, Value as PartValue};
use rlmesh_session::wire::DType;
use rlmesh_spaces::{SpaceSpec, SpaceValue};

use crate::lockstep::robot_env::RobotContract;
use crate::model::handler::ModelHandler;
use crate::model::types::{EpisodeInfo, ModelObservation, ModelRouteContext};
use crate::run::hooks::LibraryContext;
use crate::run::{Flow, RunContext, RunHooks, StepEvent};
use crate::value::space_codec;
use crate::{Error, Result, Value};

/// Where a start's observation and actions go, for the run's predictor.
pub(crate) struct Route {
    /// The robot's contract.
    pub(crate) contract: Arc<RobotContract>,
    /// Each observed entry, and where its value comes from.
    pub(crate) entries: Vec<(String, Source)>,
    /// Each controller action, and the commanded entry it carries.
    pub(crate) actions: Vec<(String, String)>,
    /// Actions in each chunk the run sends.
    pub(crate) chunk: u32,
    /// The run's route identity, for the model.
    pub(crate) env_id: String,
    /// The run's id, for the model.
    pub(crate) session_id: String,
}

/// Where an observed entry's value comes from.
pub(crate) enum Source {
    /// The controller input of this name, which reads a part of these fields.
    Input(String, Vec<rlmesh_session::wire::FieldSpec>),
    /// Nowhere: the model reads none of it, so it is this value of zeros.
    Zeros(PartValue),
}

/// The last start, kept for the hooks that see it once it completes.
struct Started {
    observation: Value,
    action: Value,
    predict_ms: f64,
    read: crate::run::ReadFn,
}

/// The model behind a wall-clock run (see the module docs).
pub(crate) struct WallPredictor<'a, 'h> {
    pub(crate) handler: &'a mut dyn ModelHandler,
    pub(crate) route: Route,
    pub(crate) hooks: Option<&'a mut (dyn RunHooks + 'h)>,
    pub(crate) context: Arc<LibraryContext>,
    pub(crate) runtime: &'static tokio::runtime::Runtime,
    /// Called when a hook stops the run.
    pub(crate) stop: &'a (dyn Fn() + Sync),
    /// Whether the run was cancelled.
    pub(crate) cancelled: &'a (dyn Fn() -> bool + Sync),
    /// Why a hook stopped the run.
    pub(crate) stop_reason: Option<String>,
    pub(crate) starts: i64,
    episode: EpisodeInfo,
    started: Option<Started>,
    warned_episode_end: bool,
}

impl<'a, 'h> WallPredictor<'a, 'h> {
    pub(crate) fn new(
        handler: &'a mut dyn ModelHandler,
        route: Route,
        hooks: Option<&'a mut (dyn RunHooks + 'h)>,
        context: Arc<LibraryContext>,
        stop: &'a (dyn Fn() + Sync),
        cancelled: &'a (dyn Fn() -> bool + Sync),
    ) -> Self {
        let episode = EpisodeInfo {
            episode_id: crate::mint_id(),
            seed: None,
            env_id: route.env_id.clone(),
        };
        Self {
            handler,
            route,
            hooks,
            context,
            runtime: crate::drive::runtime(),
            stop,
            cancelled,
            stop_reason: None,
            starts: 0,
            episode,
            started: None,
            warned_episode_end: false,
        }
    }

    fn observation_space(&self) -> Result<&SpaceSpec> {
        self.route
            .contract
            .contract
            .observation_space
            .as_ref()
            .ok_or_else(|| Error::Internal("the robot's contract has no observation".into()))
    }

    fn action_space(&self) -> Result<&SpaceSpec> {
        self.route
            .contract
            .contract
            .action_space
            .as_ref()
            .ok_or_else(|| Error::Internal("the robot's contract has no action".into()))
    }

    fn observe(&self, observation: Observation) -> Result<SpaceValue> {
        let mut values = observation.values;
        let parts = self
            .route
            .entries
            .iter()
            .map(|(entry, source)| {
                let value = match source {
                    Source::Input(input, fields) => {
                        let at = values
                            .iter()
                            .position(|(name, _)| name == input)
                            .ok_or_else(|| {
                                Error::Internal(format!("the start delivered no {input}"))
                            })?;
                        by_field(values.swap_remove(at).1, fields)?
                    }
                    Source::Zeros(zeros) => zeros.clone(),
                };
                Ok((entry.clone(), value))
            })
            .collect::<Result<Vec<_>>>()?;
        self.route
            .contract
            .observation(parts)
            .map_err(crate::env::client::lockstep_error)
    }

    /// One action frame (a value of the action space) after the hooks' `transform_action`, as
    /// the flat vector's bytes in the contract's dtype.
    fn frame(&mut self, frame: SpaceValue, first: bool) -> Result<(Vec<u8>, Option<Value>)> {
        let space = self.action_space()?.clone();
        let mut frame = frame;
        let mut shown = None;
        if let Some(hooks) = self.hooks.as_deref_mut() {
            let value = space_codec::value_from_space(&space, frame.clone())?;
            let value = match hooks.transform_action(0, self.starts, &value)? {
                Some(changed) => {
                    frame = space_codec::value_to_space(&space, &changed)?;
                    changed
                }
                None => value,
            };
            if let Flow::Stop(reason) = hooks.take_flow() {
                self.halt(reason);
            }
            if first {
                shown = Some(value);
            }
        }
        let SpaceValue::Box(tensor) = frame else {
            return Err(Error::model(
                "a model driving a robot returns one float vector per action",
            ));
        };
        let elements = floats(&tensor)?;
        let bytes = match self.route.contract.dtype {
            DType::F64 => elements.iter().flat_map(|v| v.to_le_bytes()).collect(),
            _ => elements
                .iter()
                .flat_map(|v| (*v as f32).to_le_bytes())
                .collect(),
        };
        Ok((bytes, shown))
    }

    fn halt(&mut self, reason: Option<String>) {
        if self.stop_reason.is_none() {
            self.stop_reason = Some(reason.unwrap_or_else(|| "stopped by a run hook".into()));
        }
        (self.stop)();
    }

    fn flow(&mut self, flow: Flow) {
        match flow {
            Flow::Continue => {}
            Flow::Stop(reason) => self.halt(reason),
            Flow::EndEpisode(_) => {
                if !std::mem::replace(&mut self.warned_episode_end, true) {
                    tracing::warn!(
                        "a hook asked to end the episode, and a wall-clock run has no episodes: \
                         the run goes on; return StopRun to end it"
                    );
                }
            }
        }
    }

    fn start(&mut self, observation: Observation) -> Result<Vec<(String, PartValue)>> {
        let observation = self.observe(observation)?;
        let space = self.observation_space()?.clone();
        let slab =
            rlmesh_spaces::leaves::encode_leaf_slab(std::slice::from_ref(&observation), &space)
                .map_err(|e| Error::Protocol(e.to_string()))?;
        let request = ModelObservation {
            observation: Some(slab),
            route: ModelRouteContext {
                session_id: self.route.session_id.clone(),
                env_id: self.route.env_id.clone(),
                request_id: format!("{}-{}", self.route.env_id, self.starts),
                episodes: vec![self.episode.clone()],
            },
            num_envs: 1,
            env_contract: Some(Arc::new(self.route.contract.contract.clone())),
            history: Vec::new(),
            step: Some(self.starts),
            starts: Vec::new(),
        };
        let began = Instant::now();
        let predicted = self
            .runtime
            .block_on(self.handler.predict_chunked(request))?;
        let predict_ms = began.elapsed().as_secs_f64() * 1000.0;
        let chunk = self.route.chunk as usize;
        let lane = |mut frames: Vec<SpaceValue>| frames.drain(..).next();
        let mut frames: Vec<SpaceValue> = lane(predicted.actions).into_iter().collect();
        frames.extend(predicted.replay.into_iter().filter_map(lane));
        if frames.len() < chunk {
            return Err(Error::model(format!(
                "the model returned {} actions, and this run sends chunks of {chunk}: its \
                 native_chunk says how many one predict returns",
                frames.len()
            )));
        }
        frames.truncate(chunk);
        let mut per_entry: Vec<(String, Vec<PartValue>)> = self
            .route
            .contract
            .commands
            .iter()
            .map(|c| (c.entry.clone(), Vec::with_capacity(chunk)))
            .collect();
        let mut action = None;
        for (i, frame) in frames.into_iter().enumerate() {
            let (bytes, shown) = self.frame(frame, i == 0)?;
            if i == 0 {
                action = shown;
            }
            let split = self
                .route
                .contract
                .actions(&bytes)
                .map_err(crate::env::client::lockstep_error)?;
            for ((_, values), (_, value)) in per_entry.iter_mut().zip(split) {
                values.push(value);
            }
        }
        if self.hooks.is_some() {
            let observed = space_codec::value_from_space(&space, observation)?;
            let context: Arc<dyn RunContext> = self.context.clone();
            self.started = Some(Started {
                read: crate::run::read::read_fn(context, observed.clone()),
                observation: observed,
                action: action.unwrap_or(Value::None),
                predict_ms,
            });
        }
        per_entry
            .into_iter()
            .map(|(entry, frames)| {
                let name = self
                    .route
                    .actions
                    .iter()
                    .find(|(_, carried)| *carried == entry)
                    .map(|(name, _)| name.clone())
                    .ok_or_else(|| Error::Internal(format!("no action carries {entry}")))?;
                Ok((name, stacked(frames)?))
            })
            .collect()
    }
}

impl Predictor for WallPredictor<'_, '_> {
    type Error = Error;

    fn predict(
        &mut self,
        observation: Observation,
        _snapshot_ns: i64,
    ) -> Result<Vec<(String, PartValue)>> {
        let out = self.start(observation);
        self.starts += 1;
        out
    }

    fn idle(&mut self) -> Result<()> {
        if (self.cancelled)() {
            (self.stop)();
        }
        Ok(())
    }

    fn step(&mut self, step: &Step) -> Result<()> {
        let (Some(started), Some(hooks)) = (self.started.take(), self.hooks.as_deref_mut()) else {
            return Ok(());
        };
        let _ = step;
        let event = StepEvent {
            episode: 0,
            seed: None,
            step: self.starts - 1,
            observation: started.observation,
            action: started.action,
            reward: 0.0,
            terminated: false,
            truncated: false,
            info: crate::InfoDict::default(),
            predict_ms: started.predict_ms,
            step_ms: 0.0,
            final_observation: None,
            read: started.read,
        };
        let flow = hooks.on_step(&event)?;
        let taken = hooks.take_flow();
        self.flow(flow);
        self.flow(taken);
        Ok(())
    }
}

/// A delivered value in its part's field layout: an input of several fields arrives as one
/// array, its fields' elements in order.
fn by_field(value: PartValue, fields: &[rlmesh_session::wire::FieldSpec]) -> Result<PartValue> {
    let (PartValue::Tensor(tensor), [_, _, ..]) = (&value, fields) else {
        return Ok(value);
    };
    let size = tensor.dtype.size() as usize;
    let mut at = 0;
    let mut out = Vec::with_capacity(fields.len());
    for field in fields {
        let len = field.elements().unwrap_or(0) as usize * size;
        let data = tensor.data.get(at..at + len).ok_or_else(|| {
            Error::Protocol(format!(
                "an input of {} bytes is short of its part's field {}",
                tensor.data.len(),
                field.name
            ))
        })?;
        out.push((
            field.name.clone(),
            Tensor {
                dtype: tensor.dtype,
                shape: field.shape.clone(),
                data: data.to_vec(),
            },
        ));
        at += len;
    }
    Ok(PartValue::Dict(out))
}

fn floats(tensor: &rlmesh_spaces::Tensor) -> Result<Vec<f64>> {
    let bytes = tensor.to_contiguous_bytes();
    match tensor.dtype() {
        rlmesh_spaces::DType::Float32 => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f64::from(f32::from_le_bytes(*b)))
            .collect()),
        rlmesh_spaces::DType::Float64 => Ok(bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| f64::from_le_bytes(*b))
            .collect()),
        other => Err(Error::model(format!(
            "the model's action is {other:?}; a model driving a robot returns float32 or float64"
        ))),
    }
}

/// One entry's actions, frame by frame, as the array its action takes: a leading chunk axis,
/// then its fields' elements in order (a part's fields share one dtype).
fn stacked(frames: Vec<PartValue>) -> Result<PartValue> {
    let count = frames.len() as u32;
    let mut dtype = None;
    let mut width = None;
    let mut data = Vec::new();
    for frame in frames {
        let tensors = match frame {
            PartValue::Tensor(tensor) => vec![tensor],
            PartValue::Dict(fields) => fields.into_iter().map(|(_, t)| t).collect(),
            PartValue::Text(_) => {
                return Err(Error::Internal("a text action".into()));
            }
        };
        let elements: u32 = tensors
            .iter()
            .map(|t| t.shape.iter().product::<u32>())
            .sum();
        let single = (tensors.len() == 1).then(|| tensors[0].shape.clone());
        for tensor in tensors {
            if dtype
                .replace(tensor.dtype)
                .is_some_and(|d| d != tensor.dtype)
            {
                return Err(Error::Internal("an action's fields differ in dtype".into()));
            }
            data.extend(tensor.data);
        }
        width.get_or_insert(single.unwrap_or_else(|| vec![elements]));
    }
    let mut shape = vec![count];
    shape.extend(width.unwrap_or_default());
    Ok(PartValue::Tensor(Tensor {
        dtype: dtype.ok_or_else(|| Error::Internal("an empty chunk".into()))?,
        shape,
        data,
    }))
}
