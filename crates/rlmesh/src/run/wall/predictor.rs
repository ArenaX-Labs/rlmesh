//! The model behind a wall-clock run's controller loop: a start's observation becomes the
//! model's, its adapter and chunk predict run, and the flat actions split per commanded part.

use std::sync::Arc;
use std::time::Instant;

use rlmesh_session::cache::Observation;
use rlmesh_session::controller::{Predictor, Step};
use rlmesh_session::spec::apply::{Tensor, Value as PartValue};
use rlmesh_session::wire::DType;
use rlmesh_spaces::{SpaceSpec, SpaceValue};
use tokio_util::sync::CancellationToken;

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
    pub(crate) entries: Vec<Source>,
    /// Each controller action, and the commanded entry it carries.
    pub(crate) actions: Vec<(String, String)>,
    /// Actions in each chunk the run sends.
    pub(crate) chunk: u32,
    /// The run's route identity, for the model.
    pub(crate) env_id: String,
    /// The run's id, for the model.
    pub(crate) session_id: String,
}

/// Where an observed entry's value comes from: a controller input, which reads a part of
/// these fields.
pub(crate) struct Source {
    pub(crate) entry: String,
    pub(crate) input: String,
    pub(crate) fields: Vec<rlmesh_session::wire::FieldSpec>,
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
    /// Called when a hook stops the run.
    pub(crate) stop: &'a (dyn Fn() + Sync),
    pub(crate) cancelled: &'a CancellationToken,
    /// Why a hook stopped the run.
    pub(crate) stop_reason: Option<String>,
    pub(crate) starts: i64,
    episode: EpisodeInfo,
    started: Option<Started>,
    /// A hook stopped the run on an action it saw, so that start's chunk was never sent.
    withheld: bool,
}

impl<'a, 'h> WallPredictor<'a, 'h> {
    pub(crate) fn new(
        handler: &'a mut dyn ModelHandler,
        route: Route,
        hooks: Option<&'a mut (dyn RunHooks + 'h)>,
        context: Arc<LibraryContext>,
        stop: &'a (dyn Fn() + Sync),
        cancelled: &'a CancellationToken,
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
            stop,
            cancelled,
            stop_reason: None,
            starts: 0,
            episode,
            started: None,
            withheld: false,
        }
    }

    /// Whether the caller ended the run: a cancel, or the language's interrupt raised inside
    /// the model or a hook.
    pub(crate) fn interrupted(&self) -> bool {
        self.cancelled.is_cancelled() || self.context.interrupted()
    }

    /// The one episode the model sees the run as.
    pub(crate) fn episode_id(&self) -> String {
        self.episode.episode_id.clone()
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
            .map(|source| {
                let at = values.iter().position(|(name, _)| *name == source.input);
                let at = at.ok_or_else(|| {
                    Error::Internal(format!("the start delivered no {}", source.input))
                })?;
                let value = by_field(values.swap_remove(at).1, &source.fields)?;
                Ok((source.entry.clone(), value))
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
            self.asked()?;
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

    /// The observation after the hooks' `transform_observation`, and as they see it.
    fn seen(&mut self, observation: SpaceValue) -> Result<(SpaceValue, Option<Value>)> {
        let space = self.observation_space()?.clone();
        let Some(hooks) = self.hooks.as_deref_mut() else {
            return Ok((observation, None));
        };
        let value = space_codec::value_from_space(&space, observation.clone())?;
        let seen = match hooks.transform_observation(0, self.starts, &value)? {
            Some(changed) => (
                space_codec::value_to_space(&space, &changed)?,
                Some(changed),
            ),
            None => (observation, Some(value)),
        };
        self.asked()?;
        Ok(seen)
    }

    /// Ends the start, sending nothing, when a transform asked to end the run.
    fn asked(&mut self) -> Result<()> {
        let flow = self
            .hooks
            .as_deref_mut()
            .map_or(Flow::Continue, |h| h.take_flow());
        if flow == Flow::Continue {
            return Ok(());
        }
        self.withheld = true;
        self.flow(flow);
        Err(Error::Cancelled)
    }

    /// Ends the run when a hook asked to end it, or its episode: the run is the only one.
    fn flow(&mut self, flow: Flow) {
        if flow == Flow::Continue {
            return;
        }
        if self.stop_reason.is_none() {
            self.stop_reason = flow.hook_reason();
        }
        (self.stop)();
    }

    fn start(&mut self, observation: Observation) -> Result<Vec<(String, PartValue)>> {
        let (observation, shown) = self.seen(self.observe(observation)?)?;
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
        let predicted = super::wait(self.cancelled, self.handler.predict_chunked(request))?;
        let predict_ms = began.elapsed().as_secs_f64() * 1000.0;
        crate::drive::caller_poll();
        if self.cancelled.is_cancelled() {
            return Err(Error::Cancelled);
        }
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
        if let Some(observed) = shown {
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

    fn ended(&self, _: &Error) -> bool {
        self.withheld || self.interrupted()
    }

    fn idle(&mut self) -> Result<()> {
        crate::drive::caller_poll();
        if self.cancelled.is_cancelled() {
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

/// One entry's actions, frame by frame, as the value its action takes, with a leading chunk
/// axis: one array when it has one field or every field is 1-D of one dtype (their elements in
/// order), else an array per field, as the session's binder lays an action out.
fn stacked(frames: Vec<PartValue>) -> Result<PartValue> {
    let count = frames.len() as u32;
    let mut columns: Vec<(String, Vec<Tensor>)> = Vec::new();
    for frame in frames {
        let fields = match frame {
            PartValue::Tensor(tensor) => vec![(String::new(), tensor)],
            PartValue::Dict(fields) => fields,
            PartValue::Text(_) => return Err(Error::Internal("a text action".into())),
        };
        if columns.is_empty() {
            columns = fields.into_iter().map(|(n, t)| (n, vec![t])).collect();
        } else {
            for ((_, column), (_, tensor)) in columns.iter_mut().zip(fields) {
                column.push(tensor);
            }
        }
    }
    let Some(first) = columns.first().and_then(|(_, column)| column.first()) else {
        return Err(Error::Internal("an empty chunk".into()));
    };
    let (dtype, single) = (first.dtype, columns.len() == 1);
    let one_array = single
        || columns
            .iter()
            .all(|(_, c)| c[0].dtype == dtype && c[0].shape.len() == 1);
    let lead = |shape: &[u32]| -> Vec<u32> {
        std::iter::once(count)
            .chain(shape.iter().copied())
            .collect()
    };
    if !one_array {
        return Ok(PartValue::Dict(
            columns
                .into_iter()
                .map(|(name, column)| {
                    let tensor = Tensor {
                        dtype: column[0].dtype,
                        shape: lead(&column[0].shape),
                        data: column.into_iter().flat_map(|t| t.data).collect(),
                    };
                    (name, tensor)
                })
                .collect(),
        ));
    }
    let shape = match columns.as_slice() {
        [(_, column)] => lead(&column[0].shape),
        fields => lead(&[fields.iter().map(|(_, c)| c[0].shape[0]).sum()]),
    };
    let data = (0..count as usize)
        .flat_map(|i| columns.iter().flat_map(move |(_, c)| c[i].data.clone()))
        .collect();
    Ok(PartValue::Tensor(Tensor { dtype, shape, data }))
}

#[cfg(test)]
mod tests {
    use rlmesh_session::spec::apply::unpack_actions;
    use rlmesh_session::wire::PartSpec;

    use super::super::spec::{self, Cadence};
    use super::super::tests::parts;
    use super::*;
    use crate::lockstep::view::dotted;

    const EVERY_KIND: &str = r#"{
        "arm": {"kind": "joints", "count": 3, "hz": 100, "fields": ["pos", "vel", "effort"],
                "command": "velocity", "safe": "stop"},
        "left/hand": {"kind": "hand", "names": ["a", "b"], "hz": 100, "command": "position",
                      "safe": "hold"},
        "tcp": {"kind": "pose", "frame": "robot_base", "child": "tool0", "hz": 100,
                "rotation": "quat_wxyz", "command": "absolute", "safe": "hold"},
        "gripper": {"kind": "gripper", "hz": 100, "command": "position", "safe": "hold"},
        "wrist/ft": {"kind": "wrench", "frame": "tool", "hz": 100, "command": "wrench",
                     "safe": "stop"},
        "base/twist": {"kind": "velocity", "frame": "robot_base", "hz": 100,
                       "command": "velocity", "safe": "stop"},
        "dial": {"kind": "value", "hz": 100, "command": "set", "safe": "hold"},
        "fan": {"kind": "acme/fan", "hz": 100, "command": "go", "safe": "stop",
                "fields": {"rpm": ["float64", []], "tilt": ["float64", [2, 2]]}},
        "base/imu": {"kind": "imu", "frame": "robot_base", "hz": 100,
                     "fields": ["orientation", "ang_vel", "lin_acc", "gravity"]},
        "scene/depth": {"kind": "depth", "width": 4, "height": 2, "hz": 30},
        "skin": {"kind": "tactile", "shape": [2, 3], "hz": 50},
        "scene/cam": {"kind": "camera", "width": 4, "height": 2, "hz": 30}
    }"#;

    fn all(parts: &[PartSpec]) -> Vec<(String, &PartSpec)> {
        parts.iter().map(|p| (dotted(p.path.as_str()), p)).collect()
    }

    /// One sample of `part` as its robot packs it, each float element its place plus `salt`.
    fn sample(part: &PartSpec, salt: usize) -> Vec<u8> {
        let layout = rlmesh_session::wire::Layout::of(&part.fields).unwrap();
        let mut out = vec![0; layout.stride().unwrap()];
        for (i, field) in part.fields.iter().enumerate() {
            let n = field.elements().unwrap() as usize;
            let values: Vec<f64> = (0..n).map(|k| ((i * 20 + k + salt) % 200) as f64).collect();
            let bytes = rlmesh_session::spec::apply::encode(field.dtype, &values);
            out[layout.field(i).unwrap()].copy_from_slice(&bytes);
        }
        out
    }

    #[test]
    fn every_kind_s_values_reach_the_model_and_its_commands_reach_the_part_unchanged() {
        const CHUNK: usize = 3;
        let parts = parts(EVERY_KIND);
        let contract = RobotContract::from_parts("arm", &parts, None, None).unwrap();
        let entries = all(&parts);
        let read: Vec<(&str, &PartSpec)> = entries.iter().map(|(e, p)| (e.as_str(), *p)).collect();
        let commanded: Vec<(&str, &PartSpec)> = read
            .iter()
            .copied()
            .filter(|(_, p)| p.command.is_some())
            .collect();
        let cadence = Cadence {
            tick_hz: 10.0,
            tick_hz_given: true,
            replan_every: 2,
            chunk: CHUNK as u32,
        };
        let robot = rlmesh_session::wire::ParticipantId::new("arm").unwrap();
        let controlled =
            spec::controlled("model-x", &robot, &read, &commanded, &cadence, None).unwrap();
        let binding =
            rlmesh_session::spec::bind(&controlled.spec, &parts, &controlled.options).unwrap();

        let mut values = Vec::new();
        for (salt, (entry, part)) in read.iter().enumerate() {
            let (name, _) = controlled.inputs.iter().find(|(_, e)| e == entry).unwrap();
            let row = binding.inputs.iter().find(|r| r.entry == *name).unwrap();
            let sample = sample(part, salt);
            let delivered = row.apply(&[&sample]).unwrap();
            let value = by_field(delivered, &part.fields).unwrap();
            let expected = |i: usize| {
                let layout = rlmesh_session::wire::Layout::of(&part.fields).unwrap();
                sample[layout.field(i).unwrap()].to_vec()
            };
            match &value {
                PartValue::Tensor(tensor) => {
                    assert_eq!(tensor.shape, part.fields[0].shape, "{entry}");
                    assert_eq!(tensor.data, expected(0), "{entry}");
                }
                PartValue::Dict(fields) => {
                    assert_eq!(fields.len(), part.fields.len(), "{entry}");
                    for (i, (field, (name, tensor))) in part.fields.iter().zip(fields).enumerate() {
                        assert_eq!(
                            (name, &tensor.shape),
                            (&field.name, &field.shape),
                            "{entry}"
                        );
                        assert_eq!(tensor.data, expected(i), "{entry}.{name}");
                    }
                }
                PartValue::Text(_) => panic!("{entry}: a text"),
            }
            values.push(((*entry).to_string(), value));
        }
        let observation = contract.observation(values).unwrap();
        let space = contract.contract.observation_space.as_ref().unwrap();
        rlmesh_spaces::leaves::encode_leaf_slab(std::slice::from_ref(&observation), space).unwrap();

        let width: usize = contract
            .commands
            .iter()
            .flat_map(|c| &c.fields)
            .map(|f| f.len)
            .sum();
        assert_eq!(contract.dtype, DType::F64);
        let mut per_entry: Vec<(String, Vec<PartValue>)> = contract
            .commands
            .iter()
            .map(|c| (c.entry.clone(), Vec::new()))
            .collect();
        for frame in 0..CHUNK {
            let vector: Vec<u8> = (0..width)
                .flat_map(|i| ((frame * 100 + i) as f64).to_le_bytes())
                .collect();
            for ((_, values), (_, value)) in
                per_entry.iter_mut().zip(contract.actions(&vector).unwrap())
            {
                values.push(value);
            }
        }
        for ((entry, frames), slice) in per_entry.into_iter().zip(&contract.commands) {
            let (name, _) = controlled
                .actions
                .iter()
                .find(|(_, e)| *e == entry)
                .unwrap();
            let row = binding.actions.iter().find(|r| r.entry == *name).unwrap();
            let packed = row
                .pack(&stacked(frames).unwrap())
                .unwrap_or_else(|e| panic!("{entry}: {e}"));
            let command = row.part.as_ref().unwrap().command.as_ref().unwrap();
            let PartValue::Dict(fields) = unpack_actions(&command.fields, &packed).unwrap() else {
                panic!("{entry}: fields");
            };
            for (field, (name, tensor)) in slice.fields.iter().zip(&fields) {
                assert_eq!(&field.name, name, "{entry}");
                let expected: Vec<f64> = (0..CHUNK)
                    .flat_map(|frame| {
                        (field.offset..field.offset + field.len)
                            .map(move |i| (frame * 100 + i) as f64)
                    })
                    .collect();
                assert_eq!(tensor.to_f64(), expected, "{entry}.{name}");
            }
        }
    }
}
