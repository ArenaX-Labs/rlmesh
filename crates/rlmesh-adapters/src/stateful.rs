use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

use rlmesh_spaces::scalar::encode_i64_scalars;
use rlmesh_spaces::{SpaceKind, SpaceSpec, SpaceValue, Tensor};

use crate::apply::value::{cast, to_f64_vec};
use crate::apply::{CustomTransform, Value};
use crate::error::ApplyError;
use crate::path::NodePath;
use crate::plans::{Binding as ResolvedAdapter, ImagePlan, ObsPlan, StackedPlacement};
use crate::spec::StackPad;

const MAX_STACK: usize = 64;

/// Repacks what the core left in a custom encoding's base, in place.
pub trait EncodingTransform {
    fn repack_obs(&self, payload: &mut Value) -> Result<(), ApplyError>;

    fn repack_action(&self, action: &mut Value) -> Result<(), ApplyError>;
}

pub struct NoEncodings;

impl EncodingTransform for NoEncodings {
    fn repack_obs(&self, _payload: &mut Value) -> Result<(), ApplyError> {
        Ok(())
    }

    fn repack_action(&self, _action: &mut Value) -> Result<(), ApplyError> {
        Ok(())
    }
}

#[derive(Default)]
pub struct FrameBuffers {
    // Not by lane: autoreset reuses a lane's index, and grouped predict moves an episode between
    // slots. An episode that is absent keeps its windows until it is evicted.
    inner: HashMap<String, EpisodeWindows>,
}

#[derive(Default)]
struct EpisodeWindows {
    windows: BTreeMap<NodePath, Window>,
    last_step: Option<i64>,
    /// By step: the observation at `s` reads row `s - 1`.
    actions: BTreeMap<i64, Vec<f32>>,
    /// No action has run yet at this step, so its observation reads the parts' `fill`.
    first_step: Option<i64>,
}

impl FrameBuffers {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn evict(&mut self, episode_id: &str) {
        self.inner.remove(episode_id);
    }

    pub fn clear(&mut self) {
        self.inner.clear();
    }

    #[must_use]
    pub fn episodes(&self) -> usize {
        self.inner.len()
    }

    #[must_use]
    pub fn holds(&self, episode_id: &str) -> bool {
        self.inner.contains_key(episode_id)
    }

    #[must_use]
    pub fn state_bytes(&self) -> u64 {
        self.inner
            .values()
            .map(|episode| {
                let frames: u64 = episode
                    .windows
                    .values()
                    .flat_map(|window| window.frames.iter())
                    .map(|tensor| tensor.nbytes() as u64)
                    .sum();
                let actions: u64 = episode
                    .actions
                    .values()
                    .map(|row| (row.len() * std::mem::size_of::<f32>()) as u64)
                    .sum();
                frames + actions
            })
            .sum()
    }

    #[must_use]
    pub fn last_step(&self, episode_id: &str) -> Option<i64> {
        self.inner
            .get(episode_id)
            .and_then(|episode| episode.last_step)
    }

    /// Later than the last observed step under an inference delay, where the observation is some
    /// steps older than the chunk it asks for.
    #[must_use]
    pub fn chunk_start(&self, episode_id: &str) -> i64 {
        let Some(episode) = self.inner.get(episode_id) else {
            return 0;
        };
        let observed = episode.last_step.unwrap_or(0);
        episode
            .actions
            .keys()
            .next_back()
            .map_or(observed, |last| observed.max(last + 1))
    }

    /// For a chunk that was cut: its actions from `step` on never ran.
    pub fn forget_actions_from(&mut self, episode_id: &str, step: i64) {
        if let Some(episode) = self.inner.get_mut(episode_id) {
            episode.actions.retain(|&recorded, _| recorded < step);
        }
    }

    #[must_use]
    pub fn next_step(&self, episode_id: &str) -> i64 {
        self.last_step(episode_id).map_or(0, |last| last + 1)
    }

    fn previous_action(
        &mut self,
        episode_id: &str,
        step: i64,
    ) -> Result<Option<&[f32]>, ApplyError> {
        let episode = self.inner.entry(episode_id.to_owned()).or_default();
        let first = *episode.first_step.get_or_insert(step);
        if first == step {
            return Ok(None);
        }
        let wanted = step - 1;
        episode.actions.retain(|&recorded, _| recorded >= wanted);
        match episode.actions.get(&wanted) {
            Some(row) => Ok(Some(row.as_slice())),
            None => Err(ApplyError::new(format!(
                "episode {episode_id}: the observation at step {step} reads the previous action \
                 but no action was recorded for step {wanted}; every executed action of the \
                 episode must reach apply_actions (or transform_action) once, under its step"
            ))),
        }
    }

    /// Call once per step, before its frame is pushed. An episode not yet held accepts any step, so
    /// a mid-episode re-attach works.
    pub fn advance_step(&mut self, episode_id: &str, step: i64) -> Result<(), ApplyError> {
        let episode = self.inner.entry(episode_id.to_owned()).or_default();
        if let Some(last) = episode.last_step
            && step != last + 1
        {
            return Err(ApplyError::new(format!(
                "observation history for episode {episode_id} is not consecutive: step {step} \
                 arrived after step {last} (expected {}); every env step of the episode must \
                 reach the model exactly once, in order",
                last + 1
            )));
        }
        episode.last_step = Some(step);
        Ok(())
    }

    fn episode(&mut self, episode_id: &str) -> &mut BTreeMap<NodePath, Window> {
        &mut self.inner.entry(episode_id.to_owned()).or_default().windows
    }
}

#[derive(Debug, Default)]
struct Window {
    frames: VecDeque<Tensor>,
}

impl Window {
    fn push(
        &mut self,
        frame: Tensor,
        entry: &StackedPlacement,
        plan: &ImagePlan,
    ) -> Result<(), ApplyError> {
        let span = entry.span as usize;
        debug_assert!(
            entry.depth as usize <= MAX_STACK,
            "stack depth {} exceeds {MAX_STACK}",
            entry.depth
        );
        if self.frames.is_empty() {
            let pad = match entry.stack_pad {
                StackPad::First => frame.clone(),
                StackPad::Black => black_frame(&frame, plan)?,
            };
            for _ in 0..span.saturating_sub(1) {
                self.frames.push_back(pad.clone());
            }
        }
        if self.frames.len() == span {
            self.frames.pop_front();
        }
        self.frames.push_back(frame);
        Ok(())
    }

    fn gather(&mut self, entry: &StackedPlacement) -> Result<Tensor, ApplyError> {
        let stacked = match &entry.offsets {
            None => Tensor::stack(self.frames.make_contiguous()),
            Some(offsets) => {
                let newest = self.frames.len().saturating_sub(1);
                let picked = offsets
                    .iter()
                    .map(|&offset| {
                        newest
                            .checked_sub(offset.unsigned_abs() as usize)
                            .and_then(|index| self.frames.get(index))
                            .cloned()
                            .ok_or_else(|| {
                                ApplyError::new(format!(
                                    "frame window for '{}' holds {} frame(s), too few to reach \
                                     offset {offset}",
                                    entry.key,
                                    self.frames.len()
                                ))
                            })
                    })
                    .collect::<Result<Vec<Tensor>, ApplyError>>()?;
                Tensor::stack(&picked)
            }
        };
        stacked.map_err(|err| ApplyError::new(format!("frame-stack failed: {err}")))
    }
}

#[cfg(test)]
impl<const N: usize> From<[Tensor; N]> for Window {
    fn from(frames: [Tensor; N]) -> Self {
        Self {
            frames: VecDeque::from(frames),
        }
    }
}

fn black_frame(frame: &Tensor, plan: &ImagePlan) -> Result<Tensor, ApplyError> {
    let level = plan.normalize.map_or(0.0, |(low, _)| f64::from(low as f32));
    crate::apply::value::encode_f64_to(
        vec![level; frame.numel()],
        frame.shape().to_vec(),
        frame.dtype(),
    )
}

pub const MAX_EXECUTION_HORIZON: u32 = 1024;

/// A model that leaves out the chunk axis is not always caught: a flat `[1]` for a one-wide action
/// splits cleanly.
pub fn split_chunk(raw_action: Value) -> Result<Vec<Value>, ApplyError> {
    match raw_action {
        Value::Tensor(tensor) if tensor.shape().is_empty() => Ok(vec![Value::Tensor(tensor)]),
        Value::Tensor(tensor) => Ok(tensor
            .unstack()
            .map_err(|err| ApplyError::new(format!("action chunk split failed: {err}")))?
            .into_iter()
            .map(Value::Tensor)
            .collect()),
        Value::List(actions) => Ok(actions),
        Value::Map(map) => {
            let mut fields: Vec<(String, Vec<Value>)> = Vec::with_capacity(map.len());
            let mut horizon: Option<usize> = None;
            for (key, value) in map {
                let frames = split_chunk(value)?;
                match horizon {
                    Some(h) if h != frames.len() => {
                        return Err(ApplyError::new(format!(
                            "action chunk fields disagree on length: {h} vs {}",
                            frames.len()
                        )));
                    }
                    _ => horizon = Some(frames.len()),
                }
                fields.push((key, frames));
            }
            let horizon = horizon.unwrap_or(0);
            Ok((0..horizon)
                .map(|i| {
                    Value::Map(
                        fields
                            .iter()
                            .map(|(key, frames)| (key.clone(), frames[i].clone()))
                            .collect(),
                    )
                })
                .collect())
        }
        other => Ok(vec![other]),
    }
}

/// Frames are stacked after the custom encodings are repacked. `step` is read only for a
/// previous-action part.
pub fn assemble_obs(
    adapter: &ResolvedAdapter,
    raw_obs: &BTreeMap<String, Value>,
    episode_id: &str,
    step: i64,
    buffers: &mut FrameBuffers,
    customs: &dyn CustomTransform,
    encodings: &dyn EncodingTransform,
) -> Result<Value, ApplyError> {
    let previous = if adapter.reads_previous_action() {
        buffers
            .previous_action(episode_id, step)?
            .map(<[f32]>::to_vec)
    } else {
        None
    };
    let mut payload = crate::apply::obs::transform_obs(
        &adapter.obs_plans,
        raw_obs,
        customs,
        previous.as_deref(),
    )?;
    encodings.repack_obs(&mut payload)?;
    let stacked = adapter.stacked_placements();
    if !stacked.is_empty() {
        let windows = buffers.episode(episode_id);
        for entry in stacked {
            let slot = crate::apply::lookup::resolve_source_mut(&mut payload, &entry.placement)?;
            if !matches!(slot, Value::Tensor(_)) {
                return Err(ApplyError::new(format!(
                    "frame-stacked input '{}' must be a tensor",
                    entry.key
                )));
            }
            let Value::Tensor(frame) = std::mem::replace(slot, Value::Number(0.0)) else {
                unreachable!("frame confirmed a tensor above")
            };
            let window = if windows.contains_key(&entry.placement) {
                windows
                    .get_mut(&entry.placement)
                    .expect("window present (just checked)")
            } else {
                windows.entry(entry.placement.clone()).or_default()
            };
            let ObsPlan::Image(image_plan) = &adapter.obs_plans[entry.plan_index] else {
                unreachable!("only image plans are ever stacked")
            };
            window.push(frame, entry, image_plan)?;
            *slot = Value::Tensor(window.gather(entry)?);
        }
    }
    Ok(payload)
}

/// For a step that replays a queued action, so the windows hold every step and not only the
/// decision points.
pub fn observe_obs(
    adapter: &ResolvedAdapter,
    raw_obs: &BTreeMap<String, Value>,
    episode_id: &str,
    buffers: &mut FrameBuffers,
) -> Result<(), ApplyError> {
    let stacked = adapter.stacked_placements();
    if stacked.is_empty() {
        return Ok(());
    }
    let frames = crate::apply::obs::observe_obs(&adapter.obs_plans, stacked, raw_obs)?;
    let windows = buffers.episode(episode_id);
    for (entry, frame) in stacked.iter().zip(frames) {
        let ObsPlan::Image(image_plan) = &adapter.obs_plans[entry.plan_index] else {
            unreachable!("only image plans are ever stacked")
        };
        windows
            .entry(entry.placement.clone())
            .or_default()
            .push(frame, entry, image_plan)?;
    }
    Ok(())
}

/// Frame `k` of a chunk goes under `step + k`.
pub fn apply_actions(
    adapter: &ResolvedAdapter,
    raw_action: Value,
    action_space: &SpaceSpec,
    encodings: &dyn EncodingTransform,
    buffers: &mut FrameBuffers,
    episode_id: &str,
    step: i64,
) -> Result<SpaceValue, ApplyError> {
    let mut action = raw_action;
    let value = convert_action(adapter, &mut action, action_space, encodings)?;
    record_action(adapter, &action, buffers, episode_id, step)?;
    Ok(value)
}

/// Records nothing: for an action that will not run, as the head of a chunk that takes effect after
/// its observation. `action` is left repacked.
pub fn convert_action(
    adapter: &ResolvedAdapter,
    action: &mut Value,
    action_space: &SpaceSpec,
    encodings: &dyn EncodingTransform,
) -> Result<SpaceValue, ApplyError> {
    encodings.repack_action(action)?;
    let env_action = crate::apply::transform_action(adapter, action)?;
    tensor_to_space_value(env_action, action_space)
}

/// Takes the action after its custom encodings are repacked and before any scale, offset, range or
/// reorder.
pub fn record_action(
    adapter: &ResolvedAdapter,
    raw_action: &Value,
    buffers: &mut FrameBuffers,
    episode_id: &str,
    step: i64,
) -> Result<(), ApplyError> {
    if !adapter.reads_previous_action() {
        return Ok(());
    }
    let row = crate::apply::lookup::numeric_vector(raw_action)?;
    if row.len() != adapter.action_plan.in_dim as usize {
        return Err(ApplyError::new(format!(
            "cannot record the action executed at step {step}: it has {} elements but the \
             action plan reads {}",
            row.len(),
            adapter.action_plan.in_dim
        )));
    }
    buffers
        .inner
        .entry(episode_id.to_owned())
        .or_default()
        .actions
        .insert(step, row);
    Ok(())
}

fn tensor_to_space_value(action: Tensor, space: &SpaceSpec) -> Result<SpaceValue, ApplyError> {
    let integral = |values: Vec<f64>, kind: &str| -> Result<Vec<i64>, ApplyError> {
        values
            .into_iter()
            .map(|value| {
                if value.is_finite() && value.fract() == 0.0 {
                    Ok(value as i64)
                } else {
                    Err(ApplyError::new(format!(
                        "{kind} action must be an integer, got {value}"
                    )))
                }
            })
            .collect()
    };
    match space.spec.as_ref() {
        Some(SpaceKind::Box(_)) => {
            let cast = cast(&action, space.dtype)?;
            let reshaped = cast
                .reshape(&space.shape)
                .map_err(|err| ApplyError::new(format!("action reshape: {err}")))?;
            Ok(SpaceValue::Box(reshaped))
        }
        Some(SpaceKind::Discrete(_)) => {
            let value = to_f64_vec(&action);
            let first = integral(value, "Discrete")?
                .into_iter()
                .next()
                .ok_or_else(|| {
                    ApplyError::new("Discrete action produced an empty vector".to_owned())
                })?;
            Ok(SpaceValue::Discrete(first))
        }
        Some(SpaceKind::MultiBinary(_)) => Ok(SpaceValue::MultiBinary(
            to_f64_vec(&action).into_iter().map(|v| v != 0.0).collect(),
        )),
        Some(SpaceKind::MultiDiscrete(_)) => Ok(SpaceValue::MultiDiscrete(integral(
            to_f64_vec(&action),
            "MultiDiscrete",
        )?)),
        Some(SpaceKind::Text(_) | SpaceKind::Dict(_) | SpaceKind::Tuple(_)) => {
            Err(ApplyError::new(
                "a resolved adapter cannot produce a text/dict/tuple action".to_owned(),
            ))
        }
        None => Err(ApplyError::new("action space spec is missing".to_owned())),
    }
}

pub fn space_value_to_value(value: &SpaceValue, space: &SpaceSpec) -> Result<Value, ApplyError> {
    match value {
        SpaceValue::Box(tensor) => Ok(Value::Tensor(tensor.clone())),
        SpaceValue::Discrete(value) => Ok(Value::Int(*value)),
        SpaceValue::Text(text) => Ok(Value::Text(text.clone())),
        SpaceValue::MultiBinary(values) => {
            let bytes: Vec<u8> = values.iter().map(|value| u8::from(*value)).collect();
            Tensor::from_vec(bytes, space.shape.clone(), space.dtype)
                .map(Value::Tensor)
                .map_err(|err| ApplyError::new(format!("multibinary observation leaf: {err}")))
        }
        SpaceValue::MultiDiscrete(values) => {
            let bytes = encode_i64_scalars(values, space.dtype)
                .map_err(|err| ApplyError::new(format!("multidiscrete observation leaf: {err}")))?;
            Tensor::from_vec(bytes, space.shape.clone(), space.dtype)
                .map(Value::Tensor)
                .map_err(|err| ApplyError::new(format!("multidiscrete observation leaf: {err}")))
        }
        SpaceValue::Dict(values) => {
            let Some(SpaceKind::Dict(spec)) = space.spec.as_ref() else {
                return Err(ApplyError::new(
                    "dict observation value without a dict space".to_owned(),
                ));
            };
            let mut out: BTreeMap<String, Value> = BTreeMap::new();
            for (key, child_space) in spec.keys.iter().zip(spec.spaces.iter()) {
                if let Some(child) = values.get(key) {
                    out.insert(key.clone(), space_value_to_value(child, child_space)?);
                }
            }
            Ok(Value::Map(out))
        }
        SpaceValue::Tuple(values) => {
            let Some(SpaceKind::Tuple(spec)) = space.spec.as_ref() else {
                return Err(ApplyError::new(
                    "tuple observation value without a tuple space".to_owned(),
                ));
            };
            let mut out: Vec<Value> = Vec::with_capacity(values.len());
            for (child, child_space) in values.iter().zip(spec.spaces.iter()) {
                out.push(space_value_to_value(child, child_space)?);
            }
            Ok(Value::Tuple(out))
        }
    }
}

/// A route with custom inputs passes every top-level key as `referenced`: the callbacks see the
/// whole observation.
pub fn space_value_to_obs_map(
    value: &SpaceValue,
    space: &SpaceSpec,
    referenced: &BTreeSet<String>,
) -> Result<BTreeMap<String, Value>, ApplyError> {
    use crate::plans::OBS_ROOT_KEY;
    let mut out: BTreeMap<String, Value> = BTreeMap::new();
    match value {
        SpaceValue::Dict(values) => {
            let Some(SpaceKind::Dict(spec)) = space.spec.as_ref() else {
                return Err(ApplyError::new(
                    "dict observation value without a dict space".to_owned(),
                ));
            };
            for (key, child_space) in spec.keys.iter().zip(spec.spaces.iter()) {
                if referenced.contains(key.as_str())
                    && let Some(child) = values.get(key)
                {
                    // It would take the place of the whole observation.
                    if key == OBS_ROOT_KEY {
                        return Err(ApplyError::new(format!(
                            "env observation has a top-level key '{OBS_ROOT_KEY}', which collides \
                             with the reserved whole-observation envelope key; rename the env key"
                        )));
                    }
                    out.insert(key.clone(), space_value_to_value(child, child_space)?);
                }
            }
        }
        _ => {
            out.insert(OBS_ROOT_KEY.to_owned(), space_value_to_value(value, space)?);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
