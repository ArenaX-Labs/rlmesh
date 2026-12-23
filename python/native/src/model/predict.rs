use pyo3::prelude::*;
use rlmesh::Error as RLMeshError;
use rlmesh::binding::model::{
    Corner, EpisodeInfo, ModelObservation, PredictFn, PredictFrames, Preprocessed,
};
use rlmesh_adapters::v1::Value;
use rlmesh_spaces::SpaceValue;

use super::PyPredict;
use super::action::short_chunk_key;
use super::parts::by_parts;
use super::route::RouteEnvs;
use crate::adapters::{decode_value, encode_value};
use crate::spaces::{
    ValueBackend, batched_space_values_to_py_neutral, py_any_to_meta_map,
    space_value_to_py_neutral, values_at_edge,
};

impl PyPredict {
    pub(super) fn internal(&self, err: PyErr) -> RLMeshError {
        let error = crate::types::model_callback_error(&err);
        self.last_error.keep(err);
        error
    }

    /// None with inner models, whose predicts belong to one episode.
    fn spec_less_bucket(&self, horizon: u32) -> Option<u32> {
        if self.nested.is_some() {
            return None;
        }
        let horizon = horizon.max(1);
        if horizon > 1
            && (self.authored.predict_chunk_fn.is_some()
                || self.authored.predict_chunk_batch_fn.is_some())
        {
            self.authored
                .predict_chunk_batch_fn
                .is_some()
                .then_some(horizon)
        } else {
            self.authored.predict_batch_fn.is_some().then_some(1)
        }
    }
}

impl PredictFn for PyPredict {
    fn predict(&self, model_input: Value, episode: Option<&EpisodeInfo>) -> rlmesh::Result<Value> {
        rlmesh::binding::check_model_call()?;
        crate::gate::attach(|py| -> PyResult<Value> {
            let input = encode_value(py, &model_input)?;
            let context = episode_context_dict(py, episode, &self.envs)?;
            let action = self.authored.predict_fn.call1(py, (input, context))?;
            decode_value(action.bind(py))
        })
        .map_err(|err| self.internal(err))
    }

    fn predict_chunk(
        &self,
        model_input: Value,
        horizon: u32,
        episode: Option<&EpisodeInfo>,
    ) -> rlmesh::Result<Option<Value>> {
        rlmesh::binding::check_model_call()?;
        let Some(predict_chunk_fn) = self.authored.predict_chunk_fn.as_ref() else {
            return Ok(None);
        };
        crate::gate::attach(|py| -> PyResult<Value> {
            let input = encode_value(py, &model_input)?;
            let context = episode_context_dict(py, episode, &self.envs)?;
            let chunk = predict_chunk_fn.call1(py, (input, horizon, context))?;
            decode_value(chunk.bind(py))
        })
        .map(Some)
        .map_err(|err| self.internal(err))
    }

    fn has_chunk(&self) -> bool {
        self.authored.predict_chunk_fn.is_some()
    }

    fn predict_batch(
        &self,
        inputs: Vec<Value>,
        episodes: &[EpisodeInfo],
    ) -> rlmesh::Result<Vec<Value>> {
        rlmesh::binding::check_model_call()?;
        match self.authored.predict_batch_fn.as_ref() {
            Some(f) => call_batched(f, inputs, None, episodes, &self.envs)
                .map_err(|err| self.internal(err)),
            None => Err(RLMeshError::Internal(
                "predict_batch not implemented".to_string(),
            )),
        }
    }

    fn has_batch(&self) -> bool {
        self.authored.predict_batch_fn.is_some()
    }

    fn predict_chunk_batch(
        &self,
        inputs: Vec<Value>,
        horizon: u32,
        episodes: &[EpisodeInfo],
    ) -> rlmesh::Result<Vec<Value>> {
        rlmesh::binding::check_model_call()?;
        match self.authored.predict_chunk_batch_fn.as_ref() {
            Some(f) => call_batched(f, inputs, Some(horizon), episodes, &self.envs)
                .map_err(|err| self.internal(err)),
            None => Err(RLMeshError::Internal(
                "predict_chunk_batch not implemented".to_string(),
            )),
        }
    }

    fn has_chunk_batch(&self) -> bool {
        self.authored.predict_chunk_batch_fn.is_some()
    }

    fn allow_fusion(&self) -> bool {
        self.authored.allow_fusion
            && (self.authored.predict_batch_fn.is_some()
                || self.authored.predict_chunk_batch_fn.is_some())
    }

    fn native_chunk(&self) -> Option<u32> {
        self.authored.native_chunk
    }

    fn predict_spec_less(&self, observation: ModelObservation) -> rlmesh::Result<Vec<SpaceValue>> {
        if observation.num_envs > 1
            && observation.observation.is_some()
            && self.authored.predict_batch_fn.is_some()
        {
            return self
                .predict_spec_less_fused(vec![observation], None)
                .pop()
                .expect("one outcome per group")
                .map(|frames| frames.actions);
        }
        rlmesh::binding::check_model_call()?;
        let lanes = if observation.observation.is_some() {
            observation
                .decoded_lanes()
                .map_err(|err| RLMeshError::Internal(err.to_string()))?
        } else {
            Vec::new()
        };
        crate::gate::attach(|py| -> PyResult<rlmesh::Result<Vec<SpaceValue>>> {
            self.envs.remember(
                py,
                &observation.route.env_id,
                observation.env_contract.as_deref(),
            )?;
            let observation_space = observation
                .env_contract
                .as_ref()
                .and_then(|contract| contract.observation_space.as_ref());
            let obs = match (observation_space, lanes.len()) {
                (_, 0) => py.None().bind(py).clone(),
                (Some(space), 1) => space_value_to_py_neutral(py, &lanes[0], space)?,
                (Some(space), _) => batched_space_values_to_py_neutral(py, &lanes, space)?,
                (None, _) => {
                    return Err(pyo3::exceptions::PyRuntimeError::new_err(
                        "model worker requires observation space metadata",
                    ));
                }
            };
            let episode = (observation.num_envs == 1)
                .then(|| observation.route.episodes.first())
                .flatten();
            let context = episode_context_dict(py, episode, &self.envs)?;
            if episode.is_none() {
                let env_id = observation.route.env_id.as_str();
                context.set_item("env_id", env_id)?;
                context.set_item("env_contract", self.envs.get(py, env_id))?;
            }
            let contract = observation.env_contract.as_ref();
            let obs = self.preprocessed_arg(py, Corner::Predict, obs)?;
            let action = crate::nested::scoped(self.nested.as_ref(), episode, contract, || {
                self.authored.predict_fn.call1(py, (obs, context))
            })?;
            let action_space = observation
                .env_contract
                .as_ref()
                .and_then(|contract| contract.action_space.as_ref())
                .ok_or_else(|| {
                    pyo3::exceptions::PyRuntimeError::new_err(
                        "model worker requires action space metadata",
                    )
                })?;
            if observation.num_envs == 1 {
                Ok(self
                    .encode_action(py, action.bind(py), action_space, true)
                    .map(|action| vec![action]))
            } else {
                by_parts(action.bind(py), action_space)
                    .and_then(|actions| {
                        values_at_edge(
                            py,
                            &actions,
                            action_space,
                            observation.num_envs,
                            ValueBackend::Native,
                            Some(&self.edge),
                        )
                    })
                    .map_err(|err| {
                        pyo3::exceptions::PyTypeError::new_err(format!(
                            "predict received a batch of {} observations from a vector env and \
                         must return {} actions with a leading batch axis; define \
                         predict_batch for a batched forward, or serve the env as lanes \
                         for one observation per predict ({err})",
                            observation.num_envs, observation.num_envs
                        ))
                    })
                    .map(|actions| self.told(py, actions))
            }
        })
        .map_err(|err| self.internal(err))?
    }

    fn predict_spec_less_grouped(
        &self,
        groups: Vec<(ModelObservation, u32)>,
    ) -> Vec<rlmesh::Result<PredictFrames>> {
        let mut outcomes: Vec<Option<rlmesh::Result<PredictFrames>>> =
            (0..groups.len()).map(|_| None).collect();
        let mut buckets: Vec<SpecLessBucket> = Vec::new();
        let mut single: Vec<(usize, ModelObservation, u32)> = Vec::new();
        for (index, (observation, horizon)) in groups.into_iter().enumerate() {
            match self.spec_less_bucket(horizon) {
                Some(key) => join_bucket(
                    &mut buckets,
                    key,
                    self.authored.stacks_batches,
                    (index, observation, horizon),
                ),
                None => single.push((index, observation, horizon)),
            }
        }
        for ((key, _), members) in buckets {
            if members.len() == 1 {
                single.extend(members);
                continue;
            }
            let (indices, observations): (Vec<usize>, Vec<ModelObservation>) = members
                .into_iter()
                .map(|(index, observation, _)| (index, observation))
                .unzip();
            let horizon = (key > 1).then_some(key);
            for (index, outcome) in indices
                .into_iter()
                .zip(self.predict_spec_less_fused(observations, horizon))
            {
                outcomes[index] = Some(outcome);
            }
        }
        for (index, observation, horizon) in single {
            outcomes[index] = Some(self.predict_spec_less_chunked(observation, horizon));
        }
        outcomes
            .into_iter()
            .map(|outcome| {
                outcome.unwrap_or_else(|| {
                    Err(RLMeshError::Internal(
                        "spec-less grouped predict left a group unserved".to_string(),
                    ))
                })
            })
            .collect()
    }

    fn predict_spec_less_chunked(
        &self,
        observation: ModelObservation,
        execution_horizon: u32,
    ) -> rlmesh::Result<PredictFrames> {
        rlmesh::binding::check_model_call()?;
        let horizon = execution_horizon.max(1) as usize;
        if horizon > 1
            && observation.num_envs > 1
            && self.authored.predict_chunk_batch_fn.is_some()
            && observation.observation.is_some()
        {
            return self
                .predict_spec_less_fused(vec![observation], Some(horizon as u32))
                .pop()
                .expect("one outcome per group");
        }
        if horizon <= 1 || self.authored.predict_chunk_fn.is_none() || observation.num_envs != 1 {
            return Ok(PredictFrames {
                actions: self.predict_spec_less(observation)?,
                replay: Vec::new(),
            });
        }
        let predict_chunk_fn = self
            .authored
            .predict_chunk_fn
            .as_ref()
            .expect("checked predict_chunk_fn above");
        let lanes = observation
            .decoded_lanes()
            .map_err(|err| RLMeshError::Internal(err.to_string()))?;
        crate::gate::attach(|py| -> PyResult<rlmesh::Result<PredictFrames>> {
            self.envs.remember(
                py,
                &observation.route.env_id,
                observation.env_contract.as_deref(),
            )?;
            let contract = observation.env_contract.as_ref();
            let observation_space = contract
                .and_then(|contract| contract.observation_space.as_ref())
                .ok_or_else(|| {
                    pyo3::exceptions::PyRuntimeError::new_err(
                        "model worker requires observation space metadata",
                    )
                })?;
            let action_space = contract
                .and_then(|contract| contract.action_space.as_ref())
                .ok_or_else(|| {
                    pyo3::exceptions::PyRuntimeError::new_err(
                        "model worker requires action space metadata",
                    )
                })?;
            let lane = lanes.first().ok_or_else(|| {
                pyo3::exceptions::PyRuntimeError::new_err(
                    "spec-less chunked predict received no observation lane",
                )
            })?;
            let obs = space_value_to_py_neutral(py, lane, observation_space)?;
            let episode = observation.route.episodes.first();
            let context = episode_context_dict(py, episode, &self.envs)?;
            let obs = self.preprocessed_arg(py, Corner::PredictChunk, obs)?;
            let chunk = crate::nested::scoped(self.nested.as_ref(), episode, contract, || {
                predict_chunk_fn.call1(py, (obs, horizon as u32, context))
            })?;
            Ok(self
                .chunk_frames(
                    py,
                    chunk.bind(py),
                    action_space,
                    horizon,
                    &short_chunk_key(&observation, 0),
                )
                .map(|frames| {
                    let mut frames = frames.into_iter();
                    let first = frames.next().expect("chunk_frames returns a frame");
                    PredictFrames {
                        actions: vec![first],
                        replay: frames.map(|frame| vec![frame]).collect(),
                    }
                }))
        })
        .map_err(|err| self.internal(err))?
    }

    fn on_episode_end(&self, episode_id: &str) -> rlmesh::Result<()> {
        self.short_warned
            .lock()
            .expect("short-chunk set poisoned")
            .remove(episode_id);
        let Some(callback) = self.authored.on_episode_end.as_ref() else {
            return Ok(());
        };
        crate::gate::attach(|py| callback.call1(py, (episode_id,)))
            .map(|_| ())
            .map_err(|err| self.internal(err))
    }

    fn on_route_reset(&self, env_id: &str) -> rlmesh::Result<()> {
        let Some(callback) = self.authored.on_route_drop.as_ref() else {
            return Ok(());
        };
        crate::gate::attach(|py| callback.call1(py, (env_id,)))
            .map(|_| ())
            .map_err(|err| self.internal(err))
    }

    fn on_route_release(&self, env_id: &str) -> rlmesh::Result<()> {
        self.envs.forget(env_id);
        self.on_route_reset(env_id)
    }

    fn has_preprocess(&self) -> bool {
        self.authored.preprocess_fns.any()
    }

    fn preprocesses(&self, corner: Corner) -> bool {
        self.authored.preprocess_fns.get(corner).is_some()
    }

    fn preprocess(
        &self,
        corner: Corner,
        inputs: Vec<Value>,
        _episodes: &[EpisodeInfo],
    ) -> rlmesh::Result<Preprocessed> {
        self.preprocess_inputs(corner, inputs)
    }

    fn predict_preprocessed(
        &self,
        corner: Corner,
        preprocessed: Preprocessed,
        execution_horizon: u32,
        episodes: &[EpisodeInfo],
    ) -> rlmesh::Result<Vec<Value>> {
        self.forward_preprocessed(corner, preprocessed, execution_horizon, episodes)
    }

    fn has_reset_options(&self) -> bool {
        self.authored.reset_options_fn.is_some()
    }

    fn reset_options(
        &self,
        episode: &EpisodeInfo,
        trial_index: Option<u64>,
    ) -> rlmesh::Result<Option<rlmesh_spaces::MetaMap>> {
        let Some(reset_options) = self.authored.reset_options_fn.as_ref() else {
            return Ok(None);
        };
        crate::gate::attach(|py| -> PyResult<Option<rlmesh_spaces::MetaMap>> {
            let start = pyo3::types::PyDict::new(py);
            start.set_item("episode_id", &episode.episode_id)?;
            start.set_item("seed", episode.seed)?;
            start.set_item("trial_index", trial_index)?;
            let options = reset_options.call1(py, (start,))?;
            if options.is_none(py) {
                return Ok(None);
            }
            py_any_to_meta_map(options.bind(py)).map(Some)
        })
        .map_err(|err| self.internal(err))
    }
}

pub(super) fn episode_context_dict<'py>(
    py: Python<'py>,
    episode: Option<&EpisodeInfo>,
    envs: &RouteEnvs,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item(
        "episode_id",
        episode
            .map(|episode| episode.episode_id.as_str())
            .unwrap_or(""),
    )?;
    dict.set_item("episode_seed", episode.and_then(|episode| episode.seed))?;
    let env_id = episode.map(|episode| episode.env_id.as_str()).unwrap_or("");
    dict.set_item("env_id", env_id)?;
    dict.set_item("env_contract", envs.get(py, env_id))?;
    Ok(dict)
}

type SpecLessMember = (usize, ModelObservation, u32);
type SpecLessBucket = ((u32, Option<rlmesh_spaces::SpaceSpec>), Vec<SpecLessMember>);

/// A bucket holds one horizon, and one observation space when its fused call stacks the rows.
fn join_bucket(
    buckets: &mut Vec<SpecLessBucket>,
    horizon: u32,
    stacks: bool,
    member: SpecLessMember,
) {
    let space = member
        .1
        .env_contract
        .as_ref()
        .filter(|_| stacks)
        .and_then(|contract| contract.observation_space.clone());
    let key = (horizon, space);
    match buckets.iter_mut().find(|(bucket, _)| *bucket == key) {
        Some((_, members)) => members.push(member),
        None => buckets.push((key, vec![member])),
    }
}

fn call_batched(
    fn_obj: &Py<PyAny>,
    inputs: Vec<Value>,
    horizon: Option<u32>,
    episodes: &[EpisodeInfo],
    envs: &RouteEnvs,
) -> PyResult<Vec<Value>> {
    crate::gate::attach(|py| -> PyResult<Vec<Value>> {
        let list = pyo3::types::PyList::empty(py);
        for model_input in &inputs {
            list.append(encode_value(py, model_input)?)?;
        }
        let contexts = pyo3::types::PyList::empty(py);
        for episode in episodes {
            contexts.append(episode_context_dict(py, Some(episode), envs)?)?;
        }
        let result = match horizon {
            Some(h) => fn_obj.call1(py, (list, h, contexts))?,
            None => fn_obj.call1(py, (list, contexts))?,
        };
        decode_rows(result.bind(py), inputs.len())
    })
}

pub(super) fn decode_rows(result: &Bound<'_, PyAny>, rows: usize) -> PyResult<Vec<Value>> {
    let mut out = Vec::with_capacity(rows);
    for item in result.try_iter()? {
        let item = item?;
        if item.is_instance_of::<pyo3::exceptions::PyBaseException>() {
            return Err(PyErr::from_value(item));
        }
        out.push(decode_value(&item)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::Authored;
    use super::*;
    use pyo3::types::PyDictMethods;
    use rlmesh::binding::model::PredictFn;

    fn batch_corner_error_regression(chunked: bool) {
        crate::gate::attach(|py| {
            let exception = crate::types::ModelException::new_err("batch refused");
            exception.value(py).setattr("is_recoverable", true).unwrap();
            let globals = pyo3::types::PyDict::new(py);
            globals.set_item("failure", exception.value(py)).unwrap();
            py.run(c"def fail(*args):\n    raise failure", Some(&globals), None)
                .unwrap();
            let fail = globals.get_item("fail").unwrap().unwrap().unbind();
            let predict = PyPredict {
                authored: Authored {
                    predict_fn: fail.clone_ref(py),
                    predict_chunk_fn: None,
                    predict_batch_fn: Some(fail.clone_ref(py)),
                    predict_chunk_batch_fn: Some(fail),
                    preprocess_fns: Default::default(),
                    configure_fn: None,
                    spec_fn: None,
                    on_episode_end: None,
                    on_route_drop: None,
                    reset_options_fn: None,
                    allow_fusion: true,
                    stacks_batches: true,
                    native_chunk: None,
                    error_name: None,
                },
                short_warned: Default::default(),
                edge: rlmesh::binding::Edge::of_model(),
                nested: None,
                last_error: Default::default(),
                envs: RouteEnvs::default(),
            };
            {
                let error = if chunked {
                    predict.predict_chunk_batch(vec![Value::Number(0.)], 2, &[])
                } else {
                    predict.predict_batch(vec![Value::Number(0.)], &[])
                }
                .unwrap_err();
                assert_eq!(error.class(), rlmesh::ErrorClass::ModelException);
                assert!(error.is_recoverable());
                let RLMeshError::Model(error) = error else {
                    panic!()
                };
                assert_eq!(error.message, "batch refused");
                let original = predict.last_error.take().unwrap();
                assert!(original.value(py).is(exception.value(py)));
            }
        });
    }
    #[test]
    fn batch_preserves_model_error_identity_and_wire_text() {
        batch_corner_error_regression(false);
    }

    #[test]
    fn chunk_batch_preserves_model_error_identity_and_wire_text() {
        batch_corner_error_regression(true);
    }
}
