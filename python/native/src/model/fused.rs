use pyo3::prelude::*;
use rlmesh::Error as RLMeshError;
use rlmesh::binding::model::{ModelObservation, PredictFrames};
use rlmesh_spaces::SpaceValue;

use super::PyPredict;
use super::action::short_chunk_key;
use super::predict::episode_context_dict;
use crate::spaces::space_value_to_py_neutral;

impl PyPredict {
    /// Serve several spec-less groups' lanes in ONE batched corner call: `predict_batch`
    /// without a horizon, `predict_chunk_batch` with one. Each group keeps its own
    /// outcome; a corner failure fails every group in the call.
    pub(super) fn predict_spec_less_fused(
        &self,
        observations: Vec<ModelObservation>,
        horizon: Option<u32>,
    ) -> Vec<rlmesh::Result<PredictFrames>> {
        if let Err(error) = rlmesh::binding::check_model_call() {
            return observations.iter().map(|_| Err(error.clone())).collect();
        }
        let decoded: Vec<rlmesh::Result<Vec<SpaceValue>>> = observations
            .iter()
            .map(|observation| {
                observation
                    .decoded_lanes()
                    .map_err(|err| RLMeshError::Internal(err.to_string()))
            })
            .collect();
        Python::attach(|py| {
            let mut outcomes: Vec<Option<rlmesh::Result<PredictFrames>>> =
                (0..observations.len()).map(|_| None).collect();
            let inputs = pyo3::types::PyList::empty(py);
            let contexts = pyo3::types::PyList::empty(py);
            let mut served: Vec<(usize, usize, &rlmesh_spaces::SpaceSpec)> = Vec::new();
            for (index, (observation, lanes)) in observations.iter().zip(decoded).enumerate() {
                let staged = lanes.and_then(|lanes| {
                    self.stage_fused_lanes(py, observation, &lanes, &inputs, &contexts)
                });
                match staged {
                    Ok((lanes, action_space)) => served.push((index, lanes, action_space)),
                    Err(error) => outcomes[index] = Some(Err(error)),
                }
            }
            if !served.is_empty() {
                let total: usize = served.iter().map(|(_, lanes, _)| lanes).sum();
                let corner = if horizon.is_some() {
                    rlmesh::binding::model::Corner::PredictChunkBatch
                } else {
                    rlmesh::binding::model::Corner::PredictBatch
                };
                let called = self
                    .preprocessed_arg(py, corner, inputs.into_any())
                    .and_then(|inputs| match horizon {
                        Some(h) => self
                            .predict_chunk_batch_fn
                            .as_ref()
                            .expect("chunk bucket needs predict_chunk_batch")
                            .call1(py, (inputs, h, contexts)),
                        None => self
                            .predict_batch_fn
                            .as_ref()
                            .expect("batch bucket needs predict_batch")
                            .call1(py, (inputs, contexts)),
                    })
                    .and_then(|result| {
                        result
                            .bind(py)
                            .try_iter()?
                            .collect::<PyResult<Vec<Bound<'_, PyAny>>>>()
                    })
                    .map_err(|err| self.internal(err))
                    .and_then(|items| {
                        let corner = if horizon.is_some() {
                            "predict_chunk_batch"
                        } else {
                            "predict_batch"
                        };
                        if items.len() == total {
                            Ok(items)
                        } else {
                            Err(RLMeshError::model(format!(
                                "{corner} returned {} results for {total} lanes",
                                items.len()
                            )))
                        }
                    });
                match called {
                    Ok(items) => {
                        let mut items = items.into_iter();
                        for (index, lanes, action_space) in served {
                            let lane_items: Vec<_> = items.by_ref().take(lanes).collect();
                            let observation = &observations[index];
                            outcomes[index] = Some(match horizon {
                                None => lane_items
                                    .iter()
                                    .map(|item| self.encode_action(py, item, action_space, false))
                                    .collect::<rlmesh::Result<Vec<_>>>()
                                    .map(|actions| PredictFrames {
                                        actions,
                                        replay: Vec::new(),
                                    }),
                                Some(h) => lane_items
                                    .iter()
                                    .enumerate()
                                    .map(|(lane, chunk)| {
                                        self.chunk_frames(
                                            py,
                                            chunk,
                                            action_space,
                                            h as usize,
                                            &short_chunk_key(observation, lane),
                                        )
                                    })
                                    .collect::<rlmesh::Result<Vec<_>>>()
                                    .and_then(PredictFrames::from_lane_frames),
                            });
                        }
                    }
                    Err(error) => {
                        for (index, _, _) in served {
                            outcomes[index] = Some(Err(error.clone()));
                        }
                    }
                }
            }
            outcomes
                .into_iter()
                .map(|outcome| {
                    outcome.unwrap_or_else(|| {
                        Err(RLMeshError::Internal(
                            "fused spec-less predict left a group unserved".to_string(),
                        ))
                    })
                })
                .collect()
        })
    }

    /// Append one spec-less group's lanes and per-row contexts to a fused call's lists,
    /// returning its lane count and action space. Nothing is appended on failure.
    fn stage_fused_lanes<'a>(
        &self,
        py: Python<'_>,
        observation: &'a ModelObservation,
        lanes: &[SpaceValue],
        inputs: &Bound<'_, pyo3::types::PyList>,
        contexts: &Bound<'_, pyo3::types::PyList>,
    ) -> rlmesh::Result<(usize, &'a rlmesh_spaces::SpaceSpec)> {
        let contract = observation.env_contract.as_deref();
        let observation_space = required_space(
            contract.and_then(|c| c.observation_space.as_ref()),
            "observation",
        )?;
        let action_space =
            required_space(contract.and_then(|c| c.action_space.as_ref()), "action")?;
        let mut rows = Vec::with_capacity(lanes.len());
        let staged = (|| -> PyResult<()> {
            self.envs
                .remember(py, &observation.route.env_id, contract)?;
            for (lane, value) in lanes.iter().enumerate() {
                let episode = observation.route.episodes.get(lane);
                let context = episode_context_dict(py, episode, &self.envs)?;
                if episode.is_none_or(|episode| episode.env_id.is_empty()) {
                    let env_id = observation.route.env_id.as_str();
                    context.set_item("env_id", env_id)?;
                    context.set_item("env_contract", self.envs.get(py, env_id))?;
                }
                rows.push((
                    space_value_to_py_neutral(py, value, observation_space)?,
                    context,
                ));
            }
            for (input, context) in rows {
                inputs.append(input)?;
                contexts.append(context)?;
            }
            Ok(())
        })();
        staged.map_err(|err| self.internal(err))?;
        Ok((lanes.len(), action_space))
    }
}

fn required_space<'a>(
    space: Option<&'a rlmesh_spaces::SpaceSpec>,
    what: &str,
) -> rlmesh::Result<&'a rlmesh_spaces::SpaceSpec> {
    space
        .ok_or_else(|| RLMeshError::Runtime(format!("model worker requires {what} space metadata")))
}
