//! The driver's calls into the model handler, each under its lock: grouped
//! predict, reset options, route release and eviction.

use std::sync::Arc;

use tokio::time::Instant;

use crate::timing::EndpointPhases;

use super::{Prediction, RuntimeError};
use crate::model::handler::{ModelHandler, ModelResetOptions, PredictFrames};
use crate::model::stages::Stages;
use crate::model::types::{EpisodeInfo, ModelObservation};

pub(super) async fn model_reset_options(
    source: Option<Arc<dyn ModelResetOptions>>,
    starts: &[EpisodeInfo],
    trials: &[u64],
) -> Result<Option<rlmesh_spaces::MetaMap>, RuntimeError> {
    use rlmesh_spaces::MetaValue;
    let Some(source) = source else {
        return Ok(None);
    };
    let mut lanes = Vec::with_capacity(starts.len());
    for (lane, episode) in starts.iter().enumerate() {
        let options = source
            .reset_options(episode, trials.get(lane).copied())
            .await
            .map_err(model_error)?;
        lanes.push(options.unwrap_or_default());
    }
    if let [only] = lanes.as_mut_slice() {
        return Ok(Some(std::mem::take(only)));
    }
    let keys: std::collections::BTreeSet<&String> = lanes.iter().flat_map(|l| l.keys()).collect();
    Ok(Some(
        keys.into_iter()
            .map(|key| {
                let values = lanes
                    .iter()
                    .map(|lane| lane.get(key).cloned().unwrap_or(MetaValue::Null))
                    .collect();
                (key.clone(), MetaValue::List(values))
            })
            .collect(),
    ))
}

pub(super) fn merge_options(
    model: Option<rlmesh_spaces::MetaMap>,
    reserved: Option<rlmesh_spaces::MetaMap>,
) -> Option<rlmesh_spaces::MetaMap> {
    let mut options = model.unwrap_or_default();
    options.extend(reserved.unwrap_or_default());
    (!options.is_empty()).then_some(options)
}

fn model_error(error: crate::Error) -> RuntimeError {
    RuntimeError::model_rpc_with_recoverability("model", error.is_transient(), error)
}

fn elapsed_ns(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

pub(super) async fn predict_grouped<M: ModelHandler>(
    model: &tokio::sync::Mutex<M>,
    stages: &Stages,
    contract: &rlmesh_spaces::EnvContract,
    observations: Vec<ModelObservation>,
) -> Vec<Result<Prediction, RuntimeError>> {
    let started = Instant::now();
    let Some(action_space) = contract.action_space.as_ref() else {
        return observations
            .iter()
            .map(|_| {
                Err(model_error(crate::Error::model(
                    "the env contract has no action space",
                )))
            })
            .collect();
    };
    let rows: Vec<usize> = observations.iter().map(|o| o.num_envs).collect();
    let (mut handler, results, stages) = stages.predict(model, observations).await;
    let user_ns = stages.user_ns();
    let adapter_ns = handler.take_adapter_ns();
    let held = handler.held_state();
    let (endpoint_total_ns, endpoint) = match handler.take_endpoint_timing() {
        Some((total, phases)) => (total, Some(phases)),
        None => (None, None),
    };
    let group_size = handler.take_group_size();
    drop(handler);
    let encode_started = Instant::now();
    let mut results = results.into_iter();
    rows.into_iter()
        .map(|rows| {
            let PredictFrames { actions, replay } = results
                .next()
                .ok_or_else(|| {
                    model_error(crate::Error::model(
                        "predict_grouped returned fewer results than groups",
                    ))
                })?
                .map_err(model_error)?;
            let frames = std::iter::once(actions)
                .chain(replay)
                .map(|frame| {
                    if frame.len() != rows {
                        return Err(model_error(crate::Error::model(format!(
                            "predict returned {} actions for {rows} lanes",
                            frame.len()
                        ))));
                    }
                    crate::model::types::check_actions_conform(action_space, &frame)
                        .map_err(model_error)?;
                    rlmesh_spaces::leaves::encode_leaf_slab(&frame, action_space)
                        .map_err(|err| model_error(crate::Error::model(err.to_string())))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let phases = endpoint.unwrap_or(EndpointPhases {
                user_ns,
                encode_ns: elapsed_ns(encode_started),
                preprocess_ns: stages.preprocess_ns,
                lock_wait_ns: stages.lock_wait_ns,
                forward_ns: stages.forward_ns,
                rows: stages.rows,
                ..EndpointPhases::default()
            });
            Ok(Prediction {
                frames,
                endpoint_total_ns: if endpoint.is_some() {
                    endpoint_total_ns
                } else {
                    Some(elapsed_ns(started))
                },
                phases: EndpointPhases {
                    adapter_ns,
                    held_episodes: held.map(|held| held.episodes.min(u64::from(u32::MAX)) as u32),
                    held_state_bytes: held.map(|held| held.bytes),
                    ..phases
                },
                group_size,
            })
        })
        .collect()
}

pub(super) async fn release<M: ModelHandler>(
    model: &tokio::sync::Mutex<M>,
    env_id: String,
) -> Result<(), RuntimeError> {
    let route_setup = model.lock().await.route_setup();
    match route_setup {
        Some(route_setup) => route_setup
            .release_adapter(&env_id)
            .await
            .map_err(model_error),
        None => Ok(()),
    }
}

pub(super) async fn evict<M: ModelHandler>(
    model: &tokio::sync::Mutex<M>,
    env_id: String,
    episode_ids: Vec<String>,
) -> Result<(), RuntimeError> {
    let mut handler = model.lock().await;
    if let Some(route_setup) = handler.route_setup() {
        route_setup
            .reset_adapter(&env_id, &episode_ids)
            .await
            .map_err(model_error)?;
    }
    handler
        .reset_adapter(&env_id, episode_ids)
        .await
        .map_err(model_error)
}
