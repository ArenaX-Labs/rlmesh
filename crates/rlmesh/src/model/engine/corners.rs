//! Choosing and calling the model's predict corner, and capping the chunk it
//! returns to the execution horizon.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use rlmesh_adapters::v1::{Value, split_chunk};

use super::adapt::{annotate_predict_error, inputs_summary};
use crate::model::predict_fn::{Corner, PredictFn, Preprocessed};
use crate::model::types::EpisodeInfo;
use crate::{Error, Result};

#[derive(Debug, Default)]
pub(crate) struct ShortChunkWarned(Mutex<HashSet<String>>);

impl ShortChunkWarned {
    pub(crate) fn first(&self, key: &str) -> bool {
        self.0
            .lock()
            .expect("short-chunk set poisoned")
            .insert(key.to_string())
    }

    pub(crate) fn remove(&self, key: &str) {
        self.0.lock().expect("short-chunk set poisoned").remove(key);
    }
}

fn warn_key(episode: Option<&EpisodeInfo>) -> String {
    match episode {
        Some(episode) if !episode.episode_id.is_empty() => episode.episode_id.clone(),
        Some(episode) => format!("route:{}", episode.env_id),
        None => "route:".to_string(),
    }
}
pub(super) fn corner_for(predict: &dyn PredictFn, horizon: u32) -> Corner {
    if horizon > 1 && predict.has_chunk_batch() {
        Corner::PredictChunkBatch
    } else if horizon > 1 && predict.has_chunk() {
        Corner::PredictChunk
    } else if predict.has_batch() {
        Corner::PredictBatch
    } else {
        Corner::Predict
    }
}

/// One corner call's inputs: as assembled, or as the model's preprocess stage left them.
pub(super) enum Inputs {
    Raw(Vec<Value>),
    Batch(Preprocessed),
    Lanes(Vec<Preprocessed>),
}

fn check_rows(episodes: &[EpisodeInfo], num_envs: usize) -> Result<()> {
    if episodes.len() != num_envs {
        return Err(Error::model(format!(
            "predict carries {} episode rows for {num_envs} lanes; episode identity \
             is row-aligned with the observation",
            episodes.len()
        )));
    }
    Ok(())
}

/// The preprocess stage of one corner call, when the model has one for `corner`.
pub(super) fn preprocess_corner(
    predict: &Arc<dyn PredictFn>,
    corner: Corner,
    inputs: Vec<Value>,
    episodes: &[EpisodeInfo],
    num_envs: usize,
) -> Result<Inputs> {
    check_rows(episodes, num_envs)?;
    if !predict.preprocesses(corner) {
        return Ok(Inputs::Raw(inputs));
    }
    if corner.is_batched() {
        return predict
            .preprocess(corner, inputs, episodes)
            .map(Inputs::Batch);
    }
    inputs
        .into_iter()
        .enumerate()
        .map(|(index, input)| {
            predict.preprocess(
                corner,
                vec![input],
                episodes.get(index..=index).unwrap_or(&[]),
            )
        })
        .collect::<Result<Vec<_>>>()
        .map(Inputs::Lanes)
}

pub(super) fn dispatch_corners(
    predict: &Arc<dyn PredictFn>,
    inputs: Vec<Value>,
    episodes: &[EpisodeInfo],
    horizon: u32,
    num_envs: usize,
    short_chunk_warned: &ShortChunkWarned,
) -> Result<Vec<Vec<Value>>> {
    check_rows(episodes, num_envs)?;
    let corner = corner_for(predict.as_ref(), horizon);
    call_corner(
        predict,
        corner,
        Inputs::Raw(inputs),
        episodes,
        horizon,
        num_envs,
        short_chunk_warned,
    )
}

fn one(mut values: Vec<Value>, corner: Corner) -> Result<Value> {
    match (values.pop(), values.is_empty()) {
        (Some(value), true) => Ok(value),
        _ => Err(Error::model(format!(
            "{} returned {} results for one lane",
            corner.name(),
            values.len() + 1
        ))),
    }
}

pub(super) fn call_corner(
    predict: &Arc<dyn PredictFn>,
    corner: Corner,
    inputs: Inputs,
    episodes: &[EpisodeInfo],
    horizon: u32,
    num_envs: usize,
    short_chunk_warned: &ShortChunkWarned,
) -> Result<Vec<Vec<Value>>> {
    let native_chunk = predict.native_chunk();
    let chunked = |index: usize, chunk: Value| {
        take_prefix(
            split_chunk(chunk).map_err(Error::from_apply)?,
            horizon,
            native_chunk,
            short_chunk_warned,
            &warn_key(episodes.get(index)),
        )
    };
    let lane_episodes = |index: usize| episodes.get(index..=index).unwrap_or(&[]);
    match corner {
        Corner::PredictChunkBatch | Corner::PredictBatch => {
            let outputs = match inputs {
                Inputs::Raw(inputs) if corner == Corner::PredictChunkBatch => {
                    predict.predict_chunk_batch(inputs, horizon, episodes)?
                }
                Inputs::Raw(inputs) => predict.predict_batch(inputs, episodes)?,
                Inputs::Batch(preprocessed) => {
                    predict.predict_preprocessed(corner, preprocessed, horizon, episodes)?
                }
                Inputs::Lanes(_) => {
                    return Err(Error::Internal(format!(
                        "{} was preprocessed per lane",
                        corner.name()
                    )));
                }
            };
            if outputs.len() != num_envs {
                let what = if corner == Corner::PredictBatch {
                    "actions"
                } else {
                    "chunks"
                };
                return Err(Error::model(format!(
                    "{} returned {} {what} for {num_envs} lanes",
                    corner.name(),
                    outputs.len()
                )));
            }
            if corner == Corner::PredictBatch {
                return Ok(outputs.into_iter().map(|action| vec![action]).collect());
            }
            outputs
                .into_iter()
                .enumerate()
                .map(|(index, chunk)| chunked(index, chunk))
                .collect()
        }
        Corner::PredictChunk | Corner::Predict => {
            let finish = |index: usize, output: Result<Value>| -> Result<Vec<Value>> {
                let output = output?;
                if corner == Corner::Predict {
                    Ok(vec![output])
                } else {
                    chunked(index, output)
                }
            };
            match inputs {
                Inputs::Raw(inputs) => inputs
                    .into_iter()
                    .enumerate()
                    .map(|(index, input)| {
                        let output = if corner == Corner::Predict {
                            predict.predict(input, episodes.get(index))
                        } else {
                            predict
                                .predict_chunk(input, horizon, episodes.get(index))
                                .and_then(|chunk| {
                                    chunk.ok_or_else(|| {
                                        Error::model(
                                            "model reports a chunk corner (has_chunk) but \
                                             predict_chunk returned None",
                                        )
                                    })
                                })
                        };
                        finish(index, output)
                    })
                    .collect(),
                Inputs::Lanes(preprocessed) => preprocessed
                    .into_iter()
                    .enumerate()
                    .map(|(index, preprocessed)| {
                        let output = predict
                            .predict_preprocessed(
                                corner,
                                preprocessed,
                                horizon,
                                lane_episodes(index),
                            )
                            .and_then(|values| one(values, corner));
                        finish(index, output)
                    })
                    .collect(),
                Inputs::Batch(_) => Err(Error::Internal(format!(
                    "{} was preprocessed as a batch",
                    corner.name()
                ))),
            }
        }
    }
}

pub(super) fn dispatch_route_corners(
    predict: &Arc<dyn PredictFn>,
    inputs: Vec<Value>,
    episodes: &[EpisodeInfo],
    horizon: u32,
    num_envs: usize,
    short_chunk_warned: &ShortChunkWarned,
) -> Result<Vec<Vec<Value>>> {
    let input_summary = inputs_summary(&inputs);
    dispatch_corners(
        predict,
        inputs,
        episodes,
        horizon,
        num_envs,
        short_chunk_warned,
    )
    .map_err(|err| annotate_predict_error(err, &input_summary))
}

pub(super) fn take_prefix(
    mut frames: Vec<Value>,
    horizon: u32,
    native_chunk: Option<u32>,
    short_chunk_warned: &ShortChunkWarned,
    warn_key: &str,
) -> Result<Vec<Value>> {
    match native_chunk {
        Some(native) if frames.len() != native as usize => {
            return Err(Error::invalid_argument(chunk_length_text(
                native,
                frames.len(),
                horizon,
            )));
        }
        Some(_) => {}
        None => {
            if frames.len() < horizon as usize && short_chunk_warned.first(warn_key) {
                crate::warnings::warn(
                    crate::WarningCategory::RuntimeWarning,
                    short_chunk_text(frames.len(), horizon),
                )?;
            }
        }
    }
    if frames.is_empty() && horizon > 1 {
        return Err(Error::invalid_argument(
            "a chunked model returned an empty action chunk",
        ));
    }
    frames.truncate(horizon as usize);
    Ok(frames)
}

/// The warning about an undeclared chunk shorter than `replan_every`.
pub fn short_chunk_text(frames: usize, horizon: impl std::fmt::Display) -> String {
    format!(
        "the model returned {frames} actions for replan_every={horizon}; replaying what there \
         is and replanning early. Declare the model's native_chunk so a run can check \
         replan_every before it starts."
    )
}

/// The refusal of a chunk that is not as long as the model declares.
pub fn chunk_length_text(native: u32, frames: usize, horizon: impl std::fmt::Display) -> String {
    format!(
        "the model declares native_chunk={native} but its chunk corner returned {frames} \
         actions at replan_every={horizon}: return the whole chunk, of which the run plays the \
         first replan_every actions, or drop the declaration"
    )
}

pub(super) fn bucket_fuses(predict: &dyn PredictFn, horizon: u32) -> bool {
    if horizon > 1 {
        predict.has_chunk_batch() || (!predict.has_chunk() && predict.has_batch())
    } else {
        predict.has_batch()
    }
}
