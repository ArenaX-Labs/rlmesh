//! Served-model requests and replies.

use super::lockstep::{endpoint_timing_from_pb, endpoint_timing_to_pb};
use super::pb;
use crate::prelude::*;

use bytes::{Buf, Bytes};
use prost::Message as _;

use crate::segments::Segments;

use crate::wire::error::WireError;
use crate::wire::model::{
    ModelChunkStart, ModelEpisode, ModelFault, ModelGroup, ModelHistoryRow, ModelReply,
    ModelRequest, ModelResolve, ModelResolved,
};
use crate::wire::timing::EndpointTiming;

fn leaves_to_pb(leaves: &[Bytes]) -> pb::Leaves {
    pb::Leaves {
        leaves: leaves.to_vec(),
    }
}

fn leaves_from_pb(leaves: Option<pb::Leaves>) -> Vec<Bytes> {
    leaves.map(|l| l.leaves).unwrap_or_default()
}

fn episodes_to_pb(episodes: &[ModelEpisode]) -> Vec<pb::ModelEpisode> {
    episodes
        .iter()
        .map(|e| pb::ModelEpisode {
            id: e.id.clone(),
            seed: e.seed,
        })
        .collect()
}

fn episodes_from_pb(episodes: Vec<pb::ModelEpisode>) -> Vec<ModelEpisode> {
    episodes
        .into_iter()
        .map(|e| ModelEpisode {
            id: e.id,
            seed: e.seed,
        })
        .collect()
}

fn fault_to_pb(fault: &ModelFault) -> pb::ModelFault {
    pb::ModelFault {
        code: fault.code.clone(),
        message: fault.message.clone(),
        recoverable: fault.recoverable,
    }
}

fn fault_from_pb(fault: pb::ModelFault) -> ModelFault {
    ModelFault {
        code: fault.code,
        message: fault.message,
        recoverable: fault.recoverable,
    }
}

/// Encodes a request to a served model.
pub fn encode_model_request(request: &ModelRequest) -> Vec<u8> {
    model_request_to_pb(request).encode_to_vec()
}

/// Appends an encoded request to a served model to `out`, the same bytes as
/// [`encode_model_request`]: a large slab is shared with the request, not copied.
pub fn encode_model_request_into(request: &ModelRequest, out: &mut Segments) {
    model_request_to_pb(request).encode_raw(out);
}

pub(super) fn model_request_to_pb(request: &ModelRequest) -> pb::ModelRequest {
    use pb::model_request::Kind;
    let kind = match request {
        ModelRequest::Resolve(r) => Kind::Resolve(pb::ModelResolve {
            route: r.route.clone(),
            contract_json: r.contract_json.clone(),
            replan_every: r.replan_every,
            delivers_history: r.delivers_history,
            reads_advisories: r.reads_advisories,
        }),
        ModelRequest::Predict(groups) => Kind::Predict(pb::ModelPredict {
            groups: groups
                .iter()
                .map(|g| pb::ModelGroup {
                    route: g.route.clone(),
                    episodes: episodes_to_pb(&g.episodes),
                    observation: Some(leaves_to_pb(&g.observation)),
                    history: g
                        .history
                        .iter()
                        .map(|h| pb::ModelHistoryRow {
                            observation: Some(leaves_to_pb(&h.observation)),
                            episodes: episodes_to_pb(&h.episodes),
                            step: h.step,
                        })
                        .collect(),
                    step: g.step,
                    starts: g
                        .starts
                        .iter()
                        .map(|s| pb::ModelChunkStart {
                            row: s.row,
                            step: s.step,
                        })
                        .collect(),
                })
                .collect(),
        }),
        ModelRequest::Reset { route, episode_ids } => Kind::Reset(pb::ModelReset {
            route: route.clone(),
            episode_ids: episode_ids.clone(),
        }),
        ModelRequest::Release { route } => Kind::Release(pb::ModelRelease {
            route: route.clone(),
        }),
        ModelRequest::Describe => Kind::Describe(pb::ModelDescribe {}),
        ModelRequest::ResetOptions {
            route,
            episode,
            trial_index,
        } => Kind::ResetOptions(pb::ModelResetOptions {
            route: route.clone(),
            episode: episodes_to_pb(core::slice::from_ref(episode)).pop(),
            trial_index: *trial_index,
        }),
    };
    pb::ModelRequest { kind: Some(kind) }
}

/// Decodes a request to a served model. The slabs slice a `buf` that is [`Bytes`] (no copy),
/// and are copied once out of any other buffer.
pub fn decode_model_request(buf: impl Buf) -> Result<ModelRequest, WireError> {
    model_request_from_pb(pb::ModelRequest::decode(buf)?)
}

pub(super) fn model_request_from_pb(request: pb::ModelRequest) -> Result<ModelRequest, WireError> {
    use pb::model_request::Kind;
    let kind = request
        .kind
        .ok_or_else(|| WireError::malformed("model request", "no kind (a newer request?)"))?;
    Ok(match kind {
        Kind::Resolve(r) => ModelRequest::Resolve(ModelResolve {
            route: r.route,
            contract_json: r.contract_json,
            replan_every: r.replan_every,
            delivers_history: r.delivers_history,
            reads_advisories: r.reads_advisories,
        }),
        Kind::Predict(p) => ModelRequest::Predict(
            p.groups
                .into_iter()
                .map(|g| {
                    if let Some(start) =
                        g.starts.iter().find(|s| s.row as usize >= g.episodes.len())
                    {
                        return Err(WireError::malformed(
                            "model predict",
                            format!(
                                "a chunk start for row {} of {}",
                                start.row,
                                g.episodes.len()
                            ),
                        ));
                    }
                    Ok(ModelGroup {
                        starts: g
                            .starts
                            .iter()
                            .map(|s| ModelChunkStart {
                                row: s.row,
                                step: s.step,
                            })
                            .collect(),
                        route: g.route,
                        episodes: episodes_from_pb(g.episodes),
                        observation: leaves_from_pb(g.observation),
                        history: g
                            .history
                            .into_iter()
                            .map(|h| ModelHistoryRow {
                                observation: leaves_from_pb(h.observation),
                                episodes: episodes_from_pb(h.episodes),
                                step: h.step,
                            })
                            .collect(),
                        step: g.step,
                    })
                })
                .collect::<Result<_, _>>()?,
        ),
        Kind::Reset(r) => ModelRequest::Reset {
            route: r.route,
            episode_ids: r.episode_ids,
        },
        Kind::Release(r) => ModelRequest::Release { route: r.route },
        Kind::Describe(_) => ModelRequest::Describe,
        Kind::ResetOptions(r) => ModelRequest::ResetOptions {
            route: r.route,
            episode: episodes_from_pb(r.episode.into_iter().collect())
                .pop()
                .unwrap_or_default(),
            trial_index: r.trial_index,
        },
    })
}

/// Encodes a served model's reply and what the model measured answering.
pub fn encode_model_reply(reply: &ModelReply, timing: Option<&EndpointTiming>) -> Vec<u8> {
    model_reply_to_pb(reply, timing).encode_to_vec()
}

pub(super) fn model_reply_to_pb(
    reply: &ModelReply,
    timing: Option<&EndpointTiming>,
) -> pb::ModelReply {
    use pb::model_reply::Kind;
    let kind = match reply {
        ModelReply::Resolved(r) => Kind::Resolved(pb::ModelResolved {
            native_chunk: r.native_chunk,
            history: r
                .history
                .as_ref()
                .map(|(keys, prunable)| pb::ModelHistoryNeeds {
                    keys: keys.clone(),
                    prunable: *prunable,
                }),
            reset_options: r.reset_options,
            advisories: r
                .advisories
                .iter()
                .map(|(severity, message)| pb::ModelAdvisory {
                    severity: severity.clone(),
                    message: message.clone(),
                })
                .collect(),
        }),
        ModelReply::Predicted(outcomes) => Kind::Predicted(pb::ModelPredicted {
            outcomes: outcomes
                .iter()
                .map(|o| pb::ModelOutcome {
                    outcome: Some(match o {
                        Ok(frames) => pb::model_outcome::Outcome::Frames(pb::ModelFrames {
                            frames: frames.iter().map(|f| leaves_to_pb(f)).collect(),
                        }),
                        Err(fault) => pb::model_outcome::Outcome::Fault(fault_to_pb(fault)),
                    }),
                })
                .collect(),
        }),
        ModelReply::Done => Kind::Done(pb::ModelDone {}),
        ModelReply::Described(json) => Kind::DescribeJson(json.clone()),
        ModelReply::Options(json) => Kind::OptionsJson(json.clone()),
        ModelReply::Fault(fault) => Kind::Fault(fault_to_pb(fault)),
    };
    pb::ModelReply {
        kind: Some(kind),
        timing: timing.map(endpoint_timing_to_pb),
    }
}

/// Decodes a served model's reply and its timing. The slabs slice `buf`
/// (no copy).
pub fn decode_model_reply(buf: Bytes) -> Result<(ModelReply, Option<EndpointTiming>), WireError> {
    model_reply_from_pb(pb::ModelReply::decode(buf)?)
}

pub(super) fn model_reply_from_pb(
    reply: pb::ModelReply,
) -> Result<(ModelReply, Option<EndpointTiming>), WireError> {
    use pb::model_reply::Kind;
    let timing = reply.timing.map(endpoint_timing_from_pb);
    let kind = reply
        .kind
        .ok_or_else(|| WireError::malformed("model reply", "no kind (a newer reply?)"))?;
    let reply = match kind {
        Kind::Resolved(r) => ModelReply::Resolved(ModelResolved {
            native_chunk: r.native_chunk,
            history: r.history.map(|h| (h.keys, h.prunable)),
            reset_options: r.reset_options,
            advisories: r
                .advisories
                .into_iter()
                .map(|a| (a.severity, a.message))
                .collect(),
        }),
        Kind::Predicted(p) => ModelReply::Predicted(
            p.outcomes
                .into_iter()
                .map(|o| match o.outcome {
                    Some(pb::model_outcome::Outcome::Frames(f)) => {
                        Ok(f.frames.into_iter().map(|frame| frame.leaves).collect())
                    }
                    Some(pb::model_outcome::Outcome::Fault(fault)) => Err(fault_from_pb(fault)),
                    None => Err(ModelFault {
                        code: "INVALID_REQUEST".into(),
                        message: "an outcome with neither frames nor a fault".into(),
                        recoverable: false,
                    }),
                })
                .collect(),
        ),
        Kind::Done(_) => ModelReply::Done,
        Kind::DescribeJson(json) => ModelReply::Described(json),
        Kind::OptionsJson(json) => ModelReply::Options(json),
        Kind::Fault(fault) => ModelReply::Fault(fault_from_pb(fault)),
    };
    Ok((reply, timing))
}
