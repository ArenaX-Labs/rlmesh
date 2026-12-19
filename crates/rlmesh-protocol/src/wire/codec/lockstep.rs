//! Lockstep steps, requests and replies.

use super::pb;
use crate::prelude::*;

use bytes::{Buf, Bytes};
use prost::Message as _;

use crate::segments::Segments;

use crate::wire::error::WireError;
use crate::wire::ids::{ChannelId, Epoch, LeaseToken};
use crate::wire::lockstep::{
    LockstepOp, LockstepPlan, LockstepPlay, LockstepReply, LockstepRequest, LockstepReset,
    LockstepResponse, LockstepResult, LockstepStep, LockstepTicks, PartValues, PlayEnd, PlayStop,
    TickLanes, TickParts, TickRender,
};
use crate::wire::timing::EndpointTiming;

pub(super) fn endpoint_timing_to_pb(t: &EndpointTiming) -> pb::EndpointTiming {
    pb::EndpointTiming {
        total_ns: t.total_ns,
        decode_ns: t.decode_ns,
        user_ns: t.user_ns,
        encode_ns: t.encode_ns,
        queue_ns: t.queue_ns,
        in_flight: t.in_flight,
        adapter_ns: t.adapter_ns,
        held_episodes: t.held_episodes,
        held_state_bytes: t.held_state_bytes,
        lane_skew_ns: t.lane_skew_ns,
        preprocess_ns: t.preprocess_ns,
        lock_wait_ns: t.lock_wait_ns,
        forward_ns: t.forward_ns,
        rows: t.rows,
    }
}

pub(super) fn endpoint_timing_from_pb(t: pb::EndpointTiming) -> EndpointTiming {
    EndpointTiming {
        total_ns: t.total_ns,
        decode_ns: t.decode_ns,
        user_ns: t.user_ns,
        encode_ns: t.encode_ns,
        queue_ns: t.queue_ns,
        in_flight: t.in_flight,
        adapter_ns: t.adapter_ns,
        held_episodes: t.held_episodes,
        held_state_bytes: t.held_state_bytes,
        lane_skew_ns: t.lane_skew_ns,
        preprocess_ns: t.preprocess_ns,
        lock_wait_ns: t.lock_wait_ns,
        forward_ns: t.forward_ns,
        rows: t.rows,
    }
}

fn values_to_pb(values: &[PartValues]) -> Vec<pb::PartValues> {
    values
        .iter()
        .map(|v| pb::PartValues {
            channel: v.channel.0,
            payload: v.payload.clone(),
        })
        .collect()
}

fn values_from_pb(values: Vec<pb::PartValues>) -> Vec<PartValues> {
    values
        .into_iter()
        .map(|v| PartValues {
            channel: ChannelId(v.channel),
            payload: v.payload,
        })
        .collect()
}

/// Encodes a lockstep step.
pub fn encode_lockstep_step(step: &LockstepStep) -> Vec<u8> {
    pb::LockstepStep {
        epoch: step.epoch.0,
        step: step.step,
        lease_token: step.lease_token.0,
        lanes: step.lanes.clone(),
        commands: values_to_pb(&step.commands),
    }
    .encode_to_vec()
}

/// Decodes a lockstep step. The slabs slice `buf` (no copy).
pub fn decode_lockstep_step(buf: Bytes) -> Result<LockstepStep, WireError> {
    let s = pb::LockstepStep::decode(buf)?;
    Ok(LockstepStep {
        epoch: Epoch(s.epoch),
        step: s.step,
        lease_token: LeaseToken(s.lease_token),
        lanes: s.lanes,
        commands: values_from_pb(s.commands),
    })
}

/// Encodes a lockstep reply.
pub fn encode_lockstep_reply(reply: &LockstepReply) -> Vec<u8> {
    lockstep_reply_to_pb(reply).encode_to_vec()
}

fn lockstep_reply_to_pb(reply: &LockstepReply) -> pb::LockstepReply {
    pb::LockstepReply {
        epoch: reply.epoch.0,
        step: reply.step,
        observations: values_to_pb(&reply.observations),
        reward: reply.reward.clone(),
        terminated: reply.terminated.clone(),
        truncated: reply.truncated.clone(),
        episode_ids: reply.episode_ids.clone(),
        info_json: reply.info_json.clone(),
        timing: reply.timing.as_ref().map(endpoint_timing_to_pb),
    }
}

/// Decodes a lockstep reply. The slabs slice `buf` (no copy).
pub fn decode_lockstep_reply(buf: Bytes) -> Result<LockstepReply, WireError> {
    Ok(lockstep_reply_from_pb(pb::LockstepReply::decode(buf)?))
}

fn lockstep_reply_from_pb(r: pb::LockstepReply) -> LockstepReply {
    LockstepReply {
        epoch: Epoch(r.epoch),
        step: r.step,
        observations: values_from_pb(r.observations),
        reward: r.reward,
        terminated: r.terminated,
        truncated: r.truncated,
        episode_ids: r.episode_ids,
        info_json: r.info_json,
        timing: r.timing.map(endpoint_timing_from_pb),
    }
}

/// Encodes a lockstep request.
pub fn encode_lockstep_request(request: &LockstepRequest) -> Vec<u8> {
    lockstep_request_to_pb(request).encode_to_vec()
}

pub(super) fn lockstep_request_to_pb(request: &LockstepRequest) -> pb::LockstepRequest {
    use pb::lockstep_request::Op;
    let op = match &request.op {
        LockstepOp::Step(step) => Op::Step(pb::LockstepStep {
            epoch: step.epoch.0,
            step: step.step,
            lease_token: step.lease_token.0,
            lanes: step.lanes.clone(),
            commands: values_to_pb(&step.commands),
        }),
        LockstepOp::Reset(reset) => Op::Reset(pb::LockstepReset {
            epoch: reset.epoch.0,
            lanes: reset.lanes.clone(),
            seeds: reset.seeds.clone(),
            options_json: reset.options_json.clone(),
            episode_ids: reset.episode_ids.clone(),
            lease_token: reset.lease_token.0,
        }),
        LockstepOp::Render(lane) => Op::Render(*lane),
        LockstepOp::Probe => Op::Probe(pb::LockstepProbe {}),
        LockstepOp::Play(play) => Op::Play(Box::new(play_to_pb(play))),
        LockstepOp::Plan(plan) => Op::Plan(pb::LockstepPlan {
            lanes: plan.lanes.clone(),
            count: plan.count,
            commands: values_to_pb(&plan.commands),
        }),
    };
    pb::LockstepRequest {
        request_id: request.request_id,
        op: Some(op),
    }
}

/// Decodes a lockstep request. A step's slabs slice `buf` (no copy).
pub fn decode_lockstep_request(buf: Bytes) -> Result<LockstepRequest, WireError> {
    lockstep_request_from_pb(pb::LockstepRequest::decode(buf)?)
}

pub(super) fn lockstep_request_from_pb(
    r: pb::LockstepRequest,
) -> Result<LockstepRequest, WireError> {
    use pb::lockstep_request::Op;
    let op = match r.op {
        Some(Op::Step(s)) => LockstepOp::Step(LockstepStep {
            epoch: Epoch(s.epoch),
            step: s.step,
            lease_token: LeaseToken(s.lease_token),
            lanes: s.lanes,
            commands: values_from_pb(s.commands),
        }),
        Some(Op::Reset(r)) => {
            if !r.seeds.is_empty() && !r.lanes.is_empty() && r.seeds.len() != r.lanes.len() {
                return Err(WireError::malformed(
                    "lockstep reset",
                    format!("{} seeds for {} lanes", r.seeds.len(), r.lanes.len()),
                ));
            }
            LockstepOp::Reset(LockstepReset {
                epoch: Epoch(r.epoch),
                lanes: r.lanes,
                seeds: r.seeds,
                options_json: r.options_json,
                episode_ids: r.episode_ids,
                lease_token: LeaseToken(r.lease_token),
            })
        }
        Some(Op::Render(lane)) => LockstepOp::Render(lane),
        Some(Op::Probe(_)) => LockstepOp::Probe,
        Some(Op::Play(play)) => LockstepOp::Play(Box::new(play_from_pb(*play)?)),
        Some(Op::Plan(plan)) => LockstepOp::Plan(LockstepPlan {
            lanes: plan.lanes,
            count: plan.count,
            commands: values_from_pb(plan.commands),
        }),
        Some(Op::Describe(_)) => {
            return Err(WireError::malformed(
                "lockstep request",
                "a describe is a pair request",
            ));
        }
        None => return Err(WireError::malformed("lockstep request", "no operation")),
    };
    Ok(LockstepRequest {
        request_id: r.request_id,
        op,
    })
}

/// Encodes a lockstep response.
pub fn encode_lockstep_response(response: &LockstepResponse) -> Vec<u8> {
    lockstep_response_to_pb(response).encode_to_vec()
}

/// Appends an encoded lockstep response to `out`, the same bytes as
/// [`encode_lockstep_response`]: a large slab or frame is shared with the response, not
/// copied.
pub fn encode_lockstep_response_into(response: &LockstepResponse, out: &mut Segments) {
    lockstep_response_to_pb(response).encode_raw(out);
}

pub(super) fn lockstep_response_to_pb(response: &LockstepResponse) -> pb::LockstepResponse {
    use pb::lockstep_response::Result as R;
    let result = match &response.result {
        LockstepResult::Obs(reply) => R::Obs(lockstep_reply_to_pb(reply)),
        LockstepResult::Frame(frame) => R::Frame(frame.clone()),
        LockstepResult::Probe => R::Probe(pb::LockstepProbe {}),
        LockstepResult::Failure(failure) => R::Failure(failure.clone()),
        LockstepResult::Ticks(ticks) => R::Ticks(ticks_to_pb(ticks)),
    };
    pb::LockstepResponse {
        request_id: response.request_id,
        result: Some(result),
    }
}

/// Decodes a lockstep response. Slabs and frames slice a `buf` that is [`Bytes`] (no copy),
/// and are copied once out of any other buffer.
pub fn decode_lockstep_response(buf: impl Buf) -> Result<LockstepResponse, WireError> {
    lockstep_response_from_pb(pb::LockstepResponse::decode(buf)?)
}

pub(super) fn lockstep_response_from_pb(
    r: pb::LockstepResponse,
) -> Result<LockstepResponse, WireError> {
    use pb::lockstep_response::Result as R;
    let result = match r.result {
        Some(R::Obs(reply)) => LockstepResult::Obs(Box::new(lockstep_reply_from_pb(reply))),
        Some(R::Frame(frame)) => LockstepResult::Frame(frame),
        Some(R::Probe(_)) => LockstepResult::Probe,
        Some(R::Failure(failure)) => LockstepResult::Failure(failure),
        Some(R::Ticks(ticks)) => LockstepResult::Ticks(Box::new(ticks_from_pb(ticks)?)),
        Some(R::Description(_)) => {
            return Err(WireError::malformed(
                "lockstep response",
                "a description answers a pair request",
            ));
        }
        None => return Err(WireError::malformed("lockstep response", "no result")),
    };
    Ok(LockstepResponse {
        request_id: r.request_id,
        result,
    })
}

/// The most ticks one play may carry: the schedule's longest cadence.
pub const MAX_PLAY_TICKS: u32 = crate::chunk_schedule::MAX_REPLAN_EVERY;

fn play_to_pb(play: &LockstepPlay) -> pb::LockstepPlay {
    pb::LockstepPlay {
        lanes: play.lanes.clone(),
        start: play.start,
        count: play.count,
        commands: values_to_pb(&play.commands),
        observe_every: play.observe_every,
        observe_at: play.observe_at.clone(),
        renders: play
            .renders
            .iter()
            .map(|r| pb::TickLanes {
                tick: r.tick,
                lanes: r.lanes.clone(),
            })
            .collect(),
        max_hold_us: play.max_hold_us,
        max_reply_bytes: play.max_reply_bytes,
        observe_stop: play.observe_stop,
    }
}

fn ascending_offsets(
    offsets: impl Iterator<Item = u32>,
    count: u32,
    what: &str,
) -> Result<(), WireError> {
    let offsets: Vec<u32> = offsets.collect();
    if offsets.windows(2).any(|w| w[0] >= w[1]) || offsets.last().is_some_and(|&o| o >= count) {
        return Err(WireError::malformed(
            "lockstep play",
            format!("{what} must be ascending offsets below the count {count}"),
        ));
    }
    Ok(())
}

fn play_from_pb(play: pb::LockstepPlay) -> Result<LockstepPlay, WireError> {
    if play.count == 0 || play.count > MAX_PLAY_TICKS {
        return Err(WireError::malformed(
            "lockstep play",
            format!("{} ticks, outside 1 to {MAX_PLAY_TICKS}", play.count),
        ));
    }
    ascending_offsets(play.observe_at.iter().copied(), play.count, "observe_at")?;
    ascending_offsets(play.renders.iter().map(|r| r.tick), play.count, "renders")?;
    if play.renders.iter().any(|r| r.lanes.is_empty()) {
        return Err(WireError::malformed(
            "lockstep play",
            "a render tick names no lane",
        ));
    }
    Ok(LockstepPlay {
        lanes: play.lanes,
        start: play.start,
        count: play.count,
        commands: values_from_pb(play.commands),
        observe_every: play.observe_every,
        observe_at: play.observe_at,
        renders: play
            .renders
            .into_iter()
            .map(|r| TickLanes {
                tick: r.tick,
                lanes: r.lanes,
            })
            .collect(),
        max_hold_us: play.max_hold_us,
        max_reply_bytes: play.max_reply_bytes,
        observe_stop: play.observe_stop,
    })
}

fn stop_to_pb(stop: PlayStop) -> pb::PlayStop {
    match stop {
        PlayStop::Unspecified => pb::PlayStop::Unspecified,
        PlayStop::Count => pb::PlayStop::Count,
        PlayStop::EpisodeEnd => pb::PlayStop::EpisodeEnd,
        PlayStop::NotContinuous => pb::PlayStop::NotContinuous,
    }
}

fn stop_from_pb(stop: i32) -> PlayStop {
    match pb::PlayStop::try_from(stop) {
        Ok(pb::PlayStop::Count) => PlayStop::Count,
        Ok(pb::PlayStop::EpisodeEnd) => PlayStop::EpisodeEnd,
        Ok(pb::PlayStop::NotContinuous) => PlayStop::NotContinuous,
        Ok(pb::PlayStop::Unspecified) | Err(_) => PlayStop::Unspecified,
    }
}

fn ticks_to_pb(ticks: &LockstepTicks) -> pb::LockstepTicks {
    pb::LockstepTicks {
        first: ticks.first,
        count: ticks.count,
        reward: ticks.reward.clone(),
        terminated: ticks.terminated.clone(),
        truncated: ticks.truncated.clone(),
        info_json: ticks.info_json.clone(),
        timing: ticks.timing.iter().map(endpoint_timing_to_pb).collect(),
        observations: ticks
            .observations
            .iter()
            .map(|t| pb::TickParts {
                tick: t.tick,
                parts: values_to_pb(&t.parts),
            })
            .collect(),
        renders: ticks
            .renders
            .iter()
            .map(|r| pb::TickRender {
                tick: r.tick,
                lane: r.lane,
                png: r.png.clone(),
            })
            .collect(),
        end: ticks.end.map(|end| pb::PlayEnd {
            played: end.played,
            stop: stop_to_pb(end.stop) as i32,
        }),
    }
}

fn ticks_from_pb(ticks: pb::LockstepTicks) -> Result<LockstepTicks, WireError> {
    let per_tick = |what: &str, len: usize| {
        if len == ticks.count as usize {
            Ok(())
        } else {
            Err(WireError::malformed(
                "lockstep ticks",
                format!("{len} {what} for {} ticks", ticks.count),
            ))
        }
    };
    per_tick("infos", ticks.info_json.len())?;
    per_tick("timings", ticks.timing.len())?;
    let within = |tick: u32| tick >= ticks.first && tick - ticks.first < ticks.count;
    if !ticks.observations.iter().all(|t| within(t.tick))
        || !ticks.renders.iter().all(|r| within(r.tick))
    {
        return Err(WireError::malformed(
            "lockstep ticks",
            "an observation or render outside the ticks it rides with",
        ));
    }
    Ok(LockstepTicks {
        first: ticks.first,
        count: ticks.count,
        reward: ticks.reward,
        terminated: ticks.terminated,
        truncated: ticks.truncated,
        info_json: ticks.info_json,
        timing: ticks
            .timing
            .into_iter()
            .map(endpoint_timing_from_pb)
            .collect(),
        observations: ticks
            .observations
            .into_iter()
            .map(|t| TickParts {
                tick: t.tick,
                parts: values_from_pb(t.parts),
            })
            .collect(),
        renders: ticks
            .renders
            .into_iter()
            .map(|r| TickRender {
                tick: r.tick,
                lane: r.lane,
                png: r.png,
            })
            .collect(),
        end: ticks.end.map(|end| PlayEnd {
            played: end.played,
            stop: stop_from_pb(end.stop),
        }),
    })
}
