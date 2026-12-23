//! The model side of the loop: the one predict that carries every waiting group,
//! the predict in flight, and applying the frames it returns.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::stream::FuturesUnordered;
use rlmesh_protocol::chunk_schedule::{ChunkSchedule, LaneChunks};
use tokio::time::Instant;

use super::model_calls::predict_grouped;
use super::telemetry::{
    SRC_PREDICT, SRC_WAIT, leaf_bytes, lock_agg, observation_bytes, record_chunk_delays, record_op,
    record_transform,
};
use super::{
    EnvPhase, Group, LaneAction, PeerReport, PredictFuture, PredictOutcome, PredictState,
    RuntimeDriver, RuntimeEnv, RuntimeError,
};
use crate::model::handler::ModelHandler;
use crate::run::runtime::state::RouteState;
use crate::run::runtime::telemetry::Aggregator;

impl<E, M> RuntimeDriver<E, M>
where
    E: RuntimeEnv + Clone + 'static,
    M: ModelHandler,
{
    /// Sends the waiting groups to the model when it is free, or returns until when they wait for
    /// others.
    pub(super) fn dispatch_predict<'m>(
        &mut self,
        groups: &mut [Group<E>],
        state: &mut RouteState,
        predicts: &mut FuturesUnordered<PredictFuture<'m>>,
        telemetry: &Mutex<Aggregator>,
    ) -> Option<Instant>
    where
        M: 'm,
    {
        let waiting: Vec<usize> = groups
            .iter()
            .enumerate()
            .filter(|(_, group)| matches!(group.predict, PredictState::Wanted(_)))
            .map(|(gid, _)| gid)
            .collect();
        if let Some((began, sharing)) = &mut self.sharing {
            let now = began.elapsed().as_secs_f64();
            waiting.iter().for_each(|&gid| sharing.returns(gid, now));
            if predicts.is_empty() && !waiting.is_empty() {
                let stepping: Vec<usize> = groups
                    .iter()
                    .enumerate()
                    .filter(|(_, group)| {
                        group.phase == EnvPhase::Stepping
                            && matches!(group.predict, PredictState::None)
                    })
                    .map(|(gid, _)| gid)
                    .collect();
                let since = sharing.held_since();
                if let Some(until) = sharing.wait(now, &waiting, &stepping) {
                    return Some(*began + Duration::from_secs_f64(until));
                }
                if let Some(since) = since {
                    let waited = Duration::from_secs_f64((now - since).max(0.0));
                    record_transform(&mut lock_agg(telemetry), SRC_WAIT, waited);
                }
            }
        }
        if predicts.is_empty() && !waiting.is_empty() {
            predicts.push(self.predict_for(groups, state, waiting));
        }
        None
    }

    fn predict_for<'m>(
        &mut self,
        groups: &mut [Group<E>],
        state: &mut RouteState,
        waiting: Vec<usize>,
    ) -> PredictFuture<'m>
    where
        M: 'm,
    {
        let mut requests = Vec::with_capacity(waiting.len());
        let mut metas = Vec::with_capacity(waiting.len());
        let mut step = 0;
        for gid in waiting {
            let PredictState::Wanted(msg) =
                std::mem::replace(&mut groups[gid].predict, PredictState::InFlight)
            else {
                unreachable!("only waiting groups predict")
            };
            step = step.max(state.snapshot_at(&groups[gid].positions).step);
            if groups[gid].per_lane.is_empty() {
                state.mark_predicted(&groups[gid].positions);
            } else {
                let positions: Vec<usize> = groups[gid]
                    .predict_lanes
                    .iter()
                    .map(|&lane| groups[gid].positions[lane])
                    .collect();
                state.mark_predicted(&positions);
            }
            groups[gid].predict_step = msg.step;
            metas.push((gid, observation_bytes(&msg)));
            requests.push(msg);
        }
        let timeout = self.spec.limits.model_predict_timeout;
        let timeout_error = RuntimeError::operation_timeout(
            state.env_id(),
            state.model_component_id(),
            "model.predict",
            step,
            timeout,
        );
        let model = Arc::clone(&self.model);
        let stages = Arc::clone(&self.stages);
        let contract = Arc::clone(&self.contract);
        Box::pin(async move {
            let started = Instant::now();
            let predicted = predict_grouped(&model, &stages, &contract, requests);
            let result = match tokio::time::timeout(timeout, predicted).await {
                Ok(results) => Ok(results),
                Err(_) => Err(timeout_error),
            };
            PredictOutcome {
                requests: metas,
                rpc: started.elapsed(),
                result,
            }
        })
    }

    pub(super) fn on_predict_outcome(
        &mut self,
        outcome: PredictOutcome,
        groups: &mut [Group<E>],
        state: &RouteState,
        telemetry: &Arc<Mutex<Aggregator>>,
    ) -> Result<(), RuntimeError> {
        let results = outcome.result?;
        if results.len() != outcome.requests.len() {
            return Err(RuntimeError::Protocol(format!(
                "model endpoint {} answered {} of {} grouped predicts",
                state.model_component_id(),
                results.len(),
                outcome.requests.len()
            )));
        }
        let group_count = outcome.requests.len() as u64;
        let rpc = outcome.rpc;
        if let Some((_, sharing)) = &mut self.sharing {
            sharing.predicted(outcome.requests.len(), rpc.as_secs_f64());
        }
        let mut recorded = false;
        for ((gid, request_bytes), result) in outcome.requests.into_iter().zip(results) {
            let prediction = result?;
            if !recorded {
                recorded = true;
                record_op(
                    telemetry,
                    SRC_PREDICT,
                    outcome.rpc,
                    PeerReport {
                        endpoint_total_ns: prediction.endpoint_total_ns,
                        phases: prediction.phases,
                        group_size: prediction
                            .group_size
                            .or((group_count > 1).then_some(group_count)),
                    },
                    request_bytes,
                    prediction
                        .frames
                        .iter()
                        .map(|frame| leaf_bytes(frame))
                        .sum(),
                );
            }
            if prediction.frames.is_empty() {
                return Err(RuntimeError::Protocol(format!(
                    "model endpoint {} returned a predict response with no actions",
                    state.model_component_id()
                )));
            }
            self.pending_evictions.extend(
                self.held_evictions
                    .extract_if(.., |(held, _)| *held == gid)
                    .map(|(_, id)| id),
            );
            let group = &mut groups[gid];
            group.pending_predict += rpc;
            if !matches!(group.predict, PredictState::InFlight) {
                continue;
            }
            group.predict = PredictState::None;
            if let Some((began, sharing)) = &mut self.sharing {
                sharing.leaves(gid, began.elapsed().as_secs_f64());
            }
            let mut frames = prediction.frames;
            let returned = frames.len() as u64;
            let in_phase = self.in_phase(group);
            let schedule = self.schedule;
            let first_action = |chunks: &LaneChunks| {
                let delay = chunks.in_flight().map_or(0, |plan| plan.delay());
                ChunkSchedule::first_action(delay, returned)
            };
            let playable = |head: u64| {
                let left = returned - head;
                let cadence = u64::from(schedule.replan_every());
                match self.scheduled && !in_phase {
                    true => schedule.playable(left.min(cadence)),
                    false => left,
                }
            };
            let mut delays = Vec::new();
            if group.per_lane.is_empty() {
                let Some(head) = first_action(&group.chunks) else {
                    group.chunks.receive_spent(returned);
                    continue;
                };
                let executed = playable(head);
                let latency = u64::from(self.schedule.latency());
                let first = group.chunks.in_flight().is_some_and(|plan| plan.start == 0);
                if first && self.deliver_history && latency > 0 && executed <= latency {
                    return Err(short_first_chunk(state, executed, latency));
                }
                if let Some(plan) = group.chunks.receive(executed) {
                    delays.push(plan.delay());
                    if head + executed < returned {
                        group.cut_start = group
                            .predict_step
                            .map(|step| step + (plan.delay() + executed) as i64);
                    }
                    group
                        .replay
                        .extend(frames.drain(head as usize..(head + executed) as usize));
                }
            } else {
                let lanes = std::mem::take(&mut group.predict_lanes);
                let observed = group.predict_step;
                let latency = u64::from(self.schedule.latency());
                let mut short = None;
                let mut live: Vec<(usize, usize, std::ops::Range<usize>)> = Vec::new();
                for (row, &lane) in lanes.iter().enumerate() {
                    let state = &mut group.per_lane[lane];
                    let Some(head) = first_action(&state.chunks) else {
                        state.chunks.receive_spent(returned);
                        continue;
                    };
                    let executed = playable(head);
                    let first = state.chunks.in_flight().is_some_and(|plan| plan.start == 0);
                    let length = match state.chunks.in_flight() {
                        Some(plan) if in_phase => {
                            let end = self.schedule.lane_chunk_end(
                                state.reset_tick,
                                plan.start,
                                self.deliver_history,
                                executed,
                            );
                            end - (state.reset_tick + plan.start)
                        }
                        _ => executed,
                    }
                    .min(executed);
                    if first && self.deliver_history && latency > 0 && length <= latency {
                        short = Some(length);
                    }
                    let Some(plan) = state.chunks.receive(length) else {
                        continue;
                    };
                    delays.push(plan.delay());
                    if length < executed || (latency > 0 && head + length < returned) {
                        state.cut_start =
                            observed.map(|step| step + (plan.delay() + length) as i64);
                    }
                    live.push((row, lane, head as usize..(head + length) as usize));
                }
                if let Some(length) = short {
                    return Err(short_first_chunk(state, length, latency));
                }
                let frames: Vec<Arc<Vec<bytes::Bytes>>> =
                    frames.into_iter().map(Arc::new).collect();
                for (row, lane, played) in live {
                    for frame in &frames[played] {
                        group.per_lane[lane].replay.push_back(LaneAction {
                            frame: Arc::clone(frame),
                            rows: lanes.len(),
                            row,
                        });
                    }
                }
            }
            if self.schedule.latency() > 0 {
                record_chunk_delays(telemetry, &delays);
            }
        }
        Ok(())
    }
}

/// A history model's first chunk no longer than the latency: its next chunk would read the
/// reset observation again.
fn short_first_chunk(state: &RouteState, length: u64, latency: u64) -> RuntimeError {
    RuntimeError::Protocol(format!(
        "model endpoint {} returned {length} actions for an episode's first chunk at a latency \
         of {latency} ticks: a model that reads observation history needs more than {latency}, \
         or its next chunk would read the reset observation again",
        state.model_component_id()
    ))
}
