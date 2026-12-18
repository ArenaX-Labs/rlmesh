//! The model side of the loop: planning which waiting groups predict next,
//! the predict in flight, and applying the frames it returns.

use std::sync::{Arc, Mutex};

use futures::stream::FuturesUnordered;
use tokio::time::Instant;

use super::model_calls::predict_grouped;
use super::telemetry::{
    SRC_PREDICT, leaf_bytes, observation_bytes, record_chunk_delays, record_op,
};
use super::{
    Group, LaneAction, PeerReport, PredictFuture, PredictOutcome, PredictState, RuntimeDriver,
    RuntimeEnv, RuntimeError,
};
use crate::model::handler::ModelHandler;
use crate::run::runtime::state::RouteState;
use crate::run::runtime::telemetry::Aggregator;

impl<E, M> RuntimeDriver<E, M>
where
    E: RuntimeEnv + Clone + 'static,
    M: ModelHandler,
{
    pub(super) fn dispatch_predict<'m>(
        &mut self,
        groups: &mut [Group<E>],
        state: &mut RouteState,
        predicts: &mut FuturesUnordered<PredictFuture<'m>>,
        force: bool,
    ) where
        M: 'm,
    {
        if !predicts.is_empty() {
            return;
        }
        let waiting: Vec<usize> = groups
            .iter()
            .enumerate()
            .filter(|(_, group)| matches!(group.predict, PredictState::Wanted(_)))
            .map(|(gid, _)| gid)
            .collect();
        if waiting.is_empty() {
            return;
        }
        let busy = groups.iter().filter(|group| group.busy()).count();
        let mut chosen = self.scheduler.plan(&waiting, busy);
        chosen.retain(|gid| waiting.contains(gid));
        if chosen.is_empty() {
            if !force {
                return;
            }
            chosen = waiting;
        }
        predicts.push(self.predict_for(groups, state, chosen));
    }

    fn predict_for<'m>(
        &mut self,
        groups: &mut [Group<E>],
        state: &mut RouteState,
        chosen: Vec<usize>,
    ) -> PredictFuture<'m>
    where
        M: 'm,
    {
        let mut requests = Vec::with_capacity(chosen.len());
        let mut metas = Vec::with_capacity(chosen.len());
        let mut step = 0;
        for gid in chosen {
            let PredictState::Wanted(msg) =
                std::mem::replace(&mut groups[gid].predict, PredictState::InFlight)
            else {
                unreachable!("only waiting groups are planned")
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
            let mut frames = prediction.frames;
            let returned = frames.len();
            let in_phase = self.in_phase(group);
            if self.scheduled && !in_phase {
                frames.truncate(self.schedule.replan_every() as usize);
            }
            let executed = frames.len() as u64;
            let mut delays = Vec::new();
            if group.per_lane.is_empty() {
                let latency = u64::from(self.schedule.latency());
                let first = group.chunks.in_flight().is_some_and(|plan| plan.start == 0);
                if first && self.deliver_history && latency > 0 && executed <= latency {
                    return Err(short_first_chunk(state, executed, latency));
                }
                if let Some(plan) = group.chunks.receive(executed) {
                    delays.push(plan.delay());
                    if frames.len() < returned {
                        group.cut_start = group
                            .predict_step
                            .map(|step| step + (plan.delay() + executed) as i64);
                    }
                    group.replay.extend(frames);
                }
            } else {
                let lanes = std::mem::take(&mut group.predict_lanes);
                let observed = group.predict_step;
                let latency = u64::from(self.schedule.latency());
                let mut short = None;
                let live: Vec<(usize, usize, usize)> = lanes
                    .iter()
                    .enumerate()
                    .filter_map(|(row, &lane)| {
                        let state = &mut group.per_lane[lane];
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
                        let plan = state.chunks.receive(length)?;
                        delays.push(plan.delay());
                        if length < executed {
                            state.cut_start =
                                observed.map(|step| step + (plan.delay() + length) as i64);
                        }
                        Some((row, lane, length as usize))
                    })
                    .collect();
                if let Some(length) = short {
                    return Err(short_first_chunk(state, length, latency));
                }
                let frames: Vec<Arc<Vec<bytes::Bytes>>> =
                    frames.into_iter().map(Arc::new).collect();
                for &(row, lane, length) in &live {
                    for frame in frames.iter().take(length) {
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
