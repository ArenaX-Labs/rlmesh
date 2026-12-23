//! The env side of the loop: putting resets and steps in flight and applying
//! what they return.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use tokio::task::JoinSet;
use tokio::time::Instant;

use super::lifecycle::{CompletedEpisode, episode_ids_with_roll, mint_episode_ids};
use super::model_calls::{merge_options, model_reset_options};
use super::observe::transform_failed;
use super::play::Dispatched;
use super::telemetry::{
    AuxCalls, SRC_RESET, SRC_ROUND, SRC_STEP, SRC_TRANSFORM_ACTION, leaf_bytes, lock_agg,
    record_op, record_transform,
};
use super::{
    DeferredReset, EnvOutcome, EnvPhase, EnvResetRequest, Group, LaneAction, PeerReport,
    PredictState, RuntimeDriver, RuntimeEnv, RuntimeEnvStep, RuntimeError,
};
use crate::model::handler::ModelHandler;
use crate::model::types::EpisodeInfo;
use crate::run::runtime::hooks::{ActionReceivedEvent, LogEvent, LogLevel, StepCompletedEvent};
use crate::run::runtime::state::{RequestPhase, RouteState};
use crate::run::runtime::telemetry::{Aggregator, Sample, metrics};

impl<E, M> RuntimeDriver<E, M>
where
    E: RuntimeEnv + Clone + 'static,
    M: ModelHandler,
{
    pub(super) fn begin_reset(
        &mut self,
        gid: usize,
        groups: &mut [Group<E>],
        state: &mut RouteState,
        env_ops: &mut JoinSet<EnvOutcome<E>>,
        initial: bool,
    ) {
        let width = groups[gid].width();
        let slots = if groups[gid].lane_group {
            state.claim_slots(width, true).unwrap_or_default()
        } else {
            state.claim_slots_upto(width)
        };
        if slots.is_empty() {
            Self::go_idle(&mut groups[gid]);
            return;
        }
        if self.env_gone {
            Self::cut_short(&mut groups[gid]);
            return;
        }
        let seeds = self.seeds_for(&groups[gid], &slots);
        let episode_ids = mint_episode_ids(width);
        for surplus in &episode_ids[slots.len()..] {
            state.mark_surplus(surplus);
        }
        state.note_episode_seeds(&episode_ids, &seeds);
        let starts: Vec<EpisodeInfo> = match self.reset_options {
            Some(_) => episode_ids
                .iter()
                .enumerate()
                .map(|(lane, episode_id)| EpisodeInfo {
                    episode_id: episode_id.clone(),
                    seed: seeds.get(lane).copied(),
                    env_id: state.env_id().to_string(),
                })
                .collect(),
            None => Vec::new(),
        };
        let trials = self.planned_trial_indices(state, width);
        state.note_episode_trials(&episode_ids, &trials);
        if let Some((_, sharing)) = &mut self.sharing {
            sharing.resets(gid);
        }
        let group = &mut groups[gid];
        group.pending_start = Some((episode_ids.clone(), slots));
        group.replay.clear();
        group.history.clear();
        group.pending_roll.clear();
        group.predict_lanes.clear();
        group.chunks.restart();
        group.cut_start = None;
        group.since_reset = 0;
        Self::drop_play(group);
        for lane in &mut group.per_lane {
            lane.replay.clear();
            lane.history.clear();
            lane.cut_start = None;
            lane.chunks.restart();
        }
        let request = EnvResetRequest {
            seeds,
            options: self.trial_options(&trials),
            env_indices: if group.whole {
                Vec::new()
            } else {
                group.lanes.clone()
            },
        };
        let request_bytes = (request.seeds.len() * 8) as u64;
        let timeout = self.spec.limits.env_reset_timeout;
        let timeout_error = RuntimeError::operation_timeout(
            state.env_id(),
            state.env_component_id(),
            "env.reset",
            0,
            timeout,
        );
        let reset = DeferredReset {
            request,
            starts,
            trials,
            initial,
            request_bytes,
            timeout,
            timeout_error,
        };
        group.phase = EnvPhase::Resetting;
        if group.env.is_none() {
            // The play still holds the env: the reset goes out once the play has stopped.
            group.deferred_reset = Some(reset);
            return;
        }
        self.spawn_reset(gid, groups, env_ops, reset);
    }

    pub(super) fn spawn_reset(
        &self,
        gid: usize,
        groups: &mut [Group<E>],
        env_ops: &mut JoinSet<EnvOutcome<E>>,
        reset: DeferredReset,
    ) {
        let DeferredReset {
            mut request,
            starts,
            trials,
            initial,
            request_bytes,
            timeout,
            timeout_error,
        } = reset;
        let reset_options = self.reset_options.clone();
        let mut env = groups[gid]
            .env
            .take()
            .expect("group env handle present while ready");
        env_ops.spawn(async move {
            let started = Instant::now();
            let result = match model_reset_options(reset_options, &starts, &trials).await {
                Ok(options) => {
                    request.options = merge_options(options, request.options.take());
                    match tokio::time::timeout(timeout, env.reset(request)).await {
                        Ok(result) => result,
                        Err(_) => Err(timeout_error),
                    }
                }
                Err(err) => Err(err),
            };
            EnvOutcome::Reset {
                group: gid,
                env,
                initial,
                request_bytes,
                rpc: started.elapsed(),
                result,
            }
        });
    }

    #[allow(clippy::needless_range_loop)]
    pub(super) async fn dispatch_steps(
        &mut self,
        groups: &mut [Group<E>],
        state: &mut RouteState,
        env_ops: &mut JoinSet<EnvOutcome<E>>,
        telemetry: &Arc<Mutex<Aggregator>>,
    ) -> Result<(), RuntimeError> {
        for gid in 0..groups.len() {
            if groups[gid].phase != EnvPhase::Ready || Self::awaits_play(&groups[gid]) {
                continue;
            }
            if let Some(ended) = self.hook_flow(state, &groups[gid], &[]) {
                self.end_by_hooks(gid, groups, state, env_ops, ended).await;
                continue;
            }
            let model_action = if groups[gid].per_lane.is_empty() {
                self.plan_group(&mut groups[gid], telemetry)?;
                let Some(model_action) = groups[gid].replay.pop_front() else {
                    continue;
                };
                model_action
            } else {
                if self.plan_lanes(&mut groups[gid], telemetry)? {
                    continue;
                }
                let Some(model_action) = self.lane_action(&mut groups[gid])? else {
                    continue;
                };
                model_action
            };

            let group = &mut groups[gid];
            let snapshot = state.snapshot_at(&group.positions);
            let context = state.group_context(&group.positions, group.lane_group);
            let action_step = snapshot.step + 1;
            let mut action_event = ActionReceivedEvent {
                session_id: state.session_id().to_string(),
                route: context,
                episode_id: snapshot.episode_id.clone(),
                episode_record_id: snapshot.episode_record_id.clone(),
                episode_ids: snapshot.episode_ids.clone(),
                episode_record_ids: snapshot.episode_record_ids.clone(),
                step: action_step,
                env_index: snapshot.env_index,
                action_space: Arc::clone(&self.action_space),
                action: Some(model_action),
                raw_action: None,
            };
            let (transformed, took) = match Self::take_ahead(group) {
                Some(ahead) => ahead?,
                None => {
                    let started = Instant::now();
                    let transformed = self
                        .hooks
                        .transform_action(&action_event)
                        .await
                        .map_err(|err| transform_failed("transform_action", err))?;
                    (transformed, started.elapsed())
                }
            };
            if let Some(action) = transformed {
                record_transform(&mut lock_agg(telemetry), SRC_TRANSFORM_ACTION, took);
                action_event.raw_action = action_event.action.replace(action);
            }
            if let Some(ended) = self.hook_flow(state, &groups[gid], &[]) {
                self.end_by_hooks(gid, groups, state, env_ops, ended).await;
                continue;
            }
            let action = action_event.action.clone().unwrap_or_default();
            let event = action_event.clone();
            fan_out_event!(self, action_received, action_event);
            let dispatched = Dispatched {
                request_bytes: leaf_bytes(&action),
                action,
                step: action_step,
            };
            self.send_tick(gid, groups, state, env_ops, &event, dispatched)
                .await?;
        }
        Ok(())
    }

    fn lane_action(&self, group: &mut Group<E>) -> Result<Option<Vec<Bytes>>, RuntimeError> {
        let in_phase = self.in_phase(group);
        let rolling: Vec<bool> = group
            .lanes
            .iter()
            .zip(&group.per_lane)
            .map(|(lane, state)| {
                in_phase
                    && group.pending_roll.contains(lane)
                    && state.replay.is_empty()
                    && state.last.is_some()
            })
            .collect();
        if group
            .per_lane
            .iter()
            .zip(&rolling)
            .any(|(lane, &rolling)| lane.replay.is_empty() && !rolling)
        {
            return Ok(None);
        }
        let next: Vec<LaneAction> = group
            .per_lane
            .iter_mut()
            .zip(&rolling)
            .map(|(lane, &rolling)| {
                if rolling {
                    return lane.last.clone().expect("a rolling lane played an action");
                }
                let action = lane
                    .replay
                    .pop_front()
                    .expect("every lane has a queued action");
                lane.last = Some(action.clone());
                action
            })
            .collect();
        self.assemble(next).map(Some)
    }

    /// One action for the whole group from one queued action per lane: shared without a copy
    /// when every lane's row is the same frame's, otherwise rebuilt row by row.
    pub(super) fn assemble(&self, next: Vec<LaneAction>) -> Result<Vec<Bytes>, RuntimeError> {
        let aligned = next.iter().enumerate().all(|(lane, action)| {
            action.row == lane
                && action.rows == next.len()
                && Arc::ptr_eq(&action.frame, &next[0].frame)
        });
        if aligned {
            return Ok(next[0].frame.as_ref().clone());
        }
        let space = self.contract.action_space.as_ref().ok_or_else(|| {
            RuntimeError::Protocol("the env contract has no action space".to_string())
        })?;
        let slab_error = |err: rlmesh_spaces::leaves::LeafError| {
            RuntimeError::Protocol(format!("lane action rows: {err}"))
        };
        let mut decoded: Vec<(&Arc<Vec<Bytes>>, Vec<rlmesh_spaces::SpaceValue>)> = Vec::new();
        let mut values = Vec::with_capacity(next.len());
        for action in &next {
            let index = match decoded
                .iter()
                .position(|(frame, _)| Arc::ptr_eq(frame, &action.frame))
            {
                Some(index) => index,
                None => {
                    let rows =
                        rlmesh_spaces::leaves::decode_leaf_slab(&action.frame, space, action.rows)
                            .map_err(slab_error)?;
                    decoded.push((&action.frame, rows));
                    decoded.len() - 1
                }
            };
            values.push(decoded[index].1[action.row].clone());
        }
        rlmesh_spaces::leaves::encode_leaf_slab(&values, space).map_err(slab_error)
    }

    pub(super) async fn on_env_outcome(
        &mut self,
        outcome: EnvOutcome<E>,
        groups: &mut [Group<E>],
        state: &mut RouteState,
        env_ops: &mut JoinSet<EnvOutcome<E>>,
        telemetry: &Arc<Mutex<Aggregator>>,
    ) -> Result<(), RuntimeError> {
        match outcome {
            EnvOutcome::Reset {
                group: gid,
                env,
                initial,
                request_bytes,
                rpc,
                result,
            } => {
                groups[gid].env = Some(env);
                let reset = result?;
                if self.stop_asked() {
                    let group = &mut groups[gid];
                    group.pending_start = None;
                    Self::go_idle(group);
                    return Ok(());
                }
                record_op(
                    telemetry,
                    SRC_RESET,
                    rpc,
                    PeerReport {
                        endpoint_total_ns: reset.endpoint_total_ns,
                        phases: reset.phases,
                        group_size: None,
                    },
                    request_bytes,
                    leaf_bytes(&reset.observation),
                );
                let group = &mut groups[gid];
                let (episode_ids, slots) = group
                    .pending_start
                    .take()
                    .expect("a reset in flight has its episodes staged");
                let context = state.group_context(&group.positions, group.lane_group);
                if initial {
                    fan_out_event!(
                        self,
                        log,
                        LogEvent {
                            session_id: state.session_id().to_string(),
                            route: context.clone(),
                            level: LogLevel::Info,
                            message: format!(
                                "env reset complete in {:.0}ms ({} episode(s) ready)",
                                rpc.as_secs_f64() * 1000.0,
                                episode_ids.len()
                            ),
                            source: Some("runtime".to_string()),
                        }
                    );
                }
                let started =
                    state.start_episodes_at(&groups[gid].positions, episode_ids, !initial, &slots);
                let started = self.invoke_started_episodes(state, &context, started).await;
                groups[gid].instruction_starts.extend(started);
                let lanes = groups[gid].lanes.clone();
                let renders = self
                    .reset_frames(&mut groups[gid], state, &lanes, telemetry)
                    .await?;
                groups[gid].round_started = Instant::now();
                self.observe(
                    gid,
                    groups,
                    state,
                    telemetry,
                    Some(reset.observation),
                    reset.infos,
                    RequestPhase::ResetObservation,
                    true,
                    renders,
                )
                .await
            }
            EnvOutcome::Step {
                group: gid,
                env,
                request_bytes,
                rpc,
                aux,
                result,
            } => {
                groups[gid].env = Some(env);
                let (step, renders) = result?;
                self.record_aux(state, telemetry, aux).await;
                if let Some(transport) = self.transport.as_mut() {
                    transport.stepped_ticks += 1;
                }
                let took = match (self.stream, step.endpoint_total_ns) {
                    (Some(_), Some(ns)) => Duration::from_nanos(ns),
                    _ => rpc,
                };
                record_op(
                    telemetry,
                    SRC_STEP,
                    rpc,
                    PeerReport {
                        endpoint_total_ns: step.endpoint_total_ns,
                        phases: step.phases,
                        group_size: None,
                    },
                    request_bytes,
                    leaf_bytes(&step.observation),
                );
                self.apply(
                    gid,
                    groups,
                    state,
                    env_ops,
                    telemetry,
                    (step, renders),
                    took,
                    true,
                )
                .await
            }
            EnvOutcome::Tick {
                group,
                generation,
                rx,
                tick,
            } => {
                self.on_tick(
                    group, generation, rx, tick, groups, state, env_ops, telemetry,
                )
                .await
            }
            EnvOutcome::PlayEnd {
                group,
                generation,
                env,
                rpc,
                delivered,
                aux,
                result,
            } => {
                self.record_aux(state, telemetry, aux).await;
                self.on_play_end(
                    group, generation, env, rpc, delivered, result, groups, env_ops, telemetry,
                )
            }
        }
    }

    /// Applies one tick's answer, from a step or a play; `observed` is false for a tick of a play
    /// that did not carry its observation, which nothing reads.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn apply(
        &mut self,
        gid: usize,
        groups: &mut [Group<E>],
        state: &mut RouteState,
        env_ops: &mut JoinSet<EnvOutcome<E>>,
        telemetry: &Arc<Mutex<Aggregator>>,
        (response, renders): (RuntimeEnvStep, Vec<(u32, Bytes)>),
        rpc: Duration,
        observed: bool,
    ) -> Result<(), RuntimeError> {
        let positions = groups[gid].positions.clone();
        let lane_group = groups[gid].lane_group;
        let context = state.group_context(&positions, lane_group);
        lock_agg(telemetry).record(Sample::dur(
            SRC_ROUND,
            metrics::RPC_TOTAL,
            groups[gid].round_started.elapsed(),
        ));
        groups[gid].round_started = Instant::now();
        groups[gid].phase = EnvPhase::Ready;
        groups[gid].steps += 1;
        groups[gid].since_reset += 1;
        groups[gid].chunks.advance();
        for lane in &mut groups[gid].per_lane {
            lane.chunks.advance();
        }

        let predict = std::mem::take(&mut groups[gid].pending_predict);
        state.record_step_at(&positions, &response.rewards, rpc, predict);
        let snapshot = state.snapshot_at(&positions);
        let mut completed_episodes = self.env_completions(state, &groups[gid], &response);
        let capped = self.capped_completions(
            state,
            &positions,
            &completed_episodes,
            response.infos.as_ref(),
            None,
        );
        let renders = self
            .time_capped_frames(&mut groups[gid], state, &capped, renders, telemetry)
            .await?;
        completed_episodes.extend(capped);
        let lane_ids = state.episode_ids_at(&positions);
        let lane_flags = |ended: fn(&CompletedEpisode) -> bool| -> Vec<bool> {
            lane_ids
                .iter()
                .map(|id| {
                    completed_episodes
                        .iter()
                        .any(|m| m.episode_id == *id && ended(m))
                })
                .collect()
        };
        let terminated = lane_flags(|m| m.terminated);
        let truncated = lane_flags(|m| m.truncated);
        let autoreset_roll: Vec<bool> = groups[gid]
            .lanes
            .iter()
            .map(|lane| groups[gid].pending_roll.contains(lane))
            .collect();
        let rolled = !groups[gid].pending_roll.is_empty();
        let all_rolled = autoreset_roll.iter().all(|&roll| roll);
        let mut rolled_lanes = Vec::new();
        fan_out_event!(
            self,
            step_completed,
            StepCompletedEvent {
                session_id: state.session_id().to_string(),
                route: context.clone(),
                episode_id: snapshot.episode_id.clone(),
                episode_record_id: snapshot.episode_record_id.clone(),
                step: snapshot.step,
                env_index: snapshot.env_index,
                rewards: response.rewards.clone(),
                infos: if all_rolled {
                    None
                } else {
                    response.infos.clone()
                },
                terminated,
                truncated,
                autoreset_roll,
                predict_ms: predict.as_secs_f64() * 1e3,
                step_ms: rpc.as_secs_f64() * 1e3,
                observation_space: Arc::clone(&self.observation_space),
                observation: (!response.observation.is_empty())
                    .then(|| response.observation.clone()),
                renders,
            }
        );
        let hook_ended = self.hook_flow(state, &groups[gid], &completed_episodes);
        let stop = hook_ended.as_ref().is_some_and(|ended| ended.stop);
        if let Some(ended) = hook_ended {
            let forced = self.capped_completions(
                state,
                &positions,
                &completed_episodes,
                response.infos.as_ref(),
                Some(&ended.lanes),
            );
            completed_episodes.extend(forced);
        }

        if rolled && !stop {
            let completions = std::mem::take(&mut groups[gid].pending_completed);
            self.fan_out_completions(completions).await;
        }
        if rolled && !stop && !self.stop_asked() {
            let pending_roll = std::mem::take(&mut groups[gid].pending_roll);
            // The env ignored the action this step and started a new episode, so the rest of a
            // chunk planned on the old episode's final observation must not reach it.
            drop_lane_replays(&mut groups[gid], pending_roll.iter().copied());
            self.queue_evictions(gid, &groups[gid], state, pending_roll.iter().copied());
            let roll_ids = episode_ids_with_roll(
                state.episode_ids_at(&positions),
                &groups[gid].lanes,
                &pending_roll,
            );
            let rolling: Vec<Option<u64>> = groups[gid]
                .lanes
                .iter()
                .map(|lane| {
                    pending_roll
                        .contains(lane)
                        .then(|| state.claim_slots(1, true))
                        .flatten()
                        .and_then(|slots| slots.first().copied())
                })
                .collect();
            for ((lane, id), slot) in groups[gid].lanes.iter().zip(&roll_ids).zip(&rolling) {
                if pending_roll.contains(lane) && slot.is_none() {
                    state.mark_surplus(id);
                }
            }
            let started = state.observe_episode_ids_at(&positions, roll_ids, &rolling);
            let started = self.invoke_started_episodes(state, &context, started).await;
            groups[gid].instruction_starts.extend(started);
            rolled_lanes.extend(pending_roll);
        }

        let completions = self.complete_episodes(state, &context, &completed_episodes);
        for ended in &completed_episodes {
            self.unwanted_renders.remove(&ended.episode_id);
        }
        if self.driver_owns_resets() {
            self.fan_out_completions(completions).await;
            self.queue_evictions(
                gid,
                &groups[gid],
                state,
                completed_episodes.iter().map(|c| c.env_index),
            );
        } else {
            groups[gid].pending_completed.extend(completions);
        }

        if !completed_episodes.is_empty() {
            let group = &mut groups[gid];
            drop_lane_replays(
                group,
                completed_episodes.iter().map(|ended| ended.env_index),
            );
            if !self.driver_owns_resets() {
                group
                    .pending_roll
                    .extend(completed_episodes.iter().map(|c| c.env_index));
            }
        }

        if !self.driver_owns_resets() {
            let bound = self.spec.driver_defaults.default_max_episode_steps;
            let endless = state.slots_at(&positions).into_iter().find(|slot| {
                slot.step >= bound
                    && slot.episode.as_ref().is_some_and(|episode| {
                        !state.is_surplus(&episode.episode_id)
                            && !completed_episodes
                                .iter()
                                .any(|ended| ended.episode_id == episode.episode_id)
                    })
            });
            if let Some(slot) = endless {
                return Err(RuntimeError::EnvRpc {
                    operation: "step",
                    step: slot.step,
                    message: format!(
                        "lane {}'s episode ran {bound} steps without the env ending it; the env \
                         issues its own resets, so the runtime cannot truncate one: give the env a \
                         step limit (e.g. Gymnasium's TimeLimit)",
                        slot.env_index
                    ),
                    recoverable: false,
                    source: None,
                });
            }
        }

        let budget_spent = self
            .spec
            .max_episodes
            .is_some_and(|limit| state.total_episodes() >= limit as i64);
        if stop
            || self.stop_asked()
            || ((!lane_group || !self.driver_owns_resets()) && budget_spent)
            || state.all_surplus_at(&positions)
        {
            let completions = std::mem::take(&mut groups[gid].pending_completed);
            self.fan_out_completions(completions).await;
            let pending_roll = std::mem::take(&mut groups[gid].pending_roll);
            self.queue_evictions(gid, &groups[gid], state, pending_roll.iter().copied());
            Self::go_idle(&mut groups[gid]);
            return Ok(());
        }

        if self.driver_owns_resets() {
            let done: HashSet<u32> = completed_episodes
                .iter()
                .map(|metadata| metadata.env_index)
                .collect();
            if !done.is_empty() {
                self.begin_reset(gid, groups, state, env_ops, false);
                return Ok(());
            }
        }

        let observed_infos = if rolled { response.infos.clone() } else { None };
        groups[gid].last_infos = response.infos;
        if !observed {
            return Ok(());
        }
        let renders = self
            .reset_frames(&mut groups[gid], state, &rolled_lanes, telemetry)
            .await?;
        self.observe(
            gid,
            groups,
            state,
            telemetry,
            Some(response.observation),
            observed_infos,
            RequestPhase::StepObservation,
            false,
            renders,
        )
        .await
    }

    /// The frames of the group's `lanes` right after the reset or roll that started their
    /// episodes, for an observer that reads them, one render request each.
    async fn reset_frames(
        &mut self,
        group: &mut Group<E>,
        state: &RouteState,
        lanes: &[u32],
        telemetry: &Arc<Mutex<Aggregator>>,
    ) -> Result<Vec<(u32, Bytes)>, RuntimeError> {
        if !self.renders.is_some_and(|renders| renders.at_reset) {
            return Ok(Vec::new());
        }
        let wanted = self.render_wanted(group, state);
        let lanes: Vec<(u32, String, u64)> = group
            .lanes
            .iter()
            .zip(wanted)
            .zip(state.episode_ids_at(&group.positions))
            .filter(|((lane, wanted), _)| *wanted && lanes.contains(lane))
            .map(|((lane, _), id)| (*lane, id, 0))
            .collect();
        self.render_now(group, state, lanes, telemetry).await
    }

    /// `renders`, with the frames of the episodes among the run's `capped` ones a time cap ended
    /// on this step, which no request could know ahead; a time cap keeps the route on steps, so
    /// the env is here.
    async fn time_capped_frames(
        &mut self,
        group: &mut Group<E>,
        state: &RouteState,
        capped: &[CompletedEpisode],
        mut renders: Vec<(u32, Bytes)>,
        telemetry: &Arc<Mutex<Aggregator>>,
    ) -> Result<Vec<(u32, Bytes)>, RuntimeError> {
        if self.spec.max_episode_seconds.is_none()
            || !self.renders.is_some_and(|renders| renders.at_episode_end)
        {
            return Ok(renders);
        }
        let lanes: Vec<(u32, String, u64)> = capped
            .iter()
            .filter(|ended| {
                self.episode_step_cap()
                    .is_none_or(|cap| ended.step_count < cap)
                    && self.wants_episode(state, &ended.episode_id)
                    && !renders.iter().any(|(lane, _)| *lane == ended.env_index)
            })
            .map(|ended| {
                let step = u64::try_from(ended.step_count).unwrap_or(0);
                (ended.env_index, ended.episode_id.clone(), step)
            })
            .collect();
        renders.extend(self.render_now(group, state, lanes, telemetry).await?);
        Ok(renders)
    }

    /// Renders `lanes` of the group's env, which no play holds, one request each, within the
    /// step timeout: `(lane, episode id, tick of the episode)`.
    async fn render_now(
        &mut self,
        group: &mut Group<E>,
        state: &RouteState,
        lanes: Vec<(u32, String, u64)>,
        telemetry: &Arc<Mutex<Aggregator>>,
    ) -> Result<Vec<(u32, Bytes)>, RuntimeError> {
        if lanes.is_empty() {
            return Ok(Vec::new());
        }
        let mut aux = AuxCalls::default();
        if self.env_gone {
            let error = self.gone_with.as_ref().map(ToString::to_string);
            let error = error.unwrap_or_else(|| super::GONE.into());
            for (lane, id, step) in lanes {
                aux.miss(lane, &id, step, error.clone());
            }
            self.record_aux(state, telemetry, aux).await;
            return Ok(Vec::new());
        }
        let Some(mut env) = group.env.take() else {
            return Err(RuntimeError::Protocol(
                "a render after a reset found the env still held by a play".into(),
            ));
        };
        let timeout = self.spec.limits.env_step_timeout;
        let rendered = {
            let rendering = async {
                let mut renders = Vec::new();
                for (lane, id, step) in lanes {
                    if let Some(png) = aux.render(&mut env, lane, (&id, step)).await? {
                        renders.push((lane, png));
                    }
                }
                Ok::<_, RuntimeError>(renders)
            };
            tokio::time::timeout(timeout, rendering).await
        };
        group.env = Some(env);
        self.record_aux(state, telemetry, aux).await;
        let step = state.snapshot_at(&group.positions).step;
        rendered.unwrap_or_else(|_| {
            Err(RuntimeError::operation_timeout(
                state.env_id(),
                state.env_component_id(),
                "env.render",
                step,
                timeout,
            ))
        })
    }
}

impl<E, M> RuntimeDriver<E, M>
where
    E: RuntimeEnv + Clone + 'static,
    M: ModelHandler,
{
    /// Records `aux` and whether it found the env gone, warning once per episode about a frame
    /// the env failed to render, and always about one it was gone for, in the log and to the
    /// observer's
    /// [`RuntimeHooks::log`](crate::run::runtime::RuntimeHooks::log).
    pub(super) async fn record_aux(
        &mut self,
        state: &RouteState,
        telemetry: &Mutex<Aggregator>,
        mut aux: AuxCalls,
    ) {
        if let Some(gone) = aux.gone.take() {
            self.env_gone = true;
            self.gone_with.get_or_insert(gone);
        }
        for missed in std::mem::take(&mut aux.missed) {
            if !self.missed_frames.insert(missed.episode_id.clone()) && !self.env_gone {
                continue;
            }
            let (what, then) = match self.env_gone {
                true => ("did not", "The step is kept without that frame."),
                false => (
                    "failed to",
                    "The run goes on without that frame and does not warn again for this episode.",
                ),
            };
            let message = format!(
                "the environment {what} render lane {} at tick {} of episode {}: {}. {then}",
                missed.lane, missed.step, missed.episode_id, missed.error
            );
            tracing::warn!(
                lane = missed.lane,
                episode_id = %missed.episode_id,
                tick = missed.step,
                "{message}"
            );
            fan_out_event!(
                self,
                log,
                LogEvent {
                    session_id: state.session_id().to_string(),
                    route: state.env_context(),
                    level: LogLevel::Warn,
                    message,
                    source: Some("runtime".to_string()),
                }
            );
        }
        super::telemetry::record_aux(telemetry, aux);
    }
}

/// Drops the buffered actions and the chunk in inference of each lane in `env_indices`, and
/// only theirs; a chunk still in inference is discarded when it lands.
pub(super) fn drop_lane_replays<E>(group: &mut Group<E>, env_indices: impl Iterator<Item = u32>) {
    for env_index in env_indices {
        let Some(index) = group.lanes.iter().position(|&lane| lane == env_index) else {
            continue;
        };
        if group.per_lane.is_empty() {
            group.replay.clear();
            group.ahead.clear();
            group.cut_start = None;
            group.chunks.restart();
            if matches!(group.predict, PredictState::Wanted(_)) {
                group.predict = PredictState::None;
            }
        } else if let Some(lane) = group.per_lane.get_mut(index) {
            lane.replay.clear();
            lane.history.clear();
            lane.chunks.restart();
            lane.reset_tick = u64::try_from(group.steps).unwrap_or(0);
            lane.cut_start = None;
        }
    }
}
