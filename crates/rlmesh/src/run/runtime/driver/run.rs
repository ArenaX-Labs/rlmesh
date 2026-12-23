//! Running a route: the `run*` entry points, the route's event loop, and
//! its shutdown paths.

use std::sync::{Arc, Mutex};

use futures::stream::{FuturesUnordered, StreamExt};
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;

use super::model_calls::release;
use super::observe::instruction_leaf;
use super::telemetry::{TelemetryTicker, lock_agg};
use super::{
    DEFAULT_CANCELLATION_REASON, EnvOutcome, EnvPhase, Group, PredictFuture, RuntimeDriver,
    RuntimeEnv, RuntimeError,
};
use crate::model::handler::ModelHandler;
use crate::run::runtime::hooks::{
    SessionEndedEvent, SessionFailedEvent, SessionStartedEvent, TelemetrySnapshotEvent,
};
use crate::run::runtime::spec::RuntimeReport;
use crate::run::runtime::state::RouteState;
use crate::run::runtime::telemetry::{Aggregator, Horizon};

impl<E, M> RuntimeDriver<E, M>
where
    E: RuntimeEnv + Clone + 'static,
    M: ModelHandler,
{
    pub async fn run(self) -> Result<RuntimeReport, RuntimeError> {
        self.run_with_cancellation(CancellationToken::new()).await
    }

    pub async fn run_with_cancellation(
        self,
        cancellation: CancellationToken,
    ) -> Result<RuntimeReport, RuntimeError> {
        self.run_with_cancellation_reason(cancellation, DEFAULT_CANCELLATION_REASON)
            .await
    }

    /// Runs the session, attributing any cancellation of `cancellation` to
    /// `reason`. The reason is carried into [`RuntimeError::RouteCancelled`], the
    /// `session_failed` hook event and the `ReleaseAdapter` reason.
    pub async fn run_with_cancellation_reason(
        mut self,
        cancellation: CancellationToken,
        reason: impl Into<String>,
    ) -> Result<RuntimeReport, RuntimeError> {
        self.cancellation_reason = reason.into();
        self.spec.validate().map_err(RuntimeError::InvalidSpec)?;
        self.schedule
            .for_route(self.deliver_history)
            .map_err(|err| RuntimeError::InvalidSpec(err.to_string()))?;
        self.action_space = Arc::new(self.spec.action_space().cloned().unwrap_or_default());
        self.observation_space =
            Arc::new(self.spec.observation_space().cloned().unwrap_or_default());
        self.instruction_leaf = instruction_leaf(&self.contract);
        let mut state = RouteState::new(&self.spec);
        let telemetry = Arc::new(Mutex::new(Aggregator::default()));
        let ticker = (!self.spec.limits.telemetry_window.is_zero()).then(|| {
            TelemetryTicker::spawn(
                Arc::clone(&telemetry),
                Arc::clone(&self.hooks),
                self.spec.limits.telemetry_window,
                state.session_id().to_string(),
                state.env_context(),
            )
        });
        let mut env_ops: JoinSet<EnvOutcome<E>> = JoinSet::new();
        let mut predicts: FuturesUnordered<PredictFuture<'_>> = FuturesUnordered::new();
        let result = self
            .run_loop(
                &mut state,
                &cancellation,
                &telemetry,
                &mut env_ops,
                &mut predicts,
            )
            .await;
        env_ops.abort_all();
        let mut abandoned = false;
        if !predicts.is_empty() {
            let drain = async { while predicts.next().await.is_some() {} };
            if tokio::time::timeout(self.spec.limits.service_close_timeout, drain)
                .await
                .is_err()
            {
                abandoned = true;
                tracing::warn!("predict still in flight at route end; abandoned");
            }
        }
        drop(predicts);
        if abandoned {
            self.pending_evictions.clear();
            self.held_evictions.clear();
        } else {
            self.pending_evictions
                .extend(self.held_evictions.drain(..).map(|(_, id)| id));
            self.pending_evictions.extend(state.end_live_episodes());
            self.flush_evictions(
                &mut state,
                &telemetry,
                None,
                self.spec.limits.service_close_timeout,
            )
            .await;
        }
        drop(ticker);
        let final_snapshot = lock_agg(&telemetry).snapshot(Horizon::Session);
        fan_out_event!(
            self,
            on_telemetry,
            TelemetrySnapshotEvent {
                session_id: state.session_id().to_string(),
                route: state.env_context(),
                snapshot: final_snapshot.clone(),
            }
        );
        match result {
            Ok(reason) => {
                self.shutdown_terminal_route(&state, reason).await;
                fan_out_event!(
                    self,
                    session_ended,
                    SessionEndedEvent {
                        session_id: state.session_id().to_string(),
                        route: state.env_context(),
                        reason: reason.to_string(),
                        total_steps: state.total_steps(),
                        total_episodes: state.total_episodes(),
                    }
                );
                Ok(RuntimeReport {
                    session_id: state.session_id().to_string(),
                    env_id: self.spec.env_id.clone(),
                    total_steps: state.total_steps(),
                    total_episodes: state.total_episodes(),
                    episodes: state.take_episode_summaries(),
                    telemetry: final_snapshot,
                    advisories: Vec::new(),
                    clock: self.clock.take().map(|clock| crate::clock::ClockSummary {
                        transport: self.transport,
                        ..clock
                    }),
                    transport: self.transport,
                })
            }
            Err(error) => {
                self.shutdown_after_failure(&mut state, &error).await;
                Err(error)
            }
        }
    }

    #[tracing::instrument(
        name = "rlmesh.route",
        level = "info",
        skip_all,
        fields(
            session_id = %state.session_id(),
            env_id = %self.spec.env_id,
            num_envs = self.spec.num_envs,
            lanes = self.spec.subset_step,
        ),
    )]
    async fn run_loop<'m>(
        &mut self,
        state: &mut RouteState,
        cancellation: &CancellationToken,
        telemetry: &Arc<Mutex<Aggregator>>,
        env_ops: &mut JoinSet<EnvOutcome<E>>,
        predicts: &mut FuturesUnordered<PredictFuture<'m>>,
    ) -> Result<&'static str, RuntimeError>
    where
        M: 'm,
    {
        fan_out_event!(
            self,
            session_started,
            SessionStartedEvent {
                session_id: state.session_id().to_string(),
                route: state.env_context(),
                env_id: self.spec.env_id.clone(),
                env_contract: Arc::new(self.spec.env_contract.clone()),
                success_info_keys: self.spec.driver_defaults.success_info_keys.clone(),
                driver_resets: self.driver_owns_resets(),
            }
        );

        if self.scheduled && self.schedule.replan_every() > 1 && self.deliver_history {
            let takes = self.model.lock().await.takes_chunk_starts().await;
            if !takes.map_err(|err| RuntimeError::model_rpc(state.model_component_id(), err))? {
                return Err(RuntimeError::InvalidSpec(format!(
                    "the model's server does not state `{}`: this run replans every {} ticks and \
                     may run fewer of a chunk than the model returned, and a model that reads \
                     observation history must then be told where the next chunk starts; serve \
                     the model with a build of this release",
                    rlmesh_protocol::wire::version::PAIR_MODEL_CHUNK_STARTS,
                    self.schedule.replan_every()
                )));
            }
        }
        self.needs = self.hooks.stream_needs(&state.env_context());
        self.renders = self.needs.renders;
        let transport = self.stream_plan()?;
        self.stream = match transport {
            super::play::Transport::Plays(stream) => Some(stream),
            super::play::Transport::PerTick(_) => None,
        };
        self.transport = Some(crate::clock::EnvTransport::new(transport.kind()));
        fan_out_event!(
            self,
            log,
            crate::run::runtime::hooks::LogEvent {
                session_id: state.session_id().to_string(),
                route: state.env_context(),
                level: crate::run::runtime::hooks::LogLevel::Info,
                message: format!(
                    "env transport: {}",
                    crate::clock::EnvTransport::new(transport.kind())
                ),
                source: Some("runtime".to_string()),
            }
        );
        let mut groups = self.groups();
        let group_count = groups.len();
        for gid in 0..group_count {
            self.begin_reset(gid, &mut groups, state, env_ops, true);
        }

        loop {
            if cancellation.is_cancelled() {
                return Err(self.cancelled_error(state, &groups));
            }
            if groups.iter().all(|group| group.phase == EnvPhase::Idle)
                && env_ops.is_empty()
                && predicts.is_empty()
            {
                return Ok("completed requested episodes");
            }
            // A predict parked in `predicts` is not polled during this await, and a local model's eviction shares its handler lock with predict: flushing here would wait out the predict timeout.
            if predicts.is_empty() {
                self.flush_evictions(
                    state,
                    telemetry,
                    Some(cancellation),
                    self.spec.limits.model_predict_timeout,
                )
                .await;
            }
            self.dispatch_steps(&mut groups, state, env_ops, telemetry)
                .await?;
            let wait = self.dispatch_predict(&mut groups, state, predicts, telemetry);
            if env_ops.is_empty() && predicts.is_empty() {
                if groups.iter().all(|group| group.phase == EnvPhase::Idle) {
                    return Ok("completed requested episodes");
                }
                return Err(RuntimeError::Protocol(format!(
                    "route {} stalled with no operation in flight",
                    state.env_id()
                )));
            }

            tokio::select! {
                _ = cancellation.cancelled() => {
                    return Err(self.cancelled_error(state, &groups));
                }
                Some(joined) = env_ops.join_next() => {
                    let outcome = joined.map_err(|error| RuntimeError::Protocol(format!(
                        "env operation task failed: {error}"
                    )))?;
                    let mut cut = false;
                    let applied = self
                        .on_env_outcome(outcome, &mut groups, state, env_ops, telemetry)
                        .await;
                    if let Err(error) = applied {
                        if !self.env_gone && !error.is_env_gone() {
                            return Err(error);
                        }
                        self.note_failed(error);
                        cut = true;
                    }
                    if self.env_gone {
                        cut |= !self
                            .take_answered(&mut groups, state, env_ops, telemetry, cancellation)
                            .await;
                        for group in &mut groups {
                            // Held for the roll that would have followed.
                            let completed = std::mem::take(&mut group.pending_completed);
                            self.fan_out_completions(completed).await;
                        }
                        if !cut {
                            return Ok("completed requested episodes");
                        }
                        if cancellation.is_cancelled() {
                            return Err(self.cancelled_error(state, &groups));
                        }
                        let gone = self.gone_with.take();
                        return Err(gone.unwrap_or_else(|| {
                            let gone = crate::Error::Connection(super::went_away());
                            RuntimeError::env_rpc("env.step", 0, gone)
                        }));
                    }
                    for gid in 0..groups.len() {
                        self.retire_play(gid, &mut groups, telemetry);
                    }
                }
                () = tokio::time::sleep_until(wait.unwrap_or_else(tokio::time::Instant::now)),
                    if wait.is_some() => {}
                Some(outcome) = predicts.next(), if !predicts.is_empty() => {
                    self.on_predict_outcome(outcome, &mut groups, state, telemetry)?;
                }
            }
        }
    }

    /// Applies what the env answered before it went away: the steps of other lanes, and the ticks
    /// of the plays in flight. A server that stops answers those before it refuses a call, so only
    /// the wait for the next answer is bounded, not what the hooks do with it. Returns whether
    /// that was all the run had asked for.
    async fn take_answered(
        &mut self,
        groups: &mut [Group<E>],
        state: &mut RouteState,
        env_ops: &mut JoinSet<EnvOutcome<E>>,
        telemetry: &Arc<Mutex<Aggregator>>,
        cancellation: &CancellationToken,
    ) -> bool {
        let limit = self.spec.limits.service_close_timeout;
        let mut finished = true;
        loop {
            for group in groups.iter_mut() {
                if group.phase == EnvPhase::Ready && !Self::plays_on(group) {
                    Self::go_idle(group);
                    finished = false;
                }
            }
            let sent = self.dispatch_steps(groups, state, env_ops, telemetry).await;
            if let Err(error) = sent {
                self.note_failed(error);
                finished = false;
            }
            let next = tokio::time::timeout(limit, env_ops.join_next());
            let joined = tokio::select! {
                biased;
                () = cancellation.cancelled() => return false,
                joined = next => joined,
            };
            let applied = match joined {
                Ok(Some(Ok(outcome))) => {
                    self.on_env_outcome(outcome, groups, state, env_ops, telemetry)
                        .await
                }
                Ok(Some(Err(error))) => Err(RuntimeError::Protocol(format!(
                    "env operation task failed: {error}"
                ))),
                Ok(None) => {
                    return finished && groups.iter().all(|group| group.phase == EnvPhase::Idle);
                }
                Err(_) => return false,
            };
            if let Err(error) = applied {
                self.note_failed(error);
                finished = false;
            }
        }
    }

    /// Keeps the first error that found the env gone, and logs any other: the run fails anyway.
    fn note_failed(&mut self, error: RuntimeError) {
        if error.is_env_gone() {
            self.env_gone = true;
            self.gone_with.get_or_insert(error);
        } else {
            tracing::warn!("after the env had gone away: {error}");
        }
    }

    async fn shutdown_after_failure(&mut self, state: &mut RouteState, error: &RuntimeError) {
        let reason = error.to_string();
        self.shutdown_terminal_route(state, &reason).await;

        if let Err(err) = self
            .hooks
            .session_failed(SessionFailedEvent {
                session_id: state.session_id().to_string(),
                route: state.env_context(),
                reason,
            })
            .await
        {
            tracing::warn!("runtime hook session_failed failed: {err}");
        }
    }

    async fn shutdown_terminal_route(&mut self, state: &RouteState, reason: &str) {
        let timeout = self.spec.limits.service_close_timeout;
        let released = release(&self.model, state.env_id().to_string());
        match tokio::time::timeout(timeout, released).await {
            Ok(Err(err)) => tracing::warn!(
                error = %err,
                reason,
                "model route release failed during route shutdown"
            ),
            Err(_) => tracing::warn!(
                timeout_ms = timeout.as_millis(),
                reason,
                "model route release timed out during route shutdown; abandoning it"
            ),
            Ok(Ok(())) => {}
        }
        if self.spec.close_model_on_end {
            let closed = async { self.model.lock().await.on_close().await };
            match tokio::time::timeout(timeout, closed).await {
                Ok(Err(err)) => {
                    tracing::warn!(error = %err, reason, "model close failed during route shutdown");
                }
                Err(_) => tracing::warn!(
                    timeout_ms = timeout.as_millis(),
                    reason,
                    "model close timed out during route shutdown; abandoning close"
                ),
                Ok(Ok(())) => {}
            }
        }
        if !self.spec.close_env_on_end {
            tracing::debug!(
                env_id = %state.env_id(),
                reason,
                "skipping environment close; the endpoint remains owned by the run"
            );
            return;
        }
        match tokio::time::timeout(timeout, self.env.close(timeout)).await {
            Ok(Err(err)) => {
                tracing::warn!(error = %err, "environment close failed during route shutdown");
            }
            Err(_) => {
                tracing::warn!(
                    timeout_ms = timeout.as_millis(),
                    "environment close timed out during route shutdown; abandoning close"
                );
            }
            Ok(Ok(())) => {}
        }
    }

    fn cancelled_error(&self, state: &RouteState, groups: &[Group<E>]) -> RuntimeError {
        let step = groups
            .iter()
            .map(|group| state.snapshot_at(&group.positions).step)
            .max()
            .unwrap_or(0);
        RuntimeError::route_cancelled(state.env_id(), step, self.cancellation_reason.as_str())
    }
}
