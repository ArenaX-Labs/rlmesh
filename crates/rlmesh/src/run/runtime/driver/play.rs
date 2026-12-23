//! Plays: a group's queued actions sent to the env in one request, whose ticks the per-tick loop
//! applies one at a time exactly as it applies a step's answer.
//!
//! The loop is unchanged: every tick still runs `dispatch_steps` then `on_step`. Only where a
//! tick's answer comes from changes. At a play's first tick the driver sends the actions already
//! queued that no later event can change before they are played; each following tick takes the
//! next tick of the play's stream instead of sending a step, after checking that the action the
//! loop popped is the one the play carried. A route plays only where that gives the same results
//! as one request per tick ([`RuntimeDriver::stream_plan`]); otherwise every tick is a step.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use rlmesh_protocol::chunk_schedule::play::{LaneView, PlayPlan, PlaySizes, fit_play};
use rlmesh_protocol::wire::PlayStop;
use rlmesh_protocol::wire::codec::MAX_PLAY_TICKS;
use tokio::sync::mpsc;
use tokio::task::JoinSet;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use super::telemetry::{AuxCalls, SRC_PLAY, SRC_STEP, leaf_bytes, record_op, record_peer};
use super::{
    EnvOutcome, EnvPhase, EnvPlayRequest, EnvStepRequest, Group, LaneAction, PeerReport, PlayEnded,
    RuntimeDriver, RuntimeEnv, RuntimeEnvTick, RuntimeError,
};
use crate::clock::{PerTickReason, TransportKind};
use crate::model::handler::ModelHandler;
use crate::run::runtime::hooks::{ActionReceivedEvent, StreamNeeds};
use crate::run::runtime::state::RouteState;
use crate::run::runtime::telemetry::Aggregator;

/// The variable that turns plays off (`0`).
pub(crate) const PLAY_SWITCH: &str = "RLMESH_ENV_PLAY";

/// The reply bytes a route's plays aim to stay within together: a quarter of the pair's 64 MiB
/// reply window (the hard limit a retry can still read), divided between the route's groups,
/// which share one connection. The rest is headroom for what the estimate cannot know, such as
/// infos.
const PLAY_REPLY_BUDGET: u64 = 16 << 20;
/// The request bytes one play may carry, at most: a quarter of the request limit below it.
const PLAY_REQUEST_BUDGET: u64 = 16 << 20;
/// The bytes a render is taken to weigh, per lane, when the observation is smaller.
const RENDER_FLOOR: u64 = 64 << 10;
/// The most bytes one reply of a play holds before the env sends it.
const REPLY_BYTES: u32 = 256 << 10;
/// The longest the env may hold a played tick, at most: a tenth of the step deadline below it.
const MAX_HOLD: Duration = Duration::from_millis(10);
/// The bytes a tick carries besides its observation: rewards, flags, an info and a timing.
const TICK_OVERHEAD: u64 = 96;

#[cfg(test)]
static OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Turns plays on or off for this process's routes, in place of the switch (`None`: the
/// switch decides), for tests that compare both.
#[cfg(test)]
pub(crate) fn override_plays(on: Option<bool>) {
    let value = match on {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    OVERRIDE.store(value, std::sync::atomic::Ordering::SeqCst);
}

/// Whether plays are on: unless the switch says `0`.
fn switched_on() -> bool {
    #[cfg(test)]
    match OVERRIDE.load(std::sync::atomic::Ordering::SeqCst) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    std::env::var(PLAY_SWITCH).map_or(true, |value| value.trim() != "0")
}

/// How a route takes its ticks, decided once before its first reset.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Transport {
    /// It plays chunks.
    Plays(StreamPlan),
    /// It steps one request per tick, and why.
    PerTick(PerTickReason),
}

impl Transport {
    pub(crate) fn kind(&self) -> TransportKind {
        match self {
            Self::Plays(_) => TransportKind::Plays,
            Self::PerTick(why) => TransportKind::PerTick(*why),
        }
    }
}

/// How a route plays, decided once before its first reset.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StreamPlan {
    observe_every: bool,
    budget: u64,
}

/// A play in flight.
pub(super) struct Play {
    generation: u64,
    rx: Option<mpsc::UnboundedReceiver<RuntimeEnvTick>>,
    /// The actions the play carried for its ticks the loop has not dispatched yet.
    sent: VecDeque<Vec<Bytes>>,
    /// Ticks dispatched whose answer has not been applied yet.
    pending: u32,
    done: Option<Result<PlayEnded, RuntimeError>>,
    /// The play task returned the env.
    returned: bool,
    drained: bool,
    dropped: bool,
    cancel: CancellationToken,
    started: Instant,
    request_bytes: u64,
    /// The ticks and payload bytes the env delivered, counted as they arrived.
    delivered: (u32, u64),
    applied: u32,
    /// The step of the tick the loop awaits: a failure of the play is that step's.
    awaited: i64,
    /// The longest the env may hold one of its ticks.
    hold: Duration,
    /// The play's round trip, timed by its task, and the ticks the env said it ran.
    rpc: Option<Duration>,
}

impl Play {
    fn over(&self) -> bool {
        (self.dropped || self.sent.is_empty()) && self.pending == 0
    }
}

/// The action dispatched for a tick, as the loop built it.
pub(super) struct Dispatched {
    pub(super) action: Vec<Bytes>,
    pub(super) step: i64,
    pub(super) request_bytes: u64,
}

impl<E, M> RuntimeDriver<E, M>
where
    E: RuntimeEnv + Clone + 'static,
    M: ModelHandler,
{
    /// Whether and how the route plays, or the refusal of a run that cannot hand an env that
    /// chunks itself its actions ahead. The one place that decides; [`Transport`] says why.
    pub(super) fn stream_plan(&self) -> Result<Transport, RuntimeError> {
        let needs = &self.needs;
        let whole_vector = self.spec.num_envs > 1 && !self.spec.subset_step;
        let env_chunk = self.schedule.env_chunk();
        let transforms = needs.transforms_actions.is_some();
        let per_tick_transform = transforms && !needs.transforms_ahead;
        if env_chunk > 1 {
            let refused = |why: String| Err(RuntimeError::InvalidSpec(why));
            if whole_vector {
                return refused(format!(
                    "the env steps all {} of its lanes in one call and plays {env_chunk} ticks \
                     per chunk; a lane that resets mid-chunk would need its new episode's actions \
                     before they exist: serve it as RLMesh lanes (each lane its own env) or as \
                     one env",
                    self.spec.num_envs
                ));
            }
            if !self.env.plans() {
                return refused(format!(
                    "the env plays {env_chunk} ticks per chunk and needs them ahead, and this \
                     link cannot hand them over: serve it on the pair with a build of this release"
                ));
            }
            if per_tick_transform {
                let hook = needs.transforms_actions.as_deref().unwrap_or("a hook");
                return refused(format!(
                    "{hook} transforms actions one tick at a time, and the env plays {env_chunk} \
                     ticks per chunk, which it needs before the first is stepped: drop its \
                     transform_action, or run it against an env that does not chunk itself, \
                     which takes each action as it is transformed"
                ));
            }
        }
        // The clock's summary has the cadence a model with no chunked predict really runs at.
        let replan_every = self
            .clock
            .as_ref()
            .map_or(self.schedule.replan_every(), |clock| clock.replan_every);
        // As resets take them: an explicit list wins over the base seed, slot by slot.
        let seeded = if self.spec.episode_seeds.is_empty() {
            self.spec.base_seed.is_some()
        } else {
            self.spec
                .max_episodes
                .is_some_and(|episodes| self.spec.episode_seeds.len() as u64 >= episodes)
        };
        let why = if !switched_on() {
            Some(PerTickReason::Switch)
        } else if !self.env.plays() || (env_chunk > 1 && !self.env.plans()) {
            Some(PerTickReason::EnvCannotPlay)
        } else if !self.scheduled || replan_every <= 1 {
            Some(PerTickReason::ReplansEveryTick)
        } else if *needs == StreamNeeds::unknown() {
            Some(PerTickReason::Undeclared)
        } else if needs.reaches_env {
            Some(PerTickReason::ReachesEnv)
        } else if per_tick_transform || (whole_vector && transforms) {
            Some(PerTickReason::TransformsActions)
        } else if self.spec.max_episode_seconds.is_some() {
            Some(PerTickReason::TimeCap)
        } else if needs.ends_episodes && !seeded {
            Some(PerTickReason::Unseeded)
        } else {
            None
        };
        if let Some(why) = why {
            return Ok(Transport::PerTick(why));
        }
        let groups = if self.spec.subset_step {
            self.spec.num_envs.max(1) as u64
        } else {
            1
        };
        Ok(Transport::Plays(StreamPlan {
            observe_every: needs.every_tick || self.deliver_history,
            budget: PLAY_REPLY_BUDGET / groups,
        }))
    }

    /// The longest the env may hold a played tick: small against the step deadline, which each
    /// tick's wait extends by it, since a tick may leave that long after it was played.
    fn max_hold(&self) -> Duration {
        MAX_HOLD.min(self.spec.limits.env_step_timeout / 10)
    }

    /// The tick a run caps lane episodes at, on the driver's count: the step the driver
    /// truncates them at, else the bound past which an env's own episode fails the run.
    fn step_cap(&self) -> u64 {
        let cap = self
            .episode_step_cap()
            .unwrap_or(self.spec.driver_defaults.default_max_episode_steps);
        u64::try_from(cap).unwrap_or(0)
    }

    fn lane_views(&self, group: &Group<E>, state: &RouteState) -> Vec<LaneView> {
        let cap = self.step_cap();
        let slots = state.slots_at(&group.positions);
        let left = |lane: usize| {
            let step = slots
                .get(lane)
                .map_or(0, |slot| u64::try_from(slot.step).unwrap_or(0));
            cap.saturating_sub(step)
        };
        if group.per_lane.is_empty() {
            let chunks = &group.chunks;
            return vec![LaneView {
                queued: u32::try_from(group.replay.len() + 1).unwrap_or(u32::MAX),
                step: chunks.step(),
                next_observed: chunks.in_flight().is_none().then(|| chunks.next().observed),
                rolling: !group.pending_roll.is_empty(),
                cap: Some(chunks.step() + left(0)),
            }];
        }
        group
            .per_lane
            .iter()
            .zip(&group.lanes)
            .enumerate()
            .map(|(row, (lane, env_index))| LaneView {
                queued: u32::try_from(lane.replay.len() + 1).unwrap_or(u32::MAX),
                step: lane.chunks.step(),
                next_observed: lane
                    .chunks
                    .in_flight()
                    .is_none()
                    .then(|| lane.chunks.next().observed),
                rolling: group.pending_roll.contains(env_index),
                cap: Some(lane.chunks.step() + left(row)),
            })
            .collect()
    }

    /// The next `count` actions queued after the one just popped, assembled as the loop will pop
    /// them, without popping.
    fn peek(&self, group: &Group<E>, count: usize) -> Result<Vec<Vec<Bytes>>, RuntimeError> {
        if group.per_lane.is_empty() {
            return Ok(group.replay.iter().take(count).cloned().collect());
        }
        (0..count)
            .map(|offset| {
                let next: Vec<LaneAction> = group
                    .per_lane
                    .iter()
                    .map(|lane| lane.replay[offset].clone())
                    .collect();
                self.assemble(next)
            })
            .collect()
    }

    /// Runs `transform_action` for the `count` ticks queued after the one dispatched at `step`,
    /// in tick order, keeping each answer for its tick.
    async fn transform_ahead(
        &self,
        group: &mut Group<E>,
        event: &ActionReceivedEvent,
        count: usize,
    ) -> usize {
        let queued: Vec<Vec<Bytes>> = group.replay.iter().take(count).cloned().collect();
        for (offset, action) in queued.into_iter().enumerate() {
            if group.ahead.back().is_some_and(Result::is_err) {
                break;
            }
            if offset < group.ahead.len() {
                continue;
            }
            let ahead = ActionReceivedEvent {
                step: event.step + 1 + offset as i64,
                action: Some(action),
                raw_action: None,
                ..event.clone()
            };
            let started = Instant::now();
            let transformed = self
                .hooks
                .transform_action(&ahead)
                .await
                .map(|transformed| (transformed, started.elapsed()))
                .map_err(|err| super::observe::transform_failed("transform_action", err));
            group.ahead.push_back(transformed);
        }
        Self::ahead_ok(group).min(count)
    }

    /// How many of the transforms computed ahead succeeded before the first that failed.
    fn ahead_ok(group: &Group<E>) -> usize {
        group
            .ahead
            .iter()
            .position(Result::is_err)
            .unwrap_or(group.ahead.len())
    }

    /// The transform kept for the tick about to be dispatched, if one ran ahead, with the time
    /// it took when it ran: its failure is the run's now that its tick is dispatched.
    pub(super) fn take_ahead(group: &mut Group<E>) -> Option<super::Ahead> {
        group.ahead.pop_front()
    }

    /// Whether the group must wait for its last play to hand the env back before dispatching.
    pub(super) fn awaits_play(group: &Group<E>) -> bool {
        group
            .play
            .as_ref()
            .is_some_and(|play| play.sent.is_empty() && !play.returned)
    }

    /// Whether the group's play carries ticks the run has not asked for yet.
    pub(super) fn plays_on(group: &Group<E>) -> bool {
        let play = group.play.as_ref();
        play.is_some_and(|play| !play.dropped && !play.sent.is_empty())
    }

    /// Parks the group with nothing left to run: no predict, and no play left holding the env.
    pub(super) fn go_idle(group: &mut Group<E>) {
        group.phase = EnvPhase::Idle;
        group.predict = super::PredictState::None;
        Self::drop_play(group);
    }

    /// Leaves the group ready with nothing to play: more was due to it, and its env is gone.
    pub(super) fn cut_short(group: &mut Group<E>) {
        Self::drop_play(group);
        group.phase = EnvPhase::Ready;
    }

    /// Gives up on the group's play: the env stops it between two ticks, its later ticks are
    /// void, and the env comes back when the play task returns.
    pub(super) fn drop_play(group: &mut Group<E>) {
        group.ahead.clear();
        // A play whose every tick the run consumed is not given up on: its end, error included,
        // is still the run's.
        if let Some(play) = group.play.as_mut().filter(|play| !play.over()) {
            play.dropped = true;
            play.sent.clear();
            play.cancel.cancel();
        }
    }

    /// Puts the tick dispatched with `dispatched` in flight: the next tick of the group's play,
    /// a new play, or a step (preceded by the env's plan when a chunk of an env that chunks
    /// itself starts here).
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn send_tick(
        &mut self,
        gid: usize,
        groups: &mut [Group<E>],
        state: &RouteState,
        env_ops: &mut JoinSet<EnvOutcome<E>>,
        event: &ActionReceivedEvent,
        dispatched: Dispatched,
    ) -> Result<(), RuntimeError> {
        let timeout = self.spec.limits.env_step_timeout;
        let timeout_error = RuntimeError::operation_timeout(
            state.env_id(),
            state.env_component_id(),
            "env.step",
            dispatched.step,
            timeout,
        );
        if let Some(play) = groups[gid].play.as_mut().filter(|play| !play.dropped)
            && let Some(carried) = play.sent.pop_front()
        {
            if carried != dispatched.action {
                return Err(RuntimeError::Protocol(format!(
                    "step {}: the action dispatched is not the one the play carried for it",
                    dispatched.step
                )));
            }
            let rx = play.rx.take().ok_or_else(|| {
                RuntimeError::Protocol("a play's next tick is already awaited".into())
            })?;
            play.pending += 1;
            play.awaited = dispatched.step;
            let generation = play.generation;
            groups[gid].phase = EnvPhase::Stepping;
            let wait = timeout + play.hold;
            spawn_tick_wait(env_ops, gid, generation, rx, wait, timeout_error);
            return Ok(());
        }
        let env_chunk = self.schedule.env_chunk();
        let views = self.lane_views(&groups[gid], state);
        let wanted = self.render_wanted(&groups[gid], state);
        let lane_step = views.first().map_or(0, |view| view.step);
        let block_start = env_chunk > 1
            && lane_step.is_multiple_of(u64::from(env_chunk))
            && !views.iter().any(|view| view.rolling);
        if let Some(stream) = self.stream {
            let width = groups[gid].width().max(1) as u64;
            let frame_bytes = groups[gid].obs_bytes;
            let sizes = PlaySizes {
                reply_budget: stream.budget,
                request_budget: PLAY_REQUEST_BUDGET.min(self.env.request_limit() / 4),
                tick_bytes: TICK_OVERHEAD * width,
                frame_bytes,
                observe_every: stream.observe_every,
                action_bytes: leaf_bytes(&dispatched.action),
                render_every: self.renders.map_or(0, |renders| renders.every_nth),
                render_bytes: frame_bytes.max(RENDER_FLOOR * width),
            };
            let mut max_ticks = MAX_PLAY_TICKS;
            if groups[gid].per_lane.is_empty() && self.needs.transforms_actions.is_some() {
                let ok = self
                    .transform_ahead(
                        &mut groups[gid],
                        event,
                        max_ticks.saturating_sub(1) as usize,
                    )
                    .await;
                max_ticks = max_ticks.min(u32::try_from(ok).unwrap_or(u32::MAX).saturating_add(1));
            }
            if let Some(plan) =
                fit_play(&views, max_ticks, env_chunk, &sizes).filter(|p| p.count > 1)
            {
                return self
                    .start_play(
                        gid,
                        groups,
                        state,
                        env_ops,
                        (dispatched, timeout_error),
                        plan,
                        stream,
                    )
                    .await;
            }
        }
        let plan = if block_start {
            let cap = views.first().and_then(|view| view.cap).unwrap_or(u64::MAX);
            let count = u64::from(env_chunk).min(cap.saturating_sub(lane_step)) as usize;
            if self.needs.transforms_actions.is_some() {
                let more = count.saturating_sub(1);
                if self.transform_ahead(&mut groups[gid], event, more).await < more {
                    let failed = groups[gid].ahead.iter().position(Result::is_err);
                    if let Some(Err(err)) = failed.and_then(|at| groups[gid].ahead.remove(at)) {
                        return Err(err);
                    }
                }
            }
            let mut actions = vec![dispatched.action.clone()];
            actions.extend(self.upcoming(&groups[gid], count.saturating_sub(1))?);
            block_fits(
                count,
                actions.iter().map(|action| leaf_bytes(action)).sum(),
                self.env.request_limit(),
            )?;
            if actions.len() != count {
                return Err(RuntimeError::Protocol(format!(
                    "step {}: the model's chunk left {} actions for the env's chunk of {count} \
                     that starts here, which the env needs before the first is stepped: give \
                     the model a predict_chunk() that returns at least {} actions",
                    dispatched.step,
                    actions.len(),
                    env_chunk + self.schedule.latency(),
                )));
            }
            Some(actions)
        } else {
            None
        };
        let group = &mut groups[gid];
        let env_indices = if group.whole {
            Vec::new()
        } else {
            group.lanes.clone()
        };
        let request = EnvStepRequest {
            action: dispatched.action,
            env_indices: env_indices.clone(),
        };
        let mut env = group
            .env
            .take()
            .expect("group env handle present while ready");
        group.phase = EnvPhase::Stepping;
        let action_step = dispatched.step;
        let request_bytes = dispatched.request_bytes;
        let render_rows = self.render_lanes(&views, &wanted, 0);
        let end_rows = self.end_rows(&views, &wanted);
        let lanes = group.lanes.clone();
        let marks = episode_marks(&views, state.episode_ids_at(&group.positions));
        env_ops.spawn(async move {
            let mut aux = AuxCalls::default();
            let mut rpc = Duration::ZERO;
            let stepped = async {
                if let Some(actions) = plan {
                    let bytes = actions.iter().map(|action| leaf_bytes(action)).sum();
                    let started = Instant::now();
                    env.plan(env_indices, actions).await?;
                    aux.plan = Some((started.elapsed(), bytes));
                }
                let started = Instant::now();
                let step = env.step(request).await?;
                rpc = started.elapsed();
                let ended = end_rows
                    .into_iter()
                    .filter(|row| !render_rows.contains(row) && ends(&step, *row));
                let rows: Vec<usize> = render_rows.iter().copied().chain(ended).collect();
                let mut renders = Vec::new();
                for row in rows {
                    let lane = lanes[row];
                    let (id, step) = &marks[row];
                    if let Some(png) = aux.render(&mut env, lane, (id, step + 1)).await? {
                        renders.push((lane, png));
                    }
                }
                Ok::<_, RuntimeError>((step, renders))
            };
            let result = match tokio::time::timeout(timeout, stepped).await {
                Ok(result) => result.map_err(|err| err.at_step(action_step)),
                Err(_) => Err(timeout_error),
            };
            EnvOutcome::Step {
                group: gid,
                env,
                request_bytes,
                rpc,
                aux,
                result,
            }
        });
        Ok(())
    }

    /// Per row of the group, whether the observer reads renders of the lane's running episode.
    pub(super) fn render_wanted(&self, group: &Group<E>, state: &RouteState) -> Vec<bool> {
        if self.renders.is_none() {
            return vec![false; group.width()];
        }
        state
            .episode_ids_at(&group.positions)
            .iter()
            .map(|id| self.wants_episode(state, id))
            .collect()
    }

    /// Whether the observer reads renders of the running episode `id`: one it was asked about
    /// and did not decline.
    pub(super) fn wants_episode(&self, state: &RouteState, id: &str) -> bool {
        !id.is_empty() && !state.is_surplus(id) && !self.unwanted_renders.contains(id)
    }

    /// The rows of the group's lanes whose observer reads a render after the tick `offset` ticks
    /// from the one about to be dispatched, known before it is played: on the stride, or at the
    /// step cap that ends the lane's episode.
    fn render_lanes(&self, views: &[LaneView], wanted: &[bool], offset: u64) -> Vec<usize> {
        let Some(renders) = self.renders else {
            return Vec::new();
        };
        let every = u64::from(renders.every_nth.max(1));
        let capped = self.episode_step_cap().is_some() && renders.at_episode_end;
        views
            .iter()
            .enumerate()
            .filter(|(row, view)| {
                let tick = view.step + offset + 1;
                wanted.get(*row).copied().unwrap_or(false)
                    && !view.rolling
                    && (tick.is_multiple_of(every) || (capped && view.cap == Some(tick)))
            })
            .map(|(row, _)| row)
            .collect()
    }

    /// The rows whose observer reads the frame of the step that ends the lane's episode, which
    /// only the step's answer tells.
    fn end_rows(&self, views: &[LaneView], wanted: &[bool]) -> Vec<usize> {
        if !self.renders.is_some_and(|renders| renders.at_episode_end) {
            return Vec::new();
        }
        views
            .iter()
            .enumerate()
            .filter(|(row, view)| wanted.get(*row).copied().unwrap_or(false) && !view.rolling)
            .map(|(row, _)| row)
            .collect()
    }

    /// The `count` actions queued after the one just dispatched, transformed when a transform ran
    /// ahead for them.
    fn upcoming(&self, group: &Group<E>, count: usize) -> Result<Vec<Vec<Bytes>>, RuntimeError> {
        let raw = self.peek(group, count)?;
        Ok(raw
            .into_iter()
            .enumerate()
            .map(|(offset, action)| match group.ahead.get(offset) {
                Some(Ok((Some(transformed), _))) => transformed.clone(),
                _ => action,
            })
            .collect())
    }

    #[allow(clippy::too_many_arguments)]
    async fn start_play(
        &mut self,
        gid: usize,
        groups: &mut [Group<E>],
        state: &RouteState,
        env_ops: &mut JoinSet<EnvOutcome<E>>,
        (dispatched, timeout_error): (Dispatched, RuntimeError),
        plan: PlayPlan,
        stream: StreamPlan,
    ) -> Result<(), RuntimeError> {
        let more = plan.count as usize - 1;
        let views = self.lane_views(&groups[gid], state);
        let wanted = self.render_wanted(&groups[gid], state);
        let end_rows: Vec<(usize, u32)> = self
            .end_rows(&views, &wanted)
            .into_iter()
            .map(|row| (row, groups[gid].lanes[row]))
            .collect();
        let marks = episode_marks(&views, state.episode_ids_at(&groups[gid].positions));
        let renders: Vec<(u32, Vec<u32>)> = (0..plan.count)
            .filter_map(|offset| {
                let rows = self.render_lanes(&views, &wanted, u64::from(offset));
                (!rows.is_empty()).then(|| {
                    (
                        offset,
                        rows.iter().map(|&row| groups[gid].lanes[row]).collect(),
                    )
                })
            })
            .collect();
        let mut actions = vec![dispatched.action];
        actions.extend(self.upcoming(&groups[gid], more)?);
        let request_bytes = actions.iter().map(|action| leaf_bytes(action)).sum();
        let group = &mut groups[gid];
        let env_indices = if group.whole {
            Vec::new()
        } else {
            group.lanes.clone()
        };
        let request = EnvPlayRequest {
            env_indices,
            start: group.since_reset,
            actions: actions.clone(),
            observe_every: stream.observe_every,
            observe_at: plan.observe_at,
            renders,
            max_hold: self.max_hold(),
            max_reply_bytes: REPLY_BYTES,
        };
        let (tx, rx) = mpsc::unbounded_channel();
        if let Some(transport) = self.transport.as_mut() {
            transport.plays += 1;
        }
        group.play_generation += 1;
        let generation = group.play_generation;
        let cancel = CancellationToken::new();
        group.play = Some(Play {
            generation,
            rx: None,
            sent: actions.into_iter().skip(1).collect(),
            pending: 1,
            done: None,
            returned: false,
            drained: false,
            dropped: false,
            cancel: cancel.clone(),
            started: Instant::now(),
            request_bytes,
            delivered: (0, 0),
            applied: 0,
            awaited: dispatched.step,
            hold: self.max_hold(),
            rpc: None,
        });
        let mut env = group
            .env
            .take()
            .expect("group env handle present while ready");
        group.phase = EnvPhase::Stepping;
        env_ops.spawn(async move {
            let (inner, mut arriving) = mpsc::unbounded_channel::<RuntimeEnvTick>();
            // A tick that ends an episode whose frame is read waits for that frame, taken once
            // the play has stopped on it and before anything else reaches the env.
            let delivering = async {
                let (mut ticks, mut bytes) = (0_u32, 0_u64);
                let mut held = Vec::new();
                while let Some(tick) = arriving.recv().await {
                    ticks += 1;
                    bytes += tick_bytes(&tick);
                    if !held.is_empty() || !unrendered_ends(&tick, &end_rows).is_empty() {
                        held.push(tick);
                    } else {
                        let _ = tx.send(tick);
                    }
                }
                ((ticks, bytes), held)
            };
            let playing = async {
                let started = Instant::now();
                let result = tokio::select! {
                    result = env.play(request, inner) => result,
                    () = cancel.cancelled() => Err(RuntimeError::Protocol("the play was cancelled".into())),
                };
                (result, started.elapsed())
            };
            let ((mut result, rpc), (delivered, mut held)) = tokio::join!(playing, delivering);
            let mut aux = AuxCalls::default();
            if let Some(ended) = held.first_mut()
                && result.is_ok()
            {
                let rendering = async {
                    for (row, lane) in unrendered_ends(ended, &end_rows) {
                        let (id, step) = &marks[row];
                        let tick = step + u64::from(ended.offset) + 1;
                        if let Some(png) = aux.render(&mut env, lane, (id, tick)).await? {
                            ended.renders.push((lane, png));
                        }
                    }
                    Ok::<_, RuntimeError>(())
                };
                let rendered = tokio::select! {
                    rendered = rendering => rendered,
                    () = cancel.cancelled() => Err(RuntimeError::Protocol("the play was cancelled".into())),
                };
                if let Err(err) = rendered {
                    result = Err(err);
                    held.clear();
                }
            }
            for tick in held {
                let _ = tx.send(tick);
            }
            EnvOutcome::PlayEnd {
                group: gid,
                generation,
                env,
                rpc,
                delivered,
                aux,
                result,
            }
        });
        let wait = self.spec.limits.env_step_timeout + self.max_hold();
        spawn_tick_wait(env_ops, gid, generation, rx, wait, timeout_error);
        Ok(())
    }

    /// Applies a tick that arrived for group `gid`'s play.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn on_tick(
        &mut self,
        gid: usize,
        generation: u64,
        rx: mpsc::UnboundedReceiver<RuntimeEnvTick>,
        tick: Result<Option<RuntimeEnvTick>, RuntimeError>,
        groups: &mut [Group<E>],
        state: &mut RouteState,
        env_ops: &mut JoinSet<EnvOutcome<E>>,
        telemetry: &Arc<Mutex<Aggregator>>,
    ) -> Result<(), RuntimeError> {
        let Some(play) = groups[gid]
            .play
            .as_mut()
            .filter(|play| play.generation == generation && !play.dropped)
        else {
            return Ok(());
        };
        play.rx = Some(rx);
        play.pending = play.pending.saturating_sub(1);
        let tick = match tick {
            Ok(Some(tick)) => tick,
            Ok(None) => {
                play.drained = true;
                return match play.done.take() {
                    Some(done) => Err(early_end(done, play.applied, play.awaited)),
                    None => Ok(()),
                };
            }
            Err(err) => return Err(err),
        };
        play.applied += 1;
        if let Some(transport) = self.transport.as_mut() {
            transport.played_ticks += 1;
        }
        let ended = tick
            .step
            .terminated
            .iter()
            .chain(&tick.step.truncated)
            .any(|&done| done);
        if ended {
            play.sent.clear();
        }
        record_peer(
            telemetry,
            SRC_STEP,
            PeerReport {
                endpoint_total_ns: tick.step.endpoint_total_ns,
                phases: tick.step.phases,
                group_size: None,
            },
        );
        let took = Duration::from_nanos(tick.step.endpoint_total_ns.unwrap_or(0));
        let observed = tick.observed;
        let result = self
            .apply(
                gid,
                groups,
                state,
                env_ops,
                telemetry,
                (tick.step, tick.renders),
                took,
                observed,
            )
            .await;
        let failed = groups[gid]
            .play
            .as_mut()
            .filter(|play| play.generation == generation && !play.dropped && play.over())
            .and_then(|play| match play.done.take() {
                Some(Err(err)) => Some(err.at_step(play.awaited)),
                done => {
                    play.done = done;
                    None
                }
            });
        self.retire_play(gid, groups, telemetry);
        match failed {
            Some(err) => Err(err),
            None => result,
        }
    }

    /// Takes back the env a play held, and starts the reset that waited for it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn on_play_end(
        &mut self,
        gid: usize,
        generation: u64,
        env: E,
        rpc: Duration,
        delivered: (u32, u64),
        result: Result<PlayEnded, RuntimeError>,
        groups: &mut [Group<E>],
        env_ops: &mut JoinSet<EnvOutcome<E>>,
        telemetry: &Arc<Mutex<Aggregator>>,
    ) -> Result<(), RuntimeError> {
        let group = &mut groups[gid];
        group.env = Some(env);
        // The play's own ticks come first, but no other lane sends anything meanwhile.
        self.env_gone |= matches!(&result, Err(error) if error.is_env_gone());
        let mut failed = None;
        if let Some(play) = group
            .play
            .as_mut()
            .filter(|play| play.generation == generation)
        {
            play.returned = true;
            play.rpc = Some(rpc);
            play.delivered = delivered;
        }
        if let Some(play) = group
            .play
            .as_mut()
            .filter(|play| play.generation == generation && !play.dropped)
        {
            if play.drained {
                failed = Some(early_end(result, play.applied, play.awaited));
            } else if play.over()
                && let Err(err) = result
            {
                failed = Some(err.at_step(play.awaited));
            } else {
                play.done = Some(result);
            }
        } else if let Err(error) = result
            && error.is_env_gone()
        {
            self.gone_with.get_or_insert(error);
        }
        self.retire_play(gid, groups, telemetry);
        if let Some(err) = failed {
            return Err(err);
        }
        if let Some(reset) = groups[gid].deferred_reset.take() {
            if self.env_gone {
                groups[gid].pending_start = None;
                Self::cut_short(&mut groups[gid]);
            } else {
                self.spawn_reset(gid, groups, env_ops, reset);
            }
        }
        Ok(())
    }

    /// Forgets the group's play once the env is back and no tick of it is awaited, recording
    /// the play's round trip and bytes.
    pub(super) fn retire_play(
        &mut self,
        gid: usize,
        groups: &mut [Group<E>],
        telemetry: &Arc<Mutex<Aggregator>>,
    ) {
        let group = &mut groups[gid];
        let finished = group
            .play
            .as_ref()
            .is_some_and(|play| play.returned && play.over());
        if !finished {
            return;
        }
        let Some(play) = group.play.take() else {
            return;
        };
        if let Some(Err(error)) = play.done
            && error.is_env_gone()
        {
            self.gone_with.get_or_insert(error);
        }
        record_op(
            telemetry,
            SRC_PLAY,
            play.rpc.unwrap_or_else(|| play.started.elapsed()),
            PeerReport {
                endpoint_total_ns: None,
                phases: crate::timing::EndpointPhases::default(),
                group_size: None,
            },
            play.request_bytes,
            play.delivered.1,
        );
        super::telemetry::record_play_ticks(
            telemetry,
            u64::from(play.applied),
            u64::from(play.delivered.0),
        );
    }
}

/// Why a play's stream ended before the tick the driver waited for.
fn early_end(done: Result<PlayEnded, RuntimeError>, applied: u32, awaited: i64) -> RuntimeError {
    match done {
        Err(err) => err.at_step(awaited),
        Ok(end) => RuntimeError::Protocol(format!(
            "the env ended a play after {} ticks ({}), and the driver applied {applied} and \
             waited for another",
            end.played,
            match end.stop {
                PlayStop::NotContinuous =>
                    "its start was not where the env's lanes were".to_string(),
                stop => format!("{stop:?}"),
            }
        )),
    }
}

fn spawn_tick_wait<E: Send + 'static>(
    env_ops: &mut JoinSet<EnvOutcome<E>>,
    gid: usize,
    generation: u64,
    mut rx: mpsc::UnboundedReceiver<RuntimeEnvTick>,
    timeout: Duration,
    timeout_error: RuntimeError,
) {
    env_ops.spawn(async move {
        let tick = match tokio::time::timeout(timeout, rx.recv()).await {
            Ok(tick) => Ok(tick),
            Err(_) => Err(timeout_error),
        };
        EnvOutcome::Tick {
            group: gid,
            generation,
            rx,
            tick,
        }
    });
}

/// Whether `step` ended the episode of the lane in `row`.
fn ends(step: &super::RuntimeEnvStep, row: usize) -> bool {
    step.terminated.get(row).copied().unwrap_or(false)
        || step.truncated.get(row).copied().unwrap_or(false)
}

/// The rows of `end_rows`, `(row, lane)`, whose episode `tick` ended and which it carries no
/// frame of.
fn unrendered_ends(tick: &RuntimeEnvTick, end_rows: &[(usize, u32)]) -> Vec<(usize, u32)> {
    end_rows
        .iter()
        .filter(|(row, lane)| {
            ends(&tick.step, *row) && !tick.renders.iter().any(|(done, _)| done == lane)
        })
        .copied()
        .collect()
}

/// Per row, the lane's running episode and the ticks it has played, which a missed frame names.
fn episode_marks(views: &[LaneView], ids: Vec<String>) -> Vec<(String, u64)> {
    ids.into_iter()
        .enumerate()
        .map(|(row, id)| {
            let step = views.get(row).or(views.first()).map_or(0, |view| view.step);
            (id, step)
        })
        .collect()
}

/// The payload bytes a played tick delivered: its observation's leaves, 10 bytes per lane of
/// reward and flags, and its renders.
fn tick_bytes(tick: &RuntimeEnvTick) -> u64 {
    leaf_bytes(&tick.step.observation)
        + tick.step.rewards.len() as u64 * 10
        + tick
            .renders
            .iter()
            .map(|(_, png)| png.len() as u64)
            .sum::<u64>()
}

/// Refuses, before it is sent, an env's chunk of `count` actions whose plan, `bytes` long, is
/// more than one request may carry, `limit`.
fn block_fits(count: usize, bytes: u64, limit: u64) -> Result<(), RuntimeError> {
    if bytes <= limit {
        return Ok(());
    }
    Err(RuntimeError::InvalidSpec(format!(
        "the env takes its chunk of {count} actions in one plan, {bytes} bytes, more than one \
         request may carry ({limit} bytes): give the env a smaller chunk or smaller \
         actions"
    )))
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_chunk_too_big_for_one_request_is_refused_naming_its_size_and_the_limit() {
        assert!(super::block_fits(16, 64 << 20, 64 << 20).is_ok());
        let refused = super::block_fits(16, 80 << 20, 64 << 20)
            .unwrap_err()
            .to_string();
        assert!(
            refused.contains("16 actions") && refused.contains("83886080 bytes"),
            "{refused}"
        );
        assert!(refused.contains("67108864 bytes"), "{refused}");
    }
}
