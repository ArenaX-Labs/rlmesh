//! The env side of the Gym path: a served env behind the lockstep
//! exchange, on native values.
//!
//! - **Reward width.** Gym rewards are `f64` and the Gym path sends `f64 [N]` so they stay
//!   bit-exact; readers take `f32 [N]` or `f64 [N]` by length.
//! - **Info.** `info_json` always carries the env's `info` ([`mod@crate::lockstep::meta_json`]);
//!   empty means unset.
//! - **Episode ids.** A driver numbers its episodes (1, 2, ...) in `LockstepReset.episode_ids`; a
//!   `LockstepStep` has no id field and a reply's `episode_ids` stays empty.

use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use rlmesh_session::wire::timing::ns;
use rlmesh_session::wire::{
    EndpointTiming, LockstepPlan, LockstepPlay, LockstepReply, LockstepReset, LockstepStep,
    LockstepTicks, PartValues, PlayEnd, PlayStop, TickParts, TickRender,
};
use rlmesh_spaces::leaves::{decode_leaf_slab, encode_leaf_slab};
use rlmesh_spaces::{EnvContract, MetaMap, SpaceSpec, SpaceValue};
use tokio_util::sync::CancellationToken;

use crate::lockstep::error::GymError;
use crate::lockstep::exchange::{LockstepHandler, Request, TickOut};
use crate::lockstep::map::{self, GymMap, Side};
use crate::lockstep::meta_json;
use crate::lockstep::record::Tee;
use crate::{EnvironmentError, ErrorCode};

/// A reset's answer: one observation per lane reset, and the info.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reset {
    /// One observation per lane.
    pub observations: Vec<SpaceValue>,
    /// The info.
    pub info: Option<MetaMap>,
}

/// A step's answer, one entry per lane stepped.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Step {
    /// One observation per lane.
    pub observations: Vec<SpaceValue>,
    /// One reward per lane.
    pub rewards: Vec<f64>,
    /// Per-lane `terminated`.
    pub terminated: Vec<bool>,
    /// Per-lane `truncated`.
    pub truncated: Vec<bool>,
    /// The info.
    pub info: Option<MetaMap>,
}

/// An env as the lockstep path serves it. `lanes` names lanes by index
/// (empty: every lane); a reset's `seeds` are positional to them.
#[async_trait]
pub trait Served: Send + Sync + 'static {
    /// The contract, its `num_envs` the env's lane count.
    fn contract(&self) -> EnvContract;

    /// Whether lanes reset and step individually (v1's `subset_step`).
    fn subset_step(&self) -> bool;

    /// Resets `lanes`.
    async fn reset(
        &self,
        lanes: &[u32],
        seeds: Vec<i64>,
        options: Option<MetaMap>,
    ) -> Result<Reset, EnvironmentError>;

    /// Steps `lanes` with one action each.
    ///
    /// In a play, a step that holds its thread delays no tick before it
    /// ([`Served::steps_off_runtime`]). A step answering a single tick runs on the async
    /// runtime's worker that asked for it: one that holds its thread holds that worker until it
    /// returns.
    async fn step(&self, lanes: &[u32], actions: Vec<SpaceValue>)
    -> Result<Step, EnvironmentError>;

    /// Whether `step` and `plan` run on threads of the env's own rather than on the async
    /// runtime's workers. A play runs the steps and plans of an env that says no on a blocking
    /// thread, so one that holds its thread never keeps the play from sending the ticks before
    /// it; an env that says yes and then blocks a worker inside one can delay them.
    fn steps_off_runtime(&self) -> bool {
        false
    }

    /// Hands it, before its first call, what fires when its server is told to stop: an env whose
    /// calls wait for a thread of their own looks at it there, and fails one that comes too late
    /// with [`GymError::Stopped`]'s text.
    fn stopped_by(&self, stop: CancellationToken) {
        let _ = stop;
    }

    /// Lane `lane`'s frame as PNG bytes, if it has one.
    async fn render(&self, lane: u32) -> Result<Option<Vec<u8>>, EnvironmentError>;

    /// Hands `lanes` their next actions before the first of them is stepped: `actions[k]` holds
    /// one action per lane for the k-th step. By default the env takes none.
    async fn plan(
        &self,
        lanes: &[u32],
        actions: Vec<Vec<SpaceValue>>,
    ) -> Result<(), EnvironmentError> {
        let _ = (lanes, actions);
        Ok(())
    }

    /// Closes the env.
    async fn close(&self) -> Result<(), EnvironmentError>;
}

pub(crate) fn tagged(side: &Side, slabs: Vec<Bytes>) -> Vec<PartValues> {
    side.parts
        .iter()
        .zip(slabs)
        .map(|(part, payload)| PartValues {
            channel: part.spec.channel,
            payload,
        })
        .collect()
}

pub(crate) fn ordered(side: &Side, values: &[PartValues]) -> Result<Vec<Bytes>, GymError> {
    side.parts
        .iter()
        .map(|part| {
            values
                .iter()
                .find(|v| v.channel == part.spec.channel)
                .map(|v| v.payload.clone())
                .ok_or_else(|| GymError::Malformed(format!("no slab for part {}", part.spec.path)))
        })
        .collect()
}

fn rewards_bytes(rewards: &[f64], lanes: usize) -> Bytes {
    let mut out = Vec::with_capacity(lanes * 8);
    for lane in 0..lanes {
        out.extend_from_slice(&rewards.get(lane).copied().unwrap_or(0.0).to_le_bytes());
    }
    Bytes::from(out)
}

fn mask(flags: &[bool], lanes: usize) -> Bytes {
    let mut out = vec![0_u8; lanes];
    for (lane, flag) in flags.iter().take(lanes).enumerate() {
        out[lane] = u8::from(*flag);
    }
    Bytes::from(out)
}

fn refused(code: ErrorCode, message: String) -> GymError {
    GymError::env(code, message, true)
}

/// The env side: a served env answering lockstep requests.
pub struct GymEnv {
    env: Arc<dyn Served>,
    map: GymMap,
    num_envs: usize,
    tee: Option<Tee>,
    lanes: Arc<std::sync::Mutex<Vec<LaneTicks>>>,
    chunk: usize,
    off_runtime: bool,
    stop: CancellationToken,
}

/// One lane's count, as plays are checked against it.
#[derive(Clone, Copy, Debug, Default)]
struct LaneTicks {
    /// Ticks played since the lane's last reset request.
    played: u64,
    /// Ticks of the lane's running episode.
    episode: u64,
    /// The lane's last tick ended its episode, and no step or reset followed.
    ended: bool,
    /// A step, reset or plan of the lane panicked or was lost before it ended: its state is
    /// unknown, and every later call on it is refused.
    failed: bool,
    /// A render of the lane's running episode in a play failed, and was warned about.
    render_warned: bool,
}

/// Counts a step of the lanes at `picked` that ended the episodes of the rows in `done`.
fn note_step(lanes: &std::sync::Mutex<Vec<LaneTicks>>, picked: &[usize], done: &[bool]) {
    let mut ticks = lanes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for (row, &lane) in picked.iter().enumerate() {
        if let Some(lane) = ticks.get_mut(lane) {
            lane.played += 1;
            if lane.ended {
                lane.episode = 0;
                lane.render_warned = false;
            } else {
                lane.episode += 1;
            }
            lane.ended = done.get(row).copied().unwrap_or(false);
        }
    }
}

/// Which of a step's `lanes` rows ended their episode.
fn done_rows(step: &Step, lanes: usize) -> Vec<bool> {
    (0..lanes)
        .map(|row| {
            step.terminated.get(row).copied().unwrap_or(false)
                || step.truncated.get(row).copied().unwrap_or(false)
        })
        .collect()
}

/// Marks the lanes at `picked` failed.
fn fail(lanes: &std::sync::Mutex<Vec<LaneTicks>>, picked: &[usize]) {
    let mut ticks = lanes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for &lane in picked {
        if let Some(lane) = ticks.get_mut(lane) {
            lane.failed = true;
        }
    }
}

/// `call`, its panic caught: nothing beside the call's own state is held while it runs.
fn unwound<F: std::future::Future>(
    call: F,
) -> futures::future::CatchUnwind<std::panic::AssertUnwindSafe<F>> {
    futures::FutureExt::catch_unwind(std::panic::AssertUnwindSafe(call))
}

fn lost(why: String) -> EnvironmentError {
    EnvironmentError {
        code: ErrorCode::Internal,
        message: format!("the env's call {why}"),
        is_recoverable: false,
        class: None,
    }
}

fn panic_text(panic: &(dyn std::any::Any + Send)) -> String {
    panic
        .downcast_ref::<&str>()
        .map(|text| (*text).to_string())
        .or_else(|| panic.downcast_ref::<String>().cloned())
        .unwrap_or_default()
}

/// How long a played tick waits to be sent at most when the driver names no bound.
const HOLD: std::time::Duration = std::time::Duration::from_millis(10);
/// The most bytes a reply holds when the driver names no bound.
const REPLY_BYTES: usize = 4 << 20;

impl GymEnv {
    /// Serves `env` with `map` (channels bound).
    pub fn new(env: Arc<dyn Served>, map: GymMap) -> Self {
        let num_envs = (map.info.contract.num_envs as usize).max(1);
        Self {
            num_envs,
            tee: None,
            lanes: Arc::new(std::sync::Mutex::new(vec![LaneTicks::default(); num_envs])),
            chunk: crate::clock::declared_env_chunk(&map.info.contract).unwrap_or(1) as usize,
            off_runtime: env.steps_off_runtime(),
            stop: CancellationToken::new(),
            env,
            map,
        }
    }

    /// Once `stop` has fired, no reset, step or plan reaches the env, nor another tick of a
    /// play: each fails with [`GymError::Stopped`].
    #[must_use]
    pub fn stopped_by(mut self, stop: CancellationToken) -> Self {
        self.env.stopped_by(stop.clone());
        self.stop = stop;
        self
    }

    /// Tees every request and reply into a recording.
    #[must_use]
    pub fn with_tee(mut self, tee: Tee) -> Self {
        self.tee = Some(tee);
        self
    }

    /// The map it serves.
    pub fn map(&self) -> &GymMap {
        &self.map
    }

    fn space(spec: &Option<SpaceSpec>) -> Result<&SpaceSpec, GymError> {
        spec.as_ref()
            .ok_or_else(|| GymError::Map("the env has no space".into()))
    }

    fn width(&self, op: &str, lanes: &[u32], seeds: usize) -> Result<usize, GymError> {
        if lanes.is_empty() {
            return Ok(self.num_envs);
        }
        if !self.env.subset_step() {
            return Err(refused(
                ErrorCode::Unsupported,
                match op {
                    "partial reset" => "partial reset (ResetRequest.env_indices) is not supported \
                                        by this environment"
                        .into(),
                    _ => "subset stepping (StepRequest.env_indices) is not supported by this \
                          environment"
                        .into(),
                },
            ));
        }
        if seeds != 0 && seeds != lanes.len() {
            return Err(refused(
                ErrorCode::InvalidAction,
                format!(
                    "{op}: seeds length {seeds} does not match env_indices length {} (provide \
                     one seed per reset lane, or none)",
                    lanes.len()
                ),
            ));
        }
        let mut seen = std::collections::HashSet::with_capacity(lanes.len());
        for &lane in lanes {
            if lane as usize >= self.num_envs {
                return Err(refused(
                    ErrorCode::InvalidAction,
                    format!(
                        "{op}: env_index {lane} out of range for num_envs {}",
                        self.num_envs
                    ),
                ));
            }
            if !seen.insert(lane) {
                return Err(refused(
                    ErrorCode::InvalidAction,
                    format!("{op}: duplicate env_index {lane}"),
                ));
            }
        }
        Ok(lanes.len())
    }

    fn observations(&self, values: &[SpaceValue], lanes: usize) -> Result<Vec<Bytes>, GymError> {
        let space = Self::space(&self.map.info.contract.observation_space)?;
        let leaves = encode_leaf_slab(values, space)
            .map_err(|e| GymError::env(ErrorCode::Internal, e.to_string(), false))?;
        map::pack(&self.map.observation, &leaves, lanes)
    }

    fn ticks(&self) -> std::sync::MutexGuard<'_, Vec<LaneTicks>> {
        self.lanes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn picked(&self, lanes: &[u32]) -> Vec<usize> {
        if lanes.is_empty() {
            (0..self.num_envs).collect()
        } else {
            lanes.iter().map(|&lane| lane as usize).collect()
        }
    }

    /// Notes that the env failed to render `lane` in a play, which leaves the lane out of the
    /// tick's renders, warning once per episode of the lane.
    fn missed_frame(&self, lane: u32, failure: &EnvironmentError) {
        let mut ticks = self.ticks();
        let Some(state) = ticks.get_mut(lane as usize) else {
            return;
        };
        if std::mem::replace(&mut state.render_warned, true) {
            return;
        }
        let tick = state.episode;
        drop(ticks);
        tracing::warn!(
            lane,
            tick,
            "the environment failed to render lane {lane} at tick {tick} of its episode in a \
             play: {failure}. The play goes on without that frame and does not warn again for \
             this episode."
        );
    }

    /// `lanes` (empty: every lane) were reset.
    fn note_reset(&self, lanes: &[u32]) {
        let mut ticks = self.ticks();
        for lane in self.picked(lanes) {
            if let Some(lane) = ticks.get_mut(lane) {
                *lane = LaneTicks {
                    failed: lane.failed,
                    ..LaneTicks::default()
                };
            }
        }
    }

    /// Refuses a call on `lanes` (empty: every lane) when one of them failed.
    fn refuse_failed(&self, lanes: &[u32]) -> Result<(), GymError> {
        let ticks = self.ticks();
        let failed = if lanes.is_empty() {
            ticks.iter().position(|lane| lane.failed)
        } else {
            lanes
                .iter()
                .map(|&lane| lane as usize)
                .find(|&lane| ticks.get(lane).is_some_and(|lane| lane.failed))
        };
        match failed {
            Some(lane) => Err(GymError::Closed(format!(
                "a step, reset or plan of lane {lane} panicked or was lost before it ended, so \
                 its state is unknown: serve the env again"
            ))),
            None => Ok(()),
        }
    }

    fn failed(&self, failure: EnvironmentError) -> GymError {
        match self.stop.is_cancelled() && failure.message == GymError::Stopped.to_string() {
            true => GymError::Stopped,
            false => GymError::Env(failure),
        }
    }

    fn refuse_stopped(&self) -> Result<(), GymError> {
        match self.stop.is_cancelled() {
            true => Err(GymError::Stopped),
            false => Ok(()),
        }
    }

    /// Runs a played env call of the lanes at `picked` to its end whatever becomes of its play:
    /// on a task of its own, or on a blocking thread when the env's calls run on the runtime's
    /// workers. A call that panics or is lost fails those lanes before its result is read.
    fn played<T: Send + 'static>(
        &self,
        picked: Vec<usize>,
        call: impl std::future::Future<Output = Result<T, EnvironmentError>> + Send + 'static,
    ) -> impl std::future::Future<Output = Result<T, EnvironmentError>> + Send + 'static {
        let lanes = Arc::clone(&self.lanes);
        let guarded = {
            let lanes = Arc::clone(&lanes);
            let picked = picked.clone();
            async move {
                match futures::FutureExt::catch_unwind(std::panic::AssertUnwindSafe(call)).await {
                    Ok(result) => result,
                    Err(panic) => {
                        fail(&lanes, &picked);
                        Err(lost(format!("panicked: {}", panic_text(panic.as_ref()))))
                    }
                }
            }
        };
        let task = if self.off_runtime {
            tokio::spawn(guarded)
        } else {
            let runtime = tokio::runtime::Handle::current();
            tokio::task::spawn_blocking(move || runtime.block_on(guarded))
        };
        async move {
            task.await.unwrap_or_else(|err| {
                fail(&lanes, &picked);
                Err(lost(err.to_string()))
            })
        }
    }

    /// Fails `lanes` (empty: every lane) after a single-tick call of them panicked, and answers
    /// with the panic.
    fn panicked(
        &self,
        lanes: &[u32],
        panic: Box<dyn std::any::Any + Send>,
    ) -> Result<LockstepReply, GymError> {
        fail(&self.lanes, &self.picked(lanes));
        Err(GymError::Env(lost(format!(
            "panicked: {}",
            panic_text(panic.as_ref())
        ))))
    }

    /// `lanes` (empty: every lane) played one tick, row `k` ending its episode when `done[k]`.
    /// A tick after an ended one is the env's own reset of that lane: its episode starts again.
    fn note_step(&self, lanes: &[u32], done: &[bool]) {
        note_step(&self.lanes, &self.picked(lanes), done);
    }

    /// Whether a play of `lanes` from `start` continues them: their count is there, none ended
    /// its episode on its last tick, and the play starts on one of the env's chunk boundaries.
    fn continues(&self, lanes: &[u32], start: u64) -> bool {
        let ticks = self.ticks();
        self.picked(lanes).into_iter().all(|lane| {
            ticks.get(lane).is_some_and(|state| {
                state.played == start
                    && !state.ended
                    && state.episode.is_multiple_of(self.chunk.max(1) as u64)
            })
        })
    }

    /// The tick of the episode the first of `lanes` is at.
    fn episode_tick(&self, lanes: &[u32]) -> u64 {
        let first = self.picked(lanes).first().copied().unwrap_or(0);
        self.ticks().get(first).map_or(0, |lane| lane.episode)
    }

    /// `count × lanes` command rows, one action per lane per tick.
    fn actions(
        &self,
        commands: &[PartValues],
        count: usize,
        lanes: usize,
    ) -> Result<Vec<Vec<SpaceValue>>, GymError> {
        let rows = count * lanes;
        let leaves = map::unpack(
            &self.map.action,
            &ordered(&self.map.action, commands)?,
            rows,
        )?;
        let space = Self::space(&self.map.info.contract.action_space)?;
        let mut values = decode_leaf_slab(&leaves, space, rows)
            .map_err(|e| GymError::env(ErrorCode::InvalidAction, e.to_string(), true))?
            .into_iter();
        Ok((0..count)
            .map(|_| values.by_ref().take(lanes).collect())
            .collect())
    }

    async fn plan_ahead(&self, plan: LockstepPlan) -> Result<(), GymError> {
        let lanes = self.width("subset step", &plan.lanes, 0)?;
        self.refuse_failed(&plan.lanes)?;
        let chunk = self.chunk.max(1) as u64;
        let off = {
            let ticks = self.ticks();
            self.picked(&plan.lanes)
                .into_iter()
                .filter_map(|lane| ticks.get(lane).map(|ticks| ticks.episode))
                .find(|tick| !tick.is_multiple_of(chunk))
        };
        if plan.count == 0 || u64::from(plan.count) > chunk || off.is_some() {
            return Err(refused(
                ErrorCode::InvalidAction,
                format!(
                    "a plan of {} actions{}: this env takes one chunk of at most {chunk} at a \
                     time, for lanes whose episodes are all at a multiple of {chunk}",
                    plan.count,
                    off.map(|tick| format!(" for a lane at tick {tick} of its episode"))
                        .unwrap_or_default()
                ),
            ));
        }
        let actions = self.actions(&plan.commands, plan.count as usize, lanes)?;
        self.refuse_stopped()?;
        self.env
            .plan(&plan.lanes, actions)
            .await
            .map_err(|err| self.failed(err))
    }

    async fn play_ticks(
        &self,
        play: LockstepPlay,
        out: &mut (dyn TickOut + '_),
        cancel: &CancellationToken,
    ) -> Result<LockstepTicks, GymError> {
        let lanes = self.width("subset step", &play.lanes, 0)?;
        self.refuse_failed(&play.lanes)?;
        let picked = self.picked(&play.lanes);
        if let Some(lane) = play
            .renders
            .iter()
            .flat_map(|ask| &ask.lanes)
            .find(|&&lane| !picked.contains(&(lane as usize)))
        {
            return Err(refused(
                ErrorCode::InvalidAction,
                format!("a play renders lane {lane}, which it does not play"),
            ));
        }
        if !self.continues(&play.lanes, play.start) {
            return Ok(LockstepTicks {
                end: Some(PlayEnd {
                    played: 0,
                    stop: PlayStop::NotContinuous,
                }),
                ..LockstepTicks::default()
            });
        }
        let hold = match play.max_hold_us {
            0 => HOLD,
            us => std::time::Duration::from_micros(u64::from(us)),
        };
        let max_bytes = match play.max_reply_bytes {
            0 => REPLY_BYTES,
            bytes => bytes as usize,
        };
        let decoded = std::time::Instant::now();
        let count = play.count as usize;
        let mut actions = self.actions(&play.commands, count, lanes)?;
        let mut decode_ns = ns(decoded.elapsed());
        let mut batch = Batch::new(0);
        for offset in 0..count {
            if cancel.is_cancelled() {
                return Err(GymError::Closed("the play was cancelled".into()));
            }
            if batch.held_past(hold) {
                batch.flush(out)?;
            }
            let tick = offset as u32;
            let started = std::time::Instant::now();
            let mut plan_ns = None;
            let chunk = self.chunk.max(1);
            if chunk > 1 && self.episode_tick(&play.lanes).is_multiple_of(chunk as u64) {
                batch.unless(self.refuse_stopped(), out)?;
                let block = actions[offset..count.min(offset + chunk)].to_vec();
                let planned = std::time::Instant::now();
                let env = Arc::clone(&self.env);
                let planning = play.lanes.clone();
                let task = self.played(
                    picked.clone(),
                    async move { env.plan(&planning, block).await },
                );
                let result = batch.hold(hold, out, task).await;
                if let Some(err) = batch.failed.take() {
                    return Err(err);
                }
                if let Err(err) = result {
                    batch.flush(out)?;
                    return Err(self.failed(err));
                }
                plan_ns = ns(planned.elapsed());
            }
            batch.unless(self.refuse_stopped(), out)?;
            let called = std::time::Instant::now();
            let stepping = {
                let env = Arc::clone(&self.env);
                let ticks = Arc::clone(&self.lanes);
                let counted = picked.clone();
                let named = play.lanes.clone();
                let action = std::mem::take(&mut actions[offset]);
                // The count runs with the step: a play given up on mid-step still counts it.
                self.played(picked.clone(), async move {
                    let step = env.step(&named, action).await?;
                    note_step(&ticks, &counted, &done_rows(&step, counted.len()));
                    Ok(step)
                })
            };
            let stepped = batch.hold(hold, out, stepping).await;
            let completed = tokio::time::Instant::now();
            let step = match stepped {
                Ok(step) => step,
                Err(err) => {
                    if let Some(lost) = batch.failed.take() {
                        return Err(lost);
                    }
                    batch.flush(out)?;
                    return Err(self.failed(err));
                }
            };
            let user_ns = ns(called.elapsed()).map(|user| user + plan_ns.unwrap_or(0));
            let done = done_rows(&step, lanes);
            if let Some(err) = batch.failed.take() {
                return Err(err);
            }
            let ended = done.iter().any(|&d| d);
            let last = ended || offset + 1 == count;
            if play.renders.iter().any(|ask| ask.tick == tick) {
                batch.flush(out)?;
            }
            let encoded = std::time::Instant::now();
            let staging = self.stage(&play, &step, tick, last, lanes);
            let staged = batch.hold(hold, out, staging).await;
            if let Some(err) = batch.failed.take() {
                return Err(err);
            }
            let staged = match staged {
                Ok(staged) => staged,
                Err(err) => {
                    batch.flush(out)?;
                    return Err(err);
                }
            };
            let info = meta_json::optional_to_json(step.info.as_ref());
            batch.push(
                &step,
                lanes,
                info,
                EndpointTiming {
                    total_ns: ns(started.elapsed()).map(|t| t + decode_ns.unwrap_or(0)),
                    decode_ns: decode_ns.take(),
                    user_ns,
                    encode_ns: ns(encoded.elapsed()),
                    ..EndpointTiming::default()
                },
                staged,
                completed,
            );
            if last {
                return Ok(batch.finish(
                    offset as u32 + 1,
                    if ended {
                        PlayStop::EpisodeEnd
                    } else {
                        PlayStop::Count
                    },
                ));
            }
            let waited_on = play.observe_at.binary_search(&tick).is_ok()
                || play.renders.iter().any(|ask| ask.tick == tick);
            if waited_on || batch.bytes >= max_bytes {
                batch.flush(out)?;
            }
        }
        Err(GymError::Malformed("a play of no ticks".into()))
    }

    /// One tick's observation and renders, as the play asks, before any of it is committed.
    async fn stage(
        &self,
        play: &LockstepPlay,
        step: &Step,
        tick: u32,
        last: bool,
        lanes: usize,
    ) -> Result<Staged, GymError> {
        let mut staged = Staged::default();
        if play.observe_every
            || (last && play.observe_stop)
            || play.observe_at.binary_search(&tick).is_ok()
        {
            let parts = tagged(
                &self.map.observation,
                self.observations(&step.observations, lanes)?,
            );
            staged.bytes += parts.iter().map(|part| part.payload.len()).sum::<usize>();
            staged.observation = Some(TickParts { tick, parts });
        }
        for ask in play.renders.iter().filter(|ask| ask.tick == tick) {
            for &lane in &ask.lanes {
                let frame = match self.env.render(lane).await {
                    Ok(frame) => frame,
                    Err(failure) if failure.misses_only_the_frame() => {
                        self.missed_frame(lane, &failure);
                        None
                    }
                    Err(failure) => return Err(GymError::Env(failure)),
                };
                if let Some(png) = frame {
                    staged.bytes += png.len();
                    staged.renders.push(TickRender {
                        tick,
                        lane,
                        png: Bytes::from(png),
                    });
                }
            }
        }
        Ok(staged)
    }

    async fn reset(&self, reset: LockstepReset) -> Result<LockstepReply, GymError> {
        let lanes = self.width("partial reset", &reset.lanes, reset.seeds.len())?;
        let options =
            meta_json::optional_from_json(&reset.options_json).map_err(GymError::Malformed)?;
        let seeds = reset.seeds.iter().map(|s| *s as i64).collect();
        self.refuse_stopped()?;
        let called = std::time::Instant::now();
        let ok = self
            .env
            .reset(&reset.lanes, seeds, options)
            .await
            .map_err(|err| self.failed(err))?;
        self.note_reset(&reset.lanes);
        let user_ns = ns(called.elapsed());
        let encoded = std::time::Instant::now();
        let slabs = self.observations(&ok.observations, lanes)?;
        Ok(LockstepReply {
            timing: Some(EndpointTiming {
                user_ns,
                encode_ns: ns(encoded.elapsed()),
                ..EndpointTiming::default()
            }),
            epoch: reset.epoch,
            step: 0,
            observations: tagged(&self.map.observation, slabs),
            reward: Bytes::new(),
            terminated: Bytes::new(),
            truncated: Bytes::new(),
            episode_ids: reset.episode_ids,
            info_json: meta_json::optional_to_json(ok.info.as_ref()),
        })
    }

    async fn step(&self, step: &LockstepStep) -> Result<LockstepReply, GymError> {
        let lanes = self.width("subset step", &step.lanes, 0)?;
        let decoded = std::time::Instant::now();
        let leaves = map::unpack(
            &self.map.action,
            &ordered(&self.map.action, &step.commands)?,
            lanes,
        )?;
        let space = Self::space(&self.map.info.contract.action_space)?;
        let actions = decode_leaf_slab(&leaves, space, lanes)
            .map_err(|e| GymError::env(ErrorCode::InvalidAction, e.to_string(), true))?;
        let decode_ns = ns(decoded.elapsed());
        self.refuse_stopped()?;
        let called = std::time::Instant::now();
        let ok = self
            .env
            .step(&step.lanes, actions)
            .await
            .map_err(|err| self.failed(err))?;
        let done: Vec<bool> = ok
            .terminated
            .iter()
            .zip(&ok.truncated)
            .map(|(terminated, truncated)| *terminated || *truncated)
            .collect();
        self.note_step(&step.lanes, &done);
        let user_ns = ns(called.elapsed());
        let encoded = std::time::Instant::now();
        let slabs = self.observations(&ok.observations, lanes)?;
        Ok(LockstepReply {
            timing: Some(EndpointTiming {
                total_ns: ns(decoded.elapsed()),
                decode_ns,
                user_ns,
                encode_ns: ns(encoded.elapsed()),
                ..EndpointTiming::default()
            }),
            epoch: step.epoch,
            step: step.step,
            observations: tagged(&self.map.observation, slabs),
            reward: rewards_bytes(&ok.rewards, lanes),
            terminated: mask(&ok.terminated, lanes),
            truncated: mask(&ok.truncated, lanes),
            episode_ids: Vec::new(),
            info_json: meta_json::optional_to_json(ok.info.as_ref()),
        })
    }
}

#[async_trait]
impl LockstepHandler for GymEnv {
    async fn flush(&self) {
        if let Some(tee) = &self.tee {
            tee.flush().await;
        }
    }

    async fn handle(&self, request: Request) -> Result<LockstepReply, GymError> {
        self.refuse_failed(request.lanes())?;
        let tee = self.tee.as_ref().map(|_| request.clone());
        let reply = match request {
            // Boxed, so a step's future is not sized for a reset's.
            Request::Reset(reset) => {
                Box::pin(async {
                    let lanes = reset.lanes.clone();
                    unwound(self.reset(reset))
                        .await
                        .unwrap_or_else(|panic| self.panicked(&lanes, panic))
                })
                .await
            }
            Request::Step(step) => unwound(self.step(&step))
                .await
                .unwrap_or_else(|panic| self.panicked(&step.lanes, panic)),
        };
        if let (Some(tee), Some(request), Ok(reply)) = (&self.tee, tee, &reply) {
            tee.record(request, reply.clone());
        }
        reply
    }

    async fn render(&self, lane: u32) -> Result<Option<Bytes>, GymError> {
        self.refuse_failed(&[lane])?;
        let frame = self.env.render(lane).await.map_err(GymError::Env)?;
        Ok(frame.map(Bytes::from))
    }

    fn concurrent(&self) -> bool {
        self.env.subset_step()
    }

    fn plays(&self) -> bool {
        self.tee.is_none()
    }

    fn plans(&self) -> bool {
        true
    }

    async fn play(
        &self,
        play: LockstepPlay,
        out: &mut (dyn TickOut + '_),
        cancel: &CancellationToken,
    ) -> Result<LockstepTicks, GymError> {
        self.play_ticks(play, out, cancel).await
    }

    async fn plan(&self, plan: LockstepPlan) -> Result<(), GymError> {
        self.plan_ahead(plan).await
    }
}

/// One tick's observation and renders, encoded.
#[derive(Default)]
struct Staged {
    observation: Option<TickParts>,
    renders: Vec<TickRender>,
    bytes: usize,
}

/// Ticks played and not sent yet.
struct Batch {
    ticks: LockstepTicks,
    reward: Vec<u8>,
    terminated: Vec<u8>,
    truncated: Vec<u8>,
    observations: Vec<TickParts>,
    renders: Vec<TickRender>,
    bytes: usize,
    /// When the oldest tick here was played.
    oldest: Option<tokio::time::Instant>,
    /// A send that failed while an env call was running: the play stops once that call and
    /// its bookkeeping are done, before another tick.
    failed: Option<GymError>,
}

impl Batch {
    fn new(first: u32) -> Self {
        Self {
            ticks: LockstepTicks {
                first,
                ..LockstepTicks::default()
            },
            reward: Vec::new(),
            terminated: Vec::new(),
            truncated: Vec::new(),
            observations: Vec::new(),
            renders: Vec::new(),
            bytes: 0,
            oldest: None,
            failed: None,
        }
    }

    /// Whether the oldest tick here waited `hold` or longer.
    fn held_past(&self, hold: std::time::Duration) -> bool {
        self.oldest.is_some_and(|oldest| oldest.elapsed() >= hold)
    }

    /// Awaits `work`, sending the ticks here once the oldest has waited `hold`, so no played
    /// tick waits behind a slow step. A send that fails is kept in `failed` and `work` still
    /// runs to its end: an env call is never dropped halfway.
    async fn hold<T>(
        &mut self,
        hold: std::time::Duration,
        out: &mut (dyn TickOut + '_),
        work: impl std::future::Future<Output = T>,
    ) -> T {
        tokio::pin!(work);
        loop {
            let due = self
                .oldest
                .filter(|_| self.failed.is_none())
                .map(|oldest| oldest + hold);
            tokio::select! {
                biased;
                done = &mut work => return done,
                () = async {
                    match due {
                        Some(due) => tokio::time::sleep_until(due).await,
                        None => std::future::pending().await,
                    }
                } => {
                    if let Err(err) = self.flush(out) {
                        self.failed = Some(err);
                    }
                }
            }
        }
    }

    fn push(
        &mut self,
        step: &Step,
        lanes: usize,
        info: String,
        timing: EndpointTiming,
        staged: Staged,
        completed: tokio::time::Instant,
    ) {
        let bytes = staged.bytes + lanes * 10 + info.len();
        self.observations.extend(staged.observation);
        self.renders.extend(staged.renders);
        self.oldest.get_or_insert(completed);
        self.reward
            .extend_from_slice(&rewards_bytes(&step.rewards, lanes));
        self.terminated
            .extend_from_slice(&mask(&step.terminated, lanes));
        self.truncated
            .extend_from_slice(&mask(&step.truncated, lanes));
        self.ticks.info_json.push(info);
        self.ticks.timing.push(timing);
        self.ticks.count += 1;
        self.bytes += bytes;
    }

    fn take(&mut self) -> LockstepTicks {
        let next = self.ticks.first + self.ticks.count;
        let mut ticks = std::mem::replace(self, Self::new(next));
        ticks.ticks.reward = Bytes::from(ticks.reward);
        ticks.ticks.terminated = Bytes::from(ticks.terminated);
        ticks.ticks.truncated = Bytes::from(ticks.truncated);
        ticks.ticks.observations = ticks.observations;
        ticks.ticks.renders = ticks.renders;
        ticks.ticks
    }

    fn flush(&mut self, out: &mut (dyn TickOut + '_)) -> Result<(), GymError> {
        if self.ticks.count == 0 {
            return Ok(());
        }
        out.send(self.take())
    }

    /// Fails with `refused`, once the ticks played before it are sent.
    fn unless(
        &mut self,
        refused: Result<(), GymError>,
        out: &mut (dyn TickOut + '_),
    ) -> Result<(), GymError> {
        if refused.is_err() {
            self.flush(out)?;
        }
        refused
    }

    fn finish(&mut self, played: u32, stop: PlayStop) -> LockstepTicks {
        let mut ticks = self.take();
        ticks.end = Some(PlayEnd { played, stop });
        ticks
    }
}

#[cfg(test)]
pub(crate) mod tests;
