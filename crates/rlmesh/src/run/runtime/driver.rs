//! The single-route run loop.
//!
//! One driver drives one route. The route's lanes form groups: one per lane for a lane endpoint
//! (the env advertised `subset_step`), one for the whole vector otherwise. Every group runs its own
//! `reset -> predict -> step` loop, so a slow step or reset in one group never stalls another.
//! A lockstep vector group replays chunks per lane: each step assembles one action from every
//! lane's queue. Every lane follows its own [`LaneChunks`] schedule, which says when its next
//! chunk is predicted and from which observation under the run's [`ChunkSchedule`].
//! Every group waiting for a prediction goes into one grouped predict (the handler serves one call
//! at a time; groups that become ready meanwhile form the next). With
//! [`RuntimeDriver::share_predicts`] a ready group may wait for others that are soon back from their
//! steps, up to the time of one predict ([`share`]). Env steps and resets stay concurrent across
//! groups. Every state change fans out to the session's [`RuntimeHooks`].

use std::collections::{HashSet, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::timing::EndpointPhases;
use async_trait::async_trait;
use bytes::Bytes;
use rlmesh_protocol::chunk_schedule::{ChunkSchedule, LaneChunks};
use rlmesh_spaces::{AutoresetMode, MetaMap};
use tokio::time::Instant;

use crate::model::handler::{ModelHandler, ModelResetOptions};
use crate::model::types::{HistoryFrame, ModelObservation};
use crate::run::runtime::hooks::{EpisodeCompletedEvent, EpisodeStartedEvent, RuntimeHooks};
use crate::run::runtime::seeding::episode_seed;
use crate::run::runtime::spec::{ENV_RESET_OPTIONS_KEY, RuntimeSessionSpec, reset_options_for};
use crate::run::runtime::state::RouteState;

mod error;
mod flow;

pub use error::RuntimeError;
pub(crate) use lifecycle::{lane_final_info, success_from_info};

macro_rules! fan_out_event {
    ($self:ident, $method:ident, $event:expr) => {
        if let Err(err) = $self.hooks.$method($event).await {
            tracing::warn!(
                concat!("runtime hook ", stringify!($method), " failed: {}"),
                err
            );
        }
    };
}

mod env_ops;
mod lifecycle;
mod model_calls;
mod observe;
mod play;
mod predict;

#[cfg(test)]
pub(crate) use play::override_plays;
mod run;
mod share;
mod telemetry;

pub(crate) use lifecycle::lane_info;
pub(crate) use telemetry::{SRC_TRANSFORM_ACTION, SRC_TRANSFORM_OBS, record_transform};

/// A reset of the requested lanes (all of them when `env_indices` is
/// empty): their seeds and options, positional to the lanes.
pub struct EnvResetRequest {
    pub env_indices: Vec<u32>,
    pub seeds: Vec<i64>,
    pub options: Option<rlmesh_spaces::MetaMap>,
}

/// One step of the requested lanes (all of them when `env_indices` is
/// empty): one action per lane as leaf slabs.
pub struct EnvStepRequest {
    pub env_indices: Vec<u32>,
    pub action: Vec<Bytes>,
}

/// The env's answer to a reset: the lanes' observation as leaf slabs, and
/// what the env measured answering. `infos` carries arrays as nested lists
/// ([`rlmesh_spaces::MetaValue::lowered`]).
pub struct RuntimeEnvReset {
    pub observation: Vec<Bytes>,
    pub infos: Option<MetaMap>,
    pub endpoint_total_ns: Option<u64>,
    pub phases: EndpointPhases,
}

/// The env's answer to a step: the lanes' next observation, one reward and
/// done flags per lane, and what the env measured answering. `infos` carries
/// arrays as nested lists ([`rlmesh_spaces::MetaValue::lowered`]).
pub struct RuntimeEnvStep {
    pub observation: Vec<Bytes>,
    pub rewards: Vec<f64>,
    pub terminated: Vec<bool>,
    pub truncated: Vec<bool>,
    pub infos: Option<MetaMap>,
    pub endpoint_total_ns: Option<u64>,
    pub phases: EndpointPhases,
}

/// A play: one action per tick for the requested lanes (all of them when `env_indices` is empty),
/// the first on the tick after the `start` ticks they played since their last reset, and what
/// the driver needs back besides each tick's rewards and done flags.
pub struct EnvPlayRequest {
    pub env_indices: Vec<u32>,
    pub start: u64,
    pub actions: Vec<Vec<Bytes>>,
    /// Every tick carries the lanes' observation.
    pub observe_every: bool,
    /// Offsets whose observation the driver reads, ascending; the last tick always carries one.
    pub observe_at: Vec<u32>,
    /// The lanes to render right after each listed offset, ascending by offset.
    pub renders: Vec<(u32, Vec<u32>)>,
    /// The longest the env may hold a played tick before sending it.
    pub max_hold: Duration,
    /// The most bytes one reply may hold before it is sent.
    pub max_reply_bytes: u32,
}

/// One tick of a play: the env's answer as one step's, its observation empty when the play did
/// not carry it, and the renders taken right after it, by lane.
pub struct RuntimeEnvTick {
    pub offset: u32,
    pub step: RuntimeEnvStep,
    /// The play carried the tick's observation.
    pub observed: bool,
    pub renders: Vec<(u32, Bytes)>,
}

/// How a play ended: the ticks it played and why it stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlayEnded {
    pub played: u32,
    pub stop: rlmesh_protocol::wire::PlayStop,
}

pub(crate) struct PeerReport {
    pub(crate) endpoint_total_ns: Option<u64>,
    pub(crate) phases: EndpointPhases,
    pub(crate) group_size: Option<u64>,
}

/// The environment side of a route: reset and step, plus close.
///
/// The driver holds one clone per group, so an implementation is a handle onto the env session:
/// clones share the session and multiplex their requests.
#[async_trait]
pub trait RuntimeEnv: Send {
    async fn reset(&mut self, request: EnvResetRequest) -> Result<RuntimeEnvReset, RuntimeError>;

    async fn step(&mut self, request: EnvStepRequest) -> Result<RuntimeEnvStep, RuntimeError>;

    async fn close(&mut self, _timeout: Duration) -> Result<(), String> {
        Ok(())
    }

    /// Whether the env plays chunks of ticks for one request ([`Self::play`]).
    fn plays(&self) -> bool {
        false
    }

    /// Whether the env takes plans ([`Self::plan`]).
    fn plans(&self) -> bool {
        false
    }

    /// The most bytes one request to the env may carry.
    fn request_limit(&self) -> u64 {
        rlmesh_protocol::channel::DEFAULT_MAX_MESSAGE_BYTES.into()
    }

    /// Plays `request`, sending each tick to `ticks` in order as it arrives, and returns how the
    /// play ended once every tick it played has been sent. Dropping the future cancels the play
    /// between two ticks; the env runs nothing sent later until it has stopped.
    async fn play(
        &mut self,
        _request: EnvPlayRequest,
        _ticks: tokio::sync::mpsc::UnboundedSender<RuntimeEnvTick>,
    ) -> Result<PlayEnded, RuntimeError> {
        Err(RuntimeError::Protocol(
            "this env does not play chunks".into(),
        ))
    }

    /// Lane `lane`'s current frame as PNG bytes, if it has one.
    ///
    /// # Errors
    /// The env's own failure to render is a [`RuntimeError::EnvRpc`] whose source is the
    /// [`EnvironmentError`](crate::EnvironmentError) it answered with (code other than
    /// `TIMEOUT`, `CANCELLED`, `CLOSED` or `CRASHED`): the driver leaves that frame out and the
    /// run goes on, warning once per episode. Any other error fails the run.
    async fn render(&mut self, _lane: u32) -> Result<Option<Bytes>, RuntimeError> {
        Ok(None)
    }

    /// Hands the env the next actions of its chunk, one per tick, before the first is stepped.
    async fn plan(
        &mut self,
        _env_indices: Vec<u32>,
        _actions: Vec<Vec<Bytes>>,
    ) -> Result<(), RuntimeError> {
        Err(RuntimeError::Protocol("this env takes no plans".into()))
    }
}

struct Prediction {
    frames: Vec<Vec<Bytes>>,
    endpoint_total_ns: Option<u64>,
    phases: EndpointPhases,
    group_size: Option<u64>,
}

const DEFAULT_CANCELLATION_REASON: &str = "cancelled by caller";

fn went_away() -> String {
    format!("the served env {}", crate::lockstep::WENT_AWAY)
}

/// Drives one ready model/env session through its `reset -> predict -> step`
/// loop. Inert until a `run*` method is awaited.
#[must_use = "a RuntimeDriver does nothing until one of its run methods is awaited"]
pub struct RuntimeDriver<E, M> {
    spec: RuntimeSessionSpec,
    env: E,
    model: Arc<tokio::sync::Mutex<M>>,
    stages: Arc<crate::model::stages::Stages>,
    contract: Arc<rlmesh_spaces::EnvContract>,
    schedule: ChunkSchedule,
    scheduled: bool,
    deliver_history: bool,
    hooks: Arc<dyn RuntimeHooks>,
    cancellation_reason: String,
    action_space: Arc<rlmesh_spaces::SpaceSpec>,
    observation_space: Arc<rlmesh_spaces::SpaceSpec>,
    pending_evictions: Vec<String>,
    held_evictions: Vec<(usize, String)>,
    trial_options_warned: AtomicBool,
    reset_options: Option<Arc<dyn ModelResetOptions>>,
    instruction_leaf: Option<(usize, rlmesh_spaces::SpaceSpec)>,
    stream: Option<play::StreamPlan>,
    renders: Option<crate::run::runtime::hooks::RenderNeeds>,
    needs: crate::run::runtime::hooks::StreamNeeds,
    transport: Option<crate::clock::EnvTransport>,
    clock: Option<crate::clock::ClockSummary>,
    /// The running episodes whose renders the observer declined.
    unwanted_renders: HashSet<String>,
    /// The episodes a failed render of was warned about.
    missed_frames: HashSet<String>,
    /// The env's server went away: nothing more is sent to it.
    env_gone: bool,
    /// What the first request failed with that found it gone.
    gone_with: Option<RuntimeError>,
    /// Since when the run counts, and what it learned, when its copies share predicts.
    sharing: Option<(Instant, share::Sharing)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EnvPhase {
    Ready,
    Stepping,
    Resetting,
    Idle,
}

/// The rows a lane buffers between predicts: the most history rows a chunk can need, plus the
/// newest observation, which becomes the next predict's own.
const HISTORY_BACKLOG_CAP: usize = rlmesh_protocol::chunk_schedule::MAX_REPLAN_EVERY as usize;

#[derive(Clone)]
struct LaneAction {
    frame: Arc<Vec<Bytes>>,
    rows: usize,
    row: usize,
}

struct Lane {
    replay: VecDeque<LaneAction>,
    history: Vec<Arc<HistoryFrame>>,
    chunks: LaneChunks,
    /// The group tick of the lane's last reset observation.
    reset_tick: u64,
    /// The lane's last action played, which fills its row on a roll tick when lanes keep in
    /// phase.
    last: Option<LaneAction>,
    /// The step the lane's next chunk starts executing at, when its last chunk was cut short
    /// of what the model returned: the next predict tells the model.
    cut_start: Option<i64>,
}

enum PredictState {
    None,
    Wanted(ModelObservation),
    InFlight,
}

/// A transform run ahead for one tick, with the time it took, or the failure its tick meets.
type Ahead = Result<(Option<Vec<Bytes>>, std::time::Duration), RuntimeError>;

struct Group<E> {
    lanes: Vec<u32>,
    positions: Vec<usize>,
    lane_group: bool,
    whole: bool,
    phase: EnvPhase,
    predict: PredictState,
    env: Option<E>,
    replay: VecDeque<Vec<Bytes>>,
    obs_msg: Option<ModelObservation>,
    history: Vec<HistoryFrame>,
    steps: i64,
    pending_roll: HashSet<u32>,
    pending_completed: Vec<EpisodeCompletedEvent>,
    pending_start: Option<(Vec<String>, Vec<u64>)>,
    round_started: Instant,
    pending_predict: Duration,
    instruction_starts: Vec<EpisodeStartedEvent>,
    instructions: Vec<Option<(String, String)>>,
    per_lane: Vec<Lane>,
    predict_lanes: Vec<usize>,
    /// The step stamped on the group's predict in flight.
    predict_step: Option<i64>,
    /// The step the group's next chunk starts executing at, when its last chunk was cut short
    /// of what the model returned: the next predict tells the model.
    cut_start: Option<i64>,
    chunks: LaneChunks,
    /// The play in flight, which holds the env until it returns.
    play: Option<play::Play>,
    play_generation: u64,
    /// Ticks played since the group's last reset request, as the env counts them.
    since_reset: u64,
    /// A reset staged while a play still held the env.
    deferred_reset: Option<DeferredReset>,
    /// `transform_action`'s answers computed ahead for the ticks queued next, up to and
    /// including the first that failed; that failure is the run's only if its tick is dispatched.
    ahead: VecDeque<Ahead>,
    /// The bytes of the group's last observation.
    obs_bytes: u64,
    /// Its last step's infos, which decide the success of an episode a hook ends before the next.
    last_infos: Option<MetaMap>,
}

/// A reset whose episodes are staged and which waits for the env.
struct DeferredReset {
    request: EnvResetRequest,
    starts: Vec<crate::model::types::EpisodeInfo>,
    trials: Vec<u64>,
    initial: bool,
    request_bytes: u64,
    timeout: Duration,
    timeout_error: RuntimeError,
}

impl<E> Group<E> {
    fn width(&self) -> usize {
        self.lanes.len()
    }
}

enum EnvOutcome<E> {
    Reset {
        group: usize,
        env: E,
        initial: bool,
        request_bytes: u64,
        rpc: Duration,
        result: Result<RuntimeEnvReset, RuntimeError>,
    },
    Step {
        group: usize,
        env: E,
        request_bytes: u64,
        rpc: Duration,
        aux: telemetry::AuxCalls,
        result: Result<(RuntimeEnvStep, Vec<(u32, Bytes)>), RuntimeError>,
    },
    Tick {
        group: usize,
        generation: u64,
        rx: tokio::sync::mpsc::UnboundedReceiver<RuntimeEnvTick>,
        tick: Result<Option<RuntimeEnvTick>, RuntimeError>,
    },
    PlayEnd {
        group: usize,
        generation: u64,
        env: E,
        rpc: Duration,
        delivered: (u32, u64),
        aux: telemetry::AuxCalls,
        result: Result<PlayEnded, RuntimeError>,
    },
}

type PredictFuture<'m> = Pin<Box<dyn Future<Output = PredictOutcome> + Send + 'm>>;

struct PredictOutcome {
    requests: Vec<(usize, u64)>,
    rpc: Duration,
    result: Result<Vec<Result<Prediction, RuntimeError>>, RuntimeError>,
}

impl<E, M> RuntimeDriver<E, M>
where
    E: RuntimeEnv + Clone + 'static,
    M: ModelHandler,
{
    /// A driver of `model` against `env`, whose contract is `contract`.
    pub fn new(
        spec: RuntimeSessionSpec,
        env: E,
        model: M,
        contract: rlmesh_spaces::EnvContract,
        hooks: Arc<dyn RuntimeHooks>,
    ) -> Self {
        Self {
            spec,
            env,
            reset_options: model.reset_options(),
            stages: Arc::new(crate::model::stages::Stages::of(&model)),
            model: Arc::new(tokio::sync::Mutex::new(model)),
            contract: Arc::new(contract),
            schedule: ChunkSchedule::synchronous(),
            scheduled: false,
            deliver_history: false,
            hooks,
            cancellation_reason: DEFAULT_CANCELLATION_REASON.to_string(),
            action_space: Arc::default(),
            observation_space: Arc::default(),
            pending_evictions: Vec::new(),
            held_evictions: Vec::new(),
            trial_options_warned: AtomicBool::new(false),
            instruction_leaf: None,
            stream: None,
            renders: None,
            needs: crate::run::runtime::hooks::StreamNeeds::unknown(),
            transport: None,
            clock: None,
            unwanted_renders: HashSet::new(),
            missed_frames: HashSet::new(),
            env_gone: false,
            gone_with: None,
            sharing: None,
        }
    }

    fn planned_trial_indices(&self, state: &mut RouteState, lanes: usize) -> Vec<u64> {
        if self.driver_owns_resets() {
            state.claim_trial_indices(self.spec.trial_index_base(), lanes)
        } else {
            Vec::new()
        }
    }

    fn trial_options(&self, trials: &[u64]) -> Option<rlmesh_spaces::MetaMap> {
        let option_key = &self.spec.driver_defaults.trial_index_option_key;
        let options = reset_options_for(&self.spec.env_contract, option_key, trials);
        if options.is_none()
            && !trials.is_empty()
            && self.spec.trial_index_base() != 0
            && self.spec.episode_seeds.is_empty()
            && self.spec.base_seed.is_none()
            && !self.trial_options_warned.swap(true, Ordering::Relaxed)
        {
            tracing::warn!(
                env_id = %self.spec.env_id,
                key = ENV_RESET_OPTIONS_KEY,
                option = option_key,
                "the env is not told that this run's trials start at {}, as one share of several \
                 does: it takes no such reset option. Give the run seeds, so that its episodes \
                 differ from another share's",
                self.spec.trial_index_base(),
            );
        }
        options
    }

    /// Follow `schedule`: run the first [`ChunkSchedule::replan_every`] actions of each chunk
    /// and drop the rest, and compute each chunk after an episode's first from the observation
    /// [`ChunkSchedule::latency`] ticks before it takes effect, predicted while the chunk before
    /// it still plays. Without a schedule the driver runs every action a predict returns, with
    /// no latency.
    ///
    /// Results with a latency are not comparable to a run without one.
    ///
    /// # Errors
    ///
    /// The run fails with [`RuntimeError::InvalidSpec`] when a non-zero latency equals the
    /// cadence for a route that reads observation history ([`with_history`](Self::with_history)).
    pub fn with_schedule(mut self, schedule: ChunkSchedule) -> Self {
        self.schedule = schedule;
        self.scheduled = true;
        self
    }

    /// Follow the schedule of `clock`, and deliver observation history when its route reads
    /// it. The run reports the clock's summary as
    /// [`RuntimeReport::clock`](super::RuntimeReport::clock), with the transport the run took.
    /// `clock` comes from [`EnvClock::for_route`](super::EnvClock::for_route), so the summary
    /// and the schedule agree.
    pub fn with_clock(mut self, clock: super::RouteClock) -> Self {
        self.deliver_history = clock.reads_history;
        self.clock = Some(clock.summary);
        self.with_schedule(clock.schedule)
    }

    /// Let copies that step on their own wait for each other, up to the time of one predict, when
    /// one predict for all then serves them sooner. Off by default: a model side that gathers
    /// batches itself would wait a second time, and its wait would pass for the model's own time.
    pub fn share_predicts(mut self) -> Self {
        self.sharing = Some((
            Instant::now(),
            share::Sharing::new(self.spec.num_envs.max(1)),
        ));
        self
    }

    /// Deliver observation history (see `deliver_history`): the model's
    /// route asked for it at resolve.
    pub fn with_history(mut self, deliver: bool) -> Self {
        self.deliver_history = deliver;
        self
    }

    /// Whether the lanes of `group`, which one call steps together, replan together: each
    /// lane's first chunk after a reset is cut to end on the group's next replan tick.
    fn in_phase(&self, group: &Group<E>) -> bool {
        self.scheduled && self.schedule.replan_every() > 1 && !group.per_lane.is_empty()
    }

    fn autoreset_mode(&self) -> AutoresetMode {
        self.spec.env_contract.autoreset_mode
    }

    fn driver_owns_resets(&self) -> bool {
        self.spec
            .driver_defaults
            .driver_resets(self.autoreset_mode())
    }

    fn groups(&self) -> Vec<Group<E>> {
        let num_envs = self.spec.num_envs.max(1);
        let partitions: Vec<Vec<u32>> = if self.spec.subset_step && num_envs > 1 {
            (0..num_envs as u32).map(|lane| vec![lane]).collect()
        } else {
            vec![(0..num_envs as u32).collect()]
        };
        let lane_group = self.spec.subset_step && num_envs > 1;
        let per_lane = !lane_group && num_envs > 1;
        let chunks = self.schedule.lane();
        partitions
            .into_iter()
            .map(|lanes| Group {
                per_lane: if per_lane {
                    lanes
                        .iter()
                        .map(|_| Lane {
                            replay: VecDeque::new(),
                            history: Vec::new(),
                            chunks: chunks.clone(),
                            reset_tick: 0,
                            last: None,
                            cut_start: None,
                        })
                        .collect()
                } else {
                    Vec::new()
                },
                chunks: chunks.clone(),
                predict_lanes: Vec::new(),
                predict_step: None,
                cut_start: None,
                positions: lanes.iter().map(|&lane| lane as usize).collect(),
                instructions: vec![None; lanes.len()],
                whole: !lane_group,
                lane_group,
                lanes,
                phase: EnvPhase::Ready,
                predict: PredictState::None,
                env: Some(self.env.clone()),
                replay: VecDeque::new(),
                obs_msg: None,
                history: Vec::new(),
                steps: 0,
                pending_roll: HashSet::new(),
                pending_completed: Vec::new(),
                pending_start: None,
                round_started: Instant::now(),
                pending_predict: Duration::ZERO,
                instruction_starts: Vec::new(),
                play: None,
                play_generation: 0,
                since_reset: 0,
                last_infos: None,
                deferred_reset: None,
                ahead: VecDeque::new(),
                obs_bytes: 0,
            })
            .collect()
    }

    fn seeds_for(&self, group: &Group<E>, slots: &[u64]) -> Vec<i64> {
        if !self.spec.episode_seeds.is_empty() {
            let seeds: Vec<Option<i64>> = slots
                .iter()
                .map(|&slot| {
                    self.spec
                        .episode_seeds
                        .get(usize::try_from(slot).unwrap_or(usize::MAX))
                        .copied()
                })
                .collect();
            return if seeds.iter().all(Option::is_some) {
                seeds.into_iter().flatten().collect()
            } else {
                if seeds.iter().any(Option::is_some) {
                    tracing::warn!(
                        lanes = group.width(),
                        "episode_seeds cannot cover this reset batch; it runs unseeded"
                    );
                }
                Vec::new()
            };
        }
        let Some(base_seed) = self.spec.base_seed else {
            return Vec::new();
        };
        let Some(&first) = slots.first() else {
            return Vec::new();
        };
        let first = self.spec.trial_index_base().saturating_add(first);
        (0..group.width() as u64)
            .map(|lane| episode_seed(base_seed, &self.spec.seed_key, first.saturating_add(lane)))
            .collect()
    }
}
