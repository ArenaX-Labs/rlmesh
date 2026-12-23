//! Event payloads the driver hands to each [`RuntimeHooks`](super::RuntimeHooks)
//! callback. Each carries its route/session identity inline, since one hooks
//! instance serves every concurrent route.

use std::sync::Arc;

use bytes::Bytes;
use rlmesh_spaces::{EnvContract, MetaMap, SpaceSpec};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RuntimeEnvContext {
    pub env_id: String,
    pub env_component_id: String,
    pub model_component_id: String,
    /// The lane this session drives when the env is lane-driven (one session
    /// per lane over a shared endpoint); `None` for a whole-env session. Lets
    /// telemetry and lifecycle events be sliced per lane after the fact.
    pub lane: Option<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SessionStartedEvent {
    pub session_id: String,
    pub route: RuntimeEnvContext,
    pub env_id: String,
    /// The connected env's contract, so an observer can read roles off the
    /// observations it is handed whatever the target was (address, handle).
    pub env_contract: Arc<EnvContract>,
    /// The `info` keys an episode's outcome is read from, as the env published them.
    pub success_info_keys: Vec<String>,
    /// Whether the driver issues the env's resets. When it does not, the loop cannot end one
    /// episode and ignores [`Flow::EndEpisode`](crate::Flow).
    pub driver_resets: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionEndedEvent {
    pub session_id: String,
    pub route: RuntimeEnvContext,
    pub reason: String,
    pub total_steps: i64,
    pub total_episodes: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionFailedEvent {
    pub session_id: String,
    pub route: RuntimeEnvContext,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogEvent {
    pub session_id: String,
    pub route: RuntimeEnvContext,
    pub level: LogLevel,
    pub message: String,
    pub source: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogLevel {
    Debug,
    Info,
    Warn,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpisodeStartedEvent {
    pub session_id: String,
    pub route: RuntimeEnvContext,
    pub episode_id: String,
    pub episode_record_id: String,
    pub episode_index: i64,
    pub env_index: i32,
    pub started_from_auto_reset: bool,
    pub seed: Option<i64>,
    /// The trial ordinal this episode walks (`trial_index_base` + its
    /// episode-start position); `None` only under `NEXT_STEP` autoreset, where
    /// no ordinal is minted.
    pub trial_index: Option<u64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EpisodeCompletedEvent {
    pub session_id: String,
    pub route: RuntimeEnvContext,
    pub episode_id: String,
    pub episode_record_id: String,
    pub episode_index: i64,
    pub env_index: i32,
    pub step_count: i64,
    pub cumulative_reward: f64,
    pub terminated: bool,
    pub truncated: bool,
    pub duration_ms: i64,
    pub final_info: Option<MetaMap>,
    /// The env-reported task outcome from the final step's info (`is_success`, `success` or
    /// `task_success`; the first holding a bool or number, or an array of one, wins, numbers by truthiness), the
    /// same value the episode summary carries. `None` when the env emits no such key.
    pub success: Option<bool>,
    pub seed: Option<i64>,
    /// The trial ordinal this episode walked (`trial_index_base` + its
    /// episode-start position); `None` only under `NEXT_STEP` autoreset, where
    /// no ordinal is minted.
    pub trial_index: Option<u64>,
    /// Per-step means over the episode of the predict and env-step wall time
    /// (see `StepCompletedEvent::predict_ms`), in milliseconds; `None` for an
    /// episode that completed before its first step.
    pub predict_ms: Option<f64>,
    pub step_ms: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ActionReceivedEvent {
    pub session_id: String,
    pub route: RuntimeEnvContext,
    pub episode_id: String,
    pub episode_record_id: String,
    pub episode_ids: Vec<String>,
    pub episode_record_ids: Vec<String>,
    pub step: i64,
    pub env_index: i32,
    /// Shared so the per-step, per-hook event fan-out clones an `Arc` pointer
    /// rather than deep-copying the action space spec on every step.
    pub action_space: Arc<SpaceSpec>,
    /// The action's leaf slabs, typed by `action_space`: what the env
    /// receives.
    pub action: Option<Vec<Bytes>>,
    /// The model's action when `transform_action` replaced it; `None` when
    /// `action` is the model's own.
    pub raw_action: Option<Vec<Bytes>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StepCompletedEvent {
    pub session_id: String,
    pub route: RuntimeEnvContext,
    pub episode_id: String,
    pub episode_record_id: String,
    pub step: i64,
    pub env_index: i32,
    pub rewards: Vec<f64>,
    /// The env's infos for all the lanes together; [`lane_info`](Self::lane_info) is one lane's.
    /// `None` when every lane rolled.
    pub infos: Option<MetaMap>,
    /// Per lane, aligned with `rewards`: whether this step ended the lane's episode in a
    /// terminal state / by truncation (env-reported or a runtime cap), known at the step itself.
    pub terminated: Vec<bool>,
    pub truncated: Vec<bool>,
    /// Per lane, aligned with `rewards`: true where this response is the lane's `NEXT_STEP`
    /// autoreset roll, the new episode's reset observation still attributed to the ended id
    /// rather than a step. Other lanes' entries are real steps.
    pub autoreset_roll: Vec<bool>,
    /// Wall time, in milliseconds, of the predict(s) that landed since the group's previous
    /// step (zero for a step served from chunk replay; under a latency, the next chunk's predict
    /// counts on the step it landed on) and of this step's env round trip. Every lane of the
    /// group experienced both.
    pub predict_ms: f64,
    pub step_ms: f64,
    /// Shared so the per-step, per-hook event fan-out clones an `Arc` pointer
    /// rather than deep-copying the observation space spec on every step.
    pub observation_space: Arc<SpaceSpec>,
    /// The observation this step returned, every lane's, as the env's own leaf
    /// slabs (no transform applied). For a lane this step ended (`terminated` or
    /// `truncated`) it is the episode's final observation, which no action
    /// follows and no `ObservationEmittedEvent` carries when the runtime owns
    /// resets; for an `autoreset_roll` lane it is the new episode's reset
    /// observation. `None` when the env returned none.
    pub observation: Option<Vec<Bytes>>,
    /// PNG frames of lanes, `(env_index, png)`, taken right after this step when the
    /// observer's [`StreamNeeds::renders`](super::StreamNeeds) asked for this step's, on its
    /// stride or because the step ended the lane's episode; empty otherwise, and for a lane
    /// whose env rendered nothing or failed to render (warned once per episode, also to
    /// [`RuntimeHooks::log`](super::RuntimeHooks::log)).
    pub renders: Vec<(u32, Bytes)>,
}

impl StepCompletedEvent {
    /// The infos of the step at position `lane` of `rewards`, as its episode's result reads them;
    /// `None` for a lane that rolled.
    pub fn lane_info(&self, lane: usize) -> Option<MetaMap> {
        if self.autoreset_roll.get(lane).copied().unwrap_or(false) {
            return None;
        }
        let infos = self.infos.as_ref()?;
        Some(crate::run::runtime::lane_info(
            infos,
            lane,
            self.rewards.len(),
        ))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ObservationEmittedEvent {
    pub session_id: String,
    pub route: RuntimeEnvContext,
    pub episode_id: String,
    pub episode_record_id: String,
    pub episode_ids: Vec<String>,
    pub episode_record_ids: Vec<String>,
    pub step: i64,
    pub env_index: i32,
    pub is_reset: bool,
    pub num_envs: u32,
    /// Shared so the per-step, per-hook event fan-out clones an `Arc` pointer
    /// rather than deep-copying the observation space spec on every step.
    pub observation_space: Arc<SpaceSpec>,
    /// The observation's leaf slabs, typed by `observation_space`: what the
    /// model receives.
    pub observation: Option<Vec<Bytes>>,
    /// The env's observation when a transform (instruction or observation)
    /// replaced it; `None` when `observation` is the env's own.
    pub raw_observation: Option<Vec<Bytes>>,
    /// The env's reset infos when `is_reset`; step infos ride on
    /// `StepCompletedEvent` instead.
    pub infos: Option<MetaMap>,
    /// PNG frames of lanes, `(env_index, png)`, taken right after the reset or autoreset roll
    /// whose observation this carries, when the observer's
    /// [`RenderNeeds::at_reset`](super::RenderNeeds) asked for them; empty otherwise, and for a
    /// lane whose env rendered nothing or failed to render.
    pub renders: Vec<(u32, Bytes)>,
}

/// A live telemetry snapshot tagged with the route/session it belongs to.
///
/// One hooks object can serve concurrent routes, so the identity rides on the event; the
/// snapshot itself stays a pure metrics payload. Use `snapshot.horizon` to tell a window tick
/// from the cumulative session.
#[derive(Debug, Clone, PartialEq)]
pub struct TelemetrySnapshotEvent {
    pub session_id: String,
    pub route: RuntimeEnvContext,
    pub snapshot: crate::run::runtime::telemetry::Snapshot,
}
