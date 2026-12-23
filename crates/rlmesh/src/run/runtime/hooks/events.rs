use std::sync::Arc;

use bytes::Bytes;
use rlmesh_spaces::{EnvContract, MetaMap, SpaceSpec};

use crate::run::runtime::spec::EpisodeSummary;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RuntimeEnvContext {
    pub env_id: String,
    pub env_component_id: String,
    pub model_component_id: String,
    /// `None` for a whole-env session.
    pub lane: Option<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SessionStartedEvent {
    pub session_id: String,
    pub route: RuntimeEnvContext,
    pub env_id: String,
    pub env_contract: Arc<EnvContract>,
    pub success_info_keys: Vec<String>,
    /// When it does not, the loop cannot end one episode and ignores
    /// [`Flow::EndEpisode`](crate::Flow).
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
    /// `None` only under `NEXT_STEP` autoreset, where no ordinal is minted.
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
    /// From the final step's info; `None` when the env emits no such key.
    pub success: Option<bool>,
    pub seed: Option<i64>,
    /// `None` only under `NEXT_STEP` autoreset, where no ordinal is minted.
    pub trial_index: Option<u64>,
    /// Per-step means; `None` for an episode that completed before its first step.
    pub predict_ms: Option<f64>,
    pub step_ms: Option<f64>,
}

impl EpisodeCompletedEvent {
    pub(crate) fn summary(&self) -> EpisodeSummary {
        EpisodeSummary {
            episode_index: self.episode_index,
            env_index: self.env_index,
            seed: self.seed,
            trial_index: self.trial_index,
            step_count: self.step_count,
            cumulative_reward: self.cumulative_reward,
            terminated: self.terminated,
            truncated: self.truncated,
            duration_ms: self.duration_ms,
            success: self.success,
            predict_ms: self.predict_ms,
            step_ms: self.step_ms,
        }
    }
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
    pub action_space: Arc<SpaceSpec>,
    /// What the env receives.
    pub action: Option<Vec<Bytes>>,
    /// The model's action when `transform_action` replaced it.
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
    /// Whether this step ended the lane's episode, by the env or by a runtime cap.
    pub terminated: Vec<bool>,
    pub truncated: Vec<bool>,
    /// True where this response is the lane's `NEXT_STEP` autoreset roll: the new episode's reset
    /// observation, still attributed to the ended id, and no step.
    pub autoreset_roll: Vec<bool>,
    /// Of the predicts that landed since the group's previous step, so zero for a step served from
    /// chunk replay. Under a latency, the next chunk's predict counts on the step it landed on.
    pub predict_ms: f64,
    pub step_ms: f64,
    pub observation_space: Arc<SpaceSpec>,
    /// The env's own, no transform applied. For a lane this step ended it is the episode's final
    /// observation, which no `ObservationEmittedEvent` carries when the runtime owns resets; for an
    /// `autoreset_roll` lane it is the new episode's reset observation.
    pub observation: Option<Vec<Bytes>>,
    /// PNG frames, `(env_index, png)`, as [`StreamNeeds::renders`](super::StreamNeeds) asked. A
    /// lane whose env failed to render is left out.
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
    pub observation_space: Arc<SpaceSpec>,
    /// What the model receives.
    pub observation: Option<Vec<Bytes>>,
    /// The env's observation when a transform replaced it.
    pub raw_observation: Option<Vec<Bytes>>,
    /// Only when `is_reset`: step infos ride on `StepCompletedEvent`.
    pub infos: Option<MetaMap>,
    /// PNG frames, `(env_index, png)`, when [`RenderNeeds::at_reset`](super::RenderNeeds) asked for
    /// them.
    pub renders: Vec<(u32, Bytes)>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TelemetrySnapshotEvent {
    pub session_id: String,
    pub route: RuntimeEnvContext,
    pub snapshot: crate::run::runtime::telemetry::Snapshot,
}
