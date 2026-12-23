//! The single-session runtime driver: shared `reset -> predict -> step`
//! semantics for one ready model/environment session. Public to bindings
//! through `binding::runtime`.

#![allow(missing_docs)]

mod driver;
pub mod hooks;
mod seeding;
pub mod spec;
pub mod telemetry;

mod episodes;
mod schedule;
mod state;

pub use crate::editions::DriverDefaults;
pub use crate::lockstep::GymEnvInfo;
pub use crate::timing::EndpointPhases;
#[cfg(test)]
pub(crate) use driver::override_plays;
pub use driver::{
    EnvPlayRequest, EnvResetRequest, EnvStepRequest, PlayEnded, RuntimeDriver, RuntimeEnv,
    RuntimeEnvReset, RuntimeEnvStep, RuntimeEnvTick, RuntimeError,
};
pub(crate) use driver::{
    SRC_TRANSFORM_ACTION, SRC_TRANSFORM_OBS, lane_final_info, lane_info, record_transform,
    success_from_info,
};
pub use hooks::{
    ActionReceivedEvent, EpisodeCompletedEvent, EpisodeStartedEvent, HookError, LogEvent, LogLevel,
    NoopRuntimeHooks, ObservationEmittedEvent, RenderNeeds, RuntimeEnvContext, RuntimeHooks,
    SessionEndedEvent, SessionFailedEvent, SessionStartedEvent, StepCompletedEvent, StreamNeeds,
    TelemetrySnapshotEvent,
};
pub use rlmesh_protocol::chunk_schedule::{
    ChunkSchedule, MAX_REPLAN_EVERY, ScheduleProblem, ScheduleRefused,
};
pub use schedule::{EnvClock, ModelClock, RouteClock};
pub use seeding::episode_seed;
pub use spec::{
    ENV_CHUNK_KEY, ENV_RENDER_PARAMS_KEY, ENV_REQUIRES_EPISODE_CAP_KEY, ENV_RESET_OPTIONS_KEY,
    ENV_TICK_HZ_KEY, RuntimeLimits, RuntimeReport, RuntimeSessionSpec, TRIAL_INDEX_OPTION,
    declares_reset_option, requires_episode_cap, reset_options_for,
};
