use async_trait::async_trait;
use bytes::Bytes;

use crate::run::Flow;

use super::{
    ActionReceivedEvent, EpisodeCompletedEvent, EpisodeStartedEvent, LogEvent,
    ObservationEmittedEvent, RuntimeEnvContext, SessionEndedEvent, SessionFailedEvent,
    SessionStartedEvent, StepCompletedEvent, TelemetrySnapshotEvent,
};

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum HookError {
    #[error("{0}")]
    Message(String),
}

#[derive(Debug, Default)]
pub struct NoopRuntimeHooks;

#[async_trait]
impl RuntimeHooks for NoopRuntimeHooks {
    fn stream_needs(&self, _route: &RuntimeEnvContext) -> StreamNeeds {
        StreamNeeds::none()
    }
}

/// The driver plays chunks only where none of these facts can tell; each defaults to the careful
/// value.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct StreamNeeds {
    pub every_tick: bool,
    /// The name a refusal gives the hook that transforms actions.
    pub transforms_actions: Option<String>,
    /// Its action transform may run for every tick of a chunk before the first of them is played:
    /// it depends on nothing those ticks change.
    pub transforms_ahead: bool,
    pub ends_episodes: bool,
    /// Other than through its events: a live env object in this process, or its render, would show
    /// a played tick ahead of the tick an event is for.
    pub reaches_env: bool,
    /// Taken in the env's stream, or right after the step or reset, so a frame always shows the
    /// tick of the event it rides on.
    pub renders: Option<RenderNeeds>,
}

/// A lane on the tick the env restarts it by itself (`autoreset_roll`) gets no frame on that step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct RenderNeeds {
    /// Counted since the episode's reset; 1 is every step.
    pub every_nth: u32,
    /// After the driver's reset, or after the tick the env restarted the lane by itself.
    pub at_reset: bool,
    /// On or off the stride, when the env or the run's step or time cap ends the episode. One a
    /// hook ends gets its frame only on the stride.
    pub at_episode_end: bool,
}

impl RenderNeeds {
    /// 0 reads as 1.
    pub fn every(every_nth: u32) -> Self {
        Self {
            every_nth: every_nth.max(1),
            at_reset: false,
            at_episode_end: false,
        }
    }
}

impl StreamNeeds {
    /// The driver then steps the env one request per tick.
    pub fn unknown() -> Self {
        Self {
            every_tick: true,
            transforms_actions: Some("an observer that has not said what it does".into()),
            transforms_ahead: false,
            ends_episodes: true,
            reaches_env: true,
            renders: None,
        }
    }

    pub fn none() -> Self {
        Self {
            every_tick: false,
            transforms_actions: None,
            transforms_ahead: false,
            ends_episodes: false,
            reaches_env: false,
            renders: None,
        }
    }
}

/// A failed transform shuts the route down; any other failure is logged. One instance serves every
/// concurrent route.
///
/// A transform returns `None` to keep the payload, or leaf slabs of the same space, lanes and leaf
/// layout. It runs once per payload, before the observers see it.
#[async_trait]
pub trait RuntimeHooks: Send + Sync {
    async fn session_started(&self, _event: SessionStartedEvent) -> Result<(), HookError> {
        Ok(())
    }

    async fn episode_started(&self, _event: EpisodeStartedEvent) -> Result<(), HookError> {
        Ok(())
    }

    async fn episode_completed(&self, _event: EpisodeCompletedEvent) -> Result<(), HookError> {
        Ok(())
    }

    async fn action_received(&self, _event: ActionReceivedEvent) -> Result<(), HookError> {
        Ok(())
    }

    async fn transform_observation(
        &self,
        _event: &ObservationEmittedEvent,
    ) -> Result<Option<Vec<Bytes>>, HookError> {
        Ok(None)
    }

    async fn transform_action(
        &self,
        _event: &ActionReceivedEvent,
    ) -> Result<Option<Vec<Bytes>>, HookError> {
        Ok(None)
    }

    async fn transform_instruction(
        &self,
        _episode: &EpisodeStartedEvent,
        _instruction: &str,
    ) -> Result<Option<String>, HookError> {
        Ok(None)
    }

    async fn step_completed(&self, _event: StepCompletedEvent) -> Result<(), HookError> {
        Ok(())
    }

    async fn observation_emitted(&self, _event: ObservationEmittedEvent) -> Result<(), HookError> {
        Ok(())
    }

    async fn session_ended(&self, _event: SessionEndedEvent) -> Result<(), HookError> {
        Ok(())
    }

    async fn on_telemetry(&self, _event: TelemetrySnapshotEvent) -> Result<(), HookError> {
        Ok(())
    }

    async fn session_failed(&self, _event: SessionFailedEvent) -> Result<(), HookError> {
        Ok(())
    }

    async fn log(&self, _event: LogEvent) -> Result<(), HookError> {
        Ok(())
    }

    /// For the route alone when `None`. Asked after each step's, observation's and action
    /// transform's fan-out; the loop ignores reasons.
    fn directive(&self, _episode_id: Option<&str>) -> Flow {
        Flow::Continue
    }

    /// Asked once per episode, before its `episode_started`. An episode it declines gets no frame
    /// at all.
    fn wants_renders(&self, _episode: &EpisodeStartedEvent) -> bool {
        true
    }

    /// Asked once per route, before its first reset.
    fn stream_needs(&self, _route: &RuntimeEnvContext) -> StreamNeeds {
        StreamNeeds::unknown()
    }
}
