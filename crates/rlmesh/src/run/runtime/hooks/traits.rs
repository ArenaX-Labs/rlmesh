//! The [`RuntimeHooks`] observer trait and its no-op default.

use async_trait::async_trait;
use bytes::Bytes;

use crate::run::Flow;

use super::{
    ActionReceivedEvent, EpisodeCompletedEvent, EpisodeStartedEvent, LogEvent,
    ObservationEmittedEvent, RuntimeEnvContext, SessionEndedEvent, SessionFailedEvent,
    SessionStartedEvent, StepCompletedEvent, TelemetrySnapshotEvent,
};

/// Error returned by a [`RuntimeHooks`] callback.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum HookError {
    #[error("{0}")]
    Message(String),
}

/// A [`RuntimeHooks`] that ignores every event — the default when a session
/// installs no observer.
#[derive(Debug, Default)]
pub struct NoopRuntimeHooks;

#[async_trait]
impl RuntimeHooks for NoopRuntimeHooks {
    fn stream_needs(&self, _route: &RuntimeEnvContext) -> StreamNeeds {
        StreamNeeds::none()
    }
}

/// What an observer does with a route, as separate facts, for a route whose env may play a
/// chunk of ticks per request: the driver plays chunks only where none of them can tell, and asks
/// the env for what the observer reads. Each fact defaults to the careful value
/// ([`StreamNeeds::unknown`]).
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct StreamNeeds {
    /// It reads every tick's observation.
    pub every_tick: bool,
    /// It transforms actions ([`RuntimeHooks::transform_action`]): the name a refusal gives
    /// the hook that does.
    pub transforms_actions: Option<String>,
    /// Its action transform may run for every tick of a chunk, in tick order, before the first
    /// of them is played: it depends on nothing those ticks change.
    pub transforms_ahead: bool,
    /// It may end an episode or stop the route ([`RuntimeHooks::directive`]).
    pub ends_episodes: bool,
    /// It may reach the env other than through its events: a live env object in this process,
    /// or its render, which a played tick would show ahead of the tick an event is for.
    pub reaches_env: bool,
    /// The renders it reads ([`RenderNeeds`]), of the episodes
    /// [`RuntimeHooks::wants_renders`] keeps. The driver takes them in the env's stream, or
    /// right after the step or reset, so a frame always shows the tick of the event it rides on.
    pub renders: Option<RenderNeeds>,
}

/// Which renders an observer reads. A step's frames ride on
/// [`StepCompletedEvent::renders`](super::StepCompletedEvent), a reset's on
/// [`ObservationEmittedEvent::renders`](super::ObservationEmittedEvent). A lane on the tick the
/// env restarts it by itself (`autoreset_roll`) gets no frame on that step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct RenderNeeds {
    /// Every lane's frame after each step whose count since the episode's reset is a multiple
    /// of this (1: every step).
    pub every_nth: u32,
    /// Also each lane's frame right after its episode starts, before its first step: after the
    /// driver's reset, or after the tick the env restarted the lane by itself.
    pub at_reset: bool,
    /// Also each lane's frame right after the step that ends its episode, on or off the stride,
    /// when the env or the run's step or time cap ends it. An episode a hook ends
    /// ([`RuntimeHooks::directive`]) gets its frame only on the stride.
    pub at_episode_end: bool,
}

impl RenderNeeds {
    /// Every lane's frame after every `every_nth`th step of its episode (0 reads as 1), and none
    /// at its reset or end off the stride.
    pub fn every(every_nth: u32) -> Self {
        Self {
            every_nth: every_nth.max(1),
            at_reset: false,
            at_episode_end: false,
        }
    }
}

impl StreamNeeds {
    /// An observer that has not said what it does: the driver steps the env one request per
    /// tick.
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

    /// An observer that does nothing with the route: it reads no tick, transforms nothing, ends
    /// nothing and never reaches the env.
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

/// Callbacks the driver fans out around the `reset -> predict -> step` loop.
///
/// Lifecycle, progress and log hooks are best-effort: the driver logs a failure
/// and keeps the route moving. The transform hooks
/// ([`Self::transform_observation`], [`Self::transform_action`],
/// [`Self::transform_instruction`]) are fatal: a failed transform fails and
/// shuts down the route. One shared instance serves every concurrent route, so
/// each event carries its route/session identity.
///
/// A transform returns `None` to keep the payload, or leaf slabs of the same
/// space, lanes and leaf layout to send in its place. Each runs once per
/// payload before the observers see it, so `observation_emitted` and
/// `action_received` carry the transformed payload, and the original in
/// `raw_observation` / `raw_action` when a transform replaced it.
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

    /// What the observer asks of the loop for the running episode `episode_id`, or of the
    /// route alone when `None`: [`Flow::EndEpisode`] ends that episode, truncated, and
    /// [`Flow::Stop`] ends every running episode and starts no more. Asked after each step's,
    /// observation's and action transform's fan-out; the loop acts on every answer other than
    /// `Continue` it gets for a running episode, and ignores reasons.
    fn directive(&self, _episode_id: Option<&str>) -> Flow {
        Flow::Continue
    }

    /// Whether the observer reads the renders of the episode `episode` starts
    /// ([`StreamNeeds::renders`]); by default it does. Asked once per episode, before its
    /// `episode_started`. An episode it declines gets no frame at all, so the driver asks the
    /// env for none of them.
    fn wants_renders(&self, _episode: &EpisodeStartedEvent) -> bool {
        true
    }

    /// What the observer does with `route`, a route whose env may play chunks of ticks; by
    /// default [`StreamNeeds::unknown`], which keeps the route on one request per tick. Asked
    /// once per route, before its first reset.
    fn stream_needs(&self, _route: &RuntimeEnvContext) -> StreamNeeds {
        StreamNeeds::unknown()
    }
}
