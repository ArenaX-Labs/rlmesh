#![allow(missing_docs)]

use std::sync::Arc;

use async_trait::async_trait;

use super::types::{EpisodeInfo, ModelObservation};
use crate::lockstep::robot_env::Drives;
use crate::{Result, binding::spaces};

/// Resolves per-env adapter state (e.g. an env→model adapter) when an adapter is
/// resolved.
///
/// Obtained once from [`ModelHandler::route_setup`] and shared across every env, it runs
/// without the predict lock, so implementations synchronize their own state. An env's
/// adapter is resolved before that env's first predict and never re-resolved while one of
/// its predicts is in flight.
#[async_trait]
pub trait ModelRouteSetup: Send + Sync {
    /// Resolve and cache the adapter for `env_id` from its `env_contract`, and answer what
    /// the resolved route needs back. An error fails resolution, so the route never predicts.
    /// A later call for the same `env_id` replaces the adapter.
    async fn resolve_adapter(
        &self,
        env_id: &str,
        env_contract: &spaces::EnvContract,
        options: ResolveOptions,
    ) -> Result<RouteNeeds>;

    /// Drop the route-local per-episode adapter state (an engine's episode-keyed frame
    /// windows) for `env_id`'s ended `episode_ids` at `ResetAdapter` — empty means all of
    /// the env's. Runs off the predict lock, before [`ModelHandler::reset_adapter`], and never
    /// overlaps a predict on the same env. Defaults to a no-op.
    async fn reset_adapter(&self, _env_id: &str, _episode_ids: &[String]) -> Result<()> {
        Ok(())
    }

    /// Tear down the adapter cached for `env_id` at `ReleaseAdapter`, so a long-lived
    /// server does not retain per-env state for every session it ever served.
    async fn release_adapter(&self, _env_id: &str) -> Result<()> {
        Ok(())
    }
}

/// The runtime-pinned knobs a route resolves against, carried on
/// `ResolveAdapter`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResolveOptions {
    /// How many actions of each predicted chunk the run needs (1 = no chunking): those it
    /// executes before replanning, and the ones a latency drops before them. The model returns
    /// its native chunk and the run takes this prefix of it, after checking its cadence and
    /// latency against [`RouteNeeds::native_chunk`]. At most
    /// [`MAX_EXECUTION_HORIZON`](rlmesh_adapters::v1::MAX_EXECUTION_HORIZON).
    pub execution_horizon: u32,
    /// Whether the runtime will deliver observation-history frames on `Predict` (every env
    /// step it executed from a replayed chunk without predicting). Without it, a stacked
    /// adapter is refused at a horizon above 1.
    pub delivers_history: bool,
}

/// What a resolved route needs from the runtime, answered on
/// `ResolveAdapterResponse`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RouteNeeds {
    /// The model's native chunk length K: how many per-step actions one chunk corner call
    /// returns.
    pub native_chunk: Option<u32>,
    /// Set when the runtime offered observation history
    /// ([`ResolveOptions::delivers_history`]) and this route's adapter keeps a
    /// frame window: the runtime must then deliver every replayed step as a
    /// history row on the next predict, stamped with steps.
    pub history: Option<HistoryNeeds>,
    /// What the route's adapter resolve tolerated or applied (a zero-filled
    /// camera, an allowed projection): carried into the run's result.
    pub advisories: Vec<rlmesh_adapters::v1::Advisory>,
    /// Whether the model computes chunks of actions (a chunk or chunk-batch corner); `None`
    /// when the route cannot tell.
    pub chunks: Option<bool>,
    /// The observation leaves the route's adapter reads, as key paths from the root: `None`
    /// when the route cannot tell, or its adapter reads the whole observation.
    pub reads: Option<Vec<Vec<String>>>,
}

/// The frame windows a route keeps, answered on `ResolveAdapterResponse.history`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HistoryNeeds {
    /// Canonical placement keys of the stacked inputs (informational: the
    /// runtime sends whole observations per history row).
    pub keys: Vec<String>,
    /// Whether the runtime may send pruned rows (only the keys' leaves). Always
    /// `false` today.
    pub prunable: bool,
}

/// One predict's per-lane action plus any open-loop chunk replay frames.
#[derive(Debug)]
pub struct PredictFrames {
    /// Frame 0: one action per lane, applied this step.
    pub actions: Vec<spaces::SpaceValue>,
    /// Future-step frames (`replay[step][lane]`), applied without calling the model again;
    /// `replay[j]` is for step `j + 1`. Empty when not chunking.
    pub replay: Vec<Vec<spaces::SpaceValue>>,
}

impl PredictFrames {
    /// Assemble a predict's frames from each lane's executed frames (frame 0 first).
    /// Lanes may differ in length; the replay runs only as far as the shortest lane.
    ///
    /// # Errors
    ///
    /// Fails when a lane has no frame.
    pub fn from_lane_frames(lanes: Vec<Vec<spaces::SpaceValue>>) -> crate::Result<Self> {
        let replay_len = lanes
            .iter()
            .map(|frames| frames.len().saturating_sub(1))
            .min()
            .unwrap_or(0);
        let mut actions = Vec::with_capacity(lanes.len());
        let mut replay: Vec<Vec<spaces::SpaceValue>> = (0..replay_len)
            .map(|_| Vec::with_capacity(lanes.len()))
            .collect();
        for frames in lanes {
            let mut frames = frames.into_iter();
            actions.push(frames.next().ok_or_else(|| {
                crate::Error::invalid_argument("a chunked model returned an empty action chunk")
            })?);
            for (step, frame) in frames.take(replay_len).enumerate() {
                replay[step].push(frame);
            }
        }
        Ok(Self { actions, replay })
    }
}

/// Engine-held per-episode adapter state at a model endpoint, as stamped on
/// predict responses: episodes with live frame-stack windows and the bytes
/// those windows hold.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeldState {
    /// Episodes with live frame-stack windows across all routes.
    pub episodes: u64,
    /// Bytes those windows hold.
    pub bytes: u64,
}

/// User policy plus episode lifecycle hooks.
///
/// The handler is never invoked concurrently: `predict` and the hooks take `&mut self`,
/// one call at a time.
#[async_trait]
pub trait ModelHandler: Send {
    /// Produce an action for `observation`.
    ///
    /// Read it with [`decoded_lanes`](ModelObservation::decoded_lanes) (or
    /// [`decoded`](ModelObservation::decoded) for a single-env route) and return one action
    /// per lane: the `Vec`'s length is `observation.num_envs`. Return
    /// [`Error::model`](crate::Error::model) or
    /// [`Error::model_recoverable`](crate::Error::model_recoverable) to decline a request.
    async fn predict(&mut self, observation: ModelObservation) -> Result<Vec<spaces::SpaceValue>>;

    /// Produce an action for `observation` plus any open-loop chunk replay frames
    /// (action chunking). The default calls [`predict`](Self::predict) and emits no replay
    /// frames; [`PredictFrames::actions`] keeps its one-per-lane length.
    async fn predict_chunked(&mut self, observation: ModelObservation) -> Result<PredictFrames> {
        Ok(PredictFrames {
            actions: self.predict(observation).await?,
            replay: Vec::new(),
        })
    }

    /// Produce action frames for a batch of routed observations in one call.
    ///
    /// Each observation belongs to a different route, with its own adapter and horizon. The
    /// default calls [`predict_chunked`](Self::predict_chunked) per group in order; override
    /// it to fuse the groups into one forward. The result aligns 1:1 and in order with
    /// `observations`, each group with its own `Result`, so one group's failure does not
    /// fail the others.
    async fn predict_grouped(
        &mut self,
        observations: Vec<ModelObservation>,
    ) -> Vec<Result<PredictFrames>> {
        let mut results = Vec::with_capacity(observations.len());
        for observation in observations {
            results.push(self.predict_chunked(observation).await);
        }
        results
    }

    /// Whether [`predict_grouped`](Self::predict_grouped) fuses its groups into one
    /// forward, so a served model gains from coalescing requests into one call.
    fn fuses_groups(&self) -> bool {
        false
    }

    /// Engine-held per-episode adapter state (frame-stack windows) at this endpoint, summed
    /// across routes — the state that grows with concurrent episodes and shrinks on
    /// episode-end GC.
    fn held_state(&self) -> Option<HeldState> {
        None
    }

    /// Adapter time (obs assembly + action apply) inside the last predict-family call, in
    /// nanoseconds — the share of the handler's own work that was RLMesh adapter transform
    /// rather than the model's forward.
    fn take_adapter_ns(&mut self) -> u64 {
        0
    }

    /// What a model served elsewhere measured answering the last predict-family call: its
    /// own total and phases (decode, user, encode, queue, in flight), each its request's
    /// share of a batch it fused. Read-and-clear. `None` (the default) for a handler
    /// answering in process, which the caller times itself.
    fn take_endpoint_timing(&mut self) -> Option<(Option<u64>, crate::timing::EndpointPhases)> {
        None
    }

    /// How many lanes rode the forward the last predict-family call was answered in, when
    /// this handler knows it better than its caller: one in front of a batching pool, which
    /// fused this call's groups with other callers' rows. Recorded as the `group.size`
    /// metric; read-and-clear. `None` (the default) records the number of groups in the call.
    fn take_group_size(&mut self) -> Option<u64> {
        None
    }

    /// Per-route setup invoked at `ResolveAdapter`, before any `predict` on the route.
    /// Obtained once when serving begins and run off the predict lock (see
    /// [`ModelRouteSetup`]). `None` (the default) means no per-route setup.
    fn route_setup(&self) -> Option<Arc<dyn ModelRouteSetup>> {
        None
    }

    /// Drop per-episode policy/adapter state for the given episodes (the explicit
    /// `ResetAdapter` op), fired when episodes end. Empty `episode_ids` means all of the
    /// env's episodes; the adapter stays resolved (see
    /// [`ModelRouteSetup::release_adapter`]). Runs under the predict lock, after
    /// [`ModelRouteSetup::reset_adapter`]. Episode ids never repeat, so a missed call only
    /// leaks memory. Defaults to a no-op.
    async fn reset_adapter(&mut self, _env_id: &str, _episode_ids: Vec<String>) -> Result<()> {
        Ok(())
    }

    /// Called once when the worker/session shuts down. Defaults to a no-op.
    async fn on_close(&mut self) -> Result<()> {
        Ok(())
    }

    /// The workflow edition a model served elsewhere declares in its describe envelope.
    async fn workflow_edition(&mut self) -> Result<Option<String>> {
        Ok(None)
    }

    /// The execution horizon a model served elsewhere reports in its describe envelope: the one
    /// its `load` chose, else its spec's `timing.execution`. `None` (the default) for a handler
    /// answering in process, whose declarations its caller holds.
    async fn reported_execution_horizon(&mut self) -> Result<Option<u32>> {
        Ok(None)
    }

    /// Whether a model served elsewhere computes chunks of actions, from the corners its
    /// describe envelope lists. `None` (the default) when it lists none, and for a handler
    /// answering in process, whose declarations its caller holds.
    async fn reported_chunks(&mut self) -> Result<Option<bool>> {
        Ok(None)
    }

    /// The robot parts the model drives, by the action roles its spec outputs. A wall-clock
    /// run refuses the default, [`Drives::Unknown`]: it commands no part it was not told of.
    async fn drives(&mut self) -> Result<Drives> {
        Ok(Drives::Unknown)
    }

    /// Whether the model honours [`ModelObservation::starts`](crate::model::ModelObservation::starts):
    /// a model served elsewhere says so in its server's accept; a handler answering in process
    /// is handed the starts and honours them (the default).
    async fn takes_chunk_starts(&mut self) -> Result<bool> {
        Ok(true)
    }

    /// The options this model adds to the env resets that start its episodes, obtained once
    /// when a run begins and called off the predict lock (see [`ModelResetOptions`]).
    fn reset_options(&self) -> Option<Arc<dyn ModelResetOptions>> {
        None
    }

    /// The preprocess stage of this handler's predicts, when it splits them: obtained once and
    /// run outside the predict lock (see [`ModelPreprocess`]), its result then forwarded through
    /// [`predict_preprocessed`](Self::predict_preprocessed) under the lock. `None` (the default)
    /// answers every predict through [`predict_grouped`](Self::predict_grouped).
    fn preprocess_stage(&self) -> Option<Arc<dyn ModelPreprocess>> {
        None
    }

    /// The forward of a grouped predict whose groups [`ModelPreprocess::preprocess`] preprocessed: one
    /// result per group, in order, as [`predict_grouped`](Self::predict_grouped) answers.
    async fn predict_preprocessed(
        &mut self,
        preprocessed: PreprocessedBatch,
    ) -> Vec<Result<PredictFrames>> {
        (0..preprocessed.groups())
            .map(|_| {
                Err(crate::Error::Internal(
                    "this model has no preprocess stage".to_string(),
                ))
            })
            .collect()
    }
}

/// The part of a grouped predict that runs before the model's forward and outside its lock:
/// one batch at a time, while the batch before it is in its forward.
#[async_trait]
pub trait ModelPreprocess: Send + Sync {
    /// Preprocess `observations` for one forward through
    /// [`ModelHandler::predict_preprocessed`]. A group whose preprocessing fails carries the error
    /// to its result there.
    async fn preprocess(&self, observations: Vec<ModelObservation>) -> PreprocessedBatch;
}

/// A grouped predict after its preprocess stage, opaque to everything but the handler that
/// preprocessed it.
pub struct PreprocessedBatch {
    groups: usize,
    value: Box<dyn std::any::Any + Send>,
}

impl PreprocessedBatch {
    /// `value` preprocessed for a predict of `groups` groups.
    pub fn new<T: std::any::Any + Send>(groups: usize, value: T) -> Self {
        Self {
            groups,
            value: Box::new(value),
        }
    }

    /// How many groups the predict has.
    pub fn groups(&self) -> usize {
        self.groups
    }

    /// The value, when it is a `T`; else `self` back.
    ///
    /// # Errors
    ///
    /// Returns `self` when the value is not a `T`.
    pub fn downcast<T: std::any::Any>(self) -> std::result::Result<T, Self> {
        let groups = self.groups;
        self.value
            .downcast::<T>()
            .map(|value| *value)
            .map_err(|value| Self { groups, value })
    }
}

impl std::fmt::Debug for PreprocessedBatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreprocessedBatch")
            .field("groups", &self.groups)
            .finish_non_exhaustive()
    }
}

/// The options a model adds to the env reset that starts one of its episodes, merged
/// under the runtime's own reserved keys.
#[async_trait]
pub trait ModelResetOptions: Send + Sync {
    /// The options for `episode`, which a reset is about to start as trial
    /// `trial_index`; `None` adds none.
    async fn reset_options(
        &self,
        episode: &EpisodeInfo,
        trial_index: Option<u64>,
    ) -> Result<Option<rlmesh_spaces::MetaMap>>;
}

macro_rules! forward_handler {
    ($($ty:ty),*) => {$(
#[async_trait]
impl<H: ModelHandler + ?Sized> ModelHandler for $ty {
    async fn predict(&mut self, observation: ModelObservation) -> Result<Vec<spaces::SpaceValue>> {
        (**self).predict(observation).await
    }

    async fn predict_chunked(&mut self, observation: ModelObservation) -> Result<PredictFrames> {
        (**self).predict_chunked(observation).await
    }

    async fn predict_grouped(
        &mut self,
        observations: Vec<ModelObservation>,
    ) -> Vec<Result<PredictFrames>> {
        (**self).predict_grouped(observations).await
    }

    fn fuses_groups(&self) -> bool {
        (**self).fuses_groups()
    }

    fn held_state(&self) -> Option<HeldState> {
        (**self).held_state()
    }

    fn take_adapter_ns(&mut self) -> u64 {
        (**self).take_adapter_ns()
    }

    fn take_endpoint_timing(&mut self) -> Option<(Option<u64>, crate::timing::EndpointPhases)> {
        (**self).take_endpoint_timing()
    }

    fn take_group_size(&mut self) -> Option<u64> {
        (**self).take_group_size()
    }

    fn route_setup(&self) -> Option<Arc<dyn ModelRouteSetup>> {
        (**self).route_setup()
    }

    async fn reset_adapter(&mut self, env_id: &str, episode_ids: Vec<String>) -> Result<()> {
        (**self).reset_adapter(env_id, episode_ids).await
    }

    async fn on_close(&mut self) -> Result<()> {
        (**self).on_close().await
    }

    async fn workflow_edition(&mut self) -> Result<Option<String>> {
        (**self).workflow_edition().await
    }

    async fn reported_execution_horizon(&mut self) -> Result<Option<u32>> {
        (**self).reported_execution_horizon().await
    }

    async fn reported_chunks(&mut self) -> Result<Option<bool>> {
        (**self).reported_chunks().await
    }

    async fn drives(&mut self) -> Result<Drives> {
        (**self).drives().await
    }

    async fn takes_chunk_starts(&mut self) -> Result<bool> {
        (**self).takes_chunk_starts().await
    }

    fn reset_options(&self) -> Option<Arc<dyn ModelResetOptions>> {
        (**self).reset_options()
    }

    fn preprocess_stage(&self) -> Option<Arc<dyn ModelPreprocess>> {
        (**self).preprocess_stage()
    }

    async fn predict_preprocessed(&mut self, preprocessed: PreprocessedBatch) -> Vec<Result<PredictFrames>> {
        (**self).predict_preprocessed(preprocessed).await
    }
}
    )*};
}

forward_handler!(Box<H>, &mut H);
