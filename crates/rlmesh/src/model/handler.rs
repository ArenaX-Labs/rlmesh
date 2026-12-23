#![allow(missing_docs)]

use std::sync::Arc;

use async_trait::async_trait;

use super::types::{EpisodeInfo, ModelObservation};
use crate::Result;
use crate::lockstep::robot_env::Drives;
use rlmesh_spaces as spaces;

/// Runs without the predict lock, so it synchronises its own state. An env's adapter is resolved
/// before its first predict, and never again while one is in flight.
#[async_trait]
pub trait ModelRouteSetup: Send + Sync {
    /// An error fails the resolution, so the route never predicts. A later call replaces the
    /// adapter.
    async fn resolve_adapter(
        &self,
        env_id: &str,
        env_contract: &spaces::EnvContract,
        options: ResolveOptions,
    ) -> Result<RouteNeeds>;

    /// No ids means all of the env's. Off the predict lock, before [`ModelHandler::reset_adapter`],
    /// and never beside a predict on that env.
    async fn reset_adapter(&self, _env_id: &str, _episode_ids: &[String]) -> Result<()> {
        Ok(())
    }

    /// Otherwise a long-lived server keeps the state of every env it ever served.
    async fn release_adapter(&self, _env_id: &str) -> Result<()> {
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResolveOptions {
    /// The actions a run executes before it replans and those a latency drops before them; 1 is no
    /// chunking.
    pub execution_horizon: u32,
    /// Without it, a stacked adapter is refused at a horizon above 1.
    pub delivers_history: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RouteNeeds {
    pub native_chunk: Option<u32>,
    /// When set, the next predict must carry every replayed step, stamped.
    pub history: Option<HistoryNeeds>,
    pub advisories: Vec<rlmesh_adapters::v1::Advisory>,
    /// `None` when the route cannot tell.
    pub chunks: Option<bool>,
    /// Key paths from the root; `None` when the route cannot tell or reads the whole observation.
    pub reads: Option<Vec<Vec<String>>>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HistoryNeeds {
    /// Informational: each history row carries whole observations.
    pub keys: Vec<String>,
    /// Always `false` today.
    pub prunable: bool,
}

#[derive(Debug)]
pub struct PredictFrames {
    pub actions: Vec<spaces::SpaceValue>,
    /// `replay[step][lane]`: `replay[j]` is for step `j + 1`.
    pub replay: Vec<Vec<spaces::SpaceValue>>,
}

impl PredictFrames {
    /// The replay runs only as far as the shortest lane.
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeldState {
    pub episodes: u64,
    pub bytes: u64,
}

/// Never called concurrently.
#[async_trait]
pub trait ModelHandler: Send {
    /// One action per lane.
    async fn predict(&mut self, observation: ModelObservation) -> Result<Vec<spaces::SpaceValue>>;

    async fn predict_chunked(&mut self, observation: ModelObservation) -> Result<PredictFrames> {
        Ok(PredictFrames {
            actions: self.predict(observation).await?,
            replay: Vec::new(),
        })
    }

    /// Each observation is another route's: one result per group, in order, so that a failure stays
    /// its own.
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

    fn fuses_groups(&self) -> bool {
        false
    }

    fn held_state(&self) -> Option<HeldState> {
        None
    }

    /// The adapter's share of the last predict, cleared by the read.
    fn take_adapter_ns(&mut self) -> u64 {
        0
    }

    /// Each its request's share of a fused batch, cleared by the read. `None` for a handler in this
    /// process, which the caller times itself.
    fn take_endpoint_timing(&mut self) -> Option<(Option<u64>, crate::timing::EndpointPhases)> {
        None
    }

    /// The `group.size` metric of a handler in front of a batching pool, which also fuses other
    /// callers' rows. Cleared by the read.
    fn take_group_size(&mut self) -> Option<u64> {
        None
    }

    /// Obtained once, and run off the predict lock.
    fn route_setup(&self) -> Option<Arc<dyn ModelRouteSetup>> {
        None
    }

    /// No ids means all of the env's. Under the predict lock, after
    /// [`ModelRouteSetup::reset_adapter`]. Episode ids never repeat, so a missed call only leaks
    /// memory.
    async fn reset_adapter(&mut self, _env_id: &str, _episode_ids: Vec<String>) -> Result<()> {
        Ok(())
    }

    async fn on_close(&mut self) -> Result<()> {
        Ok(())
    }

    /// For a model served elsewhere.
    async fn workflow_edition(&mut self) -> Result<Option<String>> {
        Ok(None)
    }

    /// `None` for a handler in this process, whose declarations its caller holds.
    async fn reported_execution_horizon(&mut self) -> Result<Option<u32>> {
        Ok(None)
    }

    /// `None` for a handler in this process, whose declarations its caller holds.
    async fn reported_chunks(&mut self) -> Result<Option<bool>> {
        Ok(None)
    }

    /// A wall-clock run refuses [`Drives::Unknown`]: it commands no part it was not told of.
    async fn drives(&mut self) -> Result<Drives> {
        Ok(Drives::Unknown)
    }

    /// A handler in this process is handed the starts and honours them.
    async fn takes_chunk_starts(&mut self) -> Result<bool> {
        Ok(true)
    }

    /// Obtained once when a run begins, and called off the predict lock.
    fn reset_options(&self) -> Option<Arc<dyn ModelResetOptions>> {
        None
    }

    /// Obtained once, and run off the predict lock.
    fn preprocess_stage(&self) -> Option<Arc<dyn ModelPreprocess>> {
        None
    }

    /// One result per group, in order.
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

/// One batch at a time, while the batch before it is in its forward.
#[async_trait]
pub trait ModelPreprocess: Send + Sync {
    /// A group that fails carries its error to its result in
    /// [`ModelHandler::predict_preprocessed`].
    async fn preprocess(&self, observations: Vec<ModelObservation>) -> PreprocessedBatch;
}

/// Opaque to all but the handler that made it.
pub struct PreprocessedBatch {
    groups: usize,
    value: Box<dyn std::any::Any + Send>,
}

impl PreprocessedBatch {
    pub fn new<T: std::any::Any + Send>(groups: usize, value: T) -> Self {
        Self {
            groups,
            value: Box::new(value),
        }
    }

    pub fn groups(&self) -> usize {
        self.groups
    }

    /// Returns `self` when the value is no `T`.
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

/// Merged under the runtime's reserved keys.
#[async_trait]
pub trait ModelResetOptions: Send + Sync {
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
