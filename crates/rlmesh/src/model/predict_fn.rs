#![allow(missing_docs)]

use super::types::EpisodeInfo;
use async_trait::async_trait;
use rlmesh_adapters::v1::{CustomTransform, EncodingTransform, ResolvedAdapter, Value};

use crate::binding::spaces::{EnvContract, SpaceSpec, SpaceValue};
use crate::lockstep::robot_env::Drives;
use crate::{Result, model::types::ModelObservation};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Corner {
    Predict,
    PredictChunk,
    PredictBatch,
    PredictChunkBatch,
}

impl Corner {
    pub fn is_batched(self) -> bool {
        matches!(self, Corner::PredictBatch | Corner::PredictChunkBatch)
    }

    pub fn name(self) -> &'static str {
        match self {
            Corner::Predict => "predict",
            Corner::PredictChunk => "predict_chunk",
            Corner::PredictBatch => "predict_batch",
            Corner::PredictChunkBatch => "predict_chunk_batch",
        }
    }
}

/// Opaque to the runtime.
pub struct Preprocessed(Box<dyn std::any::Any + Send>);

impl Preprocessed {
    pub fn new<T: std::any::Any + Send>(value: T) -> Self {
        Self(Box::new(value))
    }

    /// Returns `self` when the value is no `T`.
    pub fn downcast<T: std::any::Any>(self) -> std::result::Result<T, Self> {
        self.0.downcast::<T>().map(|value| *value).map_err(Self)
    }
}

impl std::fmt::Debug for Preprocessed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Preprocessed(..)")
    }
}

#[derive(Debug)]
pub struct SpecLessGroup {
    pub observation: ModelObservation,
    pub horizon: u32,
    /// May share one batched corner call with other groups.
    pub fused: bool,
}

/// Methods take `&self` and may run on a blocking worker: per-episode state lives in the host's
/// model.
pub trait PredictFn: Send + Sync {
    /// `episode` is `None` on the fused grouped path.
    fn predict(&self, model_input: Value, episode: Option<&EpisodeInfo>) -> Result<Value>;

    /// The leading axis is the chunk. `execution_horizon` counts the actions executed and those a
    /// latency drops; the engine takes that prefix, so a fixed-size head may ignore it.
    fn predict_chunk(
        &self,
        _model_input: Value,
        _execution_horizon: u32,
        _episode: Option<&EpisodeInfo>,
    ) -> Result<Option<Value>> {
        Ok(None)
    }

    /// Without one, a horizon above 1 is inactive and the run replans every step.
    fn has_chunk(&self) -> bool {
        false
    }

    /// `episodes` is row-aligned with `inputs`.
    fn predict_batch(&self, _inputs: Vec<Value>, _episodes: &[EpisodeInfo]) -> Result<Vec<Value>> {
        Err(crate::Error::model("predict_batch is not implemented"))
    }

    fn has_batch(&self) -> bool {
        false
    }

    fn predict_chunk_batch(
        &self,
        _inputs: Vec<Value>,
        _execution_horizon: u32,
        _episodes: &[EpisodeInfo],
    ) -> Result<Vec<Value>> {
        Err(crate::Error::model(
            "predict_chunk_batch is not implemented",
        ))
    }

    fn has_chunk_batch(&self) -> bool {
        false
    }

    /// The whole observation, batched: one action per lane.
    fn predict_spec_less(&self, observation: ModelObservation) -> Result<Vec<SpaceValue>>;

    fn predict_spec_less_chunked(
        &self,
        observation: ModelObservation,
        _execution_horizon: u32,
    ) -> Result<super::handler::PredictFrames> {
        Ok(super::handler::PredictFrames {
            actions: self.predict_spec_less(observation)?,
            replay: Vec::new(),
        })
    }

    /// One outcome per group, in order, so that a failure stays its own.
    fn predict_spec_less_grouped(
        &self,
        groups: Vec<(ModelObservation, u32)>,
    ) -> Vec<Result<super::handler::PredictFrames>> {
        groups
            .into_iter()
            .map(|(observation, horizon)| self.predict_spec_less_chunked(observation, horizon))
            .collect()
    }

    /// Off by default: the batched corners must be lane-independent.
    fn allow_fusion(&self) -> bool {
        false
    }

    /// A declared length is enforced; `None` takes the `min(len, execution_horizon)` prefix.
    fn native_chunk(&self) -> Option<u32> {
        None
    }

    /// Once per id. No hook marks an episode's begin: reset its state here.
    fn on_episode_end(&self, _episode_id: &str) -> Result<()> {
        Ok(())
    }

    fn on_close(&self) -> Result<()> {
        Ok(())
    }

    /// Every episode of that env, silently: no episode-end hook fires.
    fn on_route_reset(&self, _env_id: &str) -> Result<()> {
        Ok(())
    }

    fn has_reset_options(&self) -> bool {
        false
    }

    fn reset_options(
        &self,
        _episode: &EpisodeInfo,
        _trial_index: Option<u64>,
    ) -> Result<Option<rlmesh_spaces::MetaMap>> {
        Ok(None)
    }

    /// Silently: no episode-end hook fires.
    fn on_route_release(&self, _env_id: &str) -> Result<()> {
        Ok(())
    }

    /// The stage runs outside the model's lock, while another batch is in its forward.
    fn has_preprocess(&self) -> bool {
        false
    }

    /// Asked only when [`has_preprocess`](Self::has_preprocess) is true.
    fn preprocesses(&self, _corner: Corner) -> bool {
        false
    }

    /// Outside the model's lock, one at a time: it must not read or change per-episode state. An
    /// error fails every lane of the call.
    fn preprocess(
        &self,
        corner: Corner,
        _inputs: Vec<Value>,
        _episodes: &[EpisodeInfo],
    ) -> Result<Preprocessed> {
        Err(crate::Error::model(format!(
            "{} has no preprocess stage",
            corner.name()
        )))
    }

    fn predict_preprocessed(
        &self,
        corner: Corner,
        _preprocessed: Preprocessed,
        _execution_horizon: u32,
        _episodes: &[EpisodeInfo],
    ) -> Result<Vec<Value>> {
        Err(crate::Error::model(format!(
            "{} has no preprocess stage",
            corner.name()
        )))
    }

    /// Outside the model's lock.
    fn preprocess_spec_less(&self, groups: Vec<SpecLessGroup>) -> Preprocessed {
        Preprocessed::new(groups)
    }

    /// One outcome per group, in order.
    fn predict_spec_less_preprocessed(
        &self,
        preprocessed: Preprocessed,
        groups: usize,
    ) -> Vec<Result<super::handler::PredictFrames>> {
        let Ok(spec_less) = preprocessed.downcast::<Vec<SpecLessGroup>>() else {
            return (0..groups)
                .map(|_| {
                    Err(crate::Error::Internal(
                        "spec-less preprocess returned a value its forward does not take".into(),
                    ))
                })
                .collect();
        };
        let mut outcomes: Vec<Option<Result<super::handler::PredictFrames>>> =
            (0..spec_less.len()).map(|_| None).collect();
        let mut fused_indices = Vec::new();
        let mut fused = Vec::new();
        for (index, group) in spec_less.into_iter().enumerate() {
            if group.fused {
                fused_indices.push(index);
                fused.push((group.observation, group.horizon));
            } else {
                outcomes[index] =
                    Some(self.predict_spec_less_chunked(group.observation, group.horizon));
            }
        }
        if !fused.is_empty() {
            let served = self.predict_spec_less_grouped(fused);
            if served.len() == fused_indices.len() {
                for (index, outcome) in fused_indices.into_iter().zip(served) {
                    outcomes[index] = Some(outcome);
                }
            }
        }
        outcomes
            .into_iter()
            .map(|outcome| {
                outcome.unwrap_or_else(|| {
                    Err(crate::Error::Internal(
                        "spec-less grouped predict left a group unserved".into(),
                    ))
                })
            })
            .collect()
    }
}

pub struct RouteConfig {
    pub(crate) adapter: ResolvedAdapter,
    pub(crate) observation_space: SpaceSpec,
    pub(crate) action_space: SpaceSpec,
    pub(crate) customs: Box<dyn CustomTransform + Send + Sync>,
    pub(crate) encodings: Box<dyn EncodingTransform + Send + Sync>,
    pub(crate) execution_horizon: u32,
    pub(crate) delivers_history: bool,
}

impl RouteConfig {
    pub fn new(
        adapter: ResolvedAdapter,
        observation_space: SpaceSpec,
        action_space: SpaceSpec,
        customs: Box<dyn CustomTransform + Send + Sync>,
        encodings: Box<dyn EncodingTransform + Send + Sync>,
    ) -> Self {
        Self {
            adapter,
            observation_space,
            action_space,
            customs,
            encodings,
            execution_horizon: 1,
            delivers_history: false,
        }
    }
}

/// Runs off the predict lock, so it may block.
#[async_trait]
pub trait RouteResolver: Send + Sync {
    /// `None` is a route without a spec; an error fails the route.
    async fn resolve(
        &self,
        route_key: &str,
        env_contract: &EnvContract,
    ) -> Result<Option<RouteConfig>>;

    fn drives(&self) -> Result<Drives> {
        Ok(Drives::Unknown)
    }
}
