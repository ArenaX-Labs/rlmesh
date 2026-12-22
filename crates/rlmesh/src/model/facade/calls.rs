//! What a model call runs on the library thread: the [`Core`] (policy, episode
//! store and hooks), the declarations resolved after `load`, and each row's
//! identity.

use std::sync::Arc;

use super::erased::DynPolicy;
use crate::model::context::{EpisodeStore, OwnedContext, PredictContext};
use crate::model::policy::{Corners, SpecArg};
use crate::model::types::EpisodeInfo;
use crate::{EnvContract, Error, Metadata, Result, Value};

#[derive(Clone, Debug, Default)]
pub(crate) struct Row {
    pub(crate) episode_id: String,
    pub(crate) env_id: String,
    pub(crate) seed: Option<i64>,
    pub(crate) env: Option<Arc<EnvContract>>,
}

impl Row {
    pub(crate) fn of(episode: Option<&EpisodeInfo>) -> Row {
        episode.map_or_else(Row::default, |episode| Row {
            episode_id: episode.episode_id.clone(),
            env_id: episode.env_id.clone(),
            seed: episode.seed,
            env: None,
        })
    }
}

#[derive(Debug)]
pub(crate) struct Resolved {
    pub(crate) corners: Corners,
    pub(crate) context: Corners,
    pub(crate) static_native_chunk: Option<u32>,
    pub(crate) native_chunk: Option<u32>,
    pub(crate) allow_fusion: bool,
    pub(crate) spec: Option<SpecArg>,
    pub(crate) workflow_edition: Option<String>,
    pub(crate) type_name: String,
    pub(crate) load_keys: Option<Vec<(String, bool)>>,
    pub(crate) trust_entrypoints: bool,
    pub(crate) reset_options: bool,
    pub(crate) execution_horizon: Option<u32>,
    pub(crate) preprocessor: Preprocessor,
}

/// A policy's preprocess stage, read once after `load`.
#[derive(Clone, Default)]
pub(crate) struct Preprocessor(pub(crate) Option<std::sync::Arc<dyn crate::model::Preprocess>>);

impl std::fmt::Debug for Preprocessor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.0.is_some() {
            "Preprocessor(..)"
        } else {
            "None"
        })
    }
}

impl Resolved {
    pub(crate) fn cadence(&self) -> crate::run::CadenceDecl {
        crate::run::CadenceDecl {
            execution_horizon: self.execution_horizon.map(i128::from),
            timing_execution: match &self.spec {
                Some(SpecArg::ModelSpec(spec)) => spec.timing.execution.map(i128::from),
                _ => None,
            },
            native_chunk: self.native_chunk,
        }
    }

    pub(crate) fn has_chunk(&self) -> bool {
        self.corners.has_chunk()
    }
}

#[allow(clippy::type_complexity)]
pub(crate) struct Core {
    pub(super) policy: Box<dyn DynPolicy>,
    pub(super) corners: Corners,
    pub(super) context: Corners,
    pub(super) store: EpisodeStore,
    pub(super) on_episode_end: Option<Box<dyn FnMut(&str) -> Result<()> + Send>>,
    pub(super) on_close: Option<Box<dyn FnOnce() -> Result<()> + Send>>,
    pub(super) closed: bool,
}

fn batch_len_error(corner: &str, got: usize, want: usize) -> Error {
    Error::model(format!("{corner} returned {got} actions for {want} lanes"))
}

impl Core {
    fn begin_all(&mut self, rows: &[Row]) -> Result<Vec<OwnedContext>> {
        let mut contexts = Vec::with_capacity(rows.len());
        for row in rows {
            match self.store.begin(&row.episode_id, &row.env_id, row.seed) {
                Ok(context) => contexts.push(context.on(row.env.clone())),
                Err(err) => {
                    for context in contexts {
                        self.store.finish(context);
                    }
                    return Err(err);
                }
            }
        }
        Ok(contexts)
    }

    fn finish_all(&mut self, contexts: Vec<OwnedContext>) {
        for context in contexts {
            self.store.finish(context);
        }
    }

    pub(crate) fn reset_options(&mut self, episode: &Metadata) -> Result<Option<Metadata>> {
        self.policy.reset_options(episode)
    }

    pub(crate) fn predict(&mut self, observation: Value, row: &Row) -> Result<Value> {
        if !self.corners.contains(Corners::PREDICT) {
            if !self.corners.contains(Corners::PREDICT_BATCH) {
                let chunk = self.predict_chunk(observation, 1, row)?;
                return crate::model::bridge::split_frames(chunk)?
                    .into_iter()
                    .next()
                    .ok_or_else(|| Error::model("predict_chunk returned an empty chunk"));
            }
            let mut actions = self.predict_batch(vec![observation], std::slice::from_ref(row))?;
            if actions.len() != 1 {
                return Err(batch_len_error("predict_batch", actions.len(), 1));
            }
            return Ok(actions.remove(0));
        }
        if !self.context.contains(Corners::PREDICT) {
            return self.policy.predict(observation, None);
        }
        let mut context = self
            .store
            .begin(&row.episode_id, &row.env_id, row.seed)?
            .on(row.env.clone());
        let result = self.policy.predict(observation, Some(&mut context.view()));
        self.store.finish(context);
        result
    }

    pub(crate) fn predict_batch(
        &mut self,
        observations: Vec<Value>,
        rows: &[Row],
    ) -> Result<Vec<Value>> {
        if !self.context.contains(Corners::PREDICT_BATCH) {
            return self.policy.predict_batch(observations, None);
        }
        let mut contexts = self.begin_all(rows)?;
        let result = {
            let mut views: Vec<PredictContext<'_>> =
                contexts.iter_mut().map(OwnedContext::view).collect();
            self.policy
                .predict_batch(observations, Some(views.as_mut_slice()))
        };
        self.finish_all(contexts);
        result
    }

    pub(crate) fn predict_chunk(
        &mut self,
        observation: Value,
        execution_horizon: u32,
        row: &Row,
    ) -> Result<Value> {
        if !self.corners.contains(Corners::PREDICT_CHUNK) {
            let mut chunks = self.predict_chunk_batch(
                vec![observation],
                execution_horizon,
                std::slice::from_ref(row),
            )?;
            if chunks.len() != 1 {
                return Err(batch_len_error("predict_chunk_batch", chunks.len(), 1));
            }
            return Ok(chunks.remove(0));
        }
        if !self.context.contains(Corners::PREDICT_CHUNK) {
            return self
                .policy
                .predict_chunk(observation, execution_horizon, None);
        }
        let mut context = self
            .store
            .begin(&row.episode_id, &row.env_id, row.seed)?
            .on(row.env.clone());
        let result =
            self.policy
                .predict_chunk(observation, execution_horizon, Some(&mut context.view()));
        self.store.finish(context);
        result
    }

    pub(crate) fn predict_chunk_batch(
        &mut self,
        observations: Vec<Value>,
        execution_horizon: u32,
        rows: &[Row],
    ) -> Result<Vec<Value>> {
        if !self.context.contains(Corners::PREDICT_CHUNK_BATCH) {
            return self
                .policy
                .predict_chunk_batch(observations, execution_horizon, None);
        }
        let mut contexts = self.begin_all(rows)?;
        let result = {
            let mut views: Vec<PredictContext<'_>> =
                contexts.iter_mut().map(OwnedContext::view).collect();
            self.policy.predict_chunk_batch(
                observations,
                execution_horizon,
                Some(views.as_mut_slice()),
            )
        };
        self.finish_all(contexts);
        result
    }

    pub(crate) fn episode_end(&mut self, episode_id: &str) -> Result<()> {
        self.store.end(episode_id);
        match self.on_episode_end.as_mut() {
            Some(hook) => hook(episode_id),
            None => self.policy.on_episode_end(episode_id),
        }
    }

    pub(crate) fn drop_env(&mut self, env_id: &str) {
        self.store.drop_env(env_id);
    }

    pub(super) fn close_hook(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        self.store.clear();
        match self.on_close.take() {
            Some(hook) => hook(),
            None => self.policy.close(),
        }
    }
}
