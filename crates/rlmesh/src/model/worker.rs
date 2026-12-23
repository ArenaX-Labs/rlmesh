#![allow(missing_docs)]

use std::sync::Arc;

use crate::run::runtime::RuntimeReport;

use super::handler::ModelHandler;
use super::local;
use crate::{ConnectAddress, Error, Result};

pub struct ModelWorker<H> {
    handler: H,
}

impl<H> ModelWorker<H> {
    pub fn new(handler: H) -> Self {
        Self { handler }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RunLocalOptions {
    pub env_address: ConnectAddress,
    /// `None` is one episode, or one per seed; `Some(0)` does not even dial.
    pub max_episodes: Option<u64>,
    pub base_seed: Option<i64>,
    pub episode_seeds: Vec<i64>,
    pub trial_index_base: Option<u64>,
    pub max_episode_steps: Option<i64>,
    pub max_episode_seconds: Option<f64>,
    pub close_env: bool,
    /// A run borrows the model: its caller closes it.
    pub close_model: bool,
    pub clock: crate::Clock,
}

impl RunLocalOptions {
    pub fn new(env_address: ConnectAddress) -> Self {
        Self {
            env_address,
            max_episodes: None,
            base_seed: None,
            episode_seeds: Vec::new(),
            trial_index_base: None,
            max_episode_steps: None,
            max_episode_seconds: None,
            close_env: false,
            close_model: false,
            clock: crate::Clock::default(),
        }
    }

    pub fn parse(env_address: &str) -> Result<Self> {
        Ok(Self::new(ConnectAddress::env(env_address)?))
    }

    pub fn for_episodes(mut self, max_episodes: u64) -> Self {
        self.max_episodes = Some(max_episodes);
        self
    }

    pub fn episode_budget(&self) -> Result<u64> {
        let seeds = self.episode_seeds.len() as u64;
        match self.max_episodes {
            None if seeds > 0 => Ok(seeds),
            None => Ok(1),
            Some(episodes) if seeds > 0 && seeds != episodes => Err(Error::Internal(format!(
                "max_episodes={episodes} does not match len(episode_seeds)={seeds}: \
                     pass one seed per episode, or only one of the two"
            ))),
            Some(episodes) => Ok(episodes),
        }
    }

    pub fn base_seed(mut self, base_seed: i64) -> Self {
        self.base_seed = Some(base_seed);
        self
    }

    pub fn clock(mut self, clock: impl Into<crate::Clock>) -> Self {
        self.clock = clock.into();
        self
    }

    pub fn episode_seeds(mut self, episode_seeds: Vec<i64>) -> Self {
        self.episode_seeds = episode_seeds;
        self
    }

    pub fn trial_index_base(mut self, trial_index_base: u64) -> Self {
        self.trial_index_base = Some(trial_index_base);
        self
    }

    pub fn max_episode_steps(mut self, max_episode_steps: i64) -> Self {
        self.max_episode_steps = Some(max_episode_steps);
        self
    }

    pub fn max_episode_seconds(mut self, max_episode_seconds: f64) -> Self {
        self.max_episode_seconds = Some(max_episode_seconds);
        self
    }

    pub fn close_env(mut self, close_env: bool) -> Self {
        self.close_env = close_env;
        self
    }

    pub fn close_model(mut self, close_model: bool) -> Self {
        self.close_model = close_model;
        self
    }
}

impl From<ConnectAddress> for RunLocalOptions {
    fn from(env_address: ConnectAddress) -> Self {
        Self::new(env_address)
    }
}

impl<H: ModelHandler + 'static> ModelWorker<H> {
    /// Blocking: panics inside an async runtime.
    pub fn run_local(self, options: impl Into<RunLocalOptions>) -> Result<RuntimeReport> {
        let runtime = tokio::runtime::Runtime::new()
            .map_err(|err| Error::Internal(format!("failed to create tokio runtime: {err}")))?;
        runtime.block_on(self.run_local_async(options))
    }

    pub async fn run_local_async(
        self,
        options: impl Into<RunLocalOptions>,
    ) -> Result<RuntimeReport> {
        self.run_local_cancellable_async(options, tokio_util::sync::CancellationToken::new())
            .await
    }

    pub async fn run_local_cancellable_async(
        self,
        options: impl Into<RunLocalOptions>,
        cancellation: tokio_util::sync::CancellationToken,
    ) -> Result<RuntimeReport> {
        self.run_local_hooked_async(
            options,
            cancellation,
            Arc::new(crate::run::runtime::NoopRuntimeHooks),
        )
        .await
    }

    pub async fn run_local_hooked_async(
        mut self,
        options: impl Into<RunLocalOptions>,
        cancellation: tokio_util::sync::CancellationToken,
        hooks: Arc<dyn crate::run::runtime::RuntimeHooks>,
    ) -> Result<RuntimeReport> {
        let options = options.into();
        let close_model = options.close_model;
        let result = local::run_local(&mut self.handler, options, cancellation, hooks).await;
        if !close_model {
            return result;
        }
        let close_result = self.handler.on_close().await;
        crate::error::join_results(result, close_result, "local model run failed")
    }
}
