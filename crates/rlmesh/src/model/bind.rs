//! A model bound to one env, stepped by hand: `Model.bind(target)`.
#![allow(missing_docs)]

use std::collections::VecDeque;
use std::sync::Arc;

use bytes::Bytes;
use rlmesh_spaces::leaves::{decode_leaf_slab, encode_leaf_slab};
use rlmesh_spaces::{EnvContract, MetaMap, SpaceValue};

use super::handler::{ModelHandler, ModelResetOptions, ModelRouteSetup, ResolveOptions};
use super::local::LockstepEnv;
use super::types::{EpisodeInfo, HistoryFrame, ModelObservation, ModelRouteContext};
use crate::env::client::lockstep_error;
use crate::lockstep::LockstepClient;
use crate::{Error, Result};

struct Episode {
    info: EpisodeInfo,
    observation: Vec<Bytes>,
    step: i64,
    replay: VecDeque<SpaceValue>,
    history: Vec<HistoryFrame>,
    done: bool,
}

/// One env step through a [`Binding`].
pub struct BoundStep {
    /// The next observation.
    pub observation: SpaceValue,
    /// The step's reward.
    pub reward: f64,
    /// Whether the env reported a terminal state.
    pub terminated: bool,
    /// Whether the episode was cut short.
    pub truncated: bool,
    /// The step's info.
    pub info: Option<MetaMap>,
    /// The env's step round trip.
    pub env: std::time::Duration,
}

/// A model bound to one env lane.
pub struct Binding {
    handler: Box<dyn ModelHandler>,
    setup: Option<Arc<dyn ModelRouteSetup>>,
    reset_options: Option<Arc<dyn ModelResetOptions>>,
    client: LockstepClient,
    contract: Arc<EnvContract>,
    env_id: String,
    history: bool,
    replan_every: u32,
    episode: Option<Episode>,
    driver_defaults: crate::editions::DriverDefaults,
}

impl Binding {
    /// Binds `handler` to the env at the session address `address` and
    /// resolves its route. Each step runs at most the first `execution_horizon` actions of a
    /// chunk the model returns; `None` follows the env's chunk
    /// ([`replan_cadence`](crate::binding::replan_cadence)).
    pub async fn connect(
        handler: Box<dyn ModelHandler>,
        address: &str,
        execution_horizon: Option<u32>,
        connect: crate::lockstep::ConnectOptions,
    ) -> Result<Self> {
        let address = &crate::address::env_address(address);
        if let Some(why) = crate::address::bare_port(address) {
            return Err(Error::invalid_argument(format!(
                "Model.bind({address:?}): {why}"
            )));
        }
        if !crate::address::is_v2(address) {
            let address = crate::address::redact(address);
            return Err(Error::invalid_argument(format!(
                "Model.bind({address:?}): a v1 env endpoint, which rlmesh 0.2 no longer dials; \
                 serve the env at a session address (EnvServer(env, \":0/name\")), or pass the \
                 env object itself"
            )));
        }
        let connected = LockstepEnv::connect(address, connect).await?;
        if connected.num_envs != 1 {
            return Err(Error::invalid_argument(format!(
                "Model.bind drives one env lane and this env serves {}: run it with \
                 Model.run, or serve its lanes as envs of their own",
                connected.num_envs
            )));
        }
        let env_chunk = crate::clock::declared_env_chunk(&connected.contract)
            .map_err(Error::invalid_argument)?;
        let execution_horizon = crate::run::default_cadence(execution_horizon, env_chunk);
        let client = connected.env.client().clone();
        let driver_defaults = connected.driver_defaults().clone();
        let env_id = crate::mint_id();
        let setup = handler.route_setup();
        let mut history = false;
        if let Some(setup) = &setup {
            let needs = setup
                .resolve_adapter(
                    &env_id,
                    &connected.contract,
                    ResolveOptions {
                        execution_horizon,
                        delivers_history: true,
                    },
                )
                .await?;
            history = needs.history.is_some();
            if let Err(refused) = rlmesh_protocol::chunk_schedule::ChunkSchedule::new(
                execution_horizon,
                0,
                1,
                needs.native_chunk,
            ) {
                if let Err(err) = setup.release_adapter(&env_id).await {
                    tracing::debug!("{err}");
                }
                return Err(Error::invalid_argument(refused.to_string()));
            }
        }
        Ok(Self {
            reset_options: handler.reset_options(),
            handler,
            setup,
            client,
            contract: Arc::new(connected.contract),
            env_id,
            history,
            replan_every: execution_horizon.max(1),
            episode: None,
            driver_defaults,
        })
    }

    /// What the binding assumes for the env when the run does not say otherwise.
    pub fn driver_defaults(&self) -> &crate::editions::DriverDefaults {
        &self.driver_defaults
    }

    /// The env's contract.
    pub fn contract(&self) -> &EnvContract {
        &self.contract
    }

    /// Ends the live episode, if any, and starts the next: seeded with `seed`, with the
    /// model's reset options under the caller's `options`.
    pub async fn reset(
        &mut self,
        seed: Option<i64>,
        options: Option<MetaMap>,
    ) -> Result<(SpaceValue, Option<MetaMap>)> {
        self.end().await?;
        let info = EpisodeInfo {
            episode_id: crate::mint_id(),
            seed,
            env_id: self.env_id.clone(),
        };
        let mut merged = match &self.reset_options {
            Some(source) => source.reset_options(&info, None).await?.unwrap_or_default(),
            None => MetaMap::new(),
        };
        merged.extend(options.unwrap_or_default());
        let seeds: Vec<i64> = seed.into_iter().collect();
        let options = (!merged.is_empty()).then_some(merged);
        let (observation, reset_info) = self
            .client
            .reset_leaves(&[], &seeds, options.as_ref(), None)
            .await
            .map_err(lockstep_error)?;
        let value = self.observation(&observation)?;
        self.episode = Some(Episode {
            info,
            observation,
            step: 0,
            replay: VecDeque::new(),
            history: Vec::new(),
            done: false,
        });
        Ok((value, reset_info))
    }

    /// The action the next step applies: `action`, or the model's (the next
    /// of its chunk), with the predict it took (zero for a replayed or given
    /// action).
    pub async fn act(
        &mut self,
        action: Option<SpaceValue>,
    ) -> Result<(SpaceValue, std::time::Duration)> {
        let episode = match &mut self.episode {
            Some(episode) if !episode.done => episode,
            Some(_) => {
                return Err(Error::Runtime(
                    "the episode ended; reset to start the next".into(),
                ));
            }
            None => return Err(Error::Runtime("reset before the first step".into())),
        };
        if let Some(action) = action {
            episode.replay.clear();
            return Ok((action, std::time::Duration::ZERO));
        }
        if let Some(action) = episode.replay.pop_front() {
            return Ok((action, std::time::Duration::ZERO));
        }
        let observation = ModelObservation {
            observation: Some(episode.observation.clone()),
            route: ModelRouteContext {
                env_id: self.env_id.clone(),
                episodes: vec![episode.info.clone()],
                ..Default::default()
            },
            num_envs: 1,
            env_contract: Some(Arc::clone(&self.contract)),
            history: std::mem::take(&mut episode.history),
            step: Some(episode.step),
            starts: Vec::new(),
        };
        let started = std::time::Instant::now();
        let frames = self.handler.predict_chunked(observation).await?;
        let predict = started.elapsed();
        episode.replay = frames
            .replay
            .into_iter()
            .take(self.replan_every as usize - 1)
            .filter_map(|frame| frame.into_iter().next())
            .collect();
        let action = frames
            .actions
            .into_iter()
            .next()
            .ok_or_else(|| Error::model("the model returned no action"))?;
        Ok((action, predict))
    }

    /// One env step under `action`.
    pub async fn step(&mut self, action: &SpaceValue) -> Result<BoundStep> {
        if !self.episode.as_ref().is_some_and(|episode| !episode.done) {
            return Err(Error::Runtime("reset before the first step".into()));
        }
        let space = self
            .contract
            .action_space
            .as_ref()
            .ok_or_else(|| Error::Internal("the env has no action space".into()))?;
        crate::model::types::check_actions_conform(space, std::slice::from_ref(action))?;
        let leaves = encode_leaf_slab(std::slice::from_ref(action), space)
            .map_err(|e| Error::invalid_argument(e.to_string()))?;
        let started = std::time::Instant::now();
        let step = self
            .client
            .step_leaves(&[], &leaves, None)
            .await
            .map_err(lockstep_error)?;
        let env = started.elapsed();
        let observation = self.observation(&step.observation)?;
        let terminated = step.terminated.first().copied().unwrap_or(false);
        let truncated = step.truncated.first().copied().unwrap_or(false);
        if let Some(episode) = &mut self.episode {
            episode.step += 1;
            if self.history && !episode.replay.is_empty() {
                episode.history.push(HistoryFrame {
                    observation: Some(step.observation.clone()),
                    episodes: vec![episode.info.clone()],
                    step: episode.step,
                });
            }
            episode.observation = step.observation;
        }
        if terminated || truncated {
            self.end().await?;
        }
        Ok(BoundStep {
            observation,
            reward: step.rewards.first().copied().unwrap_or(0.0),
            terminated,
            truncated,
            info: step.info,
            env,
        })
    }

    /// Puts `observation` in place of the live episode's latest one: the
    /// next predict, and the history row of its step, carry it.
    pub fn replace_observation(&mut self, observation: &SpaceValue) -> Result<()> {
        let space = self
            .contract
            .observation_space
            .as_ref()
            .ok_or_else(|| Error::Internal("the env has no observation space".into()))?;
        let leaves = encode_leaf_slab(std::slice::from_ref(observation), space)
            .map_err(|e| Error::invalid_argument(e.to_string()))?;
        let Some(episode) = self.episode.as_mut().filter(|episode| !episode.done) else {
            return Err(Error::Runtime("no live episode to observe".into()));
        };
        if let Some(row) = episode
            .history
            .last_mut()
            .filter(|row| row.step == episode.step)
        {
            row.observation = Some(leaves.clone());
        }
        episode.observation = leaves;
        Ok(())
    }

    pub(crate) fn renderer(&self) -> Arc<dyn Fn() -> Result<crate::Value> + Send + Sync> {
        let client = self.client.clone();
        Arc::new(move || {
            let frame =
                crate::drive::block_on_library(client.render(0, None)).map_err(lockstep_error)?;
            frame
                .map(|png| crate::env::client::decode_render_png(&png))
                .transpose()
                .map(|frame| frame.unwrap_or(crate::Value::None))
        })
    }

    /// The env's rendered frame (PNG), when it renders.
    pub async fn render(&self) -> Result<Option<Bytes>> {
        self.client.render(0, None).await.map_err(lockstep_error)
    }

    /// Ends the live episode, releases the route and the env, and closes
    /// what the binding opened on the model.
    pub async fn close(mut self) -> Result<()> {
        let ended = self.end().await;
        if let Some(setup) = &self.setup {
            setup.release_adapter(&self.env_id).await?;
        }
        let closed = self.handler.on_close().await;
        self.client.close().await;
        ended.and(closed)
    }

    pub(crate) async fn end(&mut self) -> Result<()> {
        let Some(episode) = &mut self.episode else {
            return Ok(());
        };
        if episode.done {
            return Ok(());
        }
        episode.done = true;
        episode.replay.clear();
        episode.history.clear();
        let ids = vec![episode.info.episode_id.clone()];
        if let Some(setup) = &self.setup {
            setup.reset_adapter(&self.env_id, &ids).await?;
        }
        self.handler.reset_adapter(&self.env_id, ids).await
    }

    fn observation(&self, leaves: &[Bytes]) -> Result<SpaceValue> {
        let space = self
            .contract
            .observation_space
            .as_ref()
            .ok_or_else(|| Error::Internal("the env has no observation space".into()))?;
        decode_leaf_slab(leaves, space, 1)
            .map_err(|e| Error::Protocol(e.to_string()))?
            .pop()
            .ok_or_else(|| Error::Protocol("the env answered no observation".into()))
    }
}
