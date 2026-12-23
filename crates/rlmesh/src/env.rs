//! Env authoring and serving: Gymnasium-shaped environments, [`EnvServer`],
//! [`EnvFactory`] and the remote clients.

pub(crate) mod batch;
pub(crate) mod client;
pub(crate) mod envelope;
pub(crate) mod error;
pub(crate) mod factory;
pub(crate) mod lanes;
pub(crate) mod request;
pub(crate) mod served;
pub(crate) mod server;
pub(crate) mod signals;
mod single_lane;
pub(crate) mod sync_wire;
pub(crate) mod traits;
mod trial;
pub(crate) mod types;
pub(crate) mod wire;

use std::sync::{Arc, Mutex};

pub use client::{RemoteEnv, RemoteEnvOptions, RemoteVectorEnv};
pub use factory::{
    EnvFactory, EnvFactoryExt, EnvFactoryServeOptions, MadeEnv, TagParam, Variant, VariantOptions,
};
pub use served::ServedEnv;
pub use server::{EnvServer, EnvServerOptions};
pub use trial::trial_index;

use crate::spaces::Space;
use crate::{InfoDict, Metadata, Result, Value};

/// One environment in Gymnasium shape.
///
/// `reset` returns `(observation, info)` and `step` returns `(observation, reward, terminated,
/// truncated, info)`. The server reads the spaces, `render_mode`, `metadata` and `id` once, when
/// it is built.
///
/// A failure is an [`Error`](crate::Error): return
/// [`Error::environment_recoverable`](crate::Error::environment_recoverable) to fail one request
/// and keep the client's session; any other error ends it, and the client reads
/// `[INTERNAL] {op} failed: {message}`.
pub trait Env {
    /// The space observations belong to.
    fn observation_space(&self) -> Space;

    /// The space actions belong to.
    fn action_space(&self) -> Space;

    /// Start an episode with an optional seed and reset options.
    fn reset(&mut self, seed: Option<i64>, options: Option<&InfoDict>)
    -> Result<(Value, InfoDict)>;

    /// Apply one action. The action is `None` when the request carries none.
    fn step(&mut self, action: Option<Value>) -> Result<(Value, f64, bool, bool, InfoDict)>;

    /// Take the next actions of the env's chunk before the first of them is stepped, for an env
    /// that declares one (`rlmesh.env.v1.chunk` in its metadata). A run calls it once per chunk,
    /// counted from the episode's reset, with `chunk` actions, or fewer only when it truncates
    /// the episode after the last of them; the next steps of the episode then play exactly
    /// those actions, unless the episode ends first. A reset discards what a plan prepared. The
    /// env must still step without a plan, as when stepped by hand. The default ignores it.
    fn plan(&mut self, actions: &[Value]) -> Result<()> {
        let _ = actions;
        Ok(())
    }

    /// The current frame as an image value (cast to uint8; `[H, W, 3]`,
    /// `[H, W, 4]`, `[3, H, W]`, `[4, H, W]` or `[H, W]` are encoded, anything
    /// else is a TypeError). `None` (the default) is no frame.
    fn render(&mut self) -> Result<Option<Value>> {
        Ok(None)
    }

    /// Release the env's resources. The default does nothing, as
    /// `gymnasium.Env.close` does.
    fn close(&mut self) -> Result<()> {
        Ok(())
    }

    /// The render mode; `None` by default.
    fn render_mode(&self) -> Option<String> {
        None
    }

    /// The metadata dictionary; `None` by default. Its `autoreset_mode` key
    /// sets the served autoreset mode.
    fn metadata(&self) -> Option<Metadata> {
        None
    }

    /// The environment identifier; `None` serves `"UnknownEnv-v1"`.
    fn id(&self) -> Option<String> {
        None
    }
}

/// The seed a [`VectorEnv`] reset receives: one seed or one per lane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VectorSeed {
    /// One seed for the whole vector.
    One(i64),
    /// One seed per sub-environment.
    Each(Vec<i64>),
}

impl From<i64> for VectorSeed {
    fn from(seed: i64) -> Self {
        VectorSeed::One(seed)
    }
}

impl From<Vec<i64>> for VectorSeed {
    fn from(seeds: Vec<i64>) -> Self {
        VectorSeed::Each(seeds)
    }
}

impl From<&[i64]> for VectorSeed {
    fn from(seeds: &[i64]) -> Self {
        VectorSeed::Each(seeds.to_vec())
    }
}

/// A natively batched environment.
///
/// `actions` and observations use the batched layout: a Box, MultiBinary or MultiDiscrete batch
/// is one stacked `Tensor` of shape `[num_envs, *shape]`, a Discrete batch one int64 `Tensor` of
/// shape `[num_envs]`, a Dict or Tuple batch is batched per child, and any other kind is a `List`
/// of per-lane values. Returned observations may also give a stacked kind as a `List` of per-lane
/// values.
pub trait VectorEnv {
    /// The number of sub-environments stepped together.
    fn num_envs(&self) -> u64;

    /// The space one sub-environment's observation belongs to.
    fn single_observation_space(&self) -> Space;

    /// The space one sub-environment's action belongs to.
    fn single_action_space(&self) -> Space;

    /// Reset every sub-environment.
    fn reset(
        &mut self,
        seed: Option<VectorSeed>,
        options: Option<&InfoDict>,
    ) -> Result<(Value, InfoDict)>;

    /// Step every sub-environment with its action.
    #[allow(clippy::type_complexity)]
    fn step(&mut self, actions: Value)
    -> Result<(Value, Vec<f64>, Vec<bool>, Vec<bool>, InfoDict)>;

    /// The current frames, one per sub-environment, as a list or stacked; each
    /// is an image as [`Env::render`] gives one. A single frame of the whole
    /// vector is sub-environment 0's. `None` (the default) is no frame.
    fn render(&mut self) -> Result<Option<Value>> {
        Ok(None)
    }

    /// Release the env's resources; the default does nothing.
    fn close(&mut self) -> Result<()> {
        Ok(())
    }

    /// The render mode; `None` by default.
    fn render_mode(&self) -> Option<String> {
        None
    }

    /// The metadata dictionary; `None` by default.
    fn metadata(&self) -> Option<Metadata> {
        None
    }

    /// The environment identifier; `None` serves `"UnknownEnv-v1"`.
    fn id(&self) -> Option<String> {
        None
    }
}

impl<E: Env + ?Sized> Env for Box<E> {
    fn observation_space(&self) -> Space {
        (**self).observation_space()
    }
    fn action_space(&self) -> Space {
        (**self).action_space()
    }
    fn render_mode(&self) -> Option<String> {
        (**self).render_mode()
    }
    fn metadata(&self) -> Option<Metadata> {
        (**self).metadata()
    }
    fn id(&self) -> Option<String> {
        (**self).id()
    }

    fn reset(
        &mut self,
        seed: Option<i64>,
        options: Option<&InfoDict>,
    ) -> Result<(Value, InfoDict)> {
        (**self).reset(seed, options)
    }
    fn step(&mut self, action: Option<Value>) -> Result<(Value, f64, bool, bool, InfoDict)> {
        (**self).step(action)
    }
    fn plan(&mut self, actions: &[Value]) -> Result<()> {
        (**self).plan(actions)
    }
    fn render(&mut self) -> Result<Option<Value>> {
        (**self).render()
    }
    fn close(&mut self) -> Result<()> {
        (**self).close()
    }
}

fn locked<T: ?Sized>(env: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    env.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

impl<E: Env> Env for Arc<Mutex<E>> {
    fn observation_space(&self) -> Space {
        locked(self).observation_space()
    }
    fn action_space(&self) -> Space {
        locked(self).action_space()
    }
    fn render_mode(&self) -> Option<String> {
        locked(self).render_mode()
    }
    fn metadata(&self) -> Option<Metadata> {
        locked(self).metadata()
    }
    fn id(&self) -> Option<String> {
        locked(self).id()
    }
    fn reset(
        &mut self,
        seed: Option<i64>,
        options: Option<&InfoDict>,
    ) -> Result<(Value, InfoDict)> {
        locked(self).reset(seed, options)
    }
    fn step(&mut self, action: Option<Value>) -> Result<(Value, f64, bool, bool, InfoDict)> {
        locked(self).step(action)
    }
    fn plan(&mut self, actions: &[Value]) -> Result<()> {
        locked(self).plan(actions)
    }
    fn render(&mut self) -> Result<Option<Value>> {
        locked(self).render()
    }
    fn close(&mut self) -> Result<()> {
        locked(self).close()
    }
}

impl<V: VectorEnv + ?Sized> VectorEnv for Box<V> {
    fn num_envs(&self) -> u64 {
        (**self).num_envs()
    }
    fn single_observation_space(&self) -> Space {
        (**self).single_observation_space()
    }
    fn single_action_space(&self) -> Space {
        (**self).single_action_space()
    }
    fn render_mode(&self) -> Option<String> {
        (**self).render_mode()
    }
    fn metadata(&self) -> Option<Metadata> {
        (**self).metadata()
    }
    fn id(&self) -> Option<String> {
        (**self).id()
    }

    fn reset(
        &mut self,
        seed: Option<VectorSeed>,
        options: Option<&InfoDict>,
    ) -> Result<(Value, InfoDict)> {
        (**self).reset(seed, options)
    }
    fn step(
        &mut self,
        actions: Value,
    ) -> Result<(Value, Vec<f64>, Vec<bool>, Vec<bool>, InfoDict)> {
        (**self).step(actions)
    }
    fn render(&mut self) -> Result<Option<Value>> {
        (**self).render()
    }
    fn close(&mut self) -> Result<()> {
        (**self).close()
    }
}

impl<V: VectorEnv> VectorEnv for Arc<Mutex<V>> {
    fn num_envs(&self) -> u64 {
        locked(self).num_envs()
    }
    fn single_observation_space(&self) -> Space {
        locked(self).single_observation_space()
    }
    fn single_action_space(&self) -> Space {
        locked(self).single_action_space()
    }
    fn render_mode(&self) -> Option<String> {
        locked(self).render_mode()
    }
    fn metadata(&self) -> Option<Metadata> {
        locked(self).metadata()
    }
    fn id(&self) -> Option<String> {
        locked(self).id()
    }
    fn reset(
        &mut self,
        seed: Option<VectorSeed>,
        options: Option<&InfoDict>,
    ) -> Result<(Value, InfoDict)> {
        locked(self).reset(seed, options)
    }
    fn step(
        &mut self,
        actions: Value,
    ) -> Result<(Value, Vec<f64>, Vec<bool>, Vec<bool>, InfoDict)> {
        locked(self).step(actions)
    }
    fn render(&mut self) -> Result<Option<Value>> {
        locked(self).render()
    }
    fn close(&mut self) -> Result<()> {
        locked(self).close()
    }
}

#[cfg(test)]
mod tests;
