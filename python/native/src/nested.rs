//! A model that calls other models from its predict. They answer the episode it is answering, which
//! its predict leaves in this thread's scope.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, PoisonError};

use rlmesh::binding::lock::{Mutex, MutexGuard};

use async_trait::async_trait;
use pyo3::exceptions::{PyLookupError, PyRuntimeError};
use pyo3::prelude::*;
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::gen_stub_pyfunction;
use rlmesh::binding::model::{
    EpisodeInfo, HeldState, ModelHandler, ModelObservation, ModelResetOptions, ModelRouteContext,
    ModelRouteSetup, PredictFrames, ResolveOptions, RouteNeeds,
};
use rlmesh_spaces::{EnvContract, SpaceValue};

use crate::model::LastPyError;
use crate::spaces::{ValueBackend, py_any_to_space_value_with_backend, space_value_to_py_neutral};
use crate::types::to_py_err;

struct Inner {
    handler: tokio::sync::Mutex<Box<dyn ModelHandler>>,
    setup: Option<Arc<dyn ModelRouteSetup>>,
    resolved: Mutex<HashSet<String>>,
    last_error: LastPyError,
}

impl Inner {
    fn resolved(&self) -> MutexGuard<'_, HashSet<String>> {
        self.resolved.lock().unwrap_or_else(PoisonError::into_inner)
    }

    async fn predict(
        &self,
        observation: ModelObservation,
        contract: &EnvContract,
    ) -> rlmesh::Result<PredictFrames> {
        let env_id = observation.route.env_id.clone();
        if let Some(setup) = &self.setup
            && !self.resolved().contains(&env_id)
        {
            let options = ResolveOptions {
                execution_horizon: 1,
                delivers_history: false,
            };
            setup.resolve_adapter(&env_id, contract, options).await?;
            self.resolved().insert(env_id);
        }
        self.handler.lock().await.predict_chunked(observation).await
    }
}

pub(crate) struct Nested {
    inners: HashMap<u64, Inner>,
    /// The outer model's.
    last_error: LastPyError,
}

impl Nested {
    pub(crate) fn new(
        inners: Vec<(u64, Box<dyn ModelHandler>, LastPyError)>,
        last_error: LastPyError,
    ) -> Arc<Self> {
        let inners = inners
            .into_iter()
            .map(|(key, handler, last_error)| {
                let inner = Inner {
                    setup: handler.route_setup(),
                    handler: tokio::sync::Mutex::new(handler),
                    resolved: Mutex::default(),
                    last_error,
                };
                (key, inner)
            })
            .collect();
        Arc::new(Self { inners, last_error })
    }

    /// `done` by `inner`, whose exit is the outer model's too.
    fn passed_on(&self, inner: &Inner, done: rlmesh::Result<()>) -> rlmesh::Result<()> {
        if done.is_err()
            && let Some(raised) = inner.last_error.take()
        {
            self.last_error.keep_ending(&raised);
        }
        done
    }

    fn on_env<'a>(&'a self, env_id: &'a str) -> impl Iterator<Item = &'a Inner> {
        self.inners
            .values()
            .filter(move |inner| inner.resolved().contains(env_id))
    }
}

type Scope = (Arc<Nested>, EpisodeInfo, Arc<EnvContract>);

thread_local! {
    static SCOPE: RefCell<Option<Scope>> = const { RefCell::new(None) };
}

pub(crate) fn scoped<R>(
    nested: Option<&Arc<Nested>>,
    episode: Option<&EpisodeInfo>,
    contract: Option<&Arc<EnvContract>>,
    f: impl FnOnce() -> R,
) -> R {
    let (Some(nested), Some(episode), Some(contract)) = (nested, episode, contract) else {
        return f();
    };
    struct Restore(Option<Scope>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SCOPE.with(|scope| *scope.borrow_mut() = self.0.take());
        }
    }
    let scope = (Arc::clone(nested), episode.clone(), Arc::clone(contract));
    let _restore = Restore(SCOPE.with(|slot| slot.replace(Some(scope))));
    f()
}

/// The inner model ``key``'s action for the episode its outer model is answering. Raises
/// ``LookupError`` outside such a predict.
#[cfg_attr(
    feature = "stub-gen",
    gen_stub_pyfunction(
        module = "rlmesh._rlmesh",
        python = r#"
import typing
def nested_predict(key: int, observation: typing.Any) -> typing.Any: ...
"#
    )
)]
#[pyfunction]
pub fn nested_predict(
    py: Python<'_>,
    key: u64,
    observation: Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let Some((nested, episode, contract)) = SCOPE.with(|scope| scope.borrow().clone()) else {
        return Err(PyLookupError::new_err("no predict in progress"));
    };
    if !nested.inners.contains_key(&key) {
        return Err(PyLookupError::new_err("not an inner model of this predict"));
    }
    let space = |space: Option<&rlmesh_spaces::spaces::SpaceSpec>, what: &str| {
        space.cloned().ok_or_else(|| {
            PyRuntimeError::new_err(format!("an inner predict needs the env's {what} space"))
        })
    };
    let observation_space = space(contract.observation_space.as_ref(), "observation")?;
    let action_space = space(contract.action_space.as_ref(), "action")?;
    let value = py_any_to_space_value_with_backend(
        py,
        &observation,
        &observation_space,
        ValueBackend::Native,
    )?;
    let leaves = rlmesh_spaces::leaves::encode_leaf_slab(&[value], &observation_space)
        .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
    let request = ModelObservation {
        observation: Some(leaves),
        route: ModelRouteContext {
            env_id: episode.env_id.clone(),
            episodes: vec![episode],
            ..Default::default()
        },
        num_envs: 1,
        env_contract: Some(Arc::clone(&contract)),
        ..Default::default()
    };
    let last_error = nested.inners[&key].last_error.clone();
    let (sent, answer) = tokio::sync::oneshot::channel::<rlmesh::Result<PredictFrames>>();
    crate::model::model_runtime().spawn(async move {
        let inner = &nested.inners[&key];
        let _ = sent.send(inner.predict(request, &contract).await);
    });
    let frames = crate::gate::detach(py, || answer.blocking_recv())
        .map_err(|_| PyRuntimeError::new_err("the inner predict was dropped"))?
        .map_err(|err| match last_error.take() {
            Some(raised) if crate::types::ends_program(py, &raised) => raised,
            _ => to_py_err(err),
        })?;
    let action: SpaceValue = frames
        .actions
        .into_iter()
        .next()
        .ok_or_else(|| PyRuntimeError::new_err("the inner model returned no action"))?;
    Ok(space_value_to_py_neutral(py, &action, &action_space)?.unbind())
}

pub(crate) struct NestedHandler {
    pub(crate) outer: Box<dyn ModelHandler>,
    pub(crate) nested: Arc<Nested>,
}

#[async_trait]
impl ModelHandler for NestedHandler {
    async fn predict(&mut self, observation: ModelObservation) -> rlmesh::Result<Vec<SpaceValue>> {
        self.outer.predict(observation).await
    }

    async fn predict_chunked(
        &mut self,
        observation: ModelObservation,
    ) -> rlmesh::Result<PredictFrames> {
        self.outer.predict_chunked(observation).await
    }

    async fn predict_grouped(
        &mut self,
        observations: Vec<ModelObservation>,
    ) -> Vec<rlmesh::Result<PredictFrames>> {
        self.outer.predict_grouped(observations).await
    }

    fn fuses_groups(&self) -> bool {
        self.outer.fuses_groups()
    }

    fn held_state(&self) -> Option<HeldState> {
        self.outer.held_state()
    }

    fn take_adapter_ns(&mut self) -> u64 {
        self.outer.take_adapter_ns()
    }

    fn take_endpoint_timing(
        &mut self,
    ) -> Option<(Option<u64>, rlmesh::binding::env::EndpointPhases)> {
        self.outer.take_endpoint_timing()
    }

    fn take_group_size(&mut self) -> Option<u64> {
        self.outer.take_group_size()
    }

    async fn drives(&mut self) -> rlmesh::Result<rlmesh::binding::model::Drives> {
        self.outer.drives().await
    }

    fn route_setup(&self) -> Option<Arc<dyn ModelRouteSetup>> {
        Some(Arc::new(NestedSetup {
            outer: self.outer.route_setup(),
            nested: Arc::clone(&self.nested),
        }))
    }

    async fn reset_adapter(
        &mut self,
        env_id: &str,
        episode_ids: Vec<String>,
    ) -> rlmesh::Result<()> {
        self.outer
            .reset_adapter(env_id, episode_ids.clone())
            .await?;
        for inner in self.nested.on_env(env_id) {
            let mut handler = inner.handler.lock().await;
            let done = handler.reset_adapter(env_id, episode_ids.clone()).await;
            self.nested.passed_on(inner, done)?;
        }
        Ok(())
    }

    async fn on_close(&mut self) -> rlmesh::Result<()> {
        let closed = self.outer.on_close().await;
        for inner in self.nested.inners.values() {
            let done = inner.handler.lock().await.on_close().await;
            self.nested.passed_on(inner, done)?;
        }
        closed
    }

    fn reset_options(&self) -> Option<Arc<dyn ModelResetOptions>> {
        self.outer.reset_options()
    }
}

struct NestedSetup {
    outer: Option<Arc<dyn ModelRouteSetup>>,
    nested: Arc<Nested>,
}

#[async_trait]
impl ModelRouteSetup for NestedSetup {
    async fn resolve_adapter(
        &self,
        env_id: &str,
        env_contract: &EnvContract,
        options: ResolveOptions,
    ) -> rlmesh::Result<RouteNeeds> {
        match &self.outer {
            Some(outer) => outer.resolve_adapter(env_id, env_contract, options).await,
            None => Ok(RouteNeeds::default()),
        }
    }

    async fn reset_adapter(&self, env_id: &str, episode_ids: &[String]) -> rlmesh::Result<()> {
        if let Some(outer) = &self.outer {
            outer.reset_adapter(env_id, episode_ids).await?;
        }
        for inner in self.nested.on_env(env_id) {
            if let Some(setup) = &inner.setup {
                let done = setup.reset_adapter(env_id, episode_ids).await;
                self.nested.passed_on(inner, done)?;
            }
        }
        Ok(())
    }

    async fn release_adapter(&self, env_id: &str) -> rlmesh::Result<()> {
        if let Some(outer) = &self.outer {
            outer.release_adapter(env_id).await?;
        }
        for inner in self.nested.inners.values() {
            if inner.resolved().remove(env_id)
                && let Some(setup) = &inner.setup
            {
                let done = setup.release_adapter(env_id).await;
                self.nested.passed_on(inner, done)?;
            }
        }
        Ok(())
    }
}
