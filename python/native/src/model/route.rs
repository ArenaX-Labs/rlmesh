use async_trait::async_trait;
use pyo3::prelude::*;
use rlmesh::Error as RLMeshError;
use rlmesh::adapters::SpecMetadata;
use rlmesh::binding::model::{RouteConfig, RouteResolver};
use rlmesh_spaces::EnvContract;
use std::collections::HashMap;
use std::sync::Arc;

use crate::adapters::{PyCustomTransform, PyEncodings};
use crate::spaces::env_contract_to_py;

#[derive(Clone, Default)]
pub(super) struct RouteEnvs(Arc<rlmesh::binding::lock::Mutex<HashMap<String, Py<PyAny>>>>);

impl RouteEnvs {
    fn map(&self) -> rlmesh::binding::lock::MutexGuard<'_, HashMap<String, Py<PyAny>>> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(super) fn get(&self, py: Python<'_>, env_id: &str) -> Option<Py<PyAny>> {
        self.map()
            .get(env_id)
            .map(|contract| contract.clone_ref(py))
    }

    fn keep(&self, env_id: &str, contract: Py<PyAny>) {
        self.map().insert(env_id.to_string(), contract);
    }

    pub(super) fn remember(
        &self,
        py: Python<'_>,
        env_id: &str,
        contract: Option<&EnvContract>,
    ) -> PyResult<()> {
        let Some(contract) = contract else {
            return Ok(());
        };
        if env_id.is_empty() || self.map().contains_key(env_id) {
            return Ok(());
        }
        let contract = env_contract_to_py(py, contract)?;
        self.keep(env_id, contract);
        Ok(())
    }

    pub(super) fn forget(&self, env_id: &str) {
        self.map().remove(env_id);
    }
}

pub(super) struct PyRouteResolver {
    pub(super) configure_fn: Py<PyAny>,
    pub(super) envs: RouteEnvs,
    pub(super) spec_fn: Option<Py<PyAny>>,
    pub(super) last_error: super::LastPyError,
}

#[async_trait]
impl RouteResolver for PyRouteResolver {
    fn drives(&self) -> rlmesh::Result<rlmesh::binding::model::Drives> {
        use rlmesh::binding::model::Drives;
        let Some(spec_fn) = &self.spec_fn else {
            return Ok(Drives::NoSpec);
        };
        let spec = crate::gate::attach(|py| spec_fn.call0(py)?.extract::<Option<String>>(py));
        let spec = spec.map_err(|err| {
            let (said, ends) = crate::gate::attach(|py| {
                let ends = !err.is_instance_of::<pyo3::exceptions::PyException>(py);
                (err.value(py).to_string(), ends)
            });
            if ends {
                self.last_error.keep_first(err);
            }
            RLMeshError::adapter_resolution(said)
        })?;
        Ok(match spec {
            Some(spec) => Drives::Spec(Box::new(SpecMetadata::from_json(&spec)?)),
            None => Drives::NoSpec,
        })
    }

    async fn resolve(
        &self,
        route_key: &str,
        env_contract: &EnvContract,
    ) -> rlmesh::Result<Option<RouteConfig>> {
        let configure_fn = crate::gate::attach(|py| self.configure_fn.clone_ref(py));
        let contract = env_contract.clone();
        let (envs, route_key) = (self.envs.clone(), route_key.to_string());
        let observation_space = contract.observation_space.clone();
        let action_space = contract.action_space.clone();
        tokio::task::spawn_blocking(move || {
            crate::gate::attach(|py| -> PyResult<Option<RouteConfig>> {
                let contract_py = env_contract_to_py(py, &contract)?;
                envs.keep(&route_key, contract_py.clone_ref(py));
                let resolved = configure_fn.call1(py, (contract_py,))?;
                let resolved = resolved.bind(py);
                if resolved.is_none() {
                    return Ok(None);
                }
                let served = resolved.cast::<pyo3::types::PyDict>()?;
                let plan_obj = served.get_item("plan")?.ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err("served route is missing 'plan'")
                })?;
                let plan = plan_obj
                    .cast::<crate::adapters::PyAdapterPlan>()
                    .map_err(|_| {
                        pyo3::exceptions::PyTypeError::new_err(
                            "served route 'plan' is not an AdapterPlan",
                        )
                    })?;
                let adapter = plan.borrow().adapter().clone();

                let mut customs: HashMap<String, Py<PyAny>> = HashMap::new();
                if let Some(customs_obj) = served.get_item("customs")? {
                    for (key, value) in customs_obj.cast::<pyo3::types::PyDict>()?.iter() {
                        customs.insert(key.extract()?, value.unbind());
                    }
                }
                let obs_encodings = optional_callable(served.get_item("obs_encodings")?);
                let action_encodings = optional_callable(served.get_item("action_encodings")?);

                let observation_space = observation_space.ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(
                        "env contract missing observation_space",
                    )
                })?;
                let action_space = action_space.ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err("env contract missing action_space")
                })?;

                Ok(Some(RouteConfig::new(
                    adapter,
                    observation_space,
                    action_space,
                    Box::new(PyCustomTransform::new(customs)),
                    Box::new(PyEncodings::new(obs_encodings, action_encodings)),
                )))
            })
        })
        .await
        .map_err(|err| RLMeshError::Internal(format!("configure task panicked: {err}")))?
        .map_err(|err| crate::types::resolve_callback_error(&err))
    }
}

fn optional_callable(value: Option<Bound<'_, PyAny>>) -> Option<Py<PyAny>> {
    match value {
        Some(value) if !value.is_none() => Some(value.unbind()),
        _ => None,
    }
}
