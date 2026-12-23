use std::collections::BTreeMap;

use super::{EnvironmentSourceRef, SandboxOptions, VectorizationMode, docker};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::gen_stub_pyfunction;

#[allow(clippy::too_many_arguments)]
#[cfg_attr(
    feature = "stub-gen",
    gen_stub_pyfunction(
        module = "rlmesh._rlmesh",
        python = r#"
def sandbox_start_env(source: str, *, base_image: str | None = None, rlmesh_package: str | None = None, packages: list[str] | None = None, imports: list[str] | None = None, kwargs_json: str | None = None, num_envs: int = 1, vectorization_mode: str | None = None, trust_remote_code: bool = False, allow_unpinned_hf: bool = False, build_memory: str | None = None) -> SandboxRunInfo: ...
"#
    )
)]
#[pyfunction]
#[pyo3(
    signature = (
        source,
        *,
        base_image = None,
        rlmesh_package = None,
        packages = None,
        imports = None,
        kwargs_json = None,
        num_envs = 1,
        vectorization_mode = None,
        trust_remote_code = false,
        allow_unpinned_hf = false,
        build_memory = None
    )
)]
pub fn sandbox_start_env(
    py: Python<'_>,
    source: &str,
    base_image: Option<String>,
    rlmesh_package: Option<String>,
    packages: Option<Vec<String>>,
    imports: Option<Vec<String>>,
    kwargs_json: Option<&str>,
    num_envs: usize,
    vectorization_mode: Option<&str>,
    trust_remote_code: bool,
    allow_unpinned_hf: bool,
    build_memory: Option<String>,
) -> PyResult<Py<PyAny>> {
    let packages = packages.unwrap_or_default();
    let imports = imports.unwrap_or_default();
    let vectorization_mode = VectorizationMode::parse(vectorization_mode)
        .map_err(|err| PyValueError::new_err(err.to_string()))?;

    let started = crate::gate::detach(py, move || {
        let source_ref = EnvironmentSourceRef::parse(source).map_err(|err| err.to_string())?;
        super::start_env(
            source_ref,
            SandboxOptions {
                base_image,
                rlmesh_package,
                packages,
                imports,
                kwargs: parse_kwargs_json(kwargs_json).map_err(|err| err.to_string())?,
                num_envs,
                vectorization_mode,
                trust_remote_code,
                allow_unpinned_hf,
                build_memory,
            },
        )
        .map_err(|err| err.to_string())
    });
    let started = started.map_err(PyRuntimeError::new_err)?;
    if let Err(interrupt) = py.check_signals() {
        let _ = crate::gate::detach(py, || docker::discard_container(&started.container_id));
        return Err(interrupt);
    }

    crate::gate::attach(|py| {
        let info = PyDict::new(py);
        info.set_item("requested_source", started.requested_source)?;
        info.set_item("resolved_source", started.resolved_source)?;
        info.set_item("address", started.address)?;
        info.set_item("container_id", started.container_id)?;
        Ok(info.into_any().unbind())
    })
}

#[cfg_attr(
    feature = "stub-gen",
    gen_stub_pyfunction(
        module = "rlmesh._rlmesh",
        python = r#"
def sandbox_stop_env(*, container_id: str, kill: bool = False) -> None: ...
"#
    )
)]
#[pyfunction]
#[pyo3(signature = (*, container_id, kill=false))]
/// Stops and removes a sandbox container; ``kill`` skips the grace period.
pub fn sandbox_stop_env(py: Python<'_>, container_id: &str, kill: bool) -> PyResult<()> {
    crate::gate::detach(py, || {
        if kill {
            docker::discard_container(container_id)
        } else {
            docker::stop_container(container_id)
        }
    })
    .map_err(super::docker_failed("docker command failed"))
    .map_err(|err| PyRuntimeError::new_err(err.to_string()))
}

#[cfg_attr(
    feature = "stub-gen",
    gen_stub_pyfunction(
        module = "rlmesh._rlmesh",
        python = r#"
def sandbox_reap_orphans() -> None: ...
"#
    )
)]
#[pyfunction]
#[pyo3(signature = ())]
pub fn sandbox_reap_orphans(py: Python<'_>) -> PyResult<()> {
    // A reaper failure must never block a serve start.
    crate::gate::detach(py, || {
        let _ = docker::reap_orphaned_containers();
    });
    Ok(())
}

/// A free port on 127.0.0.1 for a container's session host.
#[cfg_attr(
    feature = "stub-gen",
    gen_stub_pyfunction(
        module = "rlmesh._rlmesh",
        python = r#"
def sandbox_session_port() -> int: ...
"#
    )
)]
#[pyfunction]
pub fn sandbox_session_port() -> PyResult<u16> {
    docker::free_session_port().map_err(|err| PyRuntimeError::new_err(err.to_string()))
}

/// A fresh ``RLMESH_HOST_IDENTITY`` value (a secret) and the key of its address.
#[cfg_attr(
    feature = "stub-gen",
    gen_stub_pyfunction(
        module = "rlmesh._rlmesh",
        python = r#"
def sandbox_host_identity() -> tuple[str, str]: ...
"#
    )
)]
#[pyfunction]
pub fn sandbox_host_identity() -> PyResult<(String, String)> {
    let (identity, key) = rlmesh_session::address::launch_identity()
        .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
    Ok((identity.to_string(), key.to_string()))
}

fn parse_kwargs_json(raw: Option<&str>) -> PyResult<BTreeMap<String, serde_json::Value>> {
    let Some(raw) = raw else {
        return Ok(BTreeMap::new());
    };
    let value: serde_json::Value = serde_json::from_str(raw)
        .map_err(|err| PyValueError::new_err(format!("kwargs must be valid JSON: {err}")))?;
    let serde_json::Value::Object(object) = value else {
        return Err(PyValueError::new_err(
            "kwargs JSON must decode to an object",
        ));
    };
    Ok(object.into_iter().collect())
}
