use pyo3::prelude::*;
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::gen_stub_pyfunction;
use rlmesh::binding::model::ModelHandler;

use super::model_runtime;
use crate::types::to_py_err;

/// The per-predict sampling seed for an episode's `predict_index`-th re-plan.
///
/// The same seed the SDK stamps on `context["predict_seed"]`, for a sampler that takes a
/// generator rather than a global seed.
#[cfg_attr(
    feature = "stub-gen",
    gen_stub_pyfunction(
        module = "rlmesh._rlmesh",
        python = r#"
def predict_seed(episode_seed: int, predict_index: int) -> int: ...
"#
    )
)]
#[pyfunction]
pub fn predict_seed(episode_seed: i64, predict_index: u64) -> i64 {
    rlmesh::predict_seed(episode_seed, predict_index)
}

/// The paired reset seed of episode `slot` under `base_seed` and `seed_key`.
#[cfg_attr(
    feature = "stub-gen",
    gen_stub_pyfunction(
        module = "rlmesh._rlmesh",
        python = r#"
def episode_seed(base_seed: int, seed_key: str, slot: int) -> int: ...
"#
    )
)]
#[pyfunction]
pub fn episode_seed(base_seed: i64, seed_key: &str, slot: u64) -> i64 {
    rlmesh::binding::runtime::episode_seed(base_seed, seed_key, slot)
}

/// Waits up to `timeout_s` seconds for the model at the participant address
/// `address` to answer: ConnectionError or TimeoutError when it does not yet,
/// ProtocolException when it answered and refused for good. A sandbox's
/// readiness check.
#[cfg_attr(
    feature = "stub-gen",
    gen_stub_pyfunction(
        module = "rlmesh._rlmesh",
        python = r#"
def model_answers(address: str, timeout_s: float) -> None: ...
"#
    )
)]
#[pyfunction]
pub fn model_answers(py: Python<'_>, address: &str, timeout_s: f64) -> PyResult<()> {
    let timeout = crate::session::timeout(timeout_s)?;
    let id = format!("probe-{}", uuid::Uuid::new_v4().simple());
    py.detach(|| {
        model_runtime().block_on(async {
            let connection = rlmesh::lockstep::ModelConnection::connect(address, &id, timeout)
                .await
                .map_err(|err| {
                    to_py_err(match err {
                        rlmesh::lockstep::GymError::Timeout(after) => {
                            rlmesh::Error::Timeout(after, None)
                        }
                        err if err.is_transient() => rlmesh::Error::Connection(err.to_string()),
                        err => rlmesh::Error::Protocol(err.to_string()),
                    })
                })?;
            connection.close().await;
            Ok(())
        })
    })
}

/// The describe envelope (JSON; empty when it has none) of the model at the
/// participant address `address`, connecting for up to `timeout_s` seconds.
/// How a sandbox env learns a served model's spec before the env is made.
#[cfg_attr(
    feature = "stub-gen",
    gen_stub_pyfunction(
        module = "rlmesh._rlmesh",
        python = r#"
def model_describe(address: str, timeout_s: float) -> str: ...
"#
    )
)]
#[pyfunction]
pub fn model_describe(py: Python<'_>, address: &str, timeout_s: f64) -> PyResult<String> {
    let timeout = crate::session::timeout(timeout_s)?;
    py.detach(|| {
        model_runtime().block_on(async {
            let mut served = rlmesh::lockstep::ServedModel::new(address, timeout);
            let described = served.describe().await;
            let _ = served.on_close().await;
            described.map_err(to_py_err)
        })
    })
}

#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction(module = "rlmesh._rlmesh"))]
#[pyfunction]
#[pyo3(signature = (explicit=None, loaded=None, timing=None, native_chunk=None))]
pub fn resolve_execution_horizon(
    explicit: Option<i128>,
    loaded: Option<i128>,
    timing: Option<i128>,
    native_chunk: Option<u32>,
) -> PyResult<u32> {
    rlmesh::binding::resolve_execution_horizon(explicit, loaded, timing, native_chunk)
        .map_err(to_py_err)
}
