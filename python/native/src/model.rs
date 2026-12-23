use pyo3::prelude::*;
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::gen_stub_pyclass;
use std::sync::Arc;
use std::time::Duration;

use crate::telemetry::ProfileCollector;
use route::RouteEnvs;

mod action;
mod functions;
mod fused;
mod methods;
mod predict;
mod preprocess;
mod route;
mod worker;

pub(crate) use functions::{
    episode_seed, model_answers, model_describe, predict_seed, resolve_execution_horizon,
};

/// Process-wide runtime shared by model clients and served model workers: the Join response
/// pump outlives any single client, and a per-`PyModel` runtime would leak a worker pool and fds.
pub(crate) fn model_runtime() -> &'static tokio::runtime::Runtime {
    static RUNTIME: std::sync::OnceLock<tokio::runtime::Runtime> = std::sync::OnceLock::new();
    RUNTIME.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("failed to build shared rlmesh model runtime")
    })
}

struct PyPredict {
    predict_fn: Py<PyAny>,
    predict_chunk_fn: Option<Py<PyAny>>,
    predict_batch_fn: Option<Py<PyAny>>,
    predict_chunk_batch_fn: Option<Py<PyAny>>,
    preprocess_fns: preprocess::PreprocessFns,
    allow_fusion: bool,
    stacks_batches: bool,
    native_chunk: Option<u32>,
    on_episode_end: Option<Py<PyAny>>,
    on_close: Option<Py<PyAny>>,
    on_route_drop: Option<Py<PyAny>>,
    short_warned: std::sync::Mutex<std::collections::HashSet<String>>,
    edge: rlmesh::binding::Edge,
    last_error: LastPyError,
    reset_options_fn: Option<Py<PyAny>>,
    nested: Option<Arc<crate::nested::Nested>>,
    envs: RouteEnvs,
    name: Option<String>,
}

/// The Python error a callback raised, kept for the one call or binding it belongs to. The lock is
/// never held while an error is made or dropped, as both run Python code and Python's lock may
/// change hands.
#[derive(Clone, Default)]
pub(crate) struct LastPyError(Arc<std::sync::Mutex<Option<PyErr>>>);

impl LastPyError {
    fn slot(&self) -> std::sync::MutexGuard<'_, Option<PyErr>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn take(&self) -> Option<PyErr> {
        self.slot().take()
    }

    pub(crate) fn keep(&self, err: PyErr) {
        let _replaced = self.slot().replace(err);
    }

    pub(crate) fn keep_first(&self, err: PyErr) {
        let mut slot = self.slot();
        if slot.is_none() {
            *slot = Some(err);
        }
    }

    pub(crate) fn interrupt(&self, py: Python<'_>) -> Option<PyErr> {
        // The copy runs no Python code: whoever keeps an error has read it before.
        let kept = self.slot().as_ref().map(|err| err.clone_ref(py));
        kept.filter(|err| err.is_instance_of::<pyo3::exceptions::PyKeyboardInterrupt>(py))
    }

    /// The kept error, else `error`.
    pub(crate) fn take_or(&self, error: rlmesh::Error) -> PyErr {
        self.take()
            .unwrap_or_else(|| crate::types::to_py_err(error))
    }
}

struct ParsedRunOptions {
    options: rlmesh::RunOptions<'static>,
    base_seed: Option<i64>,
    seed_key: Option<String>,
}

#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(module = "rlmesh._rlmesh")]
pub struct PyModel {
    predict_fn: Py<PyAny>,
    predict_chunk_fn: Option<Py<PyAny>>,
    predict_batch_fn: Option<Py<PyAny>>,
    predict_chunk_batch_fn: Option<Py<PyAny>>,
    preprocess_fns: preprocess::PreprocessFns,
    allow_fusion: bool,
    stacks_batches: bool,
    native_chunk: Option<u32>,
    /// What the model declares about its replan cadence; a run or bind decides from it.
    cadence: rlmesh::binding::CadenceDecl,
    configure_fn: Option<Py<PyAny>>,
    /// Gives its spec as JSON, for a run on a robot to check; `None` for a model without one.
    spec_fn: Option<Py<PyAny>>,
    on_episode_end: Option<Py<PyAny>>,
    on_close: Option<Py<PyAny>>,
    on_route_drop: Option<Py<PyAny>>,
    profiler: Arc<ProfileCollector>,
    /// The running serves' shutdown triggers, and whether `stop_serving`
    /// fired (sticky: the model is closing, so no serve starts again).
    serving: Arc<std::sync::Mutex<Serving>>,
    /// A served model's participant address and connect timeout: the
    /// worker then drives that model instead of the callbacks.
    served: Option<(String, Duration)>,
    /// The model's `reset_options(episode)`, when it defines one.
    reset_options_fn: Option<Py<PyAny>>,
    /// The workers of the models this model calls from its predict, by the Python `id` of each.
    inners: std::sync::Mutex<Vec<(u64, Py<PyModel>)>>,
    /// The random baseline (`RANDOM_SAMPLE`) rather than the callbacks.
    random: bool,
    run_gate: Arc<std::sync::atomic::AtomicBool>,
    /// What errors call the model (its class, or the callable it wraps).
    name: Option<String>,
}

#[derive(Default)]
struct Serving {
    stopped: bool,
    triggers: Vec<rlmesh::binding::lifecycle::ShutdownTrigger>,
}

impl Drop for PyModel {
    fn drop(&mut self) {
        self.profiler.log_summary_once();
    }
}
