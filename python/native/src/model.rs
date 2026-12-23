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
    last_error: LastPyError,
    reset_options_fn: Option<Py<PyAny>>,
    nested: Option<Arc<crate::nested::Nested>>,
    envs: RouteEnvs,
    name: Option<String>,
}

pub(crate) type LastPyError = Arc<std::sync::Mutex<Option<PyErr>>>;

/// For what a signal's handler raised: a later one replaces it, unless the first ends the program.
pub(crate) fn keep_signalled(slot: &LastPyError, err: PyErr) {
    let lock = || slot.lock().unwrap_or_else(|e| e.into_inner());
    // No lock is held while an error is made or dropped, as both run Python code.
    let first = lock().take();
    let kept = Python::attach(|py| match first {
        Some(first) if first.is_instance_of::<pyo3::exceptions::PySystemExit>(py) => first,
        first => {
            err.set_context(py, first);
            err
        }
    });
    let _replaced = lock().replace(kept);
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
    last_error: LastPyError,
    /// The running serves' shutdown triggers, and whether `stop_serving`
    /// fired (sticky: the model is closing, so no serve starts again).
    serving: Arc<std::sync::Mutex<Serving>>,
    /// A served model's participant address and connect timeout: the
    /// worker then drives that model instead of the callbacks.
    served: Option<(String, Duration, (Option<rlmesh::PairSuites>, bool))>,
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
