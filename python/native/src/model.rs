use pyo3::prelude::*;
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::gen_stub_pyclass;
use rlmesh::binding::PerProcess;
use std::sync::Arc;
use std::time::Duration;

use crate::telemetry::ProfileCollector;
use route::RouteEnvs;

mod action;
mod functions;
mod fused;
mod methods;
mod parts;
mod predict;
mod preprocess;
mod route;
mod worker;

pub(crate) use functions::{
    check_execution_horizon, episode_capacity, episode_seed, model_answers, model_describe,
    predict_seed,
};

/// Shared: the pump of answers outlives a client, and a runtime for each model would leak threads.
pub(crate) fn model_runtime() -> &'static tokio::runtime::Runtime {
    static RUNTIME: PerProcess<tokio::runtime::Runtime> = PerProcess::new();
    RUNTIME.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("failed to build shared rlmesh model runtime")
    })
}

/// What a model's author gave: the callbacks and what holds for them.
struct Authored {
    predict_fn: Py<PyAny>,
    predict_chunk_fn: Option<Py<PyAny>>,
    predict_batch_fn: Option<Py<PyAny>>,
    predict_chunk_batch_fn: Option<Py<PyAny>>,
    preprocess_fns: preprocess::PreprocessFns,
    configure_fn: Option<Py<PyAny>>,
    spec_fn: Option<Py<PyAny>>,
    on_episode_end: Option<Py<PyAny>>,
    on_route_drop: Option<Py<PyAny>>,
    reset_options_fn: Option<Py<PyAny>>,
    allow_fusion: bool,
    stacks_batches: bool,
    native_chunk: Option<u32>,
    error_name: Option<String>,
}

impl Authored {
    /// References of its own, not one shared set: Python's collector counts those of a `PyModel`,
    /// and must find that a running handler holds others.
    fn clone_ref(&self, py: Python<'_>) -> Self {
        let copy = |f: &Option<Py<PyAny>>| f.as_ref().map(|f| f.clone_ref(py));
        Self {
            predict_fn: self.predict_fn.clone_ref(py),
            predict_chunk_fn: copy(&self.predict_chunk_fn),
            predict_batch_fn: copy(&self.predict_batch_fn),
            predict_chunk_batch_fn: copy(&self.predict_chunk_batch_fn),
            preprocess_fns: self.preprocess_fns.clone_ref(py),
            configure_fn: copy(&self.configure_fn),
            spec_fn: copy(&self.spec_fn),
            on_episode_end: copy(&self.on_episode_end),
            on_route_drop: copy(&self.on_route_drop),
            reset_options_fn: copy(&self.reset_options_fn),
            allow_fusion: self.allow_fusion,
            stacks_batches: self.stacks_batches,
            native_chunk: self.native_chunk,
            error_name: self.error_name.clone(),
        }
    }
}

struct PyPredict {
    authored: Authored,
    short_warned: rlmesh::binding::lock::Mutex<std::collections::HashSet<String>>,
    edge: rlmesh::binding::Edge,
    last_error: LastPyError,
    nested: Option<Arc<crate::nested::Nested>>,
    envs: RouteEnvs,
}

/// Kept for the one call or binding it belongs to. The lock is never held while an error is made or
/// dropped: both run Python code, where Python's lock may change hands. An error that
/// [ends the program](crate::types::ends_program) goes before others.
#[derive(Clone, Default)]
pub(crate) struct LastPyError(Arc<rlmesh::binding::lock::Mutex<Option<Kept>>>);

struct Kept {
    err: PyErr,
    ends: bool,
}

impl LastPyError {
    fn slot(&self) -> rlmesh::binding::lock::MutexGuard<'_, Option<Kept>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn take(&self) -> Option<PyErr> {
        let kept = self.slot().take();
        kept.map(|kept| kept.err)
    }

    pub(crate) fn take_ending(&self) -> Option<PyErr> {
        let kept = self.slot().take_if(|kept| kept.ends);
        kept.map(|kept| kept.err)
    }

    pub(crate) fn keep(&self, err: PyErr) {
        self.put(err, |kept, ends| ends || !kept.ends);
    }

    pub(crate) fn keep_first(&self, err: PyErr) {
        self.put(err, |kept, ends| ends && !kept.ends);
    }

    fn put(&self, err: PyErr, replaces: impl Fn(&Kept, bool) -> bool) {
        let ends = crate::gate::attach(|py| crate::types::ends_program(py, &err));
        let mut new = Some(Kept { err, ends });
        let mut slot = self.slot();
        if slot.as_ref().is_none_or(|kept| replaces(kept, ends)) {
            std::mem::swap(&mut *slot, &mut new);
        }
        drop(slot);
    }

    /// Keeps `err` if it ends the program: whoever gets it as an error of ours still ends on it.
    pub(crate) fn keep_ending(&self, err: &PyErr) {
        let ends = crate::gate::attach(|py| {
            crate::types::ends_program(py, err).then(|| err.clone_ref(py))
        });
        if let Some(err) = ends {
            self.keep_first(err);
        }
    }

    /// For what a signal's handler raised: a later one replaces it, unless the first is an exit.
    pub(crate) fn keep_signalled(&self, err: PyErr) {
        let first = self.take();
        let err = crate::gate::attach(|py| match first {
            Some(first) if first.is_instance_of::<pyo3::exceptions::PySystemExit>(py) => first,
            first => {
                err.set_context(py, first);
                err
            }
        });
        self.put(err, |_, _| true);
    }

    pub(crate) fn ends_program(&self) -> bool {
        self.slot().as_ref().is_some_and(|kept| kept.ends)
    }

    /// The kept error, if it ends the program.
    pub(crate) fn ending(&self, py: Python<'_>) -> Option<PyErr> {
        let slot = self.slot();
        // The copy runs no Python code: whoever keeps an error has read it before.
        let kept = slot.as_ref().filter(|kept| kept.ends);
        kept.map(|kept| kept.err.clone_ref(py))
    }

    /// The kept error, else `error`.
    pub(crate) fn take_or(&self, error: rlmesh::Error) -> PyErr {
        self.take()
            .unwrap_or_else(|| crate::types::to_py_err(error))
    }
}

/// What comes out of a call: what a signal raised goes before an error that was `kept`, but an exit
/// before both.
pub(crate) fn what_ends(
    py: Python<'_>,
    signalled: Option<PyErr>,
    kept: Option<PyErr>,
) -> Option<PyErr> {
    let exits = |err: &PyErr| err.is_instance_of::<pyo3::exceptions::PySystemExit>(py);
    match (signalled, kept) {
        (Some(raised), Some(kept)) if exits(&kept) && !exits(&raised) => Some(kept),
        (raised, kept) => raised.or(kept),
    }
}

struct ParsedRunOptions {
    options: rlmesh::RunOptions<'static>,
    base_seed: Option<i64>,
    seed_key: Option<String>,
}

/// What a worker drives.
enum Policy {
    Authored(Box<Authored>),
    /// The model served at a participant address, and the time to connect to it.
    Served(String, Duration),
    /// Samples of the env's action space.
    Random,
}

#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(module = "rlmesh._rlmesh")]
pub struct PyModel {
    policy: Policy,
    cadence: rlmesh::binding::CadenceDecl,
    profiler: Arc<ProfileCollector>,
    serving: Arc<rlmesh::binding::lock::Mutex<Serving>>,
    /// The workers of the models this model calls from its predict, by the Python `id` of each.
    inners: rlmesh::binding::lock::Mutex<Vec<(u64, Py<PyModel>)>>,
    run_gate: Arc<std::sync::atomic::AtomicBool>,
}

#[derive(Default)]
struct Serving {
    /// For good: the model is closing.
    stopped: bool,
    triggers: Vec<rlmesh::binding::lifecycle::ShutdownTrigger>,
}

impl Drop for PyModel {
    fn drop(&mut self) {
        self.profiler.log_summary_once();
    }
}
