use pyo3::prelude::*;
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::gen_methods_from_python;
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::inventory::submit;
use std::sync::Arc;
use std::time::Duration;

use super::{LastPyError, PyModel};
use crate::lifecycle::PyServeOptions;
use crate::telemetry::{ProfileCollector, init_tracing};
use crate::types::to_py_err;

type RouteOutcomes = (Vec<Py<PyAny>>, Option<Py<PyAny>>);

#[pymethods]
impl PyModel {
    #[new]
    #[pyo3(signature = (predict_fn, configure_fn=None, on_episode_end=None, on_close=None, predict_chunk_fn=None, predict_batch_fn=None, predict_chunk_batch_fn=None, allow_fusion=true, stacks_batches=true, native_chunk=None, on_route_drop=None, reset_options_fn=None, name=None, preprocess_fn=None, preprocess_chunk_fn=None, preprocess_batch_fn=None, preprocess_chunk_batch_fn=None, execution_horizon=None, timing_execution=None, spec_fn=None, replaces=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        predict_fn: Py<PyAny>,
        configure_fn: Option<Py<PyAny>>,
        on_episode_end: Option<Py<PyAny>>,
        on_close: Option<Py<PyAny>>,
        predict_chunk_fn: Option<Py<PyAny>>,
        predict_batch_fn: Option<Py<PyAny>>,
        predict_chunk_batch_fn: Option<Py<PyAny>>,
        allow_fusion: bool,
        stacks_batches: bool,
        native_chunk: Option<u32>,
        on_route_drop: Option<Py<PyAny>>,
        reset_options_fn: Option<Py<PyAny>>,
        name: Option<String>,
        preprocess_fn: Option<Py<PyAny>>,
        preprocess_chunk_fn: Option<Py<PyAny>>,
        preprocess_batch_fn: Option<Py<PyAny>>,
        preprocess_chunk_batch_fn: Option<Py<PyAny>>,
        execution_horizon: Option<i128>,
        timing_execution: Option<i128>,
        spec_fn: Option<Py<PyAny>>,
        replaces: Option<PyRef<'_, Self>>,
    ) -> PyResult<Self> {
        init_tracing("model_worker");
        let profiler = ProfileCollector::new("model_worker");

        Ok(Self {
            predict_fn,
            predict_chunk_fn,
            predict_batch_fn,
            predict_chunk_batch_fn,
            preprocess_fns: super::preprocess::PreprocessFns {
                predict: preprocess_fn,
                chunk: preprocess_chunk_fn,
                batch: preprocess_batch_fn,
                chunk_batch: preprocess_chunk_batch_fn,
            },
            allow_fusion,
            stacks_batches,
            native_chunk,
            cadence: rlmesh::binding::CadenceDecl {
                execution_horizon,
                timing_execution,
                native_chunk,
            },
            configure_fn,
            spec_fn,
            on_episode_end,
            on_close,
            on_route_drop,
            profiler,
            last_error: LastPyError::default(),
            serving: Arc::default(),
            served: None,
            reset_options_fn,
            inners: Default::default(),
            random: false,
            // One model runs once at a time, whatever worker carries it.
            run_gate: replaces.map_or_else(Arc::default, |worker| worker.run_gate.clone()),
            name,
        })
    }

    /// A worker that drives the model served at the participant address
    /// `address`, waiting up to `timeout_s` seconds to reach it. `timing_execution` is the
    /// cadence a spec given here declares, followed when the server reports none. It dials
    /// under `suites` (`None`: `RLMESH_PAIR_SUITES`, else classical) and
    /// `post_quantum_integrity`.
    #[staticmethod]
    #[pyo3(signature = (address, timeout_s=30.0, timing_execution=None, suites=None, post_quantum_integrity=None))]
    fn served(
        py: Python<'_>,
        address: &str,
        timeout_s: f64,
        timing_execution: Option<i128>,
        suites: Option<Vec<String>>,
        post_quantum_integrity: Option<bool>,
    ) -> PyResult<Self> {
        init_tracing("model_worker");
        let pair = (
            crate::lifecycle::parse_suites(suites)?,
            post_quantum_integrity.unwrap_or(false),
        );
        Ok(Self {
            predict_fn: py.None(),
            predict_chunk_fn: None,
            predict_batch_fn: None,
            predict_chunk_batch_fn: None,
            preprocess_fns: Default::default(),
            allow_fusion: true,
            stacks_batches: true,
            native_chunk: None,
            cadence: rlmesh::binding::CadenceDecl {
                timing_execution,
                ..Default::default()
            },
            configure_fn: None,
            spec_fn: None,
            on_episode_end: None,
            on_close: None,
            on_route_drop: None,
            profiler: ProfileCollector::new("model_worker"),
            last_error: LastPyError::default(),
            serving: Arc::default(),
            served: Some((
                address.to_string(),
                crate::session::timeout(timeout_s)?,
                pair,
            )),
            reset_options_fn: None,
            inners: Default::default(),
            random: false,
            run_gate: Arc::default(),
            name: None,
        })
    }

    /// The random baseline: samples the env's action space.
    #[staticmethod]
    fn random_sample(py: Python<'_>) -> Self {
        init_tracing("model_worker");
        Self {
            predict_fn: py.None(),
            predict_chunk_fn: None,
            predict_batch_fn: None,
            predict_chunk_batch_fn: None,
            preprocess_fns: Default::default(),
            allow_fusion: true,
            stacks_batches: true,
            native_chunk: None,
            cadence: Default::default(),
            configure_fn: None,
            spec_fn: None,
            on_episode_end: None,
            on_close: None,
            on_route_drop: None,
            profiler: ProfileCollector::new("model_worker"),
            last_error: LastPyError::default(),
            serving: Arc::default(),
            served: None,
            reset_options_fn: None,
            inners: Default::default(),
            random: true,
            run_gate: Arc::default(),
            name: None,
        }
    }

    /// Language target and presentation conversion over the shared run facade.
    fn run_facade(
        &self,
        py: Python<'_>,
        target: Py<PyAny>,
        relay: Py<PyAny>,
        options: &Bound<'_, pyo3::types::PyDict>,
    ) -> PyResult<Py<PyAny>> {
        let exclusive = self.served.is_none() && !self.random;
        let lease = exclusive
            .then(|| rlmesh::binding::model::claim_run(self.run_gate.clone()))
            .transpose()
            .map_err(to_py_err)?;
        let last_error = if exclusive {
            self.last_error.clone()
        } else {
            LastPyError::default()
        };
        let parsed = self.run_options(options)?;
        let on_a_robot = matches!(parsed.options.clock, Some(rlmesh::Clock::Wall(_)));
        let refuse = options.get_item("refuse")?.filter(|_| on_a_robot);
        // From before the run is set up until it has closed, when nothing else takes a Ctrl-C.
        let _noted = refuse.as_ref().map(|_| rlmesh::binding::note_for_a_run());
        if let Some(refuse) = &refuse {
            refuse.call1((true,))?;
        }
        let ended = refuse.clone();
        let refuse = refuse.map(Bound::unbind);
        let cancel = rlmesh::ext::CancelToken::new();
        let signal_cancel = cancel.clone();
        last_error.lock().unwrap_or_else(|e| e.into_inner()).take();
        let target = crate::facade::PyEnvTarget::new(py, target, last_error.clone())?;
        let mut hooks = crate::facade::PyFacadeHooks::new(relay, last_error.clone());
        let mut prepared = self.prepared(exclusive);
        prepared.presentation = Some(Box::new(hooks.clone()));
        prepared.run_lease = lease;
        let options = rlmesh::RunOptions {
            cancel: Some(cancel),
            hooks: Some(&mut hooks),
            ..parsed.options
        };
        let signalled = LastPyError::default();
        let poll =
            crate::facade::run_poll(signalled.clone(), refuse, move || signal_cancel.cancel());
        let result = py.detach(|| {
            rlmesh::binding::model::with_caller_poll(poll, || {
                rlmesh::binding::model::run_prepared(
                    prepared,
                    rlmesh::binding::model::adapted_env(Box::new(target)),
                    options,
                )
            })
        });
        match result {
            Ok(result) => match signalled.lock().unwrap_or_else(|e| e.into_inner()).take() {
                // One that came as the run ended.
                Some(raised) => Err(raised),
                None => {
                    if let Some(refuse) = ended {
                        refuse.call1((false, rlmesh::binding::run_was_interrupted()))?;
                    }
                    Ok(crate::facade::result_to_py(py, &result)?
                        .into_any()
                        .unbind())
                }
            },
            Err(error) => {
                let raised = signalled.lock().unwrap_or_else(|e| e.into_inner()).take();
                let raised =
                    raised.or_else(|| last_error.lock().unwrap_or_else(|e| e.into_inner()).take());
                Err(match raised {
                    Some(raised) => crate::types::said_more(py, raised, error),
                    // A run on a robot takes Ctrl-C itself and then sends it on to Python.
                    None => match py.check_signals() {
                        Err(raised) => raised,
                        Ok(()) => to_py_err(error),
                    },
                })
            }
        }
    }

    /// `Model.run_routes`: drives every `(target, options)` route at once
    /// and returns, per route, its result dict or the exception it failed
    /// with, and the interrupt a signal raised, if one did.
    fn run_routes_facade(
        &self,
        py: Python<'_>,
        routes: Vec<(Py<PyAny>, Bound<'_, pyo3::types::PyDict>)>,
    ) -> PyResult<RouteOutcomes> {
        if rlmesh::binding::routes::in_route() {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "run_routes: called from inside a running route (its env, model or hooks); \
                 run the routes from the caller of the outer run_routes instead",
            ));
        }
        let exclusive = self.served.is_none() && !self.random;
        if exclusive && routes.len() > 1 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "run_routes: an in-process Model drives one route at a time, got {}; serve it \
                 (or use a SandboxModel) and run the served model across routes",
                routes.len()
            )));
        }
        let lease = exclusive
            .then(|| rlmesh::binding::model::claim_run(self.run_gate.clone()))
            .transpose()
            .map_err(to_py_err)?;
        let cancel = rlmesh::ext::CancelToken::new();
        let mut errors = Vec::with_capacity(routes.len());
        let mut prepared = Vec::with_capacity(routes.len());
        for (target, options) in routes {
            let parsed = self.run_options(&options)?;
            let error = if exclusive {
                self.last_error.clone()
            } else {
                LastPyError::default()
            };
            error.lock().unwrap_or_else(|e| e.into_inner()).take();
            let target = crate::facade::PyEnvTarget::new(py, target, error.clone())?;
            let mut model = self.prepared(exclusive);
            model.run_lease = lease.clone();
            prepared.push((
                model,
                rlmesh::binding::routes::Route {
                    env: rlmesh::binding::model::adapted_env(Box::new(target)),
                    options: rlmesh::RunOptions {
                        cancel: Some(cancel.clone()),
                        ..parsed.options
                    },
                    base_seed: parsed.base_seed,
                    seed_key: parsed.seed_key,
                },
            ));
            errors.push(error);
        }
        let interrupted = LastPyError::default();
        let signal_cancel = cancel.clone();
        let signal =
            crate::facade::signal_poll(interrupted.clone(), move || signal_cancel.cancel());
        let (slots, route_interrupt) = (errors.clone(), interrupted.clone());
        let poll: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            signal();
            Python::attach(|py| {
                let mut interrupt = route_interrupt.lock().unwrap_or_else(|e| e.into_inner());
                if interrupt.is_some() {
                    return;
                }
                let raised = slots.iter().find_map(|slot| {
                    let slot = slot.lock().unwrap_or_else(|e| e.into_inner());
                    slot.as_ref()
                        .filter(|err| {
                            err.is_instance_of::<pyo3::exceptions::PyKeyboardInterrupt>(py)
                        })
                        .map(|err| err.clone_ref(py))
                });
                if let Some(raised) = raised {
                    *interrupt = Some(raised);
                    cancel.cancel();
                }
            });
        });
        let results = py.detach(|| {
            rlmesh::binding::model::with_caller_poll(poll, || {
                rlmesh::binding::routes::run_routes_prepared(prepared)
            })
        });
        let interrupt = interrupted.lock().unwrap_or_else(|e| e.into_inner()).take();
        let outcomes: Vec<Py<PyAny>> = results
            .into_iter()
            .zip(errors)
            .map(|(result, error)| match (result, &interrupt) {
                (Ok(result), _) => Ok(crate::facade::result_to_py(py, &result)?
                    .into_any()
                    .unbind()),
                (Err(rlmesh::Error::Cancelled), Some(interrupt)) => {
                    Ok(interrupt.clone_ref(py).into_value(py).into_any())
                }
                (Err(failure), _) => Ok(error
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                    .unwrap_or_else(|| to_py_err(failure))
                    .into_value(py)
                    .into_any()),
            })
            .collect::<PyResult<_>>()?;
        let interrupt = interrupt
            .map(|interrupt| interrupt.into_value(py).into_any())
            .or_else(|| {
                outcomes
                    .iter()
                    .find(|outcome| {
                        outcome
                            .bind(py)
                            .is_instance_of::<pyo3::exceptions::PyKeyboardInterrupt>()
                    })
                    .map(|outcome| outcome.clone_ref(py))
            });
        Ok((outcomes, interrupt))
    }

    #[pyo3(signature = (target, replan_every=None, close_env=false, suites=None, post_quantum_integrity=None))]
    fn bind_facade(
        &self,
        py: Python<'_>,
        target: Py<PyAny>,
        replan_every: Option<&Bound<'_, PyAny>>,
        close_env: bool,
        suites: Option<Vec<String>>,
        post_quantum_integrity: Option<bool>,
    ) -> PyResult<crate::bind::PyBinding> {
        let suites = crate::lifecycle::parse_suites(suites)?;
        let replan_every = replan_every.map(crate::clock::bind_ticks).transpose()?;
        self.last_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        let target = crate::facade::PyEnvTarget::new(py, target, self.last_error.clone())?;
        let model = self.prepared(true);
        let result = py.detach(|| {
            rlmesh::binding::model::bind_prepared(
                model,
                rlmesh::binding::model::adapted_env(Box::new(target)),
                rlmesh::BindOptions {
                    replan_every,
                    close_env,
                    suites,
                    post_quantum_integrity: post_quantum_integrity.unwrap_or(false),
                    ..Default::default()
                },
            )
        });
        let binding = result.map_err(|error| {
            self.last_error
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
                .unwrap_or_else(|| to_py_err(error))
        })?;
        crate::bind::PyBinding::from_binding(py, binding, self.last_error.clone())
    }

    /// Binds the model to the env at the session address `env_address`, to
    /// step by hand, replanning every `replan_every` actions (``None``: the
    /// model's declared cadence, else the env's chunk).
    #[pyo3(signature = (env_address, replan_every=None))]
    fn bind(
        &self,
        py: Python<'_>,
        env_address: &str,
        replan_every: Option<u32>,
    ) -> PyResult<crate::bind::PyBinding> {
        crate::bind::PyBinding::connect(
            py,
            self.prepared(true),
            Arc::clone(&self.last_error),
            env_address,
            replan_every,
        )
    }

    /// The workers of the models this model calls from its predict, by the
    /// Python `id` of each: a run, bind or serve of this model drives them
    /// on its episodes.
    fn set_inner_models(&self, inners: Vec<(u64, Py<PyModel>)>) {
        *self.inners.lock().expect("inner models lock poisoned") = inners;
    }

    /// Shows the garbage collector the callbacks, so that a policy which keeps a model of its own
    /// method is collected with it. No `__clear__`: every such cycle passes through a Python object.
    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        visit.call(&self.predict_fn)?;
        let callbacks = [
            &self.predict_chunk_fn,
            &self.predict_batch_fn,
            &self.predict_chunk_batch_fn,
            &self.configure_fn,
            &self.on_episode_end,
            &self.on_close,
            &self.on_route_drop,
            &self.reset_options_fn,
            &self.preprocess_fns.predict,
            &self.preprocess_fns.chunk,
            &self.preprocess_fns.batch,
            &self.preprocess_fns.chunk_batch,
        ];
        for callback in callbacks.into_iter().flatten() {
            visit.call(callback)?;
        }
        if let Ok(inners) = self.inners.try_lock() {
            for (_, inner) in inners.iter() {
                visit.call(inner)?;
            }
        }
        Ok(())
    }

    /// Stop every serve running on this worker (drain, then return), and any
    /// serve that starts later: the model is closing.
    fn stop_serving(&self) {
        let mut serving = self.serving.lock().expect("serving lock poisoned");
        serving.stopped = true;
        for trigger in &serving.triggers {
            trigger.trigger("model closed");
        }
    }

    #[pyo3(signature = (env_address, replan_every=None, latency=0))]
    fn run_local(
        &self,
        py: Python<'_>,
        env_address: &str,
        replan_every: Option<u32>,
        latency: u32,
    ) -> PyResult<Py<PyAny>> {
        self.run_local_for_episodes(
            py,
            env_address,
            1,
            replan_every,
            None,
            None,
            None,
            false,
            None,
            latency,
            None,
        )
    }

    /// `hooks` is a relay object receiving the runtime's per-episode events as
    /// plain data: `episode_started(episode_id, index, env_index, seed, trial)`,
    /// `observation(env_index, episode_ids, values)`, `action(env_index, values)`,
    /// `step(env_index, rewards, terminated, truncated, autoreset_roll, info)`,
    /// and `episode_completed(episode_id, index, env_index, seed, trial, steps,
    /// reward, terminated, truncated, success, duration_s)`. An exception it
    /// raises aborts the run and is re-raised as-is.
    #[pyo3(signature = (env_address, episodes, replan_every=None, seeds=None, max_episode_steps=None, max_episode_seconds=None, close_env=false, trial_index_base=None, latency=0, hooks=None))]
    #[allow(clippy::too_many_arguments)]
    fn run_local_for_episodes(
        &self,
        py: Python<'_>,
        env_address: &str,
        episodes: u64,
        replan_every: Option<u32>,
        seeds: Option<Vec<i64>>,
        max_episode_steps: Option<i64>,
        max_episode_seconds: Option<f64>,
        close_env: bool,
        trial_index_base: Option<u64>,
        latency: u32,
        hooks: Option<Py<PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let lease = rlmesh::binding::model::claim_run(self.run_gate.clone()).map_err(to_py_err)?;
        let mut hooks = crate::facade::PyFacadeHooks::optional(hooks, self.last_error.clone());
        let cancel = rlmesh::ext::CancelToken::new();
        let signal = cancel.clone();
        let max_episode = max_episode_seconds
            .map(|seconds| rlmesh::binding::max_episode_from_secs(seconds).map_err(to_py_err))
            .transpose()?;
        let max_episode_steps = max_episode_steps
            .map(|steps| {
                u64::try_from(steps).map_err(|_| {
                    pyo3::exceptions::PyValueError::new_err("max_episode_steps must be >= 1")
                })
            })
            .transpose()?;
        let mut prepared = self.prepared(true);
        prepared.presentation = Some(Box::new(hooks.clone()));
        prepared.run_lease = Some(lease.clone());
        let options = rlmesh::RunOptions {
            episodes: Some(episodes),
            seeds,
            max_episode_steps,
            max_episode,
            clock: replan_every
                .map_or_else(rlmesh::Clock::stepped, |every| {
                    rlmesh::Clock::stepped().replan_every(every)
                })
                .latency(latency)
                .into(),
            trial_index_base: trial_index_base.unwrap_or(0),
            close_env,
            hooks: Some(&mut hooks),
            cancel: Some(cancel),
            ..Default::default()
        };
        let target = crate::facade::AddressTarget {
            address: env_address.to_owned(),
        };
        let poll = crate::facade::signal_poll(self.last_error.clone(), move || signal.cancel());
        self.last_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        let result = py
            .detach(|| {
                rlmesh::binding::model::with_caller_poll(poll, || {
                    rlmesh::binding::model::run_prepared(
                        prepared,
                        rlmesh::binding::model::adapted_env(Box::new(target)),
                        options,
                    )
                })
            })
            .map_err(|error| {
                self.last_error
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                    .unwrap_or_else(|| to_py_err(error))
            })?;
        let out = crate::facade::result_to_py(py, &result)?;
        for episode in out
            .get_item("episodes")?
            .expect("report episodes")
            .try_iter()?
        {
            let episode = episode?;
            let index: i64 = episode.get_item("index")?.extract()?;
            episode.set_item("index", index + 1)?;
        }
        Ok(out.into_any().unbind())
    }

    /// Serves the model as the participant `name` in the session at
    /// `address`, until a signal or [`stop_serving`](Self::stop_serving).
    #[pyo3(signature = (address, name, options=None, envelope=None, max_batch_size=None, batch_window_ms=None, batch_byte_budget=None, max_in_flight_batches=None, batch_records=None, workflow_edition=None))]
    #[allow(clippy::too_many_arguments)]
    fn serve(
        &self,
        py: Python<'_>,
        address: &str,
        name: &str,
        options: Option<PyServeOptions>,
        envelope: Option<&str>,
        max_batch_size: Option<usize>,
        batch_window_ms: Option<u64>,
        batch_byte_budget: Option<usize>,
        max_in_flight_batches: Option<usize>,
        batch_records: Option<std::path::PathBuf>,
        workflow_edition: Option<String>,
    ) -> PyResult<()> {
        let workflow_edition =
            rlmesh::binding::resolve_workflow_edition(workflow_edition.as_deref())
                .map_err(to_py_err)?;
        let defaults = rlmesh::BatchOptions::default();
        let batching = rlmesh::BatchOptions {
            max_batch_size: max_batch_size.unwrap_or(defaults.max_batch_size),
            batch_window_ms: batch_window_ms.unwrap_or(defaults.batch_window_ms),
            batch_byte_budget: batch_byte_budget.unwrap_or(defaults.batch_byte_budget),
            max_in_flight_batches: max_in_flight_batches.unwrap_or(defaults.max_in_flight_batches),
            batch_records,
        };
        let run_span = tracing::info_span!(
            "rlmesh.model.serve",
            address = %rlmesh_session::address::redact(address)
        );
        let _run_enter = run_span.enter();
        let total_guard = self.profiler.start("model.serve.total");
        let options = options.map(PyServeOptions::into_rust).unwrap_or_default();
        let close = options.close_timeout.unwrap_or(Duration::from_secs(30));
        self.serve_on_session(
            py,
            address,
            name,
            Some(&workflow_edition),
            batching,
            close,
            envelope,
            options,
        )?;
        let _ = total_guard.finish(0);
        Ok(())
    }
}

#[cfg(feature = "stub-gen")]
submit! {
    gen_methods_from_python! {
        r#"
import collections.abc
import os
import typing

class PyModel:
    def __init__(self, predict_fn: collections.abc.Callable[[Value], Value], configure_fn: collections.abc.Callable[[EnvContract], object] | None = None, on_episode_end: collections.abc.Callable[[str], None] | None = None, on_close: collections.abc.Callable[[], None] | None = None, predict_chunk_fn: collections.abc.Callable[[Value, int], Value] | None = None, predict_batch_fn: collections.abc.Callable[[list[Value], list[dict[str, typing.Any]]], list[Value]] | None = None, predict_chunk_batch_fn: collections.abc.Callable[[list[Value], int, list[dict[str, typing.Any]]], list[Value]] | None = None, allow_fusion: bool = True, stacks_batches: bool = True, native_chunk: int | None = None, on_route_drop: collections.abc.Callable[[str], None] | None = None, reset_options_fn: collections.abc.Callable[[dict[str, typing.Any]], typing.Any] | None = None, name: str | None = None, preprocess_fn: collections.abc.Callable[[Value], typing.Any] | None = None, preprocess_chunk_fn: collections.abc.Callable[[Value], typing.Any] | None = None, preprocess_batch_fn: collections.abc.Callable[[list[Value]], typing.Any] | None = None, preprocess_chunk_batch_fn: collections.abc.Callable[[list[Value]], typing.Any] | None = None, execution_horizon: int | None = None, timing_execution: int | None = None, spec_fn: collections.abc.Callable[[], str | None] | None = None, replaces: PyModel | None = None) -> None: ...
    @staticmethod
    def served(address: str, timeout_s: float = 30.0, timing_execution: int | None = None, suites: list[str] | None = None, post_quantum_integrity: bool | None = None) -> PyModel: ...
    def set_inner_models(self, inners: list[tuple[int, PyModel]]) -> None: ...
    @staticmethod
    def random_sample() -> PyModel: ...
    def bind(self, env_address: str, replan_every: int | None = None) -> PyBinding: ...
    def run_facade(self, target: object, relay: object, options: dict[str, typing.Any]) -> dict[str, typing.Any]: ...
    def run_routes_facade(self, routes: list[tuple[object, dict[str, typing.Any]]]) -> tuple[list[typing.Any], BaseException | None]: ...
    def bind_facade(self, target: object, replan_every: int | None = None, close_env: bool = False, suites: list[str] | None = None, post_quantum_integrity: bool | None = None) -> PyBinding: ...
    def stop_serving(self) -> None: ...
    def run_local(self, env_address: str, replan_every: int | None = None, latency: int = 0) -> dict[str, typing.Any]: ...
    def run_local_for_episodes(self, env_address: str, episodes: int, replan_every: int | None = None, seeds: list[int] | None = None, max_episode_steps: int | None = None, max_episode_seconds: float | None = None, close_env: bool = False, trial_index_base: int | None = None, latency: int = 0, hooks: object | None = None) -> dict[str, typing.Any]: ...
    def serve(self, address: str, name: str, options: ServeOptions | None = None, envelope: str | None = None, max_batch_size: int | None = None, batch_window_ms: int | None = None, batch_byte_budget: int | None = None, max_in_flight_batches: int | None = None, batch_records: str | os.PathLike[str] | None = None, workflow_edition: str | None = None) -> None: ...
"#
    }
}
