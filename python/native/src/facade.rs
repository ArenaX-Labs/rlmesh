use crate::model::LastPyError;
use crate::types::to_py_err;
use pyo3::prelude::*;
use pyo3::types::PyDict;
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::gen_stub_pyfunction;
use rlmesh::{EpisodeResult, Flow, RunContext, RunHooks, RunResult, StepEvent, Value};
use std::sync::Arc;

pub(crate) fn value_to_py<'py>(py: Python<'py>, value: &Value) -> PyResult<Bound<'py, PyAny>> {
    let value = rlmesh::binding::model::adapter_value(value).map_err(to_py_err)?;
    crate::adapters::encode_value(py, &value)
}

pub(crate) fn episode_to_py<'py>(
    py: Python<'py>,
    e: &EpisodeResult,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("index", e.index)?;
    out.set_item("seed", e.seed)?;
    out.set_item("trial", e.trial)?;
    out.set_item("steps", e.steps)?;
    out.set_item("reward", e.reward)?;
    out.set_item("terminated", e.terminated)?;
    out.set_item("truncated", e.truncated)?;
    out.set_item("success", e.success)?;
    out.set_item("duration_s", e.duration_s)?;
    out.set_item("predict_ms", e.predict_ms)?;
    out.set_item("step_ms", e.step_ms)?;
    out.set_item("end_reason", e.end_reason.as_deref())?;
    Ok(out)
}

pub(crate) fn result_to_py<'py>(
    py: Python<'py>,
    result: &RunResult,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    let episodes = pyo3::types::PyList::empty(py);
    for e in &result.episodes {
        episodes.append(episode_to_py(py, e)?)?;
    }
    out.set_item("episodes", episodes)?;
    let telemetry = pyo3::types::PyList::empty(py);
    for row in &result.telemetry {
        let item = PyDict::new(py);
        item.set_item("op", &row.op)?;
        item.set_item("component", &row.component)?;
        item.set_item("metric", &row.metric)?;
        item.set_item("unit", &row.unit)?;
        item.set_item("count", row.count)?;
        item.set_item("avg", row.avg)?;
        item.set_item("p50", row.p50)?;
        item.set_item("p95", row.p95)?;
        item.set_item("p99", row.p99)?;
        telemetry.append(item)?;
    }
    out.set_item("telemetry", telemetry)?;
    let advisories = pyo3::types::PyList::empty(py);
    for advisory in &result.advisories {
        advisories.append(crate::adapters::PyAdvisory::from(
            rlmesh_adapters::v1::Advisory {
                severity: if advisory.severity.as_str() == "info" {
                    rlmesh_adapters::v1::AdvisorySeverity::Info
                } else {
                    rlmesh_adapters::v1::AdvisorySeverity::Caution
                },
                message: advisory.message.clone(),
            },
        ))?;
    }
    out.set_item("advisories", advisories)?;
    out.set_item("stop_reason", result.stop_reason.as_deref())?;
    let clock = result
        .clock
        .clone()
        .map(|summary| Py::new(py, crate::clock::PyClockSummary { summary }))
        .transpose()?;
    out.set_item("clock", clock)?;
    let wall = match &result.wall {
        Some(wall) => {
            let item = PyDict::new(py);
            let ms = |d: Option<std::time::Duration>| d.map(|d| d.as_secs_f64() * 1000.0);
            item.set_item("duration", wall.duration.as_secs_f64())?;
            item.set_item("starts", wall.starts)?;
            item.set_item("completions", wall.completions)?;
            item.set_item("skipped", wall.skipped.clone())?;
            item.set_item("chunks_sent", wall.chunks_sent)?;
            item.set_item("dropped", wall.dropped.clone())?;
            item.set_item("shadow_predictions", wall.shadow_predictions)?;
            item.set_item("refused", wall.refused.clone())?;
            item.set_item("clamped", wall.clamped)?;
            item.set_item("lost_steps", wall.lost_steps)?;
            item.set_item("latency_p50_ms", ms(wall.latency_p50))?;
            item.set_item("latency_p99_ms", ms(wall.latency_p99))?;
            item.set_item("latency_max_ms", ms(wall.latency_max))?;
            item.set_item("drifting", wall.drifting)?;
            item.set_item("parked", wall.parked.as_secs_f64())?;
            item.set_item("waited_for", wall.waited_for.as_deref())?;
            Some(item)
        }
        None => None,
    };
    out.set_item("wall", wall)?;
    Ok(out)
}

/// `RunResult.load`: the bundles at `paths` as one result.
#[cfg_attr(
    feature = "stub-gen",
    gen_stub_pyfunction(
        module = "rlmesh._rlmesh",
        python = r#"
def load_run_result(paths: list[str]) -> dict[str, typing.Any]: ...
"#
    )
)]
#[pyfunction]
pub(crate) fn load_run_result(
    py: Python<'_>,
    paths: Vec<std::path::PathBuf>,
) -> PyResult<Bound<'_, PyDict>> {
    use rlmesh::binding::report;
    let result = py
        .detach(|| report::merge(&report::read_bundles(&paths)?))
        .map_err(to_py_err)?;
    result_to_py(py, &result)
}

/// `RunResult.merge`: telemetry rows of several results merged per series.
#[cfg_attr(
    feature = "stub-gen",
    gen_stub_pyfunction(
        module = "rlmesh._rlmesh",
        python = r#"
def merge_telemetry(rows: list[dict[str, typing.Any]]) -> list[dict[str, typing.Any]]: ...
"#
    )
)]
#[pyfunction]
pub(crate) fn merge_telemetry<'py>(
    py: Python<'py>,
    rows: Vec<Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, pyo3::types::PyList>> {
    fn field<'py>(row: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
        row.get_item(key)?
            .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(key.to_owned()))
    }
    let rows = rows
        .iter()
        .map(|row| {
            Ok(rlmesh::TelemetryRow {
                op: field(row, "op")?.extract()?,
                component: field(row, "component")?.extract()?,
                metric: field(row, "metric")?.extract()?,
                unit: field(row, "unit")?.extract()?,
                count: field(row, "count")?.extract()?,
                avg: field(row, "avg")?.extract()?,
                p50: field(row, "p50")?.extract()?,
                p95: field(row, "p95")?.extract()?,
                p99: field(row, "p99")?.extract()?,
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let merged = rlmesh::binding::report::merge_telemetry(&rows);
    let result = RunResult {
        telemetry: merged,
        ..Default::default()
    };
    Ok(result_to_py(py, &result)?
        .get_item("telemetry")?
        .expect("telemetry")
        .cast_into()?)
}

/// `EvalReport.load`: the report of the bundles at `paths`, as its JSON
/// document and its table.
#[cfg_attr(
    feature = "stub-gen",
    gen_stub_pyfunction(
        module = "rlmesh._rlmesh",
        python = r#"
def eval_report(paths: list[str]) -> tuple[str, str]: ...
"#
    )
)]
#[pyfunction]
pub(crate) fn eval_report(
    py: Python<'_>,
    paths: Vec<std::path::PathBuf>,
) -> PyResult<(String, String)> {
    let report = py
        .detach(|| rlmesh::binding::report::EvalReport::load(&paths))
        .map_err(to_py_err)?;
    Ok((report.to_json().to_string(), report.format_table()))
}

#[pyclass(module = "rlmesh._rlmesh")]
pub(crate) struct PyRunContext {
    inner: Arc<dyn RunContext>,
}
#[pymethods]
impl PyRunContext {
    /// Whether the run is on the wall clock, which has no episodes.
    #[getter]
    fn on_wall_clock(&self) -> bool {
        self.inner.on_wall_clock()
    }

    #[getter]
    fn env_contract(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .contract()
            .map_err(to_py_err)?
            .map(|c| {
                let wire = rlmesh::binding::env_contract_to_wire(&c).map_err(to_py_err)?;
                crate::spaces::env_contract_to_py(py, &wire)
            })
            .transpose()
    }
}

#[derive(Clone)]
pub(crate) struct PyFacadeHooks {
    relay: Option<Arc<Py<PyAny>>>,
    error: LastPyError,
    /// Whether the Python hooks override a transform, asked once so a run
    /// without one never takes the GIL for them.
    transforms: Option<bool>,
    /// What a hook asked from a callback that returns no [`Flow`], until taken.
    flow: Flow,
}

/// The relay's `("end" | "stop", reason)` answer as a [`Flow`].
fn flow_of(answer: &Bound<'_, PyAny>) -> PyResult<Flow> {
    Ok(
        match answer.extract::<Option<(String, Option<String>)>>()? {
            Some((kind, reason)) if kind == "stop" => Flow::Stop(reason),
            Some((_, reason)) => Flow::EndEpisode(reason),
            None => Flow::Continue,
        },
    )
}
impl PyFacadeHooks {
    pub(crate) fn new(relay: Py<PyAny>, error: LastPyError) -> Self {
        Self {
            relay: Some(Arc::new(relay)),
            error,
            transforms: None,
            flow: Flow::Continue,
        }
    }
    pub(crate) fn optional(relay: Option<Py<PyAny>>, error: LastPyError) -> Self {
        Self {
            relay: relay.map(Arc::new),
            error,
            transforms: None,
            flow: Flow::Continue,
        }
    }
    fn call(
        &self,
        call: impl for<'py> FnOnce(Python<'py>, &Bound<'py, PyAny>) -> PyResult<()>,
    ) -> rlmesh::Result<()> {
        let Some(relay) = &self.relay else {
            return Ok(());
        };
        Python::attach(|py| call(py, relay.bind(py))).map_err(|err| {
            let native = rlmesh::Error::Internal(err.to_string());
            self.error
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_or_insert(err);
            native
        })
    }

    fn transform(
        &mut self,
        method: &str,
        episode: i64,
        step: i64,
        value: &Value,
    ) -> rlmesh::Result<Option<Value>> {
        if self.transforms.is_none() {
            let mut wants = false;
            self.call(|_, relay| {
                wants = relay.call_method0("wants_transforms")?.extract()?;
                Ok(())
            })?;
            self.transforms = Some(wants);
        }
        if self.transforms != Some(true) {
            return Ok(None);
        }
        let mut out = None;
        let mut flow = Flow::Continue;
        self.call(|py, relay| {
            let (replaced, asked) = relay
                .call_method1(method, (value_to_py(py, value)?, episode, step))?
                .extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>()?;
            flow = flow_of(&asked)?;
            if !replaced.is_none() {
                let value = crate::adapters::decode_value(&replaced)?;
                out = Some(rlmesh::binding::model::facade_value(value).map_err(to_py_err)?);
            }
            Ok(())
        })?;
        self.ask(flow);
        Ok(out)
    }

    fn ask(&mut self, flow: Flow) {
        if self.flow == Flow::Continue {
            self.flow = flow;
        }
    }

    fn asked(
        &self,
        call: impl for<'py> FnOnce(Python<'py>, &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>>,
    ) -> rlmesh::Result<Flow> {
        let mut flow = Flow::Continue;
        self.call(|py, relay| {
            flow = flow_of(&call(py, relay)?)?;
            Ok(())
        })?;
        Ok(flow)
    }
}

impl RunHooks for PyFacadeHooks {
    fn observes(&self) -> bool {
        self.relay.as_ref().is_none_or(|relay| {
            Python::attach(|py| {
                relay
                    .bind(py)
                    .call_method0("observes")
                    .and_then(|observes| observes.extract::<bool>())
                    .unwrap_or(true)
            })
        })
    }

    fn transforms_actions(&self) -> Option<String> {
        self.relay.as_ref().and_then(|relay| {
            Python::attach(|py| {
                relay
                    .bind(py)
                    .call_method0("transforms_actions")
                    .and_then(|name| name.extract::<Option<String>>())
                    .unwrap_or_else(|_| Some("a hook".into()))
            })
        })
    }

    fn on_run_start(&mut self, context: Arc<dyn RunContext>) -> rlmesh::Result<()> {
        let flow = self.asked(|py, relay| {
            relay.call_method1("start", (Py::new(py, PyRunContext { inner: context })?,))
        })?;
        self.ask(flow);
        Ok(())
    }
    fn on_episode_start(&mut self, episode: i64, seed: Option<i64>) -> rlmesh::Result<Flow> {
        self.asked(|_, relay| relay.call_method1("episode_start", (episode, seed)))
    }
    fn on_step(&mut self, e: &StepEvent) -> rlmesh::Result<Flow> {
        self.asked(|py, relay| {
            if !relay.call_method0("wants_step")?.extract::<bool>()? {
                return Ok(py.None().into_bound(py));
            }
            let data = PyDict::new(py);
            data.set_item("episode", e.episode)?;
            data.set_item("seed", e.seed)?;
            data.set_item("step", e.step)?;
            data.set_item("observation", value_to_py(py, &e.observation)?)?;
            data.set_item("action", value_to_py(py, &e.action)?)?;
            data.set_item("reward", e.reward)?;
            data.set_item("terminated", e.terminated)?;
            data.set_item("truncated", e.truncated)?;
            data.set_item("info", value_to_py(py, &Value::Dict(e.info.clone()))?)?;
            data.set_item("predict_ms", e.predict_ms)?;
            data.set_item("step_ms", e.step_ms)?;
            let final_observation = match &e.final_observation {
                Some(observation) => value_to_py(py, observation)?,
                None => py.None().into_bound(py),
            };
            data.set_item("final_observation", final_observation)?;
            relay.call_method1("step", (data,))
        })
    }
    fn on_episode_end(&mut self, result: &EpisodeResult) -> rlmesh::Result<()> {
        let flow = self
            .asked(|py, relay| relay.call_method1("episode_end", (episode_to_py(py, result)?,)))?;
        self.ask(flow);
        Ok(())
    }
    fn on_run_end(&mut self, result: &RunResult) -> rlmesh::Result<()> {
        self.call(|py, relay| {
            relay
                .call_method1("end", (result_to_py(py, result)?,))
                .map(drop)
        })
    }
    fn transform_observation(
        &mut self,
        episode: i64,
        step: i64,
        observation: &Value,
    ) -> rlmesh::Result<Option<Value>> {
        self.transform("transform_observation", episode, step, observation)
    }
    fn transform_action(
        &mut self,
        episode: i64,
        step: i64,
        action: &Value,
    ) -> rlmesh::Result<Option<Value>> {
        self.transform("transform_action", episode, step, action)
    }
    fn take_flow(&mut self) -> Flow {
        std::mem::take(&mut self.flow)
    }
    fn artifacts(&mut self) -> Option<rlmesh::binding::artifacts::ArtifactTap> {
        let mut tap = None;
        let _ = self.call(|_, relay| {
            let handle = relay.call_method0("artifacts")?;
            if !handle.is_none() {
                tap = Some(
                    handle
                        .cast::<crate::viewer::PyEpisodeArtifacts>()?
                        .borrow()
                        .tap
                        .clone(),
                );
            }
            Ok(())
        });
        tap
    }
}

impl rlmesh::binding::model::Presentation for PyFacadeHooks {
    fn on_frame(&mut self, frame: &rlmesh::binding::model::RunFrame<'_>) -> rlmesh::Result<()> {
        self.call(|py, relay| {
            if !relay.call_method0("wants_frame")?.extract::<bool>()? {
                return Ok(());
            }
            relay
                .call_method1(
                    "frame",
                    (
                        value_to_py(py, frame.observation)?,
                        frame.episode,
                        frame.seed,
                        frame.steps,
                        frame.reward,
                        frame.outcome,
                        frame.predict_ms,
                        frame.step_ms,
                        frame.elapsed_s,
                    ),
                )
                .map(drop)
        })
    }
    fn interrupted(&self) -> bool {
        let raised = self.error.lock().unwrap_or_else(|e| e.into_inner());
        raised.as_ref().is_some_and(|err| {
            Python::attach(|py| err.is_instance_of::<pyo3::exceptions::PyKeyboardInterrupt>(py))
        })
    }
    fn views(&self) -> bool {
        let mut views = false;
        let _ = self.call(|_, relay| {
            views = relay.call_method0("wants_frame")?.extract()?;
            Ok(())
        });
        views
    }
    fn directive(&mut self) -> rlmesh::Result<Flow> {
        let mut asked = Flow::Continue;
        self.call(|_, relay| {
            asked = match relay
                .call_method0("directive")?
                .extract::<Option<String>>()?
                .as_deref()
            {
                Some("skip") => Flow::EndEpisode(None),
                Some("quit") => Flow::Stop(None),
                _ => Flow::Continue,
            };
            Ok(())
        })?;
        Ok(asked)
    }
}

pub(crate) struct PyEnvTarget {
    target: Py<PyAny>,
    owned: bool,
    error: LastPyError,
}
impl PyEnvTarget {
    pub(crate) fn new(py: Python<'_>, target: Py<PyAny>, error: LastPyError) -> PyResult<Self> {
        let owned = target.bind(py).getattr("owned")?.extract()?;
        Ok(Self {
            target,
            owned,
            error,
        })
    }
    fn failed(&self, err: PyErr) -> rlmesh::Error {
        let error = rlmesh::Error::Internal(err.to_string());
        self.error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert(err);
        error
    }
}
impl rlmesh::binding::model::EnvAdapter for PyEnvTarget {
    fn owns_env(&self) -> bool {
        self.owned
    }
    fn address(&self) -> Option<String> {
        Python::attach(|py| {
            let address = self.target.bind(py).getattr("robot_address").ok()?;
            address.extract::<Option<String>>().ok()?
        })
    }
    fn open(
        &mut self,
        caller: rlmesh::binding::model::CallerJobs,
    ) -> rlmesh::Result<rlmesh::binding::model::AdaptedEnv> {
        crate::server::py_environment::with_facade_caller(caller, self.error.clone(), || {
            Python::attach(|py| {
                let out = self.target.bind(py).call_method0("open")?;
                let (address, close_over_wire, local) = out.extract()?;
                Ok(rlmesh::binding::model::AdaptedEnv {
                    address,
                    close_over_wire,
                    local,
                })
            })
        })
        .map_err(|err| self.failed(err))
    }
    fn release(&mut self, close_env: bool) -> rlmesh::Result<()> {
        Python::attach(|py| {
            self.target
                .call_method1(py, "release", (close_env,))
                .map(drop)
        })
        .map_err(|err| self.failed(err))
    }
}

pub(crate) fn signal_poll(
    error: LastPyError,
    cancel: impl Fn() + Send + Sync + 'static,
) -> Arc<dyn Fn() + Send + Sync> {
    run_poll(error, None, cancel)
}

/// `refuse` raises once a signal is ending the program. That ends the run too: one that began in
/// that moment did not hear of it.
pub(crate) fn run_poll(
    error: LastPyError,
    refuse: Option<Py<PyAny>>,
    cancel: impl Fn() + Send + Sync + 'static,
) -> Arc<dyn Fn() + Send + Sync> {
    let refused = move || {
        let refuse = refuse.as_ref();
        refuse.is_some_and(|refuse| Python::attach(|py| refuse.call1(py, (false,)).is_err()))
    };
    Arc::new(move || {
        if let Err(err) = crate::client::check_signals() {
            crate::model::keep_signalled(&error, err);
            cancel();
        } else if refused() {
            cancel();
        }
    })
}

pub(crate) struct AddressTarget {
    pub address: String,
}
impl rlmesh::binding::model::EnvAdapter for AddressTarget {
    fn owns_env(&self) -> bool {
        false
    }
    fn open(
        &mut self,
        _: rlmesh::binding::model::CallerJobs,
    ) -> rlmesh::Result<rlmesh::binding::model::AdaptedEnv> {
        Ok(rlmesh::binding::model::AdaptedEnv {
            address: self.address.clone(),
            close_over_wire: true,
            local: false,
        })
    }
    fn release(&mut self, _: bool) -> rlmesh::Result<()> {
        Ok(())
    }
}
