use async_trait::async_trait;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rlmesh::binding::Edge;
use rlmesh::binding::env::{
    CloseRequest, CloseRequest as SingleCloseRequest, CloseResult as SingleCloseResult, EnvError,
    EnvErrorCode, EnvRuntimeError, RenderFrame as NativeRenderFrame, RenderRequest,
    RenderRequest as SingleRenderRequest, RenderResult, RenderResult as SingleRenderResult,
    ResetRequest as SingleResetRequest, ResetResult as SingleResetResult,
    StepRequest as SingleStepRequest, StepResult as SingleStepResult,
};
use rlmesh::binding::env::{
    EndpointPhases, Env as RLMeshEnv, VectorCloseResult as EnvCloseResult,
    VectorEnv as RLMeshVectorEnv, VectorResetRequest as EnvResetRequest,
    VectorResetResult as EnvResetResult, VectorStepRequest as EnvStepRequest,
    VectorStepResult as EnvStepResult,
};
use rlmesh_spaces::spaces::{PolicyOutcome, SpaceSpec, ValidationPolicy};
use rlmesh_spaces::{AutoresetMode, EnvContract, MetaMap, MetaValue, SpaceValue};
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use super::conversion::{
    derive_autoreset_mode, encode_render_png, extract_metadata, extract_render_mode, lane_frame,
    normalize_reset_result, normalize_single_step_result, normalize_vector_step_result,
};
use crate::spaces::{
    ValueBackend, batched_space_values_to_py_neutral, batched_space_values_to_py_with_backend,
    meta_map_to_pydict, py_any_to_meta_map, space_value_to_py_with_backend, value_at_edge,
    values_at_edge,
};
use crate::telemetry::ProfileCollector;
use crate::types::space_value_size as native_value_size;

struct ConformanceWarning {
    kind: String,
    path: String,
    detail: String,
}

fn inject_conformance_warnings(info: &mut Option<MetaMap>, warnings: Vec<ConformanceWarning>) {
    if warnings.is_empty() {
        return;
    }
    let entries = warnings
        .into_iter()
        .map(|warning| {
            MetaValue::Map(BTreeMap::from([
                ("kind".to_string(), MetaValue::String(warning.kind)),
                ("path".to_string(), MetaValue::String(warning.path)),
                ("detail".to_string(), MetaValue::String(warning.detail)),
            ]))
        })
        .collect();
    info.get_or_insert_with(BTreeMap::new).insert(
        rlmesh::binding::edition_defaults(rlmesh::binding::Edition::current())
            .conformance_warning_info_key
            .to_string(),
        MetaValue::List(entries),
    );
}

/// A Rust wrapper around a Python gymnasium environment.
pub struct PyEnvironment {
    env: Py<PyAny>,
    outgoing: Arc<Outgoing>,
    action_space: SpaceSpec,
    env_contract: EnvContract,
    num_envs: usize,
    uses_vector_api: bool,
    profiler: Arc<ProfileCollector>,
    last_phases: EndpointPhases,
    policy: ValidationPolicy,
    warned: HashSet<(String, String)>,
    value_backend: ValueBackend,
    dispatch: Dispatch,
    server_id: u64,
}

fn env_name(env: &Bound<'_, PyAny>) -> String {
    let id = env
        .getattr("spec")
        .and_then(|spec| spec.getattr("id"))
        .and_then(|id| id.extract::<String>());
    if let Ok(id) = id
        && !id.is_empty()
    {
        return id;
    }
    let inner = env.getattr("unwrapped").unwrap_or_else(|_| env.clone());
    inner
        .get_type()
        .qualname()
        .and_then(|name| name.extract::<String>())
        .unwrap_or_else(|_| "env".to_owned())
}

struct Outgoing {
    env: String,
    space: SpaceSpec,
    edge: Edge,
}

impl Outgoing {
    fn encode(
        &self,
        py: Python<'_>,
        observation: &Bound<'_, PyAny>,
        backend: ValueBackend,
    ) -> PyResult<SpaceValue> {
        let edge = Some(&self.edge);
        let encoded = value_at_edge(py, observation, &self.space, backend, edge);
        self.told(py, encoded)
    }

    fn encode_batch(
        &self,
        py: Python<'_>,
        observations: &Bound<'_, PyAny>,
        num_envs: usize,
        backend: ValueBackend,
    ) -> PyResult<Vec<SpaceValue>> {
        let edge = Some(&self.edge);
        let encoded = values_at_edge(py, observations, &self.space, num_envs, backend, edge);
        self.told(py, encoded)
    }

    /// The `final_obs` that Gymnasium's SAME_STEP mode puts into a step's info, one entry a lane and
    /// `None` for a lane that goes on.
    fn encode_finals<'py>(
        &self,
        py: Python<'py>,
        info: Bound<'py, PyAny>,
        num_envs: usize,
        backend: ValueBackend,
    ) -> PyResult<(Bound<'py, PyAny>, Vec<SpaceValue>)> {
        let mut encoded = Vec::new();
        let finals = match info.cast::<PyDict>() {
            Ok(info) => info.get_item("final_obs")?,
            Err(_) => None,
        };
        let Some(finals) = finals.filter(|finals| {
            finals.len().is_ok_and(|lanes| lanes == num_envs)
                && (finals.is_instance_of::<PyList>()
                    || finals
                        .getattr("ndim")
                        .is_ok_and(|ndim| ndim.eq(1).unwrap_or(false)))
        }) else {
            return Ok((info, encoded));
        };
        let (info, finals) = (info.call_method0("copy")?, finals.call_method0("copy")?);
        for lane in 0..num_envs {
            let last = finals.get_item(lane)?;
            if !last.is_none() {
                let last = self.encode(py, &last, backend)?;
                let value = space_value_to_py_with_backend(py, &last, &self.space, backend)?;
                finals.set_item(lane, value)?;
                encoded.push(last);
            }
        }
        info.set_item("final_obs", finals)?;
        Ok((info, encoded))
    }

    fn told<T>(&self, py: Python<'_>, encoded: PyResult<T>) -> PyResult<T> {
        let encoded = encoded.map_err(|err| self.misfit(&err))?;
        for note in self.edge.take_notes() {
            let text = format!("env {:?}: {note}", self.env);
            crate::gate::detach(py, || {
                rlmesh::binding::emit_warning(rlmesh::WarningCategory::UserWarning, text)
            })
            .map_err(crate::types::to_py_err)?;
        }
        Ok(encoded)
    }

    fn misfit(&self, err: &PyErr) -> PyErr {
        let detail = crate::types::py_err_text(err);
        let detail = detail
            .strip_prefix("invalid box value: ")
            .unwrap_or(&detail);
        pyo3::exceptions::PyValueError::new_err(format!(
            "env {:?} returned an observation that doesn't fit its declared observation \
             space {}: {detail}",
            self.env, self.space
        ))
    }
}

thread_local! {
    static IN_SERVER_CALLBACK: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Whether this thread is inside an env callback of server `id`, or serves it.
pub fn in_server_callback(id: u64) -> bool {
    id != 0 && IN_SERVER_CALLBACK.with(std::cell::Cell::get) == id
}

pub(super) fn as_server_callback<R>(id: u64, work: impl FnOnce() -> R) -> R {
    let previous = IN_SERVER_CALLBACK.with(|cell| cell.replace(id));
    let result = work();
    IN_SERVER_CALLBACK.with(|cell| cell.set(previous));
    result
}

/// A Python call queued for the foreground thread (see [`Dispatch::Foreground`]).
pub type ForegroundJob = Box<dyn FnOnce() + Send>;

thread_local! {
    static FACADE_CALLER: std::cell::RefCell<Option<(rlmesh::binding::model::CallerJobs, crate::model::LastPyError)>> = const { std::cell::RefCell::new(None) };
}

pub(crate) fn with_facade_caller<R>(
    caller: rlmesh::binding::model::CallerJobs,
    error: crate::model::LastPyError,
    call: impl FnOnce() -> R,
) -> R {
    struct Restore(
        Option<(
            rlmesh::binding::model::CallerJobs,
            crate::model::LastPyError,
        )>,
    );
    impl Drop for Restore {
        fn drop(&mut self) {
            FACADE_CALLER.with(|slot| *slot.borrow_mut() = self.0.take());
        }
    }
    let _restore = Restore(FACADE_CALLER.with(|slot| slot.replace(Some((caller, error)))));
    call()
}

/// Where an env's Python calls run.
#[derive(Clone)]
pub enum Dispatch {
    Pool,
    Facade(
        rlmesh::binding::model::CallerJobs,
        crate::model::LastPyError,
    ),
    // Inline on the calling thread: a lane's env always runs on its own OS thread, as OSMesa/Vulkan contexts expect.
    Pinned,
    Foreground(std::sync::mpsc::Sender<ForegroundJob>),
}

const FOREGROUND_IDLE_POLL: Duration = Duration::from_millis(100);

/// Run queued foreground calls on the current thread until every sender is
/// gone (the env dropped with the endpoint), calling `on_idle` between waits.
pub fn run_foreground(jobs: std::sync::mpsc::Receiver<ForegroundJob>, mut on_idle: impl FnMut()) {
    loop {
        match jobs.recv_timeout(FOREGROUND_IDLE_POLL) {
            Ok(job) => job(),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => on_idle(),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return,
        }
    }
}

pub struct PySingleEnv(PyEnvironment);

pub struct PyVectorEnv(PyEnvironment);

pub enum PyServerEnv {
    Lanes(Vec<PySingleEnv>),
    Vector(Box<PyVectorEnv>),
}

impl PyServerEnv {
    /// Route the env's Python calls (lane 0's, for lanes) through `jobs`.
    pub fn dispatch_foreground(&mut self, jobs: std::sync::mpsc::Sender<ForegroundJob>) {
        let env = match self {
            PyServerEnv::Lanes(lanes) => &mut lanes[0].0,
            PyServerEnv::Vector(env) => &mut env.0,
        };
        env.dispatch = Dispatch::Foreground(jobs);
    }

    /// Mark every env's callbacks as server `id`'s.
    pub fn set_server_id(&mut self, id: u64) {
        match self {
            PyServerEnv::Lanes(lanes) => lanes.iter_mut().for_each(|lane| lane.0.server_id = id),
            PyServerEnv::Vector(env) => env.0.server_id = id,
        }
    }

    /// Route a vector env's Python calls through `jobs` (one dedicated thread
    /// for a background serve); lanes are already pinned to their threads.
    pub fn dispatch_vector(&mut self, jobs: std::sync::mpsc::Sender<ForegroundJob>) -> bool {
        match self {
            PyServerEnv::Vector(env) => {
                if matches!(env.0.dispatch, Dispatch::Facade(..)) {
                    return false;
                }
                env.0.dispatch = Dispatch::Foreground(jobs);
                true
            }
            PyServerEnv::Lanes(_) => false,
        }
    }

    pub fn env_contract(&self) -> &EnvContract {
        match self {
            PyServerEnv::Lanes(lanes) => &lanes[0].0.env_contract,
            PyServerEnv::Vector(env) => &env.0.env_contract,
        }
    }

    /// The served vector width: the lane count, or the vector env's own.
    pub fn num_envs(&self) -> usize {
        match self {
            PyServerEnv::Lanes(lanes) => lanes.len(),
            PyServerEnv::Vector(env) => env.0.num_envs,
        }
    }

    pub async fn close(&mut self) -> Result<(), EnvRuntimeError> {
        match self {
            PyServerEnv::Lanes(lanes) => {
                // On this thread, where the envs were made, and each whatever the others did.
                let mut closed = Ok(());
                for lane in lanes {
                    let lane = lane.close(CloseRequest).await.map(|_| ());
                    closed = closed.and(lane);
                }
                closed
            }
            PyServerEnv::Vector(env) => env.close(CloseRequest).await.map(|_| ()),
        }
    }
}

impl PyEnvironment {
    /// Create a new PyEnvironment from a Python env object.
    ///
    /// # Arguments
    /// * `env` - Python gymnasium.Env or gymnasium.vector.VectorEnv object
    /// * `native_values` - when true, use `ValueBackend::Native` so a Python
    ///   framework bridge owns obs/action conversion; otherwise `Auto`.
    ///
    /// # Errors
    /// Returns error if:
    /// - `env` doesn't have required methods (reset, step, close)
    /// - Space parsing fails
    pub fn new(env: Py<PyAny>, native_values: bool) -> PyResult<Self> {
        let profiler = ProfileCollector::new("env_server");
        crate::gate::attach(|py| {
            let env_ref = env.bind(py);
            if !env_ref.hasattr("reset")? {
                return Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                    "env must have a 'reset' method",
                ));
            }
            if !env_ref.hasattr("step")? {
                return Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                    "env must have a 'step' method",
                ));
            }
            if !env_ref.hasattr("close")? {
                return Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                    "env must have a 'close' method",
                ));
            }

            let (env_contract, uses_vector_api) = derive_env_contract(env_ref)?;
            let num_envs = env_contract.num_envs as usize;
            let outgoing = Arc::new(Outgoing {
                env: env_name(env_ref),
                space: env_contract.observation_space.clone().unwrap_or_default(),
                edge: Edge::of_env(&env_contract),
            });
            let action_space = env_contract.action_space.clone().unwrap_or_default();

            Ok(Self {
                env,
                outgoing,
                action_space,
                env_contract,
                num_envs,
                uses_vector_api,
                dispatch: FACADE_CALLER
                    .with(|slot| slot.borrow().clone())
                    .map_or(Dispatch::Pool, |(caller, error)| {
                        Dispatch::Facade(caller, error)
                    }),
                server_id: 0,
                profiler,
                last_phases: EndpointPhases::default(),
                policy: rlmesh::binding::settings::validation_policy()
                    .map_err(crate::types::to_py_err)?,
                warned: HashSet::new(),
                value_backend: if native_values {
                    ValueBackend::Native
                } else {
                    ValueBackend::Auto
                },
            })
        })
    }

    fn ensure_single_env(&self, action: &str) -> Result<(), EnvError> {
        if self.uses_single_env_api() {
            return Ok(());
        }

        Err(EnvError::new(
            EnvErrorCode::Internal,
            format!("{action} is only supported for single-env native adaptation"),
        ))
    }

    fn uses_single_env_api(&self) -> bool {
        self.num_envs == 1 && !self.uses_vector_api
    }

    fn enforce(
        policy: ValidationPolicy,
        warned: &mut HashSet<(String, String)>,
        space: &SpaceSpec,
        value: &SpaceValue,
        kind: &str,
        warnings: &mut Vec<ConformanceWarning>,
    ) -> Result<(), EnvError> {
        match policy.check(space, value) {
            PolicyOutcome::Accept => Ok(()),
            PolicyOutcome::Reject(err) => {
                let code = if kind == "action" {
                    EnvErrorCode::InvalidAction
                } else {
                    EnvErrorCode::Internal
                };
                Err(EnvError::new(code, err.to_string()))
            }
            PolicyOutcome::Warn(err) => {
                let path = err.path().to_string();
                if warned.insert((kind.to_string(), path.clone())) {
                    warnings.push(ConformanceWarning {
                        kind: kind.to_string(),
                        path,
                        detail: err.to_string(),
                    });
                }
                Ok(())
            }
        }
    }
}

/// The wire contract of a local Python env, as an `EnvServer` would publish
/// it, and whether the env uses the vector API (`num_envs` or `single_*`
/// spaces). No I/O and no env call beyond attribute reads.
pub fn derive_env_contract(env_ref: &Bound<'_, PyAny>) -> PyResult<(EnvContract, bool)> {
    let num_envs = if env_ref.hasattr("num_envs")? {
        env_ref.getattr("num_envs")?.extract::<usize>()?
    } else {
        1
    };
    let uses_vector_api = env_ref.hasattr("single_observation_space")?
        || env_ref.hasattr("single_action_space")?
        || env_ref.hasattr("num_envs")?;

    let obs_space_attr = if uses_vector_api && env_ref.hasattr("single_observation_space")? {
        "single_observation_space"
    } else {
        "observation_space"
    };

    let action_space_attr = if uses_vector_api && env_ref.hasattr("single_action_space")? {
        "single_action_space"
    } else {
        "action_space"
    };

    for attr in [obs_space_attr, action_space_attr] {
        if !env_ref.hasattr(attr)? {
            return Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(format!(
                "env must have '{attr}'"
            )));
        }
    }
    let obs_space_py = env_ref.getattr(obs_space_attr)?;
    let action_space_py = env_ref.getattr(action_space_attr)?;

    let observation_space = crate::spaces::parse_space(&obs_space_py)?;
    let action_space = crate::spaces::parse_space(&action_space_py)?;

    let env_id = if env_ref.hasattr("spec")? {
        let spec = env_ref.getattr("spec")?;
        if !spec.is_none() && spec.hasattr("id")? {
            spec.getattr("id")?
                .extract::<String>()
                .unwrap_or_else(|_| String::from("UnknownEnv-v1"))
        } else {
            String::from("UnknownEnv-v1")
        }
    } else {
        String::from("UnknownEnv-v1")
    };

    let env_contract = EnvContract {
        id: env_id,
        observation_space: Some(observation_space.clone()),
        action_space: Some(action_space.clone()),
        metadata: extract_metadata(env_ref)?,
        render_mode: extract_render_mode(env_ref)?,
        num_envs: num_envs as u32,
        autoreset_mode: derive_autoreset_mode(env_ref)?,
    };
    rlmesh::binding::env::check_env_chunk(&env_contract).map_err(crate::types::to_py_err)?;
    Ok((env_contract, uses_vector_api))
}

pub fn build_lane_server_env(envs: Vec<Py<PyAny>>, native_values: bool) -> PyResult<PyServerEnv> {
    if envs.is_empty() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "EnvServer needs at least one environment",
        ));
    }
    let mut lanes: Vec<PySingleEnv> = Vec::with_capacity(envs.len());
    for env in envs {
        let mut env = PyEnvironment::new(env, native_values)?;
        if !matches!(env.dispatch, Dispatch::Facade(..)) {
            env.dispatch = Dispatch::Pinned;
        }
        if !env.uses_single_env_api() {
            return Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                "EnvServer serves scalar environments (one per lane). Use VectorEnvServer for \
                 a natively vectorized environment.",
            ));
        }
        if let Some(first) = lanes.first()
            && first.0.env_contract != env.env_contract
        {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "lane {} disagrees with lane 0 on the env contract (spaces, metadata, tags): \
                 every lane of one EnvServer must be the same make()",
                lanes.len()
            )));
        }
        lanes.push(PySingleEnv(env));
    }
    Ok(PyServerEnv::Lanes(lanes))
}

pub fn build_vector_server_env(env: Py<PyAny>, native_values: bool) -> PyResult<PyServerEnv> {
    let env = PyEnvironment::new(env, native_values)?;
    if env.uses_single_env_api() {
        Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
            "VectorEnvServer requires a vectorized environment. Use EnvServer for one environment.",
        ))
    } else if env.num_envs < 2 {
        Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "VectorEnvServer requires num_envs >= 2",
        ))
    } else {
        Ok(PyServerEnv::Vector(Box::new(PyVectorEnv(env))))
    }
}

fn env_error_to_runtime_error(error: EnvError) -> EnvRuntimeError {
    match error.code {
        EnvErrorCode::InvalidAction => EnvRuntimeError::InvalidValue(error.message),
        _ if error.debug_info.is_some() => {
            runtime_env_err(error.message, error.is_recoverable, error.debug_info)
        }
        _ if error.is_recoverable => EnvRuntimeError::Recoverable(error.message),
        _ => EnvRuntimeError::Runtime(error.message),
    }
}

fn py_err_is_recoverable(error: &PyErr) -> bool {
    crate::gate::attach(|py| {
        let value = error.value(py);
        value.is_instance_of::<crate::types::EnvironmentException>()
            && value
                .getattr("is_recoverable")
                .and_then(|flag| flag.is_truthy())
                .unwrap_or(false)
    })
}

fn builtin_class(error: &PyErr) -> Option<String> {
    crate::gate::attach(|py| {
        let value = error.value(py);
        if value.is_instance_of::<crate::types::EnvironmentException>() {
            return None;
        }
        let class = value.get_type();
        let module: String = class.getattr("__module__").ok()?.extract().ok()?;
        (module == "builtins").then(|| class.name().ok()?.extract().ok())?
    })
}

async fn spawn_py<T, E, W, M>(
    dispatch: Dispatch,
    server_id: u64,
    phase: &str,
    work: W,
    into_err: M,
) -> Result<T, E>
where
    T: Send + 'static,
    W: FnOnce(Python<'_>) -> PyResult<T> + Send + 'static,
    M: Fn(String, bool, Option<String>) -> E,
{
    let stop = rlmesh::binding::env::call_stop();
    // Looked at once the interpreter's lock is held: another lane's step may stop the server
    // while this call waits for it.
    let work = move |py: Python<'_>| match stop.is_some_and(|stop| stop.is_cancelled()) {
        true => Ok(None),
        false => as_server_callback(server_id, || work(py)).map(Some),
    };
    let result = match dispatch {
        // In place, as the call may start a runtime: a lane's close can be an RLMesh client's.
        Dispatch::Pinned => tokio::task::block_in_place(|| crate::gate::attach(work)),
        Dispatch::Facade(caller, error) => caller
            .run(move || {
                let result = crate::gate::attach(work);
                if let Err(err) = &result
                    && let Some(interrupt) = crate::gate::attach(|py| {
                        err.is_instance_of::<pyo3::exceptions::PyKeyboardInterrupt>(py)
                            .then(|| err.clone_ref(py))
                    })
                {
                    error.keep_first(interrupt);
                }
                result
            })
            .await
            .map_err(|err| into_err(err.to_string(), false, None))?,
        Dispatch::Pool => tokio::task::spawn_blocking(move || crate::gate::attach(work))
            .await
            .map_err(|e| into_err(format!("{phase} task panicked: {e}"), false, None))?,
        Dispatch::Foreground(jobs) => {
            let (reply, replied) = tokio::sync::oneshot::channel();
            jobs.send(Box::new(move || {
                let _ = reply.send(crate::gate::attach(work));
            }))
            .map_err(|_| {
                into_err(
                    format!("{phase}: the serving thread has stopped"),
                    false,
                    None,
                )
            })?;
            replied.await.map_err(|_| {
                into_err(
                    format!("{phase}: the serving thread has stopped"),
                    false,
                    None,
                )
            })?
        }
    };
    let answered = result.map_err(|e: PyErr| {
        let recoverable = py_err_is_recoverable(&e);
        let mut message = format!("{phase} failed: {}", crate::types::py_err_text(&e));
        if let Some((place, traceback)) = raised_at(&e) {
            if let Some(place) = place {
                message.push_str(&format!(" ({place})"));
            }
            // A viewer or a recording asks for a frame at every step.
            if !recoverable && phase != "render" {
                let traceback = rlmesh_session::address::redact_text(&traceback);
                tracing::error!("the env's {phase} raised\n{traceback}");
            }
        }
        into_err(message, recoverable, builtin_class(&e))
    })?;
    answered.ok_or_else(|| into_err(rlmesh::lockstep::STOPPED_SERVING.into(), false, None))
}

fn raised_at(error: &PyErr) -> Option<(Option<String>, String)> {
    crate::gate::attach(|py| {
        if !error.is_instance_of::<pyo3::exceptions::PyException>(py) {
            return None;
        }
        // Before Python 3.12 a fetched error keeps its traceback beside the exception.
        let error = error.clone_ref(py).into_value(py);
        py.import("rlmesh._raised_at")
            .and_then(|module| module.call_method1("raised_at", (error,)))
            .and_then(|found| found.extract())
            .ok()?
    })
}

static RESET_OPTIONS_WARNED: std::sync::Once = std::sync::Once::new();

fn reset_accepts_options(py: Python<'_>, env_ref: &Bound<'_, PyAny>) -> bool {
    let probe = || -> PyResult<bool> {
        let inspect = py.import("inspect")?;
        let var_keyword = inspect.getattr("Parameter")?.getattr("VAR_KEYWORD")?;
        let parameters = inspect
            .call_method1("signature", (env_ref.getattr("reset")?,))?
            .getattr("parameters")?;
        if parameters.contains("options")? {
            return Ok(true);
        }
        for parameter in parameters.call_method0("values")?.try_iter()? {
            if parameter?.getattr("kind")?.eq(&var_keyword)? {
                return Ok(true);
            }
        }
        Ok(false)
    };
    probe().unwrap_or(true)
}

fn set_reset_options(
    py: Python<'_>,
    env_ref: &Bound<'_, PyAny>,
    kwargs: &Bound<'_, PyDict>,
    options: &MetaMap,
) -> PyResult<()> {
    if reset_accepts_options(py, env_ref) {
        return kwargs.set_item("options", meta_map_to_pydict(py, options)?);
    }
    RESET_OPTIONS_WARNED.call_once(|| {
        tracing::warn!(
            "reset options were requested but this environment's reset() takes no \
             options parameter; resetting without them",
        );
    });
    Ok(())
}

fn internal_env_err(message: String, recoverable: bool, class: Option<String>) -> EnvError {
    EnvError {
        is_recoverable: recoverable,
        debug_info: class,
        ..EnvError::new(EnvErrorCode::Internal, message)
    }
}

fn runtime_env_err(message: String, recoverable: bool, class: Option<String>) -> EnvRuntimeError {
    match class {
        Some(class) => EnvRuntimeError::Raised {
            class,
            message,
            recoverable,
        },
        None if recoverable => EnvRuntimeError::Recoverable(message),
        None => EnvRuntimeError::Runtime(message),
    }
}

impl PyEnvironment {
    #[tracing::instrument(name = "rlmesh.server.reset", skip_all, fields(num_envs = self.num_envs))]
    async fn reset_single(
        &mut self,
        req: SingleResetRequest,
    ) -> Result<SingleResetResult, EnvError> {
        self.ensure_single_env("reset")?;

        let total_guard = self.profiler.start("server.reset.total");
        let env = crate::gate::attach(|py| self.env.clone_ref(py));
        let outgoing = Arc::clone(&self.outgoing);
        let seed = req.seed;
        let options = req.options;
        let profiler = Arc::clone(&self.profiler);
        let value_backend = self.value_backend;

        let (observation, mut info, phases) = spawn_py(
            self.dispatch.clone(),
            self.server_id,
            "reset",
            move |py| {
                let env_ref = env.bind(py);
                let kwargs = PyDict::new(py);
                if let Some(seed) = seed {
                    kwargs.set_item("seed", seed)?;
                }
                if let Some(options) = options.as_ref() {
                    set_reset_options(py, env_ref, &kwargs, options)?;
                }

                let call_guard = profiler.start("server.reset.python_call");
                let result = env_ref.call_method("reset", (), Some(&kwargs))?;
                let user = call_guard.finish(0);

                let (obs, info) = normalize_reset_result(py, result, &outgoing.space)?;

                let encode_guard = profiler.start("server.reset.encode_obs");
                let observation = outgoing.encode(py, &obs, value_backend)?;
                let encode = encode_guard.finish(native_value_size(&observation));

                let info = if info.is_none() {
                    None
                } else {
                    Some(py_any_to_meta_map(&info)?)
                };

                Ok((
                    observation,
                    info,
                    EndpointPhases::from_durations(Duration::ZERO, user, encode),
                ))
            },
            internal_env_err,
        )
        .await?;
        self.last_phases = phases;
        let _ = total_guard
            .finish(native_value_size(&observation) + info.as_ref().map(|m| m.len()).unwrap_or(0));

        let mut warnings = Vec::new();
        Self::enforce(
            self.policy,
            &mut self.warned,
            &self.outgoing.space,
            &observation,
            "observation",
            &mut warnings,
        )?;
        inject_conformance_warnings(&mut info, warnings);

        Ok(SingleResetResult {
            observation: Some(observation),
            info,
            episode_id: None,
        })
    }

    #[tracing::instrument(name = "rlmesh.server.step", skip_all, fields(num_envs = self.num_envs))]
    async fn step_single(&mut self, req: SingleStepRequest) -> Result<SingleStepResult, EnvError> {
        self.ensure_single_env("step")?;

        let mut warnings = Vec::new();
        if let Some(action) = req.action.as_ref() {
            Self::enforce(
                self.policy,
                &mut self.warned,
                &self.action_space,
                action,
                "action",
                &mut warnings,
            )?;
        }

        let total_guard = self.profiler.start("server.step.total");
        let env = crate::gate::attach(|py| self.env.clone_ref(py));
        let outgoing = Arc::clone(&self.outgoing);
        let action_space = self.action_space.clone();
        let action = req.action;
        let action_size = action.as_ref().map(native_value_size).unwrap_or(0);
        let profiler = Arc::clone(&self.profiler);
        let value_backend = self.value_backend;

        let (observation, reward, terminated, truncated, mut info, phases) = spawn_py(
            self.dispatch.clone(),
            self.server_id,
            "step",
            move |py| {
                let env_ref = env.bind(py);

                let decode_guard = profiler.start("server.step.decode_action");
                let action = match action.as_ref() {
                    Some(action) => {
                        space_value_to_py_with_backend(py, action, &action_space, value_backend)?
                            .unbind()
                    }
                    None => py.None(),
                };
                let decode = decode_guard.finish(action_size);

                let call_guard = profiler.start("server.step.python_call");
                let result = env_ref.call_method1("step", (action.bind(py),))?;
                let user = call_guard.finish(0);

                let (obs, reward, terminated, truncated, info) =
                    normalize_single_step_result(result)?;

                let encode_guard = profiler.start("server.step.encode_obs");
                let observation = outgoing.encode(py, &obs, value_backend)?;
                let encode = encode_guard.finish(native_value_size(&observation));

                let info = if info.is_none() {
                    None
                } else {
                    Some(py_any_to_meta_map(&info)?)
                };

                Ok((
                    observation,
                    reward,
                    terminated,
                    truncated,
                    info,
                    EndpointPhases::from_durations(decode, user, encode),
                ))
            },
            internal_env_err,
        )
        .await?;
        self.last_phases = phases;
        let _ = total_guard
            .finish(native_value_size(&observation) + info.as_ref().map(|m| m.len()).unwrap_or(0));

        Self::enforce(
            self.policy,
            &mut self.warned,
            &self.outgoing.space,
            &observation,
            "observation",
            &mut warnings,
        )?;
        inject_conformance_warnings(&mut info, warnings);

        Ok(SingleStepResult {
            observation: Some(observation),
            reward,
            terminated,
            truncated,
            info,
        })
    }

    /// Calls the env's `plan(actions)` when it has one, found through Gymnasium wrappers.
    async fn plan_single(&mut self, actions: Vec<SpaceValue>) -> Result<(), EnvError> {
        self.ensure_single_env("plan")?;
        let env = crate::gate::attach(|py| self.env.clone_ref(py));
        let action_space = self.action_space.clone();
        let value_backend = self.value_backend;
        spawn_py(
            self.dispatch.clone(),
            self.server_id,
            "plan",
            move |py| {
                let env_ref = env.bind(py);
                let plan = if env_ref.hasattr("get_wrapper_attr")? {
                    match env_ref.call_method1("get_wrapper_attr", ("plan",)) {
                        Ok(plan) => Some(plan),
                        Err(err)
                            if err.is_instance_of::<pyo3::exceptions::PyAttributeError>(py) =>
                        {
                            None
                        }
                        Err(err) => return Err(err),
                    }
                } else {
                    env_ref.getattr("plan").ok()
                };
                let Some(plan) = plan.filter(|plan| plan.is_callable()) else {
                    return Ok(());
                };
                let actions = actions
                    .iter()
                    .map(|action| {
                        space_value_to_py_with_backend(py, action, &action_space, value_backend)
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                plan.call1((pyo3::types::PyList::new(py, actions)?,))?;
                Ok(())
            },
            internal_env_err,
        )
        .await
    }

    #[tracing::instrument(name = "rlmesh.server.render", skip_all, fields(num_envs = self.num_envs))]
    async fn render_single(
        &mut self,
        req: SingleRenderRequest,
    ) -> Result<SingleRenderResult, EnvError> {
        self.ensure_single_env("render")?;
        if matches!(req.env_index, Some(index) if index != 0) {
            return Err(EnvError::new(
                EnvErrorCode::InvalidAction,
                format!(
                    "single-env render only supports env_index 0, got {}",
                    req.env_index.unwrap_or_default()
                ),
            ));
        }

        let total_guard = self.profiler.start("server.render.total");
        let env = crate::gate::attach(|py| self.env.clone_ref(py));
        let profiler = Arc::clone(&self.profiler);

        let (result, phases) = spawn_py(
            self.dispatch.clone(),
            self.server_id,
            "render",
            move |py| {
                let env_ref = env.bind(py);
                if env_ref.hasattr("render")? {
                    let call_guard = profiler.start("server.render.python_call");
                    let frame = env_ref.call_method0("render")?;
                    let user = call_guard.finish(0);

                    let encode_guard = profiler.start("server.render.encode_frame");
                    let encoded = encode_render_png(py, &frame)?;
                    let encoded_len = encoded.as_ref().map(|raw| raw.len()).unwrap_or(0);
                    let encode = encode_guard.finish(encoded_len);
                    return Ok((
                        encoded,
                        EndpointPhases::from_durations(Duration::ZERO, user, encode),
                    ));
                }

                Ok((None, EndpointPhases::default()))
            },
            internal_env_err,
        )
        .await?;

        self.last_phases = phases;
        let frame_bytes = result.as_ref().map(|raw| raw.len()).unwrap_or(0);
        let _ = total_guard.finish(frame_bytes);

        Ok(SingleRenderResult {
            frame: result.map(|raw| NativeRenderFrame { frame: raw }),
        })
    }

    #[tracing::instrument(name = "rlmesh.server.close", skip_all, fields(num_envs = self.num_envs))]
    async fn close_single(
        &mut self,
        _req: SingleCloseRequest,
    ) -> Result<SingleCloseResult, EnvError> {
        self.ensure_single_env("close")?;

        let total_guard = self.profiler.start("server.close.total");
        let env = crate::gate::attach(|py| self.env.clone_ref(py));
        let profiler = Arc::clone(&self.profiler);

        spawn_py(
            self.dispatch.clone(),
            self.server_id,
            "close",
            move |py| {
                let env_ref = env.bind(py);
                let call_guard = profiler.start("server.close.python_call");
                env_ref.call_method0("close")?;
                let _ = call_guard.finish(0);
                Ok(())
            },
            internal_env_err,
        )
        .await?;

        let _ = total_guard.finish(0);
        self.profiler.log_summary_once();
        Ok(SingleCloseResult)
    }

    #[tracing::instrument(name = "rlmesh.server.reset", skip_all, fields(num_envs = self.num_envs))]
    async fn reset_vector(
        &mut self,
        req: EnvResetRequest,
    ) -> Result<EnvResetResult, EnvRuntimeError> {
        let total_guard = self.profiler.start("server.reset.total");
        let env = crate::gate::attach(|py| self.env.clone_ref(py));
        let outgoing = Arc::clone(&self.outgoing);
        let seeds = req.seeds;
        let options = req.options;
        let num_envs = self.num_envs;
        let profiler = Arc::clone(&self.profiler);
        let value_backend = self.value_backend;

        let (observations, mut info, obs_bytes, phases) = spawn_py(
            self.dispatch.clone(),
            self.server_id,
            "reset",
            move |py| {
                let env_ref = env.bind(py);
                let kwargs = PyDict::new(py);
                if !seeds.is_empty() {
                    if seeds.len() == 1 {
                        kwargs.set_item("seed", seeds[0])?;
                    } else {
                        kwargs.set_item("seed", seeds.clone())?;
                    }
                }
                if let Some(options) = options.as_ref() {
                    set_reset_options(py, env_ref, &kwargs, options)?;
                }

                let call_guard = profiler.start("server.reset.python_call");
                let result = env_ref.call_method("reset", (), Some(&kwargs))?;
                let user = call_guard.finish(0);

                let (obs, info) = normalize_reset_result(py, result, &outgoing.space)?;

                let encode_guard = profiler.start("server.reset.encode_obs");
                let observations = outgoing.encode_batch(py, &obs, num_envs, value_backend)?;
                let obs_bytes = observations.iter().map(native_value_size).sum::<usize>();
                let encode = encode_guard.finish(obs_bytes);

                let info = if info.is_none() {
                    None
                } else {
                    Some(py_any_to_meta_map(&info)?)
                };

                Ok((
                    observations,
                    info,
                    obs_bytes,
                    EndpointPhases::from_durations(Duration::ZERO, user, encode),
                ))
            },
            runtime_env_err,
        )
        .await?;
        self.last_phases = phases;
        let _ = total_guard.finish(obs_bytes);

        let mut warnings = Vec::new();
        for observation in &observations {
            Self::enforce(
                self.policy,
                &mut self.warned,
                &self.outgoing.space,
                observation,
                "observation",
                &mut warnings,
            )
            .map_err(env_error_to_runtime_error)?;
        }
        inject_conformance_warnings(&mut info, warnings);

        Ok(EnvResetResult {
            observations,
            info,
            episode_ids: vec![],
        })
    }

    #[tracing::instrument(name = "rlmesh.server.step", skip_all, fields(num_envs = self.num_envs))]
    async fn step_vector(&mut self, req: EnvStepRequest) -> Result<EnvStepResult, EnvRuntimeError> {
        if req.actions.len() != self.num_envs {
            return Err(EnvRuntimeError::InvalidValue(format!(
                "expected {} actions, got {}",
                self.num_envs,
                req.actions.len()
            )));
        }

        let mut warnings = Vec::new();
        for action in &req.actions {
            Self::enforce(
                self.policy,
                &mut self.warned,
                &self.action_space,
                action,
                "action",
                &mut warnings,
            )
            .map_err(env_error_to_runtime_error)?;
        }

        let total_guard = self.profiler.start("server.step.total");
        let env = crate::gate::attach(|py| self.env.clone_ref(py));
        let action_space = self.action_space.clone();
        let outgoing = Arc::clone(&self.outgoing);
        let actions = req.actions;
        let num_envs = self.num_envs;
        let profiler = Arc::clone(&self.profiler);
        let value_backend = self.value_backend;
        let same_step = self.env_contract.autoreset_mode == AutoresetMode::SameStep;

        let (
            observations,
            finals,
            rewards,
            terminated,
            truncated,
            mut info,
            action_bytes,
            obs_bytes,
            phases,
        ) = spawn_py(
            self.dispatch.clone(),
            self.server_id,
            "step",
            move |py| {
                let env_ref = env.bind(py);

                let decode_guard = profiler.start("server.step.decode_action");
                let action = if matches!(value_backend, ValueBackend::Native) {
                    batched_space_values_to_py_neutral(py, &actions, &action_space)?
                } else {
                    batched_space_values_to_py_with_backend(
                        py,
                        &actions,
                        &action_space,
                        value_backend,
                    )?
                };
                let action_bytes = actions.iter().map(native_value_size).sum::<usize>();
                let decode = decode_guard.finish(action_bytes);

                let call_guard = profiler.start("server.step.python_call");
                let result = env_ref.call_method1("step", (&action,))?;
                let user = call_guard.finish(0);

                let (obs, rewards, terminated, truncated, info) =
                    normalize_vector_step_result(result, num_envs)?;

                let encode_guard = profiler.start("server.step.encode_obs");
                let observations = outgoing.encode_batch(py, &obs, num_envs, value_backend)?;
                let obs_bytes = observations.iter().map(native_value_size).sum::<usize>();
                let (info, finals) = if same_step {
                    outgoing.encode_finals(py, info, num_envs, value_backend)?
                } else {
                    (info, Vec::new())
                };
                let encode = encode_guard.finish(obs_bytes);

                let info = if info.is_none() {
                    None
                } else {
                    Some(py_any_to_meta_map(&info)?)
                };

                Ok((
                    observations,
                    finals,
                    rewards,
                    terminated,
                    truncated,
                    info,
                    action_bytes,
                    obs_bytes,
                    EndpointPhases::from_durations(decode, user, encode),
                ))
            },
            runtime_env_err,
        )
        .await?;
        self.last_phases = phases;
        let _ = total_guard.finish(action_bytes + obs_bytes);

        for observation in observations.iter().chain(&finals) {
            Self::enforce(
                self.policy,
                &mut self.warned,
                &self.outgoing.space,
                observation,
                "observation",
                &mut warnings,
            )
            .map_err(env_error_to_runtime_error)?;
        }
        inject_conformance_warnings(&mut info, warnings);

        Ok(EnvStepResult {
            observations,
            rewards,
            terminated,
            truncated,
            info,
            completed_episodes: vec![],
            episode_ids: vec![],
        })
    }

    #[tracing::instrument(name = "rlmesh.server.render", skip_all, fields(num_envs = self.num_envs))]
    async fn render_vector(&mut self, req: RenderRequest) -> Result<RenderResult, EnvRuntimeError> {
        let total_guard = self.profiler.start("server.render.total");
        let env = crate::gate::attach(|py| self.env.clone_ref(py));
        let profiler = Arc::clone(&self.profiler);
        let (lane, lanes) = (req.env_index.unwrap_or(0), self.num_envs);

        let (result, phases) = spawn_py(
            self.dispatch.clone(),
            self.server_id,
            "render",
            move |py| {
                let env_ref = env.bind(py);

                if env_ref.hasattr("render")? {
                    let call_guard = profiler.start("server.render.python_call");
                    let frame = env_ref.call_method0("render")?;
                    let user = call_guard.finish(0);

                    let encode_guard = profiler.start("server.render.encode_frame");
                    let encoded = encode_render_png(py, &lane_frame(&frame, lane, lanes)?)?;
                    let encoded_len = encoded.as_ref().map(|raw| raw.len()).unwrap_or(0);
                    let encode = encode_guard.finish(encoded_len);
                    return Ok((
                        encoded,
                        EndpointPhases::from_durations(Duration::ZERO, user, encode),
                    ));
                }

                Ok((None, EndpointPhases::default()))
            },
            runtime_env_err,
        )
        .await?;

        self.last_phases = phases;
        let frame_bytes = result.as_ref().map(|raw| raw.len()).unwrap_or(0);
        let _ = total_guard.finish(frame_bytes);

        Ok(RenderResult {
            frame: result.map(|raw| NativeRenderFrame { frame: raw }),
        })
    }

    #[tracing::instrument(name = "rlmesh.server.close", skip_all, fields(num_envs = self.num_envs))]
    async fn close_vector(
        &mut self,
        _req: CloseRequest,
    ) -> Result<EnvCloseResult, EnvRuntimeError> {
        let total_guard = self.profiler.start("server.close.total");
        let env = crate::gate::attach(|py| self.env.clone_ref(py));
        let profiler = Arc::clone(&self.profiler);

        spawn_py(
            self.dispatch.clone(),
            self.server_id,
            "close",
            move |py| {
                let env_ref = env.bind(py);
                let call_guard = profiler.start("server.close.python_call");
                env_ref.call_method0("close")?;
                let _ = call_guard.finish(0);
                Ok(())
            },
            runtime_env_err,
        )
        .await?;

        let _ = total_guard.finish(0);
        self.profiler.log_summary_once();

        Ok(EnvCloseResult {
            final_episodes: vec![],
        })
    }
}

impl Drop for PyEnvironment {
    fn drop(&mut self) {
        self.profiler.log_summary_once();
    }
}

#[async_trait]
impl RLMeshEnv for PySingleEnv {
    fn observation_space(&self) -> &SpaceSpec {
        &self.0.outgoing.space
    }

    fn action_space(&self) -> &SpaceSpec {
        &self.0.action_space
    }

    fn env_contract(&self) -> &EnvContract {
        &self.0.env_contract
    }

    async fn reset(
        &mut self,
        req: SingleResetRequest,
    ) -> Result<SingleResetResult, EnvRuntimeError> {
        self.0
            .reset_single(req)
            .await
            .map_err(env_error_to_runtime_error)
    }

    async fn step(&mut self, req: SingleStepRequest) -> Result<SingleStepResult, EnvRuntimeError> {
        self.0
            .step_single(req)
            .await
            .map_err(env_error_to_runtime_error)
    }

    async fn plan(&mut self, actions: Vec<SpaceValue>) -> Result<(), EnvRuntimeError> {
        self.0
            .plan_single(actions)
            .await
            .map_err(env_error_to_runtime_error)
    }

    async fn render(
        &mut self,
        req: SingleRenderRequest,
    ) -> Result<SingleRenderResult, EnvRuntimeError> {
        self.0
            .render_single(req)
            .await
            .map_err(env_error_to_runtime_error)
    }

    async fn close(
        &mut self,
        req: SingleCloseRequest,
    ) -> Result<SingleCloseResult, EnvRuntimeError> {
        self.0
            .close_single(req)
            .await
            .map_err(env_error_to_runtime_error)
    }

    fn take_last_phases(&mut self) -> EndpointPhases {
        std::mem::take(&mut self.0.last_phases)
    }
}

#[async_trait]
impl RLMeshVectorEnv for PyVectorEnv {
    fn observation_space(&self) -> &SpaceSpec {
        &self.0.outgoing.space
    }

    fn steps_off_runtime(&self) -> bool {
        !matches!(self.0.dispatch, Dispatch::Pinned)
    }

    fn action_space(&self) -> &SpaceSpec {
        &self.0.action_space
    }

    fn num_envs(&self) -> usize {
        self.0.num_envs
    }

    fn env_contract(&self) -> &EnvContract {
        &self.0.env_contract
    }

    async fn reset(&mut self, req: EnvResetRequest) -> Result<EnvResetResult, EnvRuntimeError> {
        self.0.reset_vector(req).await
    }

    async fn step(&mut self, req: EnvStepRequest) -> Result<EnvStepResult, EnvRuntimeError> {
        self.0.step_vector(req).await
    }

    async fn render(&mut self, req: RenderRequest) -> Result<RenderResult, EnvRuntimeError> {
        self.0.render_vector(req).await
    }

    async fn close(&mut self, req: CloseRequest) -> Result<EnvCloseResult, EnvRuntimeError> {
        self.0.close_vector(req).await
    }

    fn take_last_phases(&mut self) -> EndpointPhases {
        std::mem::take(&mut self.0.last_phases)
    }
}

#[cfg(test)]
mod tests;
