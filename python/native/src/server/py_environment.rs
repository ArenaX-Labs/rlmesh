use async_trait::async_trait;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rlmesh::binding::env::{
    EndpointPhases, Env as RLMeshEnv, VectorCloseResult as EnvCloseResult,
    VectorEnv as RLMeshVectorEnv, VectorResetRequest as EnvResetRequest,
    VectorResetResult as EnvResetResult, VectorStepRequest as EnvStepRequest,
    VectorStepResult as EnvStepResult,
};
use rlmesh::binding::env::{EnvError, EnvErrorCode};
use rlmesh_spaces::errors::EnvRuntimeError;
use rlmesh_spaces::spaces::{PolicyOutcome, SpaceSpec, ValidationPolicy};
use rlmesh_spaces::{
    CloseRequest, CloseRequest as SingleCloseRequest, CloseResult as SingleCloseResult,
    EnvContract, MetaMap, MetaValue, RenderFrame as NativeRenderFrame, RenderRequest,
    RenderRequest as SingleRenderRequest, RenderResult, RenderResult as SingleRenderResult,
    ResetRequest as SingleResetRequest, ResetResult as SingleResetResult, SpaceValue,
    StepRequest as SingleStepRequest, StepResult as SingleStepResult,
};
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use super::conversion::{
    derive_autoreset_mode, encode_render_png, extract_metadata, extract_render_mode, lane_frame,
    normalize_reset_result, normalize_single_step_result, normalize_vector_step_result,
};
use crate::spaces::{
    ValueBackend, batched_space_values_to_py_neutral, batched_space_values_to_py_with_backend,
    meta_map_to_pydict, py_any_to_batched_space_values_with_backend, py_any_to_meta_map,
    py_any_to_space_value_with_backend, space_value_to_py_with_backend,
};
use crate::telemetry::ProfileCollector;
use crate::types::space_value_size as native_value_size;

struct ConformanceWarning {
    kind: String,
    path: String,
    detail: String,
}

fn validation_policy_from_env() -> ValidationPolicy {
    let raw = match std::env::var("RLMESH_VALIDATION_POLICY") {
        Ok(raw) => raw,
        Err(_) => return ValidationPolicy::Warn,
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "strict" => ValidationPolicy::Strict,
        "off" => ValidationPolicy::Off,
        // Unrecognized values default to warn; no stderr print (clippy::print_stderr is denied).
        _ => ValidationPolicy::Warn,
    }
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
    observation_space: SpaceSpec,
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
    name: Arc<str>,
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

fn observation_misfit(name: &str, space: &SpaceSpec, err: &PyErr) -> PyErr {
    let detail = crate::types::py_err_text(err);
    let detail = detail
        .strip_prefix("invalid box value: ")
        .unwrap_or(&detail);
    pyo3::exceptions::PyValueError::new_err(format!(
        "env {name:?} returned an observation that doesn't fit its declared observation \
         space {space}: {detail}"
    ))
}

thread_local! {
    static IN_SERVER_CALLBACK: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Whether this thread is inside an env callback of server `id`.
pub fn in_server_callback(id: u64) -> bool {
    id != 0 && IN_SERVER_CALLBACK.with(std::cell::Cell::get) == id
}

fn as_server_callback<R>(id: u64, work: impl FnOnce() -> R) -> R {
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
                for lane in lanes {
                    lane.close(CloseRequest::default()).await?;
                }
                Ok(())
            }
            PyServerEnv::Vector(env) => env.close(CloseRequest::default()).await.map(|_| ()),
        }
    }
}

impl PyEnvironment {
    /// Create a new PyEnvironment from a Python env object.
    ///
    /// # Arguments
    /// * `env` - Python gymnasium.Env or gymnasium.vector.VectorEnv object
    ///
    /// # Arguments
    /// * `native_values` - when true, use `ValueBackend::Native` so a Python
    ///   framework bridge owns obs/action conversion; otherwise `Auto`.
    ///
    /// # Errors
    /// Returns error if:
    /// - `env` doesn't have required methods (reset, step, close)
    /// - Space parsing fails
    pub fn new(env: Py<PyAny>, native_values: bool) -> PyResult<Self> {
        let profiler = ProfileCollector::new("env_server");
        Python::attach(|py| {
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
            let name: Arc<str> = env_name(env_ref).into();
            let observation_space = env_contract.observation_space.clone().unwrap_or_default();
            let action_space = env_contract.action_space.clone().unwrap_or_default();

            Ok(Self {
                env,
                observation_space,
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
                policy: validation_policy_from_env(),
                warned: HashSet::new(),
                value_backend: if native_values {
                    ValueBackend::Native
                } else {
                    ValueBackend::Auto
                },
                name,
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

/// Wrap scalar env objects as the lanes of one endpoint (one env = one lane).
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
    Python::attach(|py| {
        let value = error.value(py);
        value.is_instance_of::<crate::types::EnvironmentException>()
            && value
                .getattr("is_recoverable")
                .and_then(|flag| flag.is_truthy())
                .unwrap_or(false)
    })
}

fn builtin_class(error: &PyErr) -> Option<String> {
    Python::attach(|py| {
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
    let work = move |py: Python<'_>| as_server_callback(server_id, || work(py));
    let result = match dispatch {
        Dispatch::Pinned => Python::attach(work),
        Dispatch::Facade(caller, error) => caller
            .run(move || {
                let result = Python::attach(work);
                if let Err(err) = &result
                    && Python::attach(|py| {
                        err.is_instance_of::<pyo3::exceptions::PyKeyboardInterrupt>(py)
                    })
                {
                    error
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get_or_insert_with(|| Python::attach(|py| err.clone_ref(py)));
                }
                result
            })
            .await
            .map_err(|err| into_err(err.to_string(), false, None))?,
        Dispatch::Pool => tokio::task::spawn_blocking(move || Python::attach(work))
            .await
            .map_err(|e| into_err(format!("{phase} task panicked: {e}"), false, None))?,
        Dispatch::Foreground(jobs) => {
            let (reply, replied) = tokio::sync::oneshot::channel();
            jobs.send(Box::new(move || {
                let _ = reply.send(Python::attach(work));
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
    result.map_err(|e: PyErr| {
        into_err(
            format!("{phase} failed: {}", crate::types::py_err_text(&e)),
            py_err_is_recoverable(&e),
            builtin_class(&e),
        )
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
        let env = Python::attach(|py| self.env.clone_ref(py));
        let observation_space = self.observation_space.clone();
        let seed = req.seed;
        let options = req.options;
        let profiler = Arc::clone(&self.profiler);
        let value_backend = self.value_backend;
        let name = Arc::clone(&self.name);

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

                let (obs, info) = normalize_reset_result(py, result, &observation_space)?;

                let encode_guard = profiler.start("server.reset.encode_obs");
                let observation =
                    py_any_to_space_value_with_backend(py, &obs, &observation_space, value_backend)
                        .map_err(|err| observation_misfit(&name, &observation_space, &err))?;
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
            &self.observation_space,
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
        let env = Python::attach(|py| self.env.clone_ref(py));
        let observation_space = self.observation_space.clone();
        let action_space = self.action_space.clone();
        let action = req.action;
        let action_size = action.as_ref().map(native_value_size).unwrap_or(0);
        let profiler = Arc::clone(&self.profiler);
        let value_backend = self.value_backend;
        let name = Arc::clone(&self.name);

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
                let observation =
                    py_any_to_space_value_with_backend(py, &obs, &observation_space, value_backend)
                        .map_err(|err| observation_misfit(&name, &observation_space, &err))?;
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
            &self.observation_space,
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
        let env = Python::attach(|py| self.env.clone_ref(py));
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
        let env = Python::attach(|py| self.env.clone_ref(py));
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
        let env = Python::attach(|py| self.env.clone_ref(py));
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
        let env = Python::attach(|py| self.env.clone_ref(py));
        let observation_space = self.observation_space.clone();
        let seeds = req.seeds;
        let options = req.options;
        let num_envs = self.num_envs;
        let profiler = Arc::clone(&self.profiler);
        let value_backend = self.value_backend;
        let name = Arc::clone(&self.name);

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

                let (obs, info) = normalize_reset_result(py, result, &observation_space)?;

                let encode_guard = profiler.start("server.reset.encode_obs");
                let observations = py_any_to_batched_space_values_with_backend(
                    py,
                    &obs,
                    &observation_space,
                    num_envs,
                    value_backend,
                )
                .map_err(|err| observation_misfit(&name, &observation_space, &err))?;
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
                &self.observation_space,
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
        let env = Python::attach(|py| self.env.clone_ref(py));
        let action_space = self.action_space.clone();
        let observation_space = self.observation_space.clone();
        let actions = req.actions;
        let num_envs = self.num_envs;
        let profiler = Arc::clone(&self.profiler);
        let value_backend = self.value_backend;
        let name = Arc::clone(&self.name);

        let (
            observations,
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
                let observations = py_any_to_batched_space_values_with_backend(
                    py,
                    &obs,
                    &observation_space,
                    num_envs,
                    value_backend,
                )
                .map_err(|err| observation_misfit(&name, &observation_space, &err))?;
                let obs_bytes = observations.iter().map(native_value_size).sum::<usize>();
                let encode = encode_guard.finish(obs_bytes);

                let info = if info.is_none() {
                    None
                } else {
                    Some(py_any_to_meta_map(&info)?)
                };

                Ok((
                    observations,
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

        for observation in &observations {
            Self::enforce(
                self.policy,
                &mut self.warned,
                &self.observation_space,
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
        let env = Python::attach(|py| self.env.clone_ref(py));
        let profiler = Arc::clone(&self.profiler);
        let lane = req.env_index;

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
                    let encoded = encode_render_png(py, &lane_frame(&frame, lane)?)?;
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
        let env = Python::attach(|py| self.env.clone_ref(py));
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
        &self.0.observation_space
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
        &self.0.observation_space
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
mod tests {
    use super::*;

    #[tokio::test]
    async fn malformed_actions_are_recoverable_before_python_callbacks() {
        let env = Python::attach(|py| {
            pyo3::types::PyModule::from_code(
                py,
                pyo3::ffi::c_str!(
                    r#"import gymnasium as gym
class Env:
    observation_space = gym.spaces.Discrete(2)
    action_space = gym.spaces.Dict({'nested': gym.spaces.Dict({'choice': gym.spaces.Discrete(3)})})
    def reset(self, **kwargs): return 0, {}
    def step(self, action): return 0, 0.0, False, False, {}
    def close(self): pass
env = Env()
"#
                ),
                pyo3::ffi::c_str!("test_actions.py"),
                pyo3::ffi::c_str!("test_actions"),
            )
            .unwrap()
            .getattr("env")
            .unwrap()
            .unbind()
        });
        let mut env = PyEnvironment::new(env, false).unwrap();
        if !matches!(env.dispatch, Dispatch::Facade(..)) {
            env.dispatch = Dispatch::Pinned;
        }
        for policy in [
            ValidationPolicy::Warn,
            ValidationPolicy::Strict,
            ValidationPolicy::Off,
        ] {
            env.policy = policy;
            for (fields, text) in [
                (BTreeMap::new(), "$.nested: missing key 'choice'"),
                (
                    BTreeMap::from([
                        ("choice".into(), SpaceValue::Discrete(1)),
                        ("extra".into(), SpaceValue::Discrete(0)),
                    ]),
                    "$.nested: unexpected key 'extra'",
                ),
            ] {
                let action = SpaceValue::Dict(BTreeMap::from([(
                    "nested".into(),
                    SpaceValue::Dict(fields),
                )]));
                let err = env
                    .step_single(SingleStepRequest {
                        action: Some(action.clone()),
                        timeout_ms: 0,
                    })
                    .await
                    .unwrap_err();
                assert_eq!(err.code, EnvErrorCode::InvalidAction);
                assert!(err.is_recoverable);
                assert_eq!(err.message, text);
                let err = env
                    .step_vector(EnvStepRequest {
                        actions: vec![action],
                        ..Default::default()
                    })
                    .await
                    .unwrap_err();
                assert!(
                    matches!(err, EnvRuntimeError::InvalidValue(ref message) if message == text)
                );
            }
            assert!(
                env.step_single(SingleStepRequest {
                    action: None,
                    timeout_ms: 0,
                })
                .await
                .is_ok()
            );
        }
    }

    const FILMED: &std::ffi::CStr = pyo3::ffi::c_str!(
        r#"import numpy as np, gymnasium as gym
class Filmed(gym.Env):
    """Its frame is its lane, its seed (else which episode it is on) and its step."""
    metadata = {'render_modes': ['rgb_array']}
    render_mode = 'rgb_array'
    observation_space = gym.spaces.Box(0.0, 1.0, (2,), np.float32)
    action_space = gym.spaces.Discrete(5)
    def __init__(self, lane): self.lane, self.seed, self.steps, self.resets = lane, 0, 0, 0
    def reset(self, *, seed=None, options=None):
        self.resets += 1
        self.seed, self.steps = self.resets if seed is None else seed, 0
        return np.zeros(2, np.float32), {}
    def step(self, action):
        self.steps += 1
        return np.zeros(2, np.float32), 1.0, self.steps >= 5 + self.seed % 3, False, {}
    def render(self): return np.full((2, 2, 3), (self.lane, self.seed, self.steps), np.uint8)
    def close(self): pass
lanes = [Filmed(lane) for lane in range(3)]
vector = gym.vector.SyncVectorEnv([lambda lane=lane: Filmed(lane) for lane in range(3)])
"#
    );

    struct Chunks(usize);

    #[async_trait]
    impl rlmesh::binding::model::ModelHandler for Chunks {
        async fn predict(
            &mut self,
            observation: rlmesh::binding::model::ModelObservation,
        ) -> rlmesh::Result<Vec<SpaceValue>> {
            Ok(vec![SpaceValue::Discrete(0); observation.num_envs])
        }

        async fn predict_chunked(
            &mut self,
            observation: rlmesh::binding::model::ModelObservation,
        ) -> rlmesh::Result<rlmesh::binding::model::PredictFrames> {
            let actions = vec![SpaceValue::Discrete(0); observation.num_envs];
            Ok(rlmesh::binding::model::PredictFrames {
                replay: vec![actions.clone(); self.0 - 1],
                actions,
            })
        }
    }

    /// The frames an observer got: the lane, seed (else episode) and step it was on, and what
    /// the frame shows.
    #[derive(Default)]
    struct Film {
        lanes: std::sync::Mutex<BTreeMap<u32, [i64; 3]>>,
        frames: std::sync::Mutex<Vec<([i64; 3], [u8; 3])>>,
    }

    impl Film {
        fn keep(&self, renders: &[(u32, bytes::Bytes)]) {
            for (lane, png) in renders {
                let on = self.lanes.lock().unwrap()[lane];
                let shown = image::load_from_memory(png).unwrap().to_rgb8()[(0, 0)].0;
                self.frames.lock().unwrap().push((on, shown));
            }
        }
    }

    #[async_trait]
    impl rlmesh::binding::RuntimeHooks for Film {
        async fn episode_started(
            &self,
            event: rlmesh::binding::EpisodeStartedEvent,
        ) -> Result<(), rlmesh::binding::HookError> {
            let lane = u32::try_from(event.env_index).unwrap();
            let mut lanes = self.lanes.lock().unwrap();
            let episode = lanes.get(&lane).map_or(1, |on| on[1] + 1);
            lanes.insert(lane, [lane.into(), event.seed.unwrap_or(episode), 0]);
            Ok(())
        }

        async fn observation_emitted(
            &self,
            event: rlmesh::binding::ObservationEmittedEvent,
        ) -> Result<(), rlmesh::binding::HookError> {
            self.keep(&event.renders);
            Ok(())
        }

        async fn step_completed(
            &self,
            event: rlmesh::binding::StepCompletedEvent,
        ) -> Result<(), rlmesh::binding::HookError> {
            let first = event.route.lane.unwrap_or(0);
            for (lane, _) in (first..).zip(&event.rewards) {
                self.lanes.lock().unwrap().get_mut(&lane).unwrap()[2] += 1;
            }
            self.keep(&event.renders);
            Ok(())
        }

        fn stream_needs(
            &self,
            _route: &rlmesh::binding::runtime::RuntimeEnvContext,
        ) -> rlmesh::binding::runtime::StreamNeeds {
            let mut renders = rlmesh::binding::runtime::RenderNeeds::every(1);
            renders.at_reset = true;
            let mut needs = rlmesh::binding::runtime::StreamNeeds::none();
            needs.renders = Some(renders);
            needs
        }
    }

    /// Films a run of six episodes on three lanes, or on a vector env when `seeds` is empty.
    async fn film(chunk: u32, seeds: &[i64]) -> Vec<[i64; 3]> {
        use rlmesh::binding::env::{WireEnvAdapter, WireLaneAdapter};
        use rlmesh::binding::runtime::{ChunkSchedule, RuntimeDriver, RuntimeSessionSpec};
        let served = Python::attach(|py| {
            let module = pyo3::types::PyModule::from_code(
                py,
                FILMED,
                pyo3::ffi::c_str!("test_filmed.py"),
                pyo3::ffi::c_str!("test_filmed"),
            )
            .unwrap();
            let env = if seeds.is_empty() {
                let vector = module.getattr("vector").unwrap().unbind();
                build_vector_server_env(vector, false)
            } else {
                build_lane_server_env(module.getattr("lanes").unwrap().extract().unwrap(), false)
            };
            match env.unwrap() {
                PyServerEnv::Vector(vector) => {
                    Arc::new(WireEnvAdapter::new(*vector)) as Arc<dyn rlmesh::lockstep::Served>
                }
                PyServerEnv::Lanes(lanes) => Arc::new(WireLaneAdapter::new(lanes).unwrap()),
            }
        });
        let binding = rlmesh::lockstep::bind_env("127.0.0.1:0/lanes", false)
            .await
            .unwrap();
        let address = binding.address();
        let shutdown = tokio_util::sync::CancellationToken::new();
        tokio::spawn(binding.serve(
            served,
            rlmesh::lockstep::ServeOptions::default(),
            shutdown.clone(),
        ));
        let env = rlmesh::binding::model::LockstepEnv::connect(&address, Default::default())
            .await
            .unwrap();
        let film = Arc::new(Film::default());
        let spec = RuntimeSessionSpec {
            session_id: "filmed".into(),
            env_id: "filmed".into(),
            env_component_id: "env".into(),
            model_component_id: "model".into(),
            driver_defaults: env.driver_defaults().clone(),
            env_contract: env.contract.clone(),
            num_envs: env.num_envs,
            episode_seeds: seeds.to_vec(),
            base_seed: None,
            seed_key: String::new(),
            max_episodes: Some(6),
            trial_index_base: None,
            max_episode_steps: None,
            max_episode_seconds: None,
            close_env_on_end: false,
            close_model_on_end: false,
            subset_step: env.subset_step,
            limits: Default::default(),
        };
        let model = Chunks(chunk as usize);
        let report = RuntimeDriver::new(spec, env.env, model, env.contract, film.clone())
            .with_schedule(ChunkSchedule::new(chunk, 0, 1, None).unwrap())
            .run()
            .await
            .unwrap();
        shutdown.cancel();
        assert_eq!(
            report.transport.unwrap().plays > 0,
            chunk > 1,
            "chunk {chunk}"
        );
        let mut frames = film.frames.lock().unwrap().clone();
        frames.sort_unstable();
        for (event, shown) in &frames {
            assert_eq!(*event, shown.map(i64::from), "chunk {chunk}");
        }
        let mut seen: Vec<[i64; 3]> = frames.iter().map(|(event, _)| *event).collect();
        for lane in 0..3 {
            assert!(seen.iter().any(|frame| frame[0] == lane), "lane {lane}");
        }
        seen.iter_mut().for_each(|frame| frame[0] = 0);
        seen.sort_unstable();
        seen
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_observer_gets_every_lanes_frames_of_a_python_env_in_plays_and_in_steps() {
        let seeds = [21, 22, 23, 24, 25, 26];
        for (seeds, episodes) in [(&seeds[..], seeds), (&[], [1, 1, 1, 2, 2, 2])] {
            let mut every_frame: Vec<[i64; 3]> = episodes
                .iter()
                .flat_map(|&id| (0..=5 + id % 3).map(move |step| [0, id, step]))
                .collect();
            every_frame.sort_unstable();
            for chunk in [1, 4] {
                let filmed = film(chunk, seeds).await;
                assert_eq!(filmed, every_frame, "{seeds:?}, chunk {chunk}");
            }
        }
    }
}
