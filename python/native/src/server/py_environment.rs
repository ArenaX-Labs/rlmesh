use async_trait::async_trait;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rlmesh::binding::Edge;
use rlmesh::binding::env::{
    EndpointPhases, Env as RLMeshEnv, VectorEnv as RLMeshVectorEnv,
    VectorResetRequest as EnvResetRequest, VectorResetResult as EnvResetResult,
    VectorStepRequest as EnvStepRequest, VectorStepResult as EnvStepResult,
};
use rlmesh::binding::env::{
    EnvRuntimeError, RenderFrame as NativeRenderFrame, RenderRequest, RenderResult,
    ResetRequest as SingleResetRequest, ResetResult as SingleResetResult,
    StepRequest as SingleStepRequest, StepResult as SingleStepResult,
};
use rlmesh_spaces::spaces::{Conformance, PolicyOutcome, SpaceSpec, ValidationPolicy, conform};
use rlmesh_spaces::{AutoresetMode, EnvContract, MetaMap, MetaValue, SpaceValue};
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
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
use crate::types::if_there;
use crate::types::payload_bytes;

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

fn env_name(env: &Bound<'_, PyAny>) -> PyResult<String> {
    let py = env.py();
    let id = env
        .getattr("spec")
        .and_then(|spec| spec.getattr("id"))
        .and_then(|id| id.extract::<String>());
    if let Some(id) = if_there(py, id)?.filter(|id| !id.is_empty()) {
        return Ok(id);
    }
    let inner = if_there(py, env.getattr("unwrapped"))?.unwrap_or_else(|| env.clone());
    let name = inner.get_type().qualname();
    let name = name.and_then(|name| name.extract::<String>());
    Ok(name.unwrap_or_else(|_| "env".to_owned()))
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
    ) -> PyResult<(SpaceValue, Conformance)> {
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
        let one_a_lane = |finals: &Bound<'py, PyAny>| -> PyResult<bool> {
            if if_there(py, finals.len())? != Some(num_envs) {
                return Ok(false);
            }
            let flat = || if_there(py, finals.getattr("ndim").and_then(|ndim| ndim.eq(1)));
            Ok(finals.is_instance_of::<PyList>() || flat()?.unwrap_or(false))
        };
        let finals = match finals {
            Some(finals) if one_a_lane(&finals)? => finals,
            _ => return Ok((info, encoded)),
        };
        let (info, finals) = (info.call_method0("copy")?, finals.call_method0("copy")?);
        for lane in 0..num_envs {
            let last = finals.get_item(lane)?;
            if !last.is_none() {
                let (last, _) = self.encode(py, &last, backend)?;
                let value = space_value_to_py_with_backend(py, &last, &self.space, backend)?;
                finals.set_item(lane, value)?;
                encoded.push(last);
            }
        }
        info.set_item("final_obs", finals)?;
        Ok((info, encoded))
    }

    fn told<T>(&self, py: Python<'_>, encoded: PyResult<T>) -> PyResult<T> {
        let encoded = encoded.map_err(|err| self.misfit(py, err))?;
        for note in self.edge.take_notes() {
            let text = format!("env {:?}: {note}", self.env);
            crate::gate::detach(py, || {
                rlmesh::binding::emit_warning(rlmesh::WarningCategory::UserWarning, text)
            })
            .map_err(crate::types::to_py_err)?;
        }
        Ok(encoded)
    }

    fn misfit(&self, py: Python<'_>, err: PyErr) -> PyErr {
        if crate::types::ends_program(py, &err) {
            return err;
        }
        let detail = crate::types::py_err_text(&err);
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

/// It returns what the env raised to end the program.
pub type ForegroundJob = Box<dyn FnOnce() -> Option<PyErr> + Send>;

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

/// The thread an env's Python calls run on.
#[derive(Clone)]
pub enum Dispatch {
    Pool,
    Facade(
        rlmesh::binding::model::CallerJobs,
        crate::model::LastPyError,
    ),
    /// The calling one, which is the lane's own: OSMesa and Vulkan contexts belong to a thread.
    /// What ends the program is kept there for the caller that asked for it.
    Pinned(Option<crate::model::LastPyError>),
    Foreground(std::sync::mpsc::Sender<ForegroundJob>),
}

const FOREGROUND_IDLE_POLL: Duration = Duration::from_millis(100);

/// Runs the queued calls on this thread until every sender is dropped, with the env.
pub fn run_foreground(
    jobs: std::sync::mpsc::Receiver<ForegroundJob>,
    mut on_idle: impl FnMut(),
    mut on_end: impl FnMut(PyErr),
) {
    loop {
        match jobs.recv_timeout(FOREGROUND_IDLE_POLL) {
            Ok(job) => {
                if let Some(err) = job() {
                    on_end(err);
                }
            }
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
    /// Of lanes only the first, which is served on this thread.
    pub fn dispatch_foreground(&mut self, jobs: std::sync::mpsc::Sender<ForegroundJob>) {
        let env = match self {
            PyServerEnv::Lanes(lanes) => &mut lanes[0].0,
            PyServerEnv::Vector(env) => &mut env.0,
        };
        env.dispatch = Dispatch::Foreground(jobs);
    }

    /// Has the lanes, whose calls run on this thread, keep in it what ends the program.
    pub fn keep_ending(&mut self, error: &crate::model::LastPyError) {
        if let PyServerEnv::Lanes(lanes) = self {
            for lane in lanes {
                if let Dispatch::Pinned(kept) = &mut lane.0.dispatch {
                    *kept = Some(error.clone());
                }
            }
        }
    }

    pub fn set_server_id(&mut self, id: u64) {
        match self {
            PyServerEnv::Lanes(lanes) => lanes.iter_mut().for_each(|lane| lane.0.server_id = id),
            PyServerEnv::Vector(env) => env.0.server_id = id,
        }
    }

    /// Whether `jobs` needs a thread: lanes have their own already.
    pub fn dispatch_background(&mut self, jobs: std::sync::mpsc::Sender<ForegroundJob>) -> bool {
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
                    let lane = lane.close().await;
                    closed = closed.and(lane);
                }
                closed
            }
            PyServerEnv::Vector(env) => env.close().await,
        }
    }
}

impl PyEnvironment {
    /// With `native_values` a framework bridge in Python converts the values.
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
                env: env_name(env_ref)?,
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

    fn uses_single_env_api(&self) -> bool {
        self.num_envs == 1 && !self.uses_vector_api
    }

    fn enforce(
        policy: ValidationPolicy,
        warned: &mut HashSet<(String, String)>,
        conformance: Conformance,
        kind: &str,
        warnings: &mut Vec<ConformanceWarning>,
    ) -> Result<(), EnvRuntimeError> {
        match policy.evaluate(conformance) {
            PolicyOutcome::Accept => Ok(()),
            PolicyOutcome::Reject(err) => Err(if kind == "action" {
                EnvRuntimeError::InvalidValue(err.to_string())
            } else {
                EnvRuntimeError::Runtime(err.to_string())
            }),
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

/// The contract an `EnvServer` publishes for the env, and whether the env uses the vector API.
/// Reads attributes and calls nothing.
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

    let spec = env_ref.getattr_opt("spec")?.filter(|spec| !spec.is_none());
    let env_id = match spec {
        Some(spec) if spec.hasattr("id")? => spec.getattr("id")?.extract::<String>().ok(),
        _ => None,
    }
    .unwrap_or_else(|| rlmesh::binding::env::UNKNOWN_ENV_ID.to_owned());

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
            env.dispatch = Dispatch::Pinned(None);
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

async fn spawn_py<T, W>(
    dispatch: Dispatch,
    server_id: u64,
    phase: &str,
    work: W,
) -> Result<T, EnvRuntimeError>
where
    T: Send + 'static,
    W: FnOnce(Python<'_>) -> PyResult<T> + Send + 'static,
{
    let stop = rlmesh::binding::env::call_stop();
    // Looked at with Python's lock: another lane may stop the server while this call waits for it.
    let work = move |py: Python<'_>| match stop.is_some_and(|stop| stop.is_cancelled()) {
        true => Ok(None),
        false => as_server_callback(server_id, || work(py)).map(Some),
    };
    let result = match dispatch {
        // In place, as the call may start a runtime: a lane's close can be an RLMesh client's.
        Dispatch::Pinned(error) => {
            let result = tokio::task::block_in_place(|| crate::gate::attach(work));
            if let (Some(error), Err(err)) = (error, &result) {
                error.keep_ending(err);
            }
            result
        }
        Dispatch::Facade(caller, error) => caller
            .run(move || {
                let result = crate::gate::attach(work);
                if let Err(err) = &result {
                    error.keep_ending(err);
                }
                result
            })
            .await
            .map_err(|err| EnvRuntimeError::Runtime(err.to_string()))?,
        Dispatch::Pool => tokio::task::spawn_blocking(move || crate::gate::attach(work))
            .await
            .map_err(|e| EnvRuntimeError::Runtime(format!("{phase} task panicked: {e}")))?,
        Dispatch::Foreground(jobs) => {
            let (reply, replied) = tokio::sync::oneshot::channel();
            jobs.send(Box::new(move || {
                let result = crate::gate::attach(work);
                let ends = crate::gate::attach(|py| {
                    let err = result.as_ref().err()?;
                    crate::types::ends_program(py, err).then(|| err.clone_ref(py))
                });
                let _ = reply.send(result);
                ends
            }))
            .map_err(|_| {
                EnvRuntimeError::Runtime(format!("{phase}: the serving thread has stopped"))
            })?;
            replied.await.map_err(|_| {
                EnvRuntimeError::Runtime(format!("{phase}: the serving thread has stopped"))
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
        runtime_env_err(message, recoverable, builtin_class(&e))
    })?;
    answered.ok_or_else(|| EnvRuntimeError::Runtime(rlmesh::lockstep::STOPPED_SERVING.into()))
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

static RESET_OPTIONS_WARNED: AtomicBool = AtomicBool::new(false);

fn reset_accepts_options(py: Python<'_>, env_ref: &Bound<'_, PyAny>) -> PyResult<bool> {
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
    Ok(if_there(py, probe())?.unwrap_or(true))
}

fn set_reset_options(
    py: Python<'_>,
    env_ref: &Bound<'_, PyAny>,
    kwargs: &Bound<'_, PyDict>,
    options: &MetaMap,
) -> PyResult<()> {
    if reset_accepts_options(py, env_ref)? {
        return kwargs.set_item("options", meta_map_to_pydict(py, options)?);
    }
    if !RESET_OPTIONS_WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            "reset options were requested but this environment's reset() takes no \
             options parameter; resetting without them",
        );
    }
    Ok(())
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
    ) -> Result<SingleResetResult, EnvRuntimeError> {
        let total_guard = self.profiler.start("server.reset.total");
        let env = crate::gate::attach(|py| self.env.clone_ref(py));
        let outgoing = Arc::clone(&self.outgoing);
        let seed = req.seed;
        let options = req.options;
        let profiler = Arc::clone(&self.profiler);
        let value_backend = self.value_backend;

        let (observation, conformance, mut info, phases) =
            spawn_py(self.dispatch.clone(), self.server_id, "reset", move |py| {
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
                let (observation, conformance) = outgoing.encode(py, &obs, value_backend)?;
                let encode = encode_guard.finish(payload_bytes(&observation));

                let info = if info.is_none() {
                    None
                } else {
                    Some(py_any_to_meta_map(&info)?)
                };

                Ok((
                    observation,
                    conformance,
                    info,
                    EndpointPhases::from_durations(Duration::ZERO, user, encode),
                ))
            })
            .await?;
        self.last_phases = phases;
        let _ = total_guard
            .finish(payload_bytes(&observation) + info.as_ref().map(|m| m.len()).unwrap_or(0));

        let mut warnings = Vec::new();
        Self::enforce(
            self.policy,
            &mut self.warned,
            conformance,
            "observation",
            &mut warnings,
        )?;
        inject_conformance_warnings(&mut info, warnings);

        Ok(SingleResetResult {
            observation: Some(observation),
            info,
        })
    }

    #[tracing::instrument(name = "rlmesh.server.step", skip_all, fields(num_envs = self.num_envs))]
    async fn step_single(
        &mut self,
        req: SingleStepRequest,
    ) -> Result<SingleStepResult, EnvRuntimeError> {
        let mut warnings = Vec::new();
        if let Some(action) = req.action.as_ref() {
            Self::enforce(
                self.policy,
                &mut self.warned,
                conform(&self.action_space, action),
                "action",
                &mut warnings,
            )?;
        }

        let total_guard = self.profiler.start("server.step.total");
        let env = crate::gate::attach(|py| self.env.clone_ref(py));
        let outgoing = Arc::clone(&self.outgoing);
        let action_space = self.action_space.clone();
        let action = req.action;
        let action_size = action.as_ref().map(payload_bytes).unwrap_or(0);
        let profiler = Arc::clone(&self.profiler);
        let value_backend = self.value_backend;

        let (observation, conformance, reward, terminated, truncated, mut info, phases) =
            spawn_py(self.dispatch.clone(), self.server_id, "step", move |py| {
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
                let (observation, conformance) = outgoing.encode(py, &obs, value_backend)?;
                let encode = encode_guard.finish(payload_bytes(&observation));

                let info = if info.is_none() {
                    None
                } else {
                    Some(py_any_to_meta_map(&info)?)
                };

                Ok((
                    observation,
                    conformance,
                    reward,
                    terminated,
                    truncated,
                    info,
                    EndpointPhases::from_durations(decode, user, encode),
                ))
            })
            .await?;
        self.last_phases = phases;
        let _ = total_guard
            .finish(payload_bytes(&observation) + info.as_ref().map(|m| m.len()).unwrap_or(0));

        Self::enforce(
            self.policy,
            &mut self.warned,
            conformance,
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
    async fn plan_single(&mut self, actions: Vec<SpaceValue>) -> Result<(), EnvRuntimeError> {
        let env = crate::gate::attach(|py| self.env.clone_ref(py));
        let action_space = self.action_space.clone();
        let value_backend = self.value_backend;
        spawn_py(self.dispatch.clone(), self.server_id, "plan", move |py| {
            let env_ref = env.bind(py);
            let plan = if env_ref.hasattr("get_wrapper_attr")? {
                match env_ref.call_method1("get_wrapper_attr", ("plan",)) {
                    Ok(plan) => Some(plan),
                    Err(err) if err.is_instance_of::<pyo3::exceptions::PyAttributeError>(py) => {
                        None
                    }
                    Err(err) => return Err(err),
                }
            } else {
                if_there(py, env_ref.getattr("plan"))?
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
        })
        .await
    }

    #[tracing::instrument(name = "rlmesh.server.render", skip_all, fields(num_envs = self.num_envs))]
    async fn render(&mut self, req: RenderRequest) -> Result<RenderResult, EnvRuntimeError> {
        let total_guard = self.profiler.start("server.render.total");
        let env = crate::gate::attach(|py| self.env.clone_ref(py));
        let profiler = Arc::clone(&self.profiler);
        let lanes = self.num_envs;
        let lane = (!self.uses_single_env_api()).then(|| req.env_index.unwrap_or(0));

        let (result, phases) =
            spawn_py(self.dispatch.clone(), self.server_id, "render", move |py| {
                let env_ref = env.bind(py);
                if env_ref.hasattr("render")? {
                    let call_guard = profiler.start("server.render.python_call");
                    let frame = env_ref.call_method0("render")?;
                    let user = call_guard.finish(0);

                    let encode_guard = profiler.start("server.render.encode_frame");
                    let frame = match lane {
                        Some(lane) => lane_frame(&frame, lane, lanes)?,
                        None => frame,
                    };
                    let encoded = encode_render_png(py, &frame)?;
                    let encoded_len = encoded.as_ref().map(|raw| raw.len()).unwrap_or(0);
                    let encode = encode_guard.finish(encoded_len);
                    return Ok((
                        encoded,
                        EndpointPhases::from_durations(Duration::ZERO, user, encode),
                    ));
                }

                Ok((None, EndpointPhases::default()))
            })
            .await?;

        self.last_phases = phases;
        let frame_bytes = result.as_ref().map(|raw| raw.len()).unwrap_or(0);
        let _ = total_guard.finish(frame_bytes);

        Ok(RenderResult {
            frame: result.map(|raw| NativeRenderFrame { frame: raw }),
        })
    }

    #[tracing::instrument(name = "rlmesh.server.close", skip_all, fields(num_envs = self.num_envs))]
    async fn close(&mut self) -> Result<(), EnvRuntimeError> {
        let total_guard = self.profiler.start("server.close.total");
        let env = crate::gate::attach(|py| self.env.clone_ref(py));
        let profiler = Arc::clone(&self.profiler);

        spawn_py(self.dispatch.clone(), self.server_id, "close", move |py| {
            let env_ref = env.bind(py);
            let call_guard = profiler.start("server.close.python_call");
            env_ref.call_method0("close")?;
            let _ = call_guard.finish(0);
            Ok(())
        })
        .await?;

        let _ = total_guard.finish(0);
        self.profiler.log_summary_once();
        Ok(())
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

        let (observations, mut info, obs_bytes, phases) =
            spawn_py(self.dispatch.clone(), self.server_id, "reset", move |py| {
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
                let obs_bytes = observations.iter().map(payload_bytes).sum::<usize>();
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
            })
            .await?;
        self.last_phases = phases;
        let _ = total_guard.finish(obs_bytes);

        let mut warnings = Vec::new();
        for observation in &observations {
            Self::enforce(
                self.policy,
                &mut self.warned,
                conform(&self.outgoing.space, observation),
                "observation",
                &mut warnings,
            )?;
        }
        inject_conformance_warnings(&mut info, warnings);

        Ok(EnvResetResult { observations, info })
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
                conform(&self.action_space, action),
                "action",
                &mut warnings,
            )?;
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
        ) = spawn_py(self.dispatch.clone(), self.server_id, "step", move |py| {
            let env_ref = env.bind(py);

            let decode_guard = profiler.start("server.step.decode_action");
            let action = if matches!(value_backend, ValueBackend::Native) {
                batched_space_values_to_py_neutral(py, &actions, &action_space)?
            } else {
                batched_space_values_to_py_with_backend(py, &actions, &action_space, value_backend)?
            };
            let action_bytes = actions.iter().map(payload_bytes).sum::<usize>();
            let decode = decode_guard.finish(action_bytes);

            let call_guard = profiler.start("server.step.python_call");
            let result = env_ref.call_method1("step", (&action,))?;
            let user = call_guard.finish(0);

            let (obs, rewards, terminated, truncated, info) =
                normalize_vector_step_result(result, num_envs)?;

            let encode_guard = profiler.start("server.step.encode_obs");
            let observations = outgoing.encode_batch(py, &obs, num_envs, value_backend)?;
            let obs_bytes = observations.iter().map(payload_bytes).sum::<usize>();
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
        })
        .await?;
        self.last_phases = phases;
        let _ = total_guard.finish(action_bytes + obs_bytes);

        for observation in observations.iter().chain(&finals) {
            Self::enforce(
                self.policy,
                &mut self.warned,
                conform(&self.outgoing.space, observation),
                "observation",
                &mut warnings,
            )?;
        }
        inject_conformance_warnings(&mut info, warnings);

        Ok(EnvStepResult {
            observations,
            rewards,
            terminated,
            truncated,
            info,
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
        self.0.reset_single(req).await
    }

    async fn step(&mut self, req: SingleStepRequest) -> Result<SingleStepResult, EnvRuntimeError> {
        self.0.step_single(req).await
    }

    async fn plan(&mut self, actions: Vec<SpaceValue>) -> Result<(), EnvRuntimeError> {
        self.0.plan_single(actions).await
    }

    async fn render(&mut self, req: RenderRequest) -> Result<RenderResult, EnvRuntimeError> {
        self.0.render(req).await
    }

    async fn close(&mut self) -> Result<(), EnvRuntimeError> {
        self.0.close().await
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
        !matches!(self.0.dispatch, Dispatch::Pinned(_))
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
        self.0.render(req).await
    }

    async fn close(&mut self) -> Result<(), EnvRuntimeError> {
        self.0.close().await
    }

    fn take_last_phases(&mut self) -> EndpointPhases {
        std::mem::take(&mut self.0.last_phases)
    }
}

#[cfg(test)]
mod tests;
