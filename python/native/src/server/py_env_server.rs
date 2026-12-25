use std::sync::Arc;

use rlmesh::binding::lock::Mutex;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use pyo3::prelude::*;
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use rlmesh::ServeOptions;
use rlmesh::binding::env::{WireEnvAdapter, WireLaneAdapter};
use rlmesh::binding::lifecycle::{ShutdownTrigger, await_close_with_timeout};
use rlmesh::lockstep::EnvBinding;
use rlmesh_spaces::EnvContract;

use super::py_environment::{
    PyServerEnv, build_lane_server_env, build_vector_server_env, run_foreground,
};
use crate::lifecycle::PyServeOptions;
use crate::spaces::PyEnvContract;
use crate::types::to_py_err;

type ServeResult = Result<(), String>;

const DEFAULT_SHUTDOWN_GRACE: Duration = Duration::from_secs(5);

struct ServerResources {
    env: PyServerEnv,
    runtime: tokio::runtime::Runtime,
    binding: EnvBinding,
    options: ServeOptions,
    workflow_edition: String,
    close_env_on_shutdown: bool,
    announce: Option<rlmesh::binding::Announce>,
}

enum ServerState {
    Ready(Box<ServerResources>),
    StartingBackground,
    RunningForeground,
    RunningBackground(JoinHandle<ServeResult>),
    /// Its env is not closed yet.
    Stopping,
    Stopped,
}

/// Serves one env, a list of them as the lanes of one endpoint, or a vector env.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(module = "rlmesh._rlmesh")]
pub struct PyEnvServer {
    id: u64,
    made_in: u32,
    state: Mutex<ServerState>,
    address: String,
    env_contract: EnvContract,
    shutdown: ShutdownTrigger,
}

static NEXT_SERVER_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyEnvServer {
    /// ``env`` is a ``gymnasium.Env``, a list of them to serve as lanes, or with ``vector`` a
    /// ``gymnasium.vector.VectorEnv``.
    #[new]
    #[pyo3(signature = (env, address=None, *, vector=false, options=None, native_values=false, close_env_on_shutdown=true, announce=true, workflow_edition=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        env: Py<PyAny>,
        address: Option<&str>,
        vector: bool,
        options: Option<PyServeOptions>,
        native_values: bool,
        close_env_on_shutdown: bool,
        announce: bool,
        workflow_edition: Option<String>,
    ) -> PyResult<Self> {
        let mut py_env = if vector {
            build_vector_server_env(env, native_values)?
        } else {
            let lanes = match env.bind(py).cast::<pyo3::types::PyList>() {
                Ok(list) => list.iter().map(|lane| lane.unbind()).collect(),
                Err(_) => vec![env],
            };
            build_lane_server_env(lanes, native_values)?
        };
        crate::telemetry::init_tracing("env_server");
        let options = options.map(PyServeOptions::into_rust).unwrap_or_default();
        let workflow_edition =
            rlmesh::binding::resolve_workflow_edition(workflow_edition.as_deref())
                .map_err(to_py_err)?;
        let shutdown = ShutdownTrigger::new();
        let id = NEXT_SERVER_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        py_env.set_server_id(id);

        let mut env_contract = py_env.env_contract().clone();
        env_contract.num_envs = u32::try_from(py_env.num_envs()).unwrap_or(u32::MAX);

        let runtime = tokio::runtime::Runtime::new().map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!(
                "failed to create tokio runtime: {}",
                e
            ))
        })?;

        let address = rlmesh::ext::ConnectAddress::env(address.unwrap_or(":0/env"))
            .map_err(to_py_err)?
            .as_str();
        let address = address.as_str();
        rlmesh::lockstep::check(env_contract.clone())
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;
        // Without Python's lock: its host may be a Python thread of this process, still starting.
        let binding = crate::gate::detach(py, || {
            runtime.block_on(rlmesh::lockstep::pair::bind_env_with(address, &options))
        })
        .map_err(|e| match e {
            rlmesh::lockstep::GymError::Config(why) => {
                PyErr::new::<pyo3::exceptions::PyValueError, _>(why)
            }
            other => PyErr::new::<pyo3::exceptions::PyConnectionError, _>(other.to_string()),
        })?;
        Ok(Self {
            made_in: std::process::id(),
            id,
            address: binding.address(),
            env_contract,
            state: Mutex::new(ServerState::Ready(Box::new(ServerResources {
                env: py_env,
                runtime,
                binding,
                options,
                workflow_edition,
                close_env_on_shutdown,
                announce: announce.then(|| rlmesh::binding::Announce::from_env(address)),
            }))),
            shutdown,
        })
    }

    /// The address it serves at.
    fn address(&self) -> String {
        self.address.clone()
    }

    /// The contract it serves.
    #[getter]
    fn env_contract(&self) -> PyEnvContract {
        (&self.env_contract).into()
    }

    /// Serve until stopped. Every call of the env runs on this thread, where a simulator made on
    /// the main thread needs it. Python's lock is free in between, for other threads.
    fn serve(&self, py: Python<'_>) -> PyResult<()> {
        self.refuse_inherited()?;
        let resources = take_resources(&self.state, "serve", ServerState::RunningForeground)?;
        let address = self.address.clone();
        let (id, shutdown) = (self.id, self.shutdown.clone());

        let result = crate::gate::detach(py, move || {
            run_server(id, resources, address, shutdown, true)
        });

        let mut state = self.state.lock().expect("server state mutex poisoned");
        *state = ServerState::Stopped;
        drop(state);

        // What the poll or the env raised while the server drained.
        let raised = crate::client::check_signals().err();
        raise_first(py, raised, result.map_err(serve_failed))
    }

    /// Serve on a background thread.
    fn start(&self, py: Python<'_>) -> PyResult<()> {
        self.refuse_inherited()?;
        let resources = take_resources(&self.state, "start", ServerState::StartingBackground)?;
        let address = self.address.clone();
        let (id, shutdown) = (self.id, self.shutdown.clone());

        let handle = std::thread::Builder::new()
            .name("rlmesh-env-server".to_string())
            .spawn(move || run_server(id, resources, address, shutdown, false))
            .map_err(|e| {
                PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!(
                    "failed to spawn server thread: {}",
                    e
                ))
            })?;

        let action = {
            let mut state = self.state.lock().expect("server state mutex poisoned");
            match std::mem::replace(&mut *state, ServerState::Stopped) {
                ServerState::StartingBackground => {
                    *state = ServerState::RunningBackground(handle);
                    None
                }
                ServerState::Stopping => Some(handle),
                previous => {
                    *state = previous;
                    None
                }
            }
        };

        if let Some(handle) = action {
            return self.finish(crate::gate::detach(py, || join_background_server(handle)));
        }

        Ok(())
    }

    /// Wait for a background server to stop; ``False`` when ``timeout`` passed first.
    #[pyo3(signature = (timeout=None))]
    fn wait(&self, py: Python<'_>, timeout: Option<f64>) -> PyResult<bool> {
        let timeout = parse_wait_timeout(timeout)?;
        self.refuse_inherited()?;
        if super::py_environment::in_server_callback(self.id) {
            match *self.state.lock().expect("server state mutex poisoned") {
                ServerState::Stopping => return Ok(true),
                ServerState::RunningBackground(_) => return Ok(false),
                _ => {}
            }
        }
        crate::gate::detach(py, || wait_background_server(&self.state, timeout))
    }

    /// Stop the server.
    fn shutdown(&self, py: Python<'_>) -> PyResult<()> {
        if self.inherited() {
            return Ok(());
        }
        self.shutdown.trigger("local shutdown");
        if crate::gate::is_closed() {
            return Ok(());
        }
        // Within a callback of the env, waiting for the server would wait for this callback.
        if super::py_environment::in_server_callback(self.id) {
            let mut state = self.state.lock().expect("server state mutex poisoned");
            if matches!(*state, ServerState::RunningForeground) {
                *state = ServerState::Stopping;
            }
            return Ok(());
        }

        enum ShutdownAction {
            None,
            Cleanup(Box<ServerResources>),
            Join(JoinHandle<ServeResult>),
        }

        let action = {
            let mut state = self.state.lock().expect("server state mutex poisoned");
            match std::mem::replace(&mut *state, ServerState::Stopping) {
                ServerState::Ready(resources) => ShutdownAction::Cleanup(resources),
                ServerState::RunningBackground(handle) => ShutdownAction::Join(handle),
                ServerState::StartingBackground
                | ServerState::RunningForeground
                | ServerState::Stopping => ShutdownAction::None,
                ServerState::Stopped => {
                    *state = ServerState::Stopped;
                    ShutdownAction::None
                }
            }
        };

        match action {
            ShutdownAction::None => Ok(()),
            ShutdownAction::Cleanup(resources) => self.finish(crate::gate::detach(py, || {
                cleanup_ready_resources(*resources)
            })),
            ShutdownAction::Join(handle) => {
                self.finish(crate::gate::detach(py, || join_background_server(handle)))
            }
        }
    }
}

#[cfg(unix)]
use rlmesh::binding::interrupted;

#[cfg(not(unix))]
async fn interrupted() {
    let _ = tokio::signal::ctrl_c().await;
}

/// Ends the serve at a Ctrl-C, whoever handles it, until the result is dropped.
#[must_use]
pub(crate) fn spawn_signal_shutdown(shutdown: ShutdownTrigger) -> tokio_util::sync::DropGuard {
    let over = tokio_util::sync::CancellationToken::new();
    let serve = over.clone();
    // From before the serve can be reached.
    let interrupted = interrupted();
    tokio::spawn(async move {
        tokio::select! {
            () = interrupted => {
                tracing::info!(pid = std::process::id(), "shutdown requested via SIGINT");
                shutdown.trigger("sigint");
            }
            () = serve.cancelled() => {}
        }
    });
    over.drop_guard()
}

impl PyEnvServer {
    /// Every [`Self::wait`] ends here.
    fn finish(&self, result: PyResult<()>) -> PyResult<()> {
        *self.state.lock().expect("server state mutex poisoned") = ServerState::Stopped;
        result
    }

    /// A forked child has none of the threads that serve and close it: it must not wait for them.
    fn inherited(&self) -> bool {
        self.made_in != std::process::id()
    }

    fn refuse_inherited(&self) -> PyResult<()> {
        if self.inherited() {
            return Err(crate::types::inherited("EnvServer"));
        }
        crate::gate::check_open("EnvServer")
    }
}

impl Drop for PyEnvServer {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        if self.inherited() || crate::gate::is_closed() {
            if let Ok(mut state) = self.state.try_lock() {
                std::mem::forget(std::mem::replace(&mut *state, ServerState::Stopped));
            }
            return;
        }
        self.shutdown.trigger("drop");

        // Attaching to a finalized interpreter is unsound.
        if unsafe { pyo3::ffi::Py_IsInitialized() } == 0 {
            return;
        }

        if let Ok(mut state) = self.state.lock() {
            let previous = std::mem::replace(&mut *state, ServerState::Stopped);
            drop(state);

            if let ServerState::Ready(resources) = previous {
                crate::gate::attach(|py| {
                    crate::lifecycle::close_dropped(py, || {
                        let closed =
                            crate::gate::detach(py, || cleanup_ready_resources(*resources));
                        closed
                            .err()
                            .filter(|err| crate::types::ends_program(py, err))
                    });
                });
            }
        }
    }
}

fn py_runtime_err(message: impl Into<String>) -> PyErr {
    PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(message.into())
}

fn py_value_err(message: impl Into<String>) -> PyErr {
    PyErr::new::<pyo3::exceptions::PyValueError, _>(message.into())
}

fn parse_wait_timeout(timeout: Option<f64>) -> PyResult<Option<Duration>> {
    timeout
        .map(|value| {
            Duration::try_from_secs_f64(value)
                .map_err(|_| py_value_err("timeout must be a non-negative finite float or None"))
        })
        .transpose()
}

fn wait_background_server(state: &Mutex<ServerState>, timeout: Option<Duration>) -> PyResult<bool> {
    let start = Instant::now();

    loop {
        let handle = {
            let mut guard = state.lock().expect("server state mutex poisoned");
            match &*guard {
                ServerState::RunningBackground(handle) if handle.is_finished() => {
                    match std::mem::replace(&mut *guard, ServerState::Stopped) {
                        ServerState::RunningBackground(handle) => Some(handle),
                        _ => unreachable!("server state changed while locked"),
                    }
                }
                ServerState::RunningBackground(_)
                | ServerState::StartingBackground
                | ServerState::Stopping => None,
                ServerState::Stopped => return Ok(true),
                ServerState::Ready(_) => {
                    return Err(py_runtime_err("wait() called before start()"));
                }
                ServerState::RunningForeground => {
                    return Err(py_runtime_err(
                        "wait() called while serve() is already running in the foreground",
                    ));
                }
            }
        };

        if let Some(handle) = handle {
            join_background_server(handle)?;
            return Ok(true);
        }

        let nap = match timeout {
            Some(timeout) => {
                let elapsed = start.elapsed();
                if elapsed >= timeout {
                    return Ok(false);
                }
                (timeout - elapsed).min(Duration::from_millis(10))
            }
            None => Duration::from_millis(10),
        };
        std::thread::sleep(nap);
        // No bytecode runs while Python's lock is released, so Ctrl-C would be lost.
        crate::client::check_signals()?;
    }
}

fn take_resources(
    state: &Mutex<ServerState>,
    action: &str,
    next_state: ServerState,
) -> PyResult<ServerResources> {
    let mut guard = state.lock().expect("server state mutex poisoned");
    let previous = std::mem::replace(&mut *guard, next_state);

    match previous {
        ServerState::Ready(resources) => Ok(*resources),
        ServerState::StartingBackground => {
            *guard = ServerState::StartingBackground;
            Err(py_runtime_err(format!(
                "{action}() called while server is starting in the background"
            )))
        }
        ServerState::RunningForeground => {
            *guard = ServerState::RunningForeground;
            Err(py_runtime_err(format!(
                "{action}() called while server is already running"
            )))
        }
        ServerState::RunningBackground(handle) => {
            *guard = ServerState::RunningBackground(handle);
            Err(py_runtime_err(format!(
                "{action}() called while server is already running in the background"
            )))
        }
        previous @ (ServerState::Stopping | ServerState::Stopped) => {
            *guard = previous;
            Err(py_runtime_err(format!(
                "{action}() called after the server has been stopped"
            )))
        }
    }
}

/// It counts as a thread of the server: one that waited for the server would wait for itself.
fn run_server(
    id: u64,
    resources: ServerResources,
    address: String,
    shutdown: ShutdownTrigger,
    foreground: bool,
) -> ServeResult {
    super::py_environment::as_server_callback(id, || {
        run_marked(id, resources, address, shutdown, foreground)
    })
}

fn run_marked(
    id: u64,
    resources: ServerResources,
    address: String,
    shutdown: ShutdownTrigger,
    foreground: bool,
) -> ServeResult {
    let ServerResources {
        mut env,
        runtime,
        binding,
        options,
        workflow_edition,
        close_env_on_shutdown,
        announce,
    } = resources;

    let jobs = foreground.then(|| {
        let (tx, rx) = std::sync::mpsc::channel();
        env.dispatch_foreground(tx);
        rx
    });
    if !foreground {
        let (tx, rx) = std::sync::mpsc::channel();
        if env.dispatch_background(tx) {
            std::thread::Builder::new()
                .name("rlmesh-vector-env".to_string())
                .spawn(move || run_foreground(rx, || {}, drop))
                .map_err(|e| format!("failed to spawn the vector env thread: {e}"))?;
        }
    }
    let sigterm = foreground.then(|| rlmesh::binding::foreground_sigterm_scope(shutdown.clone()));
    let signal_shutdown = shutdown.clone();

    let serve = move || {
        runtime.block_on(async move {
            tracing::info!(
                "EnvService serving on {}",
                rlmesh_session::address::redact(&address)
            );
            let _interrupts = foreground.then(|| spawn_signal_shutdown(shutdown.clone()));
            match env {
                PyServerEnv::Lanes(lanes) => {
                    let lanes = WireLaneAdapter::new(lanes).map_err(|err| err.to_string())?;
                    run_env_server(
                        lanes,
                        binding,
                        options,
                        workflow_edition,
                        shutdown,
                        close_env_on_shutdown,
                        announce,
                    )
                    .await
                }
                PyServerEnv::Vector(env) => {
                    run_env_server(
                        WireEnvAdapter::new(*env).map_err(|err| err.to_string())?,
                        binding,
                        options,
                        workflow_edition,
                        shutdown,
                        close_env_on_shutdown,
                        announce,
                    )
                    .await
                }
            }
        })
    };

    let Some(jobs) = jobs else {
        return serve();
    };
    let server = std::thread::Builder::new()
        .name("rlmesh-env-server".to_string())
        .spawn(move || super::py_environment::as_server_callback(id, serve))
        .map_err(|e| format!("failed to spawn server thread: {e}"))?;
    let end = |err| {
        crate::client::defer_interrupt(err);
        signal_shutdown.trigger("sigint");
    };
    run_foreground(
        jobs,
        || crate::client::check_signals().unwrap_or_else(end),
        end,
    );
    let result = server
        .join()
        .unwrap_or_else(|_| Err("server thread panicked".to_string()));
    drop(sigterm);
    result
}

async fn run_env_server<E>(
    env: E,
    binding: EnvBinding,
    options: ServeOptions,
    workflow_edition: String,
    shutdown: ShutdownTrigger,
    close_env_on_shutdown: bool,
    announce: Option<rlmesh::binding::Announce>,
) -> ServeResult
where
    E: rlmesh::lockstep::Served,
{
    let grace = options.close_timeout.unwrap_or(DEFAULT_SHUTDOWN_GRACE);
    let env = Arc::new(env);
    let serve_result = binding
        .serve(
            Arc::clone(&env) as _,
            rlmesh::lockstep::ServeOptions {
                workflow_edition: Some(workflow_edition),
                driver_defaults: None,
                announce,
                stop_timeout: Some(grace),
            },
            shutdown.token(),
        )
        .await
        .map_err(|err| err.to_string());
    // One budget from the shutdown on: the serve's stop spent part of it.
    let close_timeout = Some(shutdown.left_of(grace));
    let close_result = if close_env_on_shutdown {
        close_env(env, close_timeout).await
    } else {
        Ok(())
    };
    match (serve_result, close_result) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(err), Ok(())) | (Ok(()), Err(err)) => Err(err),
        (Err(serve_err), Err(close_err)) => Err(format!(
            "environment server failed: {serve_err}; close hook failed: {close_err}"
        )),
    }
}

async fn close_env<E>(env: Arc<E>, close_timeout: Option<std::time::Duration>) -> Result<(), String>
where
    E: rlmesh::lockstep::Served,
{
    let close = async { rlmesh::lockstep::Served::close(env.as_ref()).await };
    await_close_with_timeout(close, close_timeout)
        .await
        .map_err(|timeout| format!("close timed out after {}ms", timeout.as_millis()))?
        .map_err(|err| err.message)
}

/// `raised` if there is one, caused by what failed, else `result`.
fn raise_first(py: Python<'_>, raised: Option<PyErr>, result: PyResult<()>) -> PyResult<()> {
    let Some(raised) = raised else {
        return result;
    };
    if let Err(failed) = result
        && raised.cause(py).is_none()
    {
        raised.set_cause(py, Some(failed));
    }
    Err(raised)
}

fn cleanup_ready_resources(resources: ServerResources) -> PyResult<()> {
    let ServerResources {
        mut env,
        runtime,
        binding,
        options,
        close_env_on_shutdown,
        ..
    } = resources;

    runtime.block_on(binding.close());
    // Taken here, as the env's `close` would raise it and leave the env open.
    let raised = crate::client::check_signals().err();
    if !close_env_on_shutdown {
        return raised.map_or(Ok(()), Err);
    }
    let close_timeout = Some(options.close_timeout.unwrap_or(DEFAULT_SHUTDOWN_GRACE));
    let ends = crate::model::LastPyError::default();
    env.keep_ending(&ends);
    let closed = runtime.block_on(async move {
        await_close_with_timeout(env.close(), close_timeout)
            .await
            .map_err(|timeout| format!("close timed out after {}ms", timeout.as_millis()))?
            .map_err(|err| match err {
                rlmesh::binding::env::EnvRuntimeError::Runtime(message)
                | rlmesh::binding::env::EnvRuntimeError::Recoverable(message)
                | rlmesh::binding::env::EnvRuntimeError::InvalidValue(message)
                | rlmesh::binding::env::EnvRuntimeError::InvalidSpace(message) => message,
                other => other.to_string(),
            })
    });
    let raised = raised.or_else(|| ends.take_ending());
    crate::gate::attach(|py| raise_first(py, raised, closed.map_err(serve_failed)))
}

fn join_background_server(handle: JoinHandle<ServeResult>) -> PyResult<()> {
    match handle.join() {
        Ok(Ok(())) => Ok(()),
        Ok(Err(err)) => Err(serve_failed(err)),
        Err(_) => Err(serve_failed(
            "the background server thread panicked".to_string(),
        )),
    }
}

fn serve_failed(message: String) -> PyErr {
    crate::types::RLMeshException::new_err(format!("serve failed: {message}"))
}
