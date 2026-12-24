use std::time::Duration;

use pyo3::prelude::*;
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyfunction, gen_stub_pymethods};
use rlmesh::ServeOptions;

/// How an env or a model is served.
///
/// `protection` is `"integrity"` (nobody can alter or forge requests and answers) or
/// `"encrypted"` (nobody on the network can read them either, at about twice the cost on
/// payloads of a megabyte and more). `None` follows `RLMESH_PAIR_PROTECTION`, else integrity
/// on loopback and encrypted on any other address.
///
/// `close_timeout_seconds` bounds the close: `None` is 5 s for an env and 30 s for a model.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(
    module = "rlmesh._rlmesh",
    name = "ServeOptions",
    frozen,
    from_py_object
)]
#[derive(Clone)]
pub struct PyServeOptions {
    options: ServeOptions,
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[pymethods]
impl PyServeOptions {
    #[new]
    #[pyo3(signature = (*, close_timeout_seconds=None, protection=None))]
    fn new(
        close_timeout_seconds: Option<f64>,
        protection: Option<&str>,
    ) -> PyResult<PyServeOptions> {
        let protection = protection
            .map(str::parse::<rlmesh::Protection>)
            .transpose()
            .map_err(|err| pyo3::exceptions::PyValueError::new_err(format!("protection: {err}")))?;
        Ok(PyServeOptions {
            options: ServeOptions {
                close_timeout: optional_duration("close_timeout_seconds", close_timeout_seconds)?,
                protection,
                ..Default::default()
            },
        })
    }

    #[getter]
    fn close_timeout_seconds(&self) -> Option<f64> {
        self.options.close_timeout.map(|value| value.as_secs_f64())
    }

    /// `"integrity"`, `"encrypted"`, or `None` for the default.
    #[getter]
    fn protection(&self) -> Option<&'static str> {
        self.options.protection.map(rlmesh::Protection::name)
    }

    fn __repr__(&self) -> String {
        format!(
            "ServeOptions(close_timeout_seconds={}, protection={})",
            self.close_timeout_seconds()
                .map_or_else(|| "None".to_string(), |seconds| format!("{seconds:?}")),
            self.protection()
                .map_or_else(|| "None".to_string(), |level| format!("{level:?}")),
        )
    }
}

/// The crypto suites `names` lists, or without it those a server in this process allows
/// (`RLMESH_PAIR_SUITES`, else `["classical"]`; empty when the variable names an unknown one).
/// Raises `ValueError` for an unknown name or an empty or oversized list.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (names=None))]
pub fn pair_suites(names: Option<Vec<String>>) -> PyResult<Vec<&'static str>> {
    let Some(names) = names else {
        return Ok(rlmesh::pair_suites());
    };
    names
        .iter()
        .map(|name| rlmesh::PairSuite::parse(name))
        .collect::<Result<Vec<_>, _>>()
        .and_then(rlmesh::PairSuites::new)
        .map(|suites| suites.suites().iter().map(|suite| suite.name()).collect())
        .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))
}

/// The newest `YYYY.MM` workflow edition this build knows, to paste into a declaration. A
/// participant that declares none runs at the oldest one instead.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
pub fn current_workflow_edition() -> &'static str {
    rlmesh::current_workflow_edition()
}

/// This build of the native core.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(module = "rlmesh._rlmesh", name = "BuildInfo", frozen)]
pub struct PyBuildInfo;

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[pymethods]
impl PyBuildInfo {
    /// The package version.
    #[getter]
    fn version(&self) -> &'static str {
        rlmesh::build_info().version
    }

    /// The wire protocol generation (`rlmesh-realtime-v1`).
    #[getter]
    fn protocol_generation(&self) -> &'static str {
        rlmesh::build_info().protocol_generation
    }

    /// The session wire revision: two builds with different ones cannot talk. It may change
    /// until 0.2.0.
    #[getter]
    fn session_wire_revision(&self) -> u32 {
        rlmesh::build_info().session_wire_revision
    }

    /// The newest `YYYY.MM` workflow edition this build knows.
    #[getter]
    fn workflow_edition(&self) -> &'static str {
        rlmesh::build_info().workflow_edition
    }

    /// `release`, `package` (a published crate or a checkout without git) or `git` (a source
    /// build).
    #[getter]
    fn build_source(&self) -> &'static str {
        rlmesh::build_info().build_source.as_str()
    }

    /// The short commit of a source build.
    #[getter]
    fn git(&self) -> Option<&'static str> {
        rlmesh::build_info().git
    }

    fn __repr__(&self) -> String {
        rlmesh::build_info().to_string()
    }
}

/// This build's versions.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
pub fn build_info() -> PyBuildInfo {
    PyBuildInfo
}

/// The edition, trimmed; raises for one this build does not know.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
pub fn validate_workflow_edition(edition: &str) -> PyResult<String> {
    rlmesh::binding::validate_workflow_edition(edition).map_err(crate::types::to_py_err)
}

/// The edition ``declared``, else the oldest one this build knows.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (declared=None))]
pub fn resolve_workflow_edition(declared: Option<&str>) -> PyResult<String> {
    rlmesh::binding::resolve_workflow_edition(declared).map_err(crate::types::to_py_err)
}

/// What a driver assumes for ``env`` at ``edition`` when a run does not say, as JSON. `None`
/// for an edition this build does not know.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
pub fn described_driver_defaults(
    edition: &str,
    env: &Bound<'_, PyAny>,
) -> PyResult<Option<String>> {
    let mode = crate::server::served_autoreset_mode(env)?;
    Ok(rlmesh::binding::described_driver_defaults(edition, mode).map(|json| json.to_string()))
}

/// Leave the signals to the program, whose robot loop makes its parts safe first, not to a
/// foreground serve in another thread.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (held))]
pub fn hold_signals(held: bool) {
    rlmesh::binding::hold_signals(held);
}

/// Stop the foreground serves as `signal` (`sigint`, `sigterm`) would have.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (signal))]
pub fn stop_serves(signal: &str) {
    rlmesh::binding::stop_serves(signal);
}

/// The signal that came since the last call while held, if the program does not handle it.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
pub fn taken_signal() -> Option<i32> {
    rlmesh::binding::taken_signal()
}

/// Hold SIGINT, SIGTERM or SIGHUP from any handler, while the signals are held.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (signum))]
pub fn take_signal(signum: i32) {
    rlmesh::binding::take_signal(signum);
}

/// Have the next signal that is held end the process by its default action.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
pub fn end_at_next_signal() {
    rlmesh::binding::end_at_next_signal();
}

/// Wait until every run on a robot that a signal stopped has given it back, `limit_s` at most.
/// Stop first every such run that began before a time `stops` seconds ago.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (limit_s, stops=None))]
pub fn wait_for_the_robots(py: Python<'_>, limit_s: f64, stops: Option<f64>) {
    let limit = std::time::Duration::from_secs_f64(limit_s);
    let stops = stops.map(std::time::Duration::from_secs_f64);
    crate::gate::detach(py, || rlmesh::binding::wait_for_the_robots(limit, stops));
}

/// Note every SIGINT while the signals are held, beside the handler that gets it. The seconds since
/// the last one, if one came since the last call.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
pub fn note_interrupts() -> Option<f64> {
    rlmesh::binding::note_interrupts().map(|ago| ago.as_secs_f64())
}

/// Call `set`, which sets a Python handler for SIGINT, and keep the native ones that lie over
/// Python's: `signal.signal` takes them off.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
pub fn keep_the_native(set: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    rlmesh::binding::keep_the_native(|| set.call0().map(Bound::unbind))
}

/// Give `signum` its default action, whatever handles it. Python still runs its handler for one
/// that came before.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (signum))]
pub fn default_signal(signum: i32) {
    rlmesh::binding::default_signal(signum);
}

/// End the process by the default action of `signum`.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (signum))]
pub fn end_by_signal(signum: i32) {
    rlmesh::binding::end_by_signal(signum);
}

/// Have the RLMesh call this thread is in raise `error` at its next poll, not the program's
/// code that the call runs.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (error))]
pub fn raise_at_poll(error: Bound<'_, PyAny>) {
    crate::client::defer_interrupt(PyErr::from_value(error));
}

/// Whether what `raise_at_poll` was given still waits.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
pub fn waits_for_poll() -> bool {
    crate::client::interrupt_waits()
}

/// Have the main thread, `ident`, call `ask` when it next runs Python code, and raise what
/// that raises. With no `ask`, only interrupt the system call it waits in.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (ident, ask=None))]
#[allow(unsafe_code)]
pub fn ask_thread(ident: u64, ask: Option<Py<PyAny>>) {
    extern "C" fn call(ask: *mut std::ffi::c_void) -> std::ffi::c_int {
        crate::gate::attach(|py| {
            // SAFETY: the reference `ask_thread` gave away, taken back once.
            let ask = unsafe { Bound::<PyAny>::from_owned_ptr(py, ask.cast()) };
            match ask.call0() {
                Ok(_) => 0,
                Err(err) => {
                    err.restore(py);
                    -1
                }
            }
        })
    }
    if let Some(ask) = ask {
        // SAFETY: `call` takes the reference back; a full queue takes nothing, and leaks it.
        unsafe { pyo3::ffi::Py_AddPendingCall(Some(call), ask.into_ptr().cast()) };
    }
    rlmesh::binding::wake_thread(ident);
    // The system gives a signal that comes together with this one to another thread. Python notes
    // it there, and the main thread, which may wait again by then, hears of it when next woken.
    rlmesh::binding::wake_thread_later(ident);
}

/// Closes what Python drops. It also does that while it raises an error, which `close` would clear.
/// What `close` returns ends the program: the main thread raises it when it next runs Python code,
/// and another thread's goes no further.
#[allow(unsafe_code)]
pub(crate) fn close_dropped(py: Python<'_>, close: impl FnOnce() -> Option<PyErr>) {
    extern "C" fn raise(err: *mut std::ffi::c_void) -> std::ffi::c_int {
        crate::gate::attach(|py| {
            // SAFETY: the reference given away below, taken back once.
            let err = unsafe { Bound::<PyAny>::from_owned_ptr(py, err.cast()) };
            PyErr::from_value(err).restore(py);
        });
        -1
    }
    let raised = PyErr::take(py);
    let in_main = || -> PyResult<bool> {
        let threading = py.import("threading")?;
        let this = threading.call_method0("current_thread")?;
        Ok(this.is(&threading.call_method0("main_thread")?))
    };
    if let Some(err) = close()
        && in_main().unwrap_or(false)
    {
        // SAFETY: as in `ask_thread`.
        unsafe { pyo3::ffi::Py_AddPendingCall(Some(raise), err.into_value(py).into_ptr().cast()) };
    }
    if let Some(raised) = raised {
        raised.restore(py);
    }
}

/// Call `hook` with `{kind, participant, address, port, pid}` as each env or model of this
/// process becomes able to answer. The address holds no key. `None` clears it.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (hook))]
pub fn set_ready_hook(hook: Option<Py<PyAny>>) {
    let hook = hook.map(|hook| {
        std::sync::Arc::new(move |ready: &rlmesh::binding::Ready| {
            crate::gate::attach(|py| {
                let call = || -> PyResult<()> {
                    let info = pyo3::types::PyDict::new(py);
                    info.set_item("kind", ready.kind)?;
                    info.set_item("participant", &ready.participant)?;
                    info.set_item("address", &ready.address)?;
                    info.set_item("port", ready.port)?;
                    info.set_item("pid", ready.pid)?;
                    hook.call1(py, (info,))?;
                    Ok(())
                };
                let Err(err) = call() else { return };
                // The hook is on the serve's main thread, where Python raises a SIGINT: the poll takes it.
                if crate::types::ends_program(py, &err) {
                    crate::client::defer_interrupt(err);
                } else {
                    err.write_unraisable(py, None);
                }
            });
        }) as std::sync::Arc<dyn Fn(&rlmesh::binding::Ready) + Send + Sync>
    });
    rlmesh::binding::set_ready_hook(hook);
}

impl PyServeOptions {
    pub(crate) fn into_rust(self) -> ServeOptions {
        self.options
    }
}

fn optional_duration(name: &str, value: Option<f64>) -> PyResult<Option<Duration>> {
    value.map(|value| duration(name, value)).transpose()
}

fn duration(name: &str, value: f64) -> PyResult<Duration> {
    if value <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{name} must be positive"
        )));
    }
    Duration::try_from_secs_f64(value).map_err(|_| {
        pyo3::exceptions::PyValueError::new_err(format!("{name} must be a positive finite float"))
    })
}
