use std::time::Duration;

use pyo3::exceptions::PyKeyboardInterrupt;
use pyo3::prelude::*;
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyfunction, gen_stub_pymethods};
use rlmesh::ServeOptions;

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
    /// `protection` is how a served env or model protects its drivers' requests and its
    /// answers: `"integrity"` (nobody can alter or forge them) or `"encrypted"` (nobody on the
    /// network can read observations and actions either, at about twice the cost on payloads
    /// of a megabyte and more). `None` follows `RLMESH_PAIR_PROTECTION`, else integrity when
    /// the server listens on loopback and encrypted on any other address.
    ///
    /// `suites` names the crypto suites its drivers' handshakes may run (`["classical"]`); a
    /// driver is accepted only on the best suite both sides allow. `None` follows
    /// `RLMESH_PAIR_SUITES`, else classical only. An experimental suite runs only when named.
    /// The published wheel leaves out the experimental suite `x25519-mlkem768-hfs-experimental`,
    /// so `classical` is the only suite Python can name, here and in every `suites=` and
    /// `post_quantum_integrity=` argument; the experimental suite needs a build with the Rust
    /// feature `x25519-mlkem768-experimental`.
    ///
    /// `post_quantum_integrity=True` lets it serve when every allowed suite has a post-quantum
    /// key exchange yet payloads are integrity-only, which such a key exchange does not protect
    /// (`None`: it refuses to start then, unless `RLMESH_PAIR_ALLOW_PQ_INTEGRITY=1`).
    #[new]
    #[pyo3(signature = (*, close_timeout_seconds=None, protection=None, suites=None, post_quantum_integrity=None))]
    fn new(
        close_timeout_seconds: Option<f64>,
        protection: Option<&str>,
        suites: Option<Vec<String>>,
        post_quantum_integrity: Option<bool>,
    ) -> PyResult<PyServeOptions> {
        let protection = protection
            .map(str::parse::<rlmesh::Protection>)
            .transpose()
            .map_err(|err| pyo3::exceptions::PyValueError::new_err(format!("protection: {err}")))?;
        let suites = parse_suites(suites)?;
        Ok(PyServeOptions {
            options: ServeOptions {
                close_timeout: optional_duration("close_timeout_seconds", close_timeout_seconds)?,
                protection,
                suites,
                post_quantum_integrity: post_quantum_integrity.unwrap_or(false),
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

    /// The allowed suites' names, or `None` for the default.
    #[getter]
    fn suites(&self) -> Option<Vec<&'static str>> {
        self.options
            .suites
            .as_ref()
            .map(|suites| suites.suites().iter().map(|s| s.name()).collect())
    }

    /// Whether it serves post-quantum suites with integrity-only payloads.
    #[getter]
    fn post_quantum_integrity(&self) -> bool {
        self.options.post_quantum_integrity
    }
}

/// The suites `names` lists (`None`: none given), refused with `ValueError` naming the argument
/// for an unknown name or an empty or oversized list.
pub(crate) fn parse_suites(names: Option<Vec<String>>) -> PyResult<Option<rlmesh::PairSuites>> {
    names
        .map(|names| {
            let suites = names
                .iter()
                .map(|name| rlmesh::PairSuite::parse(name))
                .collect::<Result<Vec<_>, _>>()
                .and_then(rlmesh::PairSuites::new);
            suites.map_err(|err| pyo3::exceptions::PyValueError::new_err(format!("suites: {err}")))
        })
        .transpose()
}

/// The names of the crypto suites a server in this process allows when its options name none:
/// as `RLMESH_PAIR_SUITES` names, else `["classical"]`; empty when the variable names an unknown
/// suite.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
pub fn pair_suites() -> Vec<&'static str> {
    rlmesh::pair_suites()
}

/// The newest `YYYY.MM` workflow edition this build knows: the value to paste
/// into a declaration, the same on every build of a release line. A participant
/// that declares none runs at the oldest edition this build knows instead.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
pub fn current_workflow_edition() -> &'static str {
    rlmesh::current_workflow_edition()
}

/// The identity of this build of the native core: package version, protocol
/// generation, the workflow edition it advertises, and how that edition was
/// spelled. Every field is fixed at compile time.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(module = "rlmesh._rlmesh", name = "BuildInfo", frozen)]
pub struct PyBuildInfo;

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[pymethods]
impl PyBuildInfo {
    /// The `rlmesh` package version the native core was built as.
    #[getter]
    fn version(&self) -> &'static str {
        rlmesh::build_info().version
    }

    /// The wire protocol generation this build speaks (`rlmesh-realtime-v1`).
    #[getter]
    fn protocol_generation(&self) -> &'static str {
        rlmesh::build_info().protocol_generation
    }

    /// The session wire revision this build speaks. A 0.2 pre-release's wire
    /// may break before 0.2.0 freezes it: two builds on different revisions
    /// cannot talk, and `rlmesh check-image` compares an image's with this.
    #[getter]
    fn session_wire_revision(&self) -> u32 {
        rlmesh::build_info().session_wire_revision
    }

    /// The newest `YYYY.MM` workflow edition this build knows; what
    /// `current_workflow_edition()` returns, on a release, prerelease and source
    /// build alike.
    #[getter]
    fn workflow_edition(&self) -> &'static str {
        rlmesh::build_info().workflow_edition
    }

    /// How the build was made: `release` (a release build), `package` (a
    /// published crate or a checkout without git), or `git` (a source build
    /// stamped from its commit).
    #[getter]
    fn build_source(&self) -> &'static str {
        rlmesh::build_info().build_source.as_str()
    }

    /// The short commit a source build was stamped from, or `None` when the
    /// build was not stamped from git.
    #[getter]
    fn git(&self) -> Option<&'static str> {
        rlmesh::build_info().git
    }

    fn __repr__(&self) -> String {
        rlmesh::build_info().to_string()
    }
}

/// This build's identity: the package version, the protocol generation and
/// session wire revision it speaks, and its workflow edition.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
pub fn build_info() -> PyBuildInfo {
    PyBuildInfo
}

/// Refuse a workflow edition this build does not know, naming it, the editions
/// this build knows, and the remedy; return it trimmed otherwise.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
pub fn validate_workflow_edition(edition: &str) -> PyResult<String> {
    rlmesh::binding::validate_workflow_edition(edition).map_err(crate::types::to_py_err)
}

/// The workflow edition a participant runs at: its declaration `declared`,
/// else the oldest edition this build knows; validated and trimmed.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (declared=None))]
pub fn resolve_workflow_edition(declared: Option<&str>) -> PyResult<String> {
    rlmesh::binding::resolve_workflow_edition(declared).map_err(crate::types::to_py_err)
}

/// The `driver_defaults` JSON a describe envelope carries for `env` at `edition`:
/// what a driver assumes for it when a run does not say otherwise. `None` for an
/// edition this build does not know.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
pub fn described_driver_defaults(
    edition: &str,
    env: &Bound<'_, PyAny>,
) -> PyResult<Option<String>> {
    let mode = crate::server::served_autoreset_mode(env)?;
    Ok(rlmesh::binding::described_driver_defaults(edition, mode).map(|json| json.to_string()))
}

/// Leave the signals to the program, whose robot loop makes its parts safe
/// first, instead of to a foreground serve in another thread.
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

/// The signal that came since the last call while the signals are held and
/// the program handles it not.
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
    py.detach(|| rlmesh::binding::wait_for_the_robots(limit, stops));
}

/// Note every SIGINT while the signals are held, beside the handler that gets it. The seconds since
/// the last one, if one came since the last call.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
pub fn note_interrupts() -> Option<f64> {
    rlmesh::binding::note_interrupts().map(|ago| ago.as_secs_f64())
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

/// Have the RLMesh call this thread is in raise `error` at its next poll,
/// and not the program's code that the call runs.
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

/// Have the main thread, `ident`, call `ask` as soon as it runs Python code,
/// and raise what that raises. With no `ask`, only interrupt the system call
/// it waits in.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (ident, ask=None))]
#[allow(unsafe_code)]
pub fn ask_thread(ident: u64, ask: Option<Py<PyAny>>) {
    extern "C" fn call(ask: *mut std::ffi::c_void) -> std::ffi::c_int {
        Python::attach(|py| {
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

/// Call `hook` with `{kind, participant, address, port, pid}` as each env or
/// model this process serves becomes able to answer (`None` clears it). The
/// address is redacted; `python -m rlmesh.serve` prints its serving line here.
#[cfg_attr(feature = "stub-gen", gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (hook))]
pub fn set_ready_hook(hook: Option<Py<PyAny>>) {
    let hook = hook.map(|hook| {
        std::sync::Arc::new(move |ready: &rlmesh::binding::Ready| {
            Python::attach(|py| {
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
                // The hook runs on the serve's (main) thread, where Python can raise SIGINT mid-hook: hand it to the serve's poll.
                if err.is_instance_of::<PyKeyboardInterrupt>(py) {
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
