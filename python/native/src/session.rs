//! PyO3 bindings for real-time sessions: an embedded session host, a robot, a
//! bound controller and an MCAP recorder. Every rule stays in the Rust crates.
//!
//! The GIL is released around every blocking wait and every network call. Edge
//! ticks and transport callbacks never take it: the run loop attaches only to
//! call `predict` (and, between starts, to check for signals).

use std::time::Duration;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rlmesh_session::address::Address;
use rlmesh_session::sdk::{self, EmbeddedHost};
use rlmesh_session::wire::PriorityClass;

use crate::client::{check_signals, signal_poll};
use address::{env_address, is_v2_address, parse_address, run_session};
use controller::PyController;
use errors::{BindingRefused, SessionLost, SessionRefused, StartSkipped, address_err, session_err};
use host::PyHost;
use observation::PyObservation;
use rate::PyRate;
use recorder::{PyRecorder, PySamples};
use robot::{PyDue, PyRobot};

mod address;
mod array;
mod controller;
mod errors;
mod host;
mod observation;
mod rate;
mod recorder;
mod robot;
mod stats;
mod values;

pub(crate) use array::sample_from_py;
pub(crate) use errors::SessionException;
pub(crate) use values::{part_dict, value_to_py};

/// Registers the exception types.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("SessionException", py.get_type::<SessionException>())?;
    m.add("SessionRefused", py.get_type::<SessionRefused>())?;
    m.add("BindingRefused", py.get_type::<BindingRefused>())?;
    m.add("StartSkipped", py.get_type::<StartSkipped>())?;
    m.add("SessionLost", py.get_type::<SessionLost>())?;
    m.add_class::<PyHost>()?;
    m.add_class::<PyRobot>()?;
    m.add_class::<PyDue>()?;
    m.add_class::<PyController>()?;
    m.add_class::<PyObservation>()?;
    m.add_class::<PyRate>()?;
    m.add_class::<PyRecorder>()?;
    m.add_class::<PySamples>()?;
    m.add_function(wrap_pyfunction!(parse_address, m)?)?;
    m.add_function(wrap_pyfunction!(is_v2_address, m)?)?;
    m.add_function(wrap_pyfunction!(env_address, m)?)?;
    m.add_function(wrap_pyfunction!(run_session, m)?)?;
    crate::lockstep::register(m)?;
    Ok(())
}

/// The runtime every session object of this process runs on. Its first use
/// also installs the log subscriber, so a session's warnings (a robot the
/// host dropped, a name another process took over) reach stderr.
pub(crate) fn runtime() -> &'static tokio::runtime::Runtime {
    static RUNTIME: std::sync::OnceLock<tokio::runtime::Runtime> = std::sync::OnceLock::new();
    RUNTIME.get_or_init(|| {
        crate::telemetry::init_tracing("session");
        tokio::runtime::Builder::new_multi_thread()
            .thread_name("rlmesh-session")
            .enable_all()
            .build()
            .expect("failed to build the rlmesh session runtime")
    })
}

/// Runs `work` on the session runtime with the GIL released, polling
/// Python signals so Ctrl-C interrupts a wait.
pub(crate) fn block_on<T>(
    py: Python<'_>,
    work: impl Future<Output = PyResult<T>> + Send,
) -> PyResult<T>
where
    T: Send,
{
    py.detach(|| {
        runtime().block_on(async move {
            let mut work = std::pin::pin!(work);
            let mut poll = signal_poll();
            loop {
                tokio::select! {
                    result = &mut work => return result,
                    _ = poll.tick() => check_signals()?,
                }
            }
        })
    })
}

fn place(
    py: Python<'_>,
    text: &str,
    lease_grace: Duration,
    insecure: bool,
) -> PyResult<EmbeddedHost> {
    let address = Address {
        insecure,
        ..Address::session(text).map_err(address_err)?
    };
    block_on(py, async move {
        EmbeddedHost::start(&address, lease_grace)
            .await
            .map_err(session_err)
    })
}

pub(crate) fn timeout(seconds: f64) -> PyResult<Duration> {
    Duration::try_from_secs_f64(seconds)
        .map_err(|_| PyValueError::new_err(format!("timeout {seconds} is not a duration")))
}

fn limit(seconds: Option<f64>) -> PyResult<Duration> {
    seconds.map_or(Ok(Duration::MAX), timeout)
}

fn priority(name: &str) -> PyResult<PriorityClass> {
    sdk::priority(name).map_err(PyValueError::new_err)
}
