//! Python's lock is released around every wait and network call. Edge ticks and transport
//! callbacks never take it.

// A gate at Python's exit may hold up no robot's stop, so this module keeps PyO3's own calls.
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::time::Duration;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rlmesh::binding::PerProcess;
use rlmesh_session::address::Address;
use rlmesh_session::sdk::EmbeddedHost;

use crate::client::{check_signals, signal_poll};
use address::{env_address, parse_address, refused_address, run_session};
use errors::{SessionRefused, address_err, session_err};
use host::PyHost;
use rate::PyRate;
use recorder::{PyRecorder, PySamples};
use robot::{PyDue, PyRobot};

mod address;
mod array;
mod errors;
mod host;
mod rate;
mod recorder;
mod robot;
mod stats;
mod values;

pub(crate) use errors::{SessionException, gym_err};

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("SessionException", py.get_type::<SessionException>())?;
    m.add("SessionRefused", py.get_type::<SessionRefused>())?;
    m.add_class::<PyHost>()?;
    m.add_class::<PyRobot>()?;
    m.add_class::<PyDue>()?;
    m.add_class::<PyRate>()?;
    m.add_class::<PyRecorder>()?;
    m.add_class::<PySamples>()?;
    m.add_function(wrap_pyfunction!(parse_address, m)?)?;
    m.add_function(wrap_pyfunction!(refused_address, m)?)?;
    m.add_function(wrap_pyfunction!(env_address, m)?)?;
    m.add_function(wrap_pyfunction!(run_session, m)?)?;
    Ok(())
}

/// Installs the log subscriber too, so that a session's warnings reach stderr.
pub(crate) fn runtime() -> &'static tokio::runtime::Runtime {
    static RUNTIME: PerProcess<tokio::runtime::Runtime> = PerProcess::new();
    RUNTIME.get_or_init(|| {
        crate::telemetry::init_tracing("session");
        tokio::runtime::Builder::new_multi_thread()
            .thread_name("rlmesh-session")
            .enable_all()
            .build()
            .expect("failed to build the rlmesh session runtime")
    })
}

/// Releases Python's lock and polls its signals, so that Ctrl-C ends a wait.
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
