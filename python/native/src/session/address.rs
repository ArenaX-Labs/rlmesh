use pyo3::prelude::*;
use pyo3::types::PyDict;
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::gen_stub_pyfunction;
use rlmesh_session::address::Address;

use super::errors::address_err;

/// Parses an address: a participant address,
/// `[rlmesh://][host/][session/]participant`, or with `session=True` a
/// session address, `[rlmesh://][host/][session]`, as
/// `{"host", "port", "session", "participant"}` (`None` where it names
/// none). A malformed or old form (`lockstep://`, a tenant segment) is the
/// ValueError class, an upgrade's naming the new form.
#[cfg_attr(
    feature = "stub-gen",
    gen_stub_pyfunction(
        module = "rlmesh._rlmesh",
        python = r#"
def parse_address(text: str, session: bool = False) -> dict[str, typing.Any]: ...
"#
    )
)]
#[pyfunction]
#[pyo3(signature = (text, session=false))]
pub(super) fn parse_address<'py>(
    py: Python<'py>,
    text: &str,
    session: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let parsed = if session {
        Address::session(text)
    } else {
        Address::participant(text)
    }
    .map_err(address_err)?;
    let d = PyDict::new(py);
    d.set_item("host", parsed.host.as_ref().map(|h| h.name.clone()))?;
    d.set_item("port", parsed.host.as_ref().and_then(|h| h.port))?;
    d.set_item("session", parsed.session)?;
    d.set_item("participant", parsed.participant)?;
    Ok(d)
}

/// Whether `text` is a v2 session or participant address rather than a v1
/// endpoint (`host:port`, a port, `tcp://`, `unix://`, `https://`).
#[cfg_attr(
    feature = "stub-gen",
    gen_stub_pyfunction(
        module = "rlmesh._rlmesh",
        python = r#"
def is_v2_address(text: str) -> bool: ...
"#
    )
)]
#[pyfunction]
pub(super) fn is_v2_address(text: &str) -> bool {
    rlmesh_session::address::is_v2_address(text)
}

/// An env's participant address: a lone `host:port` (or `:port`, keyed, or
/// with the scheme) is short for `host:port/env`; anything else as given.
#[cfg_attr(
    feature = "stub-gen",
    gen_stub_pyfunction(
        module = "rlmesh._rlmesh",
        python = r#"
def env_address(text: str) -> str: ...
"#
    )
)]
#[pyfunction]
pub(super) fn env_address(text: &str) -> String {
    rlmesh_session::address::defaulting_participant(text, rlmesh_session::address::DEFAULT_ENV)
}

/// A fresh session for a run's local env, served in this process and called
/// directly by the run's driver. `model` changes nothing: a served model is
/// reached on a connection of its own.
#[cfg_attr(
    feature = "stub-gen",
    gen_stub_pyfunction(
        module = "rlmesh._rlmesh",
        python = r#"
def run_session(model: str | None = None) -> str: ...
"#
    )
)]
#[pyfunction]
#[pyo3(signature = (model = None))]
pub(super) fn run_session(model: Option<&str>) -> PyResult<String> {
    let _ = model;
    rlmesh::lockstep::local_run_session().map_err(crate::lockstep::gym_err)
}
