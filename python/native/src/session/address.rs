use pyo3::prelude::*;
use pyo3::types::PyDict;
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::gen_stub_pyfunction;
use rlmesh_session::address::Address;

use super::errors::address_err;

/// The ``host``, ``port``, ``session`` and ``participant`` of a participant address,
/// ``[rlmesh://][host/][session/]participant``, or with ``session=True`` of a session address,
/// ``[rlmesh://][host/][session]``. Raises ``ValueError`` for a malformed or old form.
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

/// Why ``text`` is no address of a program called something like ``name``, and what to write.
#[cfg_attr(
    feature = "stub-gen",
    gen_stub_pyfunction(
        module = "rlmesh._rlmesh",
        python = r#"
def refused_address(text: str, name: str) -> str | None: ...
"#
    )
)]
#[pyfunction]
pub(super) fn refused_address(text: &str, name: &str) -> Option<String> {
    rlmesh::binding::address_refusal(text, name)
}

/// An env's participant address: a lone ``host:port`` is short for ``host:port/env``.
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

/// A fresh session for a run's local env. ``model`` changes nothing.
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
pub(super) fn run_session(model: Option<&str>) -> String {
    let _ = model;
    rlmesh::lockstep::local_run_session()
}
