mod adapters;
mod bind;
mod client;
mod clock;
mod facade;
mod gate;
mod launch;
mod lifecycle;
mod model;
mod nested;
mod peer_info;
mod sandbox;
mod server;
mod session;
mod spaces;
mod telemetry;
#[cfg(test)]
mod tests;
mod types;
mod viewer;
mod warnings_bridge;

#[cfg(feature = "cli")]
use std::ffi::OsString;
#[cfg(feature = "stub-gen")]
use std::path::PathBuf;

#[cfg(feature = "cli")]
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
#[cfg(all(feature = "cli", feature = "stub-gen"))]
use pyo3_stub_gen::derive::gen_stub_pyfunction;
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::gen_type_alias_from_python;

#[cfg(feature = "stub-gen")]
gen_type_alias_from_python!(
    "rlmesh._rlmesh",
    r#"
from typing import TypeAlias

PrimitiveValue: TypeAlias = None | bool | int | float | str | bytes
Value: TypeAlias = PrimitiveValue | Tensor | list["Value"] | tuple["Value", ...] | dict[str, "Value"]
"#
);

/// Run the ``rlmesh`` CLI.
#[cfg(feature = "cli")]
#[cfg_attr(
    feature = "stub-gen",
    gen_stub_pyfunction(
        module = "rlmesh._rlmesh",
        python = r#"
def run_cli(args: list[str]) -> int: ...
"#
    )
)]
#[pyfunction]
fn run_cli(py: Python<'_>, args: Vec<String>) -> PyResult<i32> {
    let sys = py.import("sys")?;
    let stdout_obj = sys.getattr("stdout")?.unbind();
    let stderr_obj = sys.getattr("stderr")?.unbind();
    let out_tty = stream_isatty(py, &stdout_obj);
    let err_tty = stream_isatty(py, &stderr_obj);

    crate::gate::detach(py, || {
        let runtime = tokio::runtime::Runtime::new()
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        let mut stdout = PyStream { stream: stdout_obj };
        let mut stderr = PyStream { stream: stderr_obj };
        runtime
            .block_on(rlmesh_cli::run_cli(
                args.into_iter().map(OsString::from).collect(),
                &mut stdout,
                &mut stderr,
                out_tty,
                err_tty,
            ))
            .map_err(|err| PyRuntimeError::new_err(format!("{err:#}")))
    })
}

#[cfg(feature = "cli")]
fn stream_isatty(py: Python<'_>, stream: &Py<pyo3::PyAny>) -> bool {
    stream
        .call_method0(py, "isatty")
        .and_then(|res| res.extract::<bool>(py))
        .unwrap_or(false)
}

#[cfg(feature = "cli")]
struct PyStream {
    stream: Py<pyo3::PyAny>,
}

#[cfg(feature = "cli")]
impl std::io::Write for PyStream {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let text = String::from_utf8_lossy(buf);
        crate::gate::attach(|py| {
            self.stream
                .call_method1(py, "write", (text.as_ref(),))
                .map_err(|err| std::io::Error::other(err.to_string()))
        })?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        crate::gate::attach(|py| {
            self.stream
                .call_method0(py, "flush")
                .map(|_| ())
                .map_err(|err| std::io::Error::other(err.to_string()))
        })
    }
}

#[allow(unsafe_code)]
fn ignore_sigpipe() {
    #[cfg(unix)]
    // SAFETY: querying and then setting the process signal disposition; both
    // calls take valid pointers or constants.
    unsafe {
        let mut current: libc::sigaction = std::mem::zeroed();
        if libc::sigaction(libc::SIGPIPE, std::ptr::null(), &mut current) == 0
            && current.sa_sigaction == libc::SIG_DFL
        {
            libc::signal(libc::SIGPIPE, libc::SIG_IGN);
        }
    }
}

#[pymodule]
#[pyo3(name = "_rlmesh")]
pub fn rlmesh(m: &Bound<'_, PyModule>) -> PyResult<()> {
    ignore_sigpipe();
    warnings_bridge::install();
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("__build__", ::rlmesh::binding::CURRENT_WORKFLOW_EDITION)?;

    types::register_exceptions(m)?;
    spaces::register_classes(m)?;
    m.add_class::<lifecycle::PyServeOptions>()?;
    m.add_class::<clock::PyClock>()?;
    m.add_class::<clock::PyClockSummary>()?;
    m.add_class::<clock::PyEnvTransport>()?;
    m.add_function(wrap_pyfunction!(lifecycle::current_workflow_edition, m)?)?;
    m.add_function(wrap_pyfunction!(lifecycle::pair_suites, m)?)?;
    m.add_function(wrap_pyfunction!(lifecycle::validate_workflow_edition, m)?)?;
    m.add_function(wrap_pyfunction!(lifecycle::resolve_workflow_edition, m)?)?;
    m.add_function(wrap_pyfunction!(lifecycle::described_driver_defaults, m)?)?;
    m.add_function(wrap_pyfunction!(lifecycle::set_ready_hook, m)?)?;
    m.add_function(wrap_pyfunction!(lifecycle::hold_signals, m)?)?;
    m.add_function(wrap_pyfunction!(lifecycle::stop_serves, m)?)?;
    m.add_function(wrap_pyfunction!(lifecycle::taken_signal, m)?)?;
    m.add_function(wrap_pyfunction!(lifecycle::take_signal, m)?)?;
    m.add_function(wrap_pyfunction!(lifecycle::end_at_next_signal, m)?)?;
    m.add_function(wrap_pyfunction!(lifecycle::default_signal, m)?)?;
    m.add_function(wrap_pyfunction!(lifecycle::wait_for_the_robots, m)?)?;
    m.add_function(wrap_pyfunction!(lifecycle::end_by_signal, m)?)?;
    m.add_function(wrap_pyfunction!(lifecycle::ask_thread, m)?)?;
    m.add_function(wrap_pyfunction!(lifecycle::raise_at_poll, m)?)?;
    m.add_function(wrap_pyfunction!(lifecycle::waits_for_poll, m)?)?;
    m.add_class::<lifecycle::PyBuildInfo>()?;
    m.add_function(wrap_pyfunction!(lifecycle::build_info, m)?)?;
    m.add_function(wrap_pyfunction!(client::normalize_connect_address, m)?)?;

    m.add_class::<server::PyEnvServer>()?;
    m.add_class::<server::PyVectorEnvServer>()?;
    m.add_class::<model::PyModel>()?;
    m.add_class::<bind::PyBinding>()?;
    m.add_class::<client::PyEnvClient>()?;
    m.add_class::<client::PyVectorEnvClient>()?;
    m.add_class::<viewer::PyViewer>()?;
    m.add_class::<viewer::PyVideoWriter>()?;
    m.add_class::<viewer::PyEpisodeArtifacts>()?;
    #[cfg(feature = "cli")]
    m.add_function(wrap_pyfunction!(run_cli, m)?)?;
    m.add_function(wrap_pyfunction!(gate::close_gate, m)?)?;
    m.add_function(wrap_pyfunction!(gate::threads_inside, m)?)?;
    m.add_function(wrap_pyfunction!(facade::load_run_result, m)?)?;
    m.add_function(wrap_pyfunction!(facade::merge_telemetry, m)?)?;
    m.add_function(wrap_pyfunction!(clock::merge_clocks, m)?)?;
    m.add_function(wrap_pyfunction!(facade::eval_report, m)?)?;
    m.add_function(wrap_pyfunction!(model::predict_seed, m)?)?;
    m.add_function(wrap_pyfunction!(model::episode_capacity, m)?)?;
    m.add_function(wrap_pyfunction!(model::episode_seed, m)?)?;
    m.add_function(wrap_pyfunction!(model::model_answers, m)?)?;
    m.add_function(wrap_pyfunction!(model::model_describe, m)?)?;
    m.add_function(wrap_pyfunction!(model::resolve_execution_horizon, m)?)?;
    m.add_function(wrap_pyfunction!(nested::nested_predict, m)?)?;
    m.add_function(wrap_pyfunction!(peer_info::set_python_peer_info, m)?)?;
    m.add_function(wrap_pyfunction!(sandbox::sandbox_start_env, m)?)?;
    m.add_function(wrap_pyfunction!(sandbox::sandbox_stop_env, m)?)?;
    m.add_function(wrap_pyfunction!(sandbox::sandbox_reap_orphans, m)?)?;
    m.add_function(wrap_pyfunction!(sandbox::sandbox_session_port, m)?)?;
    m.add_function(wrap_pyfunction!(sandbox::sandbox_host_identity, m)?)?;
    m.add_function(wrap_pyfunction!(launch::launch_identity, m)?)?;
    m.add_function(wrap_pyfunction!(launch::identity_key, m)?)?;
    m.add_function(wrap_pyfunction!(launch::redact_secrets, m)?)?;
    m.add_function(wrap_pyfunction!(launch::names_revision_mismatch, m)?)?;
    m.add_function(wrap_pyfunction!(launch::launched_address, m)?)?;

    session::register(m)?;

    adapters::register_constants(m)?;
    m.add_class::<adapters::PyAdvisory>()?;
    m.add_class::<adapters::PyAdapterPlan>()?;
    m.add_function(wrap_pyfunction!(adapters::adapters_resolve, m)?)?;
    m.add_function(wrap_pyfunction!(adapters::adapters_join_check, m)?)?;
    m.add_function(wrap_pyfunction!(adapters::adapters_spec_normalize, m)?)?;
    m.add_function(wrap_pyfunction!(adapters::adapters_convert_rotation, m)?)?;
    m.add_function(wrap_pyfunction!(adapters::adapters_render_size, m)?)?;
    m.add_function(wrap_pyfunction!(adapters::adapters_unknown_word, m)?)?;
    m.add_function(wrap_pyfunction!(adapters::describe_envelope_normalize, m)?)?;

    Ok(())
}

#[cfg(feature = "stub-gen")]
pub fn stub_info() -> pyo3_stub_gen::Result<pyo3_stub_gen::StubInfo> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    pyo3_stub_gen::StubInfo::from_pyproject_toml(resolve_pyproject_toml(&manifest_dir))
}

#[cfg(feature = "stub-gen")]
fn resolve_pyproject_toml(manifest_dir: &std::path::Path) -> PathBuf {
    let mut candidates = vec![
        manifest_dir.join("../pyproject.toml"),
        PathBuf::from("python/pyproject.toml"),
        PathBuf::from("pyproject.toml"),
    ];

    if let Ok(current_dir) = std::env::current_dir() {
        candidates.push(current_dir.join("python/pyproject.toml"));
        candidates.push(current_dir.join("pyproject.toml"));
    }

    candidates
        .into_iter()
        .find(|path| path.exists())
        .unwrap_or_else(|| manifest_dir.join("../pyproject.toml"))
}
