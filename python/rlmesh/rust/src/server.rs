mod conversion;
pub mod py_env_server;
pub mod py_environment;

pub use py_env_server::{PyEnvServer, PyVectorEnvServer};

/// The autoreset mode an env's contract would carry, read from its `metadata`.
pub(crate) fn autoreset_mode_of(
    env: &pyo3::Bound<'_, pyo3::PyAny>,
) -> pyo3::PyResult<rlmesh_spaces::AutoresetMode> {
    conversion::derive_autoreset_mode(env)
}
