mod conversion;
pub mod py_env_server;
pub mod py_environment;

pub use py_env_server::{PyEnvServer, PyVectorEnvServer};

/// The autoreset mode an env is served with: a natively vectorized env's own, else
/// disabled, as every lane is served.
pub(crate) fn served_autoreset_mode(
    env: &pyo3::Bound<'_, pyo3::PyAny>,
) -> pyo3::PyResult<rlmesh_spaces::AutoresetMode> {
    let (contract, vector) = py_environment::derive_env_contract(env)?;
    Ok(if vector && contract.num_envs > 1 {
        contract.autoreset_mode
    } else {
        rlmesh_spaces::AutoresetMode::Disabled
    })
}
