use rlmesh::binding::lock::Mutex;

use pyo3::prelude::*;
use pyo3::types::PyAny;
use rlmesh_spaces::ChaCha12Rng;
use rlmesh_spaces::spaces::SpaceSpec;

use crate::spaces::space_value_to_py_neutral;

pub(super) fn sample_space_value<'py>(
    py: Python<'py>,
    space: &SpaceSpec,
    rng: &Mutex<ChaCha12Rng>,
) -> PyResult<Bound<'py, PyAny>> {
    let sampled = {
        let mut rng = rng.lock().unwrap_or_else(|err| err.into_inner());
        rlmesh_spaces::sample_with(space, &mut rng)
    };
    let value = sampled.map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))?;
    space_value_to_py_neutral(py, &value, space)
}
