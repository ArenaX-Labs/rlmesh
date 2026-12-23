use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict};
use rlmesh_spaces::spaces::*;

use crate::spaces::utils::{declared_dtype, dtype_to_py};

pub fn make_discrete<'py>(
    py: Python<'py>,
    spaces: &Bound<'py, PyAny>,
    space: &SpaceSpec,
) -> PyResult<Bound<'py, PyAny>> {
    let d = match &space.spec {
        Some(SpaceKind::Discrete(d)) => d,
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "spec.discrete missing",
            ));
        }
    };

    let kwargs = PyDict::new(py);
    kwargs.set_item("n", d.n)?;
    if d.start != 0 {
        kwargs.set_item("start", d.start)?;
    }
    let typed = kwargs.copy()?;
    typed.set_item("dtype", dtype_to_py(py, space.dtype)?)?;

    let ctor = spaces.getattr("Discrete")?;
    // Older Gymnasium versions have int64 choices only.
    ctor.call((), Some(&typed))
        .or_else(|_| ctor.call((), Some(&kwargs)))
}

pub fn parse_discrete<'py>(space: &Bound<'py, PyAny>) -> PyResult<SpaceSpec> {
    let n: i64 = space.getattr("n")?.extract()?;
    let start: i64 = match space.getattr("start") {
        Ok(v) => v.extract().unwrap_or(0),
        Err(_) => 0,
    };

    DiscreteBuilder::new(n)
        .start(start)
        .dtype(declared_dtype(space)?)
        .build()
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
}
