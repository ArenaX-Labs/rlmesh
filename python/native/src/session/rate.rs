use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use rlmesh_session::controller::sleep_until;
use rlmesh_session::sdk;
use rlmesh_session::{Clock, SystemMonotonicClock};

/// A fixed-rate loop timer on ``time.monotonic_ns()``. More than a period late, it skips the
/// missed ones rather than bursting.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(module = "rlmesh._rlmesh", name = "V2Rate", frozen)]
pub struct PyRate {
    rate: sdk::Rate,
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[pymethods]
impl PyRate {
    #[new]
    fn new(hz: f64) -> PyResult<Self> {
        Ok(Self {
            rate: sdk::Rate::new(hz).map_err(PyValueError::new_err)?,
        })
    }

    /// Wait, without Python's lock, for the next period; returns how late this call was, in ns.
    fn sleep(&self, py: Python<'_>) -> i64 {
        let clock = SystemMonotonicClock;
        let (next, late) = self.rate.next(clock.now_ns());
        py.detach(|| sleep_until(|| clock.now_ns(), next));
        late
    }

    /// Periods skipped.
    #[getter]
    fn missed(&self) -> u64 {
        self.rate.missed()
    }
}
