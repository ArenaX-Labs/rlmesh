use std::collections::BTreeMap;

use pyo3::prelude::*;
use pyo3::types::PyDict;
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use rlmesh_session::{Observation, Snapshot};

use super::values::value_to_py;

/// A controller start: each input as `predict` receives it, and its snapshot.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(module = "rlmesh._rlmesh", name = "V2Observation", frozen)]
pub struct PyObservation {
    values: Py<PyDict>,
    pub(super) meta: Snapshot,
    /// The session time the snapshot was taken at.
    #[pyo3(get)]
    pub(super) time_ns: i64,
}

impl PyObservation {
    pub(super) fn new(py: Python<'_>, observation: Observation, time_ns: i64) -> PyResult<Self> {
        let values = PyDict::new(py);
        for (entry, value) in observation.values {
            values.set_item(entry, value_to_py(py, value)?)?;
        }
        Ok(Self {
            values: values.unbind(),
            meta: observation.meta,
            time_ns,
        })
    }
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyObservation {
    /// Inputs by entry: a `Tensor`, a dict of them, or a `str`.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "builtins.dict[builtins.str, typing.Any]", imports = ("builtins", "typing")))]
    fn values(&self, py: Python<'_>) -> Py<PyDict> {
        self.values.clone_ref(py)
    }

    /// Each input's conservative age in ns, by entry (`None`: blank, or no
    /// clock mapping).
    #[getter]
    fn ages(&self) -> BTreeMap<String, Option<i64>> {
        self.meta
            .inputs
            .iter()
            .map(|i| (i.entry.clone(), i.age_ns))
            .collect()
    }

    /// Inputs delivered stale under `allow: hold`.
    #[getter]
    fn stale(&self) -> Vec<String> {
        self.meta
            .inputs
            .iter()
            .filter(|i| i.stale)
            .map(|i| i.entry.clone())
            .collect()
    }

    /// Window slots padded by `allow: warmup`, by entry.
    #[getter]
    fn padded(&self) -> BTreeMap<String, u32> {
        self.meta
            .inputs
            .iter()
            .filter(|i| i.padded > 0)
            .map(|i| (i.entry.clone(), i.padded))
            .collect()
    }

    /// Inputs bound to a constant (`allow: blank`).
    #[getter]
    fn blank(&self) -> Vec<String> {
        self.meta
            .inputs
            .iter()
            .filter(|i| i.blank)
            .map(|i| i.entry.clone())
            .collect()
    }

    /// The newest capture minus the oldest, across inputs.
    #[getter]
    fn skew_ns(&self) -> i64 {
        self.meta.skew_ns
    }

    /// Each input's seq range delivered, by entry: `(seq_first,
    /// seq_last)`, `None` when blank.
    #[getter]
    fn seqs(&self) -> BTreeMap<String, Option<(u64, u64)>> {
        self.meta
            .inputs
            .iter()
            .map(|i| {
                let range = i.samples.first().zip(i.samples.last());
                (i.entry.clone(), range.map(|(a, b)| (a.seq, b.seq)))
            })
            .collect()
    }

    /// Per stream, the seq range used: `(stream id, seq_first, seq_last)`.
    #[getter]
    fn based_on(&self) -> Vec<(u32, u64, u64)> {
        self.meta
            .based_on
            .iter()
            .map(|r| (r.channel.0, r.seq_first, r.seq_last))
            .collect()
    }
}
