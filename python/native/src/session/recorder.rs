use std::sync::Mutex;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use rlmesh_session::address::LEASE_GRACE;
use rlmesh_session::record::Recorder;
use rlmesh_session::sdk::{self, EmbeddedHost};

use super::errors::{record_err, session_err};
use super::{block_on, place, timeout};

/// An MCAP recording of a session, as an observer participant.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(module = "rlmesh._rlmesh", name = "V2Recorder", frozen)]
pub struct PyRecorder {
    path: String,
    recorder: Mutex<Option<Recorder>>,
    session: EmbeddedHost,
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyRecorder {
    /// Attaches as observer `name` and starts recording every stream,
    /// chunk and authority change of the session into a new MCAP file at
    /// `path`.
    #[new]
    #[pyo3(signature = (address, path, name="recorder", timeout_s=10.0))]
    fn new(
        py: Python<'_>,
        address: &str,
        path: String,
        name: &str,
        timeout_s: f64,
    ) -> PyResult<Self> {
        let session = place(py, address, LEASE_GRACE, false)?;
        let address = session.address().clone();
        let wait = timeout(timeout_s)?;
        let recorder = block_on(py, async {
            sdk::start_recorder(&address, &path, name, wait)
                .await
                .map_err(record_err)
        })?;
        Ok(Self {
            path,
            recorder: Mutex::new(Some(recorder)),
            session,
        })
    }

    /// The MCAP file.
    #[getter]
    fn path(&self) -> &str {
        &self.path
    }

    /// Stops recording and finishes the file: `messages`, `channels`,
    /// `bytes`, `log_time_clamped`. `None` when already closed.
    #[gen_stub(override_return_type(type_repr = "builtins.dict[builtins.str, typing.Any] | None", imports = ("builtins", "typing")))]
    fn close<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let taken = self.recorder.lock().map(|mut r| r.take()).unwrap_or(None);
        let Some(recorder) = taken else {
            return Ok(None);
        };
        let stats = block_on(py, async move {
            let stats = sdk::finish_recorder(recorder).await.map_err(record_err)?;
            self.session.close().await.map_err(session_err)?;
            Ok::<_, PyErr>(stats)
        })?;
        let d = PyDict::new(py);
        d.set_item("path", stats.path.to_string_lossy())?;
        d.set_item("messages", stats.messages)?;
        d.set_item("channels", stats.channels)?;
        d.set_item("bytes", stats.bytes)?;
        d.set_item("log_time_clamped", stats.log_time_clamped)?;
        Ok(Some(d))
    }

    /// Reads a recording back: `messages`, `metadata` (record names),
    /// `topics` (per topic: `schema`, `channels`, `messages`,
    /// `first_log_ns`, `last_log_ns`, `log_time_monotonic`,
    /// `publish_time_monotonic`, `undecodable`) and `leases` (the lease
    /// timeline: `log_ns`, `part`, `holder`, `priority`, `token`).
    #[staticmethod]
    #[gen_stub(override_return_type(type_repr = "builtins.dict[builtins.str, typing.Any]", imports = ("builtins", "typing")))]
    fn read<'py>(py: Python<'py>, path: String) -> PyResult<Bound<'py, PyDict>> {
        let summary = py
            .detach(|| rlmesh_session::record::summarize(&path))
            .map_err(record_err)?;
        let d = PyDict::new(py);
        d.set_item("messages", summary.messages)?;
        d.set_item("metadata", summary.metadata)?;
        let topics = PyDict::new(py);
        for t in summary.topics {
            let row = PyDict::new(py);
            row.set_item("schema", t.schema)?;
            row.set_item("channels", t.channels)?;
            row.set_item("messages", t.messages)?;
            row.set_item("first_log_ns", t.first_log_ns)?;
            row.set_item("last_log_ns", t.last_log_ns)?;
            row.set_item("log_time_monotonic", t.log_time_monotonic)?;
            row.set_item("publish_time_monotonic", t.publish_time_monotonic)?;
            row.set_item("undecodable", t.undecodable)?;
            topics.set_item(t.topic, row)?;
        }
        d.set_item("topics", topics)?;
        let leases = PyList::empty(py);
        for l in summary.leases {
            let row = PyDict::new(py);
            row.set_item("log_ns", l.log_ns)?;
            row.set_item("part", l.part)?;
            row.set_item("holder", l.holder)?;
            row.set_item("priority", l.priority)?;
            row.set_item("token", l.token)?;
            leases.append(row)?;
        }
        d.set_item("leases", leases)?;
        Ok(d)
    }

    /// Every sample of a recording (an MCAP file, or a directory of them)
    /// split into its declared fields, one at a time (one file's messages
    /// held, each camera frame decoded as it is taken): `(topic, log_ns,
    /// capture_ns, fields)`, each field `(name, dtype, shape, bytes)`, in
    /// log-time order within a file. `capture_ns` is the capture time in
    /// session time. Topics are `{robot}/{path}` and `{robot}/{path}/_applied`
    /// (no fields: the edge dispatched nothing); camera frames come as raw
    /// RGB, or with no bytes under `images=False` (a pass that only needs
    /// each stream's shape).
    #[staticmethod]
    #[pyo3(signature = (path, images = true))]
    fn samples(path: String, images: bool) -> PyResult<PySamples> {
        let samples = rlmesh_session::record::samples(&path).map_err(record_err)?;
        Ok(PySamples {
            inner: Mutex::new(if images {
                samples
            } else {
                samples.skip_images()
            }),
        })
    }
}

#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(module = "rlmesh._rlmesh", name = "V2Samples", frozen)]
pub struct PySamples {
    inner: Mutex<rlmesh_session::record::Samples>,
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PySamples {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    /// The next `(topic, log_ns, capture_ns, fields)`.
    #[gen_stub(override_return_type(type_repr = "tuple[builtins.str, builtins.int, builtins.int, builtins.list[tuple[builtins.str, builtins.str, builtins.list[builtins.int], builtins.bytes]]]", imports = ("builtins",)))]
    fn __next__<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        let next = py.detach(|| {
            self.inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .next()
        });
        let Some(sample) = next.transpose().map_err(record_err)? else {
            return Ok(None);
        };
        let fields = PyList::empty(py);
        for f in sample.fields {
            fields.append((
                f.name,
                f.dtype.name(),
                f.shape,
                pyo3::types::PyBytes::new(py, &f.bytes),
            ))?;
        }
        Ok(Some(PyTuple::new(
            py,
            [
                sample.topic.into_pyobject(py)?.into_any(),
                sample.log_ns.into_pyobject(py)?.into_any(),
                sample.capture_ns.into_pyobject(py)?.into_any(),
                fields.into_any(),
            ],
        )?))
    }
}
