use std::time::Duration;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use rlmesh_session::address::{Address, HostingOptions};
use rlmesh_session::host::BoardData;
use rlmesh_session::sdk::EmbeddedHost;

use super::block_on;
use super::errors::{address_err, session_err};

/// A session host in this process, on a local TCP port.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(module = "rlmesh._rlmesh", name = "V2Host", frozen)]
pub struct PyHost {
    host: EmbeddedHost,
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyHost {
    /// Places the session `address` names (`":0"`: hosted here on an
    /// OS-assigned port). It listens on loopback only unless `insecure`.
    /// A session hosted here carries boards' realtime parts as
    /// `board_data` says (`tcp`, `udp`, `udp-only`; `None`:
    /// `RLMESH_BOARD_DATA`, else `udp`).
    #[new]
    #[pyo3(signature = (address=":0", lease_grace_ms=250, insecure=false, board_data=None))]
    fn new(
        py: Python<'_>,
        address: &str,
        lease_grace_ms: u64,
        insecure: bool,
        board_data: Option<&str>,
    ) -> PyResult<Self> {
        let options = HostingOptions {
            board_data: board_data
                .map(|text| BoardData::parse(text, "board_data"))
                .transpose()
                .map_err(PyValueError::new_err)?,
        };
        let address = Address {
            insecure,
            ..Address::session(address).map_err(address_err)?
        };
        let lease_grace = Duration::from_millis(lease_grace_ms);
        let host = block_on(py, async move {
            EmbeddedHost::start_with(&address, lease_grace, &options)
                .await
                .map_err(session_err)
        })?;
        Ok(Self { host })
    }

    /// `{ip}:{port}[/{session}]#{key}`: what participants connect to. The
    /// key is a credential (its holder attaches as device `local`).
    #[getter]
    fn address(&self) -> String {
        self.host.address().invite()
    }

    /// Stops the host (participants see it leave).
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        block_on(py, async { self.host.close().await.map_err(session_err) })
    }

    /// Each participant's link as the host measured it, as of its last
    /// health interval (about a second): dicts of `participant`,
    /// `heartbeats`, `rtt_ms`, `last_heartbeat_ms`, `data_path` (a robot's
    /// realtime parts: `"tcp"` or `"udp"`), `chunks_accepted`,
    /// `chunk_timing` (per commanded part: `received`, `accepted`, `lost`,
    /// `late_ms`, `late_max_ms`, `gap_max_ms`), `datagram_board`,
    /// `datagram_host` (each end of a robot's datagram path, or `None`),
    /// `path_time` (a robot offered the path: `udp_s`, `tcp_s` since it
    /// attached, and the host's `fallbacks` and `returns` between them, or
    /// `None`) and `datagram_relay` (how long the host took to relay its
    /// chunks, subscriber to socket: `ms`, counts in buckets `[0, 1)`,
    /// `[1, 2)`, ... `[64, inf)` ms, and `max_ms`; or `None`).
    #[gen_stub(override_return_type(type_repr = "builtins.list[builtins.dict[builtins.str, typing.Any]]", imports = ("builtins", "typing")))]
    fn health<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let rows = block_on(py, async { Ok(self.host.health().await) })?;
        let list = PyList::empty(py);
        let ms = |ns: u64| ns as f64 * 1e-6;
        for row in rows {
            let d = PyDict::new(py);
            d.set_item("participant", row.participant.as_str())?;
            d.set_item("heartbeats", row.heartbeats)?;
            d.set_item("rtt_ms", row.rtt_ns.map(ms))?;
            d.set_item("last_heartbeat_ms", row.last_heartbeat_age_ns.map(ms))?;
            d.set_item("data_path", row.data_path.name())?;
            d.set_item("chunks_accepted", row.chunks_accepted)?;
            let timing = PyDict::new(py);
            for t in &row.chunk_timing {
                let part = PyDict::new(py);
                part.set_item("received", t.received)?;
                part.set_item("accepted", t.accepted)?;
                part.set_item("lost", t.lost)?;
                part.set_item("late_ms", t.late_ms.to_vec())?;
                part.set_item("late_max_ms", f64::from(t.late_max_us) * 1e-3)?;
                part.set_item("gap_max_ms", f64::from(t.gap_max_us) * 1e-3)?;
                let name = row
                    .parts
                    .get(&t.channel)
                    .cloned()
                    .unwrap_or_else(|| t.channel.to_string());
                timing.set_item(name, part)?;
            }
            d.set_item("chunk_timing", timing)?;
            for (key, end) in [
                ("datagram_board", row.datagram_board),
                ("datagram_host", row.datagram_host),
            ] {
                let value = end
                    .map(|s| {
                        let e = PyDict::new(py);
                        e.set_item("active", s.active)?;
                        e.set_item("sent", s.sent)?;
                        e.set_item("received", s.received)?;
                        e.set_item("lost", s.lost)?;
                        e.set_item("reordered", s.reordered)?;
                        e.set_item("unopened", s.unopened)?;
                        e.set_item("fallbacks", s.fallbacks)?;
                        PyResult::Ok(e)
                    })
                    .transpose()?;
                d.set_item(key, value)?;
            }
            let time = row
                .path_time
                .map(|t| {
                    let e = PyDict::new(py);
                    e.set_item("udp_s", t.datagram.as_secs_f64())?;
                    e.set_item("tcp_s", t.session.as_secs_f64())?;
                    e.set_item("fallbacks", t.fallbacks)?;
                    e.set_item("returns", t.returns)?;
                    PyResult::Ok(e)
                })
                .transpose()?;
            d.set_item("path_time", time)?;
            let relay = row
                .datagram_relay
                .map(|r| {
                    let e = PyDict::new(py);
                    e.set_item("ms", r.ms.to_vec())?;
                    e.set_item("max_ms", r.max_us as f64 * 1e-3)?;
                    PyResult::Ok(e)
                })
                .transpose()?;
            d.set_item("datagram_relay", relay)?;
            list.append(d)?;
        }
        Ok(list)
    }
}
