use std::sync::{Arc, Mutex};

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use rlmesh_session::SessionError;
use rlmesh_session::address::LEASE_GRACE;
use rlmesh_session::edge::{Due, Rejection, Robot};
use rlmesh_session::sdk::{self, EmbeddedHost};
use rlmesh_session::wire::{ParticipantId, ReasonCode};

use super::array::sample_from_py;
use super::errors::{SessionException, session_err};
use super::stats::{health_dict, held_list};
use super::values::{part_dict, tensor_to_py};
use super::{block_on, place, runtime, timeout};

/// A robot: its map declared, a publisher per part and an edge per command
/// group.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(module = "rlmesh._rlmesh", name = "V2Robot", frozen)]
pub struct PyRobot {
    name: String,
    /// The robot now: a rejoin swaps it ([`sdk::keep_joined`]).
    robot: sdk::RobotSlot,
    /// The safe behaviours its closing left for the control loop to run.
    parting: sdk::Parting,
    /// Joins it again when the host drops it.
    keeper: Mutex<Option<tokio::task::JoinHandle<()>>>,
    session: EmbeddedHost,
}

impl PyRobot {
    fn robot(&self) -> PyResult<Arc<Robot>> {
        self.robot
            .lock()
            .ok()
            .and_then(|r| r.clone())
            .ok_or_else(|| SessionException::new_err(format!("robot {} is closed", self.name)))
    }
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyRobot {
    /// Attaches as `name` (the robot's participant id), declares
    /// `robot_json` (the authored map) and starts its publishers and
    /// edges. When the host drops it (a network gap past its presence
    /// grace) it joins again on its own.
    #[new]
    #[pyo3(signature = (address, name, robot_json, timeout_s=10.0))]
    fn new(
        py: Python<'_>,
        address: &str,
        name: &str,
        robot_json: String,
        timeout_s: f64,
    ) -> PyResult<Self> {
        let session = place(py, address, LEASE_GRACE, false)?;
        let address = session.address().clone();
        let wait = timeout(timeout_s)?;
        let (rejoin, json) = (address.clone(), robot_json.clone());
        let robot = block_on(py, async move {
            sdk::connect_robot(&address, name, &robot_json, wait)
                .await
                .map_err(|err| match err {
                    rlmesh_session::edge::EdgeError::Session(err) => session_err(err),
                    other => SessionException::new_err(other.to_string()),
                })
        })?;
        let slot: sdk::RobotSlot = Arc::new(Mutex::new(Some(Arc::new(robot))));
        let keeper = {
            let _runtime = runtime().enter();
            sdk::keep_joined(slot.clone(), rejoin, name.to_string(), json)
        };
        Ok(Self {
            name: name.to_string(),
            robot: slot,
            parting: sdk::Parting::default(),
            keeper: Mutex::new(Some(keeper)),
            session,
        })
    }

    /// The robot's participant id.
    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    /// The robot's participant address, `{ip}:{port}[/{session}]#{key}/{name}`.
    #[getter]
    fn address(&self) -> String {
        self.session.address().participant_invite(&self.name)
    }

    /// The parts as the host normalised them, in authored order.
    #[gen_stub(override_return_type(type_repr = "builtins.list[builtins.dict[builtins.str, typing.Any]]", imports = ("builtins", "typing")))]
    fn parts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let robot = self.robot()?;
        let parts = robot
            .parts()
            .iter()
            .map(|p| part_dict(py, p))
            .collect::<PyResult<Vec<_>>>()?;
        PyList::new(py, parts)
    }

    /// Publishes one sample of `path` from its fields' values in declaration
    /// order (a `str` for text; an array for any other field, cast to its
    /// dtype when NumPy's `same_kind` rule allows), captured at `capture_ns`
    /// (`time.monotonic_ns()`; now by default). The values are copied before
    /// this returns. Returns the sample's seq, or `None` when coalesced (or
    /// handed to an image encoder).
    #[pyo3(signature = (path, fields, capture_ns=None))]
    fn publish(
        &self,
        py: Python<'_>,
        path: &str,
        #[gen_stub(override_type(
            type_repr = "collections.abc.Sequence[typing.Any]",
            imports = ("collections.abc", "typing")
        ))]
        fields: Vec<Bound<'_, PyAny>>,
        capture_ns: Option<i64>,
    ) -> PyResult<Option<u64>> {
        let robot = self.robot()?;
        let part = robot.part(path).ok_or_else(|| {
            PyValueError::new_err(format!("robot {} has no part {path}", self.name))
        })?;
        let owned = sample_from_py(path, part, &fields)?;
        let capture = capture_ns.unwrap_or_else(|| robot.participant().clock().now_ns());
        py.detach(move || sdk::publish(robot.published(), path, capture, owned))
            .map_err(session_err)
    }

    /// Publishes one frame of the camera `path` already encoded as JPEG
    /// (a C-contiguous bytes-like), sent as it is: for a part declared
    /// `encoding: jpeg`, at its declared size. Captured at `capture_ns`
    /// (now by default); copied before this returns.
    #[pyo3(signature = (path, jpeg, capture_ns=None))]
    fn publish_jpeg(
        &self,
        py: Python<'_>,
        path: &str,
        #[gen_stub(override_type(type_repr = "builtins.bytes | builtins.bytearray | memoryview", imports = ("builtins")))]
        jpeg: Bound<'_, PyAny>,
        capture_ns: Option<i64>,
    ) -> PyResult<()> {
        let robot = self.robot()?;
        let buffer = PyBuffer::<u8>::get(&jpeg).map_err(|_| {
            PyValueError::new_err(format!("{path}: a JPEG frame is a C-contiguous bytes-like"))
        })?;
        let owned = bytes::Bytes::from(buffer.to_vec(py)?);
        let capture = capture_ns.unwrap_or_else(|| robot.participant().clock().now_ns());
        py.detach(move || robot.published().publish_jpeg(path, capture, owned))
            .map_err(session_err)
    }

    /// One control tick of the edge serving `path` and its command group:
    /// what to dispatch now, or `None`. Call it once per tick per group. A
    /// group a command drove answers with its safe behaviour first after the
    /// robot joined again, and once after `close`.
    fn due(&self, py: Python<'_>, path: &str) -> PyResult<Option<PyDue>> {
        let robot = match self.robot() {
            Ok(robot) => robot,
            Err(closed) => {
                let due = self.parting.due(path).ok_or(closed)?;
                return Ok(Some(PyDue::of(due, None, Vec::new())));
            }
        };
        let due = py.detach(|| robot.due(path)).map_err(session_err)?;
        due.map(|due| PyDue::new(py, &robot, due)).transpose()
    }

    /// What a control loop has to make safe: the parts whose last command
    /// still stands, on a closed robot too, and in an e-stop, after
    /// `reports_safe(True)`, each whose safe function has not worked since.
    fn standing(&self) -> Vec<String> {
        self.robot()
            .map_or_else(|_| self.parting.standing(), |robot| robot.standing())
    }

    /// A control loop begins or ends that says with `made_safe` whether each
    /// part's safe function worked, which an e-stop then waits for.
    fn reports_safe(&self, reports: bool) {
        if let Some(robot) = &*sdk::current(&self.robot) {
            robot.reports_safe(reports);
        }
    }

    /// What a control loop has to make safe as it begins and as it ends:
    /// `standing`, also for an e-stop that no `due` has seen yet, and what
    /// this robot left unsafe before it was back.
    fn owed(&self, py: Python<'_>) -> Vec<String> {
        match self.robot() {
            Ok(robot) => py.detach(|| robot.owed()),
            Err(_) => self.parting.standing(),
        }
    }

    /// The safe function of `path` returned: it `worked`, or the part may
    /// still move. Nothing on a closed robot.
    fn made_safe(&self, py: Python<'_>, path: &str, worked: bool) -> PyResult<()> {
        py.detach(|| {
            let robot = sdk::current(&self.robot);
            let robot = robot.as_ref();
            robot.map_or(Ok(()), |robot| robot.made_safe(path, worked))
        })
        .map_err(session_err)
    }

    /// The robot switched control modes after a handover of `path`'s
    /// group: the group may dispatch again. Nothing on a closed robot.
    fn handover_done(&self, path: &str) -> PyResult<()> {
        self.robot().map_or(Ok(()), |robot| {
            robot.handover_done(path).map_err(session_err)
        })
    }

    /// DISARMED or SAFE to ARMED, in a fresh epoch; nothing when already
    /// armed. It clears no robot's hold.
    fn arm(&self, py: Python<'_>) -> PyResult<()> {
        let robot = self.robot()?;
        block_on(py, async move {
            robot
                .participant()
                .arm()
                .await
                .map(|_| ())
                .map_err(session_err)
        })
    }

    /// Lets `robot`, stopped on its own, take leases again, in a session
    /// already armed.
    fn rearm(&self, py: Python<'_>, robot: &str) -> PyResult<()> {
        let id = ParticipantId::new(robot).map_err(|err| session_err(SessionError::from(err)))?;
        let handle = self.robot()?;
        block_on(py, async move {
            handle
                .participant()
                .rearm(&id)
                .await
                .map(|_| ())
                .map_err(session_err)
        })
    }

    /// Back to DISARMED.
    fn disarm(&self, py: Python<'_>) -> PyResult<()> {
        let robot = self.robot()?;
        block_on(py, async move {
            robot
                .participant()
                .disarm()
                .await
                .map(|_| ())
                .map_err(session_err)
        })
    }

    /// Asks the host to keep its recent recording as an incident named
    /// `label`.
    fn keep(&self, py: Python<'_>, label: String) -> PyResult<()> {
        let robot = self.robot()?;
        block_on(py, async move {
            robot.participant().keep(&label).await.map_err(session_err)
        })
    }

    /// Emergency stop, latched locally with no network (any thread): the
    /// next `due` purges every queue and returns `estop`, and the host is
    /// told in the background. Latched until `clear_estop`, then disarm and
    /// arm.
    fn estop(&self, reason: String) -> PyResult<()> {
        self.robot()?.estop(reason);
        Ok(())
    }

    /// Clears the local e-stop latch and tells the host `Clear` (after any
    /// unsent e-stop): the session stays ESTOP, unlatched, until disarm and
    /// arm. Waits up to `timeout_s` for the host's answer: true when it
    /// cleared, false when it has not answered; a refusal raises.
    #[pyo3(signature = (timeout_s=2.0))]
    fn clear_estop(&self, py: Python<'_>, timeout_s: f64) -> PyResult<bool> {
        let wait = timeout(timeout_s)?;
        let answer = self.robot()?.clear_estop();
        block_on(py, async move {
            match tokio::time::timeout(wait, answer.wait()).await {
                Ok(Ok(())) => Ok(true),
                Err(_) | Ok(Err(SessionError::Closed)) => Ok(false),
                Ok(Err(err)) => Err(session_err(err)),
            }
        })
    }

    /// Tells the host the robot fell back on its own account (a device
    /// watchdog fired): the session goes SAFE. Never blocks.
    fn report_safe(&self, reason: String) -> PyResult<()> {
        let robot = self.robot()?;
        let participant = robot.participant();
        participant.report_safe(
            participant.authority_view().epoch(),
            ReasonCode::DeviceWatchdog,
            reason,
        );
        Ok(())
    }

    /// The session mode this robot sees (`disarmed`, `armed`, `active`,
    /// `safe`, `estop`).
    #[getter]
    fn mode(&self) -> PyResult<String> {
        Ok(self
            .robot()?
            .participant()
            .authority()
            .map_or_else(|| "disarmed".into(), |v| v.mode.to_string().to_lowercase()))
    }

    /// Why the session mode is what it is (`robot_lost`, `estop_local`, ...;
    /// `unspecified` before any change).
    #[getter]
    fn mode_reason(&self) -> PyResult<String> {
        Ok(sdk::reason_name(
            self.robot()?
                .participant()
                .authority_view()
                .with(|v| v.map_or(ReasonCode::Unspecified, |v| v.mode_reason.code)),
        ))
    }

    /// Every robot held until re-armed by name, as dicts with `robot`,
    /// `reason`, `detail`, `at_ns` (session time) and `message`.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "builtins.list[builtins.dict[builtins.str, typing.Any]]", imports = ("builtins", "typing")))]
    fn held<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        held_list(py, self.robot()?.participant().authority().as_ref())
    }

    /// Now on this robot's clock (`time.monotonic_ns()`).
    fn now_ns(&self) -> PyResult<i64> {
        Ok(self.robot()?.participant().clock().now_ns())
    }

    /// The session's live link health as the host last published it (once
    /// a second); with `wait`, the next publication. The first call
    /// subscribes and waits for one. See `Robot.health` for the fields.
    #[pyo3(signature = (wait=false, timeout_s=10.0))]
    #[gen_stub(override_return_type(type_repr = "builtins.dict[builtins.str, typing.Any]", imports = ("builtins", "typing")))]
    fn health<'py>(
        &self,
        py: Python<'py>,
        wait: bool,
        timeout_s: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let robot = self.robot()?;
        health_dict(py, robot.participant(), wait, timeout_s)
    }

    /// The counters of the edge serving `path`.
    #[gen_stub(override_return_type(type_repr = "builtins.dict[builtins.str, typing.Any]", imports = ("builtins", "typing")))]
    fn edge_stats<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
        let stats = self.robot()?.edge_stats(path).map_err(session_err)?;
        let d = PyDict::new(py);
        d.set_item("accepted", stats.accepted)?;
        d.set_item("rejected", stats.rejected_total())?;
        let rejected_by = PyDict::new(py);
        for reason in Rejection::ALL {
            let n = stats.rejected(reason);
            if n > 0 {
                rejected_by.set_item(sdk::rejection_name(reason), n)?;
            }
        }
        d.set_item("rejected_by", rejected_by)?;
        let clock_refused = stats
            .clock_refused
            .as_ref()
            .map(|r| {
                let robot = self.robot()?;
                let path = robot.path_of(r.channel).unwrap_or(path);
                let refused = PyDict::new(py);
                refused.set_item("part", path)?;
                refused.set_item("participant", r.participant.as_str())?;
                refused.set_item("error_ms", r.error_ns as f64 * 1e-6)?;
                refused.set_item("bound_ms", r.bound_ns as f64 * 1e-6)?;
                refused.set_item("message", r.explain(robot.participant().id(), path))?;
                PyResult::Ok(refused)
            })
            .transpose()?;
        d.set_item("clock_refused", clock_refused)?;
        d.set_item("clamped", stats.clamped)?;
        d.set_item("handovers", stats.handovers)?;
        d.set_item("safe_reports", stats.safe_reports)?;
        let modes = PyDict::new(py);
        for mode in sdk::EDGE_MODES {
            let m = stats.mode(mode);
            modes.set_item(sdk::mode_name(mode), (m.ticks, m.entries))?;
        }
        d.set_item("modes", modes)?;
        let robot = self.robot()?;
        let timing = robot
            .part(path)
            .and_then(|part| stats.timing(part.channel).copied())
            .unwrap_or_default();
        d.set_item("received", timing.received)?;
        d.set_item("lost", timing.lost)?;
        d.set_item("late_ms", timing.late_ms.to_vec())?;
        d.set_item("late_max_ms", f64::from(timing.late_max_us) * 1e-3)?;
        d.set_item("gap_max_ms", f64::from(timing.gap_max_us) * 1e-3)?;
        Ok(d)
    }

    /// Detaches: the edges and publishers go, the host drops the parts.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let keeper = self.keeper.lock().ok().and_then(|mut k| k.take());
        let taken = self.parting.close(&self.robot);
        block_on(py, async move {
            if let Some(keeper) = keeper {
                // Until it has ended it may still hold the robot, which then would not detach.
                keeper.abort();
                let _ = keeper.await;
            }
            if let Some(robot) = taken {
                sdk::close_robot(robot).await.map_err(session_err)?;
            }
            self.session.close().await.map_err(session_err)
        })
    }
}

/// What the robot does this control tick.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(module = "rlmesh._rlmesh", name = "V2Due", frozen)]
pub struct PyDue {
    /// The part the tick concerns.
    #[pyo3(get)]
    path: String,
    /// `driving`, `hold`, `safe`, `estop` or `idle`.
    #[pyo3(get)]
    mode: &'static str,
    fields: Option<Py<PyDict>>,
    /// The declared safe behaviour to run now, or `None`.
    #[pyo3(get)]
    safe: Option<String>,
    /// `(group, from_path, to_path)` on the tick a handover starts.
    #[pyo3(get)]
    handover: Option<(String, String, String)>,
    /// The lease token of the chunk the command came from.
    #[pyo3(get)]
    lease_token: Option<u64>,
    /// That chunk's seq under its token.
    #[pyo3(get)]
    chunk_seq: Option<u64>,
    /// The command's index in that chunk.
    #[pyo3(get)]
    index: Option<u32>,
    /// When the edge received the chunk (this robot's clock).
    #[pyo3(get)]
    received_ns: Option<i64>,
    /// When this command's slot starts (this robot's clock).
    #[pyo3(get)]
    slot_ns: Option<i64>,
    /// The inputs the chunk was computed from: `(path, seq_first,
    /// seq_last)`, with this robot's paths.
    #[pyo3(get)]
    based_on: Vec<(String, u64, u64)>,
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyDue {
    /// The command fields by name (validated and clamped), or `None`.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "builtins.dict[builtins.str, Tensor] | None", imports = ("builtins")))]
    fn fields(&self, py: Python<'_>) -> Option<Py<PyDict>> {
        self.fields.as_ref().map(|f| f.clone_ref(py))
    }
}

impl PyDue {
    fn new(py: Python<'_>, robot: &Robot, due: Due) -> PyResult<Self> {
        let fields = match sdk::due_fields(robot, &due).map_err(SessionException::new_err)? {
            Some(fields) => {
                let d = PyDict::new(py);
                for (name, tensor) in fields {
                    d.set_item(name, tensor_to_py(py, tensor)?)?;
                }
                Some(d.unbind())
            }
            None => None,
        };
        let based_on = sdk::due_based_on(robot, &due);
        Ok(Self::of(due, fields, based_on))
    }

    fn of(due: Due, fields: Option<Py<PyDict>>, based_on: Vec<(String, u64, u64)>) -> Self {
        let Due {
            path,
            mode,
            action,
            safe,
            handover,
        } = due;
        let chunk = action.as_ref().map(|a| &a.chunk);
        Self {
            mode: sdk::mode_name(mode),
            fields,
            safe: safe.map(|s| s.to_string()),
            handover: handover.map(|h| (h.group, h.from, h.to)),
            lease_token: chunk.map(|c| c.lease_token.0),
            chunk_seq: chunk.map(|c| c.seq),
            index: action.as_ref().map(|a| a.index),
            received_ns: chunk.map(|c| c.receive_ns),
            slot_ns: action.as_ref().map(|a| a.slot_ns),
            based_on,
            path,
        }
    }
}
