use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use rlmesh::realtime::{self, BoundController, LockstepController, LockstepRunError, RunSettings};
use rlmesh_session::address::LEASE_GRACE;
use rlmesh_session::sdk::{self, BindControllerError, BindOptions, EmbeddedHost};
use rlmesh_session::spec::ControllerSpec;
use rlmesh_session::spec::apply::Value;
use rlmesh_session::wire::RobotClock;
use rlmesh_session::{
    Controller, ControllerError, Observation, Predictor, Resume, RunError, RunEvent, RunMode, Sent,
    SkipReason, Step,
};

use super::array::sample_from_py;
use super::errors::{
    BindingRefused, SessionException, bind_controller_err, lockstep_err, lost_err, observe_err,
    realtime_bind_err, send_err, session_err,
};
use super::observation::PyObservation;
use super::stats::{health_dict, held_list, lockstep_stats};
use super::values::{part_dict, value_to_py, values_from_py};
use super::{block_on, limit, place, priority, timeout};
use crate::client::check_signals;

struct PyPredictor<'a> {
    predict: &'a Py<PyAny>,
    on_step: Option<&'a Py<PyAny>>,
}

impl Predictor for PyPredictor<'_> {
    type Error = PyErr;

    fn predict(
        &mut self,
        observation: Observation,
        snapshot_ns: i64,
    ) -> Result<Vec<(String, Value)>, PyErr> {
        Python::attach(|py| {
            let observation = Py::new(py, PyObservation::new(py, observation, snapshot_ns)?)?;
            let output = self.predict.call1(py, (observation,))?;
            values_from_py(output.bind(py))
        })
    }

    fn idle(&mut self) -> Result<(), PyErr> {
        check_signals()
    }

    fn step(&mut self, step: &Step) -> Result<(), PyErr> {
        let Some(on_step) = self.on_step else {
            return Ok(());
        };
        Python::attach(|py| {
            let d = PyDict::new(py);
            d.set_item("shadow", step.shadow)?;
            d.set_item("time_ns", step.snapshot_ns)?;
            let (actions, parts, seqs) = (PyDict::new(py), PyDict::new(py), PyDict::new(py));
            for action in &step.actions {
                let value = action
                    .actions()
                    .map(|value| value_to_py(py, value))
                    .transpose()?;
                actions.set_item(&action.entry, value)?;
                parts.set_item(&action.entry, action.part.as_deref())?;
                seqs.set_item(&action.entry, action.seq)?;
            }
            d.set_item("actions", actions)?;
            d.set_item("parts", parts)?;
            d.set_item("seqs", seqs)?;
            on_step.call1(py, (d,)).map(drop)
        })
    }
}

#[derive(Clone)]
enum Driving {
    Wall(Arc<Controller>),
    Lockstep(Arc<LockstepController>),
}

/// A controller bound to a robot: inputs, leases, chunks and the run loop, on
/// the robot's clock.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(module = "rlmesh._rlmesh", name = "V2Controller", frozen)]
pub struct PyController {
    name: String,
    controller: Mutex<Option<Driving>>,
    /// The parts it publishes (annotations), when it declared any.
    published: Option<Arc<rlmesh_session::edge::Published>>,
    session: Option<EmbeddedHost>,
}

impl PyController {
    fn bound(&self) -> PyResult<Driving> {
        self.controller
            .lock()
            .ok()
            .and_then(|c| c.clone())
            .ok_or_else(|| SessionException::new_err(format!("controller {} is closed", self.name)))
    }

    fn controller(&self) -> PyResult<Arc<Controller>> {
        match self.bound()? {
            Driving::Wall(controller) => Ok(controller),
            Driving::Lockstep(controller) => Err(SessionException::new_err(format!(
                "controller {} drives robot {}, which runs in lockstep: this call is for \
                 wall-clock robots (run() steps a lockstep robot, its lease held for it)",
                self.name,
                controller.robot()
            ))),
        }
    }

    fn binding(&self) -> PyResult<Arc<rlmesh_session::spec::bind::Binding>> {
        Ok(match self.bound()? {
            Driving::Wall(controller) => controller.binding(),
            Driving::Lockstep(controller) => controller.binding(),
        })
    }
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyController {
    /// Attaches as `name` at `priority`, waits for `robot`'s parts, binds
    /// `spec_json` (the controller spec) with the run-time options, and
    /// declares the binding. With `publishes_json` (an authored map of
    /// parts, none commandable) it also declares those parts under its own
    /// name, to publish annotations. Raises `BindingRefused` with the
    /// binder's refuse-and-explain text. `timeout_s` bounds the join and the
    /// bind; `wait_timeout_s` the later `acquire` and hand-back waits
    /// (`None`: no limit).
    #[new]
    #[pyo3(signature = (
        address, name, spec_json, robot, *, priority="model", under=None,
        at=BTreeMap::new(), positional=Vec::new(), allow=Vec::new(),
        captures=BTreeMap::new(), timeout_s=Some(10.0), wait_timeout_s=Some(10.0), publishes_json=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        address: &str,
        name: &str,
        spec_json: &str,
        robot: Option<&str>,
        priority: &str,
        under: Option<&str>,
        at: BTreeMap<String, String>,
        positional: Vec<String>,
        allow: Vec<String>,
        captures: BTreeMap<String, String>,
        timeout_s: Option<f64>,
        wait_timeout_s: Option<f64>,
        publishes_json: Option<&str>,
    ) -> PyResult<Self> {
        // An env of this process (served by `bind(env)`) is reached without a session host.
        let (session, address) = match robot {
            Some(robot) if rlmesh::lockstep::pair::env_here(address, robot) => {
                let joined = rlmesh_session::address::Address::session(address)
                    .and_then(|address| address.joining())
                    .map_err(super::address_err)?;
                (None, joined)
            }
            _ => {
                let session = place(py, address, LEASE_GRACE, false)?;
                let address = session.address().clone();
                (Some(session), address)
            }
        };
        let wait = limit(timeout_s)?;
        let later = limit(wait_timeout_s)?;
        let class = self::priority(priority)?;
        let options = BindOptions {
            name,
            robot,
            under,
            at: at.into_iter().collect(),
            positional: &positional,
            allow: &allow,
            captures: captures.into_iter().collect(),
        }
        .run_options()
        .map_err(|why| BindingRefused::new_err(format!("binding refused: {why}")))?;
        let spec = ControllerSpec::parse(spec_json)
            .map_err(|why| BindingRefused::new_err(format!("binding refused: {name}: {why}")))?;
        let (bound, published) = block_on(py, async move {
            let Some(publishes) = publishes_json else {
                let bound = realtime::bind(&address, name, &spec, &options, class, wait)
                    .await
                    .map_err(realtime_bind_err)?;
                return Ok((bound, None));
            };
            match sdk::bind_built_controller(
                &address,
                name,
                &spec,
                Some(publishes),
                &options,
                class,
                wait,
            )
            .await
            {
                Ok((controller, published)) => {
                    Ok((BoundController::Wall(controller), published.map(Arc::new)))
                }
                Err(BindControllerError::Controller(ControllerError::Lockstep(robot))) => {
                    Err(BindingRefused::new_err(format!(
                        "binding refused: robot {robot} runs in lockstep, and a controller that \
                         publishes (publishes=) runs on the wall clock only"
                    )))
                }
                Err(err) => Err(bind_controller_err(err)),
            }
        })?;
        let bound = match bound {
            BoundController::Wall(mut controller) => {
                controller.set_wait_timeout(later);
                Driving::Wall(Arc::new(controller))
            }
            BoundController::Lockstep(controller) => Driving::Lockstep(Arc::new(controller)),
        };
        Ok(Self {
            name: name.to_string(),
            controller: Mutex::new(Some(bound)),
            published,
            session,
        })
    }

    /// The parts this controller publishes, as the host normalised them, in
    /// authored order (none without `publishes_json`).
    #[gen_stub(override_return_type(type_repr = "builtins.list[builtins.dict[builtins.str, typing.Any]]", imports = ("builtins", "typing")))]
    fn published_parts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let parts = self
            .published
            .iter()
            .flat_map(|p| p.parts())
            .map(|p| part_dict(py, p))
            .collect::<PyResult<Vec<_>>>()?;
        PyList::new(py, parts)
    }

    /// Publishes one sample of one of this controller's own parts from its
    /// fields' values in declaration order, as `V2Robot.publish` takes them,
    /// captured at `capture_ns` (`time.monotonic_ns()`; now by default).
    /// Returns the sample's seq, or `None` when coalesced.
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
        let published = self.published.clone().ok_or_else(|| {
            PyValueError::new_err(format!(
                "controller {} publishes nothing: pass publishes= to Controller",
                self.name
            ))
        })?;
        let part = published.part(path).ok_or_else(|| {
            PyValueError::new_err(format!("controller {} has no part {path}", self.name))
        })?;
        let owned = sample_from_py(path, part, &fields)?;
        let controller = self.controller()?;
        let capture = capture_ns.unwrap_or_else(|| controller.participant().clock().now_ns());
        py.detach(move || sdk::publish(&published, path, capture, owned))
            .map_err(session_err)
    }

    /// The controller's participant id.
    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    /// The bound robot's clock: `wall`, or `lockstep` (one robot that
    /// declared it).
    #[getter]
    fn clock(&self) -> PyResult<&'static str> {
        Ok(match self.bound()? {
            Driving::Wall(_) => "wall",
            Driving::Lockstep(_) => "lockstep",
        })
    }

    /// The binding table, for people to read.
    #[getter]
    fn table(&self) -> PyResult<String> {
        Ok(self.binding()?.table())
    }

    /// The binding table as canonical JSON (what the fingerprint is over).
    #[getter]
    fn table_json(&self) -> PyResult<String> {
        Ok(self.binding()?.table_text())
    }

    /// The binding fingerprint, 16 hex digits.
    #[getter]
    fn fingerprint(&self) -> PyResult<String> {
        Ok(self.binding()?.fingerprint.to_string())
    }

    /// Warnings the binder accepted the binding with.
    #[getter]
    fn warnings(&self) -> PyResult<Vec<String>> {
        Ok(self.binding()?.warnings.clone())
    }

    /// The replan rate R.
    #[getter]
    fn replan_hz(&self) -> PyResult<f64> {
        Ok(self.binding()?.replan_hz)
    }

    /// Each bound action: `(entry, part path or None, chunk)`.
    fn actions(&self) -> PyResult<Vec<(String, Option<String>, u32)>> {
        Ok(self
            .binding()?
            .actions
            .iter()
            .map(|a| {
                (
                    a.entry.clone(),
                    a.part.as_ref().map(|p| p.path.to_string()),
                    a.chunk,
                )
            })
            .collect())
    }

    /// A controller start now. Raises `StartSkipped` when an input is missing,
    /// stale (without `allow: hold`) or has a window gap.
    fn observe(&self, py: Python<'_>) -> PyResult<PyObservation> {
        let controller = self.controller()?;
        let (observation, at) = py.detach(|| controller.observe()).map_err(observe_err)?;
        PyObservation::new(py, observation, at)
    }

    /// Sends one chunk per action entry, computed from `observation`:
    /// `values` maps each action to an array or a dict of arrays,
    /// `[chunk, ...]`, each of its own dtype. Returns each entry's chunk
    /// seq, or `None` without the lease (or for a dropped entry).
    fn send(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "dict[builtins.str, typing.Any]", imports = ("builtins", "typing")))]
        values: &Bound<'_, PyAny>,
        observation: &PyObservation,
    ) -> PyResult<BTreeMap<String, Option<u64>>> {
        let controller = self.controller()?;
        let values = values_from_py(values)?;
        let based_on = observation.meta.based_on.clone();
        let at = observation.time_ns;
        let sent = py
            .detach(|| controller.send(&values, &based_on, at))
            .map_err(send_err)?;
        Ok(sent
            .into_iter()
            .map(|(entry, outcome)| {
                let seq = match outcome {
                    Sent::Seq(seq) => Some(seq),
                    Sent::NoLease | Sent::Dropped => None,
                };
                (entry, seq)
            })
            .collect())
    }

    /// Takes the binding's leases now, preempting a lower class; from then
    /// on they are kept. Returns `(robot:path, token)` per part. Raises
    /// `SessionRefused` (`LEASE_BUSY`, `GROUP_BUSY`, `NOT_READY`, ...) when
    /// they cannot be granted.
    fn acquire(&self, py: Python<'_>) -> PyResult<Vec<(String, u64)>> {
        let controller = self.controller()?;
        let leases = block_on(py, {
            let controller = controller.clone();
            async move { controller.acquire().await.map_err(session_err) }
        })?;
        Ok(leases
            .iter()
            .map(|l| {
                let path = controller
                    .participant()
                    .part_by_id(l.channel)
                    .map_or_else(|_| l.channel.to_string(), |p| p.qualified());
                (path, l.token.0)
            })
            .collect())
    }

    /// Gives the leases back; they are not re-requested until `acquire` or
    /// `run`. With `to` (a class: `model`), hands them back to the controller
    /// of that class they took the parts from, which resumes them, and
    /// waits for it to hold them again: returns one dict per controller, with
    /// `to`, `parts` (`robot:path`) and `taken`. Raises `SessionRefused`
    /// when they cannot be handed back, with nothing released.
    #[pyo3(signature = (to=None))]
    #[gen_stub(override_return_type(type_repr = "builtins.list[builtins.dict[builtins.str, typing.Any]] | None", imports = ("builtins", "typing")))]
    fn release<'py>(
        &self,
        py: Python<'py>,
        to: Option<&str>,
    ) -> PyResult<Option<Bound<'py, PyList>>> {
        let controller = self.controller()?;
        let Some(to) = to else {
            block_on(py, async move {
                controller.release().await.map_err(session_err)
            })?;
            return Ok(None);
        };
        let class = self::priority(to)?;
        let backs = block_on(py, async move {
            controller.release_to(class).await.map_err(session_err)
        })?;
        let list = PyList::empty(py);
        for back in backs {
            let d = PyDict::new(py);
            d.set_item("to", back.to.as_str())?;
            d.set_item("parts", back.parts)?;
            d.set_item("taken", back.taken)?;
            list.append(d)?;
        }
        Ok(Some(list))
    }

    /// Every robot held until re-armed by name, as dicts with `robot`,
    /// `reason`, `detail`, `at_ns` (session time) and `message`.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "builtins.list[builtins.dict[builtins.str, typing.Any]]", imports = ("builtins", "typing")))]
    fn held<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        match self.bound()? {
            Driving::Wall(controller) => {
                held_list(py, controller.participant().authority().as_ref())
            }
            Driving::Lockstep(_) => Ok(PyList::empty(py)),
        }
    }

    /// Whether this controller holds every lease its binding commands (a
    /// lockstep robot's, always: it is taken at bind).
    fn holds(&self) -> PyResult<bool> {
        Ok(match self.bound()? {
            Driving::Wall(controller) => controller.holds(),
            Driving::Lockstep(_) => true,
        })
    }

    /// Runs the controller on its robot's clock, on this thread.
    ///
    /// Wall clock: the loop until `stop()`, `duration_s` or a failure, calling
    /// `predict(observation)` at the replan rate with one inference in flight.
    /// `mode` is `command`, or `shadow` to predict without a lease and send
    /// nothing until it holds one. `resume` is `manual` (the default): a part a
    /// higher class took stays parked until `resume()`; or `auto`: it is asked
    /// for again once free. If the robot or the host is lost, it raises
    /// `SessionLost`.
    ///
    /// Lockstep: `episodes` episodes (default 1), each from a reset seeded from
    /// `seed` as a model run seeds it, one `predict` per chunk, until each ends
    /// or `stop()`. `duration_s`, `mode="shadow"` and `resume` raise
    /// `ValueError` here, as `episodes` and `seed` do on the wall clock.
    ///
    /// `on_step(step)` gets each completed start as a dict (`shadow`, `time_ns`,
    /// and per action entry its `actions` as the edge receives them, `parts`
    /// and chunk `seqs`). If `predict` or `on_step` raises, the leases are
    /// released and the exception propagates.
    #[pyo3(signature = (
        predict, duration_s=None, mode="command", on_step=None, resume=None, episodes=None,
        seed=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(
            type_repr = "collections.abc.Callable[[V2Observation], dict[builtins.str, typing.Any]]",
            imports = ("collections.abc", "builtins", "typing")
        ))]
        predict: Py<PyAny>,
        duration_s: Option<f64>,
        mode: &str,
        #[gen_stub(override_type(
            type_repr = "collections.abc.Callable[[dict[builtins.str, typing.Any]], None] | None",
            imports = ("collections.abc", "builtins", "typing")
        ))]
        on_step: Option<Py<PyAny>>,
        resume: Option<&str>,
        episodes: Option<u64>,
        seed: Option<i64>,
    ) -> PyResult<()> {
        let bound = self.bound()?;
        let mode = RunMode::from_name(mode).ok_or_else(|| {
            PyValueError::new_err(format!("mode {mode:?}: \"command\" or \"shadow\""))
        })?;
        let resume = resume
            .map(|name| {
                Resume::from_name(name).ok_or_else(|| {
                    PyValueError::new_err(format!("resume {name:?}: \"manual\" or \"auto\""))
                })
            })
            .transpose()?;
        let settings = RunSettings {
            duration: duration_s.map(timeout).transpose()?,
            mode,
            resume,
            episodes,
            seed,
        };
        let clock = match &bound {
            Driving::Wall(_) => RobotClock::Wall,
            Driving::Lockstep(_) => RobotClock::Lockstep,
        };
        settings.check(clock).map_err(PyValueError::new_err)?;
        let mut predictor = PyPredictor {
            predict: &predict,
            on_step: on_step.as_ref(),
        };
        let controller = match bound {
            Driving::Wall(controller) => controller,
            Driving::Lockstep(controller) => {
                return match py.detach(|| controller.run(&mut predictor, &settings)) {
                    Ok(_) => Ok(()),
                    Err(LockstepRunError::Predict(err)) => Err(err),
                    Err(LockstepRunError::Settings(why)) => Err(PyValueError::new_err(why)),
                    Err(LockstepRunError::Robot(err)) => Err(lockstep_err(err)),
                };
            }
        };
        let result = py.detach(|| controller.run(&mut predictor, settings.wall()));
        match result {
            Ok(()) => Ok(()),
            Err(RunError::Predict(err)) => Err(err),
            Err(RunError::Send(err)) => Err(send_err(err)),
            Err(err @ RunError::Lost(_)) => Err(lost_err(&err)),
            Err(RunError::Rebind(why)) => Err(Python::attach(|py| {
                let err = BindingRefused::new_err(why);
                match err
                    .value(py)
                    .setattr("problems", Vec::<(String, String, String)>::new())
                {
                    Ok(()) => err,
                    Err(set) => set,
                }
            })),
        }
    }

    /// Asks a `run` in progress to return.
    fn stop(&self) -> PyResult<()> {
        match self.bound()? {
            Driving::Wall(controller) => controller.stop(),
            Driving::Lockstep(controller) => controller.stop(),
        }
        Ok(())
    }

    /// Hands the parts a higher class took back to this controller: they are
    /// asked for again (once their holder lets go). Returns them,
    /// `robot:path`.
    fn resume(&self) -> PyResult<Vec<String>> {
        Ok(self.controller()?.resume())
    }

    /// The session's live link health as the host last published it (once
    /// a second); with `wait`, the next publication. The first call
    /// subscribes and waits for one. See `Controller.health` for the fields.
    #[pyo3(signature = (wait=false, timeout_s=Some(10.0)))]
    #[gen_stub(override_return_type(type_repr = "builtins.dict[builtins.str, typing.Any]", imports = ("builtins", "typing")))]
    fn health<'py>(
        &self,
        py: Python<'py>,
        wait: bool,
        timeout_s: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let controller = self.controller()?;
        health_dict(py, controller.participant(), wait, timeout_s)
    }

    /// The run's counters, with its `clock`. Wall: starts, skips and
    /// completions, the input the starts are phased after (`aligned_to`,
    /// `phase_offset_ms`), and per input bound to a part its samples
    /// `received` and `lost` (`inputs`). Lockstep: starts, chunks and one
    /// dict per episode (`return`, `steps`, `terminated`, `truncated`).
    #[gen_stub(override_return_type(type_repr = "builtins.dict[builtins.str, typing.Any]", imports = ("builtins", "typing")))]
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let controller = match self.bound()? {
            Driving::Wall(controller) => controller,
            Driving::Lockstep(controller) => return lockstep_stats(py, &controller.stats()),
        };
        let stats = controller.stats();
        let d = PyDict::new(py);
        d.set_item("clock", "wall")?;
        d.set_item("aligned_to", controller.aligned_input())?;
        d.set_item(
            "phase_offset_ms",
            controller.phase_offset().as_secs_f64() * 1e3,
        )?;
        d.set_item("starts", stats.starts)?;
        d.set_item("completions", stats.completions)?;
        let skipped = PyDict::new(py);
        for reason in SkipReason::ALL {
            skipped.set_item(reason.name(), stats.skipped(reason))?;
        }
        d.set_item("skipped", skipped)?;
        d.set_item("chunks_sent", stats.chunks_sent)?;
        d.set_item("shadow_predictions", stats.shadow_predictions)?;
        d.set_item("send_errors", stats.send_errors)?;
        let ms = |d: Option<Duration>| d.map(|d| d.as_secs_f64() * 1e3);
        d.set_item("latency_p50_ms", ms(stats.latency_p50))?;
        d.set_item("latency_p99_ms", ms(stats.latency_p99))?;
        d.set_item("latency_max_ms", ms(stats.latency_max))?;
        d.set_item("drifting", stats.drifting)?;
        let refused: Vec<String> = controller
            .clock_refusals()
            .into_iter()
            .map(|(_, message)| message)
            .collect();
        d.set_item("clock_refused", refused)?;
        d.set_item("waiting", controller.waiting())?;
        let parked: Vec<String> = controller.parked().into_iter().map(|p| p.part).collect();
        d.set_item("parked", parked)?;
        let inputs = PyList::empty(py);
        for input in &stats.inputs {
            let row = PyDict::new(py);
            row.set_item("entry", &input.entry)?;
            row.set_item("part", &input.part)?;
            row.set_item("received", input.received)?;
            row.set_item("lost", input.lost)?;
            inputs.append(row)?;
        }
        d.set_item("inputs", inputs)?;
        Ok(d)
    }

    /// Takes the events reported so far (`rate_drift`, inference pending),
    /// oldest first, as dicts with a `kind` and a `message`.
    #[gen_stub(override_return_type(type_repr = "builtins.list[builtins.dict[builtins.str, typing.Any]]", imports = ("builtins", "typing")))]
    fn events<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let events = match self.bound()? {
            Driving::Wall(controller) => controller.drain_events(),
            Driving::Lockstep(_) => Vec::new(),
        };
        let list = PyList::empty(py);
        for event in events {
            let d = PyDict::new(py);
            d.set_item("message", event.to_string())?;
            match event {
                RunEvent::RateDrift {
                    measured_hz,
                    expected_hz,
                    cause,
                    drifting,
                } => {
                    d.set_item("kind", "rate_drift")?;
                    d.set_item("measured_hz", measured_hz)?;
                    d.set_item("expected_hz", expected_hz)?;
                    d.set_item("cause", cause)?;
                    d.set_item("drifting", drifting)?;
                }
                RunEvent::InferencePending { pending } => {
                    d.set_item("kind", "inference_pending")?;
                    d.set_item("pending_s", pending.as_secs_f64())?;
                }
                RunEvent::RobotHeld { .. } => d.set_item("kind", "robot_held")?,
                RunEvent::ClockRefused { .. } => d.set_item("kind", "clock_refused")?,
                RunEvent::WaitingToArm { .. } => d.set_item("kind", "waiting_to_arm")?,
                RunEvent::Shadowing { .. } => d.set_item("kind", "shadowing")?,
                RunEvent::Commanding { .. } => d.set_item("kind", "commanding")?,
                RunEvent::InputLost { part, .. } => {
                    d.set_item("kind", "input_lost")?;
                    d.set_item("part", part)?;
                }
                RunEvent::Rebound { parts, .. } => {
                    d.set_item("kind", "rebound")?;
                    d.set_item("parts", parts)?;
                }
                RunEvent::Parked { part, by, .. } => {
                    d.set_item("kind", "parked")?;
                    d.set_item("part", part)?;
                    d.set_item("by", by)?;
                }
                RunEvent::HandedBack { part, by, .. } => {
                    d.set_item("kind", "handed_back")?;
                    d.set_item("part", part)?;
                    d.set_item("by", by)?;
                }
            }
            list.append(d)?;
        }
        Ok(list)
    }

    /// Gives the leases back and detaches.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let taken = self.controller.lock().map(|mut c| c.take()).unwrap_or(None);
        block_on(py, async move {
            match taken {
                Some(Driving::Wall(controller)) => {
                    sdk::close_controller(controller)
                        .await
                        .map_err(session_err)?;
                }
                Some(Driving::Lockstep(controller)) => {
                    controller.stop();
                    controller.close().await;
                }
                None => {}
            }
            match &self.session {
                Some(session) => session.close().await.map_err(session_err),
                None => Ok(()),
            }
        })
    }
}
