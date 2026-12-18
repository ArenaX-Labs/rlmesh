use std::time::Duration;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
#[cfg(feature = "stub-gen")]
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use rlmesh::clock::{ClockKind, ClockSummary, Span};

/// Who advances a run's ticks, how often the model replans, and what lateness
/// costs. Pass one to :meth:`Model.run` as ``clock=``.
///
/// ``Clock.stepped()``: the runner advances the ticks and the world waits for
/// the model, so nothing is ever late. ``Clock.wall()``: the world advances the
/// ticks whether or not the model has answered. Each takes only the settings
/// its clock gives a meaning to.
///
/// ``replan_every`` and ``latency`` take ticks (an ``int``) or a time (a
/// string such as ``"100ms"`` or ``"0.1s"``, or a ``datetime.timedelta``). A
/// time is turned into ticks at the env's tick rate when the run connects,
/// and refused when the env declares none; an env declares its tick rate as
/// ``metadata["render_fps"]``.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(
    module = "rlmesh._rlmesh",
    name = "Clock",
    frozen,
    eq,
    hash,
    skip_from_py_object
)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct PyClock {
    pub(crate) clock: rlmesh::Clock,
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyClock {
    /// The stepped clock: the runner advances the ticks and the world waits
    /// for the model.
    ///
    /// ``replan_every`` is how many ticks run from each chunk before the
    /// model is asked again; unset, the model's own cadence (the one its
    /// ``load()`` chose, else its spec's ``timing.execution``), else 1.
    /// ``latency`` charges each chunk after an episode's first that many
    /// ticks: it is computed from the observation that many ticks before it
    /// takes effect, while the chunk before it plays. Unset, 0. It may not
    /// exceed ``replan_every``, nor equal it for a model that reads
    /// observation history. A run with a latency is not comparable to one
    /// without.
    #[staticmethod]
    #[pyo3(signature = (*, replan_every=None, latency=None))]
    fn stepped(
        #[gen_stub(override_type(
            type_repr = "int | str | datetime.timedelta | None",
            imports = ("datetime",)
        ))]
        replan_every: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(
            type_repr = "int | str | datetime.timedelta | None",
            imports = ("datetime",)
        ))]
        latency: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut stepped = rlmesh::Clock::stepped();
        if let Some(every) = replan_every {
            stepped = stepped.replan_every(span("replan_every", every)?);
        }
        if let Some(latency) = latency {
            stepped = stepped.latency(span("latency", latency)?);
        }
        Ok(Self {
            clock: stepped.into(),
        })
    }

    /// The wall clock: the world advances the ticks whether or not the model
    /// has answered, so latency is real and a chunk that arrives late loses
    /// its elapsed head. ``replan_every`` is how often a chunk starts.
    ///
    /// :meth:`Model.run` does not run it yet: a wall-clock robot runs through
    /// :class:`rlmesh.realtime.Controller`, an opt-in preview.
    #[staticmethod]
    #[pyo3(signature = (*, replan_every=None))]
    fn wall(
        #[gen_stub(override_type(
            type_repr = "int | str | datetime.timedelta | None",
            imports = ("datetime",)
        ))]
        replan_every: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut wall = rlmesh::Clock::wall();
        if let Some(every) = replan_every {
            wall = wall.replan_every(span("replan_every", every)?);
        }
        Ok(Self { clock: wall.into() })
    }

    /// ``"stepped"`` or ``"wall"``.
    #[getter]
    fn name(&self) -> &'static str {
        self.clock.name()
    }

    fn __repr__(&self) -> String {
        self.clock.to_string()
    }
}

fn span(name: &str, value: &Bound<'_, PyAny>) -> PyResult<Span> {
    if value.is_instance_of::<pyo3::types::PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{name} takes ticks (an int) or a time (\"100ms\" or a timedelta), got a bool"
        )));
    }
    if let Ok(ticks) = value.extract::<i128>() {
        return u32::try_from(ticks).map(Span::Ticks).map_err(|_| {
            PyValueError::new_err(format!(
                "{name} must be between 0 and {} ticks, got {ticks}",
                u32::MAX
            ))
        });
    }
    if let Ok(text) = value.extract::<String>() {
        return text
            .parse::<Span>()
            .map_err(|err| PyValueError::new_err(format!("{name}: {err}")));
    }
    if let Ok(time) = value.extract::<Duration>() {
        return Ok(Span::Time(time));
    }
    if value.is_instance_of::<pyo3::types::PyDelta>() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a time of at least 0, got {}",
            value.repr()?
        )));
    }
    Err(PyTypeError::new_err(format!(
        "{name} takes ticks (an int) or a time (\"100ms\" or a timedelta), got {}",
        value.get_type().name()?
    )))
}

/// The clock a run followed, resolved against its env and model:
/// ``print(result.clock)`` shows its tick rate, replan cadence, latency and
/// what lateness costs.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(module = "rlmesh._rlmesh", name = "ClockSummary", frozen)]
pub struct PyClockSummary {
    pub(crate) summary: ClockSummary,
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[pymethods]
impl PyClockSummary {
    /// Which clock the run followed: ``"stepped"`` or ``"wall"``.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.summary.kind {
            ClockKind::Stepped => "stepped",
            ClockKind::Wall => "wall",
        }
    }

    /// The env's tick rate in ticks per second, or ``None`` when it declares
    /// none.
    #[getter]
    fn tick_hz(&self) -> Option<f64> {
        self.summary.tick_hz
    }

    /// Ticks between replans: the actions run from each chunk.
    #[getter]
    fn replan_every(&self) -> u32 {
        self.summary.replan_every
    }

    /// The model's declared chunk length, or ``None`` when it declares none.
    #[getter]
    fn model_chunk(&self) -> Option<u32> {
        self.summary.model_chunk
    }

    /// The env's chunk, in ticks.
    #[getter]
    fn env_chunk(&self) -> u32 {
        self.summary.env_chunk
    }

    /// Ticks each chunk after an episode's first was charged.
    #[getter]
    fn latency(&self) -> u32 {
        self.summary.latency
    }

    fn __str__(&self) -> String {
        self.summary.to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "ClockSummary(kind={:?}, tick_hz={}, replan_every={}, model_chunk={}, \
             env_chunk={}, latency={})",
            self.kind(),
            self.summary
                .tick_hz
                .map_or_else(|| "None".to_string(), |hz| format!("{hz:?}")),
            self.summary.replan_every,
            self.summary
                .model_chunk
                .map_or_else(|| "None".to_string(), |chunk| chunk.to_string()),
            self.summary.env_chunk,
            self.summary.latency
        )
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .cast::<PyClockSummary>()
            .is_ok_and(|other| other.get().summary == self.summary)
    }
}
