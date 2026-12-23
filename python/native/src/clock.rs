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
/// string such as ``"100ms"`` or ``"0.1s"``, or a ``datetime.timedelta``).
/// Ticks always work. A time is turned into ticks at the env's tick rate, its
/// step rate: the env declares it as ``metadata[rlmesh.ENV_TICK_HZ_KEY]``
/// (``tick_hz`` on an :class:`~rlmesh.EnvFactory`), or the clock gives it as
/// ``tick_hz`` for an env that declares none. A display rate such as
/// Gymnasium's ``render_fps`` is not it.
///
/// ``Clock.wall`` is experimental: :meth:`Model.run` drives a robot on it, at
/// the robot's address.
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
    /// takes effect, while the chunk before it plays. Unset, 0. It starts
    /// with the action meant for the tick it starts on, as on the wall
    /// clock: its first ``latency`` actions are dropped, because the chunk
    /// before it played those ticks. So a chunk needs ``latency +
    /// replan_every`` actions. A declared ``native_chunk`` that is shorter
    /// is refused; an undeclared one replans early. A model that
    /// returns one action at a time has none for a later tick, so that
    /// action plays late. A latency may not exceed ``replan_every``, nor
    /// equal it for a model that reads observation history. A run with a
    /// latency is not comparable to one without. ``tick_hz`` is the env's
    /// step rate, in steps per second, for an env that declares none: a run
    /// refuses one that contradicts the env's.
    #[staticmethod]
    #[pyo3(signature = (*, replan_every=None, latency=None, tick_hz=None))]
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
        tick_hz: Option<f64>,
    ) -> PyResult<Self> {
        let mut stepped = rlmesh::Clock::stepped();
        if let Some(hz) = tick_hz {
            stepped = stepped.tick_hz(rate(hz)?);
        }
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
    /// its elapsed head. :meth:`Model.run` drives a robot on it, at the
    /// robot's address.
    ///
    /// ``tick_hz`` is the rate the model was trained to act at, in actions per
    /// second: each chunk's actions are that far apart. Unset, ``tick_hz`` in
    /// the :class:`~rlmesh.adapters.Timing` of the model's spec. A run with
    /// neither is refused. ``replan_every`` is how often a chunk starts, in ticks or a time; unset, the model's own
    /// cadence, else every tick. ``max_age`` is the oldest input a start
    /// takes: a start with an older one among the inputs the model reads is
    /// skipped and counted as ``stale_input``. A part that
    /// declares a shorter bound of its own keeps it. Unset, each part's own
    /// bound, else three of its sample periods. A text never goes stale. A
    /// start before an input's first sample is skipped and counted as
    /// ``waiting_for``, with or without a bound.
    ///
    /// Experimental.
    #[staticmethod]
    #[pyo3(signature = (*, replan_every=None, tick_hz=None, max_age=None))]
    fn wall(
        #[gen_stub(override_type(
            type_repr = "int | str | datetime.timedelta | None",
            imports = ("datetime",)
        ))]
        replan_every: Option<&Bound<'_, PyAny>>,
        tick_hz: Option<f64>,
        #[gen_stub(override_type(
            type_repr = "str | datetime.timedelta | None",
            imports = ("datetime",)
        ))]
        max_age: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut wall = rlmesh::Clock::wall();
        if let Some(hz) = tick_hz {
            wall = wall.tick_hz(rate(hz)?);
        }
        if let Some(every) = replan_every {
            wall = wall.replan_every(span("replan_every", every)?);
        }
        if let Some(age) = max_age {
            match span("max_age", age)? {
                Span::Time(age) if !age.is_zero() => wall = wall.max_age(age),
                _ => {
                    return Err(PyValueError::new_err(
                        "max_age takes a time above 0 (\"200ms\" or a timedelta), not ticks",
                    ));
                }
            }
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

fn rate(tick_hz: f64) -> PyResult<f64> {
    if tick_hz.is_finite() && tick_hz > 0.0 {
        Ok(tick_hz)
    } else {
        Err(PyValueError::new_err(format!(
            "tick_hz must be a positive number of steps per second, got {tick_hz}"
        )))
    }
}

/// `Model.bind`'s `replan_every`: ticks, refused as [`span`] refuses what it is not.
pub(crate) fn bind_ticks(value: &Bound<'_, PyAny>) -> PyResult<u32> {
    let out_of_range = |shown: String| {
        PyValueError::new_err(format!(
            "replan_every must be between 1 and {} ticks, got {shown}",
            rlmesh::binding::runtime::MAX_REPLAN_EVERY
        ))
    };
    if !value.is_instance_of::<pyo3::types::PyBool>()
        && let Ok(ticks) = value.extract::<i128>()
        && u32::try_from(ticks).is_err()
    {
        return Err(out_of_range(ticks.to_string()));
    }
    match span("replan_every", value)? {
        Span::Ticks(ticks) => Ok(ticks),
        Span::Time(_) => Err(PyTypeError::new_err(
            "Model.bind takes replan_every in ticks (an int): a binding has no tick rate to \
             turn a time into ticks",
        )),
    }
}

/// A time as a run setting takes it: seconds, a time with its unit or a timedelta.
pub(crate) fn duration(name: &str, value: &Bound<'_, PyAny>) -> PyResult<Duration> {
    let number = value.extract::<f64>().ok();
    let time = match number {
        Some(seconds) => Duration::try_from_secs_f64(seconds).ok(),
        None => match value.extract::<String>().map(|text| text.parse::<Span>()) {
            Ok(Ok(Span::Time(time))) => Some(time),
            Ok(_) => None,
            Err(_) => value.extract::<Duration>().ok(),
        },
    };
    time.filter(|time| !time.is_zero()).ok_or_else(|| {
        PyValueError::new_err(format!(
            "{name} is a time above 0: seconds (60), a time with its unit (\"500ms\") or a \
             timedelta, got {}",
            value
                .repr()
                .map_or_else(|_| "?".into(), |text| text.to_string())
        ))
    })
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

/// How a run's routes took their env's ticks: whether they could play
/// chunks of them and, if not, why; and what they did. ``str()`` gives a
/// line for people.
#[cfg_attr(feature = "stub-gen", gen_stub_pyclass)]
#[pyclass(module = "rlmesh._rlmesh", name = "EnvTransport", frozen)]
pub struct PyEnvTransport {
    transport: rlmesh::clock::EnvTransport,
}

#[cfg_attr(feature = "stub-gen", gen_stub_pymethods)]
#[pymethods]
impl PyEnvTransport {
    /// ``"plays"`` when the routes could play chunks, ``"per_tick"`` when
    /// they took one request per tick (see :attr:`reason`), ``"mixed"`` when
    /// merged routes went different ways.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.transport.kind {
            rlmesh::clock::TransportKind::Plays => "plays",
            rlmesh::clock::TransportKind::PerTick(_) => "per_tick",
            _ => "mixed",
        }
    }

    /// Why the routes took one request per tick: ``"switch"``,
    /// ``"env_cannot_play"``, ``"replans_every_tick"``, ``"undeclared"``,
    /// ``"reaches_env"``, ``"transforms_actions"``, ``"time_cap"`` or
    /// ``"unseeded"``; ``None`` unless :attr:`kind` is ``"per_tick"``.
    #[getter]
    fn reason(&self) -> Option<&'static str> {
        self.transport.reason().map(|why| why.code())
    }

    /// The plays sent.
    #[getter]
    fn plays(&self) -> u64 {
        self.transport.plays
    }

    /// The ticks plays carried that the run applied.
    #[getter]
    fn played_ticks(&self) -> u64 {
        self.transport.played_ticks
    }

    /// The ticks sent one request each.
    #[getter]
    fn stepped_ticks(&self) -> u64 {
        self.transport.stepped_ticks
    }

    fn __str__(&self) -> String {
        self.transport.to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "EnvTransport(kind={:?}, reason={:?}, plays={}, played_ticks={}, stepped_ticks={})",
            self.kind(),
            self.reason(),
            self.transport.plays,
            self.transport.played_ticks,
            self.transport.stepped_ticks
        )
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .cast::<PyEnvTransport>()
            .is_ok_and(|other| other.get().transport == self.transport)
    }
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

    /// The tick rate in ticks per second, or ``None`` when the env declares
    /// none and the clock gives none.
    #[getter]
    fn tick_hz(&self) -> Option<f64> {
        self.summary.tick_hz
    }

    /// ``True`` when the clock gave the tick rate (``tick_hz``), rather than
    /// the env or the model's spec.
    #[getter]
    fn tick_hz_given(&self) -> bool {
        self.summary.tick_hz_given
    }

    /// Why the run followed other settings than the clock asked for (a model
    /// with no ``predict_chunk`` replans every tick), or how merged runs'
    /// clocks differ; ``None`` otherwise.
    #[getter]
    fn note(&self) -> Option<String> {
        self.summary.note.clone()
    }

    /// Ticks between replans, as the run followed them: the actions run from
    /// each chunk.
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

    /// Ticks each chunk after an episode's first was charged, as the run
    /// followed them.
    #[getter]
    fn latency(&self) -> u32 {
        self.summary.latency
    }

    /// How the env took the run's ticks (:class:`EnvTransport`); ``None``
    /// when the run never reached its first reset.
    #[getter]
    fn transport(&self) -> Option<PyEnvTransport> {
        self.summary
            .transport
            .map(|transport| PyEnvTransport { transport })
    }

    fn __str__(&self) -> String {
        self.summary.to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "ClockSummary(kind={:?}, tick_hz={}, replan_every={}, model_chunk={}, \
             env_chunk={}, latency={}, note={})",
            self.kind(),
            self.summary
                .tick_hz
                .map_or_else(|| "None".to_string(), |hz| format!("{hz:?}")),
            self.summary.replan_every,
            self.summary
                .model_chunk
                .map_or_else(|| "None".to_string(), |chunk| chunk.to_string()),
            self.summary.env_chunk,
            self.summary.latency,
            self.summary
                .note
                .as_ref()
                .map_or_else(|| "None".to_string(), |note| format!("{note:?}"))
        )
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .cast::<PyClockSummary>()
            .is_ok_and(|other| other.get().summary == self.summary)
    }
}

/// The clock of several results merged into one: theirs when every result
/// followed the same clock, else the first's with a note naming each.
#[cfg_attr(
    feature = "stub-gen",
    pyo3_stub_gen::derive::gen_stub_pyfunction(module = "rlmesh._rlmesh")
)]
#[pyfunction]
pub(crate) fn merge_clocks(
    py: Python<'_>,
    clocks: Vec<Option<Py<PyClockSummary>>>,
) -> PyResult<Option<Py<PyClockSummary>>> {
    let summaries: Vec<Option<ClockSummary>> = clocks
        .iter()
        .map(|clock| clock.as_ref().map(|clock| clock.get().summary.clone()))
        .collect();
    rlmesh::clock::merge_clocks(summaries.iter().map(Option::as_ref))
        .map(|summary| Py::new(py, PyClockSummary { summary }))
        .transpose()
}
