//! Who advances a run's ticks, how often the model replans, and what lateness costs.
//!
//! A run follows one [`Clock`]:
//!
//! - [`Clock::stepped`]: the runner advances the ticks and the world waits for the model, so
//!   nothing is ever late. A latency charges each chunk after an episode's first a fixed number
//!   of ticks: it is computed from the observation that many ticks before it takes effect,
//!   while the chunk before it plays.
//! - [`Clock::wall`]: the world advances the ticks whether or not the model has answered, and
//!   latency is real.
//!
//! `replan_every` and `latency` take ticks or a time ([`Span`]). A time is resolved to ticks at
//! the env's tick rate when the run connects, and refused when the env declares none. An env
//! declares its tick rate as Gymnasium's `metadata["render_fps"]`.
//!
//! ```
//! use std::time::Duration;
//! use rlmesh::{Clock, RunOptions};
//!
//! let options = RunOptions {
//!     clock: Clock::stepped().replan_every(8).latency(2).into(),
//!     episodes: Some(20),
//!     ..Default::default()
//! };
//! # let _ = options;
//! let wall: Clock = Clock::wall().replan_every(Duration::from_millis(100)).into();
//! # let _ = wall;
//! ```

use std::fmt;
use std::time::Duration;

use rlmesh_protocol::chunk_schedule::ChunkSchedule;

use crate::{Error, Result};

/// The env metadata key an env declares its tick rate under, in ticks per second.
pub const TICK_RATE_KEY: &str = "render_fps";

/// A stretch of a run's time: a count of ticks, or a time resolved to ticks at the env's tick
/// rate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Span {
    /// This many ticks.
    Ticks(u32),
    /// This long, resolved to a whole number of ticks at the env's tick rate.
    Time(Duration),
}

impl From<u32> for Span {
    fn from(ticks: u32) -> Self {
        Self::Ticks(ticks)
    }
}

impl From<Duration> for Span {
    fn from(time: Duration) -> Self {
        Self::Time(time)
    }
}

impl std::str::FromStr for Span {
    type Err = Error;

    /// Parses ticks (`"8"`) or a time with its unit (`"100ms"`, `"0.1s"`, `"500us"`).
    fn from_str(text: &str) -> Result<Self> {
        let text = text.trim();
        if let Ok(ticks) = text.parse::<u32>() {
            return Ok(Self::Ticks(ticks));
        }
        let split = text
            .find(|c: char| c.is_ascii_alphabetic() || c == 'µ')
            .unwrap_or(text.len());
        let (number, unit) = text.split_at(split);
        let scale = match unit.trim() {
            "s" => 1.0,
            "ms" => 1e-3,
            "us" | "µs" => 1e-6,
            _ => f64::NAN,
        };
        number
            .trim()
            .parse::<f64>()
            .ok()
            .map(|value| value * scale)
            .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok())
            .map(Self::Time)
            .ok_or_else(|| {
                Error::invalid_argument(format!(
                    "{text:?} is neither ticks nor a time: give ticks as a whole number (\"8\") \
                     or a time with its unit, s, ms or us (\"100ms\")"
                ))
            })
    }
}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ticks(ticks) => f.write_str(&ticks_text(*ticks)),
            Self::Time(time) => write!(f, "{} ms", number(time.as_secs_f64() * 1000.0)),
        }
    }
}

/// Who advances a run's ticks, how often the model replans, and what lateness costs.
///
/// Build one with [`Clock::stepped`] or [`Clock::wall`]; each takes only the settings that
/// clock gives a meaning to. The default is [`Clock::stepped`] with no settings: the model's
/// own cadence and no latency.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Clock {
    /// The runner advances the ticks; the world waits for the model.
    Stepped(Stepped),
    /// The world advances the ticks; late work is dropped.
    Wall(Wall),
}

impl Default for Clock {
    fn default() -> Self {
        Self::Stepped(Stepped::default())
    }
}

impl Clock {
    /// The stepped clock: the runner advances the ticks and the world waits for the model.
    pub fn stepped() -> Stepped {
        Stepped::default()
    }

    /// The wall clock: the world advances the ticks whether or not the model has answered.
    pub fn wall() -> Wall {
        Wall::default()
    }

    /// The clock's name: `"stepped"` or `"wall"`.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Stepped(_) => "stepped",
            Self::Wall(_) => "wall",
        }
    }
}

impl fmt::Display for Clock {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stepped(stepped) => stepped.fmt(f),
            Self::Wall(wall) => wall.fmt(f),
        }
    }
}

/// The stepped clock's settings: [`Clock::stepped`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Stepped {
    replan_every: Option<Span>,
    latency: Option<Span>,
}

impl Stepped {
    /// Replan after this many ticks, or this long: the actions run from each chunk. Unset, the
    /// model's own cadence (the one its `load()` chose, else its spec's `timing.execution`),
    /// else 1.
    #[must_use]
    pub fn replan_every(mut self, replan_every: impl Into<Span>) -> Self {
        self.replan_every = Some(replan_every.into());
        self
    }

    /// Charge each chunk after an episode's first this many ticks, or this long: it is computed
    /// from the observation that many ticks before it takes effect, while the chunk before it
    /// plays. At most `replan_every`, and below it for a model that reads observation history.
    /// Unset, 0: every chunk is computed from the observation of the tick it takes effect on.
    #[must_use]
    pub fn latency(mut self, latency: impl Into<Span>) -> Self {
        self.latency = Some(latency.into());
        self
    }

    /// The cadence asked for, if any.
    pub fn replan_every_span(&self) -> Option<Span> {
        self.replan_every
    }

    /// The latency asked for, if any.
    pub fn latency_span(&self) -> Option<Span> {
        self.latency
    }

    pub(crate) fn resolve(&self, inputs: &ClockInputs) -> Result<(ChunkSchedule, ClockSummary)> {
        let mut problems = Vec::new();
        let replan_every = match self.replan_every {
            None => Some(inputs.default_replan),
            Some(span) => to_ticks("replan_every", span, inputs.tick_hz, &mut problems),
        };
        let latency = match self.latency {
            None => Some(0),
            Some(span) => to_ticks("latency", span, inputs.tick_hz, &mut problems),
        };
        let (Some(replan_every), Some(latency)) = (replan_every, latency) else {
            return Err(Error::invalid_argument(problems.join("; ")));
        };
        let schedule =
            ChunkSchedule::new(replan_every, latency, inputs.env_chunk, inputs.model_chunk)
                .map_err(|refused| Error::invalid_argument(refused.to_string()))?;
        let summary = ClockSummary {
            kind: ClockKind::Stepped,
            tick_hz: inputs.tick_hz,
            replan_every: schedule.replan_every(),
            model_chunk: schedule.model_chunk(),
            env_chunk: schedule.env_chunk(),
            latency: schedule.latency(),
        };
        Ok((schedule, summary))
    }
}

impl From<Stepped> for Clock {
    fn from(stepped: Stepped) -> Self {
        Self::Stepped(stepped)
    }
}

impl From<Stepped> for Option<Clock> {
    fn from(stepped: Stepped) -> Self {
        Some(Clock::Stepped(stepped))
    }
}

impl fmt::Display for Stepped {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Clock.stepped(")?;
        let mut sep = "";
        if let Some(every) = self.replan_every {
            write!(f, "replan_every={}", span_arg(every))?;
            sep = ", ";
        }
        if let Some(latency) = self.latency {
            write!(f, "{sep}latency={}", span_arg(latency))?;
        }
        f.write_str(")")
    }
}

/// The wall clock's settings: [`Clock::wall`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Wall {
    replan_every: Option<Span>,
}

impl Wall {
    /// Start a chunk every this many ticks, or this often.
    #[must_use]
    pub fn replan_every(mut self, replan_every: impl Into<Span>) -> Self {
        self.replan_every = Some(replan_every.into());
        self
    }

    /// The cadence asked for, if any.
    pub fn replan_every_span(&self) -> Option<Span> {
        self.replan_every
    }
}

impl From<Wall> for Clock {
    fn from(wall: Wall) -> Self {
        Self::Wall(wall)
    }
}

impl From<Wall> for Option<Clock> {
    fn from(wall: Wall) -> Self {
        Some(Clock::Wall(wall))
    }
}

impl fmt::Display for Wall {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.replan_every {
            Some(every) => write!(f, "Clock.wall(replan_every={})", span_arg(every)),
            None => f.write_str("Clock.wall()"),
        }
    }
}

/// Which clock a run followed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ClockKind {
    /// [`Clock::Stepped`].
    Stepped,
    /// [`Clock::Wall`].
    Wall,
}

/// The clock a run followed, resolved against its env and model: what `print(result.clock)`
/// shows.
#[derive(Clone, Debug, PartialEq)]
pub struct ClockSummary {
    /// The clock.
    pub kind: ClockKind,
    /// The env's tick rate in ticks per second, when it declares one.
    pub tick_hz: Option<f64>,
    /// Ticks between replans.
    pub replan_every: u32,
    /// The model's declared chunk length, in actions.
    pub model_chunk: Option<u32>,
    /// The env's chunk, in ticks.
    pub env_chunk: u32,
    /// Ticks each chunk after an episode's first is charged (stepped).
    pub latency: u32,
}

impl fmt::Display for ClockSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let millis = |ticks: u32| {
            self.tick_hz
                .map(|hz| format!(" ({} ms)", number(f64::from(ticks) * 1000.0 / hz)))
                .unwrap_or_default()
        };
        let (name, late) = match self.kind {
            ClockKind::Stepped => ("stepped", "never (the world waits)"),
            ClockKind::Wall => ("wall", "its elapsed head is dropped"),
        };
        match self.tick_hz {
            Some(hz) => writeln!(f, "clock     {name}, {} Hz ticks (env)", number(hz))?,
            None => writeln!(f, "clock     {name}, ticks at no declared rate")?,
        }
        let model_chunk = self
            .model_chunk
            .map_or_else(|| "not declared".to_string(), |chunk| chunk.to_string());
        writeln!(
            f,
            "replan    every {}{}; model chunk {model_chunk}; env chunk {}",
            ticks_text(self.replan_every),
            millis(self.replan_every),
            self.env_chunk
        )?;
        match self.kind {
            ClockKind::Stepped if self.latency == 0 => {
                writeln!(f, "latency   none (the model is charged no ticks)")?;
            }
            ClockKind::Stepped => writeln!(
                f,
                "latency   {} simulated{}",
                ticks_text(self.latency),
                millis(self.latency)
            )?,
            ClockKind::Wall => writeln!(f, "latency   real, measured per chunk")?,
        }
        write!(f, "late      {late}")
    }
}

/// A stepped run's clock before it connects: what the caller asked for, and the model's own
/// cadence and chunk length.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ClockPlan {
    pub(crate) stepped: Stepped,
    pub(crate) default_replan: u32,
    pub(crate) model_chunk: Option<u32>,
}

impl ClockPlan {
    /// The clock resolved against the env the run connected to.
    pub(crate) fn resolve(
        &self,
        contract: &rlmesh_spaces::EnvContract,
    ) -> Result<(ChunkSchedule, ClockSummary)> {
        self.stepped.resolve(&ClockInputs {
            tick_hz: tick_rate(contract),
            env_chunk: 1,
            model_chunk: self.model_chunk,
            default_replan: self.default_replan,
        })
    }

    /// Refuses before the run connects what is already known to break the schedule's rules:
    /// every setting given in ticks.
    pub(crate) fn check_known(&self) -> Result<()> {
        let latency = match self.stepped.latency {
            None => 0,
            Some(Span::Ticks(ticks)) => ticks,
            Some(Span::Time(_)) => return Ok(()),
        };
        let Some(replan_every) = self.known_replan() else {
            return Ok(());
        };
        ChunkSchedule::new(replan_every, latency, 1, self.model_chunk)
            .map(|_| ())
            .map_err(|refused| Error::invalid_argument(refused.to_string()))
    }

    /// The replan cadence when it is already known in ticks.
    pub(crate) fn known_replan(&self) -> Option<u32> {
        match self.stepped.replan_every {
            None => Some(self.default_replan),
            Some(Span::Ticks(ticks)) => Some(ticks),
            Some(Span::Time(_)) => None,
        }
    }
}

/// Why `Model.run` refuses the wall clock.
pub(crate) fn wall_refusal(wall: &Wall) -> Error {
    Error::invalid_argument(format!(
        "{wall} is not run by Model.run yet: the wall clock drives a robot through \
         rlmesh.realtime.Controller, an opt-in preview (bind it to the robot, then run your \
         predict for a duration), because Model.run cannot yet match a model's spec to a \
         robot's parts. Model.run drives an env or a lockstep robot on Clock.stepped()"
    ))
}

/// What a clock resolves against when the run connects.
pub(crate) struct ClockInputs {
    pub(crate) tick_hz: Option<f64>,
    pub(crate) env_chunk: u32,
    pub(crate) model_chunk: Option<u32>,
    pub(crate) default_replan: u32,
}

/// The tick rate `contract` declares under [`TICK_RATE_KEY`], when it is a positive number.
pub(crate) fn tick_rate(contract: &rlmesh_spaces::EnvContract) -> Option<f64> {
    use rlmesh_spaces::meta::MetaValue;
    let rate = match contract.metadata.as_ref()?.get(TICK_RATE_KEY)? {
        MetaValue::Int(rate) => *rate as f64,
        MetaValue::Float(rate) => *rate,
        _ => return None,
    };
    (rate.is_finite() && rate > 0.0).then_some(rate)
}

fn to_ticks(
    name: &str,
    span: Span,
    tick_hz: Option<f64>,
    problems: &mut Vec<String>,
) -> Option<u32> {
    let time = match span {
        Span::Ticks(ticks) => return Some(ticks),
        Span::Time(time) => time,
    };
    let Some(hz) = tick_hz else {
        problems.push(format!(
            "{name}={span} is a time, but the env declares no tick rate to turn it into ticks; \
             give {name} in ticks, or declare the env's rate as metadata[\"{TICK_RATE_KEY}\"]"
        ));
        return None;
    };
    let exact = time.as_secs_f64() * hz;
    let whole = exact.round();
    if (exact - whole).abs() > 1e-6 * exact.max(1.0) || whole > f64::from(u32::MAX) {
        let below = exact.floor();
        let above = exact.ceil();
        problems.push(format!(
            "{name}={span} is {} ticks at {} Hz, not a whole number; give {name}={below} ({} \
             ms) or {name}={above} ({} ms)",
            number(exact),
            number(hz),
            number(below * 1000.0 / hz),
            number(above * 1000.0 / hz),
        ));
        return None;
    }
    Some(whole as u32)
}

fn ticks_text(ticks: u32) -> String {
    if ticks == 1 {
        "1 tick".to_string()
    } else {
        format!("{ticks} ticks")
    }
}

fn span_arg(span: Span) -> String {
    match span {
        Span::Ticks(ticks) => ticks.to_string(),
        Span::Time(_) => format!("\"{}\"", span.to_string().replace(' ', "")),
    }
}

fn number(value: f64) -> String {
    let text = format!("{value:.3}");
    text.trim_end_matches('0').trim_end_matches('.').to_string()
}

#[cfg(test)]
mod tests;
