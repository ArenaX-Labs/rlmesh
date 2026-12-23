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
//! `replan_every` and `latency` take ticks or a time ([`Span`]). Ticks always work. A time is
//! resolved to ticks at the env's tick rate, its step rate: the rate the env declares under
//! [`ENV_TICK_HZ_KEY`](crate::ENV_TICK_HZ_KEY) in its metadata, else the one the clock gives
//! ([`Stepped::tick_hz`]). A time on an env with neither is refused, and so is a given rate that
//! contradicts the env's.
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
        let seconds = number.trim().parse::<f64>().ok().map(|value| value * scale);
        if let Some(seconds) = seconds
            && seconds > 0.0
            && Duration::try_from_secs_f64(seconds).is_ok_and(|time| time.is_zero())
        {
            return Err(Error::invalid_argument(format!(
                "{text:?} is finer than a nanosecond, the finest time a run resolves; give 0 \
                 or at least 1 ns (\"0.001us\")"
            )));
        }
        seconds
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
            Self::Time(time) if !time.is_zero() && *time < Duration::from_micros(1) => {
                write!(f, "{} us", number(time.as_secs_f64() * 1e6))
            }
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
    ///
    /// Experimental: `Model::run` drives a robot on it, at the robot's address.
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
    ///
    /// Experimental: `Model::run` drives a robot on it, at the robot's address. Ctrl-C ends
    /// every such run in the process and gives the robots' parts back; a second one ends the
    /// process.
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

/// A tick rate given to a clock, compared and hashed by its bits.
#[derive(Clone, Copy, Debug)]
struct TickHz(f64);

impl PartialEq for TickHz {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for TickHz {}

impl std::hash::Hash for TickHz {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.to_bits().hash(state);
    }
}

/// The stepped clock's settings: [`Clock::stepped`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Stepped {
    replan_every: Option<Span>,
    latency: Option<Span>,
    tick_hz: Option<TickHz>,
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
    /// plays, and starts with the action meant for the tick it starts on, as on the wall clock:
    /// the actions before it are dropped. A chunk shorter than the latency and `replan_every`
    /// together is refused, or replans early when the model declares no length. A model that
    /// returns one action at a time has none for a later tick, so that action plays late. At most
    /// `replan_every`, and below it for a model that reads observation history. Unset, 0: every
    /// chunk is computed from the observation of the tick it takes effect on.
    #[must_use]
    pub fn latency(mut self, latency: impl Into<Span>) -> Self {
        self.latency = Some(latency.into());
        self
    }

    /// The env's step rate, in ticks per second, for an env that declares none under
    /// [`ENV_TICK_HZ_KEY`](crate::ENV_TICK_HZ_KEY): it turns a time into ticks. A run refuses
    /// it when the env declares a different rate, and refuses a rate that is not a positive
    /// number.
    #[must_use]
    pub fn tick_hz(mut self, tick_hz: f64) -> Self {
        self.tick_hz = Some(TickHz(tick_hz));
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

    /// The tick rate given, if any.
    pub fn tick_hz_given(&self) -> Option<f64> {
        self.tick_hz.map(|hz| hz.0)
    }

    pub(crate) fn has_latency(&self) -> bool {
        !matches!(self.latency, None | Some(Span::Ticks(0)))
    }

    pub(crate) fn resolve(&self, inputs: &ClockInputs) -> Result<(ChunkSchedule, ClockSummary)> {
        let mut problems = Vec::new();
        let needs_rate = matches!(self.replan_every, Some(Span::Time(_)))
            || matches!(self.latency, Some(Span::Time(_)));
        let rate = settle_rate(
            self.tick_hz_given(),
            &inputs.declared_hz,
            needs_rate,
            &mut problems,
        );
        let rate_failed = !problems.is_empty();
        let tick_hz = rate.map(|(hz, _)| hz);
        let replan_every = match self.replan_every {
            None => Some(inputs.default_replan),
            Some(span) => to_ticks("replan_every", span, tick_hz, rate_failed, &mut problems),
        };
        let latency = match self.latency {
            None => Some(0),
            Some(span) => to_ticks("latency", span, tick_hz, rate_failed, &mut problems),
        };
        let (Some(replan_every), Some(latency)) = (replan_every, latency) else {
            return Err(Error::invalid_argument(problems.join("; ")));
        };
        if !problems.is_empty() {
            return Err(Error::invalid_argument(problems.join("; ")));
        }
        let schedule =
            ChunkSchedule::new(replan_every, latency, inputs.env_chunk, inputs.model_chunk)
                .map_err(|refused| self.refusal(&refused, replan_every, latency, tick_hz))?;
        let summary = ClockSummary {
            kind: ClockKind::Stepped,
            tick_hz,
            tick_hz_given: rate.is_some_and(|(_, given)| given),
            replan_every: schedule.replan_every(),
            model_chunk: schedule.model_chunk(),
            env_chunk: schedule.env_chunk(),
            latency: schedule.latency(),
            note: None,
            transport: None,
        };
        Ok((schedule, summary))
    }

    /// `refused`, naming what the caller wrote for each setting it did not write in ticks.
    fn refusal(
        &self,
        refused: &impl fmt::Display,
        replan_every: u32,
        latency: u32,
        tick_hz: Option<f64>,
    ) -> Error {
        let mut written = Vec::new();
        match self.replan_every {
            None => written.push(format!(
                "replan_every was not given, so it is the model's own cadence of {}",
                ticks_text(replan_every)
            )),
            Some(span @ Span::Time(_)) => written.push(format!(
                "replan_every={} is {} at {} Hz",
                span_arg(span),
                ticks_text(replan_every),
                number(tick_hz.unwrap_or_default())
            )),
            Some(Span::Ticks(_)) => {}
        }
        if let Some(span @ Span::Time(_)) = self.latency {
            written.push(format!(
                "latency={} is {} at {} Hz",
                span_arg(span),
                ticks_text(latency),
                number(tick_hz.unwrap_or_default())
            ));
        }
        if written.is_empty() {
            Error::invalid_argument(refused.to_string())
        } else {
            Error::invalid_argument(format!("{refused} ({})", written.join("; ")))
        }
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
        let mut args = Vec::new();
        if let Some(every) = self.replan_every {
            args.push(format!("replan_every={}", span_arg(every)));
        }
        if let Some(latency) = self.latency {
            args.push(format!("latency={}", span_arg(latency)));
        }
        if let Some(hz) = self.tick_hz {
            args.push(format!("tick_hz={}", number(hz.0)));
        }
        write!(f, "Clock.stepped({})", args.join(", "))
    }
}

/// The wall clock's settings: [`Clock::wall`].
///
/// Experimental.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Wall {
    replan_every: Option<Span>,
    tick_hz: Option<TickHz>,
    max_age: Option<Duration>,
}

impl Wall {
    /// Start a chunk every this many ticks, or this often.
    #[must_use]
    pub fn replan_every(mut self, replan_every: impl Into<Span>) -> Self {
        self.replan_every = Some(replan_every.into());
        self
    }

    /// The rate the model was trained to act at, in actions per second: each chunk's actions are
    /// this far apart. Unset, `tick_hz` in the timing of the model's spec. A run with neither is
    /// refused: a robot's own rate says nothing about the model's.
    #[must_use]
    pub fn tick_hz(mut self, tick_hz: f64) -> Self {
        self.tick_hz = Some(TickHz(tick_hz));
        self
    }

    /// The oldest input a start takes: a start with an older one among the inputs the model reads
    /// is skipped and counted as `stale_input`. Shorter than the time between starts, the robot
    /// sends its samples more often to meet it. A bound shorter than the time between a part's
    /// own samples is refused. A part
    /// that declares a shorter bound of its own keeps it. Unset, each part's own bound, else
    /// three of its sample periods. A text never goes stale. A start before an input's first
    /// sample is skipped and counted as `waiting_for`, with or without a bound.
    #[must_use]
    pub fn max_age(mut self, max_age: Duration) -> Self {
        self.max_age = Some(max_age);
        self
    }

    /// The cadence asked for, if any.
    pub fn replan_every_span(&self) -> Option<Span> {
        self.replan_every
    }

    /// The tick rate given, if any.
    pub fn tick_hz_given(&self) -> Option<f64> {
        self.tick_hz.map(|hz| hz.0)
    }

    /// The staleness bound given, if any.
    pub fn max_age_given(&self) -> Option<Duration> {
        self.max_age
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
        let mut args = Vec::new();
        if let Some(every) = self.replan_every {
            args.push(format!("replan_every={}", span_arg(every)));
        }
        if let Some(hz) = self.tick_hz {
            args.push(format!("tick_hz={}", number(hz.0)));
        }
        if let Some(age) = self.max_age {
            args.push(format!("max_age={}", span_arg(Span::Time(age))));
        }
        write!(f, "Clock.wall({})", args.join(", "))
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
    /// The tick rate in ticks per second, when the env declares one or the clock gives one.
    pub tick_hz: Option<f64>,
    /// The clock gave the tick rate (`tick_hz`) for an env that declares none.
    pub tick_hz_given: bool,
    /// Ticks between replans, as the run followed them.
    pub replan_every: u32,
    /// The model's declared chunk length, in actions.
    pub model_chunk: Option<u32>,
    /// The env's chunk, in ticks.
    pub env_chunk: u32,
    /// Ticks each chunk after an episode's first was charged (stepped), as the run followed
    /// them.
    pub latency: u32,
    /// Why the run followed other settings than the clock asked for, or how merged runs'
    /// clocks differ.
    pub note: Option<String>,
    /// How the env took the run's ticks; `None` when the run never reached its first reset.
    pub transport: Option<EnvTransport>,
}

/// Why a route took one request per tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PerTickReason {
    /// `RLMESH_ENV_PLAY=0`.
    Switch,
    /// The env does not play chunks (or, for an env that chunks itself, take plans).
    EnvCannotPlay,
    /// The run replans every tick.
    ReplansEveryTick,
    /// An observer has not said what it does.
    Undeclared,
    /// A hook, viewer or recorder can reach the env object in this process.
    ReachesEnv,
    /// A hook transforms actions one tick at a time, or any action on a whole vector.
    TransformsActions,
    /// `max_episode_seconds` is set.
    TimeCap,
    /// A hook may end an episode and not every episode is seeded.
    Unseeded,
}

impl PerTickReason {
    /// The reason's stable name (`"reaches_env"`).
    pub fn code(&self) -> &'static str {
        match self {
            Self::Switch => "switch",
            Self::EnvCannotPlay => "env_cannot_play",
            Self::ReplansEveryTick => "replans_every_tick",
            Self::Undeclared => "undeclared",
            Self::ReachesEnv => "reaches_env",
            Self::TransformsActions => "transforms_actions",
            Self::TimeCap => "time_cap",
            Self::Unseeded => "unseeded",
        }
    }

    fn text(&self) -> &'static str {
        match self {
            Self::Switch => "RLMESH_ENV_PLAY=0",
            Self::EnvCannotPlay => "the env does not play chunks",
            Self::ReplansEveryTick => "the run replans every tick",
            Self::Undeclared => "an observer has not said what it does",
            Self::ReachesEnv => {
                "a hook, viewer or recorder can reach the env object in this process"
            }
            Self::TransformsActions => "a hook transforms actions one tick at a time",
            Self::TimeCap => "max_episode_seconds is set",
            Self::Unseeded => "a hook may end an episode and not every episode is seeded",
        }
    }
}

/// Whether a route could play chunks of ticks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TransportKind {
    /// It could: each tick a play could carry went in one, the rest one request each.
    Plays,
    /// It took one request per tick, for this reason.
    PerTick(PerTickReason),
    /// Merged routes went different ways.
    Mixed,
}

/// How a run's routes took their env's ticks: whether they could play, and what they did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct EnvTransport {
    /// Whether the routes could play, or why not.
    pub kind: TransportKind,
    /// The plays sent.
    pub plays: u64,
    /// The ticks plays carried that the run applied.
    pub played_ticks: u64,
    /// The ticks sent one request each.
    pub stepped_ticks: u64,
}

impl EnvTransport {
    /// A route that could play or not, before any tick.
    pub fn new(kind: TransportKind) -> Self {
        Self {
            kind,
            plays: 0,
            played_ticks: 0,
            stepped_ticks: 0,
        }
    }

    /// Why the routes took one request per tick; `None` unless [`kind`](Self::kind) is
    /// [`TransportKind::PerTick`].
    pub fn reason(&self) -> Option<PerTickReason> {
        match self.kind {
            TransportKind::PerTick(why) => Some(why),
            _ => None,
        }
    }
}

impl fmt::Display for EnvTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let counts = format!(
            "{} plays carried {} ticks, {} ticks stepped alone",
            self.plays, self.played_ticks, self.stepped_ticks
        );
        match self.kind {
            TransportKind::Plays => write!(f, "plays chunks: {counts}"),
            TransportKind::PerTick(why) => write!(f, "one request per tick: {}", why.text()),
            TransportKind::Mixed => write!(f, "the routes went different ways: {counts}"),
        }
    }
}

impl ClockSummary {
    pub(crate) fn latency_time(&self) -> Option<String> {
        self.tick_hz
            .map(|hz| format!("{} ms", number(f64::from(self.latency) * 1000.0 / hz)))
    }

    fn cadence(&self) -> String {
        let rate = self
            .tick_hz
            .map(|hz| format!(" at {} Hz", number(hz)))
            .unwrap_or_default();
        format!(
            "replan every {}, latency {}{rate}",
            ticks_text(self.replan_every),
            ticks_text(self.latency)
        )
    }
}

impl ClockSummary {
    /// The clock on one line, without how the env took the ticks ([`transport`](Self::transport)),
    /// for a record that keeps that apart: what [`Display`](fmt::Display) shows on the lines
    /// `clock`, `replan`, `latency`, `late` and `note`, in that order.
    ///
    /// ```text
    /// stepped clock, 50 Hz ticks (env); replan every 8 ticks (160 ms); model chunk 16; env chunk 4; latency 2 ticks simulated (40 ms), elapsed actions dropped; late: never (the world waits)
    /// ```
    pub fn one_line(&self) -> String {
        let lines = self.lines();
        let mut text = format!(
            "{} clock, {}; {}; {}; late: {}",
            lines.name, lines.ticks, lines.replan, lines.latency, lines.late
        );
        if let Some(note) = &self.note {
            text.push_str("; note: ");
            text.push_str(note);
        }
        text
    }

    fn lines(&self) -> Lines {
        let millis = |ticks: u32| {
            self.tick_hz
                .map(|hz| format!(" ({} ms)", number(f64::from(ticks) * 1000.0 / hz)))
                .unwrap_or_default()
        };
        let (name, late) = match self.kind {
            ClockKind::Stepped => ("stepped", "never (the world waits)"),
            ClockKind::Wall => ("wall", "its elapsed head is dropped"),
        };
        let from = match (self.tick_hz_given, self.kind) {
            (true, _) => "given",
            (false, ClockKind::Stepped) => "env",
            (false, ClockKind::Wall) => "spec",
        };
        let ticks = match self.tick_hz {
            Some(hz) => format!("{} Hz ticks ({from})", number(hz)),
            None => "ticks at no declared rate".to_string(),
        };
        let model_chunk = self
            .model_chunk
            .map_or_else(|| "not declared".to_string(), |chunk| chunk.to_string());
        let mut replan = format!(
            "replan every {}{}; model chunk {model_chunk}",
            ticks_text(self.replan_every),
            millis(self.replan_every),
        );
        if self.kind == ClockKind::Stepped {
            replan.push_str(&format!("; env chunk {}", self.env_chunk));
        }
        let latency = match self.kind {
            ClockKind::Stepped if self.latency == 0 => {
                "latency none (the model is charged no ticks)".to_string()
            }
            ClockKind::Stepped => format!(
                "latency {} simulated{}, {}",
                ticks_text(self.latency),
                millis(self.latency),
                match self.model_chunk {
                    Some(1) => "a lone action plays late",
                    Some(_) => "elapsed actions dropped",
                    None => "elapsed actions dropped (a lone action plays late)",
                }
            ),
            ClockKind::Wall => "latency real, measured per chunk".to_string(),
        };
        Lines {
            name,
            ticks,
            replan,
            latency,
            late,
        }
    }
}

/// The parts of a clock's text.
struct Lines {
    name: &'static str,
    ticks: String,
    replan: String,
    latency: String,
    late: &'static str,
}

impl fmt::Display for ClockSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let lines = self.lines();
        writeln!(f, "clock     {}, {}", lines.name, lines.ticks)?;
        let replan = lines
            .replan
            .strip_prefix("replan ")
            .unwrap_or(&lines.replan);
        writeln!(f, "replan    {replan}")?;
        let latency = lines
            .latency
            .strip_prefix("latency ")
            .unwrap_or(&lines.latency);
        writeln!(f, "latency   {latency}")?;
        if let Some(transport) = &self.transport {
            writeln!(f, "env       {transport}")?;
        }
        write!(f, "late      {}", lines.late)?;
        if let Some(note) = &self.note {
            write!(f, "\nnote      {note}")?;
        }
        Ok(())
    }
}

/// The clock of several runs merged into one result: their clock when every run followed the
/// same one, else the first run's with a note naming each run's.
pub fn merge_clocks<'c>(
    clocks: impl IntoIterator<Item = Option<&'c ClockSummary>>,
) -> Option<ClockSummary> {
    let clocks: Vec<Option<&ClockSummary>> = clocks.into_iter().collect();
    let first = clocks.iter().find_map(|clock| *clock)?;
    let transport = clocks
        .iter()
        .filter_map(|clock| clock.and_then(|clock| clock.transport))
        .reduce(|merged, route| EnvTransport {
            kind: if merged.kind == route.kind {
                merged.kind
            } else {
                TransportKind::Mixed
            },
            plays: merged.plays + route.plays,
            played_ticks: merged.played_ticks + route.played_ticks,
            stepped_ticks: merged.stepped_ticks + route.stepped_ticks,
        });
    let same = |clock: &&ClockSummary| ClockSummary {
        transport: None,
        ..(*clock).clone()
    };
    let bare = same(&first);
    if clocks
        .iter()
        .all(|clock| clock.map(|clock| same(&clock)).as_ref() == Some(&bare))
    {
        return Some(ClockSummary {
            transport,
            ..first.clone()
        });
    }
    let each = clocks
        .iter()
        .enumerate()
        .map(|(index, clock)| match clock {
            Some(clock) => format!("route {index}: {}", clock.cadence()),
            None => format!("route {index}: no clock"),
        })
        .collect::<Vec<_>>()
        .join("; ");
    Some(ClockSummary {
        note: Some(format!(
            "the routes followed different clocks, so this is the first one's: {each}"
        )),
        transport,
        ..first.clone()
    })
}

/// A stepped run's clock before it connects: what the caller asked for, and the model's own
/// cadence, chunk length and corners.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ClockPlan {
    pub(crate) stepped: Stepped,
    /// The model's own cadence, `None` when it declares none (the env's chunk then decides).
    pub(crate) default_replan: Option<u32>,
    pub(crate) model_chunk: Option<u32>,
    /// `Some(false)` for a model that defines no chunked predict: it replans every tick.
    pub(crate) has_chunk: Option<bool>,
}

impl ClockPlan {
    /// The clock resolved against the env the run connected to. Warns when a cadence that
    /// was a time turns out above 1 for a model with no chunked predict.
    pub(crate) fn resolve(
        &self,
        contract: &rlmesh_spaces::EnvContract,
    ) -> Result<(ChunkSchedule, ClockSummary)> {
        let env_chunk = declared_env_chunk(contract).map_err(Error::invalid_argument)?;
        if env_chunk > 1 && self.has_chunk == Some(false) {
            return Err(Error::invalid_argument(format!(
                "the model defines no predict_chunk() and replans every tick; the env plays \
                 {env_chunk} ticks per call and needs them ahead: give the model a \
                 predict_chunk() of at least {env_chunk} actions"
            )));
        }
        let (schedule, mut summary) = self.stepped.resolve(&ClockInputs {
            declared_hz: declared_tick_hz(contract),
            env_chunk,
            model_chunk: self.model_chunk,
            default_replan: crate::run::default_cadence(self.default_replan, env_chunk),
        })?;
        if self.has_chunk == Some(false) && schedule.replan_every() > 1 {
            if self.known_replan().is_none() {
                unchunked_warning(schedule.replan_every())?;
            }
            let latency = schedule.latency().min(1);
            summary.note = Some(format!(
                "the model defines no predict_chunk(), so it replanned every tick: \
                 replan_every={} ran as 1{}",
                schedule.replan_every(),
                if latency == schedule.latency() {
                    String::new()
                } else {
                    format!(" and latency={} as {latency}", schedule.latency())
                }
            ));
            summary.replan_every = 1;
            summary.latency = latency;
        }
        Ok((schedule, summary))
    }

    /// `schedule` and `summary` checked against the chunk length the route declared when it
    /// resolved, for a model whose length the run did not know or knew otherwise.
    pub(crate) fn with_route_chunk(
        &self,
        schedule: ChunkSchedule,
        summary: ClockSummary,
        route_chunk: Option<u32>,
    ) -> Result<(ChunkSchedule, ClockSummary)> {
        let Some(chunk) = route_chunk.filter(|chunk| schedule.model_chunk() != Some(*chunk)) else {
            return Ok((schedule, summary));
        };
        let (replan_every, latency) = (schedule.replan_every(), schedule.latency());
        let schedule = ChunkSchedule::new(replan_every, latency, schedule.env_chunk(), Some(chunk))
            .map_err(|refused| {
                self.stepped
                    .refusal(&refused, replan_every, latency, summary.tick_hz)
            })?;
        Ok((
            schedule,
            ClockSummary {
                model_chunk: Some(chunk),
                ..summary
            },
        ))
    }

    /// Refuses `schedule` for a route that reads observation history when the run would
    /// compute one observation twice, judged on the schedule the model actually follows: a
    /// model with no chunked predict replans every tick and is charged at most one tick.
    pub(crate) fn check_route(
        &self,
        schedule: ChunkSchedule,
        summary: &ClockSummary,
        reads_history: bool,
    ) -> Result<()> {
        let unchunked = self.has_chunk == Some(false) && schedule.replan_every() > 1;
        if !unchunked {
            return schedule
                .for_route(reads_history)
                .map(|_| ())
                .map_err(|refused| {
                    self.stepped.refusal(
                        &refused,
                        schedule.replan_every(),
                        schedule.latency(),
                        summary.tick_hz,
                    )
                });
        }
        if !reads_history || schedule.latency() == 0 {
            return Ok(());
        }
        let latency = match self.stepped.latency {
            Some(span @ Span::Time(_)) => format!(
                "latency={} ({})",
                span_arg(span),
                ticks_text(schedule.latency())
            ),
            _ => format!("latency={}", ticks_text(schedule.latency())),
        };
        Err(Error::invalid_argument(format!(
            "{latency} cannot run for this model: it defines no predict_chunk(), so it replans \
             every tick (replan_every={} runs as 1) and is charged 1 tick, which computes an \
             episode's second action from the reset observation its first action read; the \
             model reads observation history and cannot take that observation twice. Give \
             latency=0, or define predict_chunk()",
            schedule.replan_every()
        )))
    }

    /// Warns before the run connects when the cadence is known in ticks and above 1 for a
    /// model with no chunked predict.
    pub(crate) fn warn_known_unchunked(&self) -> Result<()> {
        match self.known_replan() {
            Some(replan_every) if replan_every > 1 && self.has_chunk == Some(false) => {
                unchunked_warning(replan_every)
            }
            _ => Ok(()),
        }
    }

    /// Refuses before the run connects what is already known to break the schedule's rules:
    /// every setting given in ticks, and a time when the clock gives the tick rate. A cadence
    /// the env's chunk decides is checked once the run connects.
    pub(crate) fn check_known(&self) -> Result<()> {
        let Some(replan_every) = self.known_replan().filter(|_| self.known_before_connect()) else {
            let most = rlmesh_protocol::chunk_schedule::MAX_REPLAN_EVERY;
            if let Some(Span::Ticks(latency)) = self.stepped.latency
                && latency > most
            {
                return Err(Error::invalid_argument(format!(
                    "latency={} exceeds the most a run replans after, {}",
                    ticks_text(latency),
                    ticks_text(most)
                )));
            }
            return Ok(());
        };
        self.stepped
            .resolve(&ClockInputs {
                declared_hz: Ok(None),
                env_chunk: 1,
                // What fits beside a latency depends on the env's chunk.
                model_chunk: self.model_chunk.filter(|_| !self.stepped.has_latency()),
                default_replan: self.default_replan.unwrap_or(replan_every),
            })
            .map(|_| ())
    }

    /// The replan cadence when it is already known in ticks before the run connects.
    pub(crate) fn known_replan(&self) -> Option<u32> {
        match self.stepped.replan_every {
            None => self
                .default_replan
                .or((self.has_chunk == Some(false)).then_some(1)),
            Some(Span::Ticks(ticks)) => Some(ticks),
            Some(span @ Span::Time(_)) => {
                let hz = self.stepped.tick_hz_given()?;
                to_ticks("replan_every", span, Some(hz), false, &mut Vec::new())
            }
        }
    }

    fn known_before_connect(&self) -> bool {
        let given = self.stepped.tick_hz_given().is_some();
        let known = |span: Option<Span>| !matches!(span, Some(Span::Time(_))) || given;
        known(self.stepped.replan_every) && known(self.stepped.latency)
    }
}

/// Warns that the model replans every tick, though the clock asked for `replan_every` ticks.
pub(crate) fn unchunked_warning(replan_every: u32) -> Result<()> {
    crate::warnings::warn(
        crate::WarningCategory::UserWarning,
        format!(
            "replan_every={replan_every} was requested but the model defines no \
             predict_chunk(); running un-chunked."
        ),
    )
}

/// What a clock resolves against when the run connects.
pub(crate) struct ClockInputs {
    /// The env's declared tick rate: `Err` names a declaration that is not a positive number.
    pub(crate) declared_hz: std::result::Result<Option<f64>, String>,
    pub(crate) env_chunk: u32,
    pub(crate) model_chunk: Option<u32>,
    pub(crate) default_replan: u32,
}

/// `value` as its author wrote it: JSON, which has no infinity or NaN.
fn as_declared(value: &rlmesh_spaces::MetaValue) -> String {
    match value {
        rlmesh_spaces::MetaValue::Float(float) if !float.is_finite() => float.to_string(),
        value => crate::specs::meta_to_json(value).to_string(),
    }
}

/// The tick rate `contract` declares under [`ENV_TICK_HZ_KEY`](crate::ENV_TICK_HZ_KEY):
/// `Ok(None)` when it declares none, `Err` when the declaration is not a positive number.
pub(crate) fn declared_tick_hz(
    contract: &rlmesh_spaces::EnvContract,
) -> std::result::Result<Option<f64>, String> {
    use rlmesh_spaces::meta::MetaValue;
    let key = crate::ENV_TICK_HZ_KEY;
    let Some(declared) = contract.metadata.as_ref().and_then(|meta| meta.get(key)) else {
        return Ok(None);
    };
    let rate = match declared.lowered() {
        MetaValue::Int(rate) => rate as f64,
        MetaValue::Float(rate) => rate,
        _ => f64::NAN,
    };
    if rate.is_finite() && rate > 0.0 {
        Ok(Some(rate))
    } else {
        Err(format!(
            "the env declares metadata[\"{key}\"]={}, which is not a positive number of steps \
             per second",
            as_declared(declared)
        ))
    }
}

/// The chunk `contract` declares under [`ENV_CHUNK_KEY`](crate::ENV_CHUNK_KEY): 1 when it
/// declares none, `Err` when the declaration is not a positive integer up to
/// [`MAX_REPLAN_EVERY`](rlmesh_protocol::chunk_schedule::MAX_REPLAN_EVERY).
pub(crate) fn declared_env_chunk(
    contract: &rlmesh_spaces::EnvContract,
) -> std::result::Result<u32, String> {
    use rlmesh_spaces::meta::MetaValue;
    let key = crate::ENV_CHUNK_KEY;
    let Some(declared) = contract.metadata.as_ref().and_then(|meta| meta.get(key)) else {
        return Ok(1);
    };
    let max = rlmesh_protocol::chunk_schedule::MAX_REPLAN_EVERY;
    match declared.lowered() {
        MetaValue::Int(chunk) if (1..=i64::from(max)).contains(&chunk) => Ok(chunk as u32),
        _ => Err(format!(
            "the env declares metadata[\"{key}\"]={}, which is not a whole number of actions \
             from 1 to {max}",
            as_declared(declared)
        )),
    }
}

/// Puts `tick_hz`, a rate a pair env described, into `contract`'s metadata when it declares
/// none there.
pub(crate) fn adopt_tick_hz(contract: &mut rlmesh_spaces::EnvContract, tick_hz: f64) {
    if !(tick_hz.is_finite() && tick_hz > 0.0) {
        return;
    }
    let metadata = contract.metadata.get_or_insert_with(Default::default);
    if !metadata.contains_key(crate::ENV_TICK_HZ_KEY) {
        metadata.insert(
            crate::ENV_TICK_HZ_KEY.to_string(),
            rlmesh_spaces::meta::MetaValue::Float(tick_hz),
        );
    }
}

/// The rate a run's times resolve at, and whether the clock gave it: the env's, else the
/// clock's. Pushes a problem for a given rate that is not positive or contradicts the env's,
/// and for a malformed declaration when a rate is needed.
fn settle_rate(
    given: Option<f64>,
    declared: &std::result::Result<Option<f64>, String>,
    needed: bool,
    problems: &mut Vec<String>,
) -> Option<(f64, bool)> {
    if let Some(hz) = given
        && !(hz.is_finite() && hz > 0.0)
    {
        problems.push(format!(
            "tick_hz={hz} is not a positive number of steps per second"
        ));
        return None;
    }
    let declared = match declared {
        Ok(declared) => *declared,
        Err(why) if needed || given.is_some() => {
            problems.push(why.clone());
            return None;
        }
        Err(_) => None,
    };
    match (declared, given) {
        (Some(env), Some(hz)) if (env - hz).abs() > 1e-9 * env.max(hz) => {
            problems.push(format!(
                "tick_hz={} contradicts the env's declared step rate of {} Hz (under \"{}\"); \
                 drop tick_hz, which only stands in for an env that declares none",
                number(hz),
                number(env),
                crate::ENV_TICK_HZ_KEY
            ));
            None
        }
        (Some(env), _) => Some((env, false)),
        (None, Some(hz)) => Some((hz, true)),
        (None, None) => None,
    }
}

const TICKS_ALWAYS_WORK: &str = "Ticks always work";

/// Half the resolution of a time a caller can write (a microsecond): a time this close to a
/// whole number of ticks is that many ticks.
const TIME_SLACK_SECS: f64 = 0.5e-6;

/// A wall clock's `replan_every` in ticks at `tick_hz`, by the stepped clock's rule.
pub(crate) fn wall_ticks(span: Span, tick_hz: f64) -> Result<u32> {
    let mut problems = Vec::new();
    match to_ticks("replan_every", span, Some(tick_hz), false, &mut problems) {
        Some(0) => Err(Error::invalid_argument(
            "replan_every 0: a wall-clock run starts a chunk every 1 tick or more",
        )),
        Some(ticks) => Ok(ticks),
        None => Err(Error::invalid_argument(problems.join("; "))),
    }
}

fn to_ticks(
    name: &str,
    span: Span,
    tick_hz: Option<f64>,
    rate_failed: bool,
    problems: &mut Vec<String>,
) -> Option<u32> {
    let time = match span {
        Span::Ticks(ticks) => return Some(ticks),
        Span::Time(time) => time,
    };
    let Some(hz) = tick_hz else {
        if rate_failed {
            return None;
        }
        let told = problems
            .iter()
            .any(|problem| problem.contains(TICKS_ALWAYS_WORK));
        problems.push(if told {
            format!("{name}={span} is a time too; give it in ticks")
        } else {
            format!(
                "{name}={span} is a time, but the env declares no tick rate to turn it into \
                 ticks. {TICKS_ALWAYS_WORK}: give {name} in ticks. Or declare the env's step \
                 rate, its steps per second, in its metadata under \"{key}\" (tick_hz on an \
                 EnvFactory), or give it for this run as the clock's tick_hz",
                key = crate::ENV_TICK_HZ_KEY
            )
        });
        return None;
    };
    let secs = time.as_secs_f64();
    let exact = secs * hz;
    let whole = exact.round();
    let at = |ticks: f64| format!("{name}={ticks} ({} ms)", number(ticks * 1000.0 / hz));
    if whole > f64::from(u32::MAX) {
        problems.push(format!(
            "{name}={span} is {} ticks at {} Hz, more than the {} ticks a setting holds",
            number(exact),
            number(hz),
            u32::MAX
        ));
        return None;
    }
    if (secs - whole / hz).abs() <= TIME_SLACK_SECS && (whole >= 1.0 || time.is_zero()) {
        return Some(whole as u32);
    }
    let lowest = if name == "replan_every" { 1.0 } else { 0.0 };
    let choices: Vec<String> = [exact.floor(), exact.ceil()]
        .into_iter()
        .filter(|ticks| *ticks >= lowest)
        .map(at)
        .collect();
    let what = if exact < 1.0 {
        format!("shorter than one tick at {} Hz", number(hz))
    } else {
        format!(
            "{} ticks at {} Hz, not a whole number",
            number(exact),
            number(hz)
        )
    };
    problems.push(format!(
        "{name}={span} is {what}; give {}",
        choices.join(" or ")
    ));
    None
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
