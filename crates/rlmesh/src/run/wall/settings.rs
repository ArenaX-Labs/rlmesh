//! The run settings that belong to one clock, and what a wall-clock run reports.

use std::collections::BTreeMap;
use std::fmt;
use std::time::Duration;

use crate::clock::Clock;
use crate::{Error, Result};

/// What a wall-clock run counted: [`RunResult::wall`](crate::RunResult::wall).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WallRun {
    /// How long the run lasted, the time it waited or stood parked included.
    pub duration: Duration,
    /// Predicts started.
    pub starts: u64,
    /// Predicts completed.
    pub completions: u64,
    /// Starts skipped, by reason, every reason present: `busy_skip` (the model was still
    /// predicting), `waiting_for` (an input it reads has not arrived yet), `stale_input` (an
    /// input is older than `max_age`), `decode` (an input did not decode), `no_lease` (the robot
    /// was not armed, or not yet given to the run), `publisher_gone` (the robot left) and
    /// `parked` (a higher class had one of its parts).
    pub skipped: BTreeMap<String, u64>,
    /// Chunks sent to the robot, one for each part the run commands.
    pub chunks_sent: u64,
    /// Predicted chunks dropped whole, for every part, by reason, every reason present:
    /// `lease_changed` (the robot was stopped or changed hands while the model predicted) and
    /// `not_finite` (an action held NaN, an infinity, or a rotation with no direction: near zero,
    /// or two columns nearly parallel).
    pub dropped: BTreeMap<String, u64>,
    /// Chunks the robot refused, by reason, as it last reported them (once a second), such as
    /// `invalid_value`, `too_old` or `clock_uncertain`. Empty when it refused none.
    pub refused: BTreeMap<String, u64>,
    /// Starts a shadow run predicted, sending nothing.
    pub shadow_predictions: u64,
    /// Gripper values the model gave below 0 or above 1, sent as 0 or 1.
    pub clamped: u64,
    /// Steps of a delta command the robot was not given, between two it was: every one is
    /// distance it did not go. As the robot reports what it applied; `None` for a run that
    /// commands no delta, or on a robot whose reports it may not read.
    pub lost_steps: Option<u64>,
    /// The latency from a start's snapshot to the end of its predict: median, 99th percentile
    /// and longest.
    pub latency_p50: Option<Duration>,
    /// See [`latency_p50`](Self::latency_p50).
    pub latency_p99: Option<Duration>,
    /// See [`latency_p50`](Self::latency_p50).
    pub latency_max: Option<Duration>,
    /// Whether the completion rate was drifting behind the replan rate when the run ended.
    pub drifting: bool,
    /// How long the run commanded nothing because a higher class took one of its parts, from the
    /// first part taken until it held them all again.
    pub parked: Duration,
    /// What the run waited for as it ended, when it never predicted or had stopped to: an input,
    /// whoever holds the robot, a robot not armed.
    pub waited_for: Option<String>,
}

impl fmt::Display for WallRun {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let duration = self.duration.as_secs_f64();
        if self.starts == 0 {
            write!(f, "no predict in {duration:.1} s on the wall clock")?;
        } else {
            write!(
                f,
                "{duration:.1} s on the wall clock, {} predicts, {} chunks sent",
                self.completions, self.chunks_sent
            )?;
            let dropped: u64 = self.dropped.values().sum();
            if dropped > 0 {
                write!(f, ", {dropped} dropped")?;
            }
            let refused: u64 = self.refused.values().sum();
            if refused > 0 {
                write!(f, ", {refused} refused by the robot")?;
            }
            if let Some(lost) = self.lost_steps.filter(|lost| *lost > 0) {
                write!(f, ", {lost} of its delta steps lost")?;
            }
            if self.clamped > 0 {
                write!(f, ", {} gripper values clamped", self.clamped)?;
            }
            if !self.parked.is_zero() {
                write!(f, ", parked {:.1} s", self.parked.as_secs_f64())?;
            }
        }
        match &self.waited_for {
            Some(why) => write!(f, ": {why}"),
            None => Ok(()),
        }
    }
}

/// Refuses a run setting its clock gives no meaning to: `stepped` and `wall` are the settings
/// of each clock, by their names in `Model.run`, and whether each was set.
pub(crate) fn check_clock_settings(
    clock: &Clock,
    stepped: &[(&str, bool)],
    wall: &[(&str, bool)],
) -> Result<()> {
    let (foreign, why) = match clock {
        Clock::Stepped(_) => (
            wall,
            "it belongs to the wall clock, and this run is on the stepped clock, which runs \
             episodes against an env",
        ),
        Clock::Wall(_) => (
            stepped,
            "it belongs to the stepped clock, and this run is on the wall clock, which drives \
             a robot for its duration or until it is stopped, with no episodes",
        ),
    };
    let named: Vec<&str> = foreign
        .iter()
        .filter(|(_, set)| *set)
        .map(|(name, _)| *name)
        .collect();
    match named.as_slice() {
        [] => Ok(()),
        [one] => Err(Error::invalid_argument(format!("{one} is refused: {why}"))),
        several => Err(Error::invalid_argument(format!(
            "{} are refused: {}",
            several.join(", "),
            why.replacen("it belongs", "they belong", 1)
        ))),
    }
}
