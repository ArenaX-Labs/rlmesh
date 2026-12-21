//! The run settings that belong to one clock, and what a wall-clock run reports.

use std::collections::BTreeMap;
use std::fmt;
use std::time::Duration;

use crate::clock::Clock;
use crate::{Error, Result};

/// What a wall-clock run does with a start it cannot command: one with no lease held (the
/// robot not armed, a higher class holding its parts).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RunMode {
    /// The start is skipped (`no_lease`): the model predicts only while it can command.
    #[default]
    Command,
    /// The model predicts and its actions are checked as for sending, then dropped: nothing
    /// reaches the robot. The run commands from the first start read with a lease held.
    Shadow,
}

impl RunMode {
    /// The mode's name: `command` or `shadow`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Command => "command",
            Self::Shadow => "shadow",
        }
    }
}

/// What a wall-clock run does once a higher class took its parts and let them go.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Resume {
    /// The parts stay parked until the higher class's run hands them back when it ends.
    #[default]
    Manual,
    /// The parts are asked for again as soon as they are free.
    Auto,
}

impl Resume {
    /// The setting's name: `manual` or `auto`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Manual => "manual",
            Self::Auto => "auto",
        }
    }
}

/// The class a wall-clock run holds the robot's parts at: a run at a higher class takes
/// them from a lower one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Priority {
    /// A scripted controller.
    Scripted,
    /// A model.
    #[default]
    Model,
    /// A human operator: a model whose `predict` reads the operator's device.
    Operator,
    /// A safety supervisor.
    Safety,
}

impl Priority {
    /// The class's name: `scripted`, `model`, `operator` or `safety`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Scripted => "scripted",
            Self::Model => "model",
            Self::Operator => "operator",
            Self::Safety => "safety",
        }
    }
}

macro_rules! named {
    ($($ty:ty: [$($variant:ident),*] $what:literal;)*) => {$(
        impl fmt::Display for $ty {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.name())
            }
        }

        impl std::str::FromStr for $ty {
            type Err = Error;

            fn from_str(name: &str) -> Result<Self> {
                [$(Self::$variant),*]
                    .into_iter()
                    .find(|value| value.name() == name)
                    .ok_or_else(|| {
                        let names: Vec<&str> = [$(Self::$variant),*].iter().map(|v| v.name()).collect();
                        Error::invalid_argument(format!(
                            "{} {name:?}: {}",
                            $what,
                            names.join(", ")
                        ))
                    })
            }
        }
    )*};
}

named! {
    RunMode: [Command, Shadow] "mode";
    Resume: [Manual, Auto] "resume";
    Priority: [Scripted, Model, Operator, Safety] "priority";
}

/// What a wall-clock run counted: [`RunResult::wall`](crate::RunResult::wall).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WallRun {
    /// How long the run's loop ran.
    pub duration: Duration,
    /// Predicts started.
    pub starts: u64,
    /// Predicts completed.
    pub completions: u64,
    /// Starts skipped, by reason: `busy_skip` (the model was still predicting), `waiting_for`
    /// (an input it reads has not arrived yet), `stale_input` (an input is older than
    /// `max_age`), `window_gap`, `decode`, `no_lease`, `publisher_gone` and `parked`. Every
    /// reason is present, zero or not.
    pub skipped: BTreeMap<String, u64>,
    /// Chunks sent to the robot.
    pub chunks_sent: u64,
    /// Starts a shadow run predicted without a lease, sending nothing.
    pub shadow_predictions: u64,
    /// Chunks that could not be packed or sent.
    pub send_errors: u64,
    /// The latency from a start's snapshot to the end of its predict: median, 99th percentile
    /// and longest.
    pub latency_p50: Option<Duration>,
    /// See [`latency_p50`](Self::latency_p50).
    pub latency_p99: Option<Duration>,
    /// See [`latency_p50`](Self::latency_p50).
    pub latency_max: Option<Duration>,
    /// Whether the completion rate was drifting behind the replan rate when the run ended.
    pub drifting: bool,
    /// How long a higher class held the run's parts: the starts skipped as `parked`, times the
    /// replan period.
    pub parked: Duration,
}

/// Whether each setting a run can take was set, by its name as `Model.run` takes it.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SetSettings {
    pub(crate) episodes: bool,
    pub(crate) seeds: bool,
    pub(crate) max_episode_steps: bool,
    pub(crate) max_episode_seconds: bool,
    pub(crate) trial_index_base: bool,
    pub(crate) suites: bool,
    pub(crate) post_quantum_integrity: bool,
    pub(crate) close_env: bool,
    pub(crate) view: bool,
    pub(crate) duration: bool,
    pub(crate) mode: bool,
    pub(crate) priority: bool,
    pub(crate) resume: bool,
}

/// Which clock each run setting belongs to: the one place a run refuses a setting its clock
/// gives no meaning to.
pub(crate) fn check_clock_settings(clock: &Clock, set: &SetSettings) -> Result<()> {
    let stepped = [
        ("episodes", set.episodes),
        ("seeds", set.seeds),
        ("max_episode_steps", set.max_episode_steps),
        ("max_episode_seconds", set.max_episode_seconds),
        ("trial_index_base", set.trial_index_base),
        ("suites", set.suites),
        ("post_quantum_integrity", set.post_quantum_integrity),
        ("close_env", set.close_env),
        ("view", set.view),
    ];
    let wall = [
        ("duration", set.duration),
        ("mode", set.mode),
        ("priority", set.priority),
        ("resume", set.resume),
    ];
    let (foreign, why) = match clock {
        Clock::Stepped(_) => (
            &wall[..],
            "it belongs to the wall clock, and this run is on the stepped clock, which runs \
             episodes against an env",
        ),
        Clock::Wall(_) => (
            &stepped[..],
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
