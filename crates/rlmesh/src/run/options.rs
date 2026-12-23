//! Options for runs and sessions, with their defaults and validation rules.

use std::fmt;
use std::time::Duration;

use super::RunHooks;
use crate::{Error, Result};

pub(crate) const MAX_EXECUTION_HORIZON: u32 = rlmesh_protocol::chunk_schedule::MAX_REPLAN_EVERY;

/// Options for [`run`](crate::run) and [`Model::run`](crate::Model::run).
#[derive(Default)]
pub struct RunOptions<'h> {
    /// The exact number of episodes: one by default, `seeds.len()` when only
    /// seeds are given; the two must agree when both are. `Some(0)` runs
    /// nothing.
    pub episodes: Option<u64>,
    /// One reset seed per episode.
    pub seeds: Option<Vec<i64>>,
    /// Truncate an episode after this many steps (at least 1).
    pub max_episode_steps: Option<u64>,
    /// Truncate an episode after this wall time (must be positive).
    pub max_episode: Option<Duration>,
    /// Observer callbacks, borrowed for the call.
    pub hooks: Option<&'h mut dyn RunHooks>,
    /// Override each text input of a spec’d model for this call.
    pub instruction: Option<String>,
    /// Live viewer; a local `Model::run` refuses a set view.
    pub view: Option<crate::View>,
    /// Shut the caller's env down when the run ends.
    pub close_env: bool,
    /// Override the model's `trust_entrypoints` for this run.
    pub trust_entrypoints: Option<bool>,
    /// Who advances the run's ticks, how often the model replans and what a
    /// chunk's latency is. `None` is [`Clock::stepped`](crate::Clock::stepped)
    /// with no settings: the model's own cadence and no latency.
    /// [`Clock::Wall`](crate::Clock::Wall) drives the robot at the address given, and
    /// takes [`duration`](Self::duration), [`mode`](Self::mode),
    /// [`priority`](Self::priority) and [`resume`](Self::resume) where a stepped run takes
    /// episodes.
    pub clock: Option<crate::Clock>,
    /// The first trial ordinal; episode `i` walks `trial_index_base + i`.
    pub trial_index_base: u64,
    /// Cancels the run.
    pub cancel: Option<crate::ext::CancelToken>,
    /// For an env reached by address: the crypto suites the run's dial may run (`None`: as
    /// `RLMESH_PAIR_SUITES` names, else classical only).
    pub suites: Option<crate::PairSuites>,
    /// For an env reached by address: dial even when every allowed suite has a post-quantum
    /// key exchange while integrity-only payloads are accepted.
    pub post_quantum_integrity: bool,
    /// Wall clock: how long the run drives the robot (`None`: until a hook stops it or the run
    /// is cancelled).
    pub duration: Option<Duration>,
    /// Wall clock: what a start that cannot command does (`None`:
    /// [`RunMode::Command`](crate::RunMode::Command)).
    pub mode: Option<crate::RunMode>,
    /// Wall clock: the class the run holds the robot's parts at (`None`:
    /// [`Priority::Model`](crate::Priority::Model)). A run at a higher class takes the parts
    /// from a lower one, and gives them back when it ends.
    pub priority: Option<crate::Priority>,
    /// Wall clock: what the run does once a higher class has let its parts go (`None`:
    /// [`Resume::Manual`](crate::Resume::Manual)).
    pub resume: Option<crate::Resume>,
}

impl fmt::Debug for RunOptions<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RunOptions")
            .field("episodes", &self.episodes)
            .field("seeds", &self.seeds)
            .field("max_episode_steps", &self.max_episode_steps)
            .field("max_episode", &self.max_episode)
            .field("hooks", &self.hooks.as_ref().map(|_| "<hooks>"))
            .field("view", &self.view)
            .field("close_env", &self.close_env)
            .field("trust_entrypoints", &self.trust_entrypoints)
            .field("clock", &self.clock)
            .field("trial_index_base", &self.trial_index_base)
            .field("suites", &self.suites)
            .field("post_quantum_integrity", &self.post_quantum_integrity)
            .field("duration", &self.duration)
            .field("mode", &self.mode)
            .field("priority", &self.priority)
            .field("resume", &self.resume)
            .field("cancel", &self.cancel)
            .finish()
    }
}

/// Options for [`bind`](crate::bind) and [`Model::bind`](crate::Model::bind).
#[derive(Default)]
pub struct BindOptions<'h> {
    /// Close a local env (or shut a served one down) with the binding.
    pub close_env: bool,
    /// Ticks between replans: the actions of each predicted chunk replayed
    /// before the model is asked again (1..=1024). `None`: the model's own,
    /// as for [`Stepped::replan_every`](crate::clock::Stepped::replan_every).
    pub replan_every: Option<u32>,
    /// Observer callbacks, borrowed for the binding's life: the binding is
    /// their [`RunContext`](super::RunContext), an episode reset over
    /// before it ended counts as truncated, and `on_run_end` fires at close.
    pub hooks: Option<&'h mut dyn RunHooks>,
    /// Live viewer; the native loop refuses a set view.
    pub view: Option<crate::View>,
    /// For an env reached by address: the crypto suites the binding's dial may run (`None`: as
    /// `RLMESH_PAIR_SUITES` names, else classical only).
    pub suites: Option<crate::PairSuites>,
    /// For an env reached by address: dial even when every allowed suite has a post-quantum
    /// key exchange while integrity-only payloads are accepted.
    pub post_quantum_integrity: bool,
}

impl fmt::Debug for BindOptions<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BindOptions")
            .field("close_env", &self.close_env)
            .field("replan_every", &self.replan_every)
            .field("suites", &self.suites)
            .field("post_quantum_integrity", &self.post_quantum_integrity)
            .field("hooks", &self.hooks.as_ref().map(|_| "<hooks>"))
            .finish()
    }
}

pub(crate) fn episode_budget(episodes: Option<u64>, seeds: Option<&[i64]>) -> Result<u64> {
    match (episodes, seeds) {
        (None, Some(seeds)) => Ok(seeds.len() as u64),
        (None, None) => Ok(1),
        (Some(episodes), Some(seeds)) if seeds.len() as u64 != episodes => {
            Err(Error::invalid_argument(format!(
                "episodes={episodes} does not match len(seeds)={}: pass one seed per episode, \
                 or only one of the two",
                seeds.len()
            )))
        }
        (Some(episodes), _) => Ok(episodes),
    }
}

/// Select the replan cadence and validate it against the model's native chunk. An explicit
/// run value (`replan_every`) wins over the checkpoint's loaded `execution_horizon`, then the
/// spec's `timing.execution`, then 1. A refusal names the setting the value came from.
/// Bindings use this same Rust policy.
#[doc(hidden)]
pub fn resolve_execution_horizon(
    explicit: Option<i128>,
    loaded: Option<i128>,
    timing: Option<i128>,
    native_chunk: Option<u32>,
) -> Result<u32> {
    let (name, horizon) = match (explicit, loaded, timing) {
        (Some(horizon), _, _) => ("replan_every", horizon),
        (None, Some(horizon), _) => ("execution_horizon", horizon),
        (None, None, Some(horizon)) => ("timing.execution", horizon),
        (None, None, None) => return Ok(1),
    };
    if horizon < 1 {
        return Err(Error::invalid_argument(format!(
            "{name} must be >= 1, got {horizon}"
        )));
    }
    if horizon > i128::from(MAX_EXECUTION_HORIZON) {
        return Err(Error::invalid_argument(format!(
            "{name} must be <= {MAX_EXECUTION_HORIZON}, got {horizon}"
        )));
    }
    let horizon = horizon as u32;
    if let Some(chunk) = native_chunk
        && horizon > chunk
    {
        let fix = match name {
            "replan_every" => format!("give replan_every={chunk} or fewer"),
            _ => format!(
                "lower the model's {name} to at most {chunk}, or give the run \
                 Clock.stepped(replan_every=...)"
            ),
        };
        return Err(Error::invalid_argument(format!(
            "{name}={horizon} exceeds the model's declared native_chunk={chunk}: it cannot \
             produce that many actions per predict; {fix}"
        )));
    }
    Ok(horizon)
}

pub(crate) fn check_horizon(horizon: u32, native_chunk: Option<u32>) -> Result<()> {
    rlmesh_protocol::chunk_schedule::ChunkSchedule::new(horizon, 0, 1, native_chunk)
        .map(|_| ())
        .map_err(|err| Error::invalid_argument(err.to_string()))
}

/// `max_episode_seconds` as an [`RunOptions::max_episode`]: infinity is no limit, and NaN or a
/// negative number is refused. Zero is left to the run, which refuses it.
#[doc(hidden)]
pub fn max_episode_from_secs(seconds: f64) -> Result<Duration> {
    if seconds.is_nan() || seconds < 0.0 {
        return Err(Error::invalid_argument(format!(
            "max_episode_seconds must be > 0, got {}",
            crate::value::repr::py_float(seconds)
        )));
    }
    Ok(Duration::try_from_secs_f64(seconds).unwrap_or(Duration::MAX))
}

pub(crate) struct Caps {
    pub(crate) max_episode_steps: Option<i64>,
    pub(crate) max_episode_seconds: Option<f64>,
}

pub(crate) fn check_caps(
    max_episode_steps: Option<u64>,
    max_episode: Option<Duration>,
) -> Result<Caps> {
    let max_episode_steps = match max_episode_steps {
        Some(0) => {
            return Err(Error::invalid_argument(
                "max_episode_steps must be >= 1, got 0",
            ));
        }
        Some(steps) => Some(i64::try_from(steps).map_err(|_| {
            Error::invalid_argument(format!(
                "max_episode_steps must be <= {}, got {steps}",
                i64::MAX
            ))
        })?),
        None => None,
    };
    if max_episode == Some(Duration::ZERO) {
        return Err(Error::invalid_argument(
            "max_episode_seconds must be > 0, got 0.0",
        ));
    }
    Ok(Caps {
        max_episode_steps,
        max_episode_seconds: max_episode
            .filter(|cap| *cap != Duration::MAX)
            .map(|cap| cap.as_secs_f64()),
    })
}

impl RunOptions<'_> {
    /// Set the text override.
    pub fn instruction(mut self, value: impl Into<String>) -> Self {
        self.instruction = Some(value.into());
        self
    }
}

pub(crate) fn check_address_close(address: &str, close: bool) -> Result<()> {
    if close && crate::address::is_v2(address) {
        return Err(Error::invalid_argument(
            "close_env=True on a session address is gone in rlmesh 0.2: the env belongs to its serving process; an owner shutdown is server.shutdown() there",
        ));
    }
    Ok(())
}
