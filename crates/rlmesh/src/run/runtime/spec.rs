//! The runtime session spec, its limits, and the report a finished run returns.

use std::sync::LazyLock;
use std::time::Duration;

use crate::editions::DriverDefaults;
use rlmesh_spaces::{AutoresetMode, EnvContract, MetaValue, SpaceSpec};
use serde::{Deserialize, Serialize};

static EMPTY_SPACE_SPEC: LazyLock<SpaceSpec> = LazyLock::new(SpaceSpec::default);

/// Contract metadata key under which an env lists the reserved reset-option keys it wants delivered (a list of strings).
/// The runtime sends a reserved `ResetRequest.options` key only to an env that named it here.
/// Mirrored in Python as `rlmesh.ENV_RESET_OPTIONS_KEY`.
pub const ENV_RESET_OPTIONS_KEY: &str = "rlmesh.env.v1.reset_options";

/// Key under which an env declares, in its contract metadata, that it has no
/// episode horizon of its own (`true`): it never truncates, so a run against it
/// must cap every episode with `max_episode_steps`.
pub const ENV_REQUIRES_EPISODE_CAP_KEY: &str = "rlmesh.env.v1.requires_episode_cap";

/// Contract metadata key under which an env names the two `make` params that set its camera resolution, as `[height, width]`.
/// A driver that knows the model's `Image(render=...)` binds them before the env is made; the
/// runtime never reads it.
pub const ENV_RENDER_PARAMS_KEY: &str = "rlmesh.env.v1.render_params";

/// Contract metadata key under which an env declares its step rate: how many times it steps per
/// second of the world it simulates, a positive number. A run turns a time-valued clock setting
/// (`replan_every="100ms"`) into ticks at this rate. A display rate such as Gymnasium's
/// `render_fps` is not it. Mirrored in Python as `rlmesh.ENV_TICK_HZ_KEY`.
pub const ENV_TICK_HZ_KEY: &str = "rlmesh.env.v1.tick_hz";

/// Contract metadata key under which an env declares its chunk: how many upcoming actions it
/// wants handed over at once (a positive integer; absent is 1). A run hands an env that declares
/// more than 1 each chunk of actions through its `plan` before stepping them one tick at a time,
/// and replans on a multiple of it. Mirrored in Python as `rlmesh.ENV_CHUNK_KEY`.
pub const ENV_CHUNK_KEY: &str = "rlmesh.env.v1.chunk";

/// Whether `contract` declared [`ENV_REQUIRES_EPISODE_CAP_KEY`] as `true`.
pub fn requires_episode_cap(contract: &EnvContract) -> bool {
    contract
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.get(ENV_REQUIRES_EPISODE_CAP_KEY))
        .is_some_and(|declared| matches!(declared.lowered(), MetaValue::Bool(true)))
}

/// The reserved reset option carrying the ordinal of the episode a reset
/// starts. Declared by an env under [`ENV_RESET_OPTIONS_KEY`]; read in Python
/// as `rlmesh.trial_index(options)`. The key a session sends comes from
/// [`DriverDefaults::trial_index_option_key`].
pub const TRIAL_INDEX_OPTION: &str = "trial_index";

/// Whether `contract` named `key` in its metadata under
/// [`ENV_RESET_OPTIONS_KEY`], as either a list of strings or a bare string.
/// Gates every reserved `ResetRequest.options` key, so an env that forwards
/// `options` blindly into a third-party `reset` never receives one.
pub fn declares_reset_option(contract: &EnvContract, key: &str) -> bool {
    let Some(declared) = contract
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.get(ENV_RESET_OPTIONS_KEY))
    else {
        return false;
    };
    match declared.lowered() {
        MetaValue::List(items) => items
            .iter()
            .any(|item| matches!(item, MetaValue::String(declared) if declared == key)),
        MetaValue::String(declared) => declared == key,
        _ => false,
    }
}

/// The `ResetRequest.options` map delivering `trials` under `option_key`, the trial-index key the session's edition governs.
/// `None` when there are no trials or the env never declared the key. A single lane sends the bare
/// integer; a multi-lane reset sends the list, in the same lane order as `seeds` and `episode_ids`.
pub fn reset_options_for(
    contract: &EnvContract,
    option_key: &str,
    trials: &[u64],
) -> Option<rlmesh_spaces::MetaMap> {
    if trials.is_empty() || !declares_reset_option(contract, option_key) {
        return None;
    }
    let value = match trials {
        [trial] => MetaValue::Int(*trial as i64),
        _ => MetaValue::List(trials.iter().map(|t| MetaValue::Int(*t as i64)).collect()),
    };
    Some([(option_key.to_string(), value)].into())
}

/// Everything one route needs to run: its identity, the negotiated env
/// contract, and the per-op limits. [`validate`](Self::validate) gates a spec
/// before the driver runs it.
#[derive(Debug, Clone, PartialEq)]
pub struct RuntimeSessionSpec {
    /// Correlation label for telemetry and logs; routing uses `env_id`.
    pub session_id: String,
    /// The connected env container, UUIDv7 (minted by the runtime on attach). The route's routing
    /// key.
    pub env_id: String,
    pub env_component_id: String,
    pub model_component_id: String,
    /// What this session assumes for the env when the run does not say otherwise: what the env
    /// published, else [`DriverDefaults::unpublished`].
    pub driver_defaults: DriverDefaults,
    pub env_contract: EnvContract,
    pub num_envs: usize,
    pub base_seed: Option<i64>,
    /// What a `base_seed` derivation keys on besides the base and the episode's slot (see [`episode_seed`](super::episode_seed)): the environment, never the model.
    /// Two models over one environment so draw the same episodes; an environment id is a suitable
    /// key.
    pub seed_key: String,
    /// Explicit per-episode reset seeds, consumed in episode-start order (a vector reset claims one per lane). Overrides `base_seed` derivation.
    /// Episodes beyond the list reset unseeded. Requires driver-owned resets (autoreset
    /// `DISABLED`).
    pub episode_seeds: Vec<i64>,
    pub max_episodes: Option<u64>,
    /// First trial ordinal this route's episodes walk; `None` and `Some(0)` both start at 0.
    ///
    /// Under driver-owned resets the driver mints one ordinal per episode start (`base`,
    /// `base + 1`, ...), reports it on episode events and summaries, and delivers it under the
    /// trial-index reset option to an env that declared it ([`ENV_RESET_OPTIONS_KEY`]). A sharded run
    /// gives each shard its own base. Under `NEXT_STEP` autoreset no ordinal is minted, and
    /// [`validate`](Self::validate) rejects a non-zero base.
    pub trial_index_base: Option<u64>,
    /// Truncate any episode after this many steps (runtime-enforced; the lane
    /// is reset and the episode reported `truncated`). Requires driver-owned
    /// resets (autoreset `DISABLED`).
    pub max_episode_steps: Option<i64>,
    /// Truncate any episode after this wall-clock duration (seconds), same
    /// semantics and autoreset requirement as `max_episode_steps`.
    pub max_episode_seconds: Option<f64>,
    pub close_env_on_end: bool,
    /// Close the model (`ModelHandler::on_close`) when the run ends, within
    /// the close timeout: for a model this run alone owns (a served model
    /// joined for it then leaves its host rather than being counted lost).
    pub close_model_on_end: bool,
    pub limits: RuntimeLimits,
    /// The env advertised the `subset_step` handshake capability: every lane can be reset and stepped on its own.
    /// The driver then runs one episode loop per lane, and seeds and trial indices come from a
    /// route-global slot counter so the scored set is fixed by the budget alone.
    pub subset_step: bool,
}

impl RuntimeSessionSpec {
    /// The first trial ordinal this route walks: `trial_index_base`, or 0 when
    /// the session left it unset.
    pub fn trial_index_base(&self) -> u64 {
        self.trial_index_base.unwrap_or(0)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.session_id.trim().is_empty() {
            return Err("runtime session_id must not be empty".to_string());
        }
        if self.env_id.trim().is_empty() {
            return Err("runtime env_id must not be empty".to_string());
        }
        if self.env_component_id.trim().is_empty() {
            return Err("runtime env_component_id must not be empty".to_string());
        }
        if self.model_component_id.trim().is_empty() {
            return Err("runtime model_component_id must not be empty".to_string());
        }
        if self.num_envs == 0 {
            return Err("runtime num_envs must be greater than zero".to_string());
        }
        if self.observation_space().is_none() {
            return Err("runtime env_contract is missing observation_space".to_string());
        }
        if self.action_space().is_none() {
            return Err("runtime env_contract is missing action_space".to_string());
        }
        if self.max_episodes == Some(0) {
            return Err("runtime max_episodes must be greater than zero when set".to_string());
        }
        if self.max_episode_steps.is_some_and(|cap| cap <= 0) {
            return Err("runtime max_episode_steps must be greater than zero when set".to_string());
        }
        if self.max_episode_seconds.is_some_and(|cap| cap <= 0.0) {
            return Err(
                "runtime max_episode_seconds must be greater than zero when set".to_string(),
            );
        }
        if self.max_episode_steps.is_none() && requires_episode_cap(&self.env_contract) {
            return Err(
                "this env declares requires_episode_cap: it has no episode horizon of its \
                 own and never truncates, so the run must cap every episode; pass \
                 max_episode_steps"
                    .to_string(),
            );
        }
        let driver_owns_resets = self
            .driver_defaults
            .driver_resets(self.env_contract.autoreset_mode);
        if !driver_owns_resets {
            if !self.episode_seeds.is_empty() {
                return Err(
                    "episode_seeds requires an env with autoreset disabled: under NEXT_STEP \
                     autoreset the env seeds its own episode rolls, so explicit per-episode \
                     seeds cannot apply"
                        .to_string(),
                );
            }
            if self.trial_index_base() != 0 {
                return Err(
                    "trial_index_base requires an env with autoreset disabled: under \
                     NEXT_STEP autoreset the env restarts its own lanes, so the runtime \
                     has no reset on which to deliver a trial ordinal"
                        .to_string(),
                );
            }
            if self.max_episode_steps.is_some() || self.max_episode_seconds.is_some() {
                return Err(
                    "max_episode_steps / max_episode_seconds require an env with autoreset \
                     disabled: under NEXT_STEP autoreset the env owns lane resets, so the \
                     runtime cannot truncate an episode"
                        .to_string(),
                );
            }
        }
        if self.env_contract.autoreset_mode == AutoresetMode::SameStep {
            return Err(
                "SAME_STEP autoreset is reserved but not yet supported by the runtime; \
                 construct the env with NEXT_STEP or DISABLED autoreset"
                    .to_string(),
            );
        }
        if self.num_envs > 1
            && !self.subset_step
            && (driver_owns_resets || self.env_contract.autoreset_mode != AutoresetMode::NextStep)
        {
            return Err(
                "vectorized runtime sessions (num_envs > 1) require NEXT_STEP autoreset unless \
                 the env steps lanes individually (the `subset_step` capability); DISABLED \
                 autoreset needs per-lane reset, which a stock gymnasium vector env cannot do. \
                 Use NEXT_STEP autoreset, serve lanes, or run with num_envs == 1."
                    .to_string(),
            );
        }
        Ok(())
    }

    pub fn env_context(&self) -> crate::run::runtime::hooks::RuntimeEnvContext {
        crate::run::runtime::hooks::RuntimeEnvContext {
            env_id: self.env_id.clone(),
            env_component_id: self.env_component_id.clone(),
            model_component_id: self.model_component_id.clone(),
            lane: None,
        }
    }

    /// Returns the observation space, or `None` if the spec has not been
    /// populated/validated (`env_contract.observation_space` is unset). Never panics.
    pub fn observation_space(&self) -> Option<&SpaceSpec> {
        self.env_contract.observation_space.as_ref()
    }

    /// Returns the action space, or `None` if the spec has not been
    /// populated/validated (`env_contract.action_space` is unset).
    pub fn action_space(&self) -> Option<&SpaceSpec> {
        self.env_contract.action_space.as_ref()
    }

    pub(crate) fn observation_space_validated(&self) -> &SpaceSpec {
        debug_assert!(
            self.observation_space().is_some(),
            "observation_space accessed before validate()"
        );
        self.observation_space()
            .unwrap_or_else(|| &EMPTY_SPACE_SPEC)
    }

    pub(crate) fn action_space_validated(&self) -> &SpaceSpec {
        debug_assert!(
            self.action_space().is_some(),
            "action_space accessed before validate()"
        );
        self.action_space().unwrap_or_else(|| &EMPTY_SPACE_SPEC)
    }
}

/// One completed episode's summary, recorded in completion order across all lanes.
/// The pull counterpart of the `episode_completed` hook event, for a caller without hooks.
#[derive(Debug, Clone, PartialEq)]
pub struct EpisodeSummary {
    /// 1-based slot ordinal within the session, in completion order.
    pub episode_index: i64,
    /// The vector lane the episode ran on (0 for a single env).
    pub env_index: i32,
    /// The explicit seed this episode was reset with (`episode_seeds` /
    /// `base_seed` derivation), `None` for an unseeded or autoreset-rolled one.
    pub seed: Option<i64>,
    /// The trial ordinal this episode walked (`trial_index_base` + its episode-start position).
    /// Minted for every driver-owned reset whether or not the env declared the option; `None`
    /// only under `NEXT_STEP` autoreset.
    pub trial_index: Option<u64>,
    pub step_count: i64,
    pub cumulative_reward: f64,
    pub terminated: bool,
    pub truncated: bool,
    pub duration_ms: i64,
    /// Env-reported task outcome from the final step's info (Gymnasium's
    /// `is_success` / `success`, or `task_success`); `None` when the env emits
    /// no such signal.
    pub success: Option<bool>,
    /// Per-step means over the episode of the predict and env-step wall time,
    /// in milliseconds (the same accounting as the `step_completed` hook
    /// event); `None` for an episode that completed before its first step.
    pub predict_ms: Option<f64>,
    pub step_ms: Option<f64>,
}

/// What a finished or aborted session returns: totals plus the durable
/// telemetry aggregate.
#[derive(Debug, Clone, PartialEq)]
pub struct RuntimeReport {
    pub session_id: String,
    pub env_id: String,
    pub total_steps: i64,
    pub total_episodes: i64,
    /// Every completed episode, in completion order.
    pub episodes: Vec<EpisodeSummary>,
    /// Session-total telemetry aggregate (per-op latency/percentiles/bytes) —
    /// the durable pull counterpart to the live `RuntimeHooks::on_telemetry` push.
    pub telemetry: crate::run::runtime::telemetry::Snapshot,
    /// What the model's adapter resolve tolerated or applied for this route
    /// (a zero-filled camera, an allowed projection), as its driver learned
    /// them; empty when the model reported none.
    pub advisories: Vec<rlmesh_adapters::v1::Advisory>,
    /// The clock the run followed, resolved against its env and model, with the transport the
    /// run took: set for a driver given its clock by
    /// [`RuntimeDriver::with_clock`](super::RuntimeDriver::with_clock), `None` for one handed
    /// only a schedule.
    pub clock: Option<crate::clock::ClockSummary>,
    /// How the env took the route's ticks, as [`ClockSummary::transport`](crate::clock::ClockSummary::transport)
    /// reports it; `None` when the route never reached its first reset.
    pub transport: Option<crate::clock::EnvTransport>,
}

/// Per-op timeouts and the telemetry window for one session. Serialized with
/// explicit millisecond field names (`*Ms`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RuntimeLimits {
    #[serde(
        default = "default_connect_timeout",
        rename = "envConnectTimeoutMs",
        serialize_with = "duration_millis::serialize",
        deserialize_with = "duration_millis::deserialize"
    )]
    pub env_connect_timeout: Duration,
    #[serde(
        default = "default_model_connect_timeout",
        rename = "modelConnectTimeoutMs",
        serialize_with = "duration_millis::serialize",
        deserialize_with = "duration_millis::deserialize"
    )]
    pub model_connect_timeout: Duration,
    #[serde(
        default = "default_configure_route_timeout",
        rename = "configureRouteTimeoutMs",
        serialize_with = "duration_millis::serialize",
        deserialize_with = "duration_millis::deserialize"
    )]
    pub configure_route_timeout: Duration,
    #[serde(
        default = "default_env_reset_timeout",
        rename = "envResetTimeoutMs",
        serialize_with = "duration_millis::serialize",
        deserialize_with = "duration_millis::deserialize"
    )]
    pub env_reset_timeout: Duration,
    #[serde(
        default = "default_model_predict_timeout",
        rename = "modelPredictTimeoutMs",
        serialize_with = "duration_millis::serialize",
        deserialize_with = "duration_millis::deserialize"
    )]
    pub model_predict_timeout: Duration,
    #[serde(
        default = "default_env_step_timeout",
        rename = "envStepTimeoutMs",
        serialize_with = "duration_millis::serialize",
        deserialize_with = "duration_millis::deserialize"
    )]
    pub env_step_timeout: Duration,
    #[serde(
        default = "default_service_close_timeout",
        rename = "serviceCloseTimeoutMs",
        serialize_with = "duration_millis::serialize",
        deserialize_with = "duration_millis::deserialize"
    )]
    pub service_close_timeout: Duration,
    #[serde(
        default = "default_telemetry_window",
        rename = "telemetryWindowMs",
        serialize_with = "duration_millis::serialize",
        deserialize_with = "duration_millis::deserialize"
    )]
    pub telemetry_window: Duration,
}

impl Default for RuntimeLimits {
    fn default() -> Self {
        Self {
            env_connect_timeout: default_connect_timeout(),
            model_connect_timeout: default_model_connect_timeout(),
            configure_route_timeout: default_configure_route_timeout(),
            env_reset_timeout: default_env_reset_timeout(),
            model_predict_timeout: default_model_predict_timeout(),
            env_step_timeout: default_env_step_timeout(),
            service_close_timeout: default_service_close_timeout(),
            telemetry_window: default_telemetry_window(),
        }
    }
}

impl RuntimeLimits {
    /// Clamped-non-negative i64 milliseconds; the proto field is uint64, so
    /// callers `.max(0) as u64` without losing information.
    pub fn env_step_timeout_ms(&self) -> i64 {
        duration_ms_i64(self.env_step_timeout)
    }

    /// Clamped-non-negative i64 milliseconds; the proto field is uint64, so
    /// callers `.max(0) as u64` without losing information.
    pub fn env_reset_timeout_ms(&self) -> i64 {
        duration_ms_i64(self.env_reset_timeout)
    }
}

fn default_connect_timeout() -> Duration {
    Duration::from_secs(60)
}

fn default_model_connect_timeout() -> Duration {
    Duration::from_secs(600)
}

fn default_configure_route_timeout() -> Duration {
    Duration::from_secs(600)
}

fn default_env_reset_timeout() -> Duration {
    Duration::from_secs(300)
}

fn default_model_predict_timeout() -> Duration {
    Duration::from_secs(300)
}

fn default_env_step_timeout() -> Duration {
    Duration::from_secs(300)
}

fn default_service_close_timeout() -> Duration {
    Duration::from_secs(5)
}

fn default_telemetry_window() -> Duration {
    Duration::from_secs(1)
}

fn duration_ms_i64(duration: Duration) -> i64 {
    duration.as_millis().try_into().unwrap_or(i64::MAX)
}

mod duration_millis {
    use std::time::Duration;

    use serde::{Deserialize, Deserializer, Serializer};

    pub(super) fn serialize<S>(duration: &Duration, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let millis = duration.as_millis().try_into().unwrap_or(u64::MAX);
        serializer.serialize_u64(millis)
    }

    pub(super) fn deserialize<'de, D>(deserializer: D) -> Result<Duration, D::Error>
    where
        D: Deserializer<'de>,
    {
        Ok(Duration::from_millis(u64::deserialize(deserializer)?))
    }
}

#[cfg(test)]
mod tests;
