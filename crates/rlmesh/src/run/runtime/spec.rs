use std::sync::LazyLock;
use std::time::Duration;

use crate::editions::DriverDefaults;
use rlmesh_spaces::{AutoresetMode, EnvContract, MetaValue, SpaceSpec};
use serde::{Deserialize, Serialize};

static EMPTY_SPACE_SPEC: LazyLock<SpaceSpec> = LazyLock::new(SpaceSpec::default);

/// Metadata key under which an env lists the reserved reset options it wants (strings). A run sends
/// it no other.
pub const ENV_RESET_OPTIONS_KEY: &str = "rlmesh.env.v1.reset_options";

/// Metadata key under which an env declares that it never truncates (`true`): a run against it must
/// set `max_episode_steps`.
pub const ENV_REQUIRES_EPISODE_CAP_KEY: &str = "rlmesh.env.v1.requires_episode_cap";

/// Metadata key under which an env names the two `make` params of its camera resolution, `[height,
/// width]`. A driver that knows the model's `Image(render=...)` binds them; the runtime never reads
/// it.
pub const ENV_RENDER_PARAMS_KEY: &str = "rlmesh.env.v1.render_params";

/// Metadata key under which an env declares its step rate: steps per second of the world it
/// simulates, a positive number. It is no display rate such as Gymnasium's `render_fps`.
pub const ENV_TICK_HZ_KEY: &str = "rlmesh.env.v1.tick_hz";

/// Metadata key under which an env declares its chunk: how many upcoming actions it wants handed
/// over at once (a positive integer; absent is 1). A run hands them to its `plan` and replans on a
/// multiple of it.
pub const ENV_CHUNK_KEY: &str = "rlmesh.env.v1.chunk";

pub fn requires_episode_cap(contract: &EnvContract) -> bool {
    contract
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.get(ENV_REQUIRES_EPISODE_CAP_KEY))
        .is_some_and(|declared| matches!(declared.lowered(), MetaValue::Bool(true)))
}

/// The key a session sends comes from [`DriverDefaults::trial_index_option_key`].
pub const TRIAL_INDEX_OPTION: &str = "trial_index";

/// Gates every reserved key, so an env that forwards `options` blindly into a third-party `reset`
/// never receives one.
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

/// A single lane sends the bare integer; a multi-lane reset sends the list, in the lane order of
/// `seeds` and `episode_ids`.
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

#[derive(Debug, Clone, PartialEq)]
pub struct RuntimeSessionSpec {
    /// A label for telemetry and logs; routing uses `env_id`.
    pub session_id: String,
    pub env_id: String,
    pub env_component_id: String,
    pub model_component_id: String,
    pub driver_defaults: DriverDefaults,
    pub env_contract: EnvContract,
    pub num_envs: usize,
    pub base_seed: Option<i64>,
    /// The environment, never the model, so two models over one environment draw the same episodes.
    pub seed_key: String,
    /// In episode-start order, a vector reset claiming one per lane. Overrides `base_seed`;
    /// episodes beyond the list reset unseeded. Requires driver-owned resets.
    pub episode_seeds: Vec<i64>,
    pub max_episodes: Option<u64>,
    /// `None` and `Some(0)` both start at 0. A sharded run gives each shard its own base.
    pub trial_index_base: Option<u64>,
    /// Requires driver-owned resets.
    pub max_episode_steps: Option<i64>,
    /// Requires driver-owned resets.
    pub max_episode_seconds: Option<f64>,
    pub close_env_on_end: bool,
    /// For a model this run alone owns.
    pub close_model_on_end: bool,
    pub limits: RuntimeLimits,
    /// The driver then runs one episode loop per lane, and seeds and trial indices come from a
    /// route-global slot counter, so the scored set is fixed by the budget alone.
    pub subset_step: bool,
}

impl RuntimeSessionSpec {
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
        let next_step = self.env_contract.autoreset_mode == AutoresetMode::NextStep;
        let whole_vector = self.num_envs > 1 && !self.subset_step;
        if whole_vector && next_step && driver_owns_resets {
            return Err(format!(
                "the env steps its {} lanes in one call and publishes `driver_resets: true`, so one \
                 lane's end would reset every lane: publish `driver_resets: false` for an env that \
                 resets its own lanes under NEXT_STEP autoreset, or serve lanes",
                self.num_envs
            ));
        }
        if whole_vector && !next_step {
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

    pub fn observation_space(&self) -> Option<&SpaceSpec> {
        self.env_contract.observation_space.as_ref()
    }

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

#[derive(Debug, Clone, PartialEq)]
pub struct EpisodeSummary {
    /// 1-based, in completion order.
    pub episode_index: i64,
    pub env_index: i32,
    /// `None` for an unseeded or autoreset-rolled one.
    pub seed: Option<i64>,
    /// `None` only under `NEXT_STEP` autoreset.
    pub trial_index: Option<u64>,
    pub step_count: i64,
    pub cumulative_reward: f64,
    pub terminated: bool,
    pub truncated: bool,
    pub duration_ms: i64,
    pub success: Option<bool>,
    /// Per-step means; `None` for an episode that completed before its first step.
    pub predict_ms: Option<f64>,
    pub step_ms: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RuntimeReport {
    pub session_id: String,
    pub env_id: String,
    pub total_steps: i64,
    pub total_episodes: i64,
    /// In completion order.
    pub episodes: Vec<EpisodeSummary>,
    pub telemetry: crate::run::runtime::telemetry::Snapshot,
    pub advisories: Vec<rlmesh_adapters::v1::Advisory>,
    /// `None` for a driver handed only a schedule.
    pub clock: Option<crate::clock::ClockSummary>,
    /// `None` when the route never reached its first reset.
    pub transport: Option<crate::clock::EnvTransport>,
}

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
