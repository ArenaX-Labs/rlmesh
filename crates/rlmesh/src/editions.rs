//! Workflow editions: the row of behavioural defaults a participant runs under.
//!
//! An edition is declared in source and never negotiated or overridden at deploy time. A
//! participant runs at its type's declaration
//! ([`Policy::workflow_edition`](crate::Policy::workflow_edition),
//! [`EnvFactory::workflow_edition`](crate::EnvFactory::workflow_edition)), else this build's
//! [`current_workflow_edition`]. A plain env declares nothing.
//!
//! A blank value declares nothing. An edition this build does not know is the ValueError class.

use crate::{Error, Result};

/// The bare `YYYY.MM` workflow edition this build runs at when nothing declares
/// one: the value to paste into a declaration.
pub fn current_workflow_edition() -> &'static str {
    rlmesh_proto::CURRENT_WORKFLOW_EDITION
}

/// Refuse an edition this build does not know, naming the editions it knows
/// and the remedy; return it trimmed.
///
/// # Errors
/// [`Error::InvalidArgument`] for an edition this build does not know.
pub fn validate_workflow_edition(edition: &str) -> Result<String> {
    rlmesh_proto::Edition::parse(edition)
        .map(|edition| edition.name().to_string())
        .map_err(|unknown| Error::invalid_argument(unknown.to_string()))
}

/// The edition a participant runs at: its in-source declaration `declared`,
/// else [`current_workflow_edition`]. A blank declaration declares nothing.
///
/// # Errors
/// [`Error::InvalidArgument`] for an edition this build does not know.
pub fn resolve_workflow_edition(declared: Option<&str>) -> Result<String> {
    validate_workflow_edition(
        declared
            .filter(|value| !value.trim().is_empty())
            .unwrap_or(rlmesh_proto::CURRENT_WORKFLOW_EDITION),
    )
}

/// What a driver assumes for an env when the run does not say otherwise: the
/// env's `driver_defaults`, published in its handshake and describe envelope
/// and filled from the env's declared edition. A driver reads these, never the
/// edition's name; for an env that publishes none it applies [`DriverDefaults::unpublished`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DriverDefaults {
    /// The step bound of an episode when the run sets none and the driver issues resets.
    pub default_max_episode_steps: i64,
    /// The reset option that carries the trial ordinal, when the env declares it.
    pub trial_index_option_key: String,
    /// Whether the driver issues this env's resets; `None` decides from the env's
    /// autoreset mode by the row's rule (an env that published nothing).
    pub driver_resets: Option<bool>,
    /// The `info` keys an episode's outcome is read from, in priority order.
    pub success_info_keys: Vec<String>,
    reset_modes: &'static [rlmesh_proto::core::v1::AutoresetMode],
}

impl DriverDefaults {
    /// The row of `edition`, deciding resets from the env's autoreset mode.
    pub fn of(edition: rlmesh_proto::Edition) -> Self {
        let row = rlmesh_proto::defaults(edition);
        Self {
            default_max_episode_steps: row.default_max_episode_steps,
            trial_index_option_key: row.trial_index_option_key.to_string(),
            driver_resets: None,
            success_info_keys: row
                .success_info_keys
                .iter()
                .map(|k| (*k).to_string())
                .collect(),
            reset_modes: row.driver_owned_reset_modes,
        }
    }

    /// What a driver applies for an env that publishes none: the row of 2026.10, the last
    /// edition before envs published their driver defaults, whatever this build's current
    /// edition is.
    pub fn unpublished() -> Self {
        Self::of(rlmesh_proto::Edition::E2026_10)
    }

    /// What an env at `edition` whose autoreset mode is `mode` publishes.
    pub fn published(
        edition: rlmesh_proto::Edition,
        mode: rlmesh_proto::core::v1::AutoresetMode,
    ) -> Self {
        let mut defaults = Self::of(edition);
        defaults.driver_resets = Some(defaults.driver_resets(mode));
        defaults
    }

    /// Whether the driver issues the resets of an env whose autoreset mode is `mode`.
    pub fn driver_resets(&self, mode: rlmesh_proto::core::v1::AutoresetMode) -> bool {
        self.driver_resets
            .unwrap_or_else(|| self.reset_modes.contains(&mode))
    }

    /// The `driver_defaults` JSON object; `None` until resets are decided.
    pub fn to_json(&self) -> Option<serde_json::Value> {
        Some(serde_json::json!({
            "default_max_episode_steps": self.default_max_episode_steps,
            "trial_index_option_key": self.trial_index_option_key,
            "driver_resets": self.driver_resets?,
            "success_info_keys": self.success_info_keys,
        }))
    }

    /// Parse a `driver_defaults` object a peer published.
    ///
    /// # Errors
    /// The field that is missing or malformed: a broken peer, not an edition this build does
    /// not know.
    pub fn from_json(value: &serde_json::Value) -> std::result::Result<Self, String> {
        if !value.is_object() {
            return Err(format!("driver_defaults must be an object, got {value}"));
        }
        let field = |name: &str| {
            value
                .get(name)
                .ok_or_else(|| format!("driver_defaults has no {name}"))
        };
        let bad = |name: &str, what: &str| format!("driver_defaults.{name} must be {what}");
        let default_max_episode_steps = field("default_max_episode_steps")?
            .as_i64()
            .filter(|bound| *bound > 0)
            .ok_or_else(|| bad("default_max_episode_steps", "a positive integer"))?;
        let trial_index_option_key = field("trial_index_option_key")?
            .as_str()
            .filter(|key| !key.is_empty())
            .ok_or_else(|| bad("trial_index_option_key", "a non-empty string"))?
            .to_string();
        let driver_resets = field("driver_resets")?
            .as_bool()
            .ok_or_else(|| bad("driver_resets", "a boolean"))?;
        let success_info_keys = field("success_info_keys")?
            .as_array()
            .and_then(|keys| {
                keys.iter()
                    .map(|key| {
                        key.as_str()
                            .filter(|key| !key.is_empty())
                            .map(str::to_string)
                    })
                    .collect()
            })
            .ok_or_else(|| bad("success_info_keys", "a list of non-empty strings"))?;
        Ok(Self {
            default_max_episode_steps,
            trial_index_option_key,
            driver_resets: Some(driver_resets),
            success_info_keys,
            ..Self::unpublished()
        })
    }
}

/// The `driver_defaults` JSON a describe envelope carries for an env at `edition` whose
/// autoreset mode is `mode`; `None` for an edition this build does not know.
pub fn described_driver_defaults(
    edition: &str,
    mode: rlmesh_spaces::AutoresetMode,
) -> Option<serde_json::Value> {
    let edition = rlmesh_proto::Edition::parse(edition).ok()?;
    let mode = rlmesh_proto::core::v1::AutoresetMode::try_from(mode as i32).ok()?;
    DriverDefaults::published(edition, mode).to_json()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_declaration_else_the_current_edition() {
        let current = current_workflow_edition();
        for declared in [None, Some("  "), Some(" 2026.10 ")] {
            assert_eq!(resolve_workflow_edition(declared).unwrap(), current);
        }
        let err = resolve_workflow_edition(Some("2099.01")).unwrap_err();
        assert!(err.to_string().contains("\"2099.01\""), "{err}");
    }

    #[test]
    fn an_unknown_edition_is_a_value_error() {
        let err = validate_workflow_edition("2099.01").unwrap_err();
        assert_eq!(err.class(), crate::ErrorClass::ValueError);
        assert!(
            err.to_string().contains("upgrade the rlmesh runtime"),
            "{err}"
        );
    }
}
