//! Workflow editions: the row of behavioural defaults a participant runs under.
//!
//! An edition is declared in source and never negotiated or overridden at deploy time. A
//! participant runs at its type's declaration
//! ([`Policy::edition`](crate::Policy::edition),
//! [`EnvFactory::edition`](crate::EnvFactory::edition), or either's `workflow_edition`,
//! another name for it), else the oldest edition this build knows, so a new edition never
//! moves a participant that declares none. A plain env declares nothing.
//!
//! A blank value declares nothing. An edition this build does not know is the ValueError class.

use crate::{Error, Result};

/// The newest `YYYY.MM` workflow edition this build knows: the value to paste into a
/// declaration. A participant that declares none runs at the oldest instead.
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

/// The one edition a type declares under its two names: `edition`, and the older
/// `workflow_edition`. A blank value declares nothing.
///
/// # Errors
/// [`Error::InvalidArgument`] when both name different editions.
pub fn declared_edition(
    edition: Option<String>,
    workflow_edition: Option<String>,
) -> Result<Option<String>> {
    let set = |value: Option<String>| value.filter(|value| !value.trim().is_empty());
    match (set(edition), set(workflow_edition)) {
        (Some(edition), Some(older)) if edition.trim() != older.trim() => {
            Err(Error::invalid_argument(format!(
                "edition = {edition:?} and workflow_edition = {older:?} declare different \
                 editions; declare one, as edition"
            )))
        }
        (Some(edition), _) => Ok(Some(edition)),
        (None, older) => Ok(older),
    }
}

/// The edition a participant runs at: its in-source declaration `declared`,
/// else the oldest edition this build knows. A blank declaration declares nothing.
///
/// # Errors
/// [`Error::InvalidArgument`] for an edition this build does not know.
pub fn resolve_workflow_edition(declared: Option<&str>) -> Result<String> {
    match declared.filter(|value| !value.trim().is_empty()) {
        Some(declared) => validate_workflow_edition(declared),
        None => {
            if let Some(notice) = rlmesh_proto::Edition::undeclared_notice() {
                static NOTICED: std::sync::Once = std::sync::Once::new();
                NOTICED.call_once(|| tracing::warn!("{notice}"));
            }
            Ok(rlmesh_proto::Edition::undeclared().name().to_string())
        }
    }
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
    /// The row of `edition`, deciding resets from the env's autoreset mode: what an env
    /// publishes. A driver never builds defaults from an edition name; it reads what the
    /// env published, else [`DriverDefaults::unpublished`].
    #[doc(hidden)]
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

    /// What a driver applies for an env that publishes none: the values every env used
    /// before envs published their driver defaults. They are written out here, not read
    /// from an edition, so they never move when editions are added.
    pub fn unpublished() -> Self {
        use rlmesh_proto::core::v1::AutoresetMode;
        Self {
            default_max_episode_steps: 100_000,
            trial_index_option_key: "trial_index".to_string(),
            driver_resets: None,
            success_info_keys: ["is_success", "success", "task_success"]
                .map(str::to_string)
                .to_vec(),
            reset_modes: &[AutoresetMode::Disabled, AutoresetMode::Unspecified],
        }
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
    fn the_declaration_else_the_oldest_known_edition() {
        let oldest = rlmesh_proto::Edition::ALL[0].name();
        for declared in [None, Some("  ")] {
            assert_eq!(resolve_workflow_edition(declared).unwrap(), oldest);
        }
        assert_eq!(
            resolve_workflow_edition(Some(" 2026.12 ")).unwrap(),
            "2026.12"
        );
        let renamed = resolve_workflow_edition(Some("2026.10")).unwrap_err();
        assert!(renamed.to_string().contains("declare 2026.12"), "{renamed}");
        let err = resolve_workflow_edition(Some("2099.01")).unwrap_err();
        assert!(err.to_string().contains("\"2099.01\""), "{err}");
    }

    #[test]
    fn the_unpublished_fallback_is_fixed_values_that_never_follow_an_edition() {
        use rlmesh_proto::core::v1::AutoresetMode;
        let fallback = DriverDefaults::unpublished();
        assert_eq!(fallback.default_max_episode_steps, 100_000);
        assert_eq!(fallback.trial_index_option_key, "trial_index");
        assert_eq!(fallback.driver_resets, None);
        assert_eq!(
            fallback.success_info_keys,
            ["is_success", "success", "task_success"]
        );
        assert!(fallback.driver_resets(AutoresetMode::Disabled));
        assert!(fallback.driver_resets(AutoresetMode::Unspecified));
        assert!(!fallback.driver_resets(AutoresetMode::NextStep));
    }

    #[test]
    fn every_edition_sends_the_trial_ordinal_under_the_key_the_runtime_hardcodes() {
        for edition in rlmesh_proto::Edition::ALL {
            assert_eq!(
                rlmesh_proto::defaults(*edition).trial_index_option_key,
                crate::run::runtime::TRIAL_INDEX_OPTION,
                "{edition} changes the trial-index key: env/wire.rs (lane fan-out of grouped \
                 resets), run/plan.rs and doctor/env.rs still send TRIAL_INDEX_OPTION, so read \
                 the published key there too"
            );
            assert_eq!(
                rlmesh_proto::defaults(*edition).conformance_warning_info_key,
                rlmesh_proto::defaults(rlmesh_proto::Edition::current())
                    .conformance_warning_info_key,
                "{edition} changes the conformance-warning key: env/wire.rs \
                 (inject_conformance_warnings) and the Python server's py_environment.rs \
                 (inject_conformance_warnings) still write the current edition's key, so \
                 write the published key there too"
            );
        }
    }

    #[test]
    fn a_type_declares_one_edition_under_either_name() {
        let both = |a: Option<&str>, b: Option<&str>| {
            declared_edition(a.map(str::to_string), b.map(str::to_string))
        };
        assert_eq!(
            both(Some("2026.12"), None).unwrap().as_deref(),
            Some("2026.12")
        );
        assert_eq!(
            both(None, Some("2026.12")).unwrap().as_deref(),
            Some("2026.12")
        );
        assert_eq!(
            both(Some(" 2026.12"), Some("2026.12 ")).unwrap().as_deref(),
            Some(" 2026.12")
        );
        assert_eq!(both(Some("  "), None).unwrap(), None);
        let err = both(Some("2026.12"), Some("2027.06")).unwrap_err();
        assert_eq!(err.class(), crate::ErrorClass::ValueError);
        assert!(
            err.to_string().contains("edition = \"2026.12\"")
                && err.to_string().contains("workflow_edition = \"2027.06\""),
            "{err}"
        );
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
