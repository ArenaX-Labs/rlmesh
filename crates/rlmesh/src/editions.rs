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

/// The newest workflow edition this build knows: the one to declare in new source,
/// a bare `YYYY.MM`, the same on every build of a release line. A participant that
/// declares nothing runs at [`Edition::undeclared`], not this.
pub const CURRENT_WORKFLOW_EDITION: &str = "2026.12";

/// A workflow edition this build knows: one row of behavioural defaults.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Edition {
    /// The `2026.12` edition.
    E2026_12,
}

impl Edition {
    /// Every edition this build knows, oldest first.
    pub const ALL: &'static [Edition] = &[Edition::E2026_12];

    /// The edition's `YYYY.MM` name.
    pub const fn name(&self) -> &'static str {
        match self {
            Edition::E2026_12 => "2026.12",
        }
    }

    /// The newest edition this build knows ([`CURRENT_WORKFLOW_EDITION`]): the one to
    /// declare in new source.
    pub fn current() -> Edition {
        Edition::parse(CURRENT_WORKFLOW_EDITION).expect("CURRENT_WORKFLOW_EDITION names an arm")
    }

    /// The edition a participant that declares none runs at: the oldest this build
    /// knows, so adding an edition never moves an undeclared participant.
    pub fn undeclared() -> Edition {
        let names: Vec<&str> = Edition::ALL.iter().map(Edition::name).collect();
        Edition::parse(undeclared_in(&names)).expect("undeclared_in picks a known name")
    }

    /// What a participant that declares no edition is told, when declaring one would
    /// change its defaults: `None` while the oldest and current editions are the same.
    pub fn undeclared_notice() -> Option<String> {
        let names: Vec<&str> = Edition::ALL.iter().map(Edition::name).collect();
        undeclared_notice_in(&names)
    }

    /// Resolve an edition name to the edition it names.
    ///
    /// # Errors
    /// [`UnknownEdition`] when this build does not know the name, typically an
    /// edition from a newer release.
    pub fn parse(edition: &str) -> std::result::Result<Edition, UnknownEdition> {
        let name = edition.trim();
        Edition::ALL
            .iter()
            .copied()
            .find(|edition| edition.name() == name)
            .ok_or_else(|| UnknownEdition(name.to_string()))
    }
}

/// The edition an undeclared participant runs at among `known`, oldest first.
pub fn undeclared_in<'a>(known: &[&'a str]) -> &'a str {
    known
        .first()
        .copied()
        .expect("a build knows at least one edition")
}

/// The notice for an undeclared participant among `known`, oldest first.
pub fn undeclared_notice_in(known: &[&str]) -> Option<String> {
    let (oldest, newest) = (undeclared_in(known), *known.last()?);
    (oldest != newest).then(|| {
        format!(
            "no workflow edition declared; using {oldest}, the oldest this build knows; \
             declare edition = \"{newest}\" for the current one"
        )
    })
}

impl std::fmt::Display for Edition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// An edition name this build does not know.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnknownEdition(String);

impl UnknownEdition {
    /// The rejected name, trimmed.
    pub fn name(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for UnknownEdition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let known = Edition::ALL
            .iter()
            .map(Edition::name)
            .collect::<Vec<_>>()
            .join(", ");
        write!(
            f,
            "workflow edition {:?} is unknown to this rlmesh build, which knows {known}; ",
            self.0
        )?;
        match renamed_edition_hint(&self.0) {
            Some(hint) => f.write_str(hint),
            None => write!(
                f,
                "upgrade the rlmesh runtime to a release that knows {:?}, or rebuild the image \
                 on a release whose edition this runtime knows",
                self.0
            ),
        }
    }
}

impl std::error::Error for UnknownEdition {}

/// What to declare instead of an edition name a release once used and replaced.
pub fn renamed_edition_hint(name: &str) -> Option<&'static str> {
    (name.trim() == "2026.10").then_some(
        "2026.10 was the provisional name of 2026.12, which replaces it: declare 2026.12",
    )
}

/// The defaults one [`Edition`] promises: the values a participant would
/// otherwise hardcode, so changing one is a new edition rather than an edit to
/// a code path an older edition depends on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EditionDefaults {
    /// Per-episode step bound applied when the session sets no explicit
    /// `max_episode_steps` and the runtime owns resets, so a broken termination
    /// condition surfaces as a truncation instead of hanging the run.
    pub default_max_episode_steps: i64,

    /// The single reserved `ResetRequest.options` key this edition defines.
    pub trial_index_option_key: &'static str,

    /// The autoreset modes under which the RUNTIME owns lane restarts (it issues
    /// the `Reset`s), as opposed to the env rolling its own lanes.
    pub driver_owned_reset_modes: &'static [rlmesh_proto::core::v1::AutoresetMode],

    /// The `final_info` keys this edition reads an episode's task outcome from,
    /// in priority order: the first key holding a bool, integer, or number
    /// decides, a numeric value coercing by truthiness (`1`/`1.0` → true); a key
    /// holding any other kind is skipped.
    pub success_info_keys: &'static [&'static str],

    /// The reserved info-map key a served env reports value-conformance
    /// warnings under.
    pub conformance_warning_info_key: &'static str,
}

static DEFAULTS_2026_12: EditionDefaults = EditionDefaults {
    default_max_episode_steps: 100_000,
    trial_index_option_key: "trial_index",
    driver_owned_reset_modes: &[
        rlmesh_proto::core::v1::AutoresetMode::Disabled,
        rlmesh_proto::core::v1::AutoresetMode::Unspecified,
    ],
    success_info_keys: &["is_success", "success", "task_success"],
    conformance_warning_info_key: "rlmesh.conformance.warning",
};

/// The defaults row of `edition`.
pub const fn defaults(edition: Edition) -> &'static EditionDefaults {
    match edition {
        Edition::E2026_12 => &DEFAULTS_2026_12,
    }
}

/// The newest `YYYY.MM` workflow edition this build knows: the value to paste into a
/// declaration. A participant that declares none runs at the oldest instead.
pub fn current_workflow_edition() -> &'static str {
    CURRENT_WORKFLOW_EDITION
}

/// Refuse an edition this build does not know, naming the editions it knows
/// and the remedy; return it trimmed.
///
/// # Errors
/// [`Error::InvalidArgument`] for an edition this build does not know.
pub fn validate_workflow_edition(edition: &str) -> Result<String> {
    Edition::parse(edition)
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
            if let Some(notice) = Edition::undeclared_notice() {
                static NOTICED: std::sync::Once = std::sync::Once::new();
                NOTICED.call_once(|| tracing::warn!("{notice}"));
            }
            Ok(Edition::undeclared().name().to_string())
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
    pub fn of(edition: Edition) -> Self {
        let row = defaults(edition);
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
    pub fn published(edition: Edition, mode: rlmesh_proto::core::v1::AutoresetMode) -> Self {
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
    let edition = Edition::parse(edition).ok()?;
    let mode = rlmesh_proto::core::v1::AutoresetMode::try_from(mode as i32).ok()?;
    DriverDefaults::published(edition, mode).to_json()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_undeclared_participant_runs_at_the_oldest_edition_the_build_knows() {
        assert_eq!(undeclared_in(&["2026.12"]), "2026.12");
        assert_eq!(undeclared_in(&["2026.12", "2027.06"]), "2026.12");
        assert_eq!(Edition::undeclared(), Edition::ALL[0]);
        assert_eq!(undeclared_notice_in(&["2026.12"]), None);
        let notice = undeclared_notice_in(&["2026.12", "2027.06"]).expect("a notice");
        assert!(
            notice.contains("using 2026.12") && notice.contains("edition = \"2027.06\""),
            "{notice}"
        );
    }

    #[test]
    fn the_provisional_name_points_at_the_edition_that_replaced_it() {
        let message = Edition::parse("2026.10").expect_err("unknown").to_string();
        assert!(
            message.ends_with(
                "; 2026.10 was the provisional name of 2026.12, which replaces it: declare 2026.12"
            ),
            "{message}"
        );
        assert!(
            !Edition::parse("2099.01")
                .expect_err("unknown")
                .to_string()
                .contains("provisional")
        );
    }

    #[test]
    fn every_edition_has_a_row_and_parses_by_its_name() {
        for edition in Edition::ALL {
            let row = defaults(*edition);
            assert!(!row.trial_index_option_key.is_empty());
            assert!(!row.conformance_warning_info_key.is_empty());
            assert_eq!(Edition::parse(edition.name()), Ok(*edition));
            assert_eq!(edition.to_string(), edition.name());
        }
        assert_eq!(Edition::ALL.last(), Some(&Edition::current()));
        assert!(
            Edition::ALL
                .windows(2)
                .all(|pair| pair[0].name() < pair[1].name()),
            "Edition::ALL must ascend: the undeclared edition is its first"
        );
        assert_eq!(
            Edition::parse(&format!("  {CURRENT_WORKFLOW_EDITION}  ")),
            Ok(Edition::current())
        );
    }

    #[test]
    fn an_unknown_edition_is_refused_with_the_known_ones_and_the_remedy() {
        for name in [
            "2099.01",
            "",
            "2026.10-0.2.0-alpha.1",
            "2026.10-dev.1a2b3c4d5e6f",
        ] {
            let error = Edition::parse(name).expect_err("not a known edition");
            assert_eq!(error.name(), name);
            let message = error.to_string();
            assert!(
                message.contains(&format!("{name:?}"))
                    && message.contains(CURRENT_WORKFLOW_EDITION)
                    && message.contains("upgrade the rlmesh runtime")
                    && message.contains("rebuild the image"),
                "{message}"
            );
        }
    }

    #[test]
    fn the_declaration_else_the_oldest_known_edition() {
        let oldest = Edition::ALL[0].name();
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
        for edition in Edition::ALL {
            assert_eq!(
                defaults(*edition).trial_index_option_key,
                crate::run::runtime::TRIAL_INDEX_OPTION,
                "{edition} changes the trial-index key: env/wire.rs (lane fan-out of grouped \
                 resets), the CLI's eval plan and rlmesh-doctor still send TRIAL_INDEX_OPTION, so read \
                 the published key there too"
            );
            assert_eq!(
                defaults(*edition).conformance_warning_info_key,
                defaults(Edition::current()).conformance_warning_info_key,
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
