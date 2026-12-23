//! A participant runs at its declared edition, else at the oldest this build knows, so that a new
//! edition never moves one that declares none. Nothing is negotiated.
#![allow(missing_docs)]

use crate::{Error, Result};

/// The newest: the one to declare in new source.
pub const CURRENT_WORKFLOW_EDITION: &str = "2026.12";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Edition {
    E2026_12,
}

impl Edition {
    /// Oldest first.
    pub const ALL: &'static [Edition] = &[Edition::E2026_12];

    pub const fn name(&self) -> &'static str {
        match self {
            Edition::E2026_12 => "2026.12",
        }
    }

    pub fn current() -> Edition {
        Edition::parse(CURRENT_WORKFLOW_EDITION).expect("CURRENT_WORKFLOW_EDITION names an arm")
    }

    pub fn undeclared() -> Edition {
        let names: Vec<&str> = Edition::ALL.iter().map(Edition::name).collect();
        Edition::parse(undeclared_in(&names)).expect("undeclared_in picks a known name")
    }

    /// `None` while the oldest and the current edition are the same.
    pub fn undeclared_notice() -> Option<String> {
        let names: Vec<&str> = Edition::ALL.iter().map(Edition::name).collect();
        undeclared_notice_in(&names)
    }

    pub fn parse(edition: &str) -> std::result::Result<Edition, UnknownEdition> {
        let name = edition.trim();
        Edition::ALL
            .iter()
            .copied()
            .find(|edition| edition.name() == name)
            .ok_or_else(|| UnknownEdition(name.to_string()))
    }
}

pub fn undeclared_in<'a>(known: &[&'a str]) -> &'a str {
    known
        .first()
        .copied()
        .expect("a build knows at least one edition")
}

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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnknownEdition(String);

impl UnknownEdition {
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

pub fn renamed_edition_hint(name: &str) -> Option<&'static str> {
    (name.trim() == "2026.10").then_some(
        "2026.10 was the provisional name of 2026.12, which replaces it: declare 2026.12",
    )
}

/// To change one is a new edition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EditionDefaults {
    /// So that a broken termination truncates the episode instead of hanging the run.
    pub default_max_episode_steps: i64,

    pub trial_index_option_key: &'static str,

    /// The modes in which the driver sends the resets, not the env.
    pub driver_owned_reset_modes: &'static [rlmesh_spaces::AutoresetMode],

    /// In priority order: the first bool or number decides, by truthiness; a key of another kind is
    /// skipped.
    pub success_info_keys: &'static [&'static str],

    pub conformance_warning_info_key: &'static str,
}

static DEFAULTS_2026_12: EditionDefaults = EditionDefaults {
    default_max_episode_steps: 100_000,
    trial_index_option_key: "trial_index",
    driver_owned_reset_modes: &[rlmesh_spaces::AutoresetMode::Disabled],
    success_info_keys: &["is_success", "success", "task_success"],
    conformance_warning_info_key: "rlmesh.conformance.warning",
};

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

pub fn validate_workflow_edition(edition: &str) -> Result<String> {
    Edition::parse(edition)
        .map(|edition| edition.name().to_string())
        .map_err(|unknown| Error::invalid_argument(unknown.to_string()))
}

/// A blank value declares nothing.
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

/// What a driver assumes for an env: read from what the env published, never from an edition's
/// name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DriverDefaults {
    pub default_max_episode_steps: i64,
    pub trial_index_option_key: String,
    /// `None` decides by the env's autoreset mode.
    pub driver_resets: Option<bool>,
    /// In priority order.
    pub success_info_keys: Vec<String>,
    reset_modes: &'static [rlmesh_spaces::AutoresetMode],
}

impl DriverDefaults {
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

    /// Written out, not read from an edition: they never move when one is added.
    pub fn unpublished() -> Self {
        use rlmesh_spaces::AutoresetMode;
        Self {
            default_max_episode_steps: 100_000,
            trial_index_option_key: "trial_index".to_string(),
            driver_resets: None,
            success_info_keys: ["is_success", "success", "task_success"]
                .map(str::to_string)
                .to_vec(),
            reset_modes: &[AutoresetMode::Disabled],
        }
    }

    pub fn published(edition: Edition, mode: rlmesh_spaces::AutoresetMode) -> Self {
        let mut defaults = Self::of(edition);
        defaults.driver_resets = Some(defaults.driver_resets(mode));
        defaults
    }

    pub fn driver_resets(&self, mode: rlmesh_spaces::AutoresetMode) -> bool {
        self.driver_resets
            .unwrap_or_else(|| self.reset_modes.contains(&mode))
    }

    /// `None` until resets are decided.
    pub fn to_json(&self) -> Option<serde_json::Value> {
        Some(serde_json::json!({
            "default_max_episode_steps": self.default_max_episode_steps,
            "trial_index_option_key": self.trial_index_option_key,
            "driver_resets": self.driver_resets?,
            "success_info_keys": self.success_info_keys,
        }))
    }

    /// An error is a broken peer, not an edition this build does not know.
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

/// `None` for an edition this build does not know.
pub fn described_driver_defaults(
    edition: &str,
    mode: rlmesh_spaces::AutoresetMode,
) -> Option<serde_json::Value> {
    let edition = Edition::parse(edition).ok()?;
    DriverDefaults::published(edition, mode).to_json()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_editions_are_the_ones_the_protocol_crate_names() {
        let names: Vec<&str> = Edition::ALL.iter().map(Edition::name).collect();
        assert_eq!(names, rlmesh_protocol::wire::version::WORKFLOW_EDITIONS);
        assert_eq!(names.last(), Some(&CURRENT_WORKFLOW_EDITION));
    }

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
            let error = validate_workflow_edition(name).expect_err("not a known edition");
            assert_eq!(error.class(), crate::ErrorClass::ValueError, "{name:?}");
            assert_eq!(error.to_string(), message);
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
        use rlmesh_spaces::AutoresetMode;
        let fallback = DriverDefaults::unpublished();
        assert_eq!(fallback.default_max_episode_steps, 100_000);
        assert_eq!(fallback.trial_index_option_key, "trial_index");
        assert_eq!(fallback.driver_resets, None);
        assert_eq!(
            fallback.success_info_keys,
            ["is_success", "success", "task_success"]
        );
        assert!(fallback.driver_resets(AutoresetMode::Disabled));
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
}
