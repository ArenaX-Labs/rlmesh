//! A pair channel's crypto suites, by name and from the environment.

use crate::crypto::Security;
use crate::crypto::suite::{self, Suites};
use crate::error::SessionError;

pub use crate::crypto::suite::SUITES_VAR;

/// Set to `1` (or `true`, `yes`) to let a side whose allowed suites all have a post-quantum key
/// exchange run with integrity-only payloads, which such a key exchange does not protect; `0`,
/// `false`, `no`, empty or unset leave the guard on. Any other value is refused.
pub const PQ_INTEGRITY_VAR: &str = "RLMESH_PAIR_ALLOW_PQ_INTEGRITY";

/// The value of environment variable `var`, trimmed: `None` when unset, empty or only
/// whitespace, which every entry point reads as unset.
///
/// # Errors
/// [`SessionError::Config`] naming the variable for a value that is not Unicode (never echoing
/// its bytes).
pub(crate) fn env_text(var: &str) -> Result<Option<String>, SessionError> {
    match std::env::var(var) {
        Ok(text) if text.trim().is_empty() => Ok(None),
        Ok(text) => Ok(Some(text.trim().to_owned())),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => {
            Err(SessionError::Config(format!("{var} is not valid Unicode")))
        }
    }
}

/// The suites [`SUITES_VAR`] names (`None`: unset, empty or only whitespace).
///
/// # Errors
/// [`SessionError::Config`] naming the variable for an unknown name, an oversized list, an
/// empty entry list (`,`) or a value that is not Unicode.
pub fn suites_from_env() -> Result<Option<Suites>, SessionError> {
    env_text(SUITES_VAR)?
        .map(|text| {
            Suites::parse(&text).map_err(|err| SessionError::Config(format!("{SUITES_VAR}: {err}")))
        })
        .transpose()
}

/// The suites a side allows: `given`, else what [`SUITES_VAR`] names, else the default
/// (classical only).
///
/// # Errors
/// As [`suites_from_env`].
pub fn allowed_suites(given: Option<&Suites>) -> Result<Suites, SessionError> {
    match given {
        Some(suites) => Ok(suites.clone()),
        None => Ok(suites_from_env()?.unwrap_or_default()),
    }
}

/// Whether [`PQ_INTEGRITY_VAR`] allows post-quantum suites with integrity-only payloads.
///
/// # Errors
/// [`SessionError::Config`] naming the variable for a value other than those it documents.
pub fn pq_integrity_from_env() -> Result<bool, SessionError> {
    match env_text(PQ_INTEGRITY_VAR)?.map(|v| v.to_ascii_lowercase()) {
        None => Ok(false),
        Some(v) if matches!(v.as_str(), "1" | "true" | "yes") => Ok(true),
        Some(v) if matches!(v.as_str(), "0" | "false" | "no") => Ok(false),
        Some(_) => Err(SessionError::Config(format!(
            "{PQ_INTEGRITY_VAR} must be 1 or 0 (true/false, yes/no)"
        ))),
    }
}

/// Refuses, at start-up, allowed suites that all need a post-quantum key exchange beside
/// integrity-only payloads (`level`), unless `allow` or [`PQ_INTEGRITY_VAR`] says so.
///
/// # Errors
/// [`SessionError::Config`] saying what to change.
pub fn check_suite_policy(
    suites: &Suites,
    level: Security,
    allow: bool,
) -> Result<(), SessionError> {
    let allow = allow || pq_integrity_from_env()?;
    suite::check_policy(suites, level == Security::Seal, allow)
        .map_err(|why| SessionError::Config(format!("{why} ({PQ_INTEGRITY_VAR}=1 allows it)")))
}
