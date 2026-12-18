//! A pair channel's crypto suites, by name and from the environment.

use crate::crypto::Security;
use crate::crypto::suite::{self, Suites};
use crate::error::SessionError;

pub use crate::crypto::suite::SUITES_VAR;

/// Set to `1` (or `true`) to let a side whose allowed suites all have a post-quantum key exchange
/// run with integrity-only payloads, which such a key exchange does not protect.
pub const PQ_INTEGRITY_VAR: &str = "RLMESH_PAIR_ALLOW_PQ_INTEGRITY";

/// The suites [`SUITES_VAR`] names (`None`: unset or empty).
///
/// # Errors
/// [`SessionError::Config`] naming the variable for an unknown name or an oversized list.
pub fn suites_from_env() -> Result<Option<Suites>, SessionError> {
    match std::env::var(SUITES_VAR) {
        Ok(text) if !text.trim().is_empty() => Suites::parse(&text)
            .map(Some)
            .map_err(|err| SessionError::Config(format!("{SUITES_VAR}: {err}"))),
        _ => Ok(None),
    }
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
pub fn pq_integrity_from_env() -> bool {
    std::env::var(PQ_INTEGRITY_VAR)
        .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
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
    let allow = allow || pq_integrity_from_env();
    suite::check_policy(suites, level == Security::Seal, allow)
        .map_err(|why| SessionError::Config(format!("{why} ({PQ_INTEGRITY_VAR}=1 allows it)")))
}
