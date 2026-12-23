use crate::crypto::Security;
use crate::crypto::suite::{self, Suites};
use crate::error::SessionError;

pub use crate::crypto::suite::SUITES_VAR;

/// Lets a post-quantum key exchange run beside integrity-only payloads, which it does not
/// protect.
pub const PQ_INTEGRITY_VAR: &str = "RLMESH_PAIR_ALLOW_PQ_INTEGRITY";

/// A blank value counts as unset, and no error echoes a value.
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

pub fn suites_from_env() -> Result<Option<Suites>, SessionError> {
    env_text(SUITES_VAR)?
        .map(|text| {
            Suites::parse(&text).map_err(|err| SessionError::Config(format!("{SUITES_VAR}: {err}")))
        })
        .transpose()
}

pub fn allowed_suites(given: Option<&Suites>) -> Result<Suites, SessionError> {
    match given {
        Some(suites) => Ok(suites.clone()),
        None => Ok(suites_from_env()?.unwrap_or_default()),
    }
}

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

pub fn check_suite_policy(
    suites: &Suites,
    level: Security,
    allow: bool,
) -> Result<(), SessionError> {
    let allow = allow || pq_integrity_from_env()?;
    suite::check_policy(suites, level == Security::Seal, allow)
        .map_err(|why| SessionError::Config(format!("{why} ({PQ_INTEGRITY_VAR}=1 allows it)")))
}
