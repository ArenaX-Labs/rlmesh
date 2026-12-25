//! What a process reads from its environment variables and refuses by name when it is mistyped.

use rlmesh_spaces::spaces::ValidationPolicy;

use crate::{Error, Result};

const VALIDATION_POLICY: &str = "RLMESH_VALIDATION_POLICY";
pub(crate) const FRAME_HISTORY_LIMIT: &str = "RLMESH_FRAME_HISTORY_LIMIT_BYTES";
pub(crate) const FRAME_HISTORY_LIMIT_DEFAULT: u64 = 2 << 30;
pub(crate) const EPISODE_CAPACITY: &str = "RLMESH_EPISODE_CAPACITY";
pub(crate) const EPISODE_CAPACITY_DEFAULT: usize = 65_536;

/// What an env does with a value outside its space's range.
pub fn validation_policy() -> Result<ValidationPolicy> {
    policy_from(text(VALIDATION_POLICY)?)
}

/// The live episodes one model tracks before it refuses a new one.
pub fn episode_capacity() -> Result<usize> {
    let given = number(EPISODE_CAPACITY, text(EPISODE_CAPACITY)?, "episodes")?;
    Ok(given.map_or(EPISODE_CAPACITY_DEFAULT, |given| {
        usize::try_from(given).unwrap_or(usize::MAX).max(1)
    }))
}

pub(crate) fn frame_history_limit() -> Result<u64> {
    let given = number(FRAME_HISTORY_LIMIT, text(FRAME_HISTORY_LIMIT)?, "bytes")?;
    Ok(given.unwrap_or(FRAME_HISTORY_LIMIT_DEFAULT))
}

/// Why this process would refuse to serve or run, one reason for each mistyped variable.
pub fn mistyped() -> Vec<Error> {
    [
        validation_policy().err(),
        episode_capacity().err(),
        frame_history_limit().err(),
    ]
    .into_iter()
    .flatten()
    .collect()
}

/// A blank value counts as unset.
fn text(name: &str) -> Result<Option<String>> {
    match std::env::var(name) {
        Ok(text) => Ok(Some(text.trim().to_owned()).filter(|text| !text.is_empty())),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => Err(Error::invalid_argument(format!(
            "{name} is not valid Unicode"
        ))),
    }
}

fn policy_from(given: Option<String>) -> Result<ValidationPolicy> {
    let Some(given) = given else {
        return Ok(ValidationPolicy::default());
    };
    match given.to_ascii_lowercase().as_str() {
        "warn" => Ok(ValidationPolicy::Warn),
        "strict" => Ok(ValidationPolicy::Strict),
        "off" => Ok(ValidationPolicy::Off),
        _ => Err(Error::invalid_argument(format!(
            "{VALIDATION_POLICY}={given:?} is unknown; it takes \"warn\", \"strict\" or \"off\""
        ))),
    }
}

fn number(name: &str, given: Option<String>, unit: &str) -> Result<Option<u64>> {
    given
        .map(|given| {
            given.parse().map_err(|_| {
                Error::invalid_argument(format!(
                    "{name}={given:?} is not a number; it takes a whole number of {unit}"
                ))
            })
        })
        .transpose()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_policy_is_one_of_its_three_words_or_refused_by_name() {
        let policy = |given: &str| policy_from(Some(given.into()));
        assert_eq!(policy_from(None).unwrap(), ValidationPolicy::Warn);
        assert_eq!(policy("warn").unwrap(), ValidationPolicy::Warn);
        assert_eq!(policy("Strict").unwrap(), ValidationPolicy::Strict);
        assert_eq!(policy("OFF").unwrap(), ValidationPolicy::Off);
        assert_eq!(
            policy("strikt").unwrap_err().to_string(),
            "RLMESH_VALIDATION_POLICY=\"strikt\" is unknown; it takes \"warn\", \"strict\" or \"off\""
        );
    }

    #[test]
    #[allow(unsafe_code)]
    fn every_mistyped_variable_is_named_and_a_blank_one_is_unset() {
        // SAFETY: nextest runs each test in a process of its own.
        unsafe {
            std::env::set_var(VALIDATION_POLICY, " ");
            std::env::set_var(EPISODE_CAPACITY, "0");
        }
        assert!(mistyped().is_empty());
        assert_eq!(episode_capacity().unwrap(), 1);
        for name in [VALIDATION_POLICY, EPISODE_CAPACITY, FRAME_HISTORY_LIMIT] {
            // SAFETY: as above.
            unsafe { std::env::set_var(name, "strikt") };
        }
        let named: Vec<String> = mistyped().iter().map(Error::to_string).collect();
        assert_eq!(named.len(), 3);
        for (error, name) in
            named
                .iter()
                .zip([VALIDATION_POLICY, EPISODE_CAPACITY, FRAME_HISTORY_LIMIT])
        {
            assert!(error.starts_with(&format!("{name}=\"strikt\"")), "{error}");
        }
    }

    #[test]
    fn a_limit_is_a_whole_number_or_refused_by_name() {
        let limit = |given: &str| number(FRAME_HISTORY_LIMIT, Some(given.into()), "bytes");
        assert_eq!(number(FRAME_HISTORY_LIMIT, None, "bytes").unwrap(), None);
        assert_eq!(limit("64").unwrap(), Some(64));
        for given in ["2GB", "-3", "1.5", "1_000"] {
            assert_eq!(
                limit(given).unwrap_err().to_string(),
                format!(
                    "RLMESH_FRAME_HISTORY_LIMIT_BYTES={given:?} is not a number; it takes a whole \
                     number of bytes"
                )
            );
        }
    }
}
