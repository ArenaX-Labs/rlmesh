//! 1-6 segments of `[a-z][a-z0-9_]*` joined by `/`, so every path is a run of valid Zenoh key
//! chunks and every segment an identifier in Python, Rust and C#. Segments starting with `_` are
//! reserved and never declared.

#[allow(unused_imports)]
use crate::prelude::*;

use core::fmt;
use core::str::FromStr;

use crate::wire::ids::IdError;
use crate::wire::part::PartLimits;

pub const MAX_DEPTH: usize = 6;
pub const MAX_SEGMENT_LEN: usize = 32;
pub const MAX_PATH_LEN: usize = 96;
pub const APPLIED: &str = "_applied";

pub fn is_identifier(segment: &str, max: usize) -> bool {
    let bytes = segment.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= max
        && bytes[0].is_ascii_lowercase()
        && bytes
            .iter()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'_')
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PartPath(String);

impl PartPath {
    pub fn new(path: impl Into<String>) -> Result<Self, IdError> {
        Self::within(path, &PartLimits::ROBOT)
    }

    pub fn within(path: impl Into<String>, limits: &PartLimits) -> Result<Self, IdError> {
        let path = path.into();
        let refuse = |reason: &str| Err(IdError::new("path", &path, reason));
        if path.is_empty() || path.len() > limits.path_bytes {
            return refuse(&format!("must be 1-{} bytes", limits.path_bytes));
        }
        let mut depth = 0;
        for segment in path.split('/') {
            depth += 1;
            if segment.starts_with('_') {
                return refuse("segments starting with `_` are reserved");
            }
            if !is_identifier(segment, MAX_SEGMENT_LEN) {
                return refuse("segments must be 1-32 characters of [a-z][a-z0-9_]*");
            }
        }
        if depth > limits.depth {
            return refuse(&format!("must have at most {} segments", limits.depth));
        }
        Ok(Self(path))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn applied(&self) -> String {
        format!("{}/{APPLIED}", self.0)
    }
}

impl fmt::Display for PartPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl FromStr for PartPath {
    type Err = IdError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::new(s)
    }
}

impl AsRef<str> for PartPath {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_follow_the_syntax() {
        for good in [
            "arm",
            "arm/tcp",
            "left/wrist/cam",
            "a/b/c/d/e/f",
            "x9_y",
            &"a".repeat(32),
        ] {
            assert!(PartPath::new(good).is_ok(), "{good:?} refused");
        }
        let long = format!("{}/{}/{}", "a".repeat(32), "b".repeat(32), "c".repeat(32));
        assert_eq!(long.len(), 98);
        for bad in [
            "",
            "/arm",
            "arm/",
            "arm//tcp",
            "Arm",
            "wrist-cam",
            "wrist.cam",
            "9arm",
            "_session/episode",
            "arm/_applied",
            "a/b/c/d/e/f/g",
            "arm/*",
            "arm/**",
            "@adv",
            "a b",
            &"a".repeat(33),
            &long,
        ] {
            assert!(PartPath::new(bad).is_err(), "{bad:?} accepted");
        }
        let deep = |levels: usize| vec!["s".repeat(32); levels].join("/");
        assert!(PartPath::within(deep(32), &PartLimits::ENV).is_ok());
        for bad in [deep(33), "s/".repeat(32) + "s", "s".repeat(33), "_s".into()] {
            assert!(PartPath::within(bad, &PartLimits::ENV).is_err());
        }
        let path = PartPath::new("arm/tcp").expect("path");
        assert_eq!(path.applied(), "arm/tcp/_applied");
        assert!(is_identifier("rlmesh", 32) && !is_identifier("", 32));
    }
}
