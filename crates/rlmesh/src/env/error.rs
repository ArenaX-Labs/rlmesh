#![allow(missing_docs)]
use thiserror::Error;

#[derive(Error, Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum EnvRuntimeError {
    #[error("invalid space: {0}")]
    InvalidSpace(String),
    #[error("invalid value: {0}")]
    InvalidValue(String),
    /// Ends the session.
    #[error("runtime error: {0}")]
    Runtime(String),
    /// The session survives it.
    #[error("recoverable runtime error: {0}")]
    Recoverable(String),
    /// A built-in Python exception, so that a client raises the same class.
    #[error("{class}: {message}")]
    Raised {
        class: String,
        message: String,
        recoverable: bool,
    },
}

impl EnvRuntimeError {
    #[must_use]
    pub fn is_recoverable(&self) -> bool {
        match self {
            Self::Raised { recoverable, .. } => *recoverable,
            other => matches!(
                other,
                Self::InvalidSpace(_) | Self::InvalidValue(_) | Self::Recoverable(_)
            ),
        }
    }
}
