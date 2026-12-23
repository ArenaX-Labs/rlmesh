//! The error a served env reports, and its code.
#![allow(missing_docs)]
use thiserror::Error;

/// Environment errors (from the environment itself).
#[derive(Debug, Error)]
pub struct EnvError {
    /// Error code
    pub code: EnvErrorCode,
    /// Human-readable message
    pub message: String,
    /// Whether this error is recoverable
    pub is_recoverable: bool,
    /// Debug information
    pub debug_info: Option<String>,
}

impl std::fmt::Display for EnvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{:?}] {}", self.code, self.message)
    }
}

/// Environment error codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum EnvErrorCode {
    /// Invalid action
    InvalidAction,
    /// Well-formed request for a feature this peer does not support yet
    Unsupported,
    /// Internal error
    Internal,
}

impl EnvError {
    /// Create a new environment error.
    pub fn new(code: EnvErrorCode, message: impl Into<String>) -> Self {
        let is_recoverable = matches!(
            code,
            EnvErrorCode::InvalidAction | EnvErrorCode::Unsupported
        );
        Self {
            code,
            message: message.into(),
            is_recoverable,
            debug_info: None,
        }
    }
}

/// Why an env call failed.
#[derive(Error, Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum EnvRuntimeError {
    /// A space the env cannot serve.
    #[error("invalid space: {0}")]
    InvalidSpace(String),
    /// A value that does not fit its space.
    #[error("invalid value: {0}")]
    InvalidValue(String),
    /// A failure that ends the session.
    #[error("runtime error: {0}")]
    Runtime(String),
    /// A failure the session survives.
    #[error("recoverable runtime error: {0}")]
    Recoverable(String),
    /// A built-in Python exception, so a client can raise the same class.
    #[error("{class}: {message}")]
    Raised {
        /// The exception class, such as `ValueError`.
        class: String,
        /// Its message.
        message: String,
        /// Whether the session survives it.
        recoverable: bool,
    },
}

impl EnvRuntimeError {
    /// Whether the session stays usable after this error.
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
