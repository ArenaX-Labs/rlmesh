#![allow(missing_docs)]
use thiserror::Error;

#[derive(Debug, Error)]
pub struct EnvError {
    pub code: EnvErrorCode,
    pub message: String,
    pub is_recoverable: bool,
    pub debug_info: Option<String>,
}

impl std::fmt::Display for EnvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{:?}] {}", self.code, self.message)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum EnvErrorCode {
    InvalidAction,
    Unsupported,
    Internal,
}

impl EnvError {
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
