use rlmesh_session::SessionError;
use serde_json::{Value, json};

use crate::{EnvironmentError, ErrorCode};

/// In the text of an error whose server was reached and then stopped, exited or ended the
/// connection. One that no longer answers is said to have gone silent instead.
pub const WENT_AWAY: &str = "went away before it answered";

/// The text of [`GymError::Stopped`]: a call that finds out on its own way to the env fails with it.
pub const STOPPED_SERVING: &str = "the env stopped serving";

#[derive(Debug, thiserror::Error)]
pub enum GymError {
    #[error("{0}")]
    Map(String),
    #[error("malformed lockstep message: {0}")]
    Malformed(String),
    #[error("{0}")]
    Value(String),
    #[error("env error: {}", .0.message)]
    Env(EnvironmentError),
    #[error("lockstep step refused: {0}")]
    Refused(String),
    #[error("no lockstep reply within {0:?}")]
    Timeout(std::time::Duration),
    #[error(transparent)]
    Session(#[from] SessionError),
    #[error(transparent)]
    Wire(#[from] rlmesh_session::wire::WireError),
    #[error("the lockstep link is closed: {0}")]
    Closed(String),
    /// The call never reached the env.
    #[error("{}", STOPPED_SERVING)]
    Stopped,
    #[error("{0}")]
    Config(String),
}

impl GymError {
    pub fn env(code: ErrorCode, message: impl Into<String>, recoverable: bool) -> Self {
        Self::Env(EnvironmentError {
            code,
            message: message.into(),
            is_recoverable: recoverable,
            class: None,
        })
    }

    pub fn to_failure(&self) -> EnvironmentError {
        let failure = |code, message: String| EnvironmentError {
            code,
            message,
            is_recoverable: false,
            class: None,
        };
        match self {
            Self::Env(error) => error.clone(),
            Self::Refused(message) => failure(ErrorCode::NotReady, message.clone()),
            Self::Malformed(message) => failure(ErrorCode::InvalidAction, message.clone()),
            Self::Stopped => failure(ErrorCode::Closed, self.to_string()),
            other => failure(ErrorCode::Internal, other.to_string()),
        }
    }

    pub fn is_recoverable(&self) -> bool {
        match self {
            Self::Env(error) => error.is_recoverable,
            Self::Timeout(_) => true,
            _ => false,
        }
    }

    /// Whether the same call can succeed later. A robot name the session never sees reads as one
    /// not joined yet.
    pub fn is_transient(&self) -> bool {
        match self {
            Self::Env(error) => error.is_recoverable,
            Self::Timeout(_) | Self::Closed(_) | Self::Stopped => true,
            Self::Session(error) => session_transient(error),
            Self::Map(_)
            | Self::Malformed(_)
            | Self::Value(_)
            | Self::Refused(_)
            | Self::Wire(_)
            | Self::Config(_) => false,
        }
    }
}

fn session_transient(error: &SessionError) -> bool {
    use rlmesh_session::wire::CtlStatus;
    match error {
        SessionError::Zenoh(_)
        | SessionError::NoReply(_)
        | SessionError::Pending { .. }
        | SessionError::Ended(_)
        | SessionError::Timeout(..)
        | SessionError::Io(_)
        | SessionError::Closed => true,
        SessionError::Rejected(refusal) | SessionError::Unverified(refusal) => matches!(
            refusal.status,
            CtlStatus::StaleEpoch
                | CtlStatus::StaleToken
                | CtlStatus::InvalidTransition
                | CtlStatus::LeaseBusy
                | CtlStatus::GroupBusy
                | CtlStatus::NotReady
                | CtlStatus::NotPresent
        ),
        _ => false,
    }
}

const CODES: [ErrorCode; 10] = [
    ErrorCode::Unspecified,
    ErrorCode::Timeout,
    ErrorCode::InvalidAction,
    ErrorCode::NotReady,
    ErrorCode::Busy,
    ErrorCode::Unsupported,
    ErrorCode::Internal,
    ErrorCode::Crashed,
    ErrorCode::Cancelled,
    ErrorCode::Closed,
];

pub fn failure_to_json(failure: &EnvironmentError) -> Vec<u8> {
    let mut value = json!({
        "code": failure.code.as_str(),
        "message": failure.message,
        "recoverable": failure.is_recoverable,
    });
    if let Some(class) = &failure.class {
        value["class"] = json!(class);
    }
    value.to_string().into_bytes()
}

/// A code this build does not know reads as [`ErrorCode::Internal`].
pub fn failure_from_json(bytes: &[u8]) -> Option<EnvironmentError> {
    let value: Value = serde_json::from_slice(bytes).ok()?;
    let code = value.get("code")?.as_str()?;
    Some(EnvironmentError {
        code: CODES
            .into_iter()
            .find(|c| c.as_str() == code)
            .unwrap_or(ErrorCode::Internal),
        message: value.get("message")?.as_str()?.to_string(),
        is_recoverable: value.get("recoverable")?.as_bool()?,
        class: value
            .get("class")
            .and_then(Value::as_str)
            .map(str::to_string),
    })
}
