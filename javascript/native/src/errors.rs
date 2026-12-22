use napi::{Error, Status};
use rlmesh::ErrorClass;
use rlmesh_session::SessionError;
use rlmesh_session::sdk::ErrorKind;

/// An error the package throws with `code`: the message's first line carries it.
pub(super) fn error(code: &str, message: impl std::fmt::Display) -> Error {
    Error::new(Status::GenericFailure, format!("{code}\n{message}"))
}

/// A failure with no code of its own.
pub(super) fn failed(message: impl std::fmt::Display) -> Error {
    error("FAILED", message)
}

/// A wrong argument: the package throws a `RangeError`.
pub(super) fn invalid(message: impl std::fmt::Display) -> Error {
    error("RANGE", message)
}

pub(super) fn session_err(err: SessionError) -> Error {
    match (ErrorKind::of(&err), err) {
        (
            ErrorKind::Refused(status),
            SessionError::Rejected(refusal) | SessionError::Unverified(refusal),
        ) if status == "INVALID_REQUEST" => invalid(refusal.message),
        (
            ErrorKind::Refused(status),
            SessionError::Rejected(refusal) | SessionError::Unverified(refusal),
        ) => error(&status, refusal.message),
        (ErrorKind::Refused(status), err) => error(&status, err),
        (_, err @ SessionError::TakenOver(_)) => error("NAME_TAKEN", err),
        (ErrorKind::Timeout, err) => error("TIMEOUT", err),
        (ErrorKind::Value, err) => invalid(err),
        (ErrorKind::Session, err) => failed(err),
    }
}

/// An error of serving or running an environment or a model.
pub(super) fn core_err(err: &rlmesh::Error) -> Error {
    let code = match err.class() {
        ErrorClass::ValueError => "RANGE",
        ErrorClass::TypeError => "TYPE",
        ErrorClass::AdapterResolutionError => "ADAPTER",
        ErrorClass::EnvironmentException | ErrorClass::RecoverableEnvironmentException => {
            "ENVIRONMENT"
        }
        ErrorClass::ModelException => "MODEL",
        ErrorClass::ProtocolException => "INCOMPATIBLE",
        ErrorClass::ConnectionError => "UNREACHABLE",
        ErrorClass::TimeoutError => "TIMEOUT",
        ErrorClass::KeyboardInterrupt => "INTERRUPTED",
        _ => "FAILED",
    };
    error(code, err)
}
