use napi::{Error, Status};
use rlmesh::ErrorClass;
use rlmesh_session::SessionError;
use rlmesh_session::sdk::ErrorKind;

/// The message's first line carries `code`, which the package puts on the error it throws.
pub(super) fn error(code: &str, message: impl std::fmt::Display) -> Error {
    Error::new(Status::GenericFailure, format!("{code}\n{message}"))
}

pub(super) fn failed(message: impl std::fmt::Display) -> Error {
    error("FAILED", message)
}

/// The package throws it as a `RangeError`.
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

pub(super) const SERVER_CLOSED: &str = "the server closed";

pub(super) fn core_err(err: &rlmesh::Error) -> Error {
    // The library classes a server that went away like one that never answered. Only the words tell.
    let text = err.to_string();
    if err.class() == ErrorClass::ConnectionError && text.contains(rlmesh::lockstep::WENT_AWAY) {
        return error("DISCONNECTED", text);
    }
    if [SERVER_CLOSED, "zenoh: session closed"]
        .iter()
        .any(|end| text.ends_with(end))
    {
        return error("DISCONNECTED", "the server closed during the run");
    }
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
    error(code, text)
}
