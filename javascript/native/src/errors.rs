use napi::{Error, Status};
use rlmesh::lockstep::GymError;
use rlmesh::realtime;
use rlmesh_session::record::RecordError;
use rlmesh_session::sdk::{self, BindControllerError, ErrorKind};
use rlmesh_session::spec::BindError;
use rlmesh_session::{ControllerError, ObserveError, SendError, SessionError};
use serde_json::{Map, Value, json};

const KIND_PREFIX: &str = "rlmesh:";

pub(super) fn error(kind: &str, extra: &[(&str, Value)], message: impl Into<String>) -> Error {
    let mut head = Map::new();
    head.insert("kind".into(), kind.into());
    for (name, value) in extra {
        head.insert((*name).into(), value.clone());
    }
    Error::new(
        Status::GenericFailure,
        format!("{KIND_PREFIX}{}\n{}", Value::Object(head), message.into()),
    )
}

pub(super) fn message_of(err: &Error) -> String {
    match err.reason.split_once('\n') {
        Some((kind, message)) if kind.starts_with(KIND_PREFIX) => message.to_string(),
        _ => err.reason.clone(),
    }
}

pub(super) fn exception(message: impl Into<String>) -> Error {
    error("SessionException", &[], message)
}

pub(super) fn invalid(message: impl Into<String>) -> Error {
    error("ValueError", &[], message)
}

pub(super) fn session_err(err: SessionError) -> Error {
    match ErrorKind::of(&err) {
        ErrorKind::Refused(status) => {
            let message = match err {
                SessionError::Rejected(refusal) | SessionError::Unverified(refusal) => {
                    refusal.message
                }
                other => other.to_string(),
            };
            error("SessionRefused", &[("status", status.into())], message)
        }
        ErrorKind::Timeout => error("TimeoutError", &[], err.to_string()),
        ErrorKind::Value => invalid(err.to_string()),
        ErrorKind::Session => exception(err.to_string()),
    }
}

fn bind_err(err: BindError) -> Error {
    let problems = json!(sdk::bind_problems(&err));
    error("BindingRefused", &[("problems", problems)], err.to_string())
}

pub(super) fn binding_refused(message: String) -> Error {
    error("BindingRefused", &[("problems", json!([]))], message)
}

fn controller_err(err: ControllerError) -> Error {
    match err {
        ControllerError::Bind(err) => bind_err(err),
        ControllerError::Session(err) => session_err(err),
        // Annotations ride the wall clock's session streams; a controller
        // without them is bound through `realtime::bind`.
        ControllerError::Lockstep(robot) => binding_refused(format!(
            "binding refused: robot {robot} runs in lockstep, and a controller that publishes \
             (publishes) runs on the wall clock only"
        )),
    }
}

fn lockstep_bind_err(err: GymError) -> Error {
    match err {
        GymError::Map(why) => binding_refused(why),
        other => lockstep_err(other),
    }
}

pub(super) fn lockstep_err(err: GymError) -> Error {
    match err {
        GymError::Session(err) => session_err(err),
        GymError::Malformed(why) | GymError::Value(why) => invalid(why),
        GymError::Timeout(_) => error("TimeoutError", &[], err.to_string()),
        other => exception(other.to_string()),
    }
}

pub(super) fn realtime_bind_err(err: realtime::BindError) -> Error {
    match err {
        realtime::BindError::Controller(err) => bind_controller_err(err),
        realtime::BindError::Lockstep(err) => lockstep_bind_err(err),
    }
}

pub(super) fn bind_controller_err(err: BindControllerError) -> Error {
    match err {
        BindControllerError::Spec(_) => binding_refused(err.to_string()),
        BindControllerError::Controller(err) => controller_err(err),
    }
}

pub(super) fn send_err(err: SendError) -> Error {
    match err {
        SendError::Value(message) => invalid(message),
        SendError::Session(err) => session_err(err),
    }
}

pub(super) fn observe_err(err: ObserveError) -> Error {
    match err {
        ObserveError::Skipped(skip) => {
            let reason = skip.reason();
            error(
                "StartSkipped",
                &[
                    ("reason", reason.name().into()),
                    ("waiting", json!(skip.waiting)),
                    ("stale", json!(skip.stale)),
                    ("gaps", json!(skip.gaps)),
                ],
                format!(
                    "start skipped ({reason}): waiting for {:?}, stale {:?}, window gaps {:?}",
                    skip.waiting, skip.stale, skip.gaps
                ),
            )
        }
        other => exception(other.to_string()),
    }
}

pub(super) fn record_err(err: RecordError) -> Error {
    match err {
        RecordError::Session(err) => session_err(err),
        other => exception(other.to_string()),
    }
}
