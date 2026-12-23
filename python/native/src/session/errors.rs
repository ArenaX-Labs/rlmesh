use pyo3::create_exception;
use pyo3::exceptions::{PyConnectionError, PyTimeoutError, PyValueError};
use pyo3::prelude::*;
use rlmesh::lockstep::GymError;
use rlmesh::realtime;
use rlmesh_session::record::RecordError;
use rlmesh_session::sdk::{self, BindControllerError, ErrorKind};
use rlmesh_session::spec::BindError;
use rlmesh_session::{ControllerError, ObserveError, RunError, SendError, SessionError};

use crate::types::RLMeshException;

create_exception!(
    _rlmesh,
    SessionException,
    RLMeshException,
    "A real-time session (protocol v2) failed."
);

create_exception!(
    _rlmesh,
    SessionRefused,
    SessionException,
    "The session host refused a verb; `status` names why (`LEASE_BUSY`, `NOT_READY`, ...)."
);

create_exception!(
    _rlmesh,
    BindingRefused,
    SessionException,
    "The binder refused a controller: the message is the refuse-and-explain text; \
     `problems` lists `(code, \"input\" | \"action\", entry)` per problem."
);

create_exception!(
    _rlmesh,
    SessionLost,
    SessionException,
    "The session is gone for a controller's run: its robot's heartbeats lapsed or the host is gone; \
     `reason` names why (`robot_lost`, `host_lost`)."
);

create_exception!(
    _rlmesh,
    StartSkipped,
    SessionException,
    "A controller start was skipped: `reason` is `waiting_for`, `stale_input` or \
     `window_gap`; `waiting`, `stale` and `gaps` name the entries."
);

pub(super) fn address_err(err: SessionError) -> PyErr {
    match err {
        SessionError::Config(why) => PyValueError::new_err(why),
        other => PyValueError::new_err(other.to_string()),
    }
}

pub(crate) fn session_err(err: SessionError) -> PyErr {
    if let SessionError::Io(why) = &err {
        return PyConnectionError::new_err(why.to_string());
    }
    match ErrorKind::of(&err) {
        ErrorKind::Refused(status) => Python::attach(|py| {
            let message = match &err {
                SessionError::Rejected(refusal) | SessionError::Unverified(refusal) => {
                    refusal.message.clone()
                }
                other => other.to_string(),
            };
            let err = SessionRefused::new_err(message);
            if let Err(set) = err.value(py).setattr("status", status) {
                return set;
            }
            err
        }),
        ErrorKind::Timeout => PyTimeoutError::new_err(err.to_string()),
        ErrorKind::Value => PyValueError::new_err(err.to_string()),
        ErrorKind::Session => SessionException::new_err(err.to_string()),
    }
}

pub(crate) fn bind_err(err: BindError) -> PyErr {
    Python::attach(|py| {
        let problems = sdk::bind_problems(&err);
        let err_obj = BindingRefused::new_err(err.to_string());
        if let Err(set) = err_obj.value(py).setattr("problems", problems) {
            return set;
        }
        err_obj
    })
}

fn controller_err(err: ControllerError) -> PyErr {
    match err {
        ControllerError::Bind(err) => bind_err(err),
        ControllerError::Session(err) => session_err(err),
        err @ ControllerError::Lockstep(_) => BindingRefused::new_err(err.to_string()),
    }
}

pub(super) fn bind_controller_err(err: BindControllerError) -> PyErr {
    match err {
        BindControllerError::Spec(_) => BindingRefused::new_err(err.to_string()),
        BindControllerError::Controller(err) => controller_err(err),
    }
}

pub(super) fn lost_err<E>(err: &RunError<E>) -> PyErr {
    let RunError::Lost(reason) = err else {
        return SessionException::new_err(err.to_string());
    };
    Python::attach(|py| {
        let lost = SessionLost::new_err(err.to_string());
        if let Err(set) = lost
            .value(py)
            .setattr("reason", sdk::reason_name(reason.code))
        {
            return set;
        }
        lost
    })
}

pub(super) fn send_err(err: SendError) -> PyErr {
    match err {
        SendError::Value(message) => PyValueError::new_err(message),
        SendError::Session(err) => session_err(err),
    }
}

pub(super) fn observe_err(err: ObserveError) -> PyErr {
    match err {
        ObserveError::Skipped(skip) => Python::attach(|py| {
            let reason = skip.reason();
            let err = StartSkipped::new_err(format!(
                "start skipped ({reason}): waiting for {:?}, stale {:?}, window gaps {:?}",
                skip.waiting, skip.stale, skip.gaps
            ));
            let value = err.value(py);
            let set = value
                .setattr("reason", reason.name())
                .and_then(|()| value.setattr("waiting", skip.waiting.clone()))
                .and_then(|()| value.setattr("stale", skip.stale.clone()))
                .and_then(|()| value.setattr("gaps", skip.gaps.clone()));
            match set {
                Ok(()) => err,
                Err(set) => set,
            }
        }),
        other => SessionException::new_err(other.to_string()),
    }
}

fn lockstep_bind_err(err: GymError) -> PyErr {
    match err {
        GymError::Map(why) => Python::attach(|py| {
            let err = BindingRefused::new_err(why);
            match err
                .value(py)
                .setattr("problems", Vec::<(String, String, String)>::new())
            {
                Ok(()) => err,
                Err(set) => set,
            }
        }),
        other => lockstep_err(other),
    }
}

pub(super) fn lockstep_err(err: GymError) -> PyErr {
    match err {
        GymError::Session(err) => session_err(err),
        GymError::Malformed(why) | GymError::Value(why) => PyValueError::new_err(why),
        GymError::Timeout(_) => PyTimeoutError::new_err(err.to_string()),
        other => SessionException::new_err(other.to_string()),
    }
}

pub(super) fn realtime_bind_err(err: realtime::BindError) -> PyErr {
    match err {
        realtime::BindError::Controller(err) => bind_controller_err(err),
        realtime::BindError::Lockstep(err) => lockstep_bind_err(err),
    }
}

pub(super) fn record_err(err: RecordError) -> PyErr {
    match err {
        RecordError::Session(err) => session_err(err),
        other => SessionException::new_err(other.to_string()),
    }
}
