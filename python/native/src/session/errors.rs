use pyo3::create_exception;
use pyo3::exceptions::{PyConnectionError, PyTimeoutError, PyValueError};
use pyo3::prelude::*;
use rlmesh::lockstep::GymError;
use rlmesh_session::SessionError;
use rlmesh_session::record::RecordError;
use rlmesh_session::sdk::ErrorKind;

use crate::types::RLMeshException;

create_exception!(
    _rlmesh,
    SessionException,
    RLMeshException,
    "A robot session failed."
);

create_exception!(
    _rlmesh,
    SessionRefused,
    SessionException,
    "The session host refused a verb; `status` names why (`LEASE_BUSY`, `NOT_READY`, ...)."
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

pub(crate) fn gym_err(err: GymError) -> PyErr {
    SessionException::new_err(err.to_string())
}

pub(super) fn record_err(err: RecordError) -> PyErr {
    match err {
        RecordError::Session(err) => session_err(err),
        other => SessionException::new_err(other.to_string()),
    }
}
