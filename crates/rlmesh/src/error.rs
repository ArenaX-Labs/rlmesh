use std::fmt;
use std::time::Duration;

use crate::adapters::AdapterResolutionError;
use crate::env::error::EnvRuntimeError;

/// The result type used throughout this crate: `Result<T, `[`Error`]`>`.
pub type Result<T> = std::result::Result<T, Error>;

/// Classifies an [`EnvironmentError`] reported by an environment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorCode {
    /// No specific code was provided.
    Unspecified,
    /// The operation exceeded its deadline.
    Timeout,
    /// The submitted action was invalid for the action space.
    InvalidAction,
    /// The environment is not ready to serve the request yet.
    NotReady,
    /// The environment is busy with another request.
    Busy,
    /// A well-formed request for a feature the peer does not support.
    Unsupported,
    /// An internal environment error; every authored env failure carries it.
    Internal,
    /// The environment process crashed.
    Crashed,
    /// The operation was cancelled.
    Cancelled,
    /// The environment (or session) is closed.
    Closed,
}

impl ErrorCode {
    /// The code's wire spelling (`"INVALID_ACTION"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unspecified => "UNSPECIFIED",
            Self::Timeout => "TIMEOUT",
            Self::InvalidAction => "INVALID_ACTION",
            Self::NotReady => "NOT_READY",
            Self::Busy => "BUSY",
            Self::Unsupported => "UNSUPPORTED",
            Self::Internal => "INTERNAL",
            Self::Crashed => "CRASHED",
            Self::Cancelled => "CANCELLED",
            Self::Closed => "CLOSED",
        }
    }
}

/// Classifies a [`ModelError`] reported by a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ModelErrorCode {
    /// No specific code was provided.
    Unspecified,
    /// The request was invalid.
    InvalidRequest,
    /// The route was not configured.
    NotConfigured,
    /// The model is busy with another request.
    Busy,
    /// A well-formed request for a feature the peer does not support.
    Unsupported,
    /// An internal model error; every authored model failure carries it.
    Internal,
    /// The operation was cancelled.
    Cancelled,
    /// The model or route is closed.
    Closed,
}

impl ModelErrorCode {
    /// The code's wire spelling (`"INVALID_REQUEST"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unspecified => "UNSPECIFIED",
            Self::InvalidRequest => "INVALID_REQUEST",
            Self::NotConfigured => "NOT_CONFIGURED",
            Self::Busy => "BUSY",
            Self::Unsupported => "UNSUPPORTED",
            Self::Internal => "INTERNAL",
            Self::Cancelled => "CANCELLED",
            Self::Closed => "CLOSED",
        }
    }
}

/// A failure reported by the environment when serving a request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnvironmentError {
    /// Machine-readable classification of the failure.
    pub code: ErrorCode,
    /// Human-readable description.
    pub message: String,
    /// Whether the request failed but the session stays usable
    /// (`RecoverableEnvironmentException`).
    pub is_recoverable: bool,
    /// The builtin exception class a Python env raised (`ValueError`), when
    /// it raised one: the Python client raises that class too.
    pub class: Option<String>,
}

/// A failure reported by a model (`ModelException`): the model declined a request (an
/// invalid observation, say), as distinct from a transport or internal fault.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelError {
    /// Machine-readable classification of the failure.
    pub code: ModelErrorCode,
    /// Human-readable description of why the model declined.
    pub message: String,
    /// Whether the caller may retry the request.
    pub is_recoverable: bool,
}

/// An invalid argument value, address or options field (`ValueError`), or a
/// failed adapter resolution (`AdapterResolutionError`, a `ValueError`
/// subclass) when [`adapter_resolution`](Self::adapter_resolution) is set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvalidArgumentError {
    /// Human-readable description; the error's whole text.
    pub message: String,
    /// The adapter-resolution failure this error reports, if any.
    pub adapter_resolution: Option<AdapterResolutionError>,
}

impl fmt::Display for InvalidArgumentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for InvalidArgumentError {}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}", self.code, self.message)
    }
}

impl std::error::Error for ModelError {}

/// The exact class of an [`Error`], using RLMesh's error-class vocabulary.
///
/// A subclass without a variant of its own (`RecoverableEnvironmentException`,
/// `AdapterResolutionError`) shares its parent's [`Error`] variant; [`Error::class`] still
/// reports the exact class, and [`ErrorClass::is_subclass_of`] tests inheritance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorClass {
    /// `RLMeshException` (a `RuntimeError`): an internal or server-side failure.
    RLMeshException,
    /// `ProtocolException` (an `RLMeshException`).
    ProtocolException,
    /// `EnvironmentException` (an `RLMeshException`).
    EnvironmentException,
    /// `RecoverableEnvironmentException` (an `EnvironmentException`).
    RecoverableEnvironmentException,
    /// `ModelException` (an `RLMeshException`).
    ModelException,
    /// `ValueError`.
    ValueError,
    /// `AdapterResolutionError` (a `ValueError`).
    AdapterResolutionError,
    /// `TypeError`.
    TypeError,
    /// `RuntimeError`: misuse and local refusals.
    RuntimeError,
    /// `OSError`: a filesystem failure.
    OSError,
    /// `ConnectionError` (an `OSError`).
    ConnectionError,
    /// `TimeoutError` (an `OSError`).
    TimeoutError,
    /// `KeyboardInterrupt`: cancellation.
    KeyboardInterrupt,
}

impl ErrorClass {
    /// Every class, in the order of the cross-language error table (the C
    /// `RLMeshErrorClass` values 1-13).
    pub const ALL: [ErrorClass; 13] = [
        Self::RLMeshException,
        Self::ProtocolException,
        Self::EnvironmentException,
        Self::RecoverableEnvironmentException,
        Self::ModelException,
        Self::ValueError,
        Self::AdapterResolutionError,
        Self::TypeError,
        Self::RuntimeError,
        Self::OSError,
        Self::ConnectionError,
        Self::TimeoutError,
        Self::KeyboardInterrupt,
    ];

    /// The class name (`"RecoverableEnvironmentException"`).
    pub fn name(self) -> &'static str {
        match self {
            Self::RLMeshException => "RLMeshException",
            Self::ProtocolException => "ProtocolException",
            Self::EnvironmentException => "EnvironmentException",
            Self::RecoverableEnvironmentException => "RecoverableEnvironmentException",
            Self::ModelException => "ModelException",
            Self::ValueError => "ValueError",
            Self::AdapterResolutionError => "AdapterResolutionError",
            Self::TypeError => "TypeError",
            Self::RuntimeError => "RuntimeError",
            Self::OSError => "OSError",
            Self::ConnectionError => "ConnectionError",
            Self::TimeoutError => "TimeoutError",
            Self::KeyboardInterrupt => "KeyboardInterrupt",
        }
    }

    /// The direct base class within this vocabulary, following the
    /// error-class hierarchy (`None` where the base is `Exception` or
    /// `BaseException`).
    pub fn base(self) -> Option<ErrorClass> {
        match self {
            Self::RLMeshException => Some(Self::RuntimeError),
            Self::ProtocolException | Self::EnvironmentException | Self::ModelException => {
                Some(Self::RLMeshException)
            }
            Self::RecoverableEnvironmentException => Some(Self::EnvironmentException),
            Self::AdapterResolutionError => Some(Self::ValueError),
            Self::ConnectionError | Self::TimeoutError => Some(Self::OSError),
            Self::ValueError
            | Self::TypeError
            | Self::RuntimeError
            | Self::OSError
            | Self::KeyboardInterrupt => None,
        }
    }

    /// Class inheritance test: reflexive and transitive over the class hierarchy
    /// (`ConnectionError` is a subclass of `OSError`).
    pub fn is_subclass_of(self, base: ErrorClass) -> bool {
        let mut class = Some(self);
        while let Some(current) = class {
            if current == base {
                return true;
            }
            class = current.base();
        }
        false
    }
}

impl fmt::Display for ErrorClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The error type for every fallible operation in this crate.
///
/// Each variant identifies an error class (see [`ErrorClass`]); [`Error::class`] reports the
/// exact class and `Display` formats the message. [`Error::is_recoverable`] reports whether the
/// session remains usable.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// An internal or server-side failure (`RLMeshException`).
    Internal(String),
    /// A protocol failure: generation mismatch, refused edition, failed
    /// handshake or malformed message (`ProtocolException`).
    Protocol(String),
    /// The environment reported a failure; see [`EnvironmentError`]
    /// (`EnvironmentException`, or `RecoverableEnvironmentException` when
    /// recoverable).
    Environment(EnvironmentError),
    /// The model reported a failure; see [`ModelError`] (`ModelException`).
    Model(ModelError),
    /// An invalid argument value, address or options field (`ValueError`, or
    /// `AdapterResolutionError`).
    InvalidArgument(InvalidArgumentError),
    /// The wrong kind of value or object (`TypeError`).
    Type(String),
    /// Misuse (closed handle, overlapping call, ...) or a local refusal
    /// (builtin `RuntimeError`).
    Runtime(String),
    /// A filesystem failure (`OSError`).
    Os(String),
    /// A transport failure (`ConnectionError`).
    Connection(String),
    /// A connect or request deadline (`TimeoutError`): the bound that ran
    /// out and, when known, what the call was waiting for (`"the session host
    /// at 127.0.0.1:7447"`).
    Timeout(Duration, Option<String>),
    /// The call was cancelled (`KeyboardInterrupt`).
    Cancelled,
    /// In-process host exception transport; only bindings construct this.
    #[doc(hidden)]
    Attached(crate::binding::AttachedError),
}

impl Error {
    /// Construct a non-recoverable model failure (`ModelException`, code
    /// `Internal`). Use it from a model's `predict` to signal that the model
    /// declined the request, rather than reporting an internal fault.
    pub fn model(message: impl Into<String>) -> Self {
        Self::Model(ModelError {
            code: ModelErrorCode::Internal,
            message: message.into(),
            is_recoverable: false,
        })
    }

    /// Construct a recoverable model failure (code `Internal`; the caller
    /// may retry).
    pub fn model_recoverable(message: impl Into<String>) -> Self {
        Self::Model(ModelError {
            code: ModelErrorCode::Internal,
            message: message.into(),
            is_recoverable: true,
        })
    }

    /// Construct a non-recoverable environment failure
    /// (`EnvironmentException`, code `Internal`).
    pub fn environment(message: impl Into<String>) -> Self {
        Self::Environment(EnvironmentError {
            code: ErrorCode::Internal,
            message: message.into(),
            is_recoverable: false,
            class: None,
        })
    }

    /// Construct a recoverable environment failure
    /// (`RecoverableEnvironmentException`, code `Internal`).
    pub fn environment_recoverable(message: impl Into<String>) -> Self {
        Self::Environment(EnvironmentError {
            code: ErrorCode::Internal,
            message: message.into(),
            is_recoverable: true,
            class: None,
        })
    }

    /// Construct an invalid-argument error (`ValueError`).
    pub fn invalid_argument(message: impl Into<String>) -> Self {
        Self::InvalidArgument(InvalidArgumentError {
            message: message.into(),
            adapter_resolution: None,
        })
    }

    /// Tags that do not fit their spaces (`AdapterResolutionError`).
    pub fn adapter_resolution(message: impl Into<String>) -> Self {
        let message = message.into();
        Self::InvalidArgument(InvalidArgumentError {
            message: message.clone(),
            adapter_resolution: Some(AdapterResolutionError::new()),
        })
    }

    pub(crate) fn server(message: impl fmt::Display) -> Self {
        Self::Internal(format!("server error: {message}"))
    }

    /// The exact exception class this error reports.
    pub fn class(&self) -> ErrorClass {
        match self {
            Self::Internal(_) => ErrorClass::RLMeshException,
            Self::Protocol(_) => ErrorClass::ProtocolException,
            Self::Environment(error) if error.is_recoverable => {
                ErrorClass::RecoverableEnvironmentException
            }
            Self::Environment(_) => ErrorClass::EnvironmentException,
            Self::Model(_) => ErrorClass::ModelException,
            Self::InvalidArgument(error) if error.adapter_resolution.is_some() => {
                ErrorClass::AdapterResolutionError
            }
            Self::InvalidArgument(_) => ErrorClass::ValueError,
            Self::Type(_) => ErrorClass::TypeError,
            Self::Runtime(_) => ErrorClass::RuntimeError,
            Self::Os(_) => ErrorClass::OSError,
            Self::Connection(_) => ErrorClass::ConnectionError,
            Self::Timeout(..) => ErrorClass::TimeoutError,
            Self::Cancelled => ErrorClass::KeyboardInterrupt,
            Self::Attached(attached) => attached.error.class(),
        }
    }

    /// Whether the session remains usable: the Environment or Model error's own flag, and
    /// false for every other class.
    pub fn is_recoverable(&self) -> bool {
        match self {
            Self::Attached(attached) => attached.error.is_recoverable(),
            Self::Environment(error) => error.is_recoverable,
            Self::Model(error) => error.is_recoverable,
            _ => false,
        }
    }

    pub(crate) fn is_transient(&self) -> bool {
        match self {
            Self::Attached(attached) => attached.error.is_transient(),
            _ => matches!(self, Self::Connection(_) | Self::Timeout(..)) || self.is_recoverable(),
        }
    }

    pub(crate) fn from_apply(value: rlmesh_adapters::v1::ApplyError) -> Self {
        value
            .source
            .as_ref()
            .and_then(|source| source.downcast_ref::<Error>())
            .cloned()
            .unwrap_or_else(|| Self::invalid_argument(value.message))
    }
}

pub(crate) fn dial_failure(err: Error, peer: &str, address: &str, hint: &str) -> Error {
    let address = rlmesh_session::address::redact(address);
    match err {
        Error::Connection(cause) => Error::Connection(format!(
            "could not connect to {peer} at '{address}'; {hint} ({cause})"
        )),
        Error::Timeout(after, waited) => {
            let peer = format!("{peer} at '{address}'; {hint}");
            Error::Timeout(
                after,
                Some(match waited {
                    Some(waited) => format!("{waited}; could not connect to {peer}"),
                    None => peer,
                }),
            )
        }
        other => other,
    }
}

pub(crate) fn join_results<T>(a: Result<T>, b: Result<()>, ctx: &str) -> Result<T> {
    match (a, b) {
        (Ok(value), Ok(())) => Ok(value),
        (Err(err), Ok(())) => Err(err),
        (Ok(_), Err(err)) => Err(err),
        (Err(a_err), Err(b_err)) => Err(Error::Internal(format!(
            "{ctx}: {a_err}; close hook failed: {b_err}"
        ))),
    }
}

impl fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl fmt::Display for ModelErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl fmt::Display for EnvironmentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}", self.code, self.message)
    }
}

impl std::error::Error for EnvironmentError {}

impl EnvironmentError {
    /// The env's own failure, not a timeout, a cancellation, a closed env or a crash.
    pub(crate) fn misses_only_the_frame(&self) -> bool {
        !matches!(
            self.code,
            ErrorCode::Timeout | ErrorCode::Cancelled | ErrorCode::Closed | ErrorCode::Crashed
        )
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Attached(attached) => attached.display(f),
            Self::Internal(message)
            | Self::Protocol(message)
            | Self::Type(message)
            | Self::Runtime(message)
            | Self::Os(message)
            | Self::Connection(message) => f.write_str(message),
            Self::Environment(error) => error.fmt(f),
            Self::Model(error) => error.fmt(f),
            Self::InvalidArgument(error) => error.fmt(f),
            Self::Timeout(duration, None) => write!(f, "operation timed out after {duration:?}"),
            Self::Timeout(duration, Some(waiting)) => {
                write!(
                    f,
                    "operation timed out after {duration:?} waiting for {waiting}"
                )
            }
            Self::Cancelled => f.write_str("cancelled"),
        }
    }
}

impl std::error::Error for Error {}

impl EnvironmentError {
    pub(crate) fn invalid_action(message: impl Into<String>) -> Self {
        Self::of(ErrorCode::InvalidAction, message, true)
    }

    pub(crate) fn internal(message: impl Into<String>) -> Self {
        Self::of(ErrorCode::Internal, message, false)
    }

    pub(crate) fn of(code: ErrorCode, message: impl Into<String>, is_recoverable: bool) -> Self {
        Self {
            code,
            message: message.into(),
            is_recoverable,
            class: None,
        }
    }
}

impl From<EnvRuntimeError> for EnvironmentError {
    fn from(error: EnvRuntimeError) -> Self {
        match error {
            EnvRuntimeError::InvalidSpace(message) | EnvRuntimeError::InvalidValue(message) => {
                Self::invalid_action(message)
            }
            EnvRuntimeError::Runtime(message) => Self::internal(message),
            EnvRuntimeError::Recoverable(message) => Self::of(ErrorCode::Internal, message, true),
            EnvRuntimeError::Raised {
                class,
                message,
                recoverable,
            } => Self {
                class: Some(class),
                ..Self::of(ErrorCode::Internal, message, recoverable)
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_envs_failure_keeps_its_text_class_and_recoverability() {
        let raised = |recoverable| EnvRuntimeError::Raised {
            class: "ValueError".into(),
            message: "why".into(),
            recoverable,
        };
        for (error, code, recoverable, class) in [
            (
                EnvRuntimeError::InvalidSpace("why".into()),
                ErrorCode::InvalidAction,
                true,
                None,
            ),
            (
                EnvRuntimeError::InvalidValue("why".into()),
                ErrorCode::InvalidAction,
                true,
                None,
            ),
            (
                EnvRuntimeError::Runtime("why".into()),
                ErrorCode::Internal,
                false,
                None,
            ),
            (
                EnvRuntimeError::Recoverable("why".into()),
                ErrorCode::Internal,
                true,
                None,
            ),
            (raised(true), ErrorCode::Internal, true, Some("ValueError")),
            (
                raised(false),
                ErrorCode::Internal,
                false,
                Some("ValueError"),
            ),
        ] {
            let error = EnvironmentError::from(error);
            assert_eq!(
                (error.code, error.message.as_str(), error.is_recoverable),
                (code, "why", recoverable)
            );
            assert_eq!(error.class.as_deref(), class);
        }
    }

    #[test]
    fn text_is_python_str() {
        let cases = [
            (Error::environment("bad"), "[INTERNAL] bad"),
            (
                Error::Environment(EnvironmentError {
                    code: ErrorCode::InvalidAction,
                    message: "bad action".into(),
                    is_recoverable: true,
                    class: None,
                }),
                "[INVALID_ACTION] bad action",
            ),
            (Error::model("declined"), "[INTERNAL] declined"),
            (Error::Internal("boom".into()), "boom"),
            (Error::server("bind failed"), "server error: bind failed"),
            (Error::Protocol("bad frame".into()), "bad frame"),
            (Error::Type("not a Box".into()), "not a Box"),
            (Error::Runtime("closed".into()), "closed"),
            (Error::Os("exists".into()), "exists"),
            (Error::Connection("reset".into()), "reset"),
            (Error::invalid_argument("bad seed"), "bad seed"),
            (
                Error::Timeout(Duration::from_secs(5), None),
                "operation timed out after 5s",
            ),
            (
                Error::Timeout(Duration::from_secs(5), Some("the session host".into())),
                "operation timed out after 5s waiting for the session host",
            ),
            (Error::Cancelled, "cancelled"),
        ];
        for (error, text) in cases {
            assert_eq!(error.to_string(), text, "{error:?}");
        }
    }

    #[test]
    fn each_error_reports_its_python_class_recoverability_and_transience() {
        use ErrorClass as C;
        let second = Duration::from_secs(1);
        for (error, recoverable, transient, class) in [
            (Error::model("nope"), false, false, C::ModelException),
            (
                Error::model_recoverable("retry"),
                true,
                true,
                C::ModelException,
            ),
            (
                Error::environment("nope"),
                false,
                false,
                C::EnvironmentException,
            ),
            (
                Error::environment_recoverable("retry"),
                true,
                true,
                C::RecoverableEnvironmentException,
            ),
            (
                Error::Connection("reset".into()),
                false,
                true,
                C::ConnectionError,
            ),
            (Error::Timeout(second, None), false, true, C::TimeoutError),
            (
                Error::Internal("boom".into()),
                false,
                false,
                C::RLMeshException,
            ),
            (
                Error::Protocol("decode error: bad data".into()),
                false,
                false,
                C::ProtocolException,
            ),
            (Error::server("x"), false, false, C::RLMeshException),
            (Error::invalid_argument("x"), false, false, C::ValueError),
            (Error::Cancelled, false, false, C::KeyboardInterrupt),
        ] {
            assert_eq!(
                (error.class(), error.is_recoverable(), error.is_transient()),
                (class, recoverable, transient),
                "{error:?}"
            );
        }
    }

    #[test]
    fn is_subclass_of_follows_python_mro() {
        use ErrorClass as C;
        for class in C::ALL {
            assert!(class.is_subclass_of(class), "{class}");
        }
        assert!(C::RecoverableEnvironmentException.is_subclass_of(C::EnvironmentException));
        assert!(C::RecoverableEnvironmentException.is_subclass_of(C::RLMeshException));
        assert!(C::RecoverableEnvironmentException.is_subclass_of(C::RuntimeError));
        assert!(C::ModelException.is_subclass_of(C::RLMeshException));
        assert!(C::ProtocolException.is_subclass_of(C::RuntimeError));
        assert!(C::AdapterResolutionError.is_subclass_of(C::ValueError));
        assert!(C::ConnectionError.is_subclass_of(C::OSError));
        assert!(C::TimeoutError.is_subclass_of(C::OSError));
        for class in [
            C::ValueError,
            C::TypeError,
            C::RuntimeError,
            C::OSError,
            C::ConnectionError,
            C::TimeoutError,
            C::KeyboardInterrupt,
        ] {
            assert!(!class.is_subclass_of(C::RLMeshException), "{class}");
        }
        assert!(!C::KeyboardInterrupt.is_subclass_of(C::RuntimeError));
        assert!(!C::RuntimeError.is_subclass_of(C::RLMeshException));
        let under_rlmesh: Vec<_> = C::ALL
            .into_iter()
            .filter(|class| class.is_subclass_of(C::RLMeshException))
            .collect();
        assert_eq!(
            under_rlmesh,
            [
                C::RLMeshException,
                C::ProtocolException,
                C::EnvironmentException,
                C::RecoverableEnvironmentException,
                C::ModelException,
            ]
        );
        assert_eq!(C::OSError.name(), "OSError");
    }
}
