//! The driver's error type, [`RuntimeError`].

use std::time::Duration;

use crate::run::runtime::hooks::HookError;

/// Type-erased structured error preserved as the `#[source]` of RPC failures.
pub type BoxError = Box<dyn std::error::Error + Send + Sync + 'static>;

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum RuntimeError {
    #[error("invalid runtime session spec: {0}")]
    InvalidSpec(String),

    #[error(
        "{operation} timed out on route {route_id} component {component_id} at runtime step {step} after {timeout:?}"
    )]
    OperationTimeout {
        route_id: String,
        component_id: String,
        operation: &'static str,
        step: i64,
        timeout: Duration,
    },

    #[error("route {route_id} cancelled at runtime step {step}: {reason}")]
    RouteCancelled {
        route_id: String,
        step: i64,
        reason: String,
    },

    #[error(
        "environment {operation} failed at runtime step {step}: {message}{}",
        closed_hint(message)
    )]
    EnvRpc {
        operation: &'static str,
        step: i64,
        message: String,
        recoverable: bool,
        #[source]
        source: Option<BoxError>,
    },

    #[error("model endpoint {component_id} request failed: {message}")]
    ModelRpc {
        component_id: String,
        message: String,
        recoverable: bool,
        #[source]
        source: Option<BoxError>,
    },

    #[error(
        "model endpoint {component_id} returned mismatched route identity for request {request_id}"
    )]
    ModelRouteMismatch {
        component_id: String,
        request_id: String,
    },

    #[error("protocol error: {0}")]
    Protocol(String),

    #[error("runtime hook failed: {0}")]
    Hook(HookError),
}

fn closed_hint(message: &str) -> &'static str {
    if message.contains("connection closed") {
        ". The env session's stream ended without a reply (an env error that ended the session is reported as itself, not as a closed connection), so the environment server most likely exited, crashed, or received SIGTERM; inspect the environment container logs immediately before the runtime error timestamp"
    } else {
        ""
    }
}

impl RuntimeError {
    /// Whether the env's server went away or was told to stop.
    pub(super) fn is_env_gone(&self) -> bool {
        let Self::EnvRpc {
            source: Some(source),
            ..
        } = self
        else {
            return false;
        };
        matches!(source.downcast_ref(), Some(crate::Error::Connection(_)))
    }

    pub(crate) fn at_step(mut self, at: i64) -> Self {
        if let Self::EnvRpc { step, .. } = &mut self {
            *step = at;
        }
        self
    }

    pub fn operation_timeout(
        route_id: impl Into<String>,
        component_id: impl Into<String>,
        operation: &'static str,
        step: i64,
        timeout: Duration,
    ) -> Self {
        Self::OperationTimeout {
            route_id: route_id.into(),
            component_id: component_id.into(),
            operation,
            step,
            timeout,
        }
    }

    pub fn route_cancelled(
        route_id: impl Into<String>,
        step: i64,
        reason: impl Into<String>,
    ) -> Self {
        Self::RouteCancelled {
            route_id: route_id.into(),
            step,
            reason: reason.into(),
        }
    }

    /// Constructs an [`EnvRpc`](Self::EnvRpc) error, capturing the underlying
    /// error's recoverability and preserving it as a structured `#[source]`.
    pub fn env_rpc<E>(operation: &'static str, step: i64, source: E) -> Self
    where
        E: std::error::Error + Send + Sync + 'static,
    {
        Self::env_rpc_with_recoverability(operation, step, false, source)
    }

    /// Constructs an [`EnvRpc`](Self::EnvRpc) error with an explicit
    /// recoverability flag (e.g. from `EnvironmentError::is_recoverable`), preserving
    /// the structured source.
    pub fn env_rpc_with_recoverability<E>(
        operation: &'static str,
        step: i64,
        recoverable: bool,
        source: E,
    ) -> Self
    where
        E: std::error::Error + Send + Sync + 'static,
    {
        Self::EnvRpc {
            operation,
            step,
            message: source.to_string(),
            recoverable,
            source: Some(Box::new(source)),
        }
    }

    /// Constructs a [`ModelRpc`](Self::ModelRpc) error, preserving the
    /// structured source. Recoverability defaults to `false`.
    pub fn model_rpc<E>(component_id: impl Into<String>, source: E) -> Self
    where
        E: std::error::Error + Send + Sync + 'static,
    {
        Self::model_rpc_with_recoverability(component_id, false, source)
    }

    /// Constructs a [`ModelRpc`](Self::ModelRpc) error with an explicit
    /// recoverability flag, preserving the structured source.
    pub fn model_rpc_with_recoverability<E>(
        component_id: impl Into<String>,
        recoverable: bool,
        source: E,
    ) -> Self
    where
        E: std::error::Error + Send + Sync + 'static,
    {
        Self::ModelRpc {
            component_id: component_id.into(),
            message: source.to_string(),
            recoverable,
            source: Some(Box::new(source)),
        }
    }

    /// The env's own failure to render, which leaves only that frame missing: an env call whose
    /// source is an [`EnvironmentError`](crate::EnvironmentError) the env answered with, as
    /// against a lost link, a timeout, a cancelled request or a protocol fault, which are `None`.
    pub(crate) fn frame_failure(&self) -> Option<&crate::EnvironmentError> {
        let Self::EnvRpc {
            source: Some(source),
            ..
        } = self
        else {
            return None;
        };
        source
            .downcast_ref::<crate::EnvironmentError>()
            .or_else(|| match source.downcast_ref::<crate::Error>() {
                Some(crate::Error::Environment(failure)) => Some(failure),
                _ => None,
            })
            .filter(|failure| failure.misses_only_the_frame())
    }

    /// Whether this error is recoverable (retryable): for an RPC failure, as the transport error
    /// reported it; every other variant is not.
    pub fn is_recoverable(&self) -> bool {
        match self {
            Self::EnvRpc { recoverable, .. } | Self::ModelRpc { recoverable, .. } => *recoverable,
            _ => false,
        }
    }
}
