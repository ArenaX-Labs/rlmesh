use std::sync::Arc;
use std::time::Duration;

use crate::{ConnectAddress, Result};

/// Options for connecting to a served model: the same as
/// [`RemoteEnvOptions`](crate::RemoteEnvOptions) without `workflow_edition`.
#[derive(Clone, Default)]
pub struct RemoteModelOptions {
    /// A session participant address.
    pub address: Option<String>,
    /// Bound on each session's dial to the model (zero: none).
    pub connect_timeout: Option<Duration>,
    /// Bound on each `predict` and route close of sessions off this handle
    /// (zero: none).
    pub request_timeout: Option<Duration>,
    /// The crypto suites the dial's handshake may run; a connection this process already holds to the model is shared only by handles with the same suites, least protection and override (`None`: as `RLMESH_PAIR_SUITES` names,
    /// else classical only).
    pub suites: Option<crate::PairSuites>,
    /// Dial even though every allowed suite has a post-quantum key exchange and integrity-only
    /// payloads are accepted, which such a key exchange does not protect.
    pub post_quantum_integrity: bool,
}

impl std::fmt::Debug for RemoteModelOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RemoteModelOptions")
            .field(
                "address",
                &self.address.as_deref().map(crate::address::redact),
            )
            .field("connect_timeout", &self.connect_timeout)
            .field("request_timeout", &self.request_timeout)
            .field("suites", &self.suites)
            .field("post_quantum_integrity", &self.post_quantum_integrity)
            .finish()
    }
}

impl RemoteModelOptions {
    /// Set `address`.
    pub fn address(mut self, address: impl Into<String>) -> Self {
        self.address = Some(address.into());
        self
    }

    /// Set `connect_timeout`.
    pub fn connect_timeout(mut self, timeout: impl Into<Duration>) -> Self {
        self.connect_timeout = Some(timeout.into());
        self
    }

    /// Set `request_timeout`.
    pub fn request_timeout(mut self, timeout: impl Into<Duration>) -> Self {
        self.request_timeout = Some(timeout.into());
        self
    }
}

struct RemoteModelInner {
    address: String,
    connect_timeout: Option<Duration>,
    request_timeout: Option<Duration>,
    suites: Option<crate::PairSuites>,
    post_quantum_integrity: bool,
}

/// A served model (policy) to bind envs to.
///
/// Construction does no I/O: it checks the address and timeouts, and a run or a binding dials.
/// Clones share the handle; it is `Send + Sync`.
#[derive(Clone)]
pub struct RemoteModel(Arc<RemoteModelInner>);

impl RemoteModel {
    /// Check the session participant address and local timeouts without I/O.
    pub fn new(options: RemoteModelOptions) -> Result<RemoteModel> {
        let address = options
            .address
            .ok_or_else(|| crate::Error::invalid_argument("address is required"))?;
        ConnectAddress::parse(&address)?;
        let connect_timeout = crate::env::client::normalize_timeout(options.connect_timeout);
        let request_timeout = crate::env::client::normalize_timeout(options.request_timeout);
        Ok(RemoteModel(Arc::new(RemoteModelInner {
            address,
            connect_timeout,
            request_timeout,
            suites: options.suites,
            post_quantum_integrity: options.post_quantum_integrity,
        })))
    }

    /// The model endpoint this handle dials, as given (normalized, not
    /// canonicalized).
    pub fn address(&self) -> &str {
        &self.0.address
    }

    pub(crate) fn connect_timeout(&self) -> Option<Duration> {
        self.0.connect_timeout
    }

    pub(crate) fn served(&self, connect_timeout: Duration) -> crate::lockstep::ServedModel {
        let served = crate::lockstep::ServedModel::new(self.address(), connect_timeout)
            .with_suites(self.0.suites.clone(), self.0.post_quantum_integrity);
        match self.0.request_timeout {
            Some(deadline) => served.with_request_timeout(deadline),
            None => served,
        }
    }
}

impl std::fmt::Display for RemoteModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let address = crate::address::redact(&self.0.address);
        write!(f, "RemoteModel(address='{address}')")
    }
}

impl std::fmt::Debug for RemoteModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self, f)
    }
}
