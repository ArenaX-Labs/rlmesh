//! Lifecycle and batching options for session servers.
use crate::{Error, Result};
use std::time::Duration;

/// Lifecycle policy for a session server.
#[derive(Debug, Clone, Default)]
pub struct ServeOptions {
    /// Maximum time the close may take. `None` is 5 s for an env server and 30 s
    /// for a served model, where the same value also bounds joining the session.
    pub close_timeout: Option<Duration>,
    /// How a served env or model protects its drivers' requests and its answers. `None`:
    /// as `RLMESH_PAIR_PROTECTION` names, else [`Protection::Integrity`] when it listens on
    /// loopback and [`Protection::Encrypted`] on any other address, a wildcard one included.
    pub protection: Option<Protection>,
    /// The crypto suites a served env or model allows its drivers' handshakes. `None`: as
    /// `RLMESH_PAIR_SUITES` names (comma-separated suite names), else classical only. A driver
    /// is accepted only on the best suite both sides allow.
    pub suites: Option<PairSuites>,
    /// Serve even though every allowed suite has a post-quantum key exchange and payloads are
    /// integrity-only, which such a key exchange does not protect (else refused at start-up,
    /// unless `RLMESH_PAIR_ALLOW_PQ_INTEGRITY=1`).
    pub post_quantum_integrity: bool,
}

/// The names of the crypto suites a served env or model in this process allows when its options
/// name none: as `RLMESH_PAIR_SUITES` names, else `["classical"]`; empty when the variable
/// names an unknown suite, since such a server refuses to start. What an unbound `describe`
/// (`rlmesh describe`, an image's label) reports, so a platform can choose a suite before it
/// dials; a bound server's own describe answer states its listener's list instead
/// ([`with_pair_suites`]).
pub fn pair_suites() -> Vec<&'static str> {
    rlmesh_session::channel::allowed_suites(None)
        .map(|suites| suites.suites().iter().map(|s| s.name()).collect())
        .unwrap_or_default()
}

/// `envelope` (a describe envelope, JSON) with `runtime.pair_suites` set to what a bound server
/// enforces: the names of `suites` for a pair listener, and the field left out for a binding
/// that has no pair connection (an env called in this process or served over a robot session).
/// An envelope that is not a JSON object with a `runtime` object is returned as it is.
pub fn with_pair_suites(envelope: &str, suites: Option<&PairSuites>) -> String {
    let Ok(mut parsed) = serde_json::from_str::<serde_json::Value>(envelope) else {
        return envelope.to_owned();
    };
    let Some(runtime) = parsed
        .get_mut("runtime")
        .and_then(serde_json::Value::as_object_mut)
    else {
        return envelope.to_owned();
    };
    match suites {
        Some(suites) => {
            let names: Vec<&str> = suites.suites().iter().map(|s| s.name()).collect();
            runtime.insert("pair_suites".into(), serde_json::json!(names));
        }
        None => {
            runtime.remove("pair_suites");
        }
    }
    parsed.to_string()
}

/// A pair channel's crypto suite: what one connection's handshake and envelopes run.
pub use rlmesh_session::crypto::Suite as PairSuite;
/// A set of pair channel crypto suites a side allows ([`PairSuites::parse`] reads
/// `classical,…`).
pub use rlmesh_session::crypto::Suites as PairSuites;

/// How a pair channel protects requests and answers; control messages are always encrypted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Protection {
    /// Nobody can alter or forge a request or an answer.
    Integrity,
    /// Nobody on the network can read observations and actions either. Costs about twice
    /// integrity-only on payloads of a megabyte and more.
    Encrypted,
}

impl Protection {
    /// `integrity` or `encrypted`.
    pub fn name(self) -> &'static str {
        rlmesh_session::channel::protection_name(self.security())
    }

    pub(crate) fn security(self) -> rlmesh_session::crypto::Security {
        match self {
            Self::Integrity => rlmesh_session::crypto::Security::Mac,
            Self::Encrypted => rlmesh_session::crypto::Security::Seal,
        }
    }
}

impl std::str::FromStr for Protection {
    type Err = Error;

    /// `integrity` or `encrypted`, any case.
    fn from_str(text: &str) -> Result<Self> {
        match rlmesh_session::channel::parse_protection(text)
            .map_err(|err| Error::invalid_argument(err.to_string()))?
        {
            rlmesh_session::crypto::Security::Mac => Ok(Self::Integrity),
            rlmesh_session::crypto::Security::Seal => Ok(Self::Encrypted),
        }
    }
}

impl std::fmt::Display for Protection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}
impl ServeOptions {
    pub(crate) fn validate(&self) -> Result<()> {
        if self.close_timeout.is_some_and(|t| t.is_zero()) {
            return Err(Error::invalid_argument(
                "close_timeout_seconds must be positive",
            ));
        }
        Ok(())
    }
}

/// Experimental (Python's `BatchOptions`). How a session-served model coalesces
/// the predicts it receives, from every session it answers in, into one handler
/// call. The model still runs one forward at a time: batching raises fill, not
/// concurrency.
///
/// A batch closes at `max_batch_size` groups or `batch_byte_budget` observation
/// bytes, or as soon as every route the model has resolved has a request in it.
/// While the model is idle it also closes `batch_window_ms` after its first
/// request; while a forward runs, it stays open until that forward ends and
/// then up to `batch_window_ms` more, so the sessions it answered can rejoin. A model
/// that cannot fuse (`allow_fusion = false`, or no batched corner) is not
/// batched. Build one with `..Default::default()`.
#[derive(Debug, Clone)]
pub struct BatchOptions {
    /// The most predict groups (one route's rows each) one handler call carries; 1 answers
    /// each request on its own, at once.
    pub max_batch_size: usize,
    /// The longest a batch stays open for more requests once the model is idle.
    pub batch_window_ms: u64,
    /// The most observation bytes one handler call carries. A request over
    /// it runs as a batch of its own.
    pub batch_byte_budget: usize,
    /// Batches past assembly at once: one on the model and the next
    /// assembling behind it at 2; 1 assembles only while the model is idle.
    pub max_in_flight_batches: usize,
    /// Append one JSON line per batch here, in the
    /// `telemetry/batches.jsonl` shape. `None` records nothing.
    pub batch_records: Option<std::path::PathBuf>,
}

impl Default for BatchOptions {
    fn default() -> Self {
        Self {
            max_batch_size: 32,
            batch_window_ms: 5,
            batch_byte_budget: 256 * 1024 * 1024 - 4 * 1024,
            max_in_flight_batches: 2,
            batch_records: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bound_envelope_states_its_listeners_suites_and_a_non_pair_one_none() {
        let envelope = r#"{"kind":"env","runtime":{"pair_suites":["stale"],"os":"linux"}}"#;
        let classical = PairSuites::parse("classical").unwrap();
        let bound: serde_json::Value =
            serde_json::from_str(&with_pair_suites(envelope, Some(&classical))).unwrap();
        assert_eq!(
            bound["runtime"]["pair_suites"],
            serde_json::json!(["classical"])
        );
        assert_eq!(bound["runtime"]["os"], "linux");
        let direct: serde_json::Value =
            serde_json::from_str(&with_pair_suites(envelope, None)).unwrap();
        assert!(direct["runtime"].get("pair_suites").is_none());
        assert_eq!(with_pair_suites("not json", None), "not json");
    }
}
