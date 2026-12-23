use std::time::Duration;

use crate::participant::Pending;
use crate::wire::{CtlError, IdError, ParticipantId, WireError};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unconfirmed {
    pub robot: ParticipantId,
    /// Those that take commands and did not answer.
    pub parts: Vec<String>,
    /// `None` while the host still hears it.
    pub unreachable: Option<Duration>,
}

impl std::fmt::Display for Unconfirmed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({}", self.robot, self.parts.join(", "))?;
        if let Some(gone) = self.unreachable {
            write!(f, "; unreachable for {} s", gone.as_secs().max(1))?;
        }
        f.write_str(")")
    }
}

fn not_stopped(set: bool, robots: &[Unconfirmed]) -> String {
    let stop = if set {
        "the e-stop is set"
    } else {
        "the e-stop was sent, and the session's host has not answered"
    };
    let names: Vec<String> = robots.iter().map(ToString::to_string).collect();
    let they = if names.len() == 1 { "it" } else { "they" };
    let names = names.join(" and ");
    format!("{stop}; not confirmed by {names}: {they} may still move")
}

#[derive(Debug, thiserror::Error)]
pub enum SessionError {
    #[error("zenoh: {0}")]
    Zenoh(#[from] zenoh::Error),
    #[error("wire: {0}")]
    Wire(#[from] WireError),
    #[error(transparent)]
    Id(#[from] IdError),
    #[error("refused by the host: {0}")]
    Rejected(#[from] CtlError),
    /// Anyone can answer `ctl` unsealed, so the verb's outcome is unknown.
    #[error("no authenticated reply from the session host; an unauthenticated one said: {0}")]
    Unverified(CtlError),
    /// Less than the call's time limit when no host was there to answer.
    #[error("no reply from the session host after {0:.1?}")]
    NoReply(Duration),
    /// The verb's outcome is unknown until [`Pending::reply`] resolves.
    #[error(
        "no reply from the session host after {waited:.1?}: request {} is pending, its outcome unknown",
        .pending.id()
    )]
    Pending {
        waited: Duration,
        pending: Pending,
    },
    #[error(
        "the session ended while joining it, or the link to its host was lost ({0:.1?} after the \
         last request): join again"
    )]
    Ended(Duration),
    /// Final: retrying cannot link.
    #[error("{0}")]
    NotSession(String),
    #[error("timed out after {0:?} waiting for {1}")]
    Timeout(Duration, String),
    #[error("{}", not_stopped(*.set, .robots))]
    NotStopped {
        /// Whether the session's host has set the stop.
        set: bool,
        robots: Vec<Unconfirmed>,
    },
    #[error("{0} is not declared")]
    UnknownPart(String),
    #[error("{part}: {reason}")]
    WrongChannel {
        /// `robot:path`.
        part: String,
        reason: String,
    },
    #[error("{part} value: {reason}")]
    InvalidValue {
        /// `robot:path`.
        part: String,
        reason: String,
    },
    #[error("{0}")]
    NotServed(String),
    #[error(
        "another process joined as robot {0}: this one drives and publishes nothing more; close it"
    )]
    TakenOver(String),
    #[error("config: {0}")]
    Config(String),
    #[error("media: {0}")]
    Media(String),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("keys: {0}")]
    Key(String),
    #[error("the session has stopped")]
    Closed,
    #[error(
        "RLMesh cannot connect from a process forked after its parent opened an RLMesh \
         connection. The threads a connection runs on do not survive a fork, so start the process \
         with spawn or forkserver instead"
    )]
    Forked,
}

impl SessionError {
    pub fn refusal(&self) -> Option<&CtlError> {
        match self {
            Self::Rejected(err) | Self::Unverified(err) => Some(err),
            _ => None,
        }
    }
}
