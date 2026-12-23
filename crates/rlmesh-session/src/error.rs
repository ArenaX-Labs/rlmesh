//! Errors.

use std::time::Duration;

use crate::participant::Pending;
use crate::wire::{CtlError, IdError, ParticipantId, WireError};

/// A robot that did not confirm an e-stop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unconfirmed {
    /// Its name.
    pub robot: ParticipantId,
    /// Its parts that take commands and did not answer.
    pub parts: Vec<String>,
    /// What is known of it.
    pub why: Why,
    /// The device it ran on, when a robot on another one has its name now.
    pub device: Option<String>,
}

/// Why a robot did not confirm an e-stop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// It is there, and no control loop of it was heard: none runs, or it hangs.
    NoLoop,
    /// Its control loop was heard, and has not made these parts safe.
    NotSafe,
    /// It is gone, for this long.
    Gone(Duration),
    /// It is back without these parts, so nothing answers for them until the session's host
    /// restarts.
    Dropped,
}

impl std::fmt::Display for Why {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoLoop => f.write_str("no control loop is running, or it hangs"),
            Self::NotSafe => f.write_str("not made safe yet"),
            Self::Gone(ago) => write!(f, "unreachable for {} s", ago.as_secs().max(1)),
            Self::Dropped => f.write_str(
                "no program answers for this any more, and restarting the session's host clears it",
            ),
        }
    }
}

impl std::fmt::Display for Unconfirmed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.robot)?;
        if let Some(device) = &self.device {
            write!(f, " on device {device}, before the one that is there now")?;
        }
        write!(f, " ({}; {})", self.parts.join(", "), self.why)
    }
}

fn not_stopped(set: bool, robots: &[Unconfirmed]) -> String {
    let stop = if set {
        "the e-stop is set"
    } else {
        "the e-stop was sent, and the session's host has not answered"
    };
    if robots.is_empty() {
        return format!("{stop}; no robot is there to confirm it");
    }
    let names: Vec<String> = robots.iter().map(ToString::to_string).collect();
    let they = if names.len() == 1 { "it" } else { "they" };
    let names = names.join(" and ");
    format!("{stop}; not confirmed by {names}: {they} may still move")
}

/// Everything a session call can fail with.
#[derive(Debug, thiserror::Error)]
pub enum SessionError {
    /// The transport failed (opening a session, declaring, sending).
    #[error("zenoh: {0}")]
    Zenoh(#[from] zenoh::Error),
    /// A received message did not decode.
    #[error("wire: {0}")]
    Wire(#[from] WireError),
    /// An id is malformed.
    #[error(transparent)]
    Id(#[from] IdError),
    /// The host refused a verb.
    #[error("refused by the host: {0}")]
    Rejected(#[from] CtlError),
    /// No sealed answer came, only an unsealed refusal: a hint, since
    /// anyone can answer `ctl` (a key the host no longer knows gets one
    /// too), so the verb's outcome is unknown.
    #[error("no authenticated reply from the session host; an unauthenticated one said: {0}")]
    Unverified(CtlError),
    /// The host did not answer in time.
    #[error("no reply from the session host within {0:?}")]
    NoReply(Duration),
    /// The host did not answer a verb in time, and it stays pending: its
    /// outcome is unknown until [`Pending::reply`] resolves.
    #[error(
        "no reply from the session host within {timeout:?}: request {} is pending, its outcome unknown",
        .pending.id()
    )]
    Pending {
        /// How long the call waited.
        timeout: Duration,
        /// The request, still being sent.
        pending: Pending,
    },
    /// What listens at an address is no session host: it speaks another
    /// protocol (an RLMesh 0.1 gRPC server, say). Final: retrying cannot
    /// link.
    #[error("{0}")]
    NotSession(String),
    /// Something expected did not happen in time.
    #[error("timed out after {0:?} waiting for {1}")]
    Timeout(Duration, String),
    /// An e-stop went out, and these robots did not say in time that they
    /// applied it.
    #[error("{}", not_stopped(*.set, .robots))]
    NotStopped {
        /// Whether the session's host has set the stop.
        set: bool,
        /// Who did not answer.
        robots: Vec<Unconfirmed>,
    },
    /// The part is not in this participant's view of the table.
    #[error("{0} is not declared")]
    UnknownPart(String),
    /// The stream exists but cannot be used this way.
    #[error("{part}: {reason}")]
    WrongChannel {
        /// The stream, `robot:path`.
        part: String,
        /// Why it cannot be used.
        reason: String,
    },
    /// A value does not fit its stream.
    #[error("{part} value: {reason}")]
    InvalidValue {
        /// The stream, `robot:path`.
        part: String,
        /// What is wrong.
        reason: String,
    },
    /// The host reached serves other sessions, and never this one.
    #[error("{0}")]
    NotServed(String),
    /// Another process joined under this robot's name, so this one drives and publishes nothing
    /// more.
    #[error(
        "another process joined as robot {0}: this one drives and publishes nothing more; close it"
    )]
    TakenOver(String),
    /// A configuration value is unusable.
    #[error("config: {0}")]
    Config(String),
    /// A media frame could not be encoded or decoded.
    #[error("media: {0}")]
    Media(String),
    /// An I/O error (the host binary's files, local sockets).
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    /// A message under a delivered key was refused, or there is no key to
    /// send it under yet.
    #[error("keys: {0}")]
    Key(String),
    /// The session (or one of its tasks) has stopped.
    #[error("the session has stopped")]
    Closed,
    /// This process was forked from one that had opened a session. The
    /// threads a session runs on do not survive a fork, so a session opened
    /// here would never come up.
    #[error(
        "RLMesh cannot connect from a process forked after its parent opened an RLMesh \
         connection. The threads a connection runs on do not survive a fork, so start the process \
         with spawn or forkserver instead"
    )]
    Forked,
}

impl SessionError {
    /// The host's refusal, or an unsealed one ([`Self::Unverified`]), when
    /// this is one.
    pub fn refusal(&self) -> Option<&CtlError> {
        match self {
            Self::Rejected(err) | Self::Unverified(err) => Some(err),
            _ => None,
        }
    }
}
