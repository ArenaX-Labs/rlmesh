#[allow(unused_imports)]
use crate::prelude::*;

use crate::wire::ids::IdError;

/// Receivers drop such a message and count it; none of these is fatal to a session.
#[derive(Debug, thiserror::Error)]
pub enum WireError {
    #[error("protobuf: {0}")]
    Protobuf(#[from] prost::DecodeError),
    #[error(transparent)]
    Id(#[from] IdError),
    /// A field is missing, unknown where safety depends on it, or out of range.
    #[error("malformed {message}: {reason}")]
    Malformed {
        message: &'static str,
        reason: String,
    },
    /// By a bounded decoder, which says why without allocating.
    #[error("{message} unread: {why}")]
    Unread {
        message: &'static str,
        why: Unread,
    },
    /// Well formed, of a release later than this one: what this build lacks.
    #[error("{0}")]
    Newer(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum Unread {
    #[error("malformed {0}")]
    Malformed(&'static str),
    #[error("too many or too long: {0}")]
    TooLarge(&'static str),
    /// More than the heap can give it now.
    #[error("no memory for it")]
    NoMemory,
}

impl WireError {
    pub(crate) const fn unread(message: &'static str, why: Unread) -> Self {
        Self::Unread { message, why }
    }

    pub fn why_unread(&self) -> Option<Unread> {
        match self {
            Self::Unread { why, .. } => Some(*why),
            _ => None,
        }
    }

    pub(crate) fn unknown(what: impl core::fmt::Display) -> Self {
        Self::Newer(format!(
            "{what}, which this rlmesh does not know: a newer rlmesh may know it"
        ))
    }

    pub(crate) fn malformed(message: &'static str, reason: impl Into<String>) -> Self {
        Self::Malformed {
            message,
            reason: reason.into(),
        }
    }
}
