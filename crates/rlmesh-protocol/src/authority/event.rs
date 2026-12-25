use core::fmt;

use crate::prelude::*;
use crate::wire::{
    ChannelId, Demand, Epoch, Fingerprint, Lease, Mode, ParticipantId, PriorityClass, Reason,
    ReasonCode, Role,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DetachReason {
    Requested,
    Lost,
    AccessChanged,
    Revoked,
}

#[derive(Clone, Debug, PartialEq)]
pub enum AuthorityEvent {
    Attached {
        participant: ParticipantId,
        roles: Vec<Role>,
        priority: PriorityClass,
    },
    Detached {
        participant: ParticipantId,
        reason: DetachReason,
    },
    ModeChanged {
        from: Mode,
        to: Mode,
        epoch: Epoch,
        reason: Reason,
    },
    /// A stopped mode recorded a later cause without changing.
    ModeReason {
        mode: Mode,
        reason: Reason,
    },
    LeaseGranted {
        lease: Lease,
        part: String,
    },
    /// On the part itself, or on another member of its command group.
    LeasePreempted {
        previous: Lease,
        part: String,
        by: Lease,
        by_part: String,
    },
    LeaseRebound {
        previous: Lease,
        lease: Lease,
        part: String,
    },
    LeaseEnded {
        lease: Lease,
        part: String,
        reason: Reason,
    },
    /// Nothing else stopped for it.
    HolderLost {
        holder: ParticipantId,
        code: ReasonCode,
        parts: Vec<String>,
    },
    /// It takes no lease until re-armed by name.
    RobotHeld {
        robot: ParticipantId,
        reason: Reason,
    },
    RobotRearmed {
        robot: ParticipantId,
        by: ParticipantId,
    },
    EstopLatched {
        by: ParticipantId,
        reason: String,
    },
    EstopCleared {
        by: ParticipantId,
    },
    PartsDeclared {
        owner: ParticipantId,
        channels: Vec<ChannelId>,
        parts: Vec<String>,
    },
    /// Removed, re-declared with another schema, or their owner detached: their ids are retired.
    PartsRemoved {
        owner: ParticipantId,
        channels: Vec<ChannelId>,
        parts: Vec<String>,
    },
    BindingDeclared {
        participant: ParticipantId,
        fingerprint: Fingerprint,
    },
    DemandChanged {
        channel: ChannelId,
        part: String,
        /// `None`: the demand went away.
        demand: Option<Demand>,
    },
    DemandInstalled {
        channel: ChannelId,
        part: String,
        revision: u64,
    },
}

impl fmt::Display for AuthorityEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Attached {
                participant,
                roles,
                priority,
            } => write!(f, "attached {participant} {roles:?} as {priority:?}"),
            Self::Detached {
                participant,
                reason,
            } => write!(f, "detached {participant} ({reason:?})"),
            Self::ModeChanged {
                from,
                to,
                epoch,
                reason,
            } => write!(f, "mode {from} -> {to} at {epoch} ({reason})"),
            Self::ModeReason { mode, reason } => write!(f, "mode {mode} stays ({reason})"),
            Self::LeaseGranted { lease, part } => write!(
                f,
                "lease {part} granted to {} ({:?}) token {} binding {}",
                lease.holder, lease.priority, lease.token, lease.binding
            ),
            Self::LeasePreempted {
                previous,
                part,
                by,
                by_part,
            } => write!(
                f,
                "lease {part} of {} ({:?}, {}) preempted by {} on {by_part} ({:?}, {})",
                previous.holder,
                previous.priority,
                previous.token,
                by.holder,
                by.priority,
                by.token
            ),
            Self::LeaseRebound {
                previous,
                lease,
                part,
            } => write!(
                f,
                "lease {part} of {} rebound: {} -> {} (binding {})",
                lease.holder, previous.token, lease.token, lease.binding
            ),
            Self::LeaseEnded {
                lease,
                part,
                reason,
            } => write!(
                f,
                "lease {part} of {} token {} ended ({reason})",
                lease.holder, lease.token
            ),
            Self::HolderLost {
                holder,
                code,
                parts,
            } => write!(
                f,
                "holder {holder} lost ({code}): released {}",
                parts.join(", ")
            ),
            Self::RobotHeld { robot, reason } => write!(f, "robot {robot} held ({reason})"),
            Self::RobotRearmed { robot, by } => write!(f, "robot {robot} re-armed by {by}"),
            Self::EstopLatched { by, reason } => write!(f, "ESTOP latched by {by}: {reason}"),
            Self::EstopCleared { by } => write!(f, "ESTOP latch cleared by {by}"),
            Self::PartsDeclared { owner, parts, .. } => {
                write!(f, "{owner} declared parts {}", parts.join(", "))
            }
            Self::PartsRemoved { owner, parts, .. } => {
                write!(f, "parts {} of {owner} removed", parts.join(", "))
            }
            Self::BindingDeclared {
                participant,
                fingerprint,
            } => write!(f, "{participant} bound {fingerprint}"),
            Self::DemandChanged {
                part,
                demand: Some(d),
                ..
            } => write!(f, "demand {part} revision {}: {:?}", d.revision, d.plan),
            Self::DemandChanged {
                part, demand: None, ..
            } => write!(f, "demand {part} withdrawn"),
            Self::DemandInstalled { part, revision, .. } => {
                write!(f, "demand {part} revision {revision} installed")
            }
        }
    }
}
