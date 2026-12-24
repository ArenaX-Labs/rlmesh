//! The session host is the single writer: every method takes its session clock and returns what it
//! caused.
//!
//! A holder that lapses, is lost or is replaced loses only its own leases; everything else goes on.
//! A rebinding re-issues the holder's leases under a fresh token, which fences its chunks in
//! flight.
//!
//! An e-stop is accepted from anyone and latches: only an embodiment's local clear releases it, and
//! then a disarm and an arm, in a fresh epoch, are needed.

use crate::prelude::*;

use alloc::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::wire::authority::fence;
use crate::wire::part::PartSpec;
use crate::wire::version::PROTOCOL_MINOR;
use crate::wire::{
    AuthoritySnapshot, BindingRecord, ChannelId, ClockMapping, ClockMode, Demand, Epoch,
    FenceError, Fingerprint, HeldRobot, LastStop, Lease, LeaseEnd, LeaseToken, LeftRobot, Mode,
    ParticipantId, ParticipantInfo, Reason, SessionId,
};

pub mod access;
mod binding;
mod event;
mod leases;
mod left;
mod mode;
mod parts;
mod roster;
mod verbs;
pub use access::{Access, DeviceAccess, Verb};
pub use event::{AuthorityEvent, DetachReason};
pub use left::Kept;

const ENDED: usize = 16;

#[derive(Clone, Debug, PartialEq)]
pub struct AuthorityConfig {
    /// How long the holder's heartbeats may stop before its lease lapses.
    pub lease_grace_ns: u64,
    /// At least `lease_grace_ns`.
    pub presence_grace_ns: u64,
    pub supports: Vec<String>,
    pub seal: SealPolicy,
    pub access: Access,
    /// Off by default: a robot that went safe, restarted or came back from a loss waits for a
    /// `Rearm` naming it.
    pub rearm_robots: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum SealPolicy {
    #[default]
    None,
    All,
    /// `{robot}/{path}`, or `{robot}/*` for every part of the robot.
    Parts(Vec<String>),
}

impl SealPolicy {
    pub fn seals(&self, robot: &ParticipantId, path: &str) -> bool {
        match self {
            Self::None => false,
            Self::All => true,
            Self::Parts(parts) => parts.iter().any(|p| {
                p.split_once('/')
                    .is_some_and(|(r, p)| r == robot.as_str() && (p == path || p == "*"))
            }),
        }
    }
}

impl Default for AuthorityConfig {
    fn default() -> Self {
        Self {
            lease_grace_ns: 250_000_000,
            presence_grace_ns: 1_000_000_000,
            supports: crate::wire::version::FEATURES
                .iter()
                .map(ToString::to_string)
                .collect(),
            seal: SealPolicy::None,
            access: Access::default(),
            rearm_robots: false,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Identity {
    pub device: String,
    /// A new one of a known participant replaces the old process.
    pub generation: u32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Applied {
    pub leases: Vec<Lease>,
    pub events: Vec<AuthorityEvent>,
}

#[derive(Clone, Debug)]
pub struct Authority {
    session: SessionId,
    config: AuthorityConfig,
    epoch: Epoch,
    revision: u64,
    mode: Mode,
    estop_latched: bool,
    /// Who set it, and on which device.
    estop_by: Option<(ParticipantId, Option<String>)>,
    mode_reason: Reason,
    ended: VecDeque<LeaseEnd>,
    last_stop: LastStop,
    now_ns: i64,
    roster: BTreeMap<ParticipantId, ParticipantInfo>,
    seen: BTreeMap<ParticipantId, Seen>,
    leases: BTreeMap<ChannelId, Lease>,
    taken: BTreeMap<ChannelId, leases::Taken>,
    parts: BTreeMap<ChannelId, PartSpec>,
    last_channel: u32,
    bindings: BTreeMap<ParticipantId, BindingRecord>,
    contract: BTreeMap<ParticipantId, Fingerprint>,
    demands: BTreeMap<ChannelId, Demand>,
    // Kept when a demand goes away so a stale acknowledgement never satisfies a later one.
    demand_revisions: BTreeMap<ChannelId, u64>,
    needed: BTreeMap<(ParticipantId, ChannelId), u64>,
    last_token: u64,
    minting: Option<LeaseToken>,
    sealed: BTreeSet<ChannelId>,
    held: BTreeMap<ParticipantId, Reason>,
    /// Parts a lease was granted on since their robot attached.
    commanded: BTreeSet<ChannelId>,
    /// By robot and device; also of robots that are back and have not said that they are safe.
    left: Vec<LeftRobot>,
}

impl Authority {
    pub fn new(session: SessionId, config: AuthorityConfig) -> Self {
        Self {
            session,
            config,
            epoch: Epoch::FIRST,
            revision: 0,
            mode: Mode::Disarmed,
            estop_latched: false,
            estop_by: None,
            mode_reason: Reason::default(),
            ended: VecDeque::with_capacity(ENDED),
            last_stop: LastStop {
                epoch: Epoch::FIRST,
                revision: 0,
            },
            now_ns: 0,
            roster: BTreeMap::new(),
            seen: BTreeMap::new(),
            leases: BTreeMap::new(),
            taken: BTreeMap::new(),
            parts: BTreeMap::new(),
            last_channel: 0,
            bindings: BTreeMap::new(),
            contract: BTreeMap::new(),
            demands: BTreeMap::new(),
            demand_revisions: BTreeMap::new(),
            needed: BTreeMap::new(),
            last_token: 0,
            minting: None,
            sealed: BTreeSet::new(),
            held: BTreeMap::new(),
            commanded: BTreeSet::new(),
            left: Vec::new(),
        }
    }

    pub fn held(&self, robot: &ParticipantId) -> Option<&Reason> {
        self.held.get(robot)
    }

    pub fn session(&self) -> SessionId {
        self.session
    }

    pub fn config(&self) -> &AuthorityConfig {
        &self.config
    }

    pub fn epoch(&self) -> Epoch {
        self.epoch
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    pub fn estop_latched(&self) -> bool {
        self.estop_latched
    }

    pub fn mode_reason(&self) -> &Reason {
        &self.mode_reason
    }

    pub fn last_stop(&self) -> LastStop {
        self.last_stop
    }

    pub fn lease(&self, channel: ChannelId) -> Option<&Lease> {
        self.leases.get(&channel)
    }

    pub fn part(&self, channel: ChannelId) -> Option<&PartSpec> {
        self.parts.get(&channel)
    }

    pub fn parts(&self) -> impl Iterator<Item = &PartSpec> {
        self.parts.values()
    }

    pub fn binding(&self, id: &ParticipantId) -> Option<&BindingRecord> {
        self.bindings.get(id)
    }

    pub fn lease_count(&self) -> usize {
        self.leases.len()
    }

    pub fn is_attached(&self, id: &ParticipantId) -> bool {
        self.roster.get(id).is_some_and(|p| p.present)
    }

    /// With the expiry, which the edges' fence leaves out.
    pub fn check_fence(
        &self,
        channel: ChannelId,
        token: LeaseToken,
        epoch: Epoch,
        now_ns: i64,
    ) -> Result<(), FenceError> {
        let lease = fence(self.epoch, self.leases.get(&channel), channel, token, epoch)?;
        if now_ns > lease.expires_ns {
            return Err(FenceError::Expired { channel });
        }
        Ok(())
    }

    pub fn snapshot(&self, clocks: Vec<ClockMapping>, now_ns: i64) -> AuthoritySnapshot {
        AuthoritySnapshot {
            session: self.session,
            epoch: self.epoch,
            revision: self.revision,
            mode: self.mode,
            estop_latched: self.estop_latched,
            roster: self.roster.values().cloned().collect(),
            leases: self.leases.values().cloned().collect(),
            clocks,
            host_ns: now_ns,
            parts: self.parts.values().cloned().collect(),
            protocol_minor: PROTOCOL_MINOR,
            supports: self.config.supports.clone(),
            clock_mode: ClockMode::Wall,
            tick_ns: 0,
            bindings: self.bindings.values().cloned().collect(),
            contract: self.contract.clone(),
            demands: self.demands.values().cloned().collect(),
            mode_reason: self.mode_reason.clone(),
            ended: self.ended.iter().cloned().collect(),
            last_stop: self.last_stop,
            held: self
                .held
                .iter()
                .map(|(robot, reason)| HeldRobot {
                    robot: robot.clone(),
                    reason: reason.clone(),
                })
                .collect(),
            left: self.left.clone(),
        }
    }

    pub fn leases(&self) -> impl Iterator<Item = &Lease> {
        self.leases.values()
    }

    pub fn set_key_id(&mut self, channel: ChannelId, key_id: u32) {
        if let Some(lease) = self.leases.get_mut(&channel) {
            lease.key_id = key_id;
        }
    }

    pub fn participant(&self, id: &ParticipantId) -> Option<&ParticipantInfo> {
        self.roster.get(id)
    }

    pub fn security(&self, channel: ChannelId) -> crate::wire::Security {
        if self.sealed.contains(&channel) {
            crate::wire::Security::Seal
        } else {
            crate::wire::Security::Mac
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Seen {
    last_ns: i64,
    hint_ns: Option<i64>,
}

struct Grant {
    channels: Vec<ChannelId>,
    release: Vec<ChannelId>,
    binding: Fingerprint,
    ttl_ns: Option<u64>,
}

#[cfg(test)]
mod tests;
