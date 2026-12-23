//! A missed acknowledgement never detaches anyone: the step waits, and `KeyIssuer::pending` says
//! for whom.

use alloc::collections::{BTreeMap, BTreeSet};

use crate::authority::Access;
use crate::crypto::{Rng, RngError};
use crate::prelude::*;
use crate::wire::{
    ChannelId, ChannelPriority, CtlError, CtlStatus, IssuedKey, KeyBytes, KeyPurpose, KeysAck,
    LeaseToken, ParticipantId, PriorityClass, Security,
};

mod delivery;
mod grants;
mod streams;

/// The host installs a new version first; the other receivers get this long before the sender
/// switches.
pub const INSTALL_WAIT_NS: i64 = 500_000_000;
pub const GRANT_WAIT_NS: i64 = 2_000_000_000;
pub const RETRY_NS: i64 = 250_000_000;
pub const DEVICE_PENDING: usize = 2;
pub const ROBOT_PENDING: usize = 4;

pub type GrantId = u64;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrantPart {
    pub robot: ParticipantId,
    pub channel: ChannelId,
    pub priority: ChannelPriority,
    pub security: Security,
}

#[derive(Clone, Copy, Debug)]
pub struct Joining<'a> {
    pub participant: &'a ParticipantId,
    pub generation: u32,
    pub device: &'a str,
    /// Its edges latch every member's e-stop.
    pub robot: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamSlot {
    pub robot: ParticipantId,
    pub path: String,
    /// The part's `channel` and `applied_channel`.
    pub channels: Vec<ChannelId>,
    pub security: Security,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrantRequest {
    pub holder: ParticipantId,
    pub holder_generation: u32,
    pub device: String,
    pub class: PriorityClass,
    pub token: LeaseToken,
    pub parts: Vec<GrantPart>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Prepared {
    pub id: GrantId,
    pub evicted: Vec<GrantId>,
}

#[derive(Debug)]
pub struct Committed {
    pub keys: Vec<IssuedKey>,
    pub key_ids: Vec<(ChannelId, u32)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingStep {
    pub robot: ParticipantId,
    pub channels: Vec<ChannelId>,
    pub version: u32,
    /// `install`, `send` or `retire`.
    pub stage: &'static str,
    pub waiting: Vec<ParticipantId>,
}

#[derive(Clone, Debug)]
struct Member {
    generation: u32,
    device: String,
    robot: bool,
    estop: u32,
}

#[derive(Clone, Debug, Default)]
struct Outbox {
    install: BTreeMap<u32, bool>,
    retire: BTreeSet<u32>,
    sent_ns: Option<i64>,
}

impl Outbox {
    fn is_empty(&self) -> bool {
        self.install.is_empty() && self.retire.is_empty()
    }

    fn take_ack(&mut self, ack: &KeysAck) {
        self.install.retain(|id, send| {
            !if *send {
                ack.sending.contains(id)
            } else {
                ack.installed.contains(id)
            }
        });
        self.retire.retain(|id| !ack.retired.contains(id));
    }

    fn installing(&self, id: u32) -> bool {
        self.install.contains_key(&id)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Install,
    Send,
    Retire,
}

impl Stage {
    fn name(self) -> &'static str {
        match self {
            Self::Install => "install",
            Self::Send => "send",
            Self::Retire => "retire",
        }
    }
}

#[derive(Clone, Debug)]
struct Rotation {
    version: u32,
    key_id: u32,
    stage: Stage,
    started_ns: i64,
    receivers: BTreeSet<ParticipantId>,
    retire: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Slot {
    robot: ParticipantId,
    channels: Vec<ChannelId>,
}

#[derive(Clone, Debug)]
struct SlotState {
    path: String,
    security: Security,
    readers: BTreeSet<String>,
    versions: BTreeMap<u32, u32>,
    sender_generation: u32,
    sending: Option<u32>,
    rotation: Option<Rotation>,
}

#[derive(Clone, Debug)]
struct LeaseKey {
    holder: ParticipantId,
    holder_generation: u32,
    robot: ParticipantId,
    robot_generation: u32,
    committed: bool,
}

#[derive(Clone, Debug)]
struct Pending {
    request: GrantRequest,
    device: String,
    keys: Vec<u32>,
    robots: BTreeSet<ParticipantId>,
    deadline_ns: i64,
}

#[derive(Debug, Default)]
pub struct KeyIssuer {
    last_key_id: u32,
    members: BTreeMap<ParticipantId, Member>,
    keys: BTreeMap<u32, IssuedKey>,
    leases: BTreeMap<u32, LeaseKey>,
    slots: BTreeMap<Slot, SlotState>,
    outbox: BTreeMap<ParticipantId, Outbox>,
    host: Outbox,
    grants: BTreeMap<GrantId, Pending>,
    last_grant: GrantId,
}

fn exhausted() -> CtlError {
    CtlError::new(
        CtlStatus::Unsupported,
        "this host instance has issued every key id; restart it",
    )
}

impl KeyIssuer {
    pub fn next_key_id(&mut self) -> Option<u32> {
        self.last_key_id = self.last_key_id.checked_add(1)?;
        Some(self.last_key_id)
    }

    fn draw(
        &mut self,
        rng: &mut dyn Rng,
        purpose: KeyPurpose,
        security: Security,
    ) -> Result<IssuedKey, CtlError> {
        let key_id = self.next_key_id().ok_or_else(exhausted)?;
        let mut bytes = KeyBytes([0; 32]);
        rng.fill_bytes(&mut bytes.0).map_err(|RngError| {
            CtlError::new(CtlStatus::Unsupported, "the random number generator failed")
        })?;
        Ok(IssuedKey {
            key_id,
            purpose,
            sender: None,
            robot: None,
            channels: Vec::new(),
            token: LeaseToken(0),
            version: 0,
            key: bytes,
            send: false,
            security,
            generation: 0,
        })
    }

    fn queue(&mut self, to: &ParticipantId, key_id: u32, send: bool) {
        if self.members.contains_key(to) {
            let outbox = self.outbox.entry(to.clone()).or_default();
            outbox.install.insert(key_id, send);
            outbox.sent_ns = None;
        }
    }

    fn queue_retire(&mut self, to: &ParticipantId, key_id: u32) {
        if self.members.contains_key(to) {
            let outbox = self.outbox.entry(to.clone()).or_default();
            outbox.retire.insert(key_id);
            outbox.sent_ns = None;
        }
    }

    fn forget(&mut self, ids: &[u32]) {
        for id in ids {
            self.keys.remove(id);
            self.leases.remove(id);
        }
        for outbox in self.outbox.values_mut().chain([&mut self.host]) {
            outbox.install.retain(|id, _| !ids.contains(id));
        }
    }

    /// Returns the pending grants its previous generation failed; an error fails them all the same.
    pub fn attach(
        &mut self,
        rng: &mut dyn Rng,
        joining: Joining<'_>,
        access: &Access,
        now_ns: i64,
    ) -> Result<Vec<GrantId>, (Vec<GrantId>, CtlError)> {
        let failed = match self.members.get(joining.participant) {
            Some(m) if m.generation == joining.generation => return Ok(Vec::new()),
            Some(_) => self.detach(joining.participant),
            None => Vec::new(),
        };
        match self.admit(rng, joining, access, now_ns) {
            Ok(()) => Ok(failed),
            Err(err) => Err((failed, err)),
        }
    }

    fn admit(
        &mut self,
        rng: &mut dyn Rng,
        joining: Joining<'_>,
        access: &Access,
        now_ns: i64,
    ) -> Result<(), CtlError> {
        let Joining {
            participant,
            generation,
            device,
            robot,
        } = joining;
        let mut estop = self.draw(rng, KeyPurpose::Estop, Security::Mac)?;
        estop.sender = Some(participant.clone());
        estop.generation = generation;
        let estop_id = estop.key_id;
        self.keys.insert(estop_id, estop);
        self.members.insert(
            participant.clone(),
            Member {
                generation,
                device: device.to_string(),
                robot,
                estop: estop_id,
            },
        );
        let others: Vec<(ParticipantId, bool, u32)> = self
            .members
            .iter()
            .filter(|(id, _)| *id != participant)
            .map(|(id, m)| (id.clone(), m.robot, m.estop))
            .collect();
        for (other, other_robot, other_estop) in others {
            if other_robot {
                self.queue(&other, estop_id, false);
            }
            if robot {
                self.queue(participant, other_estop, false);
            }
        }
        let slots: Vec<Slot> = self.slots.keys().cloned().collect();
        for slot in slots {
            if &slot.robot == participant {
                self.rotate(rng, &slot, generation, access, now_ns)?;
            } else if let Some(state) = self.slots.get_mut(&slot)
                && access.may_read(device, &slot.robot, &state.path)
            {
                state.readers.insert(device.to_string());
                let versions: Vec<u32> = state.versions.values().copied().collect();
                for id in versions {
                    self.queue(participant, id, false);
                }
            }
        }
        Ok(())
    }

    /// It leaves every pending set at once, as if it had acknowledged.
    pub fn detach(&mut self, participant: &ParticipantId) -> Vec<GrantId> {
        if let Some(member) = self.members.remove(participant) {
            self.forget(&[member.estop]);
        }
        self.outbox.remove(participant);
        let failed: Vec<GrantId> = self
            .grants
            .iter()
            .filter(|(_, g)| &g.request.holder == participant || g.robots.contains(participant))
            .map(|(id, _)| *id)
            .collect();
        for id in &failed {
            self.refuse_grant(*id);
        }
        failed
    }
}

#[cfg(test)]
mod tests;
