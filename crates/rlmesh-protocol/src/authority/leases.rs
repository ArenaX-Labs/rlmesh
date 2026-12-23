//! The lease table: tokens, all-or-none grants with preemption and command groups, releases
//! and the ring of lease endings.

use alloc::collections::BTreeSet;

use super::{Authority, AuthorityEvent, ENDED, Grant};
use crate::prelude::*;
use crate::wire::authority::{estop_refusal, held_refusal};
use crate::wire::version::LEASE_HANDBACK;
use crate::wire::{
    ChannelId, CtlError, CtlStatus, Epoch, Lease, LeaseEnd, LeaseToken, Mode, ParticipantId,
    Reason, ReasonCode, Role,
};

#[derive(Clone, Debug)]
pub(super) struct Taken {
    pub(super) token: LeaseToken,
    pub(super) holder: ParticipantId,
    pub(super) channel: ChannelId,
}

impl Authority {
    pub(super) fn next_token(&mut self) -> LeaseToken {
        if let Some(token) = self.minting.take() {
            return token;
        }
        self.last_token += 1;
        LeaseToken(self.last_token)
    }

    /// Reserves the next lease token, for a verb whose keys go out before it is applied
    /// ([`Self::apply_minting`]).
    pub fn reserve_token(&mut self) -> LeaseToken {
        self.last_token += 1;
        LeaseToken(self.last_token)
    }

    pub(super) fn grant(
        &mut self,
        from: &ParticipantId,
        device: &str,
        epoch: Option<Epoch>,
        grant: &Grant,
        now_ns: i64,
        events: &mut Vec<AuthorityEvent>,
    ) -> Result<Vec<Lease>, CtlError> {
        let invalid = |message: String| CtlError::new(CtlStatus::InvalidRequest, message);
        let priority = self.require_role(from, Role::Controller)?.priority;
        if let Some(epoch) = epoch
            && epoch != self.epoch
        {
            return Err(CtlError::new(
                CtlStatus::StaleEpoch,
                format!("request epoch {epoch}, current {}", self.epoch),
            ));
        }
        match self.mode {
            Mode::Armed | Mode::Active => {}
            Mode::Estop => {
                let why = if self.estop_latched {
                    estop_refusal(&self.mode_reason, self.now_ns)
                } else {
                    "the session is in ESTOP, its e-stop cleared: disarm and arm it first".into()
                };
                return Err(CtlError::new(CtlStatus::EstopLatched, why));
            }
            Mode::Disarmed | Mode::Safe => {
                return Err(CtlError::new(
                    CtlStatus::InvalidTransition,
                    format!("session is {}; arm it first", self.mode),
                ));
            }
        }
        if grant.channels.is_empty() {
            return Err(invalid("a grant names no part".into()));
        }
        let mut named = BTreeSet::new();
        for channel in grant.channels.iter().chain(&grant.release) {
            if !named.insert(*channel) {
                return Err(invalid(format!(
                    "{} is named twice",
                    self.part_name(*channel)
                )));
            }
        }
        for channel in &grant.channels {
            let Some(part) = self.commandable(*channel) else {
                return Err(invalid(format!(
                    "{} is not a commandable part",
                    self.part_name(*channel)
                )));
            };
            if !self.is_attached(&part.owner) {
                return Err(CtlError::new(
                    CtlStatus::NotReady,
                    format!(
                        "{} is not present: its parts take a lease once it is back",
                        part.owner
                    ),
                ));
            }
            if let Some(why) = self.held.get(&part.owner) {
                return Err(CtlError::new(
                    CtlStatus::NotReady,
                    held_refusal(&part.owner, why),
                ));
            }
            self.config
                .access
                .check_lease(device, &part.owner, part.path.as_str(), priority)?;
        }
        let record = self.bindings.get(from).ok_or_else(|| {
            CtlError::new(
                CtlStatus::NotBound,
                format!("{from} has no binding: declare one first"),
            )
        })?;
        if record.fingerprint != grant.binding {
            return Err(CtlError::new(
                CtlStatus::NotBound,
                format!(
                    "binding {} is not {from}'s current binding {}",
                    grant.binding, record.fingerprint
                ),
            ));
        }
        if let Some(outside) = grant.channels.iter().find(|c| !record.channels.contains(c)) {
            return Err(CtlError::new(
                CtlStatus::NotBound,
                format!(
                    "{} is outside binding {}",
                    self.part_name(*outside),
                    record.fingerprint
                ),
            ));
        }
        // Install before authority: a lease waits until every stream of the binding has acknowledged a plan
        // that includes its contract.
        for c in &record.contracts {
            let needed = self.needed.get(&(from.clone(), c.channel)).copied();
            let installed = self
                .demands
                .get(&c.channel)
                .is_some_and(|d| needed.is_some_and(|n| d.installed(n)));
            if !installed {
                let path = self.part_name(c.channel);
                return Err(CtlError::new(
                    CtlStatus::NotReady,
                    format!(
                        "{path} has not installed the delivery plan for {from}'s binding \
                         (demand revision {}); retry once its publisher acknowledges it",
                        needed.unwrap_or(0)
                    ),
                ));
            }
        }
        for channel in &grant.release {
            if self.leases.get(channel).is_none_or(|l| &l.holder != from) {
                return Err(invalid(format!(
                    "{} is not held by {from}",
                    self.part_name(*channel)
                )));
            }
        }
        for (i, a) in grant.channels.iter().enumerate() {
            if let Some(group) = self.group_of(*a)
                && grant.channels[i + 1..]
                    .iter()
                    .any(|b| self.group_of(*b) == Some(group))
            {
                return Err(invalid(format!(
                    "two members of command group {:?} in one request",
                    group.1
                )));
            }
        }
        let mut preempted: Vec<(ChannelId, ChannelId)> = Vec::new();
        for channel in &grant.channels {
            match self.leases.get(channel) {
                Some(l) if &l.holder == from => {}
                Some(l) if l.priority < priority => {}
                Some(l) => {
                    return Err(CtlError::new(
                        CtlStatus::LeaseBusy,
                        format!(
                            "{} is held by {} at {:?}; {from} at {priority:?} cannot preempt it",
                            self.part_name(*channel),
                            l.holder,
                            l.priority
                        ),
                    ));
                }
                None => {}
            }
            for peer in self.group_peers(*channel) {
                if grant.release.contains(&peer) {
                    continue;
                }
                match self.leases.get(&peer) {
                    Some(l) if &l.holder == from => {
                        return Err(CtlError::new(
                            CtlStatus::GroupBusy,
                            format!(
                                "{from} holds {} in the same command group: release it in the same request",
                                self.part_name(peer)
                            ),
                        ));
                    }
                    Some(l) if l.priority < priority => preempted.push((peer, *channel)),
                    Some(l) => {
                        return Err(CtlError::new(
                            CtlStatus::GroupBusy,
                            format!(
                                "{}, in the command group of {}, is held by {} at {:?}",
                                self.part_name(peer),
                                self.part_name(*channel),
                                l.holder,
                                l.priority
                            ),
                        ));
                    }
                    None => {}
                }
            }
        }

        self.forget_taken();
        let ttl_ns = grant
            .ttl_ns
            .filter(|ttl| *ttl > 0)
            .unwrap_or(self.config.lease_grace_ns);
        let expires_ns = now_ns.saturating_add_unsigned(ttl_ns);
        for channel in &grant.release {
            if let Some(lease) = self.leases.remove(channel) {
                let why = self.reason(ReasonCode::Released, from, "");
                self.end(lease, why, events);
            }
        }
        let needs_token = grant
            .channels
            .iter()
            .any(|c| self.leases.get(c).is_none_or(|l| &l.holder != from));
        let token = needs_token.then(|| self.next_token());
        let mut granted = Vec::with_capacity(grant.channels.len());
        for channel in &grant.channels {
            if let Some(lease) = self.leases.get_mut(channel)
                && &lease.holder == from
            {
                lease.ttl_ns = ttl_ns;
                lease.expires_ns = expires_ns;
                granted.push(lease.clone());
                continue;
            }
            let lease = Lease {
                channel: *channel,
                holder: from.clone(),
                priority,
                token: token.unwrap_or_default(),
                ttl_ns,
                granted_ns: now_ns,
                expires_ns,
                binding: grant.binding,
                key_id: 0,
            };
            let part = self.part_name(*channel);
            self.commanded.insert(*channel);
            events.push(match self.leases.insert(*channel, lease.clone()) {
                Some(previous) => {
                    self.taken.insert(
                        *channel,
                        Taken {
                            token: lease.token,
                            holder: previous.holder.clone(),
                            channel: previous.channel,
                        },
                    );
                    let why = self.reason(ReasonCode::Preempted, from, "");
                    self.record_end(&previous, why, Some(&lease));
                    AuthorityEvent::LeasePreempted {
                        previous,
                        part: part.clone(),
                        by: lease.clone(),
                        by_part: part,
                    }
                }
                None => {
                    let ran_out = self.taken.get(channel).map(|t| t.token);
                    match ran_out.filter(|t| self.ran_out(*channel, *t) == Some(from)) {
                        Some(token) => self.retoken_taken(*channel, token, lease.token),
                        None => _ = self.taken.remove(channel),
                    }
                    AuthorityEvent::LeaseGranted {
                        lease: lease.clone(),
                        part,
                    }
                }
            });
            granted.push(lease);
        }
        for (peer, by) in preempted {
            if let (Some(previous), Some(by)) =
                (self.leases.remove(&peer), self.leases.get(&by).cloned())
            {
                self.taken.insert(
                    by.channel,
                    Taken {
                        token: by.token,
                        holder: previous.holder.clone(),
                        channel: peer,
                    },
                );
                let why = self.reason(ReasonCode::Preempted, from, "");
                self.record_end(&previous, why, Some(&by));
                let (part, by_part) = (self.part_name(peer), self.part_name(by.channel));
                events.push(AuthorityEvent::LeasePreempted {
                    previous,
                    part,
                    by,
                    by_part,
                });
            }
        }
        if self.mode == Mode::Armed && !self.leases.is_empty() {
            let why = self.reason(ReasonCode::FirstLease, from, "");
            self.set_mode(Mode::Active, why, events);
        }
        Ok(granted)
    }

    pub(super) fn release(
        &mut self,
        from: &ParticipantId,
        channels: &[ChannelId],
        token: LeaseToken,
        to: Option<&ParticipantId>,
        events: &mut Vec<AuthorityEvent>,
    ) -> Result<(), CtlError> {
        if channels.is_empty() {
            return Err(CtlError::new(
                CtlStatus::InvalidRequest,
                "a release names no part",
            ));
        }
        let unique: BTreeSet<ChannelId> = channels.iter().copied().collect();
        if unique.len() != channels.len() {
            return Err(CtlError::new(
                CtlStatus::InvalidRequest,
                "a release names a part twice",
            ));
        }
        for channel in channels {
            match self.leases.get(channel) {
                Some(lease) if &lease.holder == from && lease.token == token => {}
                Some(lease) => {
                    return Err(CtlError::new(
                        CtlStatus::StaleToken,
                        format!(
                            "{} is held by {} with {}, not {from} with {token}",
                            self.part_name(*channel),
                            lease.holder,
                            lease.token
                        ),
                    ));
                }
                None => {
                    return Err(CtlError::new(
                        CtlStatus::StaleToken,
                        format!("no lease on {}", self.part_name(*channel)),
                    ));
                }
            }
        }
        if let Some(to) = to {
            self.check_hand_back(channels, token, to)?;
        }
        let detail = to
            .map(|to| format!("handed back to {to}"))
            .unwrap_or_default();
        for channel in channels {
            if let Some(lease) = self.leases.remove(channel) {
                let why = self.reason(ReasonCode::Released, from, &detail);
                self.record_end_to(&lease, why.clone(), None, to.cloned());
                let part = self.part_name(lease.channel);
                events.push(AuthorityEvent::LeaseEnded {
                    lease,
                    part,
                    reason: why,
                });
            }
        }
        self.forget_taken();
        self.settle_after_release(from, "last lease released", events);
        Ok(())
    }

    fn check_hand_back(
        &self,
        channels: &[ChannelId],
        token: LeaseToken,
        to: &ParticipantId,
    ) -> Result<(), CtlError> {
        let refuse = |status, why: String| {
            let parts: Vec<String> = channels.iter().map(|c| self.part_name(*c)).collect();
            Err(CtlError::new(
                status,
                format!("cannot hand {} back to {to}: {why}", parts.join(", ")),
            ))
        };
        let mut lost = Vec::with_capacity(channels.len());
        for channel in channels {
            match self.taken.get(channel).filter(|t| t.token == token) {
                Some(taken) if &taken.holder == to => lost.push(taken.channel),
                Some(taken) => {
                    return refuse(
                        CtlStatus::InvalidRequest,
                        format!(
                            "this lease took it from {}, and only that controller is parked on it",
                            taken.holder
                        ),
                    );
                }
                None => {
                    return refuse(
                        CtlStatus::InvalidRequest,
                        "this lease took it from nobody, so no controller is parked on it to hand \
                         back to"
                            .into(),
                    );
                }
            }
        }
        let Some(target) = self.roster.get(to).filter(|p| p.present) else {
            return refuse(CtlStatus::NotPresent, "it is not attached".into());
        };
        if !target.supports.iter().any(|f| f == LEASE_HANDBACK) {
            return refuse(
                CtlStatus::Incompatible,
                format!(
                    "it does not support {LEASE_HANDBACK} and would stay parked; release \
                     plainly and call resume() in its process"
                ),
            );
        }
        if let Some(gone) = lost.iter().find(|c| {
            self.bindings
                .get(to)
                .is_none_or(|b| !b.channels.contains(c))
        }) {
            return refuse(
                CtlStatus::InvalidRequest,
                format!("it no longer binds {}", self.part_name(*gone)),
            );
        }
        for channel in channels {
            if let Some(robot) = self.parts.get(channel).map(|p| &p.owner)
                && let Some(why) = self.held.get(robot)
            {
                return refuse(
                    CtlStatus::NotReady,
                    format!(
                        "{}; a hand-back never clears that",
                        held_refusal(robot, why)
                    ),
                );
            }
        }
        Ok(())
    }

    fn forget_taken(&mut self) {
        let mut taken = core::mem::take(&mut self.taken);
        taken.retain(|channel, t| match self.leases.get(channel) {
            Some(lease) => lease.token == t.token,
            None => self.ran_out(*channel, t.token).is_some(),
        });
        self.taken = taken;
    }

    /// Who held `channel` last, when it was under `token` and that lease only ran out.
    fn ran_out(&self, channel: ChannelId, token: LeaseToken) -> Option<&ParticipantId> {
        let last = self
            .ended
            .iter()
            .rev()
            .find(|e| e.lease.channel == channel)?;
        (last.lease.token == token && last.reason.code == ReasonCode::HeartbeatLapse)
            .then_some(&last.lease.holder)
    }

    pub(super) fn retoken_taken(&mut self, channel: ChannelId, from: LeaseToken, to: LeaseToken) {
        if let Some(taken) = self.taken.get_mut(&channel)
            && taken.token == from
        {
            taken.token = to;
        }
    }

    pub(super) fn record_end(&mut self, lease: &Lease, reason: Reason, by: Option<&Lease>) {
        self.record_end_to(lease, reason, by, None);
    }

    fn record_end_to(
        &mut self,
        lease: &Lease,
        reason: Reason,
        by: Option<&Lease>,
        to: Option<ParticipantId>,
    ) {
        // Its receiver may not have read a hand-back yet: the newest of each part stays.
        self.ended
            .retain(|e| to.is_none() || e.to != to || e.lease.channel != lease.channel);
        if self.ended.len() >= ENDED
            && let Some(oldest) = (0..self.ended.len()).find(|i| !self.awaited(*i))
        {
            self.ended.remove(oldest);
        }
        self.ended.push_back(LeaseEnd {
            lease: lease.clone(),
            reason,
            by: by.cloned(),
            to,
        });
    }

    /// Whether someone may still act wrongly without the ending at `i`: one handed a part back
    /// would stay stopped, and one a part was taken from would ask for it again by itself.
    fn awaited(&self, i: usize) -> bool {
        let end = &self.ended[i];
        let same = |l: &Lease| l.channel == end.lease.channel && l.holder == end.lease.holder;
        let since = self.ended.range(i + 1..).any(|e| same(&e.lease));
        let taken = end.reason.code == ReasonCode::Preempted;
        end.to.is_some() || taken && !since && !self.leases.values().any(same)
    }

    pub(super) fn end(&mut self, lease: Lease, reason: Reason, events: &mut Vec<AuthorityEvent>) {
        self.record_end(&lease, reason.clone(), None);
        let part = self.part_name(lease.channel);
        events.push(AuthorityEvent::LeaseEnded {
            lease,
            part,
            reason,
        });
    }

    pub(super) fn end_leases_of(
        &mut self,
        id: &ParticipantId,
        reason: &Reason,
        events: &mut Vec<AuthorityEvent>,
    ) {
        for channel in self.held_by(id) {
            if let Some(lease) = self.leases.remove(&channel) {
                self.end(lease, reason.clone(), events);
            }
        }
    }

    pub(super) fn release_holder(
        &mut self,
        holder: &ParticipantId,
        channels: &[ChannelId],
        why: &Reason,
        events: &mut Vec<AuthorityEvent>,
    ) {
        let mut parts = Vec::with_capacity(channels.len());
        for channel in channels {
            if let Some(lease) = self.leases.remove(channel) {
                if let Some(part) = self.parts.get(channel) {
                    parts.push(format!("{}:{}", part.owner, part.path.as_str()));
                }
                self.end(lease, why.clone(), events);
            }
        }
        if !parts.is_empty() {
            events.push(AuthorityEvent::HolderLost {
                holder: holder.clone(),
                code: why.code,
                parts,
            });
        }
    }

    pub(super) fn held_by(&self, holder: &ParticipantId) -> Vec<ChannelId> {
        self.leases
            .values()
            .filter(|lease| &lease.holder == holder)
            .map(|lease| lease.channel)
            .collect()
    }

    pub(super) fn revoke_all(
        &mut self,
        code: ReasonCode,
        cause: &Reason,
        events: &mut Vec<AuthorityEvent>,
    ) {
        for (_, lease) in core::mem::take(&mut self.leases) {
            let why = Reason {
                code,
                ..cause.clone()
            };
            self.end(lease, why, events);
        }
    }
}
