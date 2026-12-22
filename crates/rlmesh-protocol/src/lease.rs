//! The holder's side of a lease, sans-IO: every participant that commands a
//! part tracks its lease here.
//!
//! A holder of one part keeps a [`LeaseClient`]; a holder of several keeps a [`LeaseGroup`]
//! (one all-or-none request, one client per part). The host is the only authority: this
//! client never grants, renews or extends anything on its own.
//!
//! - **Request.** [`LeaseClient::request`] builds the `GrantLease` verb; the host's
//!   [`CtlReply`] grants or refuses it ([`LeaseClient::on_reply`]).
//! - **Deadline.** The lease is usable until a local lower bound of the host's expiry: the
//!   request's send time plus the ttl, and the host's `expires_ns` converted as
//!   `expires − θ − ε`, so an offset error can only shorten it.
//! - **Renewal.** A newer snapshot carrying the same token moves the deadline forward. Once
//!   the deadline passes the lease is expired for good; only a new request commands again.
//! - **Loss.** A newer snapshot with another token on the part, none, or a new epoch revokes
//!   it.
//! - **Fencing.** Every chunk is stamped with the lease's token, binding and epoch and a seq
//!   increasing per token.
//!
//! Times are nanoseconds: `now_ns` in the holder's clock, `expires_ns` in session time.

#[allow(unused_imports)]
use crate::prelude::*;

use core::fmt;

use crate::wire::{
    ActionChunk, AuthoritySnapshot, ChannelId, Command, CtlError, CtlReply, Epoch, Fingerprint,
    InputRange, Lease, LeaseToken, Mode, ParticipantId, ReasonCode,
};
use bytes::Bytes;

use crate::clock::OffsetEstimate;

/// Where a lease stands, as its holder sees it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LeaseState {
    /// Nothing requested.
    Idle,
    /// A `GrantLease` is in flight.
    Requested,
    /// Held: chunks may be sent until the local deadline.
    Held,
    /// Held, but within the renewal margin of the local deadline.
    Expiring,
    /// The local deadline passed. Terminal until a new request.
    Expired,
    /// The host took it away (preempted, lapsed, a new epoch).
    Revoked {
        /// Why, as the snapshot shows it.
        reason: String,
    },
    /// The host refused the request.
    Refused {
        /// The refusal.
        error: CtlError,
    },
}

impl LeaseState {
    /// The state's lowercase name.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Requested => "requested",
            Self::Held => "held",
            Self::Expiring => "expiring",
            Self::Expired => "expired",
            Self::Revoked { .. } => "revoked",
            Self::Refused { .. } => "refused",
        }
    }
}

/// Why the holder may not send.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LeaseError {
    /// No lease is held (the state's name).
    NotHeld(&'static str),
    /// The local deadline passed.
    Expired,
}

impl fmt::Display for LeaseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotHeld(state) => write!(f, "no lease held ({state})"),
            Self::Expired => f.write_str("the lease expired by the local clock"),
        }
    }
}

impl core::error::Error for LeaseError {}

/// What a snapshot did to a held lease.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LeaseChange {
    /// The same token, with a later (or equal) host expiry.
    Renewed,
    /// Gone: the reason.
    Revoked(String),
}

#[derive(Clone, Debug)]
struct Held {
    lease: Lease,
    epoch: Epoch,
    deadline_ns: i64,
    seq: u64,
}

#[derive(Clone, Debug)]
enum State {
    Idle,
    Requested {
        sent_ns: i64,
        /// The lease asked for again (it expired here, or is renewed), which the host
        /// may still hold for this client: a higher class taking it before the answer
        /// is a preemption.
        previous: Option<(Lease, Epoch)>,
    },
    Held(Held),
    Expired {
        lease: Lease,
        epoch: Epoch,
    },
    Revoked {
        lease: Option<Lease>,
        reason: String,
        /// The lease of a higher class that took it, when one did.
        by: Option<Lease>,
    },
    Refused {
        error: CtlError,
    },
}

/// One part's lease, from its holder's side: see the module docs.
#[derive(Clone, Debug)]
pub struct LeaseClient {
    me: ParticipantId,
    channel: ChannelId,
    margin_ns: i64,
    state: State,
    /// The newest snapshot taken, as `(revision, host_ns)`.
    seen: Option<(u64, i64)>,
}

fn local_bound(expires_ns: i64, clock: Option<&OffsetEstimate>) -> Option<i64> {
    let clock = clock?;
    let error = i64::try_from(clock.error_ns).unwrap_or(i64::MAX);
    Some(
        expires_ns
            .saturating_sub(clock.offset_ns)
            .saturating_sub(error),
    )
}

impl LeaseClient {
    /// A client for `me`'s lease on `channel`; the lease is `Expiring` once
    /// `margin_ns` or less is left.
    pub fn new(me: ParticipantId, channel: ChannelId, margin_ns: i64) -> Self {
        Self {
            me,
            channel,
            margin_ns: margin_ns.max(0),
            state: State::Idle,
            seen: None,
        }
    }

    /// The part.
    pub fn channel(&self) -> ChannelId {
        self.channel
    }

    /// The state at `now_ns` (expiry applied).
    pub fn state(&mut self, now_ns: i64) -> LeaseState {
        self.tick(now_ns);
        match &self.state {
            State::Idle => LeaseState::Idle,
            State::Requested { .. } => LeaseState::Requested,
            State::Held(held) if held.deadline_ns.saturating_sub(now_ns) <= self.margin_ns => {
                LeaseState::Expiring
            }
            State::Held(_) => LeaseState::Held,
            State::Expired { .. } => LeaseState::Expired,
            State::Revoked { reason, .. } => LeaseState::Revoked {
                reason: reason.clone(),
            },
            State::Refused { error } => LeaseState::Refused {
                error: error.clone(),
            },
        }
    }

    /// The lease as granted (and as last renewed), while held.
    pub fn lease(&self) -> Option<&Lease> {
        match &self.state {
            State::Held(held) => Some(&held.lease),
            _ => None,
        }
    }

    /// The lease of a higher priority class that took this one away, while that is
    /// why it is revoked: an end the host gives as `PREEMPTED`, or (from a host
    /// that gives none) another holder of a higher class on the part in the same
    /// epoch.
    pub fn preempted_by(&self) -> Option<&Lease> {
        match &self.state {
            State::Revoked { by, .. } => by.as_ref(),
            _ => None,
        }
    }

    /// The token of the lease this client holds or last held (zero: none).
    pub fn token(&self) -> LeaseToken {
        match &self.state {
            State::Held(held) => held.lease.token,
            State::Expired { lease, .. }
            | State::Revoked {
                lease: Some(lease), ..
            } => lease.token,
            _ => LeaseToken(0),
        }
    }

    /// The local deadline, while held.
    pub fn deadline_ns(&self) -> Option<i64> {
        match &self.state {
            State::Held(held) => Some(held.deadline_ns),
            _ => None,
        }
    }

    /// Applies the local deadline.
    pub fn tick(&mut self, now_ns: i64) {
        if let State::Held(held) = &self.state
            && now_ns >= held.deadline_ns
        {
            self.state = State::Expired {
                lease: held.lease.clone(),
                epoch: held.epoch,
            };
        }
    }

    /// Starts a request: the `GrantLease` verb for this part under `binding`, sent
    /// at `now_ns`.
    pub fn request(&mut self, binding: Fingerprint, ttl_ns: Option<u64>, now_ns: i64) -> Command {
        let previous = match &self.state {
            State::Held(held) => Some((held.lease.clone(), held.epoch)),
            State::Expired { lease, epoch } => Some((lease.clone(), *epoch)),
            _ => None,
        };
        self.state = State::Requested {
            sent_ns: now_ns,
            previous,
        };
        Command::GrantLease {
            channels: vec![self.channel],
            release: Vec::new(),
            binding,
            ttl_ns,
        }
    }

    /// The host's reply to the request. Returns whether the lease is now
    /// held.
    pub fn on_reply(
        &mut self,
        reply: &CtlReply,
        clock: Option<&OffsetEstimate>,
        now_ns: i64,
    ) -> bool {
        let State::Requested { sent_ns, previous } = &self.state else {
            return false;
        };
        let (sent_ns, previous) = (*sent_ns, previous.clone());
        self.observe(&reply.state);
        if let Err(error) = &reply.result {
            self.state = match self.preempted(&reply.state, previous) {
                Some(revoked) => revoked,
                None => State::Refused {
                    error: error.clone(),
                },
            };
            return false;
        }
        let Some(lease) = reply
            .leases
            .iter()
            .find(|l| l.channel == self.channel && l.holder == self.me)
        else {
            return false;
        };
        // A newer snapshot came before this reply, and may show the lease gone: it is judged again.
        self.seen = Some((reply.state.revision, reply.state.host_ns));
        let by_request = sent_ns.saturating_add_unsigned(lease.ttl_ns);
        let deadline_ns =
            local_bound(lease.expires_ns, clock).map_or(by_request, |b| b.max(by_request));
        self.state = State::Held(Held {
            lease: lease.clone(),
            epoch: reply.state.epoch,
            deadline_ns,
            seq: 0,
        });
        self.tick(now_ns);
        matches!(self.state, State::Held(_))
    }

    fn observe(&mut self, snapshot: &AuthoritySnapshot) -> bool {
        let order = (snapshot.revision, snapshot.host_ns);
        if self.seen.is_some_and(|seen| order <= seen) {
            return false;
        }
        self.seen = Some(order);
        true
    }

    fn preempted(
        &self,
        snapshot: &AuthoritySnapshot,
        previous: Option<(Lease, Epoch)>,
    ) -> Option<State> {
        let (lease, epoch) = previous?;
        let (reason, by) = self.loss(snapshot, epoch, &lease)?;
        Some(State::Revoked {
            lease: Some(lease),
            reason,
            by: Some(by?),
        })
    }

    fn loss(
        &self,
        snapshot: &AuthoritySnapshot,
        epoch: Epoch,
        lease: &Lease,
    ) -> Option<(String, Option<Lease>)> {
        let token = lease.token;
        let held = snapshot
            .lease(self.channel)
            .is_some_and(|now| now.token == token && now.holder == self.me);
        if held && snapshot.epoch == epoch {
            return None;
        }
        if let Some(end) = snapshot
            .ended
            .iter()
            .rev()
            .find(|e| e.lease.channel == self.channel && e.lease.token == token)
        {
            let by = end
                .by
                .clone()
                .filter(|_| end.reason.code == ReasonCode::Preempted);
            return Some((end.reason.to_string(), by));
        }
        if snapshot.epoch != epoch {
            return Some((format!("epoch {} began", snapshot.epoch), None));
        }
        Some(match snapshot.lease(self.channel) {
            Some(now) if now.holder == self.me => (
                format!("re-issued under {} (the binding changed)", now.token),
                None,
            ),
            Some(now) => (
                format!(
                    "preempted by {} ({:?}, {})",
                    now.holder, now.priority, now.token
                ),
                (now.priority > lease.priority).then(|| now.clone()),
            ),
            None if snapshot.mode == Mode::Safe => ("lapsed: the session is SAFE".into(), None),
            None if snapshot.mode == Mode::Estop => ("the session is in ESTOP".into(), None),
            None => ("ended by the host".into(), None),
        })
    }

    /// An authority snapshot (an update, or a reply's state). Snapshots older than the
    /// newest taken are ignored. Renews or revokes a held lease, and revokes one that
    /// expired locally once the host shows it gone.
    pub fn on_snapshot(
        &mut self,
        snapshot: &AuthoritySnapshot,
        clock: Option<&OffsetEstimate>,
        now_ns: i64,
    ) -> Option<LeaseChange> {
        if !self.observe(snapshot) {
            return None;
        }
        self.tick(now_ns);
        let (lease, (reason, by)) = match &self.state {
            State::Held(held) => match self.loss(snapshot, held.epoch, &held.lease) {
                Some(loss) => (held.lease.clone(), loss),
                None => {
                    let now = snapshot.lease(self.channel)?.clone();
                    let bound = local_bound(now.expires_ns, clock);
                    if let State::Held(held) = &mut self.state {
                        if let Some(bound) = bound {
                            held.deadline_ns = held.deadline_ns.max(bound);
                        }
                        held.lease = now;
                    }
                    return Some(LeaseChange::Renewed);
                }
            },
            State::Expired { lease, epoch } => (lease.clone(), self.loss(snapshot, *epoch, lease)?),
            State::Requested { previous, .. } => {
                let revoked = self.preempted(snapshot, previous.clone())?;
                let State::Revoked { reason, .. } = &revoked else {
                    return None;
                };
                let reason = reason.clone();
                self.state = revoked;
                return Some(LeaseChange::Revoked(reason));
            }
            _ => return None,
        };
        self.state = State::Revoked {
            lease: Some(lease),
            reason: reason.clone(),
            by,
        };
        Some(LeaseChange::Revoked(reason))
    }

    /// Stamps one chunk of `count` actions (packed at the command stride) with the
    /// lease's token, binding and epoch, the next seq and `source` (this holder),
    /// or refuses when the lease is not held at `now_ns`.
    #[allow(clippy::too_many_arguments)]
    pub fn chunk(
        &mut self,
        actions: Bytes,
        count: u32,
        t0_ns: i64,
        dt_ns: u64,
        valid_until_ns: i64,
        based_on: Vec<InputRange>,
        now_ns: i64,
    ) -> Result<ActionChunk, LeaseError> {
        self.tick(now_ns);
        match &mut self.state {
            State::Held(held) => {
                held.seq += 1;
                Ok(ActionChunk {
                    channel: self.channel,
                    epoch: held.epoch,
                    lease_token: held.lease.token,
                    seq: held.seq,
                    source: self.me.clone(),
                    binding: held.lease.binding,
                    based_on,
                    t0_ns,
                    dt_ns,
                    replace_from_ns: t0_ns,
                    valid_until_ns,
                    count,
                    actions,
                    publish_ns: now_ns,
                    tick: 0,
                })
            }
            State::Expired { .. } => Err(LeaseError::Expired),
            _ => Err(LeaseError::NotHeld(self.state_name())),
        }
    }

    fn state_name(&self) -> &'static str {
        match &self.state {
            State::Idle => "idle",
            State::Requested { .. } => "requested",
            State::Held(_) => "held",
            State::Expired { .. } => "expired",
            State::Revoked { .. } => "revoked",
            State::Refused { .. } => "refused",
        }
    }

    /// Gives the lease back: the `ReleaseLease` verb, when one was held (or
    /// had expired locally but may still be held at the host).
    pub fn release(&mut self) -> Option<Command> {
        let token = match &self.state {
            State::Held(held) => held.lease.token,
            State::Expired { lease, .. } => lease.token,
            _ => {
                self.state = State::Idle;
                return None;
            }
        };
        self.state = State::Idle;
        Some(Command::ReleaseLease {
            channels: vec![self.channel],
            token,
            to: None,
        })
    }

    /// Drops the lease locally without telling the host (the connection that held
    /// it is gone, so its token must never be used again).
    pub fn forget(&mut self) -> LeaseToken {
        let token = self.token();
        self.state = State::Idle;
        token
    }
}

/// A binding's leases, as a controller holds them: a `GrantLease` for every
/// part ([`Self::request`]) or for one robot's ([`Self::request_some`]), then
/// one [`LeaseClient`] per part for its deadline, renewal, loss and release.
#[derive(Clone, Debug)]
pub struct LeaseGroup {
    clients: Vec<LeaseClient>,
}

impl LeaseGroup {
    /// `me`'s leases on `channels`; see [`LeaseClient::new`] for the margin.
    pub fn new(me: &ParticipantId, channels: &[ChannelId], margin_ns: i64) -> Self {
        Self {
            clients: channels
                .iter()
                .map(|channel| LeaseClient::new(me.clone(), *channel, margin_ns))
                .collect(),
        }
    }

    /// The parts, in order.
    pub fn channels(&self) -> Vec<ChannelId> {
        self.clients.iter().map(LeaseClient::channel).collect()
    }

    /// Starts a request for every part at once: the one `GrantLease` verb,
    /// sent at `now_ns`.
    pub fn request(&mut self, binding: Fingerprint, ttl_ns: Option<u64>, now_ns: i64) -> Command {
        for client in &mut self.clients {
            client.request(binding, ttl_ns, now_ns);
        }
        Command::GrantLease {
            channels: self.channels(),
            release: Vec::new(),
            binding,
            ttl_ns,
        }
    }

    /// Starts a request for `channels` only (one robot's parts): their `GrantLease`
    /// verb, sent at `now_ns`.
    pub fn request_some(
        &mut self,
        channels: &[ChannelId],
        binding: Fingerprint,
        ttl_ns: Option<u64>,
        now_ns: i64,
    ) -> Command {
        for client in self
            .clients
            .iter_mut()
            .filter(|c| channels.contains(&c.channel()))
        {
            client.request(binding, ttl_ns, now_ns);
        }
        Command::GrantLease {
            channels: channels.to_vec(),
            release: Vec::new(),
            binding,
            ttl_ns,
        }
    }

    /// The host's reply to [`Self::request_some`] for `channels`. Returns
    /// whether every one of them is now held.
    pub fn on_reply_some(
        &mut self,
        channels: &[ChannelId],
        reply: &CtlReply,
        clock: Option<&OffsetEstimate>,
        now_ns: i64,
    ) -> bool {
        let mut all = true;
        for client in self
            .clients
            .iter_mut()
            .filter(|c| channels.contains(&c.channel()))
        {
            all &= client.on_reply(reply, clock, now_ns);
        }
        all
    }

    /// The parts not held at `now_ns`, in order.
    pub fn unheld(&mut self, now_ns: i64) -> Vec<ChannelId> {
        self.clients
            .iter_mut()
            .filter_map(|client| {
                client.tick(now_ns);
                client.lease().is_none().then(|| client.channel())
            })
            .collect()
    }

    /// The host's reply to the request. Returns whether every lease is now
    /// held.
    pub fn on_reply(
        &mut self,
        reply: &CtlReply,
        clock: Option<&OffsetEstimate>,
        now_ns: i64,
    ) -> bool {
        let mut all = true;
        for client in &mut self.clients {
            all &= client.on_reply(reply, clock, now_ns);
        }
        all
    }

    /// An authority snapshot, applied to every part: what it did to each.
    pub fn on_snapshot(
        &mut self,
        snapshot: &AuthoritySnapshot,
        clock: Option<&OffsetEstimate>,
        now_ns: i64,
    ) -> Vec<(ChannelId, LeaseChange)> {
        self.clients
            .iter_mut()
            .filter_map(|client| {
                let change = client.on_snapshot(snapshot, clock, now_ns)?;
                Some((client.channel(), change))
            })
            .collect()
    }

    /// The lease of a higher class that took `channel` away, while that is
    /// why it is revoked ([`LeaseClient::preempted_by`]).
    pub fn preempted_by(&self, channel: ChannelId) -> Option<&Lease> {
        self.clients
            .iter()
            .find(|c| c.channel() == channel)?
            .preempted_by()
    }

    /// The lease on `channel`, while held at `now_ns`.
    pub fn lease(&mut self, channel: ChannelId, now_ns: i64) -> Option<&Lease> {
        let client = self.clients.iter_mut().find(|c| c.channel() == channel)?;
        client.tick(now_ns);
        client.lease()
    }

    /// The leases held at `now_ns`.
    pub fn held(&mut self, now_ns: i64) -> Vec<Lease> {
        self.clients
            .iter_mut()
            .filter_map(|client| {
                client.tick(now_ns);
                client.lease().cloned()
            })
            .collect()
    }

    /// Whether every part's lease is held at `now_ns`.
    pub fn holds_all(&mut self, now_ns: i64) -> bool {
        self.clients.iter_mut().all(|client| {
            client.tick(now_ns);
            client.lease().is_some()
        })
    }

    /// Gives every lease back: one `ReleaseLease` verb per token still held
    /// (or expired locally but maybe still held at the host).
    pub fn release(&mut self) -> Vec<Command> {
        let mut by_token: Vec<(LeaseToken, Vec<ChannelId>)> = Vec::new();
        for client in &mut self.clients {
            let Some(Command::ReleaseLease {
                channels, token, ..
            }) = client.release()
            else {
                continue;
            };
            match by_token.iter_mut().find(|(t, _)| *t == token) {
                Some((_, all)) => all.extend(channels),
                None => by_token.push((token, channels)),
            }
        }
        by_token
            .into_iter()
            .map(|(token, channels)| Command::ReleaseLease {
                channels,
                token,
                to: None,
            })
            .collect()
    }

    /// Marks the leases on `channels` given back, with no verb: the caller
    /// sent its own release (a hand-back) and the host took it.
    pub fn released(&mut self, channels: &[ChannelId]) {
        for client in self
            .clients
            .iter_mut()
            .filter(|c| channels.contains(&c.channel()))
        {
            let _ = client.release();
        }
    }
}

#[cfg(test)]
mod tests;
