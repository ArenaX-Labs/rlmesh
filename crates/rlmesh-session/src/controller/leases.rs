use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use crate::spec::Binding;
use crate::wire::{AuthoritySnapshot, ChannelId, ClockMode, CtlReply, Lease, Mode, ParticipantId};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

use crate::chunk::ChunkPublisher;
use crate::clock::OffsetEstimate;
use crate::error::SessionError;
use crate::lease::{LeaseChange, LeaseGroup};
use crate::participant::Participant;
use crate::schedule::RunEvent;

use super::Controller;
use super::parking::{Parked, Taken};

const REQUEST_GAP: Duration = Duration::from_millis(50);

pub(super) struct Leases {
    group: Mutex<LeaseGroup>,
    publishers: Mutex<BTreeMap<ChannelId, ChunkPublisher>>,
    pub(super) want: AtomicBool,
    pub(super) request: tokio::sync::Mutex<()>,
    pub(super) wake: Notify,
    ttl: Option<Duration>,
    pub(super) auto_resume: AtomicBool,
    parked: Mutex<Vec<Parked>>,
    taken: Mutex<BTreeMap<ChannelId, Taken>>,
    pub(super) ends_seen: AtomicU64,
    pub(super) events: Arc<Mutex<VecDeque<RunEvent>>>,
    settle: Mutex<()>,
}

impl Leases {
    pub(super) fn new(
        me: &ParticipantId,
        channels: &[ChannelId],
        ttl: Option<Duration>,
        events: Arc<Mutex<VecDeque<RunEvent>>>,
    ) -> Self {
        Self {
            group: Mutex::new(LeaseGroup::new(me, channels, 0)),
            publishers: Mutex::new(BTreeMap::new()),
            want: AtomicBool::new(false),
            request: tokio::sync::Mutex::new(()),
            wake: Notify::new(),
            ttl,
            auto_resume: AtomicBool::new(false),
            parked: Mutex::new(Vec::new()),
            taken: Mutex::new(BTreeMap::new()),
            ends_seen: AtomicU64::new(0),
            events,
            settle: Mutex::new(()),
        }
    }

    fn settle(&self) -> MutexGuard<'_, ()> {
        self.settle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(super) fn group(&self) -> MutexGuard<'_, LeaseGroup> {
        self.group
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(super) fn publishers(&self) -> MutexGuard<'_, BTreeMap<ChannelId, ChunkPublisher>> {
        self.publishers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(super) fn parked(&self) -> MutexGuard<'_, Vec<Parked>> {
        self.parked
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(super) fn taken(&self) -> MutexGuard<'_, BTreeMap<ChannelId, Taken>> {
        self.taken
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(super) fn sync(&self, participant: &Participant) {
        // Taken under the lock: a view fetched before it could be older
        // than one another thread applied meanwhile.
        let _settle = self.settle();
        let Some(snapshot) = participant.authority_view().current() else {
            return;
        };
        let now = participant.clock().now_ns();
        let clock = participant.clock_estimate();
        self.apply(participant.id(), &snapshot, clock.as_ref(), now);
    }

    fn apply(
        &self,
        me: &ParticipantId,
        snapshot: &AuthoritySnapshot,
        clock: Option<&OffsetEstimate>,
        now: i64,
    ) {
        let changes = self.group().on_snapshot(snapshot, clock, now);
        for (channel, change) in changes {
            if let LeaseChange::Revoked(reason) = change {
                self.lost(me, snapshot, channel, &reason, now);
            }
        }
        self.take_hand_backs(snapshot, me);
    }

    fn on_grant_reply(
        &self,
        me: &ParticipantId,
        channels: &[ChannelId],
        reply: &CtlReply,
        clock: Option<&OffsetEstimate>,
        now: i64,
    ) {
        let _settle = self.settle();
        let revoked: Vec<ChannelId> = {
            let mut group = self.group();
            let before: Vec<bool> = channels
                .iter()
                .map(|c| group.preempted_by(*c).is_some())
                .collect();
            group.on_reply_some(channels, reply, clock, now);
            channels
                .iter()
                .zip(before)
                .filter(|(c, was)| !was && group.preempted_by(**c).is_some())
                .map(|(c, _)| *c)
                .collect()
        };
        for channel in revoked {
            let why = "preempted while asked for again";
            self.lost(me, &reply.state, channel, why, now);
        }
    }

    fn lost(
        &self,
        me: &ParticipantId,
        snapshot: &AuthoritySnapshot,
        channel: ChannelId,
        reason: &str,
        now: i64,
    ) {
        let part = snapshot.part_name(channel);
        info!(participant = %me, %part, %reason, "lease lost");
        self.taken().remove(&channel);
        let by = self.group().preempted_by(channel).cloned();
        if let Some(by) = by
            && !self.auto_resume.load(Ordering::Relaxed)
        {
            self.park(snapshot, channel, &by);
        }
        let held = self.group().lease(channel, now).map(|l| l.token);
        let mut publishers = self.publishers();
        if publishers
            .get(&channel)
            .is_some_and(|p| Some(p.token()) != held)
        {
            publishers.remove(&channel);
        }
    }

    pub(super) async fn rebind(
        &self,
        participant: &Participant,
        binding: &Binding,
        state: &AuthoritySnapshot,
    ) {
        let _request = self.request.lock().await;
        let me = participant.id();
        let channels = binding.channels();
        let now = participant.clock().now_ns();
        let estimate = participant.clock_estimate();
        let mut group = LeaseGroup::new(me, &channels, 0);
        for lease in state.leases.iter().filter(|l| {
            &l.holder == me && l.binding == binding.fingerprint && channels.contains(&l.channel)
        }) {
            let ttl = i64::try_from(lease.ttl_ns).unwrap_or(i64::MAX);
            let _ = group.request_some(&[lease.channel], binding.fingerprint, None, now - ttl);
            let reply = CtlReply {
                result: Ok(()),
                state: state.clone(),
                leases: vec![lease.clone()],
                request_id: 0,
                keys: Vec::new(),
            };
            group.on_reply_some(&[lease.channel], &reply, estimate.as_ref(), now);
        }
        let held = group.held(now);
        *self.group() = group;
        for lease in &held {
            if let Some(taken) = self.taken().get_mut(&lease.channel) {
                taken.token = lease.token;
            }
        }
        self.publishers().retain(|channel, p| {
            held.iter()
                .any(|l| l.channel == *channel && l.token == p.token())
        });
        for lease in &held {
            if self.publishers().contains_key(&lease.channel) {
                continue;
            }
            match participant.chunk_publisher(lease).await {
                Ok(publisher) => {
                    let part = state.part_name(lease.channel);
                    info!(participant = %me, %part, token = %lease.token, "lease kept across a rebind");
                    self.publishers().insert(lease.channel, publisher);
                }
                Err(err) => warn!(participant = %me, %err, "no chunk sender after a rebind"),
            }
        }
    }

    fn holds_all(&self, participant: &Participant) -> bool {
        self.group().holds_all(participant.clock().now_ns())
    }

    fn wanted(&self, participant: &Participant) -> Vec<ChannelId> {
        let unheld = self.group().unheld(participant.clock().now_ns());
        if self.parked().is_empty() {
            return unheld;
        }
        let names: Vec<String> = participant.authority_view().with(|view| {
            unheld
                .iter()
                .map(|c| view.map_or_else(|| c.to_string(), |v| v.part_name(*c)))
                .collect()
        });
        unheld
            .into_iter()
            .zip(names)
            .filter(|(_, part)| !self.is_parked(part))
            .map(|(channel, _)| channel)
            .collect()
    }

    fn clocks_mapped(&self, participant: &Participant) -> bool {
        let channels = self.group().channels();
        participant.authority_view().with(|view| {
            view.is_some_and(|view| unmapped_clocks(view, participant.id(), &channels).is_empty())
        })
    }

    async fn wait_for_clocks(
        &self,
        participant: &Participant,
        timeout: Duration,
    ) -> Result<(), SessionError> {
        let channels = self.group().channels();
        let me = participant.id().clone();
        let what = "the session host to measure the clocks of this controller and its robots";
        let waited = participant
            .wait_for(what, timeout, |view| {
                !matches!(view.mode, Mode::Armed | Mode::Active)
                    || unmapped_clocks(view, &me, &channels).is_empty()
            })
            .await;
        match waited {
            Err(SessionError::Timeout(timeout, _)) => {
                let unmapped = participant.authority().map_or_else(Vec::new, |view| {
                    unmapped_clocks(&view, &me, &channels)
                        .iter()
                        .map(ToString::to_string)
                        .collect()
                });
                Err(SessionError::Timeout(
                    timeout,
                    format!(
                        "the session host to measure the clock of {}: an edge rejects chunks \
                         until it has",
                        unmapped.join(", ")
                    ),
                ))
            }
            other => other.map(|_| ()),
        }
    }

    async fn wait_for_plans(
        &self,
        participant: &Participant,
        timeout: Duration,
    ) -> Result<(), SessionError> {
        let me = participant.id().clone();
        let what = "the robots' publishers to install this binding's delivery plans";
        let waited = participant
            .wait_for(what, timeout, |view| {
                !matches!(view.mode, Mode::Armed | Mode::Active)
                    || uninstalled_plans(view, &me).is_empty()
            })
            .await;
        match waited {
            Err(SessionError::Timeout(timeout, _)) => {
                let parts = participant.authority().map_or_else(Vec::new, |view| {
                    uninstalled_plans(&view, &me)
                        .into_iter()
                        .map(|c| view.part_name(c))
                        .collect()
                });
                Err(SessionError::Timeout(
                    timeout,
                    format!(
                        "the publishers of {} to install this binding's delivery plans: the \
                         host grants no lease until they have",
                        parts.join(", ")
                    ),
                ))
            }
            other => other.map(|_| ()),
        }
    }

    async fn grant(
        &self,
        participant: &Participant,
        keeper: bool,
    ) -> Result<Vec<Lease>, SessionError> {
        let _request = self.request.lock().await;
        if keeper && !self.want.load(Ordering::Relaxed) {
            return Ok(Vec::new());
        }
        let ttl_ns = self
            .ttl
            .map(|ttl| u64::try_from(ttl.as_nanos()).unwrap_or(u64::MAX));
        let unheld = self.wanted(participant);
        let mut robots: Vec<(ParticipantId, Vec<ChannelId>)> = Vec::new();
        participant.authority_view().with(|view| {
            let Some(view) = view else {
                return;
            };
            for channel in &unheld {
                let Some(part) = view.part(*channel) else {
                    continue;
                };
                if !view.participant(&part.owner).is_some_and(|p| p.present) {
                    continue;
                }
                match robots.iter_mut().find(|(r, _)| *r == part.owner) {
                    Some((_, channels)) => channels.push(*channel),
                    None => robots.push((part.owner.clone(), vec![*channel])),
                }
            }
        });
        let mut granted = Vec::new();
        let mut refused = None;
        for (_, channels) in robots {
            let command = self.group().request_some(
                &channels,
                participant.binding_fingerprint(),
                ttl_ns,
                participant.clock().now_ns(),
            );
            let reply = match participant.command(command).await {
                Ok(reply) => reply,
                Err(err) => {
                    refused = Some(err);
                    continue;
                }
            };
            let now = participant.clock().now_ns();
            let clock = participant.clock_estimate();
            self.on_grant_reply(participant.id(), &channels, &reply, clock.as_ref(), now);
            match &reply.result {
                Ok(()) => {
                    self.note_taken(participant.id(), &reply);
                    granted.extend(reply.leases.iter().cloned());
                }
                Err(err) => refused = Some(SessionError::Rejected(err.clone())),
            }
        }
        if granted.is_empty()
            && let Some(err) = refused
        {
            return Err(err);
        }
        for lease in &granted {
            let current = self
                .publishers()
                .get(&lease.channel)
                .is_some_and(|p| p.token() == lease.token);
            if current {
                continue;
            }
            let publisher = participant.chunk_publisher(lease).await?;
            let part = participant
                .authority()
                .map_or_else(|| lease.channel.to_string(), |v| v.part_name(lease.channel));
            info!(participant = %participant.id(), %part, token = %lease.token, "lease granted");
            self.publishers().insert(lease.channel, publisher);
        }
        Ok(granted)
    }

    pub(super) async fn release(&self, participant: &Participant) -> Result<(), SessionError> {
        let _request = self.request.lock().await;
        let commands = self.group().release();
        self.publishers().clear();
        for command in commands {
            participant.command(command).await?;
        }
        Ok(())
    }
}

fn unmapped_clocks<'a>(
    view: &'a AuthoritySnapshot,
    me: &'a ParticipantId,
    channels: &[ChannelId],
) -> Vec<&'a ParticipantId> {
    if view.clock_mode != ClockMode::Wall {
        return Vec::new();
    }
    let mut unmapped: Vec<&ParticipantId> = Vec::new();
    if view.clock(me).is_none() {
        unmapped.push(me);
    }
    for part in channels.iter().filter_map(|c| view.part(*c)) {
        if view.clock(&part.owner).is_none()
            && view.participant(&part.owner).is_some_and(|p| p.present)
            && !unmapped.contains(&&part.owner)
        {
            unmapped.push(&part.owner);
        }
    }
    unmapped
}

fn uninstalled_plans(view: &AuthoritySnapshot, me: &ParticipantId) -> Vec<ChannelId> {
    let Some(binding) = view.binding(me) else {
        return Vec::new();
    };
    let present = |channel: ChannelId| {
        view.parts
            .iter()
            .find(|p| p.channel == channel || p.applied_channel == Some(channel))
            .and_then(|p| view.participant(&p.owner))
            .is_some_and(|p| p.present)
    };
    binding
        .contracts
        .iter()
        .map(|c| c.channel)
        .filter(|c| present(*c))
        .filter(|c| !view.demand(*c).is_some_and(|d| d.installed(d.revision)))
        .collect()
}

pub(super) async fn keep_leases(
    participant: Arc<Participant>,
    leases: Arc<Leases>,
    retry: Duration,
    cancel: CancellationToken,
) {
    let mut view = participant.watch();
    loop {
        leases.sync(&participant);
        let wanted = leases.want.load(Ordering::Relaxed);
        let mode = participant.authority().map(|v| v.mode);
        if wanted
            && !leases.wanted(&participant).is_empty()
            && matches!(mode, Some(Mode::Armed | Mode::Active))
            && leases.clocks_mapped(&participant)
        {
            match leases.grant(&participant, true).await {
                Ok(_) => {}
                Err(err) => {
                    debug!(participant = %participant.id(), %err, "lease request refused");
                    tokio::select! {
                        () = cancel.cancelled() => return,
                        () = tokio::time::sleep(REQUEST_GAP) => {}
                    }
                }
            }
        }
        tokio::select! {
            () = cancel.cancelled() => return,
            changed = view.changed() => if changed.is_err() { return },
            () = leases.wake.notified() => {}
            () = tokio::time::sleep(retry) => {}
        }
    }
}

impl Controller {
    /// Whether this controller holds every lease its binding commands.
    pub fn holds(&self) -> bool {
        self.leases.sync(&self.participant);
        self.leases.holds_all(&self.participant)
    }

    /// Whether it holds at least one of its leases.
    pub fn holds_any(&self) -> bool {
        !self.leases().is_empty()
    }

    /// The leases held now.
    pub fn leases(&self) -> Vec<Lease> {
        self.leases.sync(&self.participant);
        self.leases.group().held(self.participant.clock().now_ns())
    }

    /// Takes the binding's leases now (all or none), preempting a lower class;
    /// from then on the keeper holds them, parked or not. First waits for the
    /// host to map the clocks an edge needs and for the robots' publishers to
    /// install the delivery plans of the streams it reads.
    ///
    /// # Errors
    ///
    /// [`SessionError::Timeout`] naming what is missing, past the wait timeout.
    /// A refusal (`LEASE_BUSY`, `GROUP_BUSY`, `NOT_READY`, ...) leaves the keeper
    /// as it was, parked parts too.
    pub async fn acquire(&self) -> Result<Vec<Lease>, SessionError> {
        let started = tokio::time::Instant::now();
        self.leases
            .wait_for_clocks(&self.participant, self.wait_timeout)
            .await?;
        let left = self.wait_timeout.saturating_sub(started.elapsed());
        self.leases.wait_for_plans(&self.participant, left).await?;
        let parked = std::mem::take(&mut *self.leases.parked());
        let leases = match self.leases.grant(&self.participant, false).await {
            Ok(leases) => leases,
            Err(err) => {
                self.leases.parked().extend(parked);
                return Err(err);
            }
        };
        self.leases.want.store(true, Ordering::Relaxed);
        Ok(leases)
    }

    /// Gives the leases back and stops the keeper from re-requesting them.
    pub async fn release(&self) -> Result<(), SessionError> {
        self.leases.want.store(false, Ordering::Relaxed);
        self.leases.release(&self.participant).await
    }

    /// Lets the keeper request the leases (once warm) and keep them.
    pub fn want_leases(&self) {
        if !self.leases.want.swap(true, Ordering::Relaxed) {
            self.leases.wake.notify_one();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::{
        CtlError, CtlStatus, Epoch, Fingerprint, LastStop, LeaseEnd, LeaseToken, PriorityClass,
        Reason, ReasonCode, SessionId,
    };

    const MS: i64 = 1_000_000;
    const PART: ChannelId = ChannelId(3);

    fn id(name: &str) -> ParticipantId {
        ParticipantId::new(name).expect("id")
    }

    fn lease(holder: &str, priority: PriorityClass, token: u64) -> Lease {
        Lease {
            channel: PART,
            holder: id(holder),
            priority,
            token: LeaseToken(token),
            ttl_ns: 300 * MS as u64,
            granted_ns: 0,
            expires_ns: 10_000 * MS,
            binding: Fingerprint::from(7),
            key_id: 0,
        }
    }

    fn end(lease: Lease, code: ReasonCode, revision: u64) -> LeaseEnd {
        LeaseEnd {
            lease,
            reason: Reason {
                revision,
                ..Reason::new(code)
            },
            by: None,
            to: None,
        }
    }

    fn snapshot(revision: u64, leases: Vec<Lease>, ended: Vec<LeaseEnd>) -> AuthoritySnapshot {
        AuthoritySnapshot {
            session: SessionId::new(),
            epoch: Epoch(1),
            revision,
            mode: Mode::Active,
            estop_latched: false,
            roster: Vec::new(),
            leases,
            clocks: Vec::new(),
            host_ns: revision.cast_signed() * MS,
            parts: Vec::new(),
            protocol_minor: 0,
            supports: Vec::new(),
            clock_mode: ClockMode::Wall,
            tick_ns: 0,
            bindings: Vec::new(),
            contract: BTreeMap::new(),
            demands: Vec::new(),
            mode_reason: Reason::default(),
            ended,
            last_stop: LastStop::default(),
            held: Vec::new(),
        }
    }

    fn reply(result: Result<(), CtlError>, state: AuthoritySnapshot) -> CtlReply {
        CtlReply {
            request_id: 0,
            leases: state.leases.clone(),
            result,
            state,
            keys: Vec::new(),
        }
    }

    struct Race {
        model: ParticipantId,
        leases: Leases,
        taken: AuthoritySnapshot,
        handed_back: AuthoritySnapshot,
    }

    fn race() -> Race {
        let model = id("model");
        let leases = Leases::new(&model, &[PART], None, Arc::default());
        let held = lease("model", PriorityClass::Model, 1);
        let operator = lease("operator", PriorityClass::Operator, 2);
        let granted = reply(Ok(()), snapshot(1, vec![held.clone()], Vec::new()));
        let _ = leases.group().request_some(&[PART], held.binding, None, 0);
        leases.on_grant_reply(&model, &[PART], &granted, None, MS);
        let _ = leases
            .group()
            .request_some(&[PART], held.binding, None, 400 * MS);
        let preempted = LeaseEnd {
            by: Some(operator.clone()),
            ..end(held, ReasonCode::Preempted, 2)
        };
        let returned = LeaseEnd {
            to: Some(model.clone()),
            ..end(operator.clone(), ReasonCode::Released, 3)
        };
        Race {
            model,
            leases,
            taken: snapshot(2, vec![operator], vec![preempted.clone()]),
            handed_back: snapshot(3, Vec::new(), vec![preempted, returned]),
        }
    }

    fn busy() -> CtlError {
        CtlError::new(CtlStatus::LeaseBusy, "held by operator at Operator")
    }

    fn handed_back(leases: &Leases) -> usize {
        leases
            .events
            .lock()
            .expect("events")
            .iter()
            .filter(|e| matches!(e, RunEvent::HandedBack { .. }))
            .count()
    }

    #[test]
    fn a_refusal_taken_in_after_the_hand_back_leaves_the_part_resumed() {
        let Race {
            model,
            leases,
            taken,
            handed_back: back,
        } = race();
        leases.apply(&model, &back, None, 410 * MS);
        assert!(leases.parked().is_empty(), "handed back");
        assert_eq!(handed_back(&leases), 1);
        let refused = reply(Err(busy()), taken);
        leases.on_grant_reply(&model, &[PART], &refused, None, 420 * MS);
        assert!(leases.parked().is_empty(), "{:?}", leases.parked());
        assert_eq!(handed_back(&leases), 1);
    }

    #[test]
    fn a_refusal_taken_in_before_the_hand_back_parks_until_it() {
        let Race {
            model,
            leases,
            taken,
            handed_back: back,
        } = race();
        let refused = reply(Err(busy()), taken);
        leases.on_grant_reply(&model, &[PART], &refused, None, 410 * MS);
        let parked: Vec<String> = leases.parked().iter().map(|p| p.by.to_string()).collect();
        assert_eq!(parked, ["operator"]);
        leases.apply(&model, &back, None, 420 * MS);
        assert!(leases.parked().is_empty(), "{:?}", leases.parked());
        assert_eq!(handed_back(&leases), 1);
    }
}
