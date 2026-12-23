use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use crate::spec::Binding;
use crate::wire::{
    AuthoritySnapshot, ChannelId, ClockMode, CtlReply, Lease, LeaseToken, Mode, ParticipantId,
};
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
use super::parking::{Over, Parked, Taken};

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
    /// Whom this run took parts from, and whether it handed them back.
    handed_back: Mutex<BTreeMap<ParticipantId, bool>>,
    over: Mutex<Over>,
    /// One lease was lost and they are not all held again yet: the others are given back, and
    /// they come back all together or not at all.
    pub(super) apart: AtomicBool,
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
            handed_back: Mutex::default(),
            over: Mutex::default(),
            apart: AtomicBool::new(false),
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

    pub(super) fn handed_back(&self) -> MutexGuard<'_, BTreeMap<ParticipantId, bool>> {
        self.handed_back
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(super) fn over(&self) -> MutexGuard<'_, Over> {
        self.over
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
            // With the group locked: a part is parked or held, never both. A lease that ran out
            // before this answer came counts as granted, and is asked for again. One a higher
            // class took meanwhile does not.
            let granted = reply.leases.iter().filter(|l| {
                reply.result.is_ok() && &l.holder == me && group.preempted_by(l.channel).is_none()
            });
            for lease in granted {
                let part = reply.state.part_name(lease.channel);
                self.parked().retain(|p| p.part != part);
            }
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
        let by = self.group().preempted_by(channel).cloned();
        if let Some(by) = by {
            self.taken().remove(&channel);
            self.over().since_ns.get_or_insert(now);
            if !self.auto_resume.load(Ordering::Relaxed) {
                self.park(snapshot, channel, &by);
            }
        }
        #[cfg(test)]
        tests::before_lost_takes_senders();
        // The held lease is read under the senders' lock: a rebind or grant sets the group
        // before it adds the next lease's sender, so a sender added meanwhile is seen as held.
        let mut publishers = self.publishers();
        let held = self.group().lease(channel, now).map(|l| l.token);
        if held.is_none() {
            self.apart.store(true, Ordering::Relaxed);
        }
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
        if !self.parked().is_empty() {
            return Vec::new();
        }
        self.group().unheld(participant.clock().now_ns())
    }

    fn clocks_mapped(&self, participant: &Participant) -> bool {
        let channels = self.group().channels();
        participant.authority_view().with(|view| {
            view.is_some_and(|view| unmapped_clocks(view, participant.id(), &channels).is_empty())
        })
    }

    /// Asks for the leases that are wanted and not held.
    async fn grant(&self, participant: &Participant) -> Result<(), SessionError> {
        let _request = self.request.lock().await;
        if !self.want.load(Ordering::Relaxed) {
            return Ok(());
        }
        let ttl_ns = self
            .ttl
            .map(|ttl| u64::try_from(ttl.as_nanos()).unwrap_or(u64::MAX));
        let unheld = self.wanted(participant);
        // A request is all or none, so after a loss every robot's parts go in one.
        let together = self.apart();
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
                match robots
                    .iter_mut()
                    .find(|(r, _)| together || *r == part.owner)
                {
                    Some((_, channels)) => channels.push(*channel),
                    None => robots.push((part.owner.clone(), vec![*channel])),
                }
            }
        });
        let asked: usize = robots.iter().map(|(_, channels)| channels.len()).sum();
        if together && asked < unheld.len() {
            return Ok(());
        }
        let mut granted = false;
        let mut refused = None;
        for (_, channels) in robots {
            let command = self.group().request_some(
                &channels,
                participant.binding_fingerprint(),
                ttl_ns,
                participant.clock().now_ns(),
            );
            #[cfg(test)]
            tests::held_back(tests::Point::Lease, participant.id(), &channels).await;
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
                    granted = true;
                }
                Err(err) => refused = Some(SessionError::Rejected(err.clone())),
            }
        }
        if !granted && let Some(err) = refused {
            return Err(err);
        }
        self.stand_down(participant).await
    }

    pub(super) fn sending(&self, now_ns: i64) -> Vec<(ChannelId, LeaseToken)> {
        let publishers = self.publishers();
        let held = self.group().held(now_ns);
        held.iter()
            .map(|lease| (lease.channel, lease.token))
            .filter(|(channel, token)| publishers.get(channel).is_some_and(|p| p.token() == *token))
            .collect()
    }

    async fn open_senders(&self, participant: &Participant) -> Result<(), SessionError> {
        let _request = self.request.lock().await;
        if self.apart() {
            return Ok(());
        }
        let now = participant.clock().now_ns();
        let sending = self.sending(now);
        let mut unopened = self.group().held(now);
        unopened.retain(|lease| !sending.contains(&(lease.channel, lease.token)));
        for lease in &unopened {
            #[cfg(test)]
            tests::held_back(tests::Point::Sender, participant.id(), &[lease.channel]).await;
            let publisher = participant.chunk_publisher(lease).await?;
            let part = participant
                .authority()
                .map_or_else(|| lease.channel.to_string(), |v| v.part_name(lease.channel));
            info!(participant = %participant.id(), %part, token = %lease.token, "lease granted");
            self.publishers().insert(lease.channel, publisher);
        }
        Ok(())
    }

    pub(super) async fn release(&self, participant: &Participant) -> Result<(), SessionError> {
        let _request = self.request.lock().await;
        self.give_back(participant).await
    }

    fn apart(&self) -> bool {
        self.apart.load(Ordering::Relaxed)
    }

    /// Once one lease was lost, gives back whatever is still held, until they are all held
    /// again. The request lock is held.
    async fn stand_down(&self, participant: &Participant) -> Result<(), SessionError> {
        if !self.apart() {
            return Ok(());
        }
        let now = participant.clock().now_ns();
        if self.group().holds_all(now) {
            self.apart.store(false, Ordering::Relaxed);
            self.over().end(now);
            return Ok(());
        }
        if self.group().held(now).is_empty() {
            return Ok(());
        }
        self.give_back(participant).await
    }

    /// [`Self::release`], the request lock held.
    async fn give_back(&self, participant: &Participant) -> Result<(), SessionError> {
        let commands = self.group().release();
        self.publishers().clear();
        self.taken().clear();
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

pub(super) async fn keep_leases(
    participant: Arc<Participant>,
    leases: Arc<Leases>,
    retry: Duration,
    cancel: CancellationToken,
) {
    let mut view = participant.watch();
    loop {
        leases.sync(&participant);
        if leases.apart() {
            let _request = leases.request.lock().await;
            if let Err(err) = leases.stand_down(&participant).await {
                debug!(participant = %participant.id(), %err, "giving the other parts back failed");
            }
        }
        let wanted = leases.want.load(Ordering::Relaxed);
        let mode = participant.authority().map(|v| v.mode);
        if wanted
            && !leases.wanted(&participant).is_empty()
            && matches!(mode, Some(Mode::Armed | Mode::Active))
            && leases.clocks_mapped(&participant)
            && let Err(err) = leases.grant(&participant).await
        {
            debug!(participant = %participant.id(), %err, "lease request refused");
            tokio::select! {
                () = cancel.cancelled() => return,
                () = tokio::time::sleep(REQUEST_GAP) => {}
            }
        }
        if let Err(err) = leases.open_senders(&participant).await {
            debug!(participant = %participant.id(), %err, "opening a chunk sender failed");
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

    /// Gives the leases back and stops the keeper from re-requesting them.
    pub async fn release(&self) -> Result<(), SessionError> {
        self.leases.want.store(false, Ordering::Relaxed);
        self.leases.release(&self.participant).await
    }

    /// Lets the keeper request the leases (once warm) and keep them, unless the run was stopped.
    pub fn want_leases(&self) {
        if !self.stop.load(Ordering::Relaxed) && !self.leases.want.swap(true, Ordering::Relaxed) {
            self.leases.wake.notify_one();
        }
    }
}

#[cfg(test)]
mod tests;
