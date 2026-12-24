//! An edge never waits on the network: it acts on its last-known lease until that runs out by its
//! own clock. Only a tick stops a motor: nothing here does while the control loop is blocked.

#[allow(unused_imports)]
use crate::prelude::*;

use alloc::sync::Arc;
use core::time::Duration;

use crate::wire::{
    ActionChunk, Applied, AuthorityView, ChannelId, ChunkTiming, ClockMode, ClockRefusal, EdgeMode,
    Epoch, FenceError, LeaseToken, Mode, PartSpec, ParticipantId, ReasonCode,
};
use bytes::Bytes;

use crate::edge::GroupError;
use crate::edge::command::CommandCheck;
use crate::edge::fallback::{
    Decision, Fallback, LeaseView, MemberLadder, ModeStats, SafeCause, TickView,
};
use crate::edge::queue::{
    ActionQueue, ChunkMeta, Delivery, QueueStats, QueuedAction, Splice, SpliceOutcome,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EdgeConfig {
    /// Off only where every participant shares one clock: without a mapping a late snapshot can
    /// make a lease last longer.
    pub require_clock_mapping: bool,
}

impl Default for EdgeConfig {
    fn default() -> Self {
        Self {
            require_clock_mapping: true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Rejection {
    Malformed,
    WrongChannel,
    Estop,
    StaleEpoch,
    NoLease,
    StaleToken,
    WrongSource,
    WrongBinding,
    LeaseExpired,
    StaleSeq,
    /// Past its `valid_until`.
    Expired,
    /// Past `max_action_age`, its transit counted, or from before the machine woke.
    TooOld,
    Empty,
    InvalidValue,
    NoClockMapping,
    ClockUncertain,
    /// Not sealed by the lease's holder.
    Unauthenticated,
}

impl Rejection {
    /// In declaration order, which [`Self::index`] is the place in.
    pub const ALL: [Self; 17] = [
        Self::Malformed,
        Self::WrongChannel,
        Self::Estop,
        Self::StaleEpoch,
        Self::NoLease,
        Self::StaleToken,
        Self::WrongSource,
        Self::WrongBinding,
        Self::LeaseExpired,
        Self::StaleSeq,
        Self::Expired,
        Self::TooOld,
        Self::Empty,
        Self::InvalidValue,
        Self::NoClockMapping,
        Self::ClockUncertain,
        Self::Unauthenticated,
    ];

    pub fn index(self) -> usize {
        self as usize
    }
}

impl From<FenceError> for Rejection {
    fn from(err: FenceError) -> Self {
        match err {
            FenceError::StaleEpoch { .. } => Self::StaleEpoch,
            FenceError::NoLease { .. } => Self::NoLease,
            FenceError::StaleToken { .. } => Self::StaleToken,
            FenceError::Expired { .. } => Self::LeaseExpired,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EdgeStats {
    pub accepted: u64,
    pub rejected: Vec<(Rejection, u64)>,
    pub queue: QueueStats,
    pub modes: Vec<(EdgeMode, ModeStats)>,
    pub safe_reports: u64,
    pub clamped: u64,
    pub handovers: u64,
    pub clock_refused: Option<ClockRefusal>,
    pub timing: Vec<ChunkTiming>,
}

impl EdgeStats {
    pub fn timing(&self, channel: ChannelId) -> Option<&ChunkTiming> {
        self.timing.iter().find(|t| t.channel == channel)
    }

    pub fn rejected(&self, reason: Rejection) -> u64 {
        self.rejected
            .iter()
            .find(|(r, _)| *r == reason)
            .map_or(0, |(_, n)| *n)
    }

    pub fn rejected_total(&self) -> u64 {
        self.rejected.iter().map(|(_, n)| n).sum()
    }

    pub fn mode(&self, mode: EdgeMode) -> ModeStats {
        self.modes
            .iter()
            .find(|(m, _)| *m == mode)
            .map_or_else(ModeStats::default, |(_, s)| *s)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppliedSample {
    pub stream: ChannelId,
    pub part: ChannelId,
    pub applied: Applied,
    pub value: Bytes,
}

/// The robot switches its control mode, neutralises `from`, then calls
/// [`EdgeCore::handover_done`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupHandover {
    pub group: String,
    pub from: ChannelId,
    pub to: ChannelId,
}

#[derive(Clone, Debug)]
pub struct EdgeTick {
    pub mode: EdgeMode,
    pub channel: Option<ChannelId>,
    pub action: Option<QueuedAction>,
    pub safe_behavior: Option<Arc<str>>,
    /// The edge went safe on its own account: the host must be told.
    pub report: Option<(Epoch, SafeCause)>,
    pub handover: Option<GroupHandover>,
    pub applied: Vec<AppliedSample>,
}

fn duration_i64(d: Duration) -> i64 {
    i64::try_from(d.as_nanos()).unwrap_or(i64::MAX)
}

#[derive(Clone, Copy, Debug)]
struct ClockView {
    offset_ns: i64,
    error_ns: i64,
    mapped: bool,
    ticked: bool,
}

#[derive(Debug)]
struct Member {
    /// Whether its own safe function has worked since its last command and since an e-stop
    /// began. `None` while no control loop says so.
    made_safe: Option<bool>,
    rest: Rest,
    part: PartSpec,
    applied: ChannelId,
    check: CommandCheck,
    period_ns: i64,
    max_action_age_ns: i64,
    last: Option<(Epoch, LeaseToken, u64)>,
    timing: ChunkTiming,
    last_at: Option<i64>,
}

impl Member {
    fn moves(&mut self) {
        self.rest = Rest::Moving;
        self.asked();
    }

    /// Its safe function has to work, again.
    fn asked(&mut self) {
        self.made_safe = self.made_safe.map(|_| false);
    }

    /// The loop was told to make it safe. One that says when it has is waited for.
    fn told(&mut self) {
        if self.made_safe.is_none() && self.rest != Rest::Safe {
            self.rest = Rest::Told;
        }
    }

    fn came_back(&mut self) {
        if self.made_safe.is_none() && self.rest == Rest::Told {
            self.rest = Rest::Safe;
        }
    }

    fn took(&mut self, id: (Epoch, LeaseToken, u64), receive_ns: i64, late_ns: i64) {
        let timing = &mut self.timing;
        timing.accepted += 1;
        timing.late(late_ns);
        if let Some((epoch, token, seq)) = self.last
            && (epoch, token) == (id.0, id.1)
        {
            let skipped = id.2.saturating_sub(seq).saturating_sub(1);
            timing.lost = timing
                .lost
                .saturating_add(u32::try_from(skipped).unwrap_or(u32::MAX));
            if let Some(at) = self.last_at {
                timing.gap(receive_ns.saturating_sub(at));
            }
        }
        self.last = Some(id);
        self.last_at = Some(receive_ns);
    }
}

/// Whether a part may still move on a command of this process.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Rest {
    /// It took none.
    #[default]
    Untouched,
    /// Its last command stands, or its safe function failed.
    Moving,
    /// Its loop was told to make it safe, and has not come back.
    Told,
    /// It was made safe after the last one, or its loop came back from doing so.
    Safe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Under {
    epoch: Epoch,
    lease: Option<LeaseToken>,
    /// A loop that catches up may hold under a lease that has lapsed.
    lapsed: bool,
}

impl Under {
    fn of(epoch: Epoch, lease: Option<LeaseView>, now_ns: i64) -> Self {
        Self {
            epoch,
            lease: lease.map(|l| l.token),
            lapsed: lease.is_some_and(|l| l.expires_ns.is_none_or(|expires| now_ns > expires)),
        }
    }
}

#[derive(Debug)]
pub struct EdgeCore {
    me: ParticipantId,
    group: Option<String>,
    members: Vec<Member>,
    queues: Vec<ActionQueue>,
    config: EdgeConfig,
    max_clock_error_ns: u64,
    clock_refused: Option<ClockRefusal>,
    safe_behavior: Arc<str>,
    fallback: Fallback,
    accepted: u64,
    rejected: [u64; Rejection::ALL.len()],
    safe_reports: u64,
    /// What the last tick's command was given under.
    given_under: Option<Under>,
    unjudged: Option<Unjudged>,
    clamped: u64,
    handovers: u64,
}

/// A dry queue or a lapsed lease is reported only once the host renews that lease: it may be
/// losing the holder itself.
#[derive(Clone, Copy, Debug)]
struct Unjudged {
    epoch: Epoch,
    cause: SafeCause,
    token: LeaseToken,
    renewed_by_ns: i64,
}

impl EdgeCore {
    pub fn new(
        parts: Vec<PartSpec>,
        me: ParticipantId,
        config: EdgeConfig,
    ) -> Result<Self, GroupError> {
        let first = parts.first().ok_or(GroupError::NoParts)?;
        let group = first.command.as_ref().and_then(|c| c.group.clone());
        let first_command = first
            .command
            .clone()
            .ok_or(GroupError::NotCommandable(first.channel))?;
        let mut members = Vec::with_capacity(parts.len());
        let mut ladders = Vec::with_capacity(parts.len());
        let mut queues = Vec::with_capacity(parts.len());
        let mut max_clock_error = first_command.max_clock_error;
        for part in parts {
            let command = part
                .command
                .clone()
                .ok_or(GroupError::NotCommandable(part.channel))?;
            if part.owner != me {
                return Err(GroupError::NotOwner {
                    channel: part.channel,
                    me,
                });
            }
            let same_group = command.group == group && (group.is_some() || members.is_empty());
            if !same_group
                || command.safe_behavior != first_command.safe_behavior
                || command.hold_max != first_command.hold_max
            {
                return Err(GroupError::NotOneGroup(part.channel));
            }
            max_clock_error = max_clock_error.min(command.max_clock_error);
            let check =
                CommandCheck::new(&command).ok_or(GroupError::NotCommandable(part.channel))?;
            let delivery = if command.is_delta() {
                Delivery::Once
            } else {
                Delivery::EveryTick
            };
            ladders.push(MemberLadder {
                hold_last: command.hold_last,
                delivery,
                latch: command.latch,
            });
            queues.push(ActionQueue::new(delivery));
            members.push(Member {
                made_safe: None,
                rest: Rest::default(),
                applied: part
                    .applied_channel
                    .ok_or(GroupError::NotCommandable(part.channel))?,
                check,
                period_ns: duration_i64(part.control_period()).max(1),
                max_action_age_ns: duration_i64(command.max_action_age),
                last: None,
                timing: ChunkTiming {
                    channel: part.channel,
                    ..ChunkTiming::default()
                },
                last_at: None,
                part,
            });
        }
        Ok(Self {
            me,
            group,
            members,
            queues,
            config,
            max_clock_error_ns: u64::try_from(max_clock_error.as_nanos()).unwrap_or(u64::MAX),
            clock_refused: None,
            safe_behavior: Arc::from(first_command.safe_behavior.as_str()),
            fallback: Fallback::new(duration_i64(first_command.hold_max), ladders),
            accepted: 0,
            rejected: [0; Rejection::ALL.len()],
            safe_reports: 0,
            given_under: None,
            unjudged: None,
            clamped: 0,
            handovers: 0,
        })
    }

    pub fn parts(&self) -> impl Iterator<Item = &PartSpec> {
        self.members.iter().map(|m| &m.part)
    }

    pub fn group(&self) -> Option<&str> {
        self.group.as_deref()
    }

    pub fn queue_depth(&self) -> usize {
        self.queues.iter().map(ActionQueue::len).sum()
    }

    pub fn count_rejection(&mut self, reason: Rejection) {
        self.rejected[reason.index()] += 1;
    }

    /// A chunk that did not open or decode reached the edge all the same.
    pub fn count_unread(&mut self, channel: ChannelId, reason: Rejection) {
        self.count_rejection(reason);
        if let Some(member) = self.members.iter_mut().find(|m| m.part.channel == channel) {
            member.timing.received += 1;
        }
    }

    /// Without building [`Self::stats`]: a board reports these on every heartbeat.
    pub fn timing(&self) -> impl Iterator<Item = &ChunkTiming> {
        self.members.iter().map(|m| &m.timing)
    }

    pub fn rejected(&self, reason: Rejection) -> u64 {
        self.rejected[reason.index()]
    }

    pub fn clock_refused(&self) -> Option<&ClockRefusal> {
        self.clock_refused.as_ref()
    }

    /// A control loop begins (`true`) that says of each part whether its safe function worked
    /// ([`Self::made_safe`]), or ends.
    pub fn reports_safe(&mut self, reports: bool) {
        for member in &mut self.members {
            member.made_safe = reports.then_some(false);
        }
    }

    /// `part`'s own safe function has returned: it `worked`, or the part may still move. In an
    /// e-stop that is an applied sample of its own, since the loop may not tick again.
    pub fn made_safe(&mut self, part: ChannelId, worked: bool) -> Option<AppliedSample> {
        let member = self.members.iter_mut().find(|m| m.part.channel == part)?;
        member.rest = if worked { Rest::Safe } else { Rest::Moving };
        member.made_safe = member.made_safe.map(|_| worked);
        (member.made_safe == Some(true) && self.fallback.mode() == EdgeMode::Estop).then(|| {
            AppliedSample {
                stream: member.applied,
                part,
                applied: Applied {
                    made_safe: member.made_safe,
                    ..Applied::absent(EdgeMode::Estop)
                },
                value: Bytes::new(),
            }
        })
    }

    /// The mode of the last tick.
    pub fn mode(&self) -> EdgeMode {
        self.fallback.mode()
    }

    /// Whether each part may still move.
    pub fn rests(&self) -> impl Iterator<Item = (ChannelId, Rest)> {
        self.members.iter().map(|m| (m.part.channel, m.rest))
    }

    /// This edge replaces `before` on the same motors: it knows what that one knew of each part,
    /// which `part_of` maps to its own.
    pub fn carry(&mut self, before: &Self, part_of: impl Fn(ChannelId) -> Option<ChannelId>) {
        for was in &before.members {
            let part = part_of(was.part.channel);
            if let Some(member) = self
                .members
                .iter_mut()
                .find(|m| Some(m.part.channel) == part)
            {
                member.rest = was.rest;
                member.made_safe = was.made_safe.map(|_| false);
            }
        }
    }

    pub fn handover_done(&mut self) {
        if let Some(from) = self.fallback.handover_done() {
            self.members[from].told();
            self.members[from].came_back();
        }
    }

    /// What the edge that replaces this one is told ([`Self::owe_safe`]).
    pub fn driven(&self) -> Option<ChannelId> {
        self.fallback.driven().map(|i| self.members[i].part.channel)
    }

    /// The code of a local e-stop this edge is behind: latched, or cleared with the session not
    /// disarmed and armed since.
    pub fn stopped(&self) -> Option<ReasonCode> {
        self.fallback.stopped()
    }

    /// Puts it behind an e-stop latched and cleared before it existed: it idles until the
    /// session is disarmed and armed.
    pub fn stop(&mut self, code: ReasonCode) {
        let latch = self.fallback.latch();
        self.fallback.set_latch(Some(code));
        self.fallback.set_latch(latch);
    }

    /// It replaces an edge that last drove `part`: its next tick is the safe behaviour, whatever
    /// chunk waits.
    pub fn owe_safe(&mut self, part: ChannelId) {
        if let Some(member) = self.members.iter().position(|m| m.part.channel == part) {
            self.fallback.owe_safe(member);
        }
    }

    /// The machine was suspended, which its clock did not count: nobody knows what stands in front
    /// of the robot now. The next tick is the safe behaviour, and the host is told, so that
    /// someone has to re-arm the robot.
    pub fn woke(&mut self) {
        self.fallback.wake();
    }

    /// The last tick's command never went to a motor.
    pub fn take_back(&mut self) {
        self.fallback.take_back();
    }

    /// Whether the last tick's command may still go to a motor: nothing has stopped since, and the
    /// lease it was given under stands.
    pub fn counts<V: AuthorityView + ?Sized>(
        &self,
        now_ns: i64,
        view: Option<&V>,
        observed_local_ns: i64,
    ) -> bool {
        let Some(view) = view else { return false };
        let lease = self.lease_view(view, observed_local_ns);
        let stops = self.fallback.stops() || matches!(view.mode(), Mode::Safe | Mode::Estop);
        !stops && self.given_under == Some(Under::of(view.epoch(), lease, now_ns))
    }

    pub fn owes_safe(&self) -> bool {
        self.fallback.owes_safe()
    }

    /// What a control loop has to make safe: the part whose last command still stands, no safe
    /// behaviour having followed it, and in an e-stop every part whose safe function has not
    /// worked since it began.
    pub fn standing(&self) -> impl Iterator<Item = ChannelId> {
        let driven = self.fallback.standing();
        let stopped = self.fallback.mode() == EdgeMode::Estop;
        self.members
            .iter()
            .enumerate()
            .filter(move |(i, m)| driven == Some(*i) || (stopped && m.made_safe == Some(false)))
            .map(|(_, m)| m.part.channel)
    }

    /// Replaced or closing: it dispatches nothing more, and its next tick is the safe behaviour if
    /// it ever drove a part.
    pub fn retire(&mut self) -> Option<ChannelId> {
        self.fallback.retire();
        self.driven()
    }

    pub fn safe_behavior(&self) -> &Arc<str> {
        &self.safe_behavior
    }

    /// The code of the robot process's local e-stop, while it is latched.
    pub fn local_estop(&self) -> Option<ReasonCode> {
        self.fallback.latch()
    }

    /// It stops the group with or without a host.
    pub fn set_local_estop(&mut self, latch: Option<ReasonCode>) {
        self.fallback.set_latch(latch);
    }

    fn clock<V: AuthorityView + ?Sized>(&self, view: &V, who: &ParticipantId) -> ClockView {
        // On a ticked clock every time is session time, and the host alone times leases.
        if view.clock_mode() != ClockMode::Wall {
            return ClockView {
                offset_ns: 0,
                error_ns: 0,
                mapped: true,
                ticked: true,
            };
        }
        match view.clock(who) {
            Some(mapping) => ClockView {
                offset_ns: mapping.offset_ns,
                error_ns: i64::try_from(mapping.error_ns).unwrap_or(i64::MAX),
                mapped: true,
                ticked: false,
            },
            None => ClockView {
                offset_ns: 0,
                error_ns: 0,
                mapped: false,
                ticked: false,
            },
        }
    }

    fn lease_view<V: AuthorityView + ?Sized>(
        &self,
        view: &V,
        observed_local_ns: i64,
    ) -> Option<LeaseView> {
        let (member, lease) = self
            .members
            .iter()
            .enumerate()
            .filter_map(|(i, m)| view.lease(m.part.channel).map(|l| (i, l)))
            .max_by_key(|(_, l)| l.token)?;
        let clock = self.clock(view, &self.me);
        // A clock's error only ever shortens a lease.
        let expires_ns = if clock.ticked {
            Some(i64::MAX)
        } else if clock.mapped {
            Some(
                lease
                    .expires_ns
                    .saturating_sub(clock.offset_ns)
                    .saturating_sub(clock.error_ns),
            )
        } else if self.config.require_clock_mapping {
            None
        } else {
            Some(observed_local_ns.saturating_add(lease.expires_ns.saturating_sub(view.host_ns())))
        };
        Some(LeaseView {
            member,
            token: lease.token,
            expires_ns,
        })
    }

    pub fn accept<V: AuthorityView + ?Sized>(
        &mut self,
        chunk: ActionChunk,
        receive_ns: i64,
        view: Option<&V>,
        observed_local_ns: i64,
    ) -> Result<SpliceOutcome, Rejection> {
        if let Some(member) = self
            .members
            .iter_mut()
            .find(|m| m.part.channel == chunk.channel)
        {
            member.timing.received += 1;
        }
        let result = self.validate_and_splice(chunk, receive_ns, view, observed_local_ns);
        match result {
            Ok(outcome) if outcome.no_memory > 0 => {}
            Ok(_) => self.accepted += 1,
            Err(reason) => self.rejected[reason.index()] += 1,
        }
        result
    }

    fn validate_and_splice<V: AuthorityView + ?Sized>(
        &mut self,
        chunk: ActionChunk,
        receive_ns: i64,
        view: Option<&V>,
        observed_local_ns: i64,
    ) -> Result<SpliceOutcome, Rejection> {
        let index = self
            .members
            .iter()
            .position(|m| m.part.channel == chunk.channel)
            .ok_or(Rejection::WrongChannel)?;
        if self.fallback.latch().is_some() {
            return Err(Rejection::Estop);
        }
        let view = view.ok_or(Rejection::NoLease)?;
        if view.mode() == Mode::Estop {
            return Err(Rejection::Estop);
        }
        let lease = view.check_fence(chunk.channel, chunk.lease_token, chunk.epoch)?;
        if lease.holder != chunk.source {
            return Err(Rejection::WrongSource);
        }
        if lease.binding != chunk.binding {
            return Err(Rejection::WrongBinding);
        }
        let edge = self.clock(view, &self.me);
        let source = self.clock(view, &chunk.source);
        if !edge.ticked {
            if self.config.require_clock_mapping && !(edge.mapped && source.mapped) {
                return Err(Rejection::NoClockMapping);
            }
            self.clock_refused = ClockRefusal::judge(
                chunk.channel,
                self.max_clock_error_ns,
                [
                    (&self.me, edge.error_ns.unsigned_abs()),
                    (&chunk.source, source.error_ns.unsigned_abs()),
                ],
            );
            if self.clock_refused.is_some() {
                return Err(Rejection::ClockUncertain);
            }
        }
        let expires = self
            .lease_view(view, observed_local_ns)
            .filter(|l| l.member == index)
            .and_then(|l| l.expires_ns)
            .ok_or(Rejection::NoLease)?;
        if receive_ns > expires {
            return Err(Rejection::LeaseExpired);
        }
        let member = &self.members[index];
        if !edge.ticked {
            let (edge_offset, source_offset) = if edge.mapped && source.mapped {
                (edge.offset_ns, source.offset_ns)
            } else {
                (0, 0)
            };
            // The error of both clocks counts as age.
            let age = receive_ns
                .saturating_add(edge_offset)
                .saturating_sub(chunk.publish_ns.saturating_add(source_offset))
                .saturating_add(edge.error_ns)
                .saturating_add(source.error_ns);
            if age > member.max_action_age_ns {
                return Err(Rejection::TooOld);
            }
        }
        if chunk.count == 0 {
            return Err(Rejection::Empty);
        }
        let count = chunk.count as usize;
        if Some(chunk.actions.len()) != count.checked_mul(member.check.stride()) {
            return Err(Rejection::Malformed);
        }
        let checked = member
            .check
            .check(&chunk.actions, count)
            .map_err(|_| Rejection::InvalidValue)?;
        // The error of both clocks shortens a chunk's life, never lengthens it.
        let valid_until_ns = chunk
            .valid_until_ns
            .saturating_sub(edge.offset_ns)
            .min(receive_ns.saturating_add(member.max_action_age_ns))
            .saturating_sub(edge.error_ns)
            .saturating_sub(source.error_ns);
        if valid_until_ns <= receive_ns {
            return Err(Rejection::Expired);
        }
        let dt_ns = match i64::try_from(chunk.dt_ns) {
            Ok(0) => view
                .grid(chunk.channel)
                .map_or(member.period_ns, |dt| duration_i64(dt).max(1)),
            Ok(dt) => dt,
            Err(_) => return Err(Rejection::Malformed),
        };
        if let Some((epoch, token, seq)) = member.last
            && epoch == chunk.epoch
            && token == chunk.lease_token
            && chunk.seq <= seq
        {
            return Err(Rejection::StaleSeq);
        }
        let stride = member.check.stride();
        let mut actions = Vec::new();
        if actions.try_reserve_exact(count).is_err() {
            return Ok(SpliceOutcome {
                no_memory: count as u64,
                ..SpliceOutcome::default()
            });
        }
        actions.extend((0..count).map(|i| checked.actions.slice(i * stride..(i + 1) * stride)));
        let t0_ns = chunk.t0_ns.saturating_sub(edge.offset_ns);
        let member = &mut self.members[index];
        member.took(
            (chunk.epoch, chunk.lease_token, chunk.seq),
            receive_ns,
            receive_ns.saturating_sub(t0_ns),
        );
        self.clamped += u64::from(checked.clamped);
        let meta = Arc::new(ChunkMeta {
            source: chunk.source,
            epoch: chunk.epoch,
            lease_token: chunk.lease_token,
            seq: chunk.seq,
            based_on: chunk.based_on,
            receive_ns,
            valid_until_ns,
        });
        Ok(self.queues[index].splice(
            Splice {
                chunk: meta,
                t0_ns,
                dt_ns,
                replace_from_ns: chunk.replace_from_ns.saturating_sub(edge.offset_ns),
                actions,
            },
            receive_ns,
        ))
    }

    pub fn set_listening(&mut self, listening: bool) {
        self.fallback.set_listening(listening);
    }

    pub fn hold_max_ns(&self) -> i64 {
        self.fallback.hold_max_ns()
    }

    pub fn tick<V: AuthorityView + ?Sized>(
        &mut self,
        now_ns: i64,
        view: Option<&V>,
        observed_local_ns: i64,
    ) -> EdgeTick {
        let tick_view = view.map(|v| TickView {
            epoch: v.epoch(),
            mode: v.mode(),
            lease: self.lease_view(v, observed_local_ns),
            reason: v.mode_reason(),
        });
        for member in &mut self.members {
            member.came_back();
        }
        let stopped = self.fallback.mode() == EdgeMode::Estop;
        let decision = self.fallback.tick(now_ns, tick_view, &mut self.queues);
        self.given_under = tick_view
            .filter(|_| decision.action.is_some())
            .map(|v| Under::of(v.epoch, v.lease, now_ns));
        for (i, member) in self.members.iter_mut().enumerate() {
            if decision.mode == EdgeMode::Estop && !stopped {
                member.asked();
            }
            if decision.member.is_none_or(|m| m == i) {
                if decision.action.is_some() {
                    member.moves();
                } else if decision.run_safe {
                    member.told();
                }
            }
        }
        let report = self.judge_fall(now_ns, &decision, tick_view, view);
        if report.is_some() {
            self.safe_reports += 1;
        }
        let channel = decision.member.map(|i| self.members[i].part.channel);
        let handover = decision.handover.map(|h| {
            self.handovers += 1;
            GroupHandover {
                group: self.group.clone().unwrap_or_default(),
                from: self.members[h.from].part.channel,
                to: self.members[h.to].part.channel,
            }
        });
        let group_wide =
            matches!(decision.mode, EdgeMode::Safe | EdgeMode::Estop) || decision.member.is_none();
        let applied = self
            .members
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let mine = decision.member == Some(i);
                let (mode, reason) = if mine || group_wide {
                    (decision.mode, decision.reason)
                } else {
                    (EdgeMode::Idle, ReasonCode::Unspecified)
                };
                match decision.action.as_ref().filter(|_| mine) {
                    Some(action) => AppliedSample {
                        stream: m.applied,
                        part: m.part.channel,
                        applied: Applied {
                            mode,
                            present: true,
                            lease_token: action.chunk.lease_token,
                            chunk_seq: action.chunk.seq,
                            action_index: action.index,
                            reason,
                            made_safe: m.made_safe,
                        },
                        value: action.value.clone(),
                    },
                    None => AppliedSample {
                        stream: m.applied,
                        part: m.part.channel,
                        applied: Applied {
                            reason,
                            made_safe: m.made_safe,
                            ..Applied::absent(mode)
                        },
                        value: Bytes::new(),
                    },
                }
            })
            .collect();
        EdgeTick {
            mode: decision.mode,
            channel,
            safe_behavior: decision.run_safe.then(|| self.safe_behavior.clone()),
            action: decision.action,
            report,
            handover,
            applied,
        }
    }

    fn judge_fall<V: AuthorityView + ?Sized>(
        &mut self,
        now_ns: i64,
        decision: &Decision,
        tick_view: Option<TickView>,
        view: Option<&V>,
    ) -> Option<(Epoch, SafeCause)> {
        let tick_view = tick_view?;
        if let Some(cause) = decision.went_safe.filter(|c| c.needs_report()) {
            let lease = tick_view
                .lease
                .filter(|_| matches!(cause, SafeCause::QueueDry | SafeCause::LeaseLapsed));
            let Some(lease) = lease else {
                return Some((tick_view.epoch, cause));
            };
            let ttl = decision
                .member
                .and_then(|i| view?.lease(self.members[i].part.channel))
                .map_or(0, |l| l.ttl_ns);
            self.unjudged = Some(Unjudged {
                epoch: tick_view.epoch,
                cause,
                token: lease.token,
                renewed_by_ns: now_ns.saturating_add_unsigned(ttl),
            });
        }
        let fall = self.unjudged?;
        let Some(lease) = tick_view.lease.filter(|l| l.token == fall.token) else {
            self.unjudged = None;
            return None;
        };
        if lease.expires_ns.is_some_and(|e| e < fall.renewed_by_ns) {
            return None;
        }
        self.unjudged = None;
        Some((fall.epoch, fall.cause))
    }

    pub fn stats(&self) -> EdgeStats {
        let mut queue = QueueStats::default();
        for q in &self.queues {
            let s = q.stats();
            queue.queued += s.queued;
            queue.dropped_past += s.dropped_past;
            queue.dropped_void += s.dropped_void;
            queue.replaced += s.replaced;
            queue.kept_committed += s.kept_committed;
            queue.fenced += s.fenced;
            queue.skipped += s.skipped;
            queue.expired += s.expired;
            queue.purged += s.purged;
        }
        EdgeStats {
            accepted: self.accepted,
            rejected: Rejection::ALL
                .iter()
                .map(|r| (*r, self.rejected[r.index()]))
                .filter(|(_, n)| *n > 0)
                .collect(),
            queue,
            modes: self.fallback.stats(),
            safe_reports: self.safe_reports,
            clamped: self.clamped,
            handovers: self.handovers,
            clock_refused: self.clock_refused.clone(),
            timing: self.members.iter().map(|m| m.timing).collect(),
        }
    }
}

#[cfg(test)]
mod tests;
