//! Run once per control tick, on the edge's own clock. A motor keeps the last command it was given,
//! so after an action it never answers nothing. A stalled process can't bound itself: that takes a
//! watchdog outside it.

#[allow(unused_imports)]
use crate::prelude::*;

use core::fmt;

use crate::wire::{EdgeMode, Epoch, LeaseToken, Mode, ReasonCode};

use crate::edge::queue::{ActionQueue, Delivery, QueuedAction};

fn mode_index(mode: EdgeMode) -> usize {
    match mode {
        EdgeMode::Idle => 0,
        EdgeMode::Driving => 1,
        EdgeMode::Hold => 2,
        EdgeMode::Safe => 3,
        EdgeMode::Estop => 4,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SafeCause {
    QueueDry,
    /// By the edge's clock, or it can no longer be timed.
    LeaseLapsed,
    HandoverTimeout,
    HostSafe,
    /// Unlatched: the next lease on the group resumes it.
    Released,
    /// The robot's computer was suspended, and is awake.
    Suspended,
}

impl SafeCause {
    /// What the host has not seen yet.
    pub fn needs_report(self) -> bool {
        matches!(
            self,
            Self::QueueDry | Self::LeaseLapsed | Self::HandoverTimeout | Self::Suspended
        )
    }

    pub fn code(self) -> ReasonCode {
        match self {
            Self::QueueDry => ReasonCode::QueueDry,
            Self::LeaseLapsed => ReasonCode::EdgeLeaseLapsed,
            Self::HandoverTimeout => ReasonCode::HandoverTimeout,
            Self::HostSafe => ReasonCode::Unspecified,
            Self::Released => ReasonCode::Released,
            Self::Suspended => ReasonCode::DeviceWatchdog,
        }
    }
}

impl fmt::Display for SafeCause {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::QueueDry => "no valid action within hold_max",
            Self::LeaseLapsed => "lease lapsed by the edge clock",
            Self::HandoverTimeout => "group handover longer than hold_max",
            Self::HostSafe => "session SAFE",
            Self::Released => "lease released",
            Self::Suspended => "its computer was suspended",
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModeStats {
    pub entries: u64,
    pub ticks: u64,
    pub time_ns: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeaseView {
    pub member: usize,
    pub token: LeaseToken,
    /// `None` without a clock mapping: it can't be timed.
    pub expires_ns: Option<i64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TickView {
    pub epoch: Epoch,
    pub mode: Mode,
    pub lease: Option<LeaseView>,
    pub reason: ReasonCode,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemberLadder {
    /// Position-type modes only: a velocity or a torque is never continued.
    pub hold_last: bool,
    pub delivery: Delivery,
    /// The last target stands for as long as the lease that commanded it is held.
    pub latch: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Handover {
    pub from: usize,
    pub to: usize,
}

#[derive(Clone, Debug)]
pub struct Decision {
    pub mode: EdgeMode,
    pub member: Option<usize>,
    pub action: Option<QueuedAction>,
    pub run_safe: bool,
    pub went_safe: Option<SafeCause>,
    pub handover: Option<Handover>,
    pub reason: ReasonCode,
}

#[derive(Debug)]
pub struct Fallback {
    hold_max_ns: i64,
    members: Vec<MemberLadder>,
    mode: EdgeMode,
    safe_epoch: Option<Epoch>,
    /// Safe is latched until a later epoch or a lease newer than this.
    safe_token: LeaseToken,
    newest_token: LeaseToken,
    safe_cause: Option<SafeCause>,
    safe_reason: ReasonCode,
    latch: Option<ReasonCode>,
    stopped: bool,
    stop_epoch: Option<Epoch>,
    /// Safe after a release, which the next lease ends.
    parked: bool,
    /// A new holder before its first action: its wait isn't timed from the old one's last.
    awaiting: Option<LeaseToken>,
    last: Option<(usize, QueuedAction)>,
    /// What `last` was before this tick's action, if it had one.
    before: Option<Option<(usize, QueuedAction)>>,
    dry_since_ns: Option<i64>,
    latched_ns: Option<i64>,
    active: Option<usize>,
    handover: Option<(Handover, i64, bool)>,
    last_tick_ns: Option<i64>,
    listening: bool,
    driven: Option<usize>,
    /// No safe behaviour has followed the last command.
    moving: bool,
    owed: bool,
    retired: bool,
    /// The computer was suspended since the last tick that saw the host's view.
    woken: bool,
    stop_code: ReasonCode,
    modes: [ModeStats; 5],
}

impl Fallback {
    pub fn new(hold_max_ns: i64, members: Vec<MemberLadder>) -> Self {
        Self {
            hold_max_ns: hold_max_ns.max(0),
            members,
            mode: EdgeMode::Idle,
            safe_epoch: None,
            safe_token: LeaseToken(0),
            newest_token: LeaseToken(0),
            safe_cause: None,
            safe_reason: ReasonCode::Unspecified,
            latch: None,
            stopped: false,
            stop_epoch: None,
            parked: false,
            awaiting: None,
            last: None,
            before: None,
            dry_since_ns: None,
            latched_ns: None,
            active: None,
            handover: None,
            last_tick_ns: None,
            listening: false,
            driven: None,
            moving: false,
            owed: false,
            retired: false,
            woken: false,
            stop_code: ReasonCode::Unspecified,
            modes: [ModeStats::default(); 5],
        }
    }

    pub fn mode(&self) -> EdgeMode {
        self.mode
    }

    pub fn safe_cause(&self) -> Option<SafeCause> {
        self.safe_cause
    }

    /// A clear leaves the edge idle until a later epoch, so a lease from before the stop never
    /// drives again. A stop cleared before the next tick still counts.
    pub fn set_latch(&mut self, latch: Option<ReasonCode>) {
        self.stopped |= latch.is_some();
        self.stop_code = latch.unwrap_or(self.stop_code);
        self.latch = latch;
    }

    /// The computer was suspended: the group latches safe ([`SafeCause::Suspended`]).
    pub fn wake(&mut self) {
        self.woken = true;
    }

    pub fn latch(&self) -> Option<ReasonCode> {
        self.latch
    }

    /// The last tick's action never went to a motor: a hold repeats the one before it.
    pub fn take_back(&mut self) {
        if let Some(before) = self.before.take() {
            self.last = before;
        }
    }

    /// Whether the next tick is no command, whatever the host says.
    pub fn stops(&self) -> bool {
        self.latch.is_some() || self.stopped || self.owed || self.retired || self.woken
    }

    pub fn stats(&self) -> Vec<(EdgeMode, ModeStats)> {
        EdgeMode::ALL
            .iter()
            .map(|m| (*m, self.modes[mode_index(*m)]))
            .collect()
    }

    /// The robot finished a handover: the group may dispatch again. Returns the member that gave
    /// the group up, if one was going on.
    pub fn handover_done(&mut self) -> Option<usize> {
        self.handover.take().map(|(handover, ..)| handover.from)
    }

    pub fn driven(&self) -> Option<usize> {
        self.driven
    }

    /// Latched, or cleared with the host's authority not yet at a later epoch.
    pub fn stopped(&self) -> Option<ReasonCode> {
        self.stopped.then_some(self.stop_code)
    }

    /// The next tick is the safe behaviour, and queued actions wait for the one after.
    pub fn owe_safe(&mut self, member: usize) {
        self.driven = Some(member);
        self.owed = true;
    }

    pub fn owes_safe(&self) -> bool {
        self.owed
    }

    pub fn standing(&self) -> Option<usize> {
        self.driven.filter(|_| self.moving || self.owed)
    }

    /// It idles after one safe behaviour, so it never fights what drives the actuators next.
    pub fn retire(&mut self) -> Option<usize> {
        self.retired = true;
        self.owed = self.driven.is_some();
        self.driven
    }

    /// A stalled process was not receiving either: while it catches up, a dry queue or a lapsed
    /// lease holds instead of latching Safe.
    pub fn set_listening(&mut self, listening: bool) {
        self.listening = listening;
    }

    pub fn hold_max_ns(&self) -> i64 {
        self.hold_max_ns
    }

    pub fn tick(
        &mut self,
        now_ns: i64,
        view: Option<TickView>,
        queues: &mut [ActionQueue],
    ) -> Decision {
        if let Some(previous) = self.last_tick_ns {
            let elapsed = u64::try_from(now_ns.saturating_sub(previous)).unwrap_or(0);
            self.modes[mode_index(self.mode)].time_ns += elapsed;
        }
        self.last_tick_ns = Some(now_ns);
        self.before = None;
        let decision = self.answer(now_ns, view, queues);
        if decision.mode != self.mode {
            self.modes[mode_index(decision.mode)].entries += 1;
            self.mode = decision.mode;
        }
        self.modes[mode_index(decision.mode)].ticks += 1;
        decision
    }

    fn answer(
        &mut self,
        now_ns: i64,
        view: Option<TickView>,
        queues: &mut [ActionQueue],
    ) -> Decision {
        let stops = self.latch.is_some()
            || view.is_some_and(|v| matches!(v.mode, Mode::Safe | Mode::Estop));
        let owed = core::mem::take(&mut self.owed);
        if self.retired {
            clear(queues);
        }
        let mut decision = if (owed || self.retired) && !stops {
            self.idle(self.driven)
        } else {
            self.decide(now_ns, view, queues)
        };
        if decision.action.is_some() {
            self.driven = decision.member;
            self.moving = true;
        }
        if decision.mode == EdgeMode::Idle && (self.moving || owed) {
            decision = self.decision(EdgeMode::Safe, self.driven, None, true);
            decision.reason = match (owed, self.stopped) {
                (true, _) => ReasonCode::HostLost,
                (false, true) => self.stop_code,
                (false, false) => ReasonCode::Unspecified,
            };
        }
        self.moving &= !decision.run_safe;
        decision
    }

    fn decide(
        &mut self,
        now_ns: i64,
        view: Option<TickView>,
        queues: &mut [ActionQueue],
    ) -> Decision {
        let host_estop = view.filter(|v| v.mode == Mode::Estop).map(|v| v.reason);
        if let Some(reason) = self.latch.or(host_estop) {
            clear(queues);
            self.last = None;
            self.dry_since_ns = None;
            self.handover = None;
            self.parked = false;
            self.woken = false;
            if (self.latch.is_some() || self.stopped)
                && let Some(view) = view
            {
                self.stop_epoch = self.stop_epoch.max(Some(view.epoch));
            }
            let mut decision = self.decision(EdgeMode::Estop, None, None, true);
            decision.reason = reason;
            return decision;
        }
        let Some(view) = view else {
            clear(queues);
            return self.idle(None);
        };
        if self.stopped {
            let fence = *self.stop_epoch.get_or_insert(view.epoch);
            if view.epoch <= fence {
                clear(queues);
                return self.idle(None);
            }
            self.stopped = false;
            self.stop_epoch = None;
        }
        let granted_after = view.lease.is_some_and(|l| l.token > self.safe_token);
        if let Some(lease) = view.lease {
            self.newest_token = self.newest_token.max(lease.token);
        }
        if core::mem::take(&mut self.woken) {
            return self.go_safe(view, SafeCause::Suspended, queues);
        }
        if let Some(epoch) = self.safe_epoch {
            if view.epoch <= epoch && !granted_after {
                clear(queues);
                let mut decision = self.decision(EdgeMode::Safe, None, None, true);
                decision.reason = self.safe_reason;
                return decision;
            }
            self.safe_epoch = None;
            self.safe_cause = None;
        }
        if view.mode == Mode::Safe {
            return self.go_safe(view, SafeCause::HostSafe, queues);
        }
        let active = view.lease.map(|l| l.member);
        for (i, queue) in queues.iter_mut().enumerate() {
            if Some(i) != active {
                queue.clear();
            }
        }
        if let (Some(from), Some(to)) = (self.active, active)
            && from != to
        {
            self.handover = Some((Handover { from, to }, now_ns, false));
            self.last = None;
            self.dry_since_ns = None;
        }
        if active.is_some() {
            self.active = active;
            self.parked = false;
        }
        // Nothing is dispatched until the robot has neutralised the old member's target.
        if let Some((handover, since, announced)) = self.handover.as_mut() {
            let handover = *handover;
            if now_ns.saturating_sub(*since) >= self.hold_max_ns {
                self.handover = None;
                return self.go_safe(view, SafeCause::HandoverTimeout, queues);
            }
            let first = !core::mem::replace(announced, true);
            let mut decision = self.decision(EdgeMode::Hold, Some(handover.to), None, false);
            decision.handover = first.then_some(handover);
            return decision;
        }
        let Some(lease) = view.lease else {
            if self.parked {
                let mut decision = self.decision(EdgeMode::Safe, self.active, None, true);
                decision.reason = SafeCause::Released.code();
                return decision;
            }
            if self.last.is_none() {
                clear(queues);
                return self.idle(self.active);
            }
            return self.hold(now_ns, view, None, queues);
        };
        match lease.expires_ns {
            // Still catching up: it holds, but never drives under a lease it can't see as live.
            Some(expires) if now_ns > expires && self.listening && self.last.is_some() => {
                return self.hold(now_ns, view, Some(lease), queues);
            }
            Some(expires) if now_ns > expires => {
                return self.go_safe(view, SafeCause::LeaseLapsed, queues);
            }
            Some(_) => {}
            None if self.last.is_none() => {
                clear(queues);
                return self.idle(Some(lease.member));
            }
            None => return self.go_safe(view, SafeCause::LeaseLapsed, queues),
        }
        if self.last.as_ref().is_some_and(|(member, last)| {
            *member == lease.member && last.chunk.lease_token != lease.token
        }) && self.awaiting != Some(lease.token)
        {
            self.awaiting = Some(lease.token);
            self.dry_since_ns = None;
        }
        let Some(queue) = queues.get_mut(lease.member) else {
            return self.idle(None);
        };
        queue.fence(view.epoch, lease.token);
        if let Some(due) = queue.due(now_ns) {
            self.dry_since_ns = None;
            self.latched_ns = None;
            self.awaiting = None;
            let ladder = self.ladder(lease.member);
            let deliver = ladder.delivery == Delivery::EveryTick || due.first;
            let last = self.last.replace((lease.member, due.action.clone()));
            self.before = Some(last);
            return self.decision(
                EdgeMode::Driving,
                Some(lease.member),
                deliver.then_some(due.action),
                false,
            );
        }
        if self.last.is_none() {
            // No wait is timed before the first action, so a fresh grant never trips Safe.
            return self.decision(EdgeMode::Idle, Some(lease.member), None, false);
        }
        if let Some(latched) = self.latched(now_ns, view.epoch, lease) {
            return latched;
        }
        self.hold(now_ns, view, Some(lease), queues)
    }

    fn latched(&mut self, now_ns: i64, epoch: Epoch, lease: LeaseView) -> Option<Decision> {
        let (member, last) = self.last.clone()?;
        let held = member == lease.member
            && last.chunk.epoch == epoch
            && last.chunk.lease_token == lease.token;
        if !held || !self.ladder(member).latch {
            return None;
        }
        self.dry_since_ns = None;
        self.latched_ns = Some(now_ns);
        Some(self.decision(EdgeMode::Driving, Some(member), Some(last), false))
    }

    fn hold(
        &mut self,
        now_ns: i64,
        view: TickView,
        lease: Option<LeaseView>,
        queues: &mut [ActionQueue],
    ) -> Decision {
        let epoch = view.epoch;
        let Some((member, last)) = self.last.clone() else {
            return self.idle(self.active);
        };
        let current = lease.is_some_and(|l| {
            l.member == member && last.chunk.epoch == epoch && last.chunk.lease_token == l.token
        });
        // From when the queue really ended, so a stall counts at its full length.
        let mut covered_until = last.end_ns().min(last.chunk.valid_until_ns);
        if let Some(latched) = self.latched_ns {
            covered_until = covered_until.max(latched);
        }
        if !current {
            covered_until = covered_until.min(now_ns);
        }
        let dry_since = *self.dry_since_ns.get_or_insert(covered_until.min(now_ns));
        let new_holder = lease.is_some_and(|l| self.awaiting == Some(l.token));
        if !new_holder && !self.listening && now_ns.saturating_sub(dry_since) >= self.hold_max_ns {
            if lease.is_some() {
                return self.go_safe(view, SafeCause::QueueDry, queues);
            }
            clear(queues);
            self.parked = true;
            self.last = None;
            self.dry_since_ns = None;
            let mut decision = self.decision(EdgeMode::Safe, Some(member), None, true);
            decision.went_safe = Some(SafeCause::Released);
            decision.reason = SafeCause::Released.code();
            return decision;
        }
        let ladder = self.ladder(member);
        let every_tick = ladder.delivery == Delivery::EveryTick;
        // A delta step ends on its own, so there is nothing to repeat or to stop.
        let repeat = ladder.hold_last && every_tick;
        self.decision(
            EdgeMode::Hold,
            Some(member),
            repeat.then_some(last),
            !repeat && every_tick,
        )
    }

    fn ladder(&self, member: usize) -> MemberLadder {
        self.members.get(member).copied().unwrap_or(MemberLadder {
            hold_last: false,
            delivery: Delivery::EveryTick,
            latch: false,
        })
    }

    fn decision(
        &self,
        mode: EdgeMode,
        member: Option<usize>,
        action: Option<QueuedAction>,
        run_safe: bool,
    ) -> Decision {
        Decision {
            mode,
            member,
            action,
            run_safe,
            went_safe: None,
            handover: None,
            reason: ReasonCode::Unspecified,
        }
    }

    fn idle(&mut self, member: Option<usize>) -> Decision {
        self.last = None;
        self.dry_since_ns = None;
        self.decision(EdgeMode::Idle, member, None, false)
    }

    fn go_safe(
        &mut self,
        view: TickView,
        cause: SafeCause,
        queues: &mut [ActionQueue],
    ) -> Decision {
        clear(queues);
        self.safe_epoch = Some(view.epoch);
        self.safe_token = self
            .newest_token
            .max(view.lease.map_or(LeaseToken(0), |l| l.token));
        self.safe_cause = Some(cause);
        self.safe_reason = match cause {
            SafeCause::HostSafe => view.reason,
            _ => cause.code(),
        };
        self.last = None;
        self.dry_since_ns = None;
        self.handover = None;
        self.parked = false;
        let mut decision = self.decision(EdgeMode::Safe, self.active, None, true);
        decision.went_safe = Some(cause);
        decision.reason = self.safe_reason;
        decision
    }
}

fn clear(queues: &mut [ActionQueue]) {
    for queue in queues {
        queue.clear();
    }
}

#[cfg(test)]
mod tests;
