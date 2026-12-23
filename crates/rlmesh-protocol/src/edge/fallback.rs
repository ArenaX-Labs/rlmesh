//! The fallback ladder of one command group, run once per control tick on edge-local time.
//!
//! A group is one or more commandable parts that drive the same actuators (an ungrouped part is
//! a group of one). The host leases at most one member at a time; only that **active** member
//! produces output, and every other member's queue is purged on every tick.
//!
//! - `Idle`: no lease, or nothing applied under it yet. The wait timer is not armed, so a fresh
//!   grant does not trip SAFE before the first chunk; a preempting holder's wait is not timed
//!   from the old holder's last action either.
//! - `Driving`: an action is due and dispatched. A latched part (`latch`) stays here on its last
//!   target once its queue runs out, for as long as the lease that commanded it is held; when
//!   that lease ends, the ladder below takes over, timed from then.
//! - `Hold`: nothing valid is due. The edge waits at most `hold_max` for a valid action. A
//!   position-type part (`hold_last`) repeats its last dispatched target meanwhile, after a
//!   preemption too; any other mode runs the safe behaviour instead (an expired or preempted
//!   velocity or torque command is never continued), and a delta mode dispatches nothing.
//! - `Safe`: the safe behaviour, latched until the epoch moves on (a session re-arm) or the host
//!   grants the group a lease newer than any it had seen when it latched. Entered when the wait
//!   exceeds `hold_max`, when the lease lapses by the edge's clock, when a handover overruns
//!   `hold_max`, when the computer was suspended, or when the host says SAFE. A released (not lapsed) lease still holds and then
//!   runs the safe behaviour, but unlatched: the next lease on the group resumes it.
//! - `Estop`: the robot process latched a local e-stop ([`Fallback::set_latch`]), or the session
//!   is in ESTOP. The local latch works with no network and takes precedence over having no host
//!   view; clearing it leaves the ladder to the host's view (an edge with none stays Idle).
//!
//! **No silence after a command.** A motor keeps the last command it was given, so a group whose
//! last answer was an action never answers nothing: it runs its safe behaviour first, whatever
//! took it to `Idle` (a local e-stop set and cleared between two ticks, a lost view). Two answers
//! are the robot's to finish and count as one: a handover, on which it neutralises the old
//! member's target, and a delta command, a step that ends on its own. The rule outlives the
//! ladder: one that replaces another on the same actuators is told what that one
//! drove ([`Fallback::owe_safe`]), and its first tick is the safe behaviour, before any action
//! already queued. One that was replaced ([`Fallback::retire`]) never dispatches again.
//!
//! **Handover.** When the lease moves from member A to member B, A's queue is purged and the
//! group dispatches nothing until the robot has switched its control mode and neutralised A's
//! target ([`Fallback::handover_done`]); if that takes longer than `hold_max`, the group goes
//! Safe.
//!
//! Every deadline is absolute: the wait is measured from when the queue's coverage actually
//! ended, so after a CPU stall the edge acts on the real elapsed time at its next tick. Behaviour
//! during a full process stall cannot be bounded by the edge itself; that needs an external or
//! device watchdog.
//!
//! **Listening.** A stalled process was not receiving either. A runtime that sees its own ticks
//! stall may say so ([`Fallback::set_listening`]): while it does, a dry queue or a lapsed lease
//! holds as in `Hold` without latching Safe, and nothing drives under a lease the edge cannot see
//! as live.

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

/// Why the edge went safe.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SafeCause {
    /// No valid action arrived within `hold_max`.
    QueueDry,
    /// The lease expired by the edge's own clock (the host's renewals stopped reaching it), or
    /// could no longer be timed.
    LeaseLapsed,
    /// The robot's handover between group members took longer than `hold_max`.
    HandoverTimeout,
    /// The host's view says SAFE.
    HostSafe,
    /// The active member's lease was released and nothing replaced it within `hold_max`
    /// (unlatched).
    Released,
    /// The robot's computer was suspended, and is awake.
    Suspended,
}

impl SafeCause {
    /// Causes the host has not seen yet: the edge reports them.
    pub fn needs_report(self) -> bool {
        matches!(
            self,
            Self::QueueDry | Self::LeaseLapsed | Self::HandoverTimeout | Self::Suspended
        )
    }

    /// Its code on the wire.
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

/// Entries, ticks and time in one mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModeStats {
    /// Times the mode was entered.
    pub entries: u64,
    /// Ticks spent in it.
    pub ticks: u64,
    /// Edge time from each tick in this mode to the next tick.
    pub time_ns: u64,
}

/// The group's active member and its lease, as the edge's clock sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeaseView {
    /// The leased member (an index into the group).
    pub member: usize,
    /// The current token.
    pub token: LeaseToken,
    /// Its conservative expiry in the edge clock; `None` when it cannot be timed (no clock
    /// mapping).
    pub expires_ns: Option<i64>,
}

/// What the edge's authority view says this tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TickView {
    /// The epoch.
    pub epoch: Epoch,
    /// The mode.
    pub mode: Mode,
    /// The lease on the group's active member, if any.
    pub lease: Option<LeaseView>,
    /// Why the host's mode is what it is (`mode_reason`).
    pub reason: ReasonCode,
}

/// How one member's actions reach the robot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemberLadder {
    /// Whether Hold repeats its last target (position-type modes).
    pub hold_last: bool,
    /// Every tick (absolute) or once per slot (delta).
    pub delivery: Delivery,
    /// Whether its last target stands while its lease is held.
    pub latch: bool,
}

/// The lease moved between members of the group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Handover {
    /// The member that held it.
    pub from: usize,
    /// The member that holds it now.
    pub to: usize,
}

/// One tick's decision.
#[derive(Clone, Debug)]
pub struct Decision {
    /// The mode.
    pub mode: EdgeMode,
    /// The member the decision concerns (the active or last-driven one).
    pub member: Option<usize>,
    /// The action to dispatch: the one due (`Driving`; under [`Delivery::Once`] only on its
    /// first tick), or the held target (`Hold`, position-type).
    pub action: Option<QueuedAction>,
    /// Whether to run the safe behaviour this tick.
    pub run_safe: bool,
    /// Set on the tick the edge went safe.
    pub went_safe: Option<SafeCause>,
    /// Set on the tick a handover starts: the robot switches its control mode, then calls
    /// [`Fallback::handover_done`].
    pub handover: Option<Handover>,
    /// Why the edge is in its mode (Safe, Estop): its own cause, or the host's.
    pub reason: ReasonCode,
}

/// The ladder of one group.
#[derive(Debug)]
pub struct Fallback {
    hold_max_ns: i64,
    members: Vec<MemberLadder>,
    mode: EdgeMode,
    safe_epoch: Option<Epoch>,
    safe_token: LeaseToken,
    newest_token: LeaseToken,
    safe_cause: Option<SafeCause>,
    safe_reason: ReasonCode,
    latch: Option<ReasonCode>,
    stopped: bool,
    stop_epoch: Option<Epoch>,
    parked: bool,
    awaiting: Option<LeaseToken>,
    last: Option<(usize, QueuedAction)>,
    dry_since_ns: Option<i64>,
    latched_ns: Option<i64>,
    active: Option<usize>,
    handover: Option<(Handover, i64, bool)>,
    last_tick_ns: Option<i64>,
    listening: bool,
    /// The member that dispatched last.
    driven: Option<usize>,
    /// The last command given still stands: no safe behaviour has followed it.
    moving: bool,
    owed: bool,
    retired: bool,
    /// The computer was suspended since the last tick that saw the host's view.
    woken: bool,
    /// The last local e-stop's code.
    stop_code: ReasonCode,
    modes: [ModeStats; 5],
}

impl Fallback {
    /// A ladder starting `Idle` for a group with `members`.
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

    /// The mode of the last tick.
    pub fn mode(&self) -> EdgeMode {
        self.mode
    }

    /// Why the edge is latched safe, if it is.
    pub fn safe_cause(&self) -> Option<SafeCause> {
        self.safe_cause
    }

    /// Latches (`Some`, with its code) or clears the robot process's local e-stop: from the
    /// next tick every queue is purged and the group runs Estop until it is cleared. A clear
    /// leaves the edge idle until the host's authority moves to a later epoch, so a lease from
    /// before the stop never drives again; a latch cleared before the next tick still purges, and
    /// still runs the safe behaviour on that tick if an action was the last answer.
    pub fn set_latch(&mut self, latch: Option<ReasonCode>) {
        self.stopped |= latch.is_some();
        self.stop_code = latch.unwrap_or(self.stop_code);
        self.latch = latch;
    }

    /// The computer was suspended: the group latches safe ([`SafeCause::Suspended`]).
    pub fn wake(&mut self) {
        self.woken = true;
    }

    /// The local e-stop, if latched.
    pub fn latch(&self) -> Option<ReasonCode> {
        self.latch
    }

    /// Entries, ticks and time per mode.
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

    /// The member that dispatched last, if any has: what a ladder that replaces this one is told
    /// ([`Self::owe_safe`]).
    pub fn driven(&self) -> Option<usize> {
        self.driven
    }

    /// The code of a local e-stop this ladder is still behind: latched, or cleared with the
    /// host's authority not yet at a later epoch ([`Self::set_latch`]). A ladder that replaces
    /// this one must be behind it too.
    pub fn stopped(&self) -> Option<ReasonCode> {
        self.stopped.then_some(self.stop_code)
    }

    /// This ladder replaces one that last drove `member` on the same actuators: its next tick
    /// is the safe behaviour, and queued actions wait for the one after.
    pub fn owe_safe(&mut self, member: usize) {
        self.driven = Some(member);
        self.owed = true;
    }

    /// Whether the next tick still has a safe behaviour to give for a member driven before
    /// ([`Self::owe_safe`], [`Self::retire`]).
    pub fn owes_safe(&self) -> bool {
        self.owed
    }

    /// The member whose last command still stands: no safe behaviour has followed it, whether
    /// this ladder gave it or the one before.
    pub fn standing(&self) -> Option<usize> {
        self.driven.filter(|_| self.moving || self.owed)
    }

    /// Another ladder replaces this one, or nothing will: it dispatches nothing more. If it
    /// ever drove a member its next tick is the safe behaviour, and it idles after that, so it
    /// never fights what drives the actuators next. Returns [`Self::driven`].
    pub fn retire(&mut self) -> Option<usize> {
        self.retired = true;
        self.owed = self.driven.is_some();
        self.driven
    }

    /// Whether the runtime is catching up after its own stall (see the module docs): a dry
    /// queue or a lapsed lease then holds instead of latching Safe.
    pub fn set_listening(&mut self, listening: bool) {
        self.listening = listening;
    }

    /// How long the group waits for a valid action before it goes Safe.
    pub fn hold_max_ns(&self) -> i64 {
        self.hold_max_ns
    }

    /// Runs one tick at edge time `now_ns`: purges inactive members, fences and drains the
    /// active member's queue against `view`, and decides what the robot dispatches.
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
            self.last = Some((lease.member, due.action.clone()));
            return self.decision(
                EdgeMode::Driving,
                Some(lease.member),
                deliver.then_some(due.action),
                false,
            );
        }
        if self.last.is_none() {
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
