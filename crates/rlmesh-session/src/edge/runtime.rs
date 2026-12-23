//! The networked edge: an [`EdgeCore`] fed by its participant.
//!
//! [`Edge::attach`] covers one commandable part, or every member of its command group. It splices
//! every chunk on the transport's callback thread against the participant's live authority view,
//! and declares each member's `_applied` publisher. The control loop calls [`Edge::tick`]: the edge
//! decides, publishes one applied sample per member, and when it falls back on its own account
//! tells the host (`EnterSafe`, retried in the background). Every chunk and tick reads the process's
//! local e-stop latch first ([`Participant::latch_estop`]). A chunk counts only when it opens under
//! the lease's `k_cmd`.

use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use crate::participant::{LocalLatch, Sealer};
use crate::wire::{ActionChunk, ChannelId, ClockMode, EdgeMode, Mode, PartSpec};
use crate::{
    AuthorityView, Clock, EdgeReport, Participant, SafeReporter, SamplePublisher, TrafficClass,
};
use tracing::{debug, info, warn};

use crate::clock::suspended_ns;
use crate::edge::core::{
    AppliedSample, EdgeConfig, EdgeCore, EdgeStats, EdgeTick, Rejection, Rest,
};
use crate::edge::error::EdgeError;

/// Called with every accepted chunk and its edge receive time, on the
/// transport's callback thread: keep it short.
pub type OnAccept = Arc<dyn Fn(&ActionChunk, i64) + Send + Sync>;

struct Shared {
    core: Mutex<EdgeCore>,
    view: AuthorityView,
    clock: Arc<dyn Clock>,
    report: Arc<EdgeReport>,
    reporter: SafeReporter,
    /// The robot process's local e-stop.
    latch: Arc<LocalLatch>,
    /// How many latches the core has seen.
    latches_seen: AtomicU64,
    on_accept: Option<OnAccept>,
    /// The time of the last tick: the edge's clock in virtual mode.
    tick_ns: AtomicI64,
    /// Whether this process's own ticks stalled, and until when it listens.
    stall: Mutex<Stall>,
    /// The time the machine had been suspended for at the last tick.
    suspended_ns: AtomicI64,
    sealer: Sealer,
}

/// Two clocks read one after the other may differ by a preemption; no machine sleeps so briefly.
const SLEPT_NS: i64 = 500_000_000;

#[derive(Default)]
struct Stall {
    last_ns: Option<i64>,
    listening_until_ns: Option<i64>,
}

impl Stall {
    fn listening(&mut self, wall: bool, now_ns: i64, hold_max_ns: i64) -> bool {
        if !wall {
            return false;
        }
        let gap = self.last_ns.map_or(0, |last| now_ns.saturating_sub(last));
        self.last_ns = Some(now_ns);
        match self.listening_until_ns {
            Some(until) if now_ns < until => true,
            Some(_) => {
                self.listening_until_ns = None;
                false
            }
            None if hold_max_ns > 0 && gap > hold_max_ns / 2 => {
                debug!(gap_ns = gap, "edge loop stalled: listening before judging");
                self.listening_until_ns = Some(now_ns.saturating_add(hold_max_ns));
                true
            }
            None => false,
        }
    }
}

impl Shared {
    fn core(&self) -> MutexGuard<'_, EdgeCore> {
        let mut core = self
            .core
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (latches, latched, code) = self.latch.now();
        if self.latches_seen.swap(latches, Ordering::SeqCst) != latches {
            core.set_local_estop(Some(code));
        }
        core.set_local_estop(latched.then_some(code));
        core
    }

    /// Notes how long the machine has been suspended for by this tick.
    fn slept(&self, suspended_ns: i64) {
        let before = self.suspended_ns.swap(suspended_ns, Ordering::Relaxed);
        if suspended_ns - before > SLEPT_NS {
            warn!(
                "this computer was suspended: the robot's parts are made safe, and it has to be re-armed"
            );
            self.core().woke();
        }
    }

    fn on_payload(&self, key: &str, payload: &zenoh::bytes::ZBytes, channel: ChannelId) {
        let chunk = match self.sealer.open_chunk(key, payload.to_bytes().into_owned()) {
            Ok(chunk) => chunk,
            Err(err) => {
                debug!(%err, "chunk refused");
                let mut core = self.core();
                core.count_unread(channel, Rejection::Unauthenticated);
                self.report.set_timing(&core);
                self.report.count_rejection(Rejection::Unauthenticated);
                return;
            }
        };
        let accepted = self.view.with(|view| {
            let receive_ns = if view.is_some_and(|v| v.clock_mode != ClockMode::Wall) {
                self.tick_ns.load(Ordering::Relaxed)
            } else {
                self.clock.now_ns()
            };
            let observed = self.view.observed_local_ns();
            let mut core = self.core();
            let outcome = core.accept(chunk.clone(), receive_ns, view, observed);
            self.report.set_queue_depth(core.queue_depth());
            self.report.set_clock_refused(&core);
            self.report.set_timing(&core);
            outcome.map(|_| receive_ns)
        });
        match accepted {
            Ok(receive_ns) => {
                self.report.set_accepted(chunk.seq);
                if let Some(on_accept) = &self.on_accept {
                    on_accept(&chunk, receive_ns);
                }
            }
            Err(reason) => {
                self.report.count_rejection(reason);
                debug!(channel = %chunk.channel, ?reason, "chunk rejected");
            }
        }
    }
}

/// The edge runtime for one command group. Dropping it undeclares the
/// intake and the applied publishers.
pub struct Edge {
    shared: Arc<Shared>,
    channels: Vec<ChannelId>,
    applied: Vec<SamplePublisher>,
    _subscribers: Vec<zenoh::pubsub::Subscriber<()>>,
}

fn publish(publisher: &SamplePublisher, sample: &AppliedSample, now_ns: i64, tick: u64) {
    let (value, applied) = (sample.value.clone(), Some(sample.applied));
    if let Err(err) = publisher.publish_sample(now_ns, tick, value, applied) {
        debug!(stream = %sample.stream, %err, "applied publish failed");
    }
}

impl Edge {
    /// The edge for the commandable part at `path` that `participant`
    /// declared, and every other member of its command group.
    pub async fn attach(
        participant: &Participant,
        path: &str,
        config: EdgeConfig,
        on_accept: Option<OnAccept>,
    ) -> Result<Self, EdgeError> {
        let part = participant.own_part(path)?;
        let group = part.command.as_ref().and_then(|c| c.group.clone());
        let parts = match &group {
            Some(group) => participant
                .authority()
                .map(|view| {
                    view.group_members(participant.id(), group)
                        .cloned()
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default(),
            None => vec![part],
        };
        let core = EdgeCore::new(parts.clone(), participant.id().clone(), config)?;
        let shared = Arc::new(Shared {
            core: Mutex::new(core),
            view: participant.authority_view(),
            clock: participant.clock().clone(),
            report: participant.edge_report(),
            reporter: participant.safe_reporter(),
            latch: participant.estop_latch(),
            latches_seen: AtomicU64::new(participant.estop_latch().now().0),
            on_accept,
            tick_ns: AtomicI64::new(0),
            stall: Mutex::default(),
            suspended_ns: AtomicI64::new(suspended_ns()),
            sealer: participant.sealer(),
        });
        let mut subscribers = Vec::with_capacity(parts.len());
        let mut applied = Vec::with_capacity(parts.len());
        for part in &parts {
            let key = participant
                .keys()
                .commands(participant.id(), part.path.as_str());
            subscribers.push(
                participant
                    .transport()
                    .session(TrafficClass::of(part.priority))
                    .declare_subscriber(key.clone())
                    .callback({
                        let (shared, channel) = (shared.clone(), part.channel);
                        move |sample| shared.on_payload(&key, sample.payload(), channel)
                    })
                    .await?,
            );
            let stream = part
                .applied_stream()
                .ok_or(EdgeError::NotCommandable(part.channel))?
                .map_err(|_| EdgeError::NotCommandable(part.channel))?;
            applied.push(participant.stream_publisher(stream).await?);
        }
        Ok(Self {
            shared,
            channels: parts.iter().map(|p| p.channel).collect(),
            applied,
            _subscribers: subscribers,
        })
    }

    /// The group's parts.
    pub fn channels(&self) -> &[ChannelId] {
        &self.channels
    }

    /// The counters so far.
    pub fn stats(&self) -> EdgeStats {
        self.shared.core().stats()
    }

    /// One control tick now: what to dispatch, hold, or the safe behaviour
    /// to run. Call it at the embodiment's control rate; every timer runs on
    /// this edge's clock alone.
    pub fn tick(&self) -> EdgeTick {
        self.tick_at(self.shared.clock.now_ns())
    }

    /// [`Self::tick`] at an explicit edge time (session time in virtual
    /// mode: the tick × `tick_ns`). On the wall clock a gap between two
    /// consecutive times longer than half of `hold_max` is taken for a stall
    /// of the control loop, whether the process paused or the caller jumped
    /// its time: the edge listens for one `hold_max` before it judges the
    /// controller lost. In virtual mode there is no such guard.
    pub fn tick_at(&self, now_ns: i64) -> EdgeTick {
        let shared = &self.shared;
        let wall = shared
            .view
            .with(|view| view.is_none_or(|v| v.clock_mode == ClockMode::Wall));
        let hold_max_ns = shared.core().hold_max_ns();
        let listening = shared
            .stall
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .listening(wall, now_ns, hold_max_ns);
        self.run(now_ns, listening)
    }

    fn run(&self, now_ns: i64, listening: bool) -> EdgeTick {
        let shared = &self.shared;
        shared.slept(suspended_ns());
        shared.tick_ns.store(now_ns, Ordering::Relaxed);
        let (tick, tick_number) = shared.view.with(|view| {
            let observed = shared.view.observed_local_ns();
            let mut core = shared.core();
            core.set_listening(listening);
            let tick = core.tick(now_ns, view, observed);
            shared.report.set_queue_depth(core.queue_depth());
            let tick_ns = view.map_or(0, |v| v.tick_ns);
            let number = (tick_ns > 0).then(|| now_ns.max(0).unsigned_abs() / tick_ns);
            (tick, number.unwrap_or(0))
        });
        for (sample, publisher) in tick.applied.iter().zip(&self.applied) {
            publish(publisher, sample, now_ns, tick_number);
        }
        if let Some(action) = tick.action.as_ref() {
            shared.report.set_applied(action.chunk.seq);
        }
        if let Some((epoch, cause)) = tick.report {
            let part = shared
                .core()
                .parts()
                .filter(|p| tick.channel.is_none_or(|c| p.channel == c))
                .map(PartSpec::qualified)
                .collect::<Vec<_>>()
                .join(", ");
            info!(%part, %cause, "edge fell back on its own account");
            shared
                .reporter
                .report(epoch, cause.code(), format!("{part}: {cause}"));
        }
        tick
    }

    /// Hands the group's motors to `next`, the edge that replaces this one: this one dispatches
    /// nothing more, and `next`'s first tick is the safe behaviour if this one ever drove a
    /// part. An e-stop this one is behind holds `next` too, though it was cleared and the host
    /// never heard of it. `part_of` maps a part of this edge to the same part of `next`.
    pub(super) fn hand_to(&self, next: &Edge, part_of: impl Fn(ChannelId) -> Option<ChannelId>) {
        let (driven, stopped) = {
            let mut core = self.shared.core();
            next.shared.core().carry(&core, &part_of);
            (core.retire(), core.stopped())
        };
        if let Some(code) = stopped {
            next.shared.core().stop(code);
        }
        if let Some(part) = driven.and_then(part_of) {
            next.shared.core().owe_safe(part);
        }
    }

    pub(super) fn standing(&self) -> Vec<ChannelId> {
        self.shared.core().standing().collect()
    }

    pub(super) fn rests(&self) -> Vec<(ChannelId, Rest)> {
        self.shared.core().rests().collect()
    }

    pub(super) fn reports_safe(&self, reports: bool) {
        self.shared.core().reports_safe(reports);
    }

    pub(super) fn made_safe(&self, part: ChannelId, worked: bool) {
        let confirmed = self.shared.core().made_safe(part, worked);
        let member = self.channels.iter().position(|c| *c == part);
        if let (Some(sample), Some(member)) = (confirmed, member) {
            let now_ns = self.shared.tick_ns.load(Ordering::Relaxed);
            let tick_ns = self.shared.view.with(|v| v.map_or(0, |v| v.tick_ns));
            let tick = now_ns
                .max(0)
                .unsigned_abs()
                .checked_div(tick_ns)
                .unwrap_or(0);
            publish(&self.applied[member], &sample, now_ns, tick);
        }
    }

    pub(super) fn see_stop(&self) {
        let shared = &self.shared;
        let stopped = shared
            .view
            .with(|v| v.is_some_and(|v| v.mode == Mode::Estop));
        let mode = {
            let core = shared.core();
            (stopped || core.local_estop().is_some()).then(|| core.mode())
        };
        if mode.is_some_and(|mode| mode != EdgeMode::Estop) {
            self.tick();
        }
    }

    /// What a suspend of the computer looks like to the next tick.
    #[cfg(test)]
    pub(super) fn suspend(&self) {
        let past = &self.shared.suspended_ns;
        past.fetch_sub(SLEPT_NS + 1, Ordering::Relaxed);
    }

    /// Whether its next tick still has a safe behaviour to give.
    pub(super) fn owes_safe(&self) -> bool {
        self.shared.core().owes_safe()
    }

    /// The robot is closing: dispatches nothing more, and says which part it last drove and the
    /// group's safe behaviour, if it drove any.
    pub(super) fn retire(&self) -> Option<(ChannelId, Arc<str>)> {
        let mut core = self.shared.core();
        core.retire()
            .map(|part| (part, core.safe_behavior().clone()))
    }

    /// The robot finished a handover between group members (it switched its
    /// control mode and neutralised the old member's target): the group may
    /// dispatch again.
    pub fn handover_done(&self) {
        self.shared.core().handover_done();
    }
}

#[cfg(test)]
mod tests {
    use super::Stall;

    const MS: i64 = 1_000_000;

    const WALL: bool = true;
    const HOLD_MAX: i64 = 100 * MS;

    #[test]
    fn a_stalled_loop_listens_for_one_hold_max_and_then_judges() {
        let hold_max = 100 * MS;
        let mut stall = Stall::default();
        assert!(!stall.listening(WALL, 0, hold_max));
        assert!(!stall.listening(WALL, MS, hold_max));
        assert!(!stall.listening(WALL, 40 * MS, hold_max));
        let back = 400 * MS;
        assert!(stall.listening(WALL, back, hold_max));
        assert!(stall.listening(WALL, back + MS, hold_max));
        assert!(stall.listening(WALL, back + 99 * MS, hold_max));
        assert!(!stall.listening(WALL, back + 500 * MS, hold_max));
        let mut none = Stall::default();
        assert!(!none.listening(WALL, 0, 0));
        assert!(!none.listening(WALL, 400 * MS, 0));
    }

    #[test]
    fn a_jump_in_the_callers_time_past_half_of_hold_max_listens_for_one_hold_max() {
        let mut stall = Stall::default();
        assert!(!stall.listening(WALL, 0, HOLD_MAX));
        assert!(!stall.listening(WALL, HOLD_MAX / 2, HOLD_MAX));
        let jump = HOLD_MAX / 2 + HOLD_MAX / 2 + 1;
        assert!(stall.listening(WALL, jump, HOLD_MAX));
        assert!(stall.listening(WALL, jump + HOLD_MAX - 1, HOLD_MAX));
        assert!(!stall.listening(WALL, jump + HOLD_MAX, HOLD_MAX));
        assert!(!stall.listening(WALL, jump + HOLD_MAX + MS, HOLD_MAX));
    }

    #[test]
    fn the_virtual_clock_has_no_stall_guard() {
        let mut stall = Stall::default();
        for now in [0, 400 * MS, 10_000 * MS, 10_001 * MS] {
            assert!(!stall.listening(!WALL, now, HOLD_MAX));
        }
        assert!(!stall.listening(WALL, 10_002 * MS, HOLD_MAX));
    }
}
