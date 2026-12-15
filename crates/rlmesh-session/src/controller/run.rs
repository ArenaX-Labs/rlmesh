use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use crate::spec::apply::{Value, unpack_actions};
use crate::wire::{ClockMode, FieldSpec, Reason};
use bytes::Bytes;
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};

use crate::cache::{Observation, ObserveError};
use crate::participant::Participant;
use crate::schedule::{PhaseAlign, RunEvent, RunStats, SkipReason, StartSchedule};

use super::Controller;
use super::config::{Resume, RunConfig, RunMode};
use super::parking::Parked;
use super::send::{SendError, Sent};
use super::status::push_event;

const IDLE_SLICE_NS: i64 = 20_000_000;
const RECOVER_GAP_NS: i64 = 100_000_000;

/// One action entry of a completed start, packed by the binding.
#[derive(Clone, Debug)]
pub struct StepAction {
    /// The action entry.
    pub entry: String,
    /// The part it commands, `robot:path`; `None` for a dropped entry.
    pub part: Option<String>,
    /// Session time of the chunk's first action.
    pub t0_ns: i64,
    /// The chunk's action period.
    pub dt_ns: u64,
    /// The chunk's seq; `None` when it was not sent (a shadow start, no
    /// lease on the part, a dropped entry).
    pub seq: Option<u64>,
    /// The actions, packed back to back at the command's stride.
    pub packed: Bytes,
    fields: Vec<FieldSpec>,
}

impl StepAction {
    /// An entry's chunk as it was played rather than sent as a chunk (a
    /// lockstep step): no seq. `fields` are the part's command fields.
    pub fn played(
        entry: String,
        part: Option<String>,
        t0_ns: i64,
        dt_ns: u64,
        packed: Bytes,
        fields: Vec<FieldSpec>,
    ) -> Self {
        Self {
            entry,
            part,
            t0_ns,
            dt_ns,
            seq: None,
            packed,
            fields,
        }
    }

    /// The actions as the part's edge receives them: one array per command
    /// field, `[chunk, ...]`. `None` for a dropped entry.
    pub fn actions(&self) -> Option<Value> {
        self.part.as_ref()?;
        unpack_actions(&self.fields, &self.packed).ok()
    }
}

/// A completed start, as [`Predictor::step`] sees it.
#[derive(Clone, Debug)]
pub struct Step {
    /// A shadow start: its actions were checked and not sent.
    pub shadow: bool,
    /// Session time of the start's snapshot.
    pub snapshot_ns: i64,
    /// Each action entry, in binding order.
    pub actions: Vec<StepAction>,
}

/// Why [`Controller::run`] returned early.
#[derive(Debug, thiserror::Error)]
pub enum RunError<E> {
    /// `predict` (or the idle hook) failed; the leases were released.
    #[error("predict failed")]
    Predict(E),
    /// `predict`'s output did not fit the binding; the leases were
    /// released.
    #[error(transparent)]
    Send(SendError),
    /// The session is gone for this run: its robot's heartbeats lapsed
    /// (`ROBOT_LOST`) or the host's liveliness went away (`HOST_LOST`).
    #[error("the session was lost: {0}")]
    Lost(Reason),
    /// A part the binding uses came back as something the controller cannot
    /// bind to (another kind, shape or rate): the part, what changed and
    /// the binder's refusal. The leases were released.
    #[error("{0}")]
    Rebind(String),
}

/// The model side of [`Controller::run`].
pub trait Predictor {
    /// The model's error.
    type Error;

    /// One start: the observation (snapshotted at `snapshot_ns`, session
    /// time) in, one value per action entry out (`[chunk, ...]`).
    fn predict(
        &mut self,
        observation: Observation,
        snapshot_ns: i64,
    ) -> Result<Vec<(String, Value)>, Self::Error>;

    /// Called between starts at least every 20 ms (a binding checks for
    /// interrupts here). An error ends the run like a failed `predict`.
    fn idle(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Called after each completed start with its packed actions, sent or
    /// (in a shadow start) only checked. An error ends the run like a failed
    /// `predict`.
    fn step(&mut self, step: &Step) -> Result<(), Self::Error> {
        let _ = step;
        Ok(())
    }
}

pub(super) async fn watch_pending(
    participant: Arc<Participant>,
    schedule: Arc<Mutex<StartSchedule>>,
    events: Arc<Mutex<VecDeque<RunEvent>>>,
    after: Duration,
    cancel: CancellationToken,
) {
    let mut reported_start = None;
    let mut tick = tokio::time::interval(Duration::from_millis(100));
    loop {
        tokio::select! {
            () = cancel.cancelled() => return,
            _ = tick.tick() => {}
        }
        let (pending, starts) = {
            let schedule = schedule
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (
                schedule.pending(participant.clock().now_ns()),
                schedule.stats().starts,
            )
        };
        if let Some(pending) = pending.filter(|p| *p >= after)
            && reported_start != Some(starts)
        {
            reported_start = Some(starts);
            push_event(&events, RunEvent::InferencePending { pending });
        }
    }
}

impl Controller {
    /// Runs the controller loop until [`Self::stop`], the run's duration, or a
    /// failure, then gives the leases back. Blocks the calling thread,
    /// which is where `predict` runs.
    pub fn run<P: Predictor>(
        &self,
        predictor: &mut P,
        config: RunConfig,
    ) -> Result<(), RunError<P::Error>> {
        let run = self.runs.fetch_add(1, Ordering::Relaxed) + 1;
        self.stop.store(false, Ordering::Relaxed);
        let clock = self.participant.clock().clone();
        let now = || clock.now_ns();
        let end = config
            .duration
            .map(|d| now().saturating_add(i64::try_from(d.as_nanos()).unwrap_or(i64::MAX)));
        let shadow_mode = config.mode == RunMode::Shadow;
        let auto = config.resume == Resume::Auto;
        self.leases.auto_resume.store(auto, Ordering::Relaxed);
        if auto {
            self.resume();
        }
        let mut recovered_at: Option<i64> = None;
        let mut clock_refused = Vec::new();
        let mut held = Vec::new();
        let mut parked = Vec::new();
        let mut waiting = None;
        let mut state = None;
        let wall = self
            .participant
            .authority_view()
            .with(|v| v.is_none_or(|v| v.clock_mode == ClockMode::Wall));
        let mut phase = if wall {
            PhaseAlign::for_binding(&self.binding())
        } else {
            None
        };
        // The schedule runs on `local − offset`: a phase offset delays the
        // whole grid without touching the schedule.
        let offset = |phase: &Option<PhaseAlign>| phase.as_ref().map_or(0, |p| p.offset_ns);
        let result = loop {
            if self.stop.load(Ordering::Relaxed) || self.runs.load(Ordering::Relaxed) != run {
                break Ok(());
            }
            if let Some(reason) = self.lost() {
                break Err(RunError::Lost(reason));
            }
            if let Some(why) = self.rebinder.sources().failed.clone() {
                break Err(RunError::Rebind(why));
            }
            self.report_waiting(&mut waiting);
            let off = offset(&phase);
            self.phase_offset_ns.store(off, Ordering::Relaxed);
            let t = now();
            if end.is_some_and(|end| t >= end) {
                break Ok(());
            }
            let next = self.schedule().next_start(t - off) + off;
            if next > t {
                let wake = next.min(t + IDLE_SLICE_NS);
                let wake = end.map_or(wake, |end| wake.min(end));
                sleep_until(now, wake);
                if let Err(err) = predictor.idle() {
                    break Err(RunError::Predict(err));
                }
                continue;
            }
            let commands = self.binding().actions.iter().any(|a| a.part.is_some());
            // A shadow run commands a start only with a lease held before its
            // inputs are read, so no chunk comes from a shadow snapshot.
            let held_before = shadow_mode && commands && self.holds_any();
            let (observation, snapshot_ns) = match self.observe() {
                Ok(observed) => observed,
                Err(ObserveError::Skipped(skip)) => {
                    let reason = self.skip_reason(&skip);
                    self.skip(t - off, reason);
                    if reason == SkipReason::WindowGap
                        && recovered_at.is_none_or(|at| t - at >= RECOVER_GAP_NS)
                    {
                        recovered_at = Some(t);
                        let bound = self.rebinder.bound();
                        match self
                            .runtime
                            .block_on(bound.inputs.recover(&self.participant))
                        {
                            Ok(n) => debug!(samples = n, "window gap recovery"),
                            Err(err) => warn!(%err, "window gap recovery failed"),
                        }
                    }
                    continue;
                }
                Err(err) => {
                    warn!(%err, "start skipped");
                    self.skip(t - off, SkipReason::Decode);
                    continue;
                }
            };
            if let Some(phase) = phase.as_mut() {
                phase.sample(&observation.meta, snapshot_ns);
            }
            self.want_leases();
            self.report_held(&mut held);
            self.report_parked(&mut parked);
            let shadow = if shadow_mode {
                !held_before
            } else {
                if commands && !self.holds_any() {
                    let reason = if parked.is_empty() {
                        SkipReason::NoLease
                    } else {
                        SkipReason::Parked
                    };
                    self.skip(t - off, reason);
                    if let Some(phase) = phase.as_mut() {
                        phase.update();
                    }
                    continue;
                }
                false
            };
            if shadow_mode && commands {
                self.report_state(shadow, &mut state);
            }
            self.schedule().start(now() - off);
            let based_on = observation.meta.based_on.clone();
            let output = predictor.predict(observation, snapshot_ns);
            let finished = self.schedule().finish(now() - off);
            if let Some(phase) = phase.as_mut() {
                phase.update();
            }
            if let Some(event) = finished {
                push_event(&self.events, event);
            }
            let values = match output {
                Ok(values) => values,
                Err(err) => break Err(RunError::Predict(err)),
            };
            let sent = match self.pack(&values, &based_on, snapshot_ns) {
                Ok(packed) if shadow => {
                    self.schedule().shadowed();
                    Ok((packed, Vec::new()))
                }
                Ok(packed) => self.publish(&packed).map(|sent| (packed, sent)),
                Err(err) => Err(err),
            };
            let (packed, sent) = match sent {
                Ok(sent) => sent,
                Err(err) => {
                    self.schedule().sent(false);
                    break Err(RunError::Send(err));
                }
            };
            if !shadow {
                self.report_clock_refusals(&mut clock_refused);
                let mut schedule = self.schedule();
                for outcome in &sent {
                    if let Sent::Seq(_) = outcome {
                        schedule.sent(true);
                    }
                }
            }
            let step = Step {
                shadow,
                snapshot_ns,
                actions: packed
                    .into_iter()
                    .enumerate()
                    .map(|(i, p)| StepAction {
                        entry: p.entry,
                        part: p.part.map(|(_, part)| part),
                        t0_ns: p.draft.t0_ns,
                        dt_ns: p.draft.dt_ns,
                        seq: match sent.get(i) {
                            Some(Sent::Seq(seq)) => Some(*seq),
                            _ => None,
                        },
                        packed: p.draft.actions,
                        fields: p.fields,
                    })
                    .collect(),
            };
            if let Err(err) = predictor.step(&step) {
                break Err(RunError::Predict(err));
            }
        };
        self.leases.want.store(false, Ordering::Relaxed);
        self.leases.auto_resume.store(false, Ordering::Relaxed);
        if let Err(err) = self
            .runtime
            .block_on(self.leases.release(&self.participant))
        {
            warn!(%err, "releasing the leases after the run failed");
        }
        result
    }

    fn shadow_reason(&self) -> (String, String) {
        if let Some(waiting) = self.waiting() {
            return (waiting.clone(), waiting);
        }
        let held = self.held_refusals();
        if !held.is_empty() {
            let robots: Vec<String> = held.iter().map(|(robot, _)| robot.to_string()).collect();
            let messages: Vec<String> = held.into_iter().map(|(_, message)| message).collect();
            return (format!("held {}", robots.join(",")), messages.join("; "));
        }
        let parked = self.parked();
        if !parked.is_empty() {
            let parts: Vec<&str> = parked.iter().map(|p| p.part.as_str()).collect();
            let messages: Vec<String> = parked.iter().map(Parked::message).collect();
            return (
                format!("parked {}", parts.join(",")),
                format!("parked: {}", messages.join("; ")),
            );
        }
        let me = self.participant.id();
        let channels = self.binding().channels();
        let leased: Vec<String> = self.participant.authority_view().with(|view| {
            view.map(|view| {
                view.leases
                    .iter()
                    .filter(|l| &l.holder != me && channels.contains(&l.channel))
                    .map(|l| format!("{} is leased to {}", view.part_name(l.channel), l.holder))
                    .collect()
            })
            .unwrap_or_default()
        });
        if !leased.is_empty() {
            let message = format!(
                "no lease ({}): {}; it commands once it holds a lease again",
                SkipReason::NoLease,
                leased.join(", ")
            );
            return (message.clone(), message);
        }
        (
            "pending".into(),
            format!(
                "no lease ({}): its leases are not granted yet",
                SkipReason::NoLease
            ),
        )
    }

    fn report_state(&self, shadow: bool, reported: &mut Option<Option<String>>) {
        if !shadow {
            if *reported != Some(None) {
                let leases = self.leases();
                let parts: Vec<String> = self.participant.authority_view().with(|view| {
                    leases
                        .iter()
                        .map(|l| {
                            view.map_or_else(|| l.channel.to_string(), |v| v.part_name(l.channel))
                        })
                        .collect()
                });
                push_event(
                    &self.events,
                    RunEvent::Commanding {
                        message: format!(
                            "commanding: it holds {}; its actions are sent from this start",
                            if parts.is_empty() {
                                "its leases".to_string()
                            } else {
                                parts.join(", ")
                            }
                        ),
                    },
                );
                *reported = Some(None);
            }
            return;
        }
        let (key, message) = self.shadow_reason();
        let said = match reported {
            Some(Some(said)) => said == &key || key == "pending",
            _ => false,
        };
        if !said {
            push_event(
                &self.events,
                RunEvent::Shadowing {
                    message: format!(
                        "shadowing: {message}; meanwhile predict runs and its actions are \
                         checked, never sent"
                    ),
                },
            );
            *reported = Some(Some(key));
        }
    }

    fn schedule(&self) -> MutexGuard<'_, StartSchedule> {
        self.schedule
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn skip_reason(&self, skip: &crate::cache::Skip) -> SkipReason {
        let reason = skip.reason();
        if reason == SkipReason::WindowGap {
            return reason;
        }
        let sources = self.rebinder.sources();
        let gone = |entry: &String| sources.gone.iter().any(|g| &g.entry == entry);
        if skip.waiting.iter().chain(&skip.stale).any(gone) {
            SkipReason::PublisherGone
        } else {
            reason
        }
    }

    fn skip(&self, now_ns: i64, reason: SkipReason) {
        let event = self.schedule().skip(now_ns, reason);
        if let Some(event) = event {
            push_event(&self.events, event);
        }
    }

    /// Asks a [`Self::run`] in progress to return.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    /// How far the run loop's starts sit after the replan grid's first
    /// slot, aligned to an input's publication (0 until aligned, and on
    /// the virtual and lockstep clocks).
    pub fn phase_offset(&self) -> Duration {
        Duration::from_nanos(self.phase_offset_ns.load(Ordering::Relaxed).unsigned_abs())
    }

    /// The input the run loop's starts are aligned to, if any.
    pub fn aligned_input(&self) -> Option<String> {
        let binding = self.binding();
        PhaseAlign::input(&binding).map(|i| binding.inputs[i].entry.clone())
    }

    /// The start and completion counters, with each input's samples
    /// received and lost.
    pub fn stats(&self) -> RunStats {
        let mut stats = self.schedule().stats();
        stats.inputs = self.rebinder.bound().inputs.stats();
        stats
    }
}

/// Sleeps until `deadline_ns` on `now`'s clock: a coarse sleep, then a
/// short spin, so a 1 kHz loop keeps its period.
pub fn sleep_until(now: impl Fn() -> i64, deadline_ns: i64) {
    loop {
        let left = deadline_ns - now();
        if left <= 0 {
            return;
        }
        if left > 200_000 {
            std::thread::sleep(Duration::from_nanos((left - 150_000).unsigned_abs()));
        } else {
            std::hint::spin_loop();
        }
    }
}
