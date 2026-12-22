use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use crate::spec::apply::{Tensor, Value, unpack_actions};
use crate::wire::{ChannelId, ClockMode, FieldSpec, InputRange, ParticipantId, Reason};
use bytes::Bytes;
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};

use crate::cache::{Observation, ObserveError, Skip};
use crate::error::SessionError;
use crate::participant::Participant;
use crate::schedule::{DropReason, PhaseAlign, RunEvent, RunStats, SkipReason, StartSchedule};

use super::Controller;
use super::config::{Resume, RunConfig, RunMode};
use super::parking::HeldBy;
use super::send::{Packed, SendError, Sent, Under};
use super::status::push_event;

const IDLE_SLICE_NS: i64 = 20_000_000;
const RECOVER_GAP_NS: i64 = 100_000_000;
/// How long a run goes without a start before it says what it waits for.
const QUIET_NS: i64 = 3_000_000_000;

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
    /// The chunk's seq; `None` when it was not sent (a shadow run, a
    /// dropped chunk or entry).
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
    /// A shadow run's start: its actions were checked and not sent.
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
    /// The run cannot go on with its parts. Someone else holds one of them
    /// ([`RunConfig::refuse_held`]). Or a part the binding uses came back
    /// as something the controller cannot bind to (another kind, shape or rate): the part, what changed and
    /// the binder's refusal. Also the host refusing to let it bind again: a
    /// permanent refusal at once, a passing one (a race with a change, no
    /// free pending-grant slot) once it has recurred for the bind timeout.
    /// The leases were released.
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

    /// Whether `error` ends the run rather than failing it: the caller stopped the run while
    /// `predict` ran, say. The start's actions are not sent, and the run returns as
    /// [`Controller::stop`] makes it.
    fn ended(&self, error: &Self::Error) -> bool {
        let _ = error;
        false
    }

    /// Called between starts at least every 20 ms (a binding checks for
    /// interrupts here). An error ends the run like a failed `predict`.
    fn idle(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Called after each completed start with its packed actions, sent or
    /// (in a shadow run) only checked. An error ends the run like a failed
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

pub(super) enum Halt {
    Stopped,
    Lost(Reason),
    Rebind(String),
}

pub(super) enum Next<E> {
    Sleep(i64),
    Started,
    Skipped,
    Done(Result<(), RunError<E>>),
}

/// Everything a run loop step reads from or does to the session.
pub(super) trait RunIo {
    fn halted(&self, run: u64) -> Option<Halt>;
    fn report_waiting(&self, reported: &mut Option<String>);
    fn set_phase_offset(&self, offset_ns: i64);
    fn schedule(&self) -> MutexGuard<'_, StartSchedule>;
    fn push_event(&self, event: RunEvent);
    /// The leases on every part it commands, while it holds them all.
    fn held(&self) -> Option<Under>;
    /// Who else holds one of its parts: of its class or a higher one, or, with `lower`, of any.
    fn held_by(&self, lower: bool) -> Option<HeldBy>;
    fn yield_to(&self, by: &HeldBy);
    fn taken_over(&self) -> bool;
    fn waits_for(&self, skip: Option<&Skip>, shadow: bool) -> Option<String>;
    fn observe(&self) -> Result<(Observation, i64), ObserveError>;
    fn gone(&self) -> Vec<String>;
    fn recover(&self);
    fn want_leases(&self);
    fn report_held(&self, reported: &mut Vec<ParticipantId>);
    fn report_parked(&self, reported: &mut Vec<String>);
    fn pack(
        &self,
        values: &[(String, Value)],
        based_on: &[InputRange],
        snapshot_ns: i64,
    ) -> Result<Vec<Packed>, SendError>;
    /// Sends `packed` under exactly the leases `under`; `None` when they are not held now.
    fn publish(&self, packed: &[Packed], under: &Under) -> Result<Option<Vec<Sent>>, SendError>;
    fn report_clock_refusals(&self, refused: &mut Vec<ChannelId>);
}

pub(super) struct RunLoop {
    run: u64,
    end: Option<i64>,
    shadow: bool,
    refuse_held: bool,
    phase: Option<PhaseAlign>,
    recovered_at: Option<i64>,
    clock_refused: Vec<ChannelId>,
    held: Vec<ParticipantId>,
    parked: Vec<String>,
    waiting: Option<String>,
    /// The inputs were all read once, so the leases are wanted.
    warm: bool,
    /// Since when no start came, and whether the run said what it waits for.
    quiet: Option<(i64, bool)>,
    /// The inputs the last skipped start missed.
    missed: Option<Skip>,
    /// Why the last predicted chunk was dropped.
    dropping: Option<DropReason>,
}

impl RunLoop {
    pub(super) fn new(run: u64, end: Option<i64>, shadow: bool, phase: Option<PhaseAlign>) -> Self {
        Self {
            run,
            end,
            shadow,
            refuse_held: false,
            dropping: None,
            phase,
            recovered_at: None,
            clock_refused: Vec::new(),
            held: Vec::new(),
            parked: Vec::new(),
            waiting: None,
            warm: false,
            quiet: None,
            missed: None,
        }
    }

    pub(super) fn drive<P: Predictor>(
        &mut self,
        io: &impl RunIo,
        predictor: &mut P,
        now: &impl Fn() -> i64,
        mut sleep: impl FnMut(i64),
    ) -> Result<(), RunError<P::Error>> {
        loop {
            match self.step(io, predictor, now) {
                Next::Sleep(wake) => {
                    sleep(wake);
                    if let Err(err) = predictor.idle() {
                        return failed(predictor, err);
                    }
                }
                Next::Started | Next::Skipped => {}
                Next::Done(result) => return result,
            }
        }
    }

    pub(super) fn step<P: Predictor>(
        &mut self,
        io: &impl RunIo,
        predictor: &mut P,
        now: &impl Fn() -> i64,
    ) -> Next<P::Error> {
        match io.halted(self.run) {
            Some(Halt::Stopped) => return Next::Done(Ok(())),
            Some(Halt::Lost(reason)) => return Next::Done(Err(RunError::Lost(reason))),
            Some(Halt::Rebind(why)) => return Next::Done(Err(RunError::Rebind(why))),
            None => {}
        }
        // An action is valid only under the leases held before its inputs were read.
        let under = (!self.shadow).then(|| io.held()).flatten();
        let started = io.schedule().started();
        if !self.shadow {
            io.report_waiting(&mut self.waiting);
            let over = io.taken_over();
            if self.refuse_held
                && under.is_none()
                && let Some(by) = io.held_by(over)
            {
                if !(by.higher && (started || over)) {
                    return Next::Done(Err(RunError::Rebind(by.refusal())));
                }
                if !over {
                    io.yield_to(&by);
                }
            }
        }
        // The schedule runs on `local − offset`: a phase offset delays the
        // whole grid without touching the schedule.
        let off = self.phase.as_ref().map_or(0, |p| p.offset_ns);
        io.set_phase_offset(off);
        let t = now();
        if self.end.is_some_and(|end| t >= end) {
            return Next::Done(Ok(()));
        }
        let next = io.schedule().next_start(t - off) + off;
        if next > t {
            let wake = next.min(t + IDLE_SLICE_NS);
            return Next::Sleep(self.end.map_or(wake, |end| wake.min(end)));
        }
        if self.warm && !started && self.unleased(io, under.as_ref()) {
            return self.skip(io, t, off, None);
        }
        let (observation, snapshot_ns) = match io.observe() {
            Ok(observed) => observed,
            Err(ObserveError::Skipped(skip)) => {
                let reason = skip_reason(io, &skip);
                self.missed = Some(skip);
                if reason == SkipReason::WindowGap
                    && self.recovered_at.is_none_or(|at| t - at >= RECOVER_GAP_NS)
                {
                    self.recovered_at = Some(t);
                    io.recover();
                }
                return self.skip(io, t, off, Some(reason));
            }
            Err(err) => {
                warn!(%err, "start skipped");
                return self.skip(io, t, off, Some(SkipReason::Decode));
            }
        };
        self.missed = None;
        // Aligned from the first start on: before it, a start waits for no slot.
        if started && let Some(phase) = self.phase.as_mut() {
            phase.sample(&observation.meta, snapshot_ns);
        }
        self.warm = true;
        if self.unleased(io, under.as_ref()) {
            if let Some(phase) = self.phase.as_mut() {
                phase.update();
            }
            return self.skip(io, t, off, None);
        }
        self.quiet = None;
        io.schedule().start(now() - off);
        let based_on = observation.meta.based_on.clone();
        let output = predictor.predict(observation, snapshot_ns);
        let finished = io.schedule().finish(now() - off);
        if let Some(phase) = self.phase.as_mut() {
            phase.update();
        }
        if let Some(event) = finished {
            io.push_event(event);
        }
        let values = match output {
            Ok(values) => values,
            Err(err) => return Next::Done(failed(predictor, err)),
        };
        let whole = values.iter().all(|(_, value)| finite(value));
        let mut dropped = (!whole).then_some(DropReason::NotFinite);
        let packed = match io.pack(&values, &based_on, snapshot_ns) {
            Ok(packed) => packed,
            Err(_) if dropped.is_some() => Vec::new(),
            Err(err) => {
                io.schedule().sent(false);
                return Next::Done(Err(RunError::Send(err)));
            }
        };
        if dropped.is_none() && !packed.iter().all(Packed::finite) {
            dropped = Some(DropReason::NotFinite);
        }
        let mut sent = Vec::new();
        if self.shadow {
            io.schedule().shadowed();
        } else if let (None, Some(under)) = (dropped, &under) {
            match io.publish(&packed, under) {
                Ok(Some(all)) => sent = all,
                Ok(None) => dropped = Some(DropReason::LeaseChanged),
                Err(err) => {
                    io.schedule().sent(false);
                    return Next::Done(Err(RunError::Send(err)));
                }
            }
        }
        if let Some(reason) = dropped {
            io.schedule().dropped(reason);
            if self.dropping != Some(reason) {
                let why = match reason {
                    DropReason::NotFinite => "an action holds a value that is not finite",
                    DropReason::LeaseChanged => {
                        "the robot was stopped or changed hands while the model predicted"
                    }
                };
                warn!(
                    reason = reason.name(),
                    "a predicted chunk was dropped, for every part: {why}"
                );
            }
        }
        self.dropping = dropped;
        if !self.shadow {
            io.report_clock_refusals(&mut self.clock_refused);
            let mut schedule = io.schedule();
            for outcome in &sent {
                if let Sent::Seq(_) = outcome {
                    schedule.sent(true);
                }
            }
        }
        let step = Step {
            shadow: self.shadow,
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
            return Next::Done(failed(predictor, err));
        }
        Next::Started
    }
}

impl RunLoop {
    /// Whether the start lacks one of the leases it commands with (`under`). Asks for them.
    fn unleased(&mut self, io: &impl RunIo, under: Option<&Under>) -> bool {
        if self.shadow {
            return false;
        }
        io.want_leases();
        io.report_held(&mut self.held);
        io.report_parked(&mut self.parked);
        under.is_none()
    }

    /// Skips the start due at `t` for `reason` (`None`: it holds no lease), and says once what
    /// the run waits for when none came for a while.
    fn skip<E>(
        &mut self,
        io: &impl RunIo,
        t: i64,
        off: i64,
        reason: Option<SkipReason>,
    ) -> Next<E> {
        let reason = reason.unwrap_or_else(|| match io.taken_over() {
            true => SkipReason::Parked,
            false => SkipReason::NoLease,
        });
        let event = io.schedule().skip(t - off, reason);
        if let Some(event) = event {
            io.push_event(event);
        }
        let (since, said) = *self.quiet.get_or_insert((t, false));
        if !said && t - since >= QUIET_NS {
            self.quiet = Some((since, true));
            if let Some(why) = io.waits_for(self.missed.as_ref(), self.shadow) {
                warn!(
                    "the model has not predicted for {} s: {why}",
                    (t - since) / 1_000_000_000
                );
            }
        }
        Next::Skipped
    }

    /// What the run waited for as it ended, when it never predicted or had stopped to.
    fn waited(&self, io: &impl RunIo) -> Option<String> {
        let waits = !io.schedule().started() || self.quiet.is_some_and(|(_, said)| said);
        waits
            .then(|| io.waits_for(self.missed.as_ref(), self.shadow))
            .flatten()
    }
}

fn failed<P: Predictor>(predictor: &P, error: P::Error) -> Result<(), RunError<P::Error>> {
    if predictor.ended(&error) {
        Ok(())
    } else {
        Err(RunError::Predict(error))
    }
}

pub(super) fn finite(value: &Value) -> bool {
    let whole = |t: &Tensor| t.to_f64().iter().all(|v| v.is_finite());
    match value {
        Value::Tensor(tensor) => whole(tensor),
        Value::Dict(fields) => fields.iter().all(|(_, tensor)| whole(tensor)),
        Value::Text(_) => true,
    }
}

fn skip_reason(io: &impl RunIo, skip: &Skip) -> SkipReason {
    let reason = skip.reason();
    if reason == SkipReason::WindowGap {
        return reason;
    }
    let gone = io.gone();
    if skip
        .waiting
        .iter()
        .chain(&skip.stale)
        .any(|e| gone.contains(e))
    {
        SkipReason::PublisherGone
    } else {
        reason
    }
}

impl RunIo for Controller {
    fn halted(&self, run: u64) -> Option<Halt> {
        if self.stop.load(Ordering::Relaxed) || self.runs.load(Ordering::Relaxed) != run {
            return Some(Halt::Stopped);
        }
        if let Some(reason) = self.lost() {
            return Some(Halt::Lost(reason));
        }
        self.rebinder.sources().failed.clone().map(Halt::Rebind)
    }

    fn report_waiting(&self, reported: &mut Option<String>) {
        Controller::report_waiting(self, reported);
    }

    fn set_phase_offset(&self, offset_ns: i64) {
        self.phase_offset_ns.store(offset_ns, Ordering::Relaxed);
    }

    fn schedule(&self) -> MutexGuard<'_, StartSchedule> {
        Controller::schedule(self)
    }

    fn push_event(&self, event: RunEvent) {
        push_event(&self.events, event);
    }

    fn held(&self) -> Option<Under> {
        self.under()
    }

    fn held_by(&self, lower: bool) -> Option<HeldBy> {
        self.leases.held_by(&self.participant, lower)
    }

    fn yield_to(&self, by: &HeldBy) {
        self.leases.yield_to(&self.participant, &by.lease);
    }

    fn taken_over(&self) -> bool {
        self.leases.taken_over()
    }

    fn waits_for(&self, skip: Option<&Skip>, shadow: bool) -> Option<String> {
        Controller::waits_for(self, skip, shadow)
    }

    fn observe(&self) -> Result<(Observation, i64), ObserveError> {
        Controller::observe(self)
    }

    fn gone(&self) -> Vec<String> {
        let sources = self.rebinder.sources();
        sources.gone.iter().map(|g| g.entry.clone()).collect()
    }

    fn recover(&self) {
        let bound = self.rebinder.bound();
        match self
            .runtime
            .block_on(bound.inputs.recover(&self.participant))
        {
            Ok(n) => debug!(samples = n, "window gap recovery"),
            Err(err) => warn!(%err, "window gap recovery failed"),
        }
    }

    fn want_leases(&self) {
        Controller::want_leases(self);
    }

    fn report_held(&self, reported: &mut Vec<ParticipantId>) {
        Controller::report_held(self, reported);
    }

    fn report_parked(&self, reported: &mut Vec<String>) {
        Controller::report_parked(self, reported);
    }

    fn pack(
        &self,
        values: &[(String, Value)],
        based_on: &[InputRange],
        snapshot_ns: i64,
    ) -> Result<Vec<Packed>, SendError> {
        Controller::pack(self, values, based_on, snapshot_ns)
    }

    fn publish(&self, packed: &[Packed], under: &Under) -> Result<Option<Vec<Sent>>, SendError> {
        if self.under().as_ref() != Some(under) {
            return Ok(None);
        }
        Controller::publish(self, packed, Some(under)).map(Some)
    }

    fn report_clock_refusals(&self, refused: &mut Vec<ChannelId>) {
        Controller::report_clock_refusals(self, refused);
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
        let auto = config.resume == Resume::Auto;
        self.leases.auto_resume.store(auto, Ordering::Relaxed);
        if auto {
            self.resume();
        }
        let wall = self
            .participant
            .authority_view()
            .with(|v| v.is_none_or(|v| v.clock_mode == ClockMode::Wall));
        let phase = if wall {
            PhaseAlign::for_binding(&self.binding())
        } else {
            None
        };
        let shadow = config.mode == RunMode::Shadow;
        if shadow {
            self.give_back();
        }
        let mut state = RunLoop::new(run, end, shadow, phase);
        state.refuse_held = config.refuse_held;
        self.leases.begin_run(now());
        let result = state.drive(self, predictor, &now, |wake| sleep_until(now, wake));
        self.leases.end_run(now());
        *self.waited.lock().unwrap_or_else(PoisonError::into_inner) = state.waited(self);
        self.leases.want.store(false, Ordering::Relaxed);
        self.leases.auto_resume.store(false, Ordering::Relaxed);
        if config.hand_back && result.is_ok() {
            if let Err(err) = self.runtime.block_on(self.hand_back()) {
                warn!(%err, "handing the run's parts back failed");
            }
        } else {
            self.give_back();
        }
        result
    }

    /// Gives every part back to whoever this controller took it from, and the others freely,
    /// whatever a [`Self::run`] in progress is doing: with [`Self::stop`] before it, that run
    /// commands nothing more.
    ///
    /// # Errors
    ///
    /// The host could not be asked. The leases then lapse.
    pub async fn hand_back(&self) -> Result<(), SessionError> {
        self.leases.hand_back_each(&self.participant).await
    }

    fn give_back(&self) {
        if let Err(err) = self.runtime.block_on(self.release()) {
            warn!(%err, "releasing the run's leases failed");
        }
    }

    fn schedule(&self) -> MutexGuard<'_, StartSchedule> {
        self.schedule
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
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
        let parked = self
            .leases
            .over()
            .total_ns(self.participant.clock().now_ns());
        stats.parked = Duration::from_nanos(parked.unsigned_abs());
        stats
    }

    /// What the last run waited for as it ended, when it never predicted or had stopped to: an
    /// input, whoever holds the robot, a robot not armed.
    pub fn waited_for(&self) -> Option<String> {
        let waited = self.waited.lock().unwrap_or_else(PoisonError::into_inner);
        waited.clone()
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

#[cfg(test)]
mod tests;
