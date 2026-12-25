use std::sync::atomic::{AtomicI64, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::wire::{
    AuthoritySnapshot, ChunkTiming, ClockRefusal, Command, CtlError, CtlStatus, Epoch, Mode,
    ParticipantId, Reason, ReasonCode,
};
use tokio::sync::{mpsc, watch};
use tokio_util::sync::CancellationToken;
use tracing::warn;

use crate::edge::{EdgeCore, Rejection};
use crate::error::SessionError;
use crate::participant::{Participant, Shared, lock};

#[derive(Debug, Default)]
pub struct EdgeReport {
    last_accepted: AtomicU64,
    last_applied: AtomicU64,
    queue_depth: AtomicU32,
    /// In `Rejection::ALL` order.
    rejected: [AtomicU64; Rejection::ALL.len()],
    clock_refused: Mutex<Vec<ClockRefusal>>,
    accepted: AtomicU64,
    timing: Mutex<Vec<ChunkTiming>>,
}

impl EdgeReport {
    pub fn set_accepted(&self, seq: u64) {
        self.last_accepted.store(seq, Ordering::Relaxed);
        self.accepted.fetch_add(1, Ordering::Relaxed);
    }

    pub fn accepted(&self) -> u64 {
        self.accepted.load(Ordering::Relaxed)
    }

    pub fn set_timing(&self, edge: &EdgeCore) {
        let mut timing = lock(&self.timing);
        for member in edge.timing() {
            match timing.iter_mut().find(|t| t.channel == member.channel) {
                Some(held) => *held = *member,
                None => timing.push(*member),
            }
        }
    }

    pub fn timing(&self) -> Vec<ChunkTiming> {
        lock(&self.timing).clone()
    }

    pub fn set_applied(&self, seq: u64) {
        self.last_applied.store(seq, Ordering::Relaxed);
    }

    pub fn set_queue_depth(&self, depth: usize) {
        self.queue_depth
            .store(u32::try_from(depth).unwrap_or(u32::MAX), Ordering::Relaxed);
    }

    pub fn count_rejection(&self, reason: Rejection) {
        self.rejected[reason.index()].fetch_add(1, Ordering::Relaxed);
    }

    pub fn rejected(&self) -> Vec<(Rejection, u64)> {
        Rejection::ALL
            .iter()
            .map(|r| (*r, self.rejected[r.index()].load(Ordering::Relaxed)))
            .filter(|(_, n)| *n > 0)
            .collect()
    }

    pub fn set_clock_refused(&self, edge: &EdgeCore) {
        let mut refused = lock(&self.clock_refused);
        refused.retain(|r| !edge.parts().any(|p| p.channel == r.channel));
        refused.extend(edge.clock_refused().cloned());
    }

    pub fn clock_refused(&self) -> Vec<ClockRefusal> {
        lock(&self.clock_refused).clone()
    }

    /// Last accepted, last applied, queue depth.
    pub fn get(&self) -> (u64, u64, u32) {
        (
            self.last_accepted.load(Ordering::Relaxed),
            self.last_applied.load(Ordering::Relaxed),
            self.queue_depth.load(Ordering::Relaxed),
        )
    }
}

#[derive(Clone, Debug)]
pub struct AuthorityView {
    pub(super) rx: watch::Receiver<Option<AuthoritySnapshot>>,
    pub(super) observed_local_ns: Arc<AtomicI64>,
    pub(super) epoch: Arc<AtomicU64>,
}

impl AuthorityView {
    pub fn with<R>(&self, f: impl FnOnce(Option<&AuthoritySnapshot>) -> R) -> R {
        f(self.rx.borrow().as_ref())
    }

    pub fn current(&self) -> Option<AuthoritySnapshot> {
        self.rx.borrow().clone()
    }

    pub fn observed_local_ns(&self) -> i64 {
        self.observed_local_ns.load(Ordering::Relaxed)
    }

    pub fn epoch(&self) -> Epoch {
        Epoch(self.epoch.load(Ordering::Relaxed))
    }

    pub fn subscribe(&self) -> watch::Receiver<Option<AuthoritySnapshot>> {
        self.rx.clone()
    }

    pub fn manual() -> (ManualView, Self) {
        let (tx, rx) = watch::channel(None);
        let observed_local_ns = Arc::new(AtomicI64::new(0));
        let epoch = Arc::new(AtomicU64::new(0));
        (
            ManualView {
                tx,
                observed_local_ns: observed_local_ns.clone(),
                epoch: epoch.clone(),
            },
            Self {
                rx,
                observed_local_ns,
                epoch,
            },
        )
    }
}

#[derive(Debug)]
pub struct ManualView {
    tx: watch::Sender<Option<AuthoritySnapshot>>,
    observed_local_ns: Arc<AtomicI64>,
    epoch: Arc<AtomicU64>,
}

impl ManualView {
    pub fn set(&self, snapshot: AuthoritySnapshot, local_ns: i64) {
        self.observed_local_ns.store(local_ns, Ordering::Relaxed);
        self.epoch.store(snapshot.epoch.0, Ordering::Relaxed);
        self.tx.send_replace(Some(snapshot));
    }
}

#[derive(Debug, Default)]
struct Stops {
    own: Option<Reason>,
    members: Option<Reason>,
    latches: u64,
    last: Reason,
}

impl Stops {
    fn latch(&mut self, reason: Reason) {
        self.latches += 1;
        self.last = reason.clone();
        if reason.code == ReasonCode::EstopSignal {
            self.members = Some(reason);
        } else {
            self.own = Some(reason);
        }
    }

    fn reason(&self) -> Option<&Reason> {
        self.own.as_ref().or(self.members.as_ref())
    }
}

/// The program's own stop goes with it into any session; a member's stays in its session.
#[derive(Debug, Default)]
pub(crate) struct LocalLatch(Mutex<Stops>);

impl LocalLatch {
    pub(crate) fn latch(&self, reason: Reason) -> u64 {
        let mut stops = lock(&self.0);
        stops.latch(reason);
        stops.latches
    }

    pub(crate) fn own(&self) -> Option<Reason> {
        lock(&self.0).own.clone()
    }

    pub(crate) fn take_own(&self) -> Option<Reason> {
        lock(&self.0).own.take()
    }

    fn clear(&self) -> (u64, Reason) {
        let mut stops = lock(&self.0);
        stops.own = None;
        stops.members = None;
        (stops.latches, stops.last.clone())
    }

    /// How often it latched, whether it is latched, and why it is or was last.
    pub(crate) fn now(&self) -> (u64, bool, ReasonCode) {
        let stops = lock(&self.0);
        (stops.latches, stops.reason().is_some(), stops.last.code)
    }

    /// How often it latched, and why it is latched, while it is.
    pub(super) fn held(&self) -> (u64, Option<Reason>) {
        let stops = lock(&self.0);
        (stops.latches, stops.reason().cloned())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Report {
    /// The robot fell back on its own.
    Safe {
        epoch: Epoch,
        code: ReasonCode,
        reason: String,
    },
    /// Its `seq`th; `origin` is the member whose signal it was.
    Estop {
        reason: String,
        seq: u64,
        code: ReasonCode,
        origin: Option<ParticipantId>,
        /// On this process's clock.
        at_ns: i64,
    },
    /// After `after` latches, the last for `reason`: its `id`th clear.
    Clear { after: u64, reason: Reason, id: u64 },
}

/// The newest clear answered. `Err(None)`: the host forgot this participant first.
pub(super) type Cleared = Option<(u64, Result<(), Option<CtlError>>)>;

#[derive(Debug)]
pub struct ClearAnswer {
    id: u64,
    answers: watch::Receiver<Cleared>,
}

impl ClearAnswer {
    /// Waits as long as the host is silent: give it a timeout. No stop to clear counts as cleared.
    pub async fn wait(mut self) -> Result<(), SessionError> {
        let answered = |a: &Cleared| a.as_ref().is_some_and(|(id, _)| *id >= self.id);
        let answer = self.answers.wait_for(answered).await;
        match answer.as_deref() {
            Ok(Some((_, Ok(())))) => Ok(()),
            Ok(Some((_, Err(Some(refusal))))) => Err(SessionError::Rejected(refusal.clone())),
            _ => Err(SessionError::Closed),
        }
    }
}

impl Report {
    pub(super) fn estop(reason: &Reason, seq: u64) -> Self {
        let origin = (reason.code == ReasonCode::EstopSignal)
            .then(|| ParticipantId::new(&reason.by).ok())
            .flatten();
        Self::Estop {
            reason: reason.detail.clone(),
            seq,
            code: reason.code,
            origin,
            at_ns: reason.at_ns,
        }
    }
}

#[derive(Debug, Default)]
struct StopOrder {
    /// The latches the host knows of.
    estops: u64,
}

impl StopOrder {
    fn plan(&mut self, report: Report) -> Vec<Report> {
        match report {
            Report::Estop { seq, .. } if seq <= self.estops => Vec::new(),
            Report::Estop {
                reason,
                seq,
                code,
                origin,
                at_ns,
            } => {
                self.estops = seq;
                vec![Report::Estop {
                    reason,
                    seq,
                    code,
                    origin,
                    at_ns,
                }]
            }
            Report::Clear { after, reason, id } if after > self.estops => {
                self.estops = after;
                vec![
                    Report::estop(&reason, after),
                    Report::Clear { after, reason, id },
                ]
            }
            other => vec![other],
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Attempt {
    /// The host answered, or refused it, authenticated.
    Done,
    /// Under the same request id.
    Retry,
    /// Its outcome is unknown: under a new request id.
    Anew,
}

impl Attempt {
    fn of(result: &Result<(), SessionError>, ended: bool) -> Self {
        match result {
            Err(SessionError::Rejected(err)) if err.status == CtlStatus::Expired => Self::Anew,
            Ok(()) | Err(SessionError::Rejected(_)) => Self::Done,
            Err(SessionError::Unverified(_)) if ended => Self::Done,
            Err(_) => Self::Retry,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SafeReporter {
    tx: mpsc::UnboundedSender<Report>,
}

impl SafeReporter {
    pub fn report(&self, epoch: Epoch, code: ReasonCode, reason: impl Into<String>) {
        let _ = self.tx.send(Report::Safe {
            epoch,
            code,
            reason: reason.into(),
        });
    }
}

impl Participant {
    pub fn edge_report(&self) -> Arc<EdgeReport> {
        self.shared.edge.clone()
    }

    /// Never blocks: sent every 100 ms until the host is SAFE or ESTOP at `epoch` or later.
    pub fn report_safe(&self, epoch: Epoch, code: ReasonCode, reason: impl Into<String>) {
        self.safe_reporter().report(epoch, code, reason);
    }

    /// From any thread, with no network: every edge of this process stops at its next tick.
    pub fn latch_estop(&self, reason: impl Into<String>) {
        self.shared.latch(Reason {
            code: ReasonCode::EstopLocal,
            by: self.shared.id.to_string(),
            detail: reason.into(),
            at_ns: self.shared.clock.now_ns(),
            ..Reason::default()
        });
    }

    /// Nothing on the wire clears it. The session stays in ESTOP until it is disarmed and armed.
    pub fn clear_estop(&self) -> ClearAnswer {
        let (after, reason) = self.shared.estop.clear();
        let answers = self.shared.cleared.subscribe();
        // Held until the report is queued: answers come in the ids' order.
        let mut clears = super::lock(&self.shared.clears);
        *clears += 1;
        let id = *clears;
        let _ = self
            .shared
            .reports
            .send(Report::Clear { after, reason, id });
        ClearAnswer { id, answers }
    }

    pub fn estop_latched(&self) -> bool {
        self.shared.estop.now().1
    }

    /// Takes what the program stopped `earlier` with, which keeps it only while it is still open.
    pub(crate) fn take_over_stop(&self, earlier: &LocalLatch, open: bool) {
        if std::ptr::eq(earlier, &*self.shared.estop) {
            // One pressed on the earlier robot since this one attached went out under its keys.
            if let (seq, Some(reason)) = earlier.held() {
                let _ = self.shared.reports.send(Report::estop(&reason, seq));
            }
            return;
        }
        let stop = if open {
            earlier.own()
        } else {
            earlier.take_own()
        };
        if let Some(reason) = stop.filter(|_| self.shared.estop.own().is_none()) {
            self.shared.latch(reason);
        }
    }

    pub(crate) fn estop_latch(&self) -> Arc<LocalLatch> {
        self.shared.estop.clone()
    }

    pub fn safe_reporter(&self) -> SafeReporter {
        SafeReporter {
            tx: self.shared.reports.clone(),
        }
    }
}

pub(super) const SAFE_RETRY: Duration = Duration::from_millis(100);

pub(super) async fn report_stops(
    shared: Arc<Shared>,
    mut reports: mpsc::UnboundedReceiver<Report>,
    estops: u64,
    cancel: CancellationToken,
) {
    let mut order = StopOrder { estops };
    loop {
        let report = tokio::select! {
            () = cancel.cancelled() => return,
            report = reports.recv() => match report {
                Some(report) => report,
                None => return,
            },
        };
        for report in order.plan(report) {
            if !send_stop(&shared, &report, &cancel).await {
                return;
            }
        }
    }
}

fn answer_clear(shared: &Shared, id: u64, result: &Result<(), SessionError>) {
    let answer = match result {
        Ok(()) => Ok(()),
        // Nothing was latched there.
        Err(SessionError::Rejected(err)) if err.status == CtlStatus::InvalidTransition => Ok(()),
        Err(SessionError::Rejected(err)) => {
            warn!(participant = %shared.id, %err, "the host refused to clear the e-stop");
            Err(Some(err.clone()))
        }
        Err(_) => Err(None),
    };
    shared.cleared.send_replace(Some((id, answer)));
}

async fn send_stop(shared: &Shared, report: &Report, cancel: &CancellationToken) -> bool {
    let mut request_id = None;
    loop {
        let command = match &report {
            Report::Safe {
                epoch,
                code,
                reason,
            } => {
                let (now, mode) = shared.epoch_and_mode();
                if now >= epoch.0 && matches!(mode, Mode::Safe | Mode::Estop) {
                    return true;
                }
                Command::EnterSafe {
                    reason: reason.clone(),
                    code: *code,
                }
            }
            Report::Estop {
                reason,
                code,
                origin,
                at_ns,
                ..
            } => Command::Estop {
                reason: reason.clone(),
                code: *code,
                origin: origin.clone(),
                at_ns: *at_ns,
            },
            Report::Clear { .. } => Command::Clear,
        };
        let (id, reply) = shared.call(request_id, &command).await;
        request_id = id;
        let result = reply.and_then(|reply| reply.result.map_err(SessionError::Rejected));
        match Attempt::of(&result, shared.generation_ended()) {
            Attempt::Done => {
                if let Report::Clear { id, .. } = report {
                    answer_clear(shared, *id, &result);
                }
                return true;
            }
            Attempt::Anew => request_id = None,
            Attempt::Retry => {
                if let Err(err) = &result {
                    warn!(participant = %shared.id, %err, ?report, "stop report unanswered; retrying");
                }
                tokio::select! {
                    () = cancel.cancelled() => return false,
                    () = tokio::time::sleep(SAFE_RETRY) => {}
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_reports_keep_estop_before_clear_and_retry_through_spoofed_refusals() {
        let latch = Reason {
            code: ReasonCode::EstopSignal,
            by: "eye".into(),
            detail: "button".into(),
            ..Reason::default()
        };
        let estop = |seq| Report::estop(&latch, seq);
        let clear = |after| Report::Clear {
            after,
            reason: latch.clone(),
            id: after,
        };
        let mut order = StopOrder::default();
        let sent: Vec<Report> = [clear(1), estop(1), estop(2), clear(2)]
            .into_iter()
            .flat_map(|r| order.plan(r))
            .collect();
        assert!(
            matches!(&sent[0], Report::Estop {
                reason,
                code: ReasonCode::EstopSignal,
                origin: Some(by),
                ..
            } if reason == "button" && by.as_str() == "eye"),
            "{sent:?}"
        );
        let kinds: Vec<&str> = sent
            .iter()
            .map(|r| match r {
                Report::Estop { .. } => "estop",
                Report::Clear { .. } => "clear",
                Report::Safe { .. } => "safe",
            })
            .collect();
        assert_eq!(kinds, ["estop", "clear", "estop", "clear"]);

        let spoofed = Err(SessionError::Unverified(CtlError::new(
            CtlStatus::Unauthenticated,
            "spoofed",
        )));
        assert_eq!(Attempt::of(&spoofed, false), Attempt::Retry);
        assert_eq!(
            Attempt::of(&Err(SessionError::NoReply(Duration::ZERO)), false),
            Attempt::Retry
        );
        assert_eq!(Attempt::of(&Ok(()), false), Attempt::Done);
        let refused = |status| Err(SessionError::Rejected(CtlError::new(status, "")));
        for status in [CtlStatus::InvalidTransition, CtlStatus::Unauthenticated] {
            assert_eq!(Attempt::of(&refused(status), false), Attempt::Done);
        }
        assert_eq!(
            Attempt::of(&refused(CtlStatus::Expired), false),
            Attempt::Anew
        );
        assert_eq!(Attempt::of(&spoofed, true), Attempt::Done);
    }
    fn edge(robot: &str, channel: u32) -> EdgeCore {
        let me = ParticipantId::new(robot).expect("id");
        let mut part = crate::spec::normalise(
            &me,
            crate::wire::version::SPEC_VERSION,
            r#"{"arm": {"kind": "joints", "count": 2, "hz": 100, "command": "position", "safe": "stop"}}"#,
        )
        .expect("part")
        .remove(0);
        part.channel = crate::wire::ChannelId(channel);
        part.applied_channel = Some(crate::wire::ChannelId(channel + 1));
        EdgeCore::new(vec![part], me, crate::edge::EdgeConfig::default()).expect("edge")
    }

    fn refusal(channel: u32) -> ClockRefusal {
        ClockRefusal {
            channel: crate::wire::ChannelId(channel),
            participant: ParticipantId::new("ctl").expect("id"),
            error_ns: 2,
            bound_ns: 1,
        }
    }

    #[test]
    fn an_edges_report_replaces_its_own_parts_entries_and_keeps_the_other_edges() {
        let report = EdgeReport::default();
        assert!(report.timing().is_empty());
        report.set_timing(&edge("robot", 1));
        report.set_timing(&edge("robot", 1));
        report.set_timing(&edge("robot", 3));
        let channels: Vec<u32> = report.timing().iter().map(|t| t.channel.0).collect();
        assert_eq!(channels, [1, 3]);

        lock(&report.clock_refused).extend([refusal(1), refusal(3)]);
        report.set_clock_refused(&edge("robot", 1));
        assert_eq!(report.clock_refused(), [refusal(3)]);
    }

    #[test]
    fn a_manual_view_serves_the_snapshot_last_set() {
        let (feed, view) = AuthorityView::manual();
        assert_eq!(view.current(), None);
        let mut snapshot = crate::authority::Authority::new(
            crate::wire::SessionId::new(),
            crate::authority::AuthorityConfig::default(),
        )
        .snapshot(Vec::new(), 0);
        snapshot.epoch = Epoch(4);
        feed.set(snapshot.clone(), 7);
        assert_eq!(view.current(), Some(snapshot));
        assert_eq!((view.epoch(), view.observed_local_ns()), (Epoch(4), 7));
    }

    #[test]
    fn every_local_latch_is_counted_and_a_clear_keeps_the_count() {
        let latch = LocalLatch::default();
        assert_eq!(latch.now().0, 0);
        latch.latch(Reason::default());
        latch.clear();
        latch.latch(Reason::default());
        assert_eq!(latch.now().0, 2);
        latch.clear();
        let (latches, latched, _) = latch.now();
        assert_eq!((latches, latched), (2, false));
    }

    #[test]
    fn a_programs_own_stop_can_go_elsewhere_and_a_members_stays() {
        let stop = |code| Reason {
            code,
            ..Reason::default()
        };
        let latch = LocalLatch::default();
        latch.latch(stop(ReasonCode::EstopSignal));
        assert_eq!(latch.own(), None);
        latch.latch(stop(ReasonCode::EstopLocal));
        assert_eq!(latch.take_own(), Some(stop(ReasonCode::EstopLocal)));
        assert_eq!(latch.held(), (2, Some(stop(ReasonCode::EstopSignal))));
        latch.clear();
        assert_eq!(latch.held(), (2, None));
    }
}
