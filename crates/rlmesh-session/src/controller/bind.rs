use std::collections::{BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::spec::{BindError, ControllerSpec, RunOptions};
use crate::wire::{AuthoritySnapshot, ParticipantId, RobotClock, RunCounters};
use tokio_util::sync::CancellationToken;
use tracing::warn;

use crate::cache::Inputs;
use crate::error::SessionError;
use crate::participant::Participant;
use crate::report::run_counters;
use crate::schedule::StartSchedule;

use super::leases::{Leases, keep_leases};
use super::rebind::{Bound, Rebinder, Sources, watch_sources};
use super::run::watch_pending;
use super::{Controller, ControllerConfig};

const BIND_NOTICE_AFTER: Duration = Duration::from_secs(3);

struct BindWait<'p> {
    controller: &'p ParticipantId,
    notice_at: tokio::time::Instant,
    said: Option<String>,
}

enum WaitEnd {
    Closed,
    TimedOut,
}

impl WaitEnd {
    fn into_error(self, timeout: Duration, waiting: &str) -> SessionError {
        match self {
            Self::Closed => SessionError::Closed,
            Self::TimedOut => SessionError::Timeout(timeout, waiting.to_string()),
        }
    }
}

impl<'p> BindWait<'p> {
    fn new(controller: &'p ParticipantId) -> Self {
        Self {
            controller,
            notice_at: tokio::time::Instant::now() + BIND_NOTICE_AFTER,
            said: None,
        }
    }

    async fn next(
        &mut self,
        view: &mut tokio::sync::watch::Receiver<Option<AuthoritySnapshot>>,
        deadline: tokio::time::Instant,
        waiting: &str,
    ) -> Result<(), WaitEnd> {
        loop {
            let due = tokio::time::Instant::now() >= self.notice_at;
            if due && self.said.as_deref() != Some(waiting) {
                warn!(controller = %self.controller, "waiting for {waiting}");
                self.said = Some(waiting.to_string());
            }
            let until = if due {
                deadline
            } else {
                deadline.min(self.notice_at)
            };
            match tokio::time::timeout_at(until, view.changed()).await {
                Ok(Ok(())) => return Ok(()),
                Ok(Err(_)) => return Err(WaitEnd::Closed),
                Err(_) if until >= deadline => return Err(WaitEnd::TimedOut),
                Err(_) => {}
            }
        }
    }
}

/// Why a controller could not bind.
#[derive(Debug, thiserror::Error)]
pub enum ControllerError {
    /// The binder refused (every problem) or the options do not fit.
    #[error(transparent)]
    Bind(#[from] BindError),
    /// The session failed.
    #[error(transparent)]
    Session(#[from] SessionError),
    /// The binding's one robot runs on the lockstep clock: it steps only
    /// when driven, so it is run through its lockstep exchange, not this
    /// controller (`rlmesh::realtime::bind` does).
    #[error(
        "robot {0} runs in lockstep: it steps only when driven, so this controller \
         cannot run it (rlmesh::realtime::bind runs a controller on either clock)"
    )]
    Lockstep(ParticipantId),
}

const LOCKSTEP_PROBE: Duration = Duration::from_millis(500);

pub(crate) async fn serves_lockstep(participant: &Participant, key: &str) -> bool {
    let Ok(replies) = participant
        .transport()
        .control()
        .get(key)
        .timeout(LOCKSTEP_PROBE)
        .await
    else {
        return false;
    };
    replies.recv_async().await.is_ok()
}

fn lone_lockstep_robot(
    participant: &Participant,
    robot: Option<&ParticipantId>,
) -> Option<ParticipantId> {
    let view = participant.authority()?;
    let target = match robot {
        Some(robot) => robot.clone(),
        None => {
            let me = participant.id();
            let owners: BTreeSet<&ParticipantId> = view
                .parts
                .iter()
                .map(|p| &p.owner)
                .filter(|owner| *owner != me)
                .collect();
            let [only] = owners.into_iter().collect::<Vec<_>>()[..] else {
                return None;
            };
            only.clone()
        }
    };
    (view.clock_of(&target) == Some(RobotClock::Lockstep)).then_some(target)
}

fn lockstep_robot(
    participant: &Participant,
    robots: &BTreeSet<&ParticipantId>,
) -> Result<Option<ParticipantId>, BindError> {
    let view = participant.authority();
    let clock = |robot: &ParticipantId| view.as_ref().and_then(|v| v.clock_of(robot));
    let lockstep: Vec<&ParticipantId> = robots
        .iter()
        .copied()
        .filter(|robot| clock(robot) == Some(RobotClock::Lockstep))
        .collect();
    match (lockstep.as_slice(), robots.len()) {
        ([], _) => Ok(None),
        ([robot], 1) => Ok(Some((*robot).clone())),
        _ => {
            let names = |set: Vec<&ParticipantId>| {
                set.iter()
                    .map(|r| r.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            Err(BindError::Options(format!(
                "the controller binds robots {}, and {} runs in lockstep: a controller runs one \
                 lockstep robot at a time, alone; bind it to that robot only",
                names(robots.iter().copied().collect()),
                names(lockstep),
            )))
        }
    }
}

impl Controller {
    /// Waits for `robot`'s parts, binds `spec` to them, declares the
    /// binding and opens its inputs. Call it on a Tokio runtime: the
    /// controller's background tasks run there.
    ///
    /// # Errors
    ///
    /// Only a robot that has not appeared yet is waited for
    /// ([`SessionError::Timeout`] naming it, past the bind timeout); any other
    /// refusal returns at once.
    pub async fn bind(
        participant: Arc<Participant>,
        spec: &ControllerSpec,
        options: &RunOptions,
        config: ControllerConfig,
    ) -> Result<Self, ControllerError> {
        crate::spec::bind::refuse_regardless(spec, options)?;
        let robot: Option<ParticipantId> = options.robot.clone();
        let me = participant.id().clone();
        let deadline = crate::clock::deadline_after(config.bind_timeout);
        let first = match &robot {
            Some(r) => format!("robot {r} to declare its parts"),
            None => crate::spec::bind::waiting_before_any(spec, options)
                .unwrap_or_else(|| "a robot to declare its parts".to_string()),
        };
        let mut view = participant.watch();
        let mut waits = BindWait::new(&me);
        let appeared = |view: &Option<AuthoritySnapshot>| {
            view.as_ref().is_some_and(|view| {
                view.parts
                    .iter()
                    .any(|p| p.owner != me && robot.as_ref().is_none_or(|r| &p.owner == r))
            })
        };
        while !appeared(&view.borrow_and_update()) {
            waits
                .next(&mut view, deadline, &first)
                .await
                .map_err(|e| e.into_error(config.bind_timeout, &first))?;
        }
        if let Some(lockstep) = robot
            .as_ref()
            .and_then(|robot| lone_lockstep_robot(&participant, Some(robot)))
        {
            return Err(ControllerError::Lockstep(lockstep));
        }
        let binding = loop {
            match participant.bind(spec, options) {
                Ok(binding) => break binding,
                Err(err) => {
                    let Some(waiting) = err.waiting_for() else {
                        if let Some(lockstep) = lone_lockstep_robot(&participant, None) {
                            return Err(ControllerError::Lockstep(lockstep));
                        }
                        return Err(err.into());
                    };
                    waits
                        .next(&mut view, deadline, &waiting)
                        .await
                        .map_err(|e| e.into_error(config.bind_timeout, &waiting))?;
                }
            }
        };
        let robots: BTreeSet<&ParticipantId> = binding
            .inputs
            .iter()
            .filter_map(|r| r.part.as_ref())
            .chain(binding.actions.iter().filter_map(|r| r.part.as_ref()))
            .map(|p| &p.owner)
            .collect();
        if let Some(lockstep) = lockstep_robot(&participant, &robots)? {
            return Err(ControllerError::Lockstep(lockstep));
        }
        participant.declare_bound(&binding).await?;
        let inputs = Inputs::open(&participant, &binding).await?;
        let rebinder = Arc::new(Rebinder {
            spec: spec.clone(),
            options: options.clone(),
            retry_for: config.bind_timeout,
            fixed_parts: config.fixed_parts,
            bound: Mutex::new(Arc::new(Bound {
                binding: Arc::new(binding.clone()),
                inputs,
            })),
            sources: Mutex::new(Sources::default()),
        });
        rebinder.settle(&participant);
        let events = Arc::new(Mutex::new(VecDeque::new()));
        let leases = Arc::new(Leases::new(
            participant.id(),
            &binding.channels(),
            config.lease_ttl,
            events.clone(),
        ));
        let schedule = Arc::new(Mutex::new(StartSchedule::new(binding.replan_hz)));
        participant.set_run_source(Some({
            let schedule = schedule.clone();
            Arc::new(move |now_ns| {
                schedule.lock().map_or_else(
                    |_| RunCounters::default(),
                    |s| run_counters(&s.stats(), s.pending(now_ns)),
                )
            })
        }));
        let cancel = CancellationToken::new();
        let tasks = vec![
            tokio::spawn(keep_leases(
                participant.clone(),
                leases.clone(),
                config.lease_retry,
                cancel.clone(),
            )),
            tokio::spawn(watch_pending(
                participant.clone(),
                schedule.clone(),
                events.clone(),
                config.pending_after,
                cancel.clone(),
            )),
            tokio::spawn(watch_sources(
                participant.clone(),
                rebinder.clone(),
                leases.clone(),
                events.clone(),
                cancel.clone(),
            )),
        ];
        Ok(Self {
            participant,
            rebinder,
            leases,
            schedule,
            events,
            runtime: tokio::runtime::Handle::current(),
            wait_timeout: config.bind_timeout,
            stop: AtomicBool::new(false),
            waited: Mutex::default(),
            phase_offset_ns: AtomicI64::new(0),
            runs: AtomicU64::new(0),
            cancel,
            tasks,
        })
    }

    /// Gives the leases back, stops the background tasks and hands the
    /// participant back (to detach it).
    pub async fn close(mut self) -> Arc<Participant> {
        self.leases.want.store(false, Ordering::Relaxed);
        if let Err(err) = self.leases.release(&self.participant).await {
            warn!(%err, "releasing the leases on close failed");
        }
        self.cancel.cancel();
        for task in self.tasks.drain(..) {
            let _ = task.await;
        }
        self.participant.clone()
    }
}
