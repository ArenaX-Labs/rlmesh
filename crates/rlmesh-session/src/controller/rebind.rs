use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use crate::spec::selector::Selector;
use crate::spec::{Binding, ControllerSpec, RunOptions};
use crate::wire::{AuthoritySnapshot, ChannelId, CtlStatus, PartSpec, ParticipantId};
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use crate::cache::Inputs;
use crate::error::SessionError;
use crate::participant::Participant;
use crate::schedule::{RunEvent, SkipReason};

use super::leases::Leases;
use super::status::push_event;

pub(super) struct Bound {
    pub(super) binding: Arc<Binding>,
    pub(super) inputs: Inputs,
}

#[derive(Clone, Debug, PartialEq)]
struct Source {
    present: bool,
    generation: u32,
    parts: Vec<(String, ChannelId)>,
}

impl Source {
    fn of(view: &AuthoritySnapshot, robot: &ParticipantId) -> Option<Self> {
        let info = view.participant(robot);
        let parts: Vec<(String, ChannelId)> = view
            .parts
            .iter()
            .filter(|p| &p.owner == robot)
            .map(|p| (p.path.to_string(), p.channel))
            .collect();
        if info.is_none() && parts.is_empty() {
            return None;
        }
        Some(Self {
            present: info.is_some_and(|i| i.present),
            generation: info.map_or(0, |i| i.generation),
            parts,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Gone {
    pub(super) entry: String,
    part: String,
    why: String,
}

#[derive(Default)]
pub(super) struct Sources {
    seen: BTreeMap<ParticipantId, Option<Source>>,
    pub(super) gone: Vec<Gone>,
    pub(super) failed: Option<String>,
    retrying_since_ns: Option<i64>,
}

impl Sources {
    fn rebound(&mut self, seen: BTreeMap<ParticipantId, Option<Source>>) {
        self.seen = seen;
        self.retrying_since_ns = None;
    }

    fn fail(
        &mut self,
        failed: Failed,
        now_ns: i64,
        retry_for: Duration,
        controller: &str,
    ) -> Option<SessionError> {
        let why = match failed {
            Failed::Stands(why) => why,
            Failed::Transient(err) => {
                let since = *self.retrying_since_ns.get_or_insert(now_ns);
                let bound = i64::try_from(retry_for.as_nanos()).ok();
                if bound.is_none_or(|bound| now_ns.saturating_sub(since) < bound) {
                    return Some(err);
                }
                format!(
                    "controller {controller} could not bind again within {retry_for:?} (its bind \
                     timeout), so its run stopped.\n{err}"
                )
            }
        };
        self.failed = Some(why);
        None
    }
}

pub(super) struct Rebinder {
    pub(super) spec: ControllerSpec,
    pub(super) options: RunOptions,
    pub(super) retry_for: Duration,
    pub(super) bound: Mutex<Arc<Bound>>,
    pub(super) sources: Mutex<Sources>,
}

impl Rebinder {
    pub(super) fn bound(&self) -> Arc<Bound> {
        self.bound
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    pub(super) fn sources(&self) -> MutexGuard<'_, Sources> {
        self.sources
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn watched(&self, binding: &Binding) -> BTreeSet<ParticipantId> {
        let mut robots = BTreeSet::new();
        robots.insert(binding.robot.clone());
        robots.extend(binding.places.iter().map(|p| p.robot.clone()));
        let parts = binding
            .inputs
            .iter()
            .filter_map(|r| r.part.as_ref())
            .chain(binding.actions.iter().filter_map(|r| r.part.as_ref()));
        robots.extend(parts.map(|p| p.owner.clone()));
        let entries = self
            .spec
            .inputs
            .iter()
            .map(|i| &i.entry)
            .chain(self.spec.actions.iter().map(|a| &a.entry));
        for entry in entries {
            let selector = match self.options.at.get(&entry.name) {
                Some(path) => Some(Selector::literal(path)),
                None => entry.at.clone(),
            };
            robots.extend(selector.and_then(|s| s.robot));
        }
        robots
    }

    fn look(
        &self,
        participant: &Participant,
        binding: &Binding,
    ) -> Option<BTreeMap<ParticipantId, Option<Source>>> {
        let watched = self.watched(binding);
        participant.authority_view().with(|view| {
            let view = view?;
            Some(
                watched
                    .into_iter()
                    .map(|robot| {
                        let source = Source::of(view, &robot);
                        (robot, source)
                    })
                    .collect(),
            )
        })
    }

    pub(super) fn settle(&self, participant: &Participant) {
        let bound = self.bound();
        if let Some(seen) = self.look(participant, &bound.binding) {
            self.sources().seen = seen;
        }
    }

    async fn check(
        &self,
        participant: &Participant,
        leases: &Leases,
        events: &Mutex<VecDeque<RunEvent>>,
    ) {
        let before = {
            let sources = self.sources();
            if sources.failed.is_some() {
                return;
            }
            sources.seen.clone()
        };
        let bound = self.bound();
        let Some(now) = self.look(participant, &bound.binding) else {
            return;
        };
        if now == before {
            return;
        }
        let gone_before = participant.authority_view().with(|v| {
            v.map(|v| gone_inputs(v, &bound.binding))
                .unwrap_or_default()
        });
        let changed: Vec<ParticipantId> = now
            .iter()
            .filter(|(robot, source)| before.get(*robot) != Some(*source))
            .map(|(robot, _)| robot.clone())
            .collect();
        let rebound = match self
            .rebind(participant, leases, &bound, &before, &now, &changed)
            .await
        {
            Ok(rebound) => rebound,
            Err(failed) => {
                let now_ns = participant.clock().now_ns();
                let mut sources = self.sources();
                match sources.fail(failed, now_ns, self.retry_for, &self.options.name) {
                    Some(err) => {
                        warn!(participant = %participant.id(), %err, "binding again failed; retrying");
                    }
                    None => {
                        let why = sources.failed.as_deref().unwrap_or_default();
                        warn!(participant = %participant.id(), "{why}");
                    }
                }
                return;
            }
        };
        let current = self.bound();
        let gone_now = participant.authority_view().with(|v| {
            v.map(|v| gone_inputs(v, &current.binding))
                .unwrap_or_default()
        });
        let mut sources = self.sources();
        sources.rebound(now);
        let reported: Vec<String> = sources.gone.iter().map(|g| g.entry.clone()).collect();
        for lost in gone_before.iter().filter(|g| !reported.contains(&g.entry)) {
            let blank = current
                .binding
                .input(&lost.entry)
                .is_some_and(|row| row.part.is_none());
            if !blank && !gone_now.iter().any(|g| g.entry == lost.entry) {
                continue;
            }
            let meanwhile = if blank {
                "it reads blank until it is back".to_string()
            } else {
                format!(
                    "starts that need it are skipped ({}) until it is back",
                    SkipReason::PublisherGone
                )
            };
            push_event(
                events,
                RunEvent::InputLost {
                    part: lost.part.clone(),
                    message: format!(
                        "input {:?} lost its publisher: {}; {meanwhile}",
                        lost.entry, lost.why
                    ),
                },
            );
        }
        sources.gone = gone_now;
        drop(sources);
        if let Some(event) = rebound {
            push_event(events, event);
        }
    }

    async fn rebind(
        &self,
        participant: &Participant,
        leases: &Leases,
        bound: &Bound,
        before: &BTreeMap<ParticipantId, Option<Source>>,
        now: &BTreeMap<ParticipantId, Option<Source>>,
        changed: &[ParticipantId],
    ) -> Result<Option<RunEvent>, Failed> {
        let old = &bound.binding;
        let next = match participant.bind(&self.spec, &self.options) {
            Ok(next) => next,
            Err(err) if err.waiting_for().is_some() => return Ok(None),
            Err(_)
                if participant
                    .authority_view()
                    .with(|view| view.is_some_and(|view| !gone_robots(view, old).is_empty())) =>
            {
                return Ok(None);
            }
            Err(err) => {
                let uses = rows(old).any(|(_, part)| changed.contains(&part.owner));
                if !uses {
                    warn!(participant = %participant.id(), %err, "a robot the controller names cannot be bound");
                    return Ok(None);
                }
                let changes = participant.authority_view().with(|view| {
                    view.map(|view| what_changed(view, old, changed))
                        .unwrap_or_default()
                });
                return Err(Failed::Stands(format!(
                    "{changes}: controller {} no longer binds, so its run stopped.\n{err}",
                    self.options.name
                )));
            }
        };
        let restarted: Vec<&ParticipantId> = changed
            .iter()
            .filter(|robot| {
                let generation = |s: &BTreeMap<ParticipantId, Option<Source>>| {
                    s.get(*robot)
                        .cloned()
                        .flatten()
                        .map(|s| (s.present, s.generation))
                };
                generation(now).is_some_and(|(present, _)| present)
                    && generation(before) != generation(now)
            })
            .collect();
        let reads_restarted = rows(&next).any(|(_, part)| restarted.contains(&&part.owner));
        if next.fingerprint == old.fingerprint && !reads_restarted {
            return Ok(None);
        }
        if next.fingerprint != old.fingerprint {
            let state = participant
                .declare_bound(&next)
                .await
                .map_err(|err| declare_failed(&self.options.name, err))?;
            leases.rebind(participant, &next, &state).await;
        }
        let inputs = Inputs::open(participant, &next)
            .await
            .map_err(Failed::Transient)?;
        let message = rebound_message(old, &next, &restarted, before);
        let parts = rebound_parts(old, &next, &restarted);
        *self
            .bound
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Arc::new(Bound {
            binding: Arc::new(next),
            inputs,
        });
        info!(participant = %participant.id(), "{message}");
        Ok((!parts.is_empty()).then_some(RunEvent::Rebound { parts, message }))
    }
}

enum Failed {
    Transient(SessionError),
    Stands(String),
}

fn declare_failed(controller: &str, err: SessionError) -> Failed {
    match err {
        SessionError::Rejected(refusal) if !refusal_passes(refusal.status) => {
            Failed::Stands(format!(
                "the session refused controller {controller}'s binding again: {}",
                refusal.message
            ))
        }
        other => Failed::Transient(other),
    }
}

// STALE_EPOCH: the grant raced a restart, an epoch or a parts change; EXPIRED: never applied;
// LEASE_BUSY: on this verb only the issuer's pending-grant limits, which clear within GRANT_WAIT_NS.
fn refusal_passes(status: CtlStatus) -> bool {
    matches!(
        status,
        CtlStatus::StaleEpoch | CtlStatus::Expired | CtlStatus::LeaseBusy
    )
}

fn rows(binding: &Binding) -> impl Iterator<Item = (&str, &PartSpec)> {
    binding
        .inputs
        .iter()
        .filter_map(|r| Some((r.entry.as_str(), r.part.as_ref()?)))
        .chain(
            binding
                .actions
                .iter()
                .filter_map(|r| Some((r.entry.as_str(), r.part.as_ref()?))),
        )
}

fn gone_robots<'a>(view: &AuthoritySnapshot, binding: &'a Binding) -> Vec<&'a ParticipantId> {
    let mut gone: Vec<&ParticipantId> = Vec::new();
    for (_, part) in rows(binding) {
        let owner = &part.owner;
        if !gone.contains(&owner) && !view.parts.iter().any(|p| &p.owner == owner) {
            gone.push(owner);
        }
    }
    gone
}

fn gone_inputs(view: &AuthoritySnapshot, binding: &Binding) -> Vec<Gone> {
    binding
        .inputs
        .iter()
        .filter_map(|row| {
            let part = row.part.as_ref()?;
            let owner = &part.owner;
            let why = match view.participant(owner) {
                Some(info) if info.present => {
                    if view.parts.iter().any(|p| p.channel == part.channel) {
                        return None;
                    }
                    format!("{owner} no longer declares {}", part.path)
                }
                Some(info) => match &info.left {
                    Some(reason) => format!("{owner} left the session ({reason})"),
                    None => format!("{owner} left the session"),
                },
                None => format!("{owner} left the session"),
            };
            Some(Gone {
                entry: row.entry.clone(),
                part: part.qualified(),
                why,
            })
        })
        .collect()
}

fn what_changed(view: &AuthoritySnapshot, old: &Binding, changed: &[ParticipantId]) -> String {
    let mut seen: Vec<&str> = Vec::new();
    let mut said = Vec::new();
    for (_, part) in rows(old).filter(|(_, p)| changed.contains(&p.owner)) {
        if seen.contains(&part.path.as_str()) {
            continue;
        }
        seen.push(part.path.as_str());
        let now = view
            .parts
            .iter()
            .find(|p| p.owner == part.owner && p.path == part.path);
        let Some(now) = now else {
            said.push(format!("{} is no longer declared", part.qualified()));
            continue;
        };
        let mut diffs = Vec::new();
        if now.kind != part.kind {
            diffs.push(format!("kind {}, now {}", part.kind, now.kind));
        }
        let fields = |p: &PartSpec| -> Vec<String> {
            p.fields
                .iter()
                .map(|f| format!("{} {:?}{:?}", f.name, f.dtype, f.shape))
                .collect()
        };
        if fields(now) != fields(part) {
            diffs.push(format!(
                "fields {}, now {}",
                fields(part).join(", "),
                fields(now).join(", ")
            ));
        }
        if now.hz.to_bits() != part.hz.to_bits() {
            diffs.push(format!("{} Hz, now {} Hz", part.hz, now.hz));
        }
        if now.names != part.names {
            diffs.push(format!("names {:?}, now {:?}", part.names, now.names));
        }
        if now.command != part.command {
            diffs.push("its command, changed".into());
        }
        if diffs.is_empty() && now.channel != part.channel {
            diffs.push("declared again".into());
        }
        if !diffs.is_empty() {
            said.push(format!(
                "{} came back changed ({})",
                part.qualified(),
                diffs.join("; ")
            ));
        }
    }
    if said.is_empty() {
        let robots: Vec<String> = changed.iter().map(ToString::to_string).collect();
        return format!("{} declared other parts", robots.join(", "));
    }
    said.join("; ")
}

fn rebound_parts(old: &Binding, next: &Binding, restarted: &[&ParticipantId]) -> Vec<String> {
    let mut parts = Vec::new();
    for (entry, part) in rows(next) {
        let before = rows(old).find(|(e, _)| *e == entry).map(|(_, p)| p);
        let moved = before.is_none_or(|b| b.channel != part.channel || b.owner != part.owner);
        if (moved || restarted.contains(&&part.owner)) && !parts.contains(&part.qualified()) {
            parts.push(part.qualified());
        }
    }
    parts
}

fn rebound_message(
    old: &Binding,
    next: &Binding,
    restarted: &[&ParticipantId],
    before: &BTreeMap<ParticipantId, Option<Source>>,
) -> String {
    let mut said = Vec::new();
    for (entry, part) in rows(next) {
        let was = rows(old).find(|(e, _)| *e == entry).map(|(_, p)| p);
        let owner = &part.owner;
        let line = match was {
            None => format!(
                "{entry:?} reads {} now that {owner} is in the session",
                part.qualified()
            ),
            Some(was) if was.channel != part.channel || was.owner != part.owner => {
                format!(
                    "{entry:?} is bound again to {}, declared again",
                    part.qualified()
                )
            }
            Some(_) if restarted.contains(&owner) => {
                let back = before
                    .get(owner)
                    .cloned()
                    .flatten()
                    .is_some_and(|s| !s.present);
                let how = if back { "is back" } else { "restarted" };
                format!("{entry:?} reads {} again: {owner} {how}", part.qualified())
            }
            Some(_) => continue,
        };
        said.push(line);
    }
    for row in next.inputs.iter().filter(|r| r.part.is_none()) {
        if old.input(&row.entry).is_some_and(|r| r.part.is_some()) {
            said.push(format!("{:?} is blank now", row.entry));
        }
    }
    if said.is_empty() {
        return format!("controller {} bound again", next.controller);
    }
    format!(
        "controller {} bound again: {}",
        next.controller,
        said.join("; ")
    )
}

pub(super) async fn watch_sources(
    participant: Arc<Participant>,
    rebinder: Arc<Rebinder>,
    leases: Arc<Leases>,
    events: Arc<Mutex<VecDeque<RunEvent>>>,
    cancel: CancellationToken,
) {
    let mut view = participant.watch();
    loop {
        rebinder.check(&participant, &leases, &events).await;
        tokio::select! {
            () = cancel.cancelled() => return,
            changed = view.changed() => if changed.is_err() { return },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::CtlError;

    const ALL: [CtlStatus; 18] = [
        CtlStatus::InvalidRequest,
        CtlStatus::NotAttached,
        CtlStatus::Forbidden,
        CtlStatus::InvalidTransition,
        CtlStatus::EstopLatched,
        CtlStatus::StaleEpoch,
        CtlStatus::StaleToken,
        CtlStatus::LeaseBusy,
        CtlStatus::UnknownPath,
        CtlStatus::Unsupported,
        CtlStatus::Incompatible,
        CtlStatus::GroupBusy,
        CtlStatus::NotBound,
        CtlStatus::NotReady,
        CtlStatus::Unauthenticated,
        CtlStatus::NotAuthorized,
        CtlStatus::Expired,
        CtlStatus::NotPresent,
    ];

    fn refused(status: CtlStatus, message: &str) -> Failed {
        declare_failed(
            "driver",
            SessionError::Rejected(CtlError::new(status, message)),
        )
    }

    #[test]
    fn a_rebind_refused_for_a_grant_that_raced_a_change_is_retried() {
        let raced = refused(
            CtlStatus::StaleEpoch,
            "the parts it covers changed while the lease's keys were delivered",
        );
        assert!(
            matches!(raced, Failed::Transient(SessionError::Rejected(e)) if e.status == CtlStatus::StaleEpoch)
        );
        let late = refused(CtlStatus::Expired, "request 3 is below the reply window");
        assert!(matches!(late, Failed::Transient(_)));
    }

    #[test]
    fn a_rebind_refused_for_a_full_pending_grant_slot_is_retried() {
        for message in [
            "device ops already has 2 grants pending",
            "robot arm already has 4 grants pending",
            "preempted: a higher class's grant took this robot's last pending slot",
            "a robot did not install the lease's keys in time",
        ] {
            assert!(matches!(
                refused(CtlStatus::LeaseBusy, message),
                Failed::Transient(SessionError::Rejected(e)) if e.status == CtlStatus::LeaseBusy
            ));
        }
    }

    const BOUND: Duration = Duration::from_secs(10);
    const T0: i64 = 1_000_000_000;

    fn busy() -> Failed {
        refused(
            CtlStatus::LeaseBusy,
            "robot arm already has 4 grants pending",
        )
    }

    fn fail(sources: &mut Sources, failed: Failed, now_ns: i64) -> bool {
        sources.fail(failed, now_ns, BOUND, "driver").is_some()
    }

    #[test]
    fn a_transient_refusal_stands_once_it_recurred_for_the_bind_timeout() {
        let bound = i64::try_from(BOUND.as_nanos()).unwrap();
        let mut sources = Sources::default();
        assert!(fail(&mut sources, busy(), T0));
        assert!(fail(&mut sources, busy(), T0 + 500_000_000));
        assert!(fail(&mut sources, busy(), T0 + bound - 1));
        assert_eq!(sources.failed, None);
        assert!(!fail(&mut sources, busy(), T0 + bound));
        assert_eq!(
            sources.failed.as_deref(),
            Some(
                "controller driver could not bind again within 10s (its bind timeout), so its \
                 run stopped.\nrefused by the host: LeaseBusy: robot arm already has 4 grants \
                 pending"
            )
        );
    }

    #[test]
    fn a_rebind_that_succeeds_before_the_bound_starts_the_next_one_afresh() {
        let bound = i64::try_from(BOUND.as_nanos()).unwrap();
        let mut sources = Sources::default();
        assert!(fail(&mut sources, busy(), T0));
        sources.rebound(BTreeMap::new());
        let again = T0 + bound - 1;
        assert!(fail(&mut sources, busy(), again));
        assert!(fail(&mut sources, busy(), T0 + bound));
        assert!(fail(&mut sources, busy(), again + bound - 1));
        assert!(!fail(&mut sources, busy(), again + bound));
    }

    #[test]
    fn a_permanent_refusal_stands_at_once_and_an_unbounded_timeout_never_ends_retries() {
        let mut sources = Sources::default();
        assert!(!fail(&mut sources, refused(CtlStatus::Forbidden, "no"), T0));
        assert_eq!(
            sources.failed.as_deref(),
            Some("the session refused controller driver's binding again: no")
        );
        let mut forever = Sources::default();
        assert!(forever.fail(busy(), 0, Duration::MAX, "driver").is_some());
        assert!(
            forever
                .fail(busy(), i64::MAX, Duration::MAX, "driver")
                .is_some()
        );
    }

    #[test]
    fn every_other_refusal_of_a_rebind_stands() {
        for status in ALL.into_iter().filter(|s| {
            !matches!(
                s,
                CtlStatus::StaleEpoch | CtlStatus::Expired | CtlStatus::LeaseBusy
            )
        }) {
            match refused(status, "no") {
                Failed::Stands(why) => assert_eq!(
                    why,
                    "the session refused controller driver's binding again: no"
                ),
                Failed::Transient(err) => panic!("{status:?} retried: {err}"),
            }
        }
        assert!(matches!(
            declare_failed("driver", SessionError::Closed),
            Failed::Transient(_)
        ));
    }
}
