//! `ctl` verbs, and what the participant's heartbeats carry.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::spec::{BindError, Binding, ControllerSpec, RunOptions, Target};
use crate::wire::version::SPEC_VERSION;
use crate::wire::{
    AuthoritySnapshot, ChannelId, Command, CtlReply, EdgeMode, EstopSignal, Fingerprint, Health,
    Lease, LeaseToken, LeftRobot, PartSpec, ParticipantId, ReasonCode,
};
#[cfg(feature = "gateway")]
use crate::wire::{Heartbeat, HeartbeatEcho};
#[cfg(feature = "gateway")]
use tokio::sync::mpsc;
use tokio::sync::watch;
use tracing::warn;

use crate::error::{SessionError, Unconfirmed, Why};
use crate::participant::tasks::health_code;
use crate::participant::{AuthorityView, Participant, lock};
use crate::report::RunSource;
use crate::sample::{SampleSubscriber, SubscribeOptions};
use crate::transport::{CONTROL_CONGESTION, CONTROL_PRIORITY};

fn names_itself(
    spec: &ControllerSpec,
    options: &RunOptions,
    me: &ParticipantId,
) -> Option<BindError> {
    let inputs = spec.inputs.iter().map(|i| ("input", &i.entry));
    let actions = spec.actions.iter().map(|a| ("action", &a.entry));
    let named: Vec<String> = inputs
        .chain(actions)
        .filter(|(_, entry)| !options.at.contains_key(&entry.name))
        .filter_map(|(what, entry)| {
            let at = entry.at.as_ref()?;
            (at.robot.as_ref() == Some(me))
                .then(|| format!("{what} {:?} (at {:?})", entry.name, at.to_string()))
        })
        .collect();
    if named.is_empty() {
        return None;
    }
    Some(BindError::Options(format!(
        "{} names {me}, this controller itself: a controller never reads or commands the parts it \
         publishes, so it would wait for itself; keep the value inside predict, or bind another \
         controller to it",
        named.join(", ")
    )))
}

const STOP_WITHIN: Duration = Duration::from_secs(2);

type Parts = BTreeSet<(ParticipantId, String)>;

/// A stop that is on its way to the robots.
pub(crate) struct Stopping {
    view: AuthorityView,
    /// Whether a robot is there with a part that takes commands.
    commanded: bool,
    /// Who was gone when it began.
    gone: Vec<LeftRobot>,
    left: watch::Receiver<Parts>,
    /// Whose control loop was heard since.
    heard: Arc<Mutex<BTreeSet<ParticipantId>>>,
    _applied: Vec<SampleSubscriber>,
}

impl Stopping {
    pub(crate) async fn applied(mut self) -> Result<(), SessionError> {
        let mut views = self.view.subscribe();
        let told = async {
            let _ = self.left.wait_for(BTreeSet::is_empty).await;
            let gone = |s: &AuthoritySnapshot| s.gone().next().is_some();
            if !self.commanded || self.view.with(|s| s.is_some_and(gone)) {
                let set =
                    |s: &Option<AuthoritySnapshot>| s.as_ref().is_some_and(|s| s.estop_latched);
                let _ = views.wait_for(set).await;
            }
        };
        let _ = tokio::time::timeout(STOP_WITHIN, told).await;
        let view = self.view.current();
        let set = view.as_ref().is_some_and(|s| s.estop_latched);
        let left = self.left.borrow().clone();
        let mut unconfirmed = BTreeMap::<ParticipantId, Vec<String>>::new();
        for (robot, part) in left {
            unconfirmed.entry(robot).or_default().push(part);
        }
        let mut robots = Vec::new();
        let mut gone: Vec<LeftRobot> = view.iter().flat_map(AuthoritySnapshot::gone).collect();
        for left in self.gone {
            // Back since, and nobody listened to it.
            if !gone
                .iter()
                .any(|l| (&l.robot, &l.device) == (&left.robot, &left.device))
            {
                gone.push(left);
            }
        }
        for left in gone {
            let another = view.as_ref().and_then(|s| s.participant(&left.robot));
            let parts = left.parts.clone();
            let mut declared = view.iter().flat_map(|s| &s.parts);
            let back = another.is_some_and(|a| a.present && a.device == left.device)
                && declared.clone().any(|p| p.owner == left.robot);
            let dropped = back
                && !declared.any(|p| {
                    p.owner == left.robot
                        && p.command.is_some()
                        && parts.iter().any(|path| p.path.as_str() == path)
                });
            robots.push(Unconfirmed {
                robot: left.robot.clone(),
                parts,
                why: match &view {
                    _ if dropped => Why::Dropped,
                    Some(view) => Why::Gone(since(view, left.at_ns)),
                    None => Why::Gone(Duration::ZERO),
                },
                device: another
                    .filter(|a| a.device != left.device)
                    .map(|_| left.device.clone()),
            });
        }
        if let Some(view) = view.as_ref().filter(|_| set) {
            // Of one that is gone, only what it left unsafe is in the way of the stop.
            unconfirmed.retain(|robot, _| view.participant(robot).is_some_and(|r| r.present));
        }
        let heard = lock(&self.heard);
        robots.extend(unconfirmed.into_iter().map(|(robot, parts)| {
            let gone = view.as_ref().and_then(|v| unreachable_for(v, &robot));
            Unconfirmed {
                why: match gone {
                    Some(ago) => Why::Gone(ago),
                    None if heard.contains(&robot) => Why::NotSafe,
                    None => Why::NoLoop,
                },
                parts,
                robot,
                device: None,
            }
        }));
        if robots.is_empty() && self.commanded {
            return Ok(());
        }
        Err(SessionError::NotStopped { set, robots })
    }
}

/// How long the host has not heard `robot`, by the newest snapshot, which is all on its clock.
fn unreachable_for(view: &AuthoritySnapshot, robot: &ParticipantId) -> Option<Duration> {
    let absent = view.participant(robot).filter(|r| !r.present)?;
    let since_ns = absent.left.as_ref().map_or(view.host_ns, |why| why.at_ns);
    Some(since(view, since_ns))
}

fn since(view: &AuthoritySnapshot, at_ns: i64) -> Duration {
    let ns = view.host_ns.saturating_sub(at_ns);
    Duration::from_nanos(u64::try_from(ns).unwrap_or(0))
}

impl Participant {
    /// Relays another clock's heartbeats (a gateway's browser): this
    /// participant's own heartbeats stop, [`Self::send_heartbeat`] seals and
    /// sends each relayed one, and the host's echoes of them, opened, go to
    /// `echoes`.
    #[cfg(feature = "gateway")]
    pub fn relay_heartbeats(&self, echoes: mpsc::UnboundedSender<HeartbeatEcho>) {
        *lock(&self.shared.relay) = Some(echoes);
    }

    /// Seals and sends one heartbeat under this participant's keys (a
    /// relayed one: see [`Self::relay_heartbeats`]).
    #[cfg(feature = "gateway")]
    pub async fn send_heartbeat(&self, heartbeat: &Heartbeat) -> Result<(), SessionError> {
        self.shared.send_heartbeat(heartbeat.clone(), false).await
    }

    /// DISARMED or SAFE to ARMED, in a fresh epoch; nothing when already
    /// armed. It clears no robot's hold: see [`Self::rearm`].
    pub async fn arm(&self) -> Result<AuthoritySnapshot, SessionError> {
        Ok(self.shared.ctl(Command::Arm).await?.0)
    }

    /// Lets `robot`, stopped on its own (a fault, a restart, or commandable
    /// parts declared while armed), take leases again. The session must be
    /// armed; a robot that is not held is left as it is.
    pub async fn rearm(&self, robot: &ParticipantId) -> Result<AuthoritySnapshot, SessionError> {
        let command = Command::Rearm {
            robot: robot.clone(),
        };
        Ok(self.shared.ctl(command).await?.0)
    }

    /// Back to DISARMED.
    pub async fn disarm(&self) -> Result<AuthoritySnapshot, SessionError> {
        Ok(self.shared.ctl(Command::Disarm).await?.0)
    }

    /// Emergency stop, for every robot of the session: returns once each one
    /// has confirmed it for every part it takes commands for, or fails after
    /// 2 s with the robots that have not.
    ///
    /// A robot in `robot.control(...)` confirms a part once the part's own
    /// safe function has worked. For a loop of the program's own,
    /// on [`Robot::due`](crate::edge::Robot::due) or on a board, a confirmation
    /// says only that the loop was told and came back.
    ///
    /// A robot that is gone may still be on its last command, so it is named
    /// too, also after its session ended: one the host lost, with every part
    /// that someone could command, and one that closed with a part that a
    /// command moved and that nothing made safe since.
    /// The host forgets a part once its robot joined again and left after it
    /// was made safe, or when the host itself restarts. It tells two robots of one name apart by
    /// their device, and every program that joins with the host's address is
    /// one device, on whichever computer it runs.
    /// With no robot there to confirm it, the call fails and says so.
    ///
    /// A robot that is connected and runs no control loop cannot run its safe
    /// functions, so it is named, also when it never moved.
    ///
    /// The stop itself goes out at once: the robots latch this member's
    /// signal directly, and the host is told in the background. A robot
    /// applies it in its control loop, so a loop that calls this for its own
    /// robot waits for itself: use [`Self::latch_estop`] there. A robot that
    /// did stop is named too when its loop takes about a second for a turn, or
    /// ended with the stop.
    ///
    /// # Errors
    /// [`SessionError::NotStopped`]; [`SessionError::Key`] once this process
    /// is no longer attached (its key ended): only the robot's own stop is
    /// left.
    pub async fn estop(&self, reason: impl Into<String>) -> Result<(), SessionError> {
        self.start_estop(reason.into()).await?.applied().await
    }

    /// Sends the stop, and listens to the robots from the same moment.
    pub(crate) async fn start_estop(&self, reason: String) -> Result<Stopping, SessionError> {
        let (sent, stopping) = tokio::join!(self.send_estop(reason), self.watch_stops());
        sent.and(stopping)
    }

    async fn send_estop(&self, reason: String) -> Result<(), SessionError> {
        let shared = &self.shared;
        let key = shared.keys.estop(&shared.id);
        let signal = EstopSignal {
            reason: reason.clone(),
            sent_ns: shared.clock.now_ns(),
        };
        let link = shared.link.get().ok_or(SessionError::Closed)?;
        let sealed = lock(link).estop_signal(&key, &signal).map_err(|err| {
            SessionError::Key(format!(
                "this process is no longer attached ({err}): use the robot's stop"
            ))
        })?;
        shared
            .transport
            .control()
            .put(&key, sealed)
            .priority(CONTROL_PRIORITY)
            .congestion_control(CONTROL_CONGESTION)
            .express(true)
            .await?;
        let shared = shared.clone();
        tokio::spawn(async move {
            let estop = Command::Estop {
                reason,
                code: ReasonCode::EstopRemote,
                origin: None,
                at_ns: 0,
            };
            if let Err(err) = shared.ctl(estop).await {
                warn!(participant = %shared.id, %err, "the host did not answer the e-stop; the signal stands");
            }
        });
        Ok(())
    }

    async fn watch_stops(&self) -> Result<Stopping, SessionError> {
        let view = self.authority().ok_or(SessionError::Closed)?;
        let name = |p: &PartSpec| (p.owner.clone(), p.path.to_string());
        let here = |p: &PartSpec| view.participant(&p.owner).is_some_and(|r| r.present);
        let commanded = view.parts.iter().filter(|p| p.command.is_some() && here(p));
        let commanded: Vec<_> = commanded.collect();
        let (moving, left) = watch::channel(commanded.iter().map(|p| name(p)).collect::<Parts>());
        let heard = Arc::<Mutex<BTreeSet<ParticipantId>>>::default();
        let mut applied = Vec::with_capacity(commanded.len());
        for part in commanded {
            let (name, moving, heard) = (name(part), moving.clone(), heard.clone());
            // Where the loop does not say that its safe function worked, the first says that it
            // is told to stop its motor, and the next that it came back.
            let told = AtomicBool::new(false);
            let options = SubscribeOptions {
                on_sample: Some(Arc::new(move |received| {
                    lock(&heard).insert(name.0.clone());
                    let applied = received.sample.applied;
                    let stops = applied.filter(|a| a.mode == EdgeMode::Estop);
                    let stopped = stops.is_some_and(|a| {
                        let came_back = || told.swap(true, Ordering::Relaxed);
                        a.made_safe.unwrap_or_else(came_back)
                    });
                    if stopped {
                        moving.send_if_modified(|moving| moving.remove(&name));
                    }
                })),
                ..SubscribeOptions::default()
            };
            let path = part.path.as_str();
            applied.push(self.subscribe_applied(&part.owner, path, options).await?);
        }
        Ok(Stopping {
            view: self.authority_view(),
            commanded: !applied.is_empty(),
            gone: view.gone().collect(),
            heard,
            left,
            _applied: applied,
        })
    }

    /// Asks the host to keep its recent recording of this session as an
    /// incident named `label`, out of the rolling purge's reach. Whoever
    /// may arm may keep, at most every 5 s; a host that records nothing
    /// refuses it (`UNSUPPORTED`).
    pub async fn keep(&self, label: &str) -> Result<(), SessionError> {
        self.shared
            .ctl(Command::Keep {
                label: label.to_string(),
            })
            .await
            .map(|_| ())
    }

    /// Declares this embodiment's robot map (the authored JSON): the
    /// host normalises it and assigns channel ids. Re-declaring identically
    /// is a no-op; the parts are part of the authority snapshot.
    ///
    /// Returns once the host's keys for every part reached this process (or
    /// after `ctl_timeout`, with a warning); samples published before then are
    /// dropped unsent.
    pub async fn declare_parts(&self, robot_json: &str) -> Result<AuthoritySnapshot, SessionError> {
        let seal = crate::spec::normalise(&self.shared.id, SPEC_VERSION, robot_json)
            .map(|parts| parts.iter().map(|p| p.path.to_string()).collect())
            .unwrap_or_default();
        let snapshot = self
            .shared
            .ctl(Command::DeclareParts {
                spec_version: SPEC_VERSION,
                robot_json: robot_json.to_string(),
                seal,
            })
            .await?
            .0;
        let channels: Vec<ChannelId> = snapshot
            .parts
            .iter()
            .filter(|p| p.owner == self.shared.id)
            .map(|p| p.channel)
            .collect();
        let Some(link) = self.shared.link.get() else {
            return Ok(snapshot);
        };
        let ready = || {
            let link = lock(link);
            channels.iter().all(|c| link.keyring().sends_stream(*c))
        };
        let mut changed = self.shared.keys_changed.subscribe();
        let waited = tokio::time::timeout(self.shared.ctl_timeout, async {
            while !ready() {
                if changed.changed().await.is_err() {
                    break;
                }
            }
        })
        .await;
        if waited.is_err() {
            warn!(participant = %self.shared.id, "the host's stream keys have not arrived yet");
        }
        Ok(snapshot)
    }

    /// Declares an identity binding for this controller: the parts it will
    /// command, a table and a fingerprint, without delivery contracts or
    /// action grids (a controller that commands paths directly). A new
    /// fingerprint re-issues this controller's leases under a fresh token.
    pub async fn declare_binding(
        &self,
        fingerprint: Fingerprint,
        table_json: &str,
        channels: Vec<ChannelId>,
        replan_hz: f64,
    ) -> Result<AuthoritySnapshot, SessionError> {
        let revision = self.shared.binding_revision.fetch_add(1, Ordering::Relaxed) + 1;
        Ok(self
            .shared
            .ctl(Command::DeclareBinding {
                fingerprint,
                revision,
                table_json: table_json.to_string(),
                channels,
                replan_hz,
                contracts: Vec::new(),
                grids: Vec::new(),
            })
            .await?
            .0)
    }

    /// Binds `spec` against every part in this participant's view: the
    /// binding table, or the refusal listing every problem.
    pub fn bind(&self, spec: &ControllerSpec, options: &RunOptions) -> Result<Binding, BindError> {
        if let Some(refusal) = names_itself(spec, options, &self.shared.id) {
            return Err(refusal);
        }
        let view = self.shared.view.borrow();
        match view.as_ref() {
            Some(state) => {
                let me = &self.shared.id;
                if state.parts.iter().any(|p| &p.owner == me) {
                    let others: Vec<PartSpec> = state
                        .parts
                        .iter()
                        .filter(|p| &p.owner != me)
                        .cloned()
                        .collect();
                    let target = Target {
                        parts: &others,
                        roster: &state.roster,
                    };
                    crate::spec::bind_in(spec, &target, options)
                } else {
                    crate::spec::bind_in(spec, &Target::of(state), options)
                }
            }
            None => crate::spec::bind(spec, &[], options),
        }
    }

    /// Declares a binding the binder produced: its fingerprint, its table,
    /// the parts it commands, its delivery contracts and its action grids. A
    /// lease under it is granted once every stream it reads has installed a
    /// publication plan that includes its contract (`NOT_READY` until
    /// then).
    pub async fn declare_bound(
        &self,
        binding: &Binding,
    ) -> Result<AuthoritySnapshot, SessionError> {
        let revision = self.shared.binding_revision.fetch_add(1, Ordering::Relaxed) + 1;
        Ok(self
            .shared
            .ctl(Command::DeclareBinding {
                fingerprint: binding.fingerprint,
                revision,
                table_json: binding.table_text(),
                channels: binding.channels(),
                replan_hz: binding.replan_hz,
                contracts: binding.contracts.clone(),
                grids: binding.grids(),
            })
            .await?
            .0)
    }

    /// Requests (or renews) leases on commandable parts, all or none, under
    /// this controller's current binding, releasing `release` in the same
    /// revision (a switch within a command group). `ttl` defaults to the
    /// session's lease grace.
    pub async fn grant_leases(
        &self,
        channels: Vec<ChannelId>,
        release: Vec<ChannelId>,
        ttl: Option<Duration>,
    ) -> Result<Vec<Lease>, SessionError> {
        let binding = self.binding_fingerprint();
        let ttl_ns = ttl.map(|ttl| u64::try_from(ttl.as_nanos()).unwrap_or(u64::MAX));
        let (_, leases) = self
            .shared
            .ctl(Command::GrantLease {
                channels,
                release,
                binding,
                ttl_ns,
            })
            .await?;
        Ok(leases)
    }

    /// The fingerprint of this participant's declared binding (zero: none).
    pub fn binding_fingerprint(&self) -> Fingerprint {
        self.authority()
            .and_then(|view| view.binding(&self.shared.id).map(|b| b.fingerprint))
            .unwrap_or_default()
    }

    /// Sends one verb and returns the host's reply, a refusal included (as
    /// its `result`); the reply's snapshot updates the view either way.
    pub async fn command(&self, command: Command) -> Result<CtlReply, SessionError> {
        self.shared.ctl_reply(command).await
    }

    /// [`Self::grant_leases`] for one part.
    pub async fn grant_lease(
        &self,
        channel: ChannelId,
        ttl: Option<Duration>,
    ) -> Result<Lease, SessionError> {
        self.grant_leases(vec![channel], Vec::new(), ttl)
            .await?
            .pop()
            .ok_or_else(|| {
                SessionError::Wire(crate::wire::WireError::Malformed {
                    message: "ctl reply",
                    reason: "a granted lease is missing".into(),
                })
            })
    }

    /// Gives a lease back.
    pub async fn release_lease(&self, lease: &Lease) -> Result<AuthoritySnapshot, SessionError> {
        self.release_leases(vec![lease.channel], lease.token).await
    }

    /// Gives leases held under one token back.
    pub async fn release_leases(
        &self,
        channels: Vec<ChannelId>,
        token: LeaseToken,
    ) -> Result<AuthoritySnapshot, SessionError> {
        Ok(self
            .shared
            .ctl(Command::ReleaseLease {
                channels,
                token,
                to: None,
            })
            .await?
            .0)
    }

    /// Reports a bound controller's run counters to observers ([`crate::report`]); the
    /// [`Controller`](crate::Controller) installs
    /// its own. `None` stops them.
    pub fn set_run_source(&self, source: Option<RunSource>) {
        if let Ok(mut run) = self.shared.run.lock() {
            *run = source;
        }
    }

    /// The health this participant reports in its heartbeats.
    pub fn set_health(&self, health: Health) {
        self.shared
            .health
            .store(health_code(health), Ordering::Relaxed);
    }

    /// Fault injection for tests and demos: stop (or resume) heartbeats while
    /// staying present, as a hung controller would.
    pub fn set_heartbeats_enabled(&self, enabled: bool) {
        self.shared
            .heartbeats_enabled
            .store(enabled, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_controller_whose_entry_names_its_own_parts_is_refused_unless_at_moves_it() {
        let spec = ControllerSpec::parse(
            r#"{"hz": 10, "inputs": {"q": {"kind": "joints", "at": "ctl:arm"},
                                     "ft": {"kind": "wrench", "at": "robot:ft"}}}"#,
        )
        .expect("spec");
        let id = |name| ParticipantId::new(name).expect("id");
        let named = RunOptions::named("ctl");
        let moved = RunOptions::named("ctl").at("q", "arm").expect("at");
        let cases = [
            (
                "itself",
                &named,
                id("ctl"),
                Some("input \"q\" (at \"ctl:arm\") names ctl"),
            ),
            ("a robot", &named, id("other"), None),
            ("at moves it", &moved, id("ctl"), None),
        ];
        for (case, options, me, refusal) in cases {
            let got = names_itself(&spec, options, &me).map(|err| err.to_string());
            match (got, refusal) {
                (None, None) => {}
                (Some(why), Some(names)) => assert!(why.contains(names), "{case}: {why}"),
                (got, _) => panic!("{case}: {got:?}"),
            }
        }
    }
}
