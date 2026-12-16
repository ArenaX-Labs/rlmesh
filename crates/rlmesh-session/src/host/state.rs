//! The host's decisions, apart from its IO. [`HostState`] takes one [`Input`] at a time, stamped
//! with the host clock's nanoseconds, and returns what the IO half must do, in order, as
//! [`Output`]s. It never awaits, sends, spawns or reads a clock; the two decisions that wait on
//! IO (a kept recording's place, the datagram path's routes) ask it through [`Io`].

mod access;
mod ctl;
mod datagram;
mod grant;
mod handshake;
mod health;
mod keys;
mod publish;
mod seal;

pub(super) use datagram::{PathSeen, Paths};
pub(super) use seal::PeerSeal;

use core::time::Duration;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex};

use rlmesh_protocol::auth::issuer::GrantId;
use rlmesh_protocol::auth::{Device, HostAuth, HostIdentity, Keyring, LOCAL_DEVICE, Pin};
use rlmesh_protocol::crypto::{Rng, SignedSender};
use tracing::{debug, info, warn};

use crate::authority::{
    Access, Authority, AuthorityConfig, AuthorityEvent, DetachReason, SealPolicy,
};
use crate::clock::{OffsetEstimator, OffsetEstimatorConfig, elapsed, nanos};
use crate::edge::core::Rejection;
use crate::error::SessionError;
use crate::host::Change;
use crate::host::peer::{Peer, SharedPeers};
use crate::metrics::{LinkStats, ParticipantHealth};
use crate::quiet::Quiet;
use crate::wire::{
    AuthoritySnapshot, ChunkTiming, ClockRefusal, CtlError, DatagramOffer, DatagramStats,
    DeviceView, Epoch, Heartbeat, IssuedKey, Lease, LeaseToken, ParticipantId, ParticipantReport,
    SessionId, SessionKeys, StreamSpec, TenantId,
};

/// What the decision half runs on: the plain values of a [`crate::HostConfig`].
#[derive(Clone)]
pub(in crate::host) struct Settings {
    pub(in crate::host) tenant: TenantId,
    pub(in crate::host) session: SessionId,
    pub(in crate::host) identity: Arc<HostIdentity>,
    pub(in crate::host) lease_grace: Duration,
    pub(in crate::host) presence_grace: Duration,
    /// The expiry tick's period: what a stall is measured against.
    pub(in crate::host) tick: Duration,
    /// Log every link's health at each health wake-up.
    pub(in crate::host) health_log: bool,
    pub(in crate::host) offset: OffsetEstimatorConfig,
    pub(in crate::host) supports: Vec<String>,
    pub(in crate::host) seal: SealPolicy,
    pub(in crate::host) devices: Vec<Device>,
    pub(in crate::host) pins: BTreeMap<ParticipantId, Pin>,
    pub(in crate::host) rearm_robots: bool,
    /// Histories are kept; `Some(true)` keeps bulk streams too.
    pub(in crate::host) history: Option<bool>,
    /// `Keep` is answered.
    pub(in crate::host) keep: bool,
    /// What the handshake offers of the datagram path, when the host has one.
    pub(in crate::host) datagram: Option<DatagramOffer>,
    pub(in crate::host) datagram_strict: bool,
}

/// A query the IO half holds until the decision half answers or drops it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(in crate::host) struct QueryId(pub(in crate::host) u64);

/// The streams the history store records, by robot and path.
pub(in crate::host) type Wanted = BTreeMap<(ParticipantId, String), StreamSpec>;

/// One thing the host heard or one wake-up.
#[derive(Debug)]
pub(in crate::host) enum Input {
    /// Msg 1 of a handshake on `hs`.
    Handshake {
        query: QueryId,
        payload: Option<Vec<u8>>,
    },
    /// A sealed `ctl` request.
    Ctl { query: QueryId, payload: Vec<u8> },
    /// A query of `host/state`.
    StateQuery { query: QueryId },
    /// A query of `host/view/{robot}`, on `key`.
    ViewQuery { query: QueryId, key: String },
    /// A heartbeat the callback opened, received at `t2_ns`.
    Heartbeat {
        from: ParticipantId,
        heartbeat: Heartbeat,
        t2_ns: i64,
    },
    /// A report the callback opened under `from`'s generation `generation`.
    Report {
        from: ParticipantId,
        generation: u32,
        report: ParticipantReport,
    },
    /// A participant's liveliness token on `key` was declared or withdrawn.
    Presence { key: String, deleted: bool },
    /// A runtime change of the device table or a pin.
    Access(Change),
    /// The expiry tick, with the heartbeats queued before it.
    Tick {
        heartbeats: Vec<(ParticipantId, Heartbeat, i64)>,
    },
    /// The periodic snapshot republish.
    Republish,
    /// The signed `host/health` publish.
    HealthOut,
    /// The health watch update and log.
    Health,
}

/// Where a publish goes, which fixes its QoS.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::host) enum Topic {
    /// `host/state` on its declared publisher: control priority, dropped when congested, express.
    HostState,
    /// A robot's signed `host/view/{robot}`: control priority, dropped when congested, express.
    HostView(ParticipantId),
    /// A robot's view sealed under its `k_down`, on its participant view key; QoS as above.
    ParticipantView(ParticipantId),
    /// A key delivery sealed under the participant's `k_down`; QoS as above.
    Keys(ParticipantId),
    /// `host/health` on its declared publisher: dropped when congested.
    HostHealth,
}

/// What the IO half must do, in the order the decision half returned it.
#[derive(Debug)]
pub(in crate::host) enum Output {
    /// Answer the query with one reply.
    Reply { query: QueryId, payload: Vec<u8> },
    /// Answer a `host/state` query with the signed state, timestamped, then its signed header
    /// alone (or log why the header could not be signed).
    StateReply {
        query: QueryId,
        state: Vec<u8>,
        header: Result<Vec<u8>, String>,
    },
    /// Drop the query unanswered.
    Discard { query: QueryId },
    /// Publish `payload` on `topic`.
    Publish { topic: Topic, payload: Vec<u8> },
    /// Declare the heartbeat-echo publisher of this participant generation, unless declared.
    DeclareEcho {
        participant: ParticipantId,
        generation: u32,
    },
    /// Undeclare this participant generation's echo publisher.
    DropEcho {
        participant: ParticipantId,
        generation: u32,
    },
    /// This participant generation took effect: the hot paths open and seal with it.
    Peer(PeerSeal),
    /// This participant generation is no longer in effect.
    PeerGone {
        participant: ParticipantId,
        generation: u32,
    },
    /// The new snapshot for the watch.
    Snapshot(AuthoritySnapshot),
    /// The new health rows for the watch.
    Health(Vec<ParticipantHealth>),
    /// An authority event for subscribers.
    Event(AuthorityEvent),
    /// The epoch echoes and history rings stamp.
    Epoch(Epoch),
    /// The device table the history store checks reads against.
    HistoryAccess(Access),
    /// The streams the history store records.
    HistoryWanted(Wanted),
    /// The result of the [`Input::Access`] change.
    Changed(Result<(), SessionError>),
}

/// The IO a decision waits on before it can go on.
pub(in crate::host) trait Io {
    /// Keeps the session's recent recording as `label`: where it went, or why not.
    fn keep(&mut self, label: &str) -> Result<String, String>;

    /// The datagram path's routes, when the host offers one.
    fn paths(&mut self) -> Option<&mut dyn Paths>;
}

pub(super) struct Link {
    /// The generation it measures: a new process starts a new link.
    generation: u32,
    estimator: OffsetEstimator,
    stats: LinkStats,
    /// Edges: chunks refused since attach, by reason (its latest heartbeat).
    rejected: Vec<(Rejection, u64)>,
    /// Edges: why the clocks are refusing chunks (its latest heartbeat).
    clock_refused: Vec<ClockRefusal>,
    /// Edges: how each commanded part's chunks arrived, and how many were
    /// accepted (its latest heartbeat).
    chunk_timing: Vec<ChunkTiming>,
    chunks_accepted: u64,
    /// A board on the datagram path: its end's counters (its latest
    /// heartbeat).
    datagram: Option<DatagramStats>,
}

pub(super) struct Waiting {
    peer: Arc<Peer>,
    request: crate::wire::Request,
    token: LeaseToken,
    epoch: Epoch,
    queries: Vec<QueryId>,
}

enum Outcome {
    /// Answer it now.
    Reply(Result<(), CtlError>, Vec<Lease>, Vec<IssuedKey>),
    /// A candidate sent something other than `Attach`: dropped unanswered.
    Drop,
    /// A grant waiting for its robots: answered once they acknowledged.
    Deferred(GrantId),
}

impl Outcome {
    fn refused(err: CtlError) -> Self {
        Self::Reply(Err(err), Vec::new(), Vec::new())
    }
}

struct Heard {
    last: i64,
    listening_until: Option<i64>,
    stall: Duration,
    grace: Duration,
}

impl Heard {
    fn new(now_ns: i64, tick: Duration, grace: Duration) -> Self {
        Self {
            last: now_ns,
            listening_until: None,
            stall: (grace / 2).max(tick * 4),
            grace,
        }
    }

    fn listening(&self) -> bool {
        self.listening_until.is_some()
    }

    // The first tick after a stall, and any within the grace, only listen: heartbeats sent meanwhile
    // are still in flight, and judging then would lapse the leases of healthy holders.
    fn judge(&mut self, now_ns: i64) -> bool {
        let gap = elapsed(now_ns, self.last);
        self.last = now_ns;
        match self.listening_until {
            Some(until) if now_ns < until => false,
            Some(_) => {
                self.listening_until = None;
                true
            }
            None if gap > self.stall => {
                debug!(?gap, "host stalled: listening before judging leases");
                self.listening_until = Some(now_ns.saturating_add(nanos(self.grace)));
                false
            }
            None => true,
        }
    }
}

/// The host's decision state: the single writer of the [`Authority`], its keys and grants.
pub(in crate::host) struct HostState {
    config: Settings,
    keys: SessionKeys,
    auth: HostAuth,
    /// Signs `host/state`, `host/view/*` and `host/health`: one publication
    /// counter.
    signer: SignedSender,
    /// The device view last published to each robot that asked for one.
    views: BTreeMap<ParticipantId, DeviceView>,
    /// Host clock at the last snapshot publish.
    last_publish_ns: i64,
    authority: Authority,
    links: BTreeMap<ParticipantId, Link>,
    /// Candidates and the generations in effect: the hot paths see the latter through
    /// [`Output::Peer`] and [`Output::PeerGone`].
    peers: SharedPeers,
    /// The host's own receivers of every stream key: what the history
    /// store and the datagram relay open samples with.
    host_keys: Arc<Mutex<Keyring>>,
    /// Grants waiting for their robots' keys.
    waiting: HashMap<GrantId, Waiting>,
    /// Grants a participant's end failed, still to answer.
    failed: Vec<GrantId>,
    /// Host clock at the last Keep.
    last_keep: Option<i64>,
    /// Warnings held back while their subject's last one is recent.
    quiet: Quiet,
    /// Participants a lease has bound (holders and their robots): losing one
    /// stops motion, so it warns; any other leaving is a lockstep peer's
    /// normal end.
    leased: HashSet<ParticipantId>,
    /// Its robots on the host's datagram path, when it offers one.
    paths: BTreeMap<ParticipantId, datagram::Robot>,
    heard: Heard,
    /// Every key, nonce and id the host draws.
    rng: Box<dyn Rng + Send + Sync>,
    /// The current input's time.
    now: i64,
    out: Vec<Output>,
}

impl HostState {
    /// A host that has heard nothing yet, at `now_ns`. Draws its instance from `rng` first.
    ///
    /// # Errors
    /// [`SessionError::Config`] when `rng` fails.
    pub(in crate::host) fn new(
        config: Settings,
        mut rng: Box<dyn Rng + Send + Sync>,
        now_ns: i64,
    ) -> Result<Self, SessionError> {
        let keys = SessionKeys::new(&config.tenant, config.session);
        let mut access = Access::default();
        for device in config.devices.iter().filter(|d| d.id != LOCAL_DEVICE) {
            access.set(device.id.clone(), device.access.clone());
        }
        let authority = Authority::new(
            config.session,
            AuthorityConfig {
                lease_grace_ns: u64::try_from(config.lease_grace.as_nanos()).unwrap_or(u64::MAX),
                presence_grace_ns: u64::try_from(config.presence_grace.as_nanos())
                    .unwrap_or(u64::MAX),
                supports: config.supports.clone(),
                seal: config.seal.clone(),
                access,
                rearm_robots: config.rearm_robots,
            },
        );
        let mut instance = [0u8; 8];
        rng.fill_bytes(&mut instance)
            .map_err(|err| SessionError::Config(err.to_string()))?;
        let host_instance = u64::from_le_bytes(instance);
        let mut auth = HostAuth::new(
            &config.identity,
            config.tenant.as_str(),
            &config.session.to_string(),
            host_instance,
        );
        for device in &config.devices {
            auth.enroll(device.public, device.id.clone());
        }
        for (robot, pin) in &config.pins {
            auth.pin(robot, Some(pin.clone()));
        }
        auth.offer_datagram(config.datagram);
        let signer = config.identity.signer(host_instance);
        Ok(Self {
            heard: Heard::new(now_ns, config.tick, config.lease_grace),
            keys,
            auth,
            signer,
            views: BTreeMap::new(),
            last_publish_ns: 0,
            authority,
            links: BTreeMap::new(),
            peers: Arc::default(),
            host_keys: Arc::new(Mutex::new(Keyring::new(None, 0))),
            waiting: HashMap::new(),
            failed: Vec::new(),
            last_keep: None,
            quiet: Quiet::default(),
            leased: HashSet::new(),
            paths: BTreeMap::new(),
            rng,
            now: now_ns,
            out: Vec::new(),
            config,
        })
    }

    pub(in crate::host) fn keys(&self) -> &SessionKeys {
        &self.keys
    }

    pub(in crate::host) fn host_keys(&self) -> Arc<Mutex<Keyring>> {
        self.host_keys.clone()
    }

    pub(in crate::host) fn access(&self) -> Access {
        self.authority.config().access.clone()
    }

    pub(in crate::host) fn epoch(&self) -> Epoch {
        self.authority.epoch()
    }

    /// The first publish, at `now_ns`: expiry judging counts from here.
    pub(in crate::host) fn start(&mut self, now_ns: i64) -> Vec<Output> {
        self.now = now_ns;
        self.heard = Heard::new(now_ns, self.config.tick, self.config.lease_grace);
        self.publish();
        std::mem::take(&mut self.out)
    }

    /// Decides `input` at `now_ns`, then delivers what keys are due and answers what grants
    /// are decided.
    pub(in crate::host) fn step(
        &mut self,
        now_ns: i64,
        input: Input,
        io: &mut dyn Io,
    ) -> Vec<Output> {
        self.now = now_ns;
        match input {
            Input::Handshake { query, payload } => self.on_handshake(query, payload),
            Input::Ctl { query, payload } => {
                self.on_ctl(query, payload, io);
                self.sync_history();
                self.sync_streams();
            }
            Input::StateQuery { query } => self.on_state_query(query),
            Input::ViewQuery { query, key } => self.on_view_query(query, &key),
            Input::Heartbeat {
                from,
                heartbeat,
                t2_ns,
            } => self.on_heartbeat(from, heartbeat, t2_ns),
            Input::Report {
                from,
                generation,
                report,
            } => self.on_report(&from, generation, report),
            Input::Presence { key, deleted } => self.on_presence(&key, deleted),
            Input::Access(change) => {
                let applied = match change {
                    Change::Access(device, entry) => self.set_access(&device, entry, io),
                    Change::Admit(device) => self.admit(device, io),
                    Change::Revoke(device) => self.revoke(&device, io),
                    Change::Pin(robot, pin) => {
                        self.pin(&robot, pin, io);
                        Ok(())
                    }
                };
                self.out.push(Output::Changed(applied));
            }
            Input::Tick { heartbeats } => {
                // Queued heartbeats count before expiry, so a busy host never lapses a healthy lease.
                for (id, heartbeat, t2) in heartbeats {
                    self.on_heartbeat(id, heartbeat, t2);
                }
                if self.heard.judge(now_ns) {
                    let events = self.authority.expire(now_ns);
                    self.record(events, io);
                }
                self.publish_renewals(self.heard.listening());
                self.check_datagram(io);
            }
            Input::Republish => self.publish(),
            Input::HealthOut => self.publish_health(io),
            Input::Health => self.health_tick(io),
        }
        self.flush_keys(io);
        std::mem::take(&mut self.out)
    }

    fn now(&self) -> i64 {
        self.now
    }

    fn reply(&mut self, query: QueryId, payload: Vec<u8>) {
        self.out.push(Output::Reply { query, payload });
    }

    fn discard(&mut self, query: QueryId) {
        self.out.push(Output::Discard { query });
    }

    fn publish_on(&mut self, topic: Topic, payload: Vec<u8>) {
        self.out.push(Output::Publish { topic, payload });
    }

    fn health_tick(&mut self, io: &mut dyn Io) {
        let rows = self.health_rows(io);
        if self.config.health_log {
            for row in &rows {
                info!(target: "rlmesh_session::health", "{row}");
            }
        }
        self.out.push(Output::Health(rows));
        for step in self.auth.issuer().pending() {
            info!(
                robot = %step.robot,
                version = step.version,
                stage = step.stage,
                waiting = ?step.waiting,
                "stream key rotation pending",
            );
        }
    }

    fn sync_history(&mut self) {
        let Some(bulk) = self.config.history else {
            return;
        };
        let wanted: Wanted = self
            .authority
            .parts()
            .flat_map(|part| {
                [
                    part.stream().ok(),
                    part.applied_stream().and_then(Result::ok),
                ]
            })
            .flatten()
            .filter(|s| bulk || s.priority != crate::wire::ChannelPriority::Bulk)
            .map(|s| ((s.owner.clone(), s.path.clone()), s))
            .collect();
        self.out.push(Output::HistoryWanted(wanted));
    }

    fn record(&mut self, events: Vec<AuthorityEvent>, io: &mut dyn Io) {
        if events.is_empty() {
            return;
        }
        for event in events {
            info!(session = %self.config.session, "{event}");
            self.warn_of(&event);
            match &event {
                AuthorityEvent::Attached { participant, .. } => {
                    self.log_data_path(participant);
                    let generation = self.declare_echo(participant);
                    let offset = self.config.offset;
                    if self
                        .links
                        .get(participant)
                        .is_none_or(|link| link.generation != generation)
                    {
                        self.links.insert(
                            participant.clone(),
                            Link {
                                generation,
                                estimator: OffsetEstimator::new(offset),
                                stats: LinkStats::new(offset.window),
                                rejected: Vec::new(),
                                clock_refused: Vec::new(),
                                chunk_timing: Vec::new(),
                                chunks_accepted: 0,
                                datagram: None,
                            },
                        );
                    }
                }
                AuthorityEvent::Detached { participant, .. } => {
                    self.links.remove(participant);
                    let failed = self.auth.issuer().detach(participant);
                    self.failed.extend(failed);
                    let mut removed = None;
                    if let Ok(mut peers) = self.peers.write()
                        && let Some(peer) = peers.current.remove(participant)
                    {
                        peers.by_key.retain(|_, p| !Arc::ptr_eq(p, &peer));
                        removed = Some(peer.identity.generation);
                    }
                    if let Some(generation) = removed {
                        self.out.push(Output::PeerGone {
                            participant: participant.clone(),
                            generation,
                        });
                        self.out.push(Output::DropEcho {
                            participant: participant.clone(),
                            generation,
                        });
                    }
                }
                _ => {}
            }
            self.out.push(Output::Event(event));
        }
        let authority = &self.authority;
        self.auth
            .issuer()
            .end_tokens(|token| authority.leases().any(|l| l.token == token));
        self.sync_streams();
        self.sync_datagram(io);
        self.out.push(Output::Epoch(self.authority.epoch()));
        self.publish();
    }

    fn warn_of(&mut self, event: &AuthorityEvent) {
        let session = &self.config.session;
        let now = self.now();
        match event {
            AuthorityEvent::LeaseGranted { lease, part }
            | AuthorityEvent::LeaseRebound { lease, part, .. }
            | AuthorityEvent::LeasePreempted {
                by: lease,
                by_part: part,
                ..
            } => {
                self.leased.insert(lease.holder.clone());
                if let Some(robot) = part
                    .split_once(':')
                    .and_then(|(robot, _)| ParticipantId::new(robot).ok())
                {
                    self.leased.insert(robot);
                }
            }
            AuthorityEvent::Detached {
                participant,
                reason,
            } => {
                let leased = self.leased.remove(participant);
                if *reason != DetachReason::Requested
                    && leased
                    && let Some(held_back) = self.quiet.admit("dropped", participant.as_str(), now)
                {
                    warn!(%session, %participant, ?reason, held_back, "participant dropped from the session");
                }
            }
            AuthorityEvent::RobotHeld { robot, reason } => {
                if let Some(held_back) = self.quiet.admit("held", robot.as_str(), now) {
                    warn!(%session, %robot, reason = %reason.detail, code = ?reason.code, held_back, "robot held: it takes no lease until re-armed");
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests;
