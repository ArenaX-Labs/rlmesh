//! A multi-session host: one [`SessionHost`] per session of a tenant,
//! started when its first participant appears and stopped when its last
//! one leaves.
//!
//! The server watches every participant's liveliness token in its tenant
//! (`{tenant}/s/*/p/*`) and starts that session's host on the same transport,
//! so a participant finds it as it would a host started ahead of it. The
//! server's queryable (`{tenant}/server`) tells a participant a host here will
//! serve its session, so one that finds only other sessions' hosts fails at
//! once.
//!
//! A session stopped with [`SessionServer::stop`] is never started again for
//! a straggler.
//!
//! With recording on ([`SessionServer::start_recording`]), each session also
//! gets a recorder that joins as the observer [`RECORDER`]. It never counts as
//! a member: the session still stops when its last other participant leaves.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::Arc;

use tokio::sync::{Mutex, mpsc};
use tracing::{info, warn};
use zenoh::Wait;
use zenoh::sample::SampleKind;

use crate::auth::{Device, Pin};
use crate::error::SessionError;
use crate::host::{HostConfig, SessionHost, token_declared};
#[cfg(feature = "record")]
use crate::participant::{Participant, ParticipantConfig};
#[cfg(feature = "record")]
use crate::record::{Recorder, Rolling};
use crate::transport::Transport;
use crate::wire::keys::{session_of, session_server, tenant_participants};
use crate::wire::{AuthoritySnapshot, ParticipantId, SessionId};
#[cfg(feature = "record")]
use crate::wire::{PriorityClass, Role};

type Hosts = Arc<Mutex<HashMap<SessionId, SessionHost>>>;

type Stopped = Arc<std::sync::Mutex<HashSet<SessionId>>>;

type Table = Arc<std::sync::Mutex<(Vec<Device>, BTreeMap<ParticipantId, Pin>)>>;

/// The id the server's own recorder joins each session as.
pub const RECORDER: &str = "_recorder";

#[cfg(feature = "record")]
type Recorders = Arc<Mutex<HashMap<SessionId, tokio::task::JoinHandle<Option<Recorder>>>>>;

type Presence = (bool, SessionId, String);

fn member_change(joined: bool, key: &str, tenant: &str, recording: bool) -> Option<Presence> {
    let (key_tenant, session) = session_of(key)?;
    let recorder = recording && key.rsplit('/').next() == Some(RECORDER);
    (key_tenant == tenant && !recorder).then(|| (joined, session, key.to_string()))
}

struct Changes {
    arriving: mpsc::UnboundedReceiver<Presence>,
    queued: VecDeque<Presence>,
}

impl Changes {
    async fn next(&mut self) -> Option<Presence> {
        match self.queued.pop_front() {
            Some(change) => Some(change),
            None => self.arriving.recv().await,
        }
    }

    fn arrival_queued(&mut self, session: SessionId) -> bool {
        while let Ok(change) = self.arriving.try_recv() {
            self.queued.push_back(change);
        }
        self.queued
            .iter()
            .any(|(joined, of, _)| *joined && *of == session)
    }
}

/// A running multi-session host. Dropping it stops its sessions; prefer
/// [`SessionServer::shutdown`], which waits for them.
pub struct SessionServer {
    hosts: Hosts,
    stopped: Stopped,
    table: Table,
    #[cfg(feature = "record")]
    recorders: Recorders,
    limit: Arc<std::sync::atomic::AtomicUsize>,
    unclaimed_ns: Arc<std::sync::atomic::AtomicU64>,
    reaper: tokio::task::JoinHandle<()>,
    _server: zenoh::query::Queryable<()>,
    _watch: zenoh::pubsub::Subscriber<()>,
}

const UNCLAIMED: std::time::Duration = std::time::Duration::from_secs(10);

async fn member_left(members: &mut HashSet<String>, key: &str, control: &zenoh::Session) -> bool {
    if members.contains(key)
        && let Ok(expr) = zenoh::key_expr::KeyExpr::try_from(key)
        && token_declared(control, &expr).await
    {
        return false;
    }
    members.remove(key);
    true
}

impl SessionServer {
    /// Serves every session of `config.tenant` on `transport`, each with
    /// `config` (its `session` replaced), starting `config.session` at once.
    pub async fn start(transport: Transport, config: HostConfig) -> Result<Self, SessionError> {
        Self::serve(
            transport,
            config,
            #[cfg(feature = "record")]
            None,
        )
        .await
    }

    /// [`Self::start`], recording every session it hosts into `rolling`
    /// ([`Recorder::start_rolling`]).
    #[cfg(feature = "record")]
    pub async fn start_recording(
        transport: Transport,
        config: HostConfig,
        rolling: Rolling,
    ) -> Result<Self, SessionError> {
        Self::serve(transport, config, Some(rolling)).await
    }

    async fn serve(
        transport: Transport,
        #[cfg_attr(not(feature = "record"), allow(unused_mut))] mut config: HostConfig,
        #[cfg(feature = "record")] rolling: Option<Rolling>,
    ) -> Result<Self, SessionError> {
        #[cfg(feature = "record")]
        if let Some(rolling) = rolling.clone() {
            config.keep = Some(Arc::new(move |session, label| {
                crate::record::keep(&rolling, session, label)
                    .map(|dir| dir.display().to_string())
                    .map_err(|err| err.to_string())
            }));
        }
        let hosts: Hosts = Arc::default();
        let stopped: Stopped = Arc::default();
        let table: Table = Arc::new(std::sync::Mutex::new((
            config.devices.clone(),
            config.pins.clone(),
        )));
        #[cfg(feature = "record")]
        let recorders: Recorders = Arc::default();
        #[cfg(feature = "record")]
        let recording = rolling.is_some();
        #[cfg(not(feature = "record"))]
        let recording = false;
        #[cfg(feature = "record")]
        let record = {
            let (transport, config) = (transport.clone(), config.clone());
            move |session: SessionId| {
                let rolling = rolling.clone()?;
                let (transport, config) = (transport.ridden(), config.clone());
                Some(tokio::spawn(async move {
                    let id = ParticipantId::new(RECORDER).ok()?;
                    let mut participant = ParticipantConfig::new(
                        config.tenant.clone(),
                        session,
                        id,
                        vec![Role::Observer],
                        PriorityClass::Scripted,
                    );
                    participant.clock = config.clock.clone();
                    participant.credential = Some(config.identity.local_credential());
                    let recorded = async {
                        let participant = Participant::attach(transport, participant).await?;
                        Recorder::start_rolling(Arc::new(participant), rolling, session).await
                    };
                    match recorded.await {
                        Ok(recorder) => Some(recorder),
                        Err(err) => {
                            warn!(%session, %err, "session not recorded");
                            None
                        }
                    }
                }))
            }
        };
        hosts.lock().await.insert(
            config.session,
            SessionHost::start(transport.clone(), config.clone()).await?,
        );
        #[cfg(feature = "record")]
        if let Some(started) = record(config.session) {
            recorders.lock().await.insert(config.session, started);
        }
        let control = transport.control().clone();
        let tenant_id = config.tenant.clone();
        let tenant = config.tenant.to_string();
        let limit = Arc::new(std::sync::atomic::AtomicUsize::new(usize::MAX));
        let unclaimed_ns = Arc::new(std::sync::atomic::AtomicU64::new(
            u64::try_from(UNCLAIMED.as_nanos()).unwrap_or(u64::MAX),
        ));
        let unclaimed: Arc<std::sync::Mutex<HashMap<SessionId, std::time::Instant>>> =
            Arc::default();
        // Presence changes are applied in order, by one task.
        let (changed, arriving) = mpsc::unbounded_channel::<Presence>();
        let mut changes = Changes {
            arriving,
            queued: VecDeque::new(),
        };
        tokio::spawn({
            let hosts = hosts.clone();
            let stopped = stopped.clone();
            let table = table.clone();
            let limit = limit.clone();
            let unclaimed = unclaimed.clone();
            let transport = transport.clone();
            #[cfg(feature = "record")]
            let recorders = recorders.clone();
            let control = control.clone();
            async move {
                let mut present: HashMap<SessionId, HashSet<String>> = HashMap::new();
                while let Some((joined, session, key)) = changes.next().await {
                    let members = present.entry(session).or_default();
                    if joined {
                        members.insert(key);
                    } else if !member_left(members, &key, &control).await {
                        continue;
                    }
                    let empty = members.is_empty();
                    if empty {
                        present.remove(&session);
                    }
                    let mut hosts = hosts.lock().await;
                    let stopped = stopped
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .contains(&session);
                    if !empty && !stopped && !hosts.contains_key(&session) {
                        let max = limit.load(std::sync::atomic::Ordering::Relaxed);
                        if hosts.len() >= max {
                            warn!(%session, max, "session not started: at the session limit");
                            continue;
                        }
                        let (devices, pins) = table
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .clone();
                        let config = HostConfig {
                            session,
                            devices,
                            pins,
                            ..config.clone()
                        };
                        match SessionHost::start(transport.clone(), config).await {
                            Ok(host) => {
                                info!(%session, "session started for its first participant");
                                hosts.insert(session, host);
                                unclaimed
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                                    .insert(session, std::time::Instant::now());
                                #[cfg(feature = "record")]
                                if let Some(started) = record(session) {
                                    recorders.lock().await.insert(session, started);
                                }
                            }
                            Err(err) => warn!(%session, %err, "session did not start"),
                        }
                    // Someone queued behind the last one to leave may already be shaking hands.
                    } else if empty
                        && !joined
                        && !stopped
                        && !changes.arrival_queued(session)
                        && let Some(host) = hosts.remove(&session)
                    {
                        info!(%session, "session stopped: its last participant left");
                        #[cfg(feature = "record")]
                        finish_recorder(&recorders, session).await;
                        host.shutdown().await;
                    }
                }
            }
        });
        let watch = control
            .liveliness()
            .declare_subscriber(tenant_participants(&tenant_id))
            .history(true)
            .callback(move |sample| {
                let joined = sample.kind() == SampleKind::Put;
                let key = sample.key_expr().as_str();
                if let Some(change) = member_change(joined, key, &tenant, recording) {
                    let _ = changed.send(change);
                }
            })
            .await?;
        let reaper = tokio::spawn({
            let (hosts, stopped, unclaimed) = (hosts.clone(), stopped.clone(), unclaimed.clone());
            let after = unclaimed_ns.clone();
            #[cfg(feature = "record")]
            let recorders = recorders.clone();
            async move {
                let mut tick = tokio::time::interval(std::time::Duration::from_secs(1));
                loop {
                    tick.tick().await;
                    let due: Vec<SessionId> = unclaimed
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .iter()
                        .filter(|(_, at)| {
                            at.elapsed()
                                >= std::time::Duration::from_nanos(
                                    after.load(std::sync::atomic::Ordering::Relaxed),
                                )
                        })
                        .map(|(s, _)| *s)
                        .collect();
                    for session in due {
                        unclaimed
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .remove(&session);
                        let stopped = stopped
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .contains(&session);
                        let mut hosts = hosts.lock().await;
                        let claimed = hosts.get(&session).is_none_or(|host| {
                            host.snapshot()
                                .roster
                                .iter()
                                .any(|p| p.id.as_str() != RECORDER)
                        });
                        if stopped || claimed {
                            continue;
                        }
                        if let Some(host) = hosts.remove(&session) {
                            warn!(%session, "session stopped: no participant attached to it");
                            #[cfg(feature = "record")]
                            finish_recorder(&recorders, session).await;
                            host.shutdown().await;
                        }
                    }
                }
            }
        });
        let server = control
            .declare_queryable(session_server(&tenant_id))
            .callback(|query| {
                let key = query.key_expr().clone();
                let _ = query.reply(key, Vec::<u8>::new()).wait();
            })
            .await?;
        Ok(Self {
            hosts,
            stopped,
            table,
            #[cfg(feature = "record")]
            recorders,
            limit,
            unclaimed_ns,
            reaper,
            _server: server,
            _watch: watch,
        })
    }

    /// Hosts at most `max` sessions: a participant naming another session past
    /// it finds no host. A session started for a participant's token stops
    /// within 10 s unless a participant attached to it.
    pub fn limit_sessions(&self, max: usize) {
        self.limit
            .store(max.max(1), std::sync::atomic::Ordering::Relaxed);
    }

    /// How long a session started for a participant's token waits for a
    /// participant to attach before it stops (default 10 s).
    pub fn stop_unclaimed_after(&self, after: std::time::Duration) {
        self.unclaimed_ns.store(
            u64::try_from(after.as_nanos()).unwrap_or(u64::MAX),
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    /// The sessions it hosts.
    pub async fn sessions(&self) -> Vec<SessionId> {
        self.hosts.lock().await.keys().copied().collect()
    }

    /// Every session's participants' link health, as of each host's last
    /// health interval.
    pub async fn health(&self) -> Vec<(SessionId, Vec<crate::ParticipantHealth>)> {
        self.hosts
            .lock()
            .await
            .iter()
            .map(|(id, host)| (*id, host.health()))
            .collect()
    }

    /// Every session's latest authority snapshot.
    pub async fn snapshots(&self) -> Vec<AuthoritySnapshot> {
        self.hosts
            .lock()
            .await
            .values()
            .map(SessionHost::snapshot)
            .collect()
    }

    /// Replaces the devices and pins every session accepts, now and from
    /// now on (rlmeshd's `devices.toml`): a device gone is
    /// revoked, a new one admitted, a changed entry or pin applied (see
    /// [`SessionHost`]'s `set_access`, `admit`, `revoke` and `pin`).
    pub async fn set_devices(&self, devices: Vec<Device>, pins: BTreeMap<ParticipantId, Pin>) {
        let hosts = self.hosts.lock().await;
        let (old, old_pins) = std::mem::replace(
            &mut *self
                .table
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            (devices.clone(), pins.clone()),
        );
        for (session, host) in hosts.iter() {
            if let Err(err) = apply(host, (&old, &old_pins), (&devices, &pins)).await {
                warn!(%session, %err, "device table not applied");
            }
        }
    }

    /// Stops `session` (participants see its host leave).
    pub async fn stop(&self, session: SessionId) {
        self.stopped
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(session);
        let host = self.hosts.lock().await.remove(&session);
        if let Some(host) = host {
            #[cfg(feature = "record")]
            finish_recorder(&self.recorders, session).await;
            host.shutdown().await;
            info!(%session, "session stopped");
        }
    }

    /// Stops every session (participants see their hosts leave).
    pub async fn shutdown(&self) {
        self.reaper.abort();
        #[cfg(feature = "record")]
        {
            let sessions: Vec<SessionId> = self.recorders.lock().await.keys().copied().collect();
            for session in sessions {
                finish_recorder(&self.recorders, session).await;
            }
        }
        let hosts: Vec<SessionHost> = self.hosts.lock().await.drain().map(|(_, h)| h).collect();
        for host in hosts {
            host.shutdown().await;
        }
    }
}

async fn apply(
    host: &SessionHost,
    (old, old_pins): (&[Device], &BTreeMap<ParticipantId, Pin>),
    (new, pins): (&[Device], &BTreeMap<ParticipantId, Pin>),
) -> Result<(), SessionError> {
    for was in old {
        match new.iter().find(|d| d.id == was.id) {
            Some(now) if now.public == was.public => {
                if now.access != was.access {
                    host.set_access(&now.id, now.access.clone()).await?;
                }
            }
            _ => host.revoke(&was.id).await?,
        }
    }
    for now in new {
        if !old.iter().any(|d| d.id == now.id && d.public == now.public) {
            host.admit(now.clone()).await?;
        }
    }
    let robots: std::collections::BTreeSet<&ParticipantId> =
        old_pins.keys().chain(pins.keys()).collect();
    for robot in robots {
        if old_pins.get(robot) != pins.get(robot) {
            host.pin(robot, pins.get(robot).cloned()).await?;
        }
    }
    Ok(())
}

#[cfg(feature = "record")]
async fn finish_recorder(recorders: &Recorders, session: SessionId) {
    let started = recorders.lock().await.remove(&session);
    if let Some(started) = started
        && let Ok(Some(recorder)) = started.await
        && let Err(err) = recorder.finish().await
    {
        warn!(%session, %err, "recording did not finish cleanly");
    }
}

impl Drop for SessionServer {
    fn drop(&mut self) {
        self.reaper.abort();
    }
}

#[cfg(test)]
mod tests {
    use std::net::{IpAddr, Ipv4Addr};

    use super::*;
    use crate::transport::open_local_listener;
    use crate::wire::{ParticipantId, SessionKeys};

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_late_delete_of_a_rejoined_members_old_token_keeps_it_beside_others() {
        let (transport, _) = open_local_listener(IpAddr::from(Ipv4Addr::LOCALHOST))
            .await
            .expect("transport");
        let control = transport.control();
        let (a, b) = ("rlmesh/test/members/a", "rlmesh/test/members/b");
        let token = control.liveliness().declare_token(a).await.expect("token");
        let mut members: HashSet<String> = [a.to_string(), b.to_string()].into();
        assert!(!member_left(&mut members, a, control).await);
        assert!(members.contains(a), "a rejoined member stays tracked");
        assert!(member_left(&mut members, b, control).await);
        assert_eq!(members, HashSet::from([a.to_string()]));
        token.undeclare().await.expect("undeclare");
        assert!(member_left(&mut members, a, control).await);
        assert!(members.is_empty(), "{members:?}");
        transport.close().await.expect("close");
    }

    #[test]
    fn a_change_is_a_member_of_the_tenant_joining_or_leaving_its_session() {
        let session = SessionId::new();
        let arm = format!("rlmesh/v2/cell/s/{session}/p/arm");
        let recorder = format!("rlmesh/v2/cell/s/{session}/p/{RECORDER}");
        for (key, tenant, recording, member) in [
            (&arm, "cell", true, true),
            (&arm, "other", false, false),
            (&recorder, "cell", false, true),
            (&recorder, "cell", true, false),
        ] {
            let change = member.then(|| (true, session, key.clone()));
            assert_eq!(member_change(true, key, tenant, recording), change, "{key}");
        }
        assert_eq!(
            member_change(true, "rlmesh/v2/cell/server", "cell", true),
            None
        );
    }

    #[tokio::test]
    async fn only_a_later_arrival_in_its_own_session_counts_as_joining_it() {
        let (changed, arriving) = mpsc::unbounded_channel();
        let mut changes = Changes {
            arriving,
            queued: VecDeque::new(),
        };
        let (arm, other) = (SessionId::new(), SessionId::new());
        let sent = [
            (true, arm, "one"),
            (false, arm, "one"),
            (true, other, "three"),
            (false, arm, "zero"),
            (true, arm, "two"),
            (false, arm, "two"),
        ]
        .map(|(joined, session, key)| (joined, session, key.to_string()));
        for change in &sent {
            changed.send(change.clone()).expect("sent");
        }
        drop(changed);
        let mut taken = Vec::new();
        let mut arrivals = Vec::new();
        while let Some(change) = changes.next().await {
            taken.push(change);
            arrivals.push(changes.arrival_queued(arm));
        }
        assert_eq!(taken, sent, "looking ahead changes no order");
        assert_eq!(arrivals, [true, true, true, true, false, false]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_session_goes_on_when_someone_joins_behind_the_last_one_to_leave() {
        let (transport, _) = open_local_listener(IpAddr::from(Ipv4Addr::LOCALHOST))
            .await
            .expect("transport");
        let tenant = crate::wire::TenantId::new("joiner").expect("tenant");
        let session = SessionId::new();
        let keys = SessionKeys::new(&tenant, session);
        let host = keys.host_liveliness();
        let [one, two] =
            ["one", "two"].map(|name| keys.participant(&ParticipantId::new(name).expect("id")));
        let server =
            SessionServer::start(transport.clone(), HostConfig::new(tenant.clone(), session))
                .await
                .expect("server");
        let control = transport.control();
        let tokens = control
            .liveliness()
            .declare_subscriber(format!("rlmesh/v2/{tenant}/s/**"))
            .history(true)
            .await
            .expect("subscriber");
        let next = async |kind: SampleKind, wanted: &str| {
            loop {
                let sample = tokens.recv_async().await.expect("a token");
                let key = sample.key_expr().as_str();
                if (sample.kind(), key) == (kind, wanted) {
                    return;
                }
                assert_ne!((sample.kind(), key), (SampleKind::Delete, host.as_str()));
            }
        };
        let token = async |key: String| {
            control
                .liveliness()
                .declare_token(key)
                .await
                .expect("token")
        };
        next(SampleKind::Put, &host).await;

        let held = server.hosts.lock().await;
        let one = token(one).await;
        one.undeclare().await.expect("undeclare");
        let two = token(two).await;
        let last = SessionKeys::new(&tenant, SessionId::new());
        let marker = last.participant(&ParticipantId::new("marker").expect("id"));
        let _marker = token(marker.clone()).await;
        next(SampleKind::Put, &marker).await;
        drop(held);
        next(SampleKind::Put, &last.host_liveliness()).await;

        two.undeclare().await.expect("undeclare");
        next(SampleKind::Delete, &host).await;
        server.shutdown().await;
        transport.close().await.expect("close");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_token_alone_keeps_no_session_and_sessions_stop_at_the_limit() {
        let (transport, _) = open_local_listener(IpAddr::from(Ipv4Addr::LOCALHOST))
            .await
            .expect("transport");
        let tenant = crate::wire::TenantId::new("limits").expect("tenant");
        let config = HostConfig::new(tenant.clone(), SessionId::new());
        let server = SessionServer::start(transport.clone(), config)
            .await
            .expect("server");
        server.stop_unclaimed_after(std::time::Duration::from_millis(300));
        let token = |session: SessionId| {
            let control = transport.control().clone();
            let key = format!("rlmesh/v2/{tenant}/s/{session}/p/stranger");
            async move {
                control
                    .liveliness()
                    .declare_token(key)
                    .await
                    .expect("token")
            }
        };
        let wait_for = |want: usize| {
            let server = &server;
            async move {
                for _ in 0..200 {
                    if server.sessions().await.len() == want {
                        return true;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                }
                false
            }
        };
        let stranger = SessionId::new();
        let _token = token(stranger).await;
        assert!(wait_for(2).await, "a token starts its session");
        assert!(wait_for(1).await, "no participant attached: it stops");

        server.limit_sessions(1);
        let _other = token(SessionId::new()).await;
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        assert_eq!(
            server.sessions().await.len(),
            1,
            "at the limit, none starts"
        );
        server.shutdown().await;
        transport.close().await.expect("close");
    }
}
