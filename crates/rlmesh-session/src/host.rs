//! The session host: the single writer of authority state.
//!
//! One task owns the [`Authority`] and serialises handshakes, `ctl` queries, heartbeats,
//! liveliness changes and the expiry tick. Presence is heartbeats only: a liveliness delete
//! only makes the host check a participant's heartbeats sooner. Heartbeat echoes are sent from
//! the Zenoh callback, off the task, so queueing cannot inflate the measured round trip.
//!
//! **Who is speaking**: a participant attaches through the Noise IK handshake on `hs`, which
//! gives each process (a generation) its own `k_up` and `k_down`. Every `ctl` request and
//! heartbeat must be sealed under the `k_up` of the generation in effect, and every reply and
//! echo is sealed under its `k_down`; anything else is `UNAUTHENTICATED`. A newer generation
//! supersedes the older one. Request ids and a per-generation reply cache make a retried verb
//! idempotent. `host/state`, `host/view/*` and `host/health` are signed with the host's Ed25519
//! key.
//!
//! **Keys**: the host draws every other key, delivers it on `p/{participant}/keys` sealed under
//! the recipient's `k_down`, and retries until the recipient's `KeysAck`. A grant that mints a
//! token is applied only once every robot acknowledged its `k_cmd` and `k_obs`; the holder gets
//! its keys in the reply, and a retry of the pending request joins it.
//!
//! **Slow peers**: the host task never makes a send that could block on a link that stopped
//! reading. What it publishes is dropped for a congested link and sent again. The listening [`Transport`] cuts a link whose peer stopped reading.
//!
//! The host is a library ([`SessionHost::start`] on any [`Transport`]); `rlmesh host` runs one
//! in the foreground.

mod actor;
mod config;
mod datagram;
mod history;
mod peer;

pub use config::{HistoryConfig, HostConfig, KeepRecording};
pub use datagram::{BOARD_DATA_VAR, BoardData, DatagramRelay};

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use crate::wire::{AuthoritySnapshot, DeviceView, ParticipantId, SessionKeys};
use rlmesh_protocol::auth::issuer::GrantId;
use rlmesh_protocol::auth::{
    Credential, Device, HostAuth, HostIdentity, Keyring, LOCAL_DEVICE, Pin,
};
use rlmesh_protocol::crypto::{Rng, RngError, SignedSender};
use tokio::sync::{broadcast, mpsc, oneshot, watch};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use crate::authority::{Access, Authority, AuthorityConfig, AuthorityEvent, DeviceAccess};
use crate::error::SessionError;
use crate::host::actor::{Link, Waiting};
use crate::host::history::{HistoryStore, HistorySync};
use crate::host::peer::{SharedPeers, on_heartbeat_sample, on_report_sample};
use crate::metrics::ParticipantHealth;
use crate::transport::{CONTROL_PRIORITY, RESENT_CONGESTION, TrafficClass, Transport};

const HEARTBEAT_QUEUE: usize = 4096;
const PRESENCE_QUERY: Duration = Duration::from_millis(500);

/// The operating system's RNG: host keys, handshake ephemerals and
/// pairing nonces.
pub struct OsRng;

impl Rng for OsRng {
    fn fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), RngError> {
        use rand::TryRng;
        rand::rngs::SysRng
            .try_fill_bytes(dest)
            .map_err(|_| RngError)
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// A running session host. Dropping it stops the host task; prefer
/// [`SessionHost::shutdown`], which waits for it.
pub struct SessionHost {
    keys: SessionKeys,
    identity: Arc<HostIdentity>,
    snapshot: watch::Receiver<AuthoritySnapshot>,
    health: watch::Receiver<Vec<ParticipantHealth>>,
    events: broadcast::Sender<AuthorityEvent>,
    access: mpsc::UnboundedSender<AccessChange>,
    cancel: CancellationToken,
    task: Option<JoinHandle<()>>,
}

type AccessChange = (Change, oneshot::Sender<Result<(), SessionError>>);

#[derive(Debug)]
enum Change {
    /// A device's new entry.
    Access(String, DeviceAccess),
    /// A device it accepts from now on.
    Admit(Device),
    /// A device it no longer accepts.
    Revoke(String),
    /// A robot name's new pin, or none.
    Pin(ParticipantId, Option<Pin>),
}

impl SessionHost {
    /// Declares the host's queryables, subscribers and liveliness token, and
    /// starts its task. The authority snapshot is queryable once this
    /// returns.
    pub async fn start(transport: Transport, config: HostConfig) -> Result<Self, SessionError> {
        Self::start_with_rng(transport, config, Box::new(OsRng)).await
    }

    pub(crate) async fn start_with_rng(
        transport: Transport,
        config: HostConfig,
        mut rng: Box<dyn Rng + Send + Sync>,
    ) -> Result<Self, SessionError> {
        config.validate()?;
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
                access: access.clone(),
                rearm_robots: config.rearm_robots,
            },
        );
        let epoch = Arc::new(AtomicU64::new(authority.epoch().0));
        let control = transport.control().clone();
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
        let datagram = config.datagram.clone();
        auth.offer_datagram(datagram.as_ref().map(|relay| relay.offer()));
        let signer = config.identity.signer(host_instance);

        let (hb_tx, hb_rx) = mpsc::channel(HEARTBEAT_QUEUE);
        let peers: SharedPeers = Arc::default();
        let heartbeats = control
            .declare_subscriber(keys.heartbeats())
            .callback({
                let (keys, clock, epoch, peers) = (
                    keys.clone(),
                    config.clock.clone(),
                    epoch.clone(),
                    peers.clone(),
                );
                move |sample| {
                    let t2 = clock.now_ns();
                    on_heartbeat_sample(&keys, &*clock, &epoch, &peers, &hb_tx, &sample, t2);
                }
            })
            .await?;
        let reports = transport
            .session(TrafficClass::Data)
            .declare_subscriber(keys.reports())
            .callback({
                let (keys, peers) = (keys.clone(), peers.clone());
                move |sample| on_report_sample(&keys, &peers, &sample)
            })
            .await?;
        let handshakes = control.declare_queryable(keys.handshake()).await?;
        let ctl = control.declare_queryable(keys.ctl()).await?;
        let state = control.declare_queryable(keys.host_state()).await?;
        let views = control.declare_queryable(keys.host_views()).await?;
        let presence = control
            .liveliness()
            .declare_subscriber(keys.participants())
            .history(true)
            .await?;
        let publisher = control
            .declare_publisher(keys.host_state())
            .priority(CONTROL_PRIORITY)
            .congestion_control(RESENT_CONGESTION)
            .express(true)
            .await?;
        let health_out = control
            .declare_publisher(keys.host_health())
            .congestion_control(zenoh::qos::CongestionControl::Drop)
            .await?;
        let host_keys = Arc::new(Mutex::new(Keyring::new(None, 0)));
        let store = HistoryStore {
            depth: config.history.depth.max(1),
            clock: Some(config.clock.clone()),
            rings: Arc::default(),
            peers: peers.clone(),
            access: Arc::new(RwLock::new(access)),
        };
        let history = transport
            .session(TrafficClass::Data)
            .declare_queryable(keys.histories())
            .callback({
                let (store, keys) = (store.clone(), keys.clone());
                move |query| store.serve(&keys, &query)
            })
            .await?;
        // Declared last: once a participant sees the token, every queryable above is reachable
        // (Zenoh keeps declaration order per link).
        let token = control
            .liveliness()
            .declare_token(keys.host_liveliness())
            .await?;

        let initial = authority.snapshot(Vec::new(), config.clock.now_ns());
        let (snapshot_tx, snapshot) = watch::channel(initial);
        let (health_tx, health) = watch::channel(Vec::new());
        let (events, _) = broadcast::channel(256);
        let cancel = CancellationToken::new();
        let (access_tx, access_rx) = mpsc::unbounded_channel();

        let identity = config.identity.clone();
        let history_sync = config
            .history
            .enabled
            .then(|| {
                HistorySync::start(
                    transport.clone(),
                    keys.clone(),
                    store.clone(),
                    epoch.clone(),
                    host_keys.clone(),
                )
            })
            .transpose()?;
        let mut actor = HostActor {
            transport,
            peers,
            auth,
            signer,
            views: BTreeMap::new(),
            last_publish_ns: 0,
            keys: keys.clone(),
            config,
            authority,
            links: BTreeMap::new(),
            epoch,
            publisher,
            health_out,
            snapshot_tx,
            health_tx,
            events: events.clone(),
            store,
            history: history_sync,
            host_keys,
            waiting: HashMap::new(),
            failed: Vec::new(),
            last_keep: None,
            quiet: crate::quiet::Quiet::default(),
            leased: std::collections::HashSet::new(),
            datagram: datagram.map(actor::DatagramSession::new),
            rng,
        };
        actor.publish().await;
        info!(session = %actor.config.session, key = actor.keys.prefix(), "session host up");

        let task = tokio::spawn({
            let cancel = cancel.clone();
            async move {
                actor
                    .run(
                        cancel,
                        hb_rx,
                        access_rx,
                        (handshakes, ctl, state, views),
                        presence,
                    )
                    .await;
                drop(token);
                drop(heartbeats);
                drop(reports);
                drop(history);
                if let Some(history) = actor.history.take() {
                    history.stop().await;
                }
                actor.store.clear();
            }
        });

        Ok(Self {
            keys,
            identity,
            snapshot,
            health,
            events,
            access: access_tx,
            cancel,
            task: Some(task),
        })
    }

    /// Changes `device`'s entry at runtime: its
    /// participants that embody a robot lose every lease they hold, the
    /// others are detached (`ACCESS_CHANGED`) and re-attach under the new
    /// entry, and every stream key it can no longer read rotates.
    ///
    /// # Errors
    /// [`SessionError::Config`] for a device the host doesn't know (or
    /// `local`, which may do everything); [`SessionError::Closed`] once the
    /// host stopped.
    pub async fn set_access(&self, device: &str, access: DeviceAccess) -> Result<(), SessionError> {
        self.change(Change::Access(device.to_string(), access))
            .await
    }

    /// Accepts `device` from now on, with its entry: a device enrolled
    /// while the host runs.
    ///
    /// # Errors
    /// [`SessionError::Config`] for `local` or a device it knows already
    /// (change that one with [`Self::set_access`]); [`SessionError::Closed`]
    /// once the host stopped.
    pub async fn admit(&self, device: Device) -> Result<(), SessionError> {
        self.change(Change::Admit(device)).await
    }

    /// Revokes `device`: its handshakes are refused from
    /// now on, every participant of it is detached (`REVOKED`), robots it
    /// embodies too, and every stream key it could read rotates. The names
    /// it is bound to stay bound.
    ///
    /// # Errors
    /// As [`Self::set_access`].
    pub async fn revoke(&self, device: &str) -> Result<(), SessionError> {
        self.change(Change::Revoke(device.to_string())).await
    }

    /// Pins robot name `robot`, or unpins it (`None`): its device is checked
    /// at every handshake and its board at every declare. A moved or removed pin
    /// detaches the robot's current
    /// embodiment as lost (`ROBOT_LOST`: an ACTIVE session goes SAFE); a
    /// first pin to the device that embodies it changes nothing.
    ///
    /// # Errors
    /// [`SessionError::Closed`] once the host stopped.
    pub async fn pin(&self, robot: &ParticipantId, pin: Option<Pin>) -> Result<(), SessionError> {
        self.change(Change::Pin(robot.clone(), pin)).await
    }

    async fn change(&self, change: Change) -> Result<(), SessionError> {
        let (done, applied) = oneshot::channel();
        self.access
            .send((change, done))
            .map_err(|_| SessionError::Closed)?;
        applied.await.map_err(|_| SessionError::Closed)?
    }

    /// The session's keys.
    pub fn keys(&self) -> &SessionKeys {
        &self.keys
    }

    /// The credential of a participant holding this host's address (device
    /// `local`).
    pub fn credential(&self) -> Credential {
        self.identity.local_credential()
    }

    /// The latest authority snapshot.
    pub fn snapshot(&self) -> AuthoritySnapshot {
        self.snapshot.borrow().clone()
    }

    /// Every new snapshot.
    pub fn watch(&self) -> watch::Receiver<AuthoritySnapshot> {
        self.snapshot.clone()
    }

    /// Per-participant link health, as of the last health interval.
    pub fn health(&self) -> Vec<ParticipantHealth> {
        self.health.borrow().clone()
    }

    /// Every health interval.
    pub fn watch_health(&self) -> watch::Receiver<Vec<ParticipantHealth>> {
        self.health.clone()
    }

    /// Every authority event from now on.
    pub fn events(&self) -> broadcast::Receiver<AuthorityEvent> {
        self.events.subscribe()
    }

    /// Stops the host task and undeclares everything it declared.
    pub async fn shutdown(mut self) {
        self.cancel.cancel();
        if let Some(task) = self.task.take()
            && let Err(err) = task.await
        {
            warn!(%err, "session host task failed");
        }
    }
}

impl Drop for SessionHost {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

struct HostActor {
    transport: Transport,
    peers: SharedPeers,
    auth: HostAuth,
    /// Signs `host/state`, `host/view/*` and `host/health`: one publication
    /// counter.
    signer: SignedSender,
    /// The device view last published to each robot that asked for one.
    views: BTreeMap<ParticipantId, DeviceView>,
    /// Host clock at the last snapshot publish.
    last_publish_ns: i64,
    keys: SessionKeys,
    config: HostConfig,
    authority: Authority,
    links: BTreeMap<ParticipantId, Link>,
    /// Shared with the echo callback.
    epoch: Arc<AtomicU64>,
    publisher: zenoh::pubsub::Publisher<'static>,
    /// Signed `host/health`.
    health_out: zenoh::pubsub::Publisher<'static>,
    snapshot_tx: watch::Sender<AuthoritySnapshot>,
    health_tx: watch::Sender<Vec<ParticipantHealth>>,
    events: broadcast::Sender<AuthorityEvent>,
    store: HistoryStore,
    /// The history subscriptions' thread, when history is on.
    history: Option<HistorySync>,
    /// The host's own receivers of every stream key: what the history
    /// store opens samples with.
    host_keys: Arc<Mutex<Keyring>>,
    /// Grants waiting for their robots' keys.
    waiting: HashMap<GrantId, Waiting>,
    /// Grants a participant's end failed, still to answer.
    failed: Vec<GrantId>,
    /// Host clock at the last Keep.
    last_keep: Option<i64>,
    /// Warnings held back while their subject's last one is recent.
    quiet: crate::quiet::Quiet,
    /// Participants a lease has bound (holders and their robots): losing one
    /// stops motion, so it warns; any other leaving is a lockstep peer's
    /// normal end.
    leased: std::collections::HashSet<ParticipantId>,
    /// Its robots on the host's datagram path, when it offers one.
    datagram: Option<actor::DatagramSession>,
    /// Every key, nonce and id the host draws.
    rng: Box<dyn Rng + Send + Sync>,
}

pub(crate) async fn token_declared(
    control: &zenoh::Session,
    key: &zenoh::key_expr::KeyExpr<'_>,
) -> bool {
    let Ok(replies) = control.liveliness().get(key).timeout(PRESENCE_QUERY).await else {
        return false;
    };
    let mut present = false;
    while let Ok(reply) = replies.recv_async().await {
        present |= reply.result().is_ok();
    }
    present
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::TransportConfig;
    use crate::wire::{SessionId, TenantId, codec};
    use rlmesh_protocol::crypto::signed;

    struct Counter(u64);

    impl Rng for Counter {
        fn fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), RngError> {
            for byte in dest {
                self.0 = self
                    .0
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                *byte = (self.0 >> 56) as u8;
            }
            Ok(())
        }
    }

    async fn ask(control: &zenoh::Session, key: String, payload: Option<Vec<u8>>) -> Vec<u8> {
        let mut get = control.get(key).timeout(Duration::from_secs(5));
        if let Some(payload) = payload {
            get = get.payload(payload);
        }
        let replies = get.await.expect("get");
        let reply = replies.recv_async().await.expect("a reply");
        reply
            .result()
            .expect("ok")
            .payload()
            .to_bytes()
            .into_owned()
    }

    async fn first_draws(config: HostConfig) -> (u64, Vec<u8>) {
        let transport = Transport::open(&TransportConfig::shared(&[], &[]))
            .await
            .expect("transport");
        let host =
            SessionHost::start_with_rng(transport.clone(), config.clone(), Box::new(Counter(7)))
                .await
                .expect("host");
        let control = transport.control();
        let state = ask(control, host.keys().host_state(), None).await;
        let instance = signed::peek(&state).expect("signed").header.host_instance;
        let participant = ParticipantId::new("arm").expect("id");
        let (_, hello) = host
            .credential()
            .start(
                &mut Counter(11),
                config.tenant.as_str(),
                &config.session.to_string(),
                instance,
                &participant,
            )
            .expect("msg 1");
        let request = codec::encode_handshake_request(&hello);
        let msg2 = ask(control, host.keys().handshake(), Some(request)).await;
        host.shutdown().await;
        transport.close().await.expect("close");
        (instance, msg2)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn hosts_drawing_from_one_seed_draw_the_same_instance_and_keys() {
        let config = HostConfig::new(TenantId::new("seeded").expect("tenant"), SessionId::new());
        let (instance, msg2) = first_draws(config.clone()).await;
        let again = first_draws(config).await;
        assert_eq!((instance, &msg2), (again.0, &again.1));
        let reply = codec::decode_handshake_reply(&msg2).expect("decodes");
        assert!(reply.is_ok(), "{reply:?}");
    }
}
