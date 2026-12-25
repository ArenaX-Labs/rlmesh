//! The host task never makes a send that could block on a link that stopped reading.

mod actor;
mod config;
mod datagram;
mod history;
mod peer;
mod state;

pub use config::{HistoryConfig, HostConfig, KeepRecording};
pub use datagram::{BOARD_DATA_VAR, BoardData, DatagramRelay};

use std::collections::HashMap;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use crate::wire::{AuthoritySnapshot, ParticipantId, SessionKeys};
use rlmesh_protocol::auth::{Credential, Device, HostIdentity, Pin};
use rlmesh_protocol::crypto::{Rng, RngError};
use tokio::sync::{broadcast, mpsc, oneshot, watch};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use crate::authority::{AuthorityEvent, DeviceAccess, Kept};
use crate::error::SessionError;
use crate::host::actor::{HostActor, Periods, Ports, Routes};
use crate::host::history::{HistoryStore, HistorySync};
use crate::host::peer::{HeartbeatSink, Seals, on_heartbeat_sample, on_report_sample};
use crate::host::state::{HostState, Settings};
use crate::metrics::ParticipantHealth;
use crate::transport::{CONTROL_PRIORITY, RESENT_CONGESTION, TrafficClass, Transport};

const HEARTBEAT_QUEUE: usize = 4096;
const REPORT_QUEUE: usize = 4096;
const PRESENCE_QUERY: Duration = Duration::from_millis(500);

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

pub struct SessionHost {
    keys: SessionKeys,
    identity: Arc<HostIdentity>,
    snapshot: watch::Receiver<AuthoritySnapshot>,
    health: watch::Receiver<Vec<ParticipantHealth>>,
    events: broadcast::Sender<AuthorityEvent>,
    access: mpsc::UnboundedSender<AccessChange>,
    cancel: CancellationToken,
    task: Option<JoinHandle<Kept>>,
}

type AccessChange = (Change, oneshot::Sender<Result<(), SessionError>>);

#[derive(Debug)]
enum Change {
    Access(String, DeviceAccess),
    Admit(Device),
    Revoke(String),
    Pin(ParticipantId, Option<Pin>),
}

impl SessionHost {
    pub async fn start(transport: Transport, config: HostConfig) -> Result<Self, SessionError> {
        Self::start_with_rng(transport, config, Box::new(OsRng)).await
    }

    pub(crate) async fn start_with_rng(
        transport: Transport,
        config: HostConfig,
        rng: Box<dyn Rng + Send + Sync>,
    ) -> Result<Self, SessionError> {
        config.validate()?;
        let state = HostState::new(settings(&config), rng, config.clock.now_ns())?;
        let keys = state.keys().clone();
        let epoch = Arc::new(AtomicU64::new(state.epoch().0));
        let control = transport.control().clone();

        let (hb_tx, hb_rx) = mpsc::channel(HEARTBEAT_QUEUE);
        let seals = Seals::default();
        let echoes = Arc::default();
        let heartbeats = control
            .declare_subscriber(keys.heartbeats())
            .callback({
                let sink = HeartbeatSink {
                    keys: keys.clone(),
                    clock: config.clock.clone(),
                    epoch: epoch.clone(),
                    seals: seals.clone(),
                    echoes: Arc::clone(&echoes),
                    queue: hb_tx,
                };
                move |sample| {
                    let t2 = sink.clock.now_ns();
                    on_heartbeat_sample(&sink, &sample, t2);
                }
            })
            .await?;
        let (report_tx, report_rx) = mpsc::channel(REPORT_QUEUE);
        let reports = transport
            .session(TrafficClass::Data)
            .declare_subscriber(keys.reports())
            .callback({
                let (keys, seals) = (keys.clone(), seals.clone());
                move |sample| on_report_sample(&keys, &seals, &report_tx, &sample)
            })
            .await?;
        let handshakes = control.declare_queryable(keys.handshake()).await?;
        let ctl = control.declare_queryable(keys.ctl()).await?;
        let state_queries = control.declare_queryable(keys.host_state()).await?;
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
        let host_keys = state.host_keys();
        let store = HistoryStore {
            depth: config.history.depth.max(1),
            clock: Some(config.clock.clone()),
            rings: Arc::default(),
            seals: seals.clone(),
            access: Arc::new(RwLock::new(state.access())),
        };
        let history = transport
            .session(TrafficClass::Data)
            .declare_queryable(keys.histories())
            .callback({
                let (store, keys) = (store.clone(), keys.clone());
                move |query| store.serve(&keys, &query)
            })
            .await?;
        // Last: Zenoh keeps the order on a link, so whoever sees it reaches every queryable.
        let token = control
            .liveliness()
            .declare_token(keys.host_liveliness())
            .await?;

        let (snapshot_tx, snapshot) = watch::channel(state.snapshot());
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
        let datagram = config
            .datagram
            .clone()
            .map(|relay| Routes::new(relay, transport.clone(), keys.clone(), host_keys.clone()));
        let mut actor = HostActor {
            state,
            ports: Ports {
                session: config.session,
                keep: config.keep.clone(),
                datagram,
            },
            periods: Periods {
                tick: config.tick,
                republish: config.republish,
                health_log: config.health_log,
            },
            clock: config.clock.clone(),
            transport,
            keys: keys.clone(),
            epoch,
            seals,
            echoes,
            publisher,
            health_out,
            snapshot_tx,
            health_tx,
            events: events.clone(),
            store,
            history: history_sync,
            queries: HashMap::new(),
            next_query: 0,
        };
        actor.start().await;
        info!(session = %config.session, key = keys.prefix(), "session host up");

        let task = tokio::spawn({
            let cancel = cancel.clone();
            async move {
                actor
                    .run(
                        cancel,
                        hb_rx,
                        report_rx,
                        access_rx,
                        (handshakes, ctl, state_queries, views),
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
                actor.state.end(actor.clock.now_ns())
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

    /// Its robots lose their leases; its other participants are detached and attach again.
    pub async fn set_access(&self, device: &str, access: DeviceAccess) -> Result<(), SessionError> {
        self.change(Change::Access(device.to_string(), access))
            .await
    }

    pub async fn admit(&self, device: Device) -> Result<(), SessionError> {
        self.change(Change::Admit(device)).await
    }

    /// Detaches its participants, robots too. The names it is bound to stay bound.
    pub async fn revoke(&self, device: &str) -> Result<(), SessionError> {
        self.change(Change::Revoke(device.to_string())).await
    }

    /// A moved or removed pin loses the robot: an ACTIVE session goes SAFE.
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

    pub fn keys(&self) -> &SessionKeys {
        &self.keys
    }

    pub fn credential(&self) -> Credential {
        self.identity.local_credential()
    }

    pub fn snapshot(&self) -> AuthoritySnapshot {
        self.snapshot.borrow().clone()
    }

    pub fn watch(&self) -> watch::Receiver<AuthoritySnapshot> {
        self.snapshot.clone()
    }

    pub fn health(&self) -> Vec<ParticipantHealth> {
        self.health.borrow().clone()
    }

    pub fn watch_health(&self) -> watch::Receiver<Vec<ParticipantHealth>> {
        self.health.clone()
    }

    pub fn events(&self) -> broadcast::Receiver<AuthorityEvent> {
        self.events.subscribe()
    }

    /// Stops the host task and undeclares everything it declared.
    pub async fn shutdown(self) {
        self.end().await;
    }

    /// [`Self::shutdown`], with what outlives the session.
    pub(crate) async fn end(mut self) -> Kept {
        self.cancel.cancel();
        let Some(task) = self.task.take() else {
            return Kept::default();
        };
        task.await.unwrap_or_else(|err| {
            warn!(%err, "session host task failed");
            Kept::default()
        })
    }
}

impl Drop for SessionHost {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

fn settings(config: &HostConfig) -> Settings {
    Settings {
        tenant: config.tenant.clone(),
        session: config.session,
        identity: config.identity.clone(),
        lease_grace: config.lease_grace,
        presence_grace: config.presence_grace,
        tick: config.tick,
        health_log: config.health_log.is_some(),
        offset: config.offset,
        supports: config.supports.clone(),
        seal: config.seal.clone(),
        devices: config.devices.clone(),
        pins: config.pins.clone(),
        rearm_robots: config.rearm_robots,
        history: config.history.enabled.then_some(config.history.bulk),
        keep: config.keep.is_some(),
        datagram: config.datagram.as_ref().map(|relay| relay.offer()),
        datagram_strict: config.datagram_strict,
        kept: config.kept.clone(),
    }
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
