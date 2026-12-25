mod attach;
mod config;
mod edge;
mod endpoints;
mod sealer;
mod shared;
mod tasks;
mod verbs;

pub(crate) use attach::{LIVE_WAIT, NameRefusals};
pub use config::ParticipantConfig;
pub(crate) use config::{OwnSeats, Seat};
pub(crate) use edge::LocalLatch;
pub use edge::{AuthorityView, ClearAnswer, EdgeReport, ManualView, SafeReporter};
pub use endpoints::HealthSubscription;
pub use sealer::Sealer;
pub use shared::Pending;

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use crate::wire::codec;
use crate::wire::{
    AuthoritySnapshot, ChannelId, HeartbeatEcho, PartSpec, ParticipantId, Reason, ReasonCode,
    SessionKeys, TimingSample,
};
use rlmesh_protocol::crypto::SignedReceiver;
use rlmesh_protocol::crypto::signed;
use tokio::sync::{Notify, mpsc, watch};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use zenoh::sample::SampleKind;

use crate::clock::{Clock, OffsetEstimate};
use crate::error::SessionError;
use crate::participant::attach::ask;
use crate::participant::edge::{Cleared, Report};
use crate::participant::shared::{KeyWork, SharedLink};
use crate::report::RunSource;
use crate::sample::Outlet;
use crate::transport::Transport;
#[cfg(doc)]
use rlmesh_protocol::auth::Credential;

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

struct Shared {
    transport: Transport,
    takes_view: bool,
    /// One lock: a seq is allocated and its message sealed under it.
    link: SharedLink,
    key_work: mpsc::UnboundedSender<KeyWork>,
    keys_changed: watch::Sender<u64>,
    heartbeat: std::sync::OnceLock<zenoh::pubsub::Publisher<'static>>,
    relay: Mutex<Option<mpsc::UnboundedSender<HeartbeatEcho>>>,
    keys: SessionKeys,
    id: ParticipantId,
    ctl_timeout: Duration,
    history_timeout: Duration,
    clock: Arc<dyn Clock>,
    view: watch::Sender<Option<AuthoritySnapshot>>,
    epoch: Arc<AtomicU64>,
    view_local_ns: Arc<AtomicI64>,
    clears: Mutex<u64>,
    cleared: watch::Sender<Cleared>,
    heard_ns: AtomicI64,
    heartbeats_enabled: AtomicBool,
    health: AtomicU8,
    host_present: watch::Sender<bool>,
    /// `i64::MIN` while the host is present.
    host_lost_ns: AtomicI64,
    completed: Mutex<Option<TimingSample>>,
    seen: Mutex<BTreeMap<ChannelId, Arc<AtomicU64>>>,
    edge: Arc<EdgeReport>,
    /// One queue, so a `Clear` never overtakes the `Estop` before it.
    reports: mpsc::UnboundedSender<Report>,
    estop: Arc<LocalLatch>,
    binding_revision: AtomicU32,
    outlets: Mutex<BTreeMap<ChannelId, Vec<Weak<Outlet>>>>,
    demand_wake: Notify,
    run: Arc<Mutex<Option<RunSource>>>,
}

/// The host takes a drop for a lost participant: prefer `detach` or `close`.
pub struct Participant {
    shared: Arc<Shared>,
    cancel: CancellationToken,
    tasks: Vec<JoinHandle<()>>,
    // Dropped in order: the watch on the host before this token, whose loss can stop the session.
    _host: zenoh::pubsub::Subscriber<()>,
    _estops: Option<zenoh::pubsub::Subscriber<()>>,
    liveliness: std::sync::Mutex<Option<zenoh::liveliness::LivelinessToken>>,
    _state: zenoh::pubsub::Subscriber<()>,
    _echo: zenoh::pubsub::Subscriber<()>,
    _keys: zenoh::pubsub::Subscriber<()>,
    health_watch: tokio::sync::OnceCell<endpoints::HealthWatch>,
}

impl Participant {
    pub fn id(&self) -> &ParticipantId {
        &self.shared.id
    }

    pub fn generation(&self) -> Option<u32> {
        self.shared
            .link
            .get()
            .map(|link| lock(link).accept().generation)
    }

    pub(crate) fn seat(&self) -> Option<Seat> {
        let link = lock(self.shared.link.get()?);
        Some((link.accept().host_instance, link.accept().generation))
    }

    pub fn keys(&self) -> &SessionKeys {
        &self.shared.keys
    }

    pub fn transport(&self) -> &Transport {
        &self.shared.transport
    }

    pub fn authority(&self) -> Option<AuthoritySnapshot> {
        self.shared.view.borrow().clone()
    }

    pub fn watch(&self) -> watch::Receiver<Option<AuthoritySnapshot>> {
        self.shared.view.subscribe()
    }

    pub fn authority_view(&self) -> AuthorityView {
        AuthorityView {
            rx: self.shared.view.subscribe(),
            observed_local_ns: self.shared.view_local_ns.clone(),
            epoch: self.shared.epoch.clone(),
        }
    }

    pub fn host_present(&self) -> watch::Receiver<bool> {
        self.shared.host_present.subscribe()
    }

    /// `None` while the host is present. The edge runs on either way.
    pub fn host_lost(&self) -> Option<Reason> {
        let at_ns = self.shared.host_lost_ns.load(Ordering::Relaxed);
        (at_ns != i64::MIN).then(|| Reason {
            at_ns,
            ..Reason::new(ReasonCode::HostLost)
        })
    }

    /// A host that restarted is never heard again: what it sends no longer verifies.
    pub fn host_heard_ns(&self) -> i64 {
        self.shared.heard_ns.load(Ordering::Relaxed)
    }

    pub async fn wait_for(
        &self,
        what: &str,
        timeout: Duration,
        mut predicate: impl FnMut(&AuthoritySnapshot) -> bool,
    ) -> Result<AuthoritySnapshot, SessionError> {
        let mut watch = self.watch();
        let found = tokio::time::timeout(
            timeout,
            watch.wait_for(|view| view.as_ref().is_some_and(&mut predicate)),
        )
        .await
        .map_err(|_| SessionError::Timeout(timeout, what.to_string()))?
        .map_err(|_| SessionError::Closed)?;
        found.clone().ok_or(SessionError::Closed)
    }

    /// A reply that a newer publication overtook leaves the newer view.
    pub async fn fetch_authority(&self) -> Result<AuthoritySnapshot, SessionError> {
        self.shared.fetch_state().await
    }

    pub fn host_verifier(&self) -> Option<SignedReceiver> {
        self.shared
            .link
            .get()
            .map(|link| lock(link).host_verifier())
    }

    pub fn clock_estimate(&self) -> Option<OffsetEstimate> {
        self.shared.view.borrow().as_ref().and_then(|view| {
            view.clock(&self.shared.id)
                .map(OffsetEstimate::from_mapping)
        })
    }

    pub fn part(&self, robot: &ParticipantId, path: &str) -> Result<PartSpec, SessionError> {
        self.authority()
            .and_then(|view| view.part_at(robot, path).cloned())
            .ok_or_else(|| SessionError::UnknownPart(format!("{robot}:{path}")))
    }

    pub fn own_part(&self, path: &str) -> Result<PartSpec, SessionError> {
        self.part(&self.shared.id, path)
    }

    pub fn part_by_id(&self, channel: ChannelId) -> Result<PartSpec, SessionError> {
        self.authority()
            .and_then(|view| view.part(channel).cloned())
            .ok_or_else(|| SessionError::UnknownPart(channel.to_string()))
    }

    pub fn clock(&self) -> &Arc<dyn Clock> {
        &self.shared.clock
    }

    /// Unconverted until the host has a clock mapping.
    pub fn session_now_ns(&self) -> i64 {
        self.to_session_ns(self.shared.clock.now_ns())
    }

    pub fn to_session_ns(&self, local_ns: i64) -> i64 {
        local_ns.saturating_add(self.offset_ns())
    }

    fn offset_ns(&self) -> i64 {
        self.shared
            .view
            .borrow()
            .as_ref()
            .and_then(|v| v.clock(&self.shared.id).map(|c| c.offset_ns))
            .unwrap_or(0)
    }
}

impl Drop for Participant {
    fn drop(&mut self) {
        self.cancel.cancel();
        for task in &self.tasks {
            task.abort();
        }
    }
}

pub async fn wait_for_host(
    transport: &Transport,
    keys: &SessionKeys,
    timeout: Duration,
) -> Result<(), SessionError> {
    let (present, _) = tokio::sync::watch::channel(false);
    let _host = transport
        .control()
        .liveliness()
        .declare_subscriber(keys.host_liveliness())
        .history(true)
        .callback({
            let present = present.clone();
            move |sample| {
                if sample.kind() == SampleKind::Put {
                    present.send_replace(true);
                }
            }
        })
        .await?;
    let seen = attach::host_seen(transport.control(), keys.host_liveliness(), &present);
    tokio::time::timeout(timeout, seen)
        .await
        .map_err(|_| SessionError::Timeout(timeout, "the session host".into()))
}

/// Unverified: without a handshake there is no host key to check the signature against.
pub async fn query_authority(
    transport: &Transport,
    keys: &SessionKeys,
    timeout: Duration,
) -> Result<AuthoritySnapshot, SessionError> {
    let signed = ask(transport.control(), &keys.host_state(), None, timeout).await?;
    let body = signed::peek(&signed)
        .map_err(|err| {
            SessionError::Wire(crate::wire::WireError::Malformed {
                message: "host state",
                reason: err.to_string(),
            })
        })?
        .body;
    Ok(codec::decode_state(body)?)
}
