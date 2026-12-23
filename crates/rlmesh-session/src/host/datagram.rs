//! The host's datagram path ([`DatagramRelay`]): a robot's realtime parts
//! between the host and its board over UDP, instead of the session's TCP
//! links, where one lost frame holds back everything behind it until it is
//! sent again (see [`rlmesh_protocol::datagram`]).
//!
//! The host is the relay. Down, it subscribes to each routed part's chunk key and forwards the
//! sealed bytes in a datagram, newest only: a chunk that finds the previous one still waiting for
//! the socket replaces it. Up, it opens each sample datagram under the stream's key (with its own
//! replay window) and publishes the bytes on their key, so every reader sees the same samples
//! whichever path they took. It never unseals a chunk.
//!
//! It sends a robot nothing before it opened a probe from it under the robot's `k_up`, and only to
//! the address of the newest probe that opened. It answers nothing it could not open, and nothing
//! at all to a probe. One relay serves every session of a host process on one UDP port.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use rlmesh_protocol::auth::Keyring;
use rlmesh_protocol::auth::keyring::StreamWindows;
use rlmesh_protocol::crypto::Kind as SealedKind;
use rlmesh_protocol::datagram::{
    self, Arrivals, Header, Kind, Latest, Learned, MAX_RECEIVED, RouteIds,
};
use tokio::net::UdpSocket;
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};
use zenoh::Wait;

use crate::host::lock;
use crate::host::state::PeerSeal;
use crate::metrics::RelayTiming;
use crate::wire::{ChannelId, DatagramOffer, DatagramStats, ParticipantId};

/// The host's datagram path: one UDP socket for every session this process
/// hosts. Hand it to each session in [`crate::HostConfig::datagram`].
pub struct DatagramRelay {
    inner: Arc<Inner>,
    port: u16,
    cancel: CancellationToken,
}

impl std::fmt::Debug for DatagramRelay {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DatagramRelay")
            .field("port", &self.port)
            .finish_non_exhaustive()
    }
}

struct Inner {
    socket: UdpSocket,
    routes: Mutex<Routes>,
    /// A route has a chunk waiting for the socket.
    waiting: Notify,
    /// Datagrams no route took: unreadable, or for no route.
    unrouted: AtomicU64,
}

#[derive(Default)]
struct Routes {
    ids: RouteIds,
    by_id: HashMap<u16, Route>,
}

#[derive(Clone)]
enum Route {
    Probe(Arc<RobotPath>),
    Down(Arc<RobotPath>, Arc<Down>),
    Up(Arc<RobotPath>, Arc<Up>),
}

pub(super) struct Down {
    pub(super) id: u16,
    /// The newest datagram the socket had no room for.
    waiting: Mutex<Latest<(Vec<u8>, SocketAddr, Instant)>>,
    /// A chunk too large for a datagram arrived: the part goes back to the
    /// session.
    oversize: Mutex<Option<usize>>,
    subscriber: Mutex<Option<zenoh::pubsub::Subscriber<()>>>,
}

pub(super) struct Up {
    pub(super) id: u16,
    pub(super) channel: ChannelId,
    applied: bool,
    key: String,
    publisher: zenoh::pubsub::Publisher<'static>,
    windows: Mutex<StreamWindows>,
}

pub(super) struct RobotPath {
    pub(super) robot: ParticipantId,
    pub(super) probe: u16,
    probe_key: String,
    seal: PeerSeal,
    host_keys: Arc<Mutex<Keyring>>,
    state: Mutex<PathState>,
}

struct PathState {
    to: Learned<SocketAddr>,
    next_seq: u32,
    sent: u64,
    arrivals: Arrivals,
    /// Sample datagrams that opened (the rest of those received are
    /// probes), and when the newest probe did.
    samples: u64,
    last_probe: Option<Instant>,
    fallbacks: u32,
    active: bool,
    /// How long chunks took from the relay's subscriber to the socket.
    relay: RelayTiming,
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct PathCounts {
    pub(super) sent: u64,
    pub(super) probes: u64,
    pub(super) samples: u64,
}

impl RobotPath {
    pub(super) fn stats(&self) -> DatagramStats {
        let state = lock(&self.state);
        DatagramStats {
            active: state.active,
            sent: state.sent,
            received: state.arrivals.received,
            lost: state.arrivals.lost,
            reordered: state.arrivals.reordered,
            unopened: state.arrivals.unopened,
            fallbacks: state.fallbacks,
        }
    }

    pub(super) fn relay_timing(&self) -> RelayTiming {
        lock(&self.state).relay
    }

    pub(super) fn counts(&self) -> PathCounts {
        let state = lock(&self.state);
        PathCounts {
            sent: state.sent,
            probes: state.arrivals.received.saturating_sub(state.samples),
            samples: state.samples,
        }
    }

    /// Measured on real time: the relay stamps a probe as it arrives.
    pub(super) fn probe_age(&self) -> Option<std::time::Duration> {
        lock(&self.state).last_probe.map(|at| at.elapsed())
    }

    pub(super) fn fall_back(&self) {
        let mut state = lock(&self.state);
        if state.active {
            state.active = false;
            state.fallbacks = state.fallbacks.saturating_add(1);
        }
    }

    pub(super) fn reactivate(&self) {
        lock(&self.state).active = true;
    }

    fn open_probe(&self, payload: &[u8]) -> bool {
        let mut msg = payload.to_vec();
        matches!(
            self.seal.open(&self.probe_key, &mut msg),
            Ok(opened) if opened.header.kind == SealedKind::DatagramProbe
        )
    }

    fn open_sample(&self, up: &Up, payload: &[u8]) -> bool {
        let mut windows = lock(&up.windows);
        let opening = lock(&self.host_keys).begin_open_stream(
            payload,
            &self.robot,
            up.channel,
            up.applied,
            &windows,
        );
        let Ok((opening, version)) = opening else {
            return false;
        };
        let mut copy = payload.to_vec();
        match opening.finish(&up.key, &mut copy) {
            Ok(opened) => windows.commit(&opened.header, version).is_ok(),
            Err(_) => false,
        }
    }
}

impl Down {
    pub(super) fn oversize(&self) -> Option<usize> {
        *lock(&self.oversize)
    }
}

/// How a host carries boards' realtime parts (`rlmesh host --board-data`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BoardData {
    /// Over the session's TCP links.
    Tcp,
    /// Over the host's datagram path (UDP), back to TCP while it is broken.
    #[default]
    Udp,
    /// Over the datagram path only, for measuring it: never back to TCP.
    UdpOnly,
}

impl BoardData {
    /// Opens the datagram path for a host listening on `base`: UDP on the
    /// same port number, so one number describes a session. `None` for [`Self::Tcp`];
    /// with [`Self::Udp`], also when that port won't open, after one
    /// warning, so the host still runs and its boards keep TCP.
    ///
    /// # Errors
    /// With [`Self::UdpOnly`], the socket's: a measurement that can't
    /// measure fails.
    pub async fn open(self, base: SocketAddr) -> std::io::Result<Option<Arc<DatagramRelay>>> {
        if self == Self::Tcp {
            return Ok(None);
        }
        match DatagramRelay::bind(base).await {
            Ok(relay) => Ok(Some(relay)),
            Err(err) if self == Self::Udp => {
                warn!(
                    "could not listen on udp/{base} ({err}): boards' realtime parts ride the \
                     session's TCP links"
                );
                Ok(None)
            }
            Err(err) => Err(std::io::Error::new(
                err.kind(),
                format!("could not listen on udp/{base} for --board-data udp-only: {err}"),
            )),
        }
    }

    /// Whether boards stay on the datagram path whatever it loses
    /// ([`crate::HostConfig::datagram_strict`]).
    pub fn strict(self) -> bool {
        self == Self::UdpOnly
    }

    /// Every value's name, as `rlmesh host --board-data` takes it.
    pub const NAMES: [&str; 3] = ["tcp", "udp", "udp-only"];

    /// The value `text` names (one of [`Self::NAMES`]); otherwise the error
    /// `rlmesh host` gives for it, naming `what` was given it.
    ///
    /// # Errors
    /// A name not in [`Self::NAMES`].
    pub fn parse(text: &str, what: &str) -> Result<Self, String> {
        match text {
            "tcp" => Ok(Self::Tcp),
            "udp" => Ok(Self::Udp),
            "udp-only" => Ok(Self::UdpOnly),
            _ => Err(format!(
                "invalid value '{text}' for '{what}'\n  [possible values: {}]",
                Self::NAMES.join(", ")
            )),
        }
    }

    /// The value [`BOARD_DATA_VAR`] sets, `None` when it is unset or empty.
    ///
    /// # Errors
    /// A value [`Self::parse`] refuses.
    pub fn from_env() -> Result<Option<Self>, String> {
        crate::channel::env_text(BOARD_DATA_VAR)
            .map_err(|err| err.to_string())?
            .map(|text| Self::parse(&text, BOARD_DATA_VAR))
            .transpose()
    }
}

/// The environment variable that sets [`BoardData`] for `rlmesh host` and
/// every host a process starts in-process without choosing one.
pub const BOARD_DATA_VAR: &str = "RLMESH_BOARD_DATA";

impl DatagramRelay {
    /// Listens on `addr` (UDP), until dropped.
    ///
    /// # Errors
    /// The socket's.
    pub async fn bind(addr: SocketAddr) -> std::io::Result<Arc<Self>> {
        let socket = UdpSocket::bind(addr).await?;
        let port = socket.local_addr()?.port();
        let inner = Arc::new(Inner {
            socket,
            routes: Mutex::default(),
            waiting: Notify::new(),
            unrouted: AtomicU64::new(0),
        });
        let cancel = CancellationToken::new();
        tokio::spawn(receive(inner.clone(), cancel.clone()));
        tokio::spawn(flush(inner.clone(), cancel.clone()));
        info!(%addr, port, "datagram path open (UDP)");
        Ok(Arc::new(Self {
            inner,
            port,
            cancel,
        }))
    }

    /// The UDP port it listens on.
    pub fn port(&self) -> u16 {
        self.port
    }

    /// What every handshake offers.
    pub fn offer(&self) -> DatagramOffer {
        DatagramOffer {
            port: self.port,
            version: datagram::VERSION,
        }
    }

    /// Datagrams no route took, over every session.
    pub fn unrouted(&self) -> u64 {
        self.inner.unrouted.load(Ordering::Relaxed)
    }

    pub(super) fn add_robot(
        &self,
        robot: ParticipantId,
        seal: PeerSeal,
        probe_key: String,
        host_keys: Arc<Mutex<Keyring>>,
    ) -> Option<Arc<RobotPath>> {
        let mut routes = lock(&self.inner.routes);
        let probe = routes.ids.take()?;
        let path = Arc::new(RobotPath {
            robot,
            probe,
            probe_key,
            seal,
            host_keys,
            state: Mutex::new(PathState {
                to: Learned::default(),
                next_seq: 0,
                sent: 0,
                arrivals: Arrivals::default(),
                samples: 0,
                last_probe: None,
                fallbacks: 0,
                relay: RelayTiming::default(),
                active: true,
            }),
        });
        routes.by_id.insert(probe, Route::Probe(path.clone()));
        Some(path)
    }

    pub(super) fn add_down(
        &self,
        path: &Arc<RobotPath>,
        channel: ChannelId,
        session: &zenoh::Session,
        key: String,
    ) -> Option<Arc<Down>> {
        let id = lock(&self.inner.routes).ids.take()?;
        let down = Arc::new(Down {
            id,
            waiting: Mutex::default(),
            oversize: Mutex::default(),
            subscriber: Mutex::default(),
        });
        let subscriber = session
            .declare_subscriber(key)
            .callback({
                let (inner, path, down) = (
                    Arc::downgrade(&self.inner),
                    Arc::downgrade(path),
                    Arc::downgrade(&down),
                );
                move |sample| {
                    if let (Some(inner), Some(path), Some(down)) =
                        (inner.upgrade(), path.upgrade(), down.upgrade())
                    {
                        inner.forward(&path, &down, &sample.payload().to_bytes());
                    }
                }
            })
            .wait();
        let subscriber = match subscriber {
            Ok(subscriber) => subscriber,
            Err(err) => {
                warn!(robot = %path.robot, %channel, %err, "no chunk subscriber for the datagram path");
                lock(&self.inner.routes).ids.give_back(id);
                return None;
            }
        };
        *lock(&down.subscriber) = Some(subscriber);
        lock(&self.inner.routes)
            .by_id
            .insert(id, Route::Down(path.clone(), down.clone()));
        Some(down)
    }

    pub(super) fn add_up(
        &self,
        path: &Arc<RobotPath>,
        channel: ChannelId,
        applied: bool,
        key: String,
        publisher: zenoh::pubsub::Publisher<'static>,
    ) -> Option<Arc<Up>> {
        let mut routes = lock(&self.inner.routes);
        let id = routes.ids.take()?;
        let up = Arc::new(Up {
            id,
            channel,
            applied,
            key,
            publisher,
            windows: Mutex::default(),
        });
        routes.by_id.insert(id, Route::Up(path.clone(), up.clone()));
        Some(up)
    }

    pub(super) fn remove_down(&self, down: &Down) {
        self.remove(down.id);
        lock(&down.subscriber).take();
    }

    pub(super) fn remove_up(&self, up: &Up) {
        self.remove(up.id);
    }

    pub(super) fn remove_probe(&self, path: &RobotPath) {
        self.remove(path.probe);
    }

    fn remove(&self, id: u16) {
        let mut routes = lock(&self.inner.routes);
        routes.by_id.remove(&id);
        routes.ids.give_back(id);
    }
}

impl Drop for DatagramRelay {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

impl Inner {
    fn forward(&self, path: &RobotPath, down: &Down, payload: &[u8]) {
        let got = Instant::now();
        let mut state = lock(&path.state);
        let Some(to) = state.to.get().filter(|_| state.active) else {
            return;
        };
        let seq = state.next_seq;
        state.next_seq = seq.wrapping_add(1);
        let header = Header {
            kind: Kind::Chunk,
            route: down.id,
            seq,
        };
        let Some(datagram) = header.frame(payload) else {
            *lock(&down.oversize) = Some(payload.len());
            return;
        };
        let mut waiting = lock(&down.waiting);
        if waiting.take().is_some() {
            waiting.replaced += 1;
        }
        match self.socket.try_send_to(&datagram, to) {
            Ok(_) => {
                state.sent += 1;
                state.relay.add(got.elapsed());
            }
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                waiting.put((datagram, to, got));
                self.waiting.notify_one();
            }
            Err(err) => debug!(robot = %path.robot, %err, "chunk datagram not sent"),
        }
    }

    async fn take(&self, datagram: &[u8], from: SocketAddr) {
        let Ok((header, payload)) = Header::parse(datagram) else {
            self.unrouted.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let route = lock(&self.routes).by_id.get(&header.route).cloned();
        let Some(route) = route else {
            self.unrouted.fetch_add(1, Ordering::Relaxed);
            return;
        };
        match (route, header.kind) {
            (Route::Probe(path), Kind::Probe) => {
                let opened = path.open_probe(payload);
                let mut state = lock(&path.state);
                if !opened {
                    state.arrivals.refused();
                    return;
                }
                state.arrivals.opened(header.seq);
                state.last_probe = Some(Instant::now());
                let before = state.to.get();
                if state.to.opened(from) {
                    info!(
                        robot = %path.robot,
                        %from,
                        ?before,
                        "datagram path: sending the robot's chunks here"
                    );
                }
            }
            (Route::Up(path, up), Kind::Sample) => {
                if !path.open_sample(&up, payload) {
                    lock(&path.state).arrivals.refused();
                    return;
                }
                {
                    let mut state = lock(&path.state);
                    state.arrivals.opened(header.seq);
                    state.samples += 1;
                    if !state.active {
                        return;
                    }
                }
                if let Err(err) = up.publisher.put(payload.to_vec()).await {
                    debug!(robot = %path.robot, %err, "relayed sample not published");
                }
            }
            (Route::Probe(path) | Route::Up(path, _) | Route::Down(path, _), _) => {
                lock(&path.state).arrivals.refused();
            }
        }
    }
}

async fn receive(inner: Arc<Inner>, cancel: CancellationToken) {
    let mut buf = vec![0_u8; MAX_RECEIVED + 1];
    loop {
        let received = tokio::select! {
            () = cancel.cancelled() => return,
            received = inner.socket.recv_from(&mut buf) => received,
        };
        match received {
            Ok((n, from)) => inner.take(&buf[..n], from).await,
            Err(err) => debug!(%err, "datagram path receive"),
        }
    }
}

const RETRY: std::time::Duration = std::time::Duration::from_millis(2);

async fn flush(inner: Arc<Inner>, cancel: CancellationToken) {
    loop {
        tokio::select! {
            () = cancel.cancelled() => return,
            () = inner.waiting.notified() => {}
        }
        loop {
            let downs: Vec<(Arc<RobotPath>, Arc<Down>)> = lock(&inner.routes)
                .by_id
                .values()
                .filter_map(|r| match r {
                    Route::Down(path, down) if lock(&down.waiting).is_waiting() => {
                        Some((path.clone(), down.clone()))
                    }
                    _ => None,
                })
                .collect();
            if downs.is_empty() {
                break;
            }
            tokio::select! {
                () = cancel.cancelled() => return,
                () = tokio::time::sleep(RETRY) => {}
            }
            for (path, down) in downs {
                let Some((datagram, to, got)) = lock(&down.waiting).take() else {
                    continue;
                };
                match inner.socket.try_send_to(&datagram, to) {
                    Ok(_) => {
                        let mut state = lock(&path.state);
                        state.sent += 1;
                        state.relay.add(got.elapsed());
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        let mut waiting = lock(&down.waiting);
                        if !waiting.is_waiting() {
                            waiting.put((datagram, to, got));
                        }
                    }
                    Err(err) => debug!(robot = %path.robot, %err, "chunk datagram not sent"),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_udp_only_keeps_boards_on_the_datagram_path_whatever_it_loses() {
        let strict: Vec<bool> = BoardData::NAMES
            .iter()
            .map(|name| {
                BoardData::parse(name, "--board-data")
                    .expect("a name")
                    .strict()
            })
            .collect();
        assert_eq!(strict, [false, false, true]);
    }
}
