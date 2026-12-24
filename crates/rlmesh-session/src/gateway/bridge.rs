//! A browser's heartbeats are its own, so its leases end with it.

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use crate::transport::{TrafficClass, payload_bytes, stream_qos};
use crate::wire::codec;
use crate::wire::{
    ActionChunk, AuthoritySnapshot, ChannelId, ChannelPriority, Command, CtlError, CtlReply,
    CtlStatus, Fingerprint, PartSpec, ParticipantId, PriorityClass, Role, SessionId, SessionKeys,
    TenantId,
};
use crate::{MonotonicClock, Participant, ParticipantConfig, SessionError, Transport};
use bytes::Bytes;
use rlmesh_protocol::auth::{self, Credential};
use serde_json::json;
use tokio::sync::{Mutex, broadcast, mpsc, watch};
use tokio::task::JoinHandle;
use tracing::{debug, info, warn};
use zenoh::Wait;

use crate::gateway::frame;
use crate::gateway::security::Bearer;

#[derive(Clone, Debug, PartialEq)]
pub enum Outbound {
    Binary(Bytes),
    Text(String),
    Close(u16, String),
}

/// A shorter absence, such as a host restarted in place, is no end.
pub const HOST_GONE_GRACE: Duration = Duration::from_secs(2);

#[derive(Debug, Default)]
pub struct Counters {
    pub forwarded: AtomicU64,
    pub dropped: AtomicU64,
}

pub struct Gateway {
    transport: Transport,
    keys: SessionKeys,
    tenant: TenantId,
    session: SessionId,
    credential: Credential,
    observer: Participant,
    state: broadcast::Sender<Bytes>,
    max_priority: PriorityClass,
    /// `state`, then `bulk`.
    pub data: [Counters; 2],
    pub control: Counters,
    _state: zenoh::pubsub::Subscriber<()>,
    ended: watch::Receiver<bool>,
}

fn random_id(prefix: &str) -> Result<ParticipantId, SessionError> {
    let bits: u64 = rand::random();
    Ok(ParticipantId::new(format!("{prefix}-{:08x}", bits as u32))?)
}

async fn watch_host(mut present: watch::Receiver<bool>, end: watch::Sender<bool>) {
    loop {
        if present.wait_for(|p| !*p).await.is_err() {
            break;
        }
        match tokio::time::timeout(HOST_GONE_GRACE, present.wait_for(|p| *p)).await {
            Ok(Ok(_)) => {}
            Ok(Err(_)) | Err(_) => break,
        }
    }
    warn!("the session host is gone: the session ended");
    let _ = end.send(true);
}

pub fn socket_of(priority: ChannelPriority) -> &'static str {
    match priority {
        ChannelPriority::Bulk => "bulk",
        _ => "state",
    }
}

impl Gateway {
    pub async fn open(
        transport: Transport,
        tenant: TenantId,
        session: SessionId,
        credential: Credential,
        max_priority: PriorityClass,
    ) -> Result<Arc<Self>, SessionError> {
        let keys = SessionKeys::new(&tenant, session);
        let mut config = ParticipantConfig::new(
            tenant.clone(),
            session,
            random_id("gateway")?,
            vec![Role::Observer],
            PriorityClass::Scripted,
        );
        config.name = "rlmesh-gateway".into();
        config.credential = Some(credential.clone());
        let observer = Participant::attach(transport.clone(), config).await?;
        info!(gateway = %observer.id(), %session, "attached");
        let (state, _) = broadcast::channel(64);
        let verifier = std::sync::Mutex::new(observer.host_verifier().ok_or(SessionError::Closed)?);
        let raw_state = transport
            .control()
            .declare_subscriber(keys.host_state())
            .callback({
                let (state, key) = (state.clone(), keys.host_state());
                move |sample| {
                    let signed = payload_bytes(sample.payload());
                    let mut verifier = verifier
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    match auth::open_state(&mut verifier, &key, &signed) {
                        Ok(snapshot) => {
                            let _ = state.send(Bytes::from(codec::encode_state(&snapshot)));
                        }
                        Err(err) => debug!(%err, "authority update dropped"),
                    }
                }
            })
            .await?;
        let (end, ended) = watch::channel(false);
        tokio::spawn(watch_host(observer.host_present(), end));
        Ok(Arc::new(Self {
            transport,
            keys,
            tenant,
            session,
            credential,
            observer,
            state,
            max_priority,
            data: Default::default(),
            control: Counters::default(),
            _state: raw_state,
            ended,
        }))
    }

    pub fn ended(&self) -> watch::Receiver<bool> {
        self.ended.clone()
    }

    pub fn session(&self) -> SessionId {
        self.session
    }

    pub fn max_priority(&self) -> PriorityClass {
        self.max_priority
    }

    fn credential_of(&self, bearer: &Bearer) -> Credential {
        match bearer {
            Bearer::Page => self.credential.clone(),
            Bearer::Browser { credential, .. } => credential.clone(),
        }
    }

    /// An observer of its own, so it gets only the stream keys its device may read.
    pub async fn reader(&self, bearer: &Bearer) -> Result<Participant, SessionError> {
        let mut config = ParticipantConfig::new(
            self.tenant.clone(),
            self.session,
            random_id("view")?,
            vec![Role::Observer],
            PriorityClass::Scripted,
        );
        config.name = format!("browser reader via {}", self.observer.id());
        config.credential = Some(self.credential_of(bearer));
        Participant::attach(self.transport.clone(), config).await
    }

    /// A full sink drops the frame.
    pub async fn subscribe(
        self: &Arc<Self>,
        reader: &Participant,
        path: &str,
        socket: &'static str,
        id: u32,
        sink: mpsc::Sender<Bytes>,
    ) -> Result<(zenoh::pubsub::Subscriber<()>, ChannelId), String> {
        let view = reader.authority().ok_or("no authority snapshot yet")?;
        let (robot, part_path) = path
            .split_once('/')
            .ok_or_else(|| format!("{path}: not {{robot}}/{{part}}"))?;
        let robot = ParticipantId::new(robot).map_err(|e| e.to_string())?;
        let (part_path, applied) = match part_path.strip_suffix("/_applied") {
            Some(p) => (p, true),
            None => (part_path, false),
        };
        let part = view
            .part_at(&robot, part_path)
            .ok_or_else(|| format!("{path} is not declared"))?;
        let spec = if applied {
            part.applied_stream()
                .ok_or_else(|| format!("{path}: not a commandable part"))?
        } else {
            part.stream()
        }
        .map_err(|e| format!("{path}: {e}"))?;
        if socket_of(spec.priority) != socket {
            return Err(format!(
                "{path} rides the {} socket, not {socket}",
                socket_of(spec.priority)
            ));
        }
        let counters = usize::from(socket == "bulk");
        let gw = Arc::downgrade(self);
        let key = self.keys.data(&robot, &spec.path);
        let sealer = reader.sealer();
        let (applied, channel) = (spec.applied, spec.channel);
        let windows = std::sync::Mutex::default();
        let subscriber = self
            .transport
            .for_priority(spec.priority)
            .declare_subscriber(key.clone())
            .callback(move |sample| {
                let bytes = sample.payload().to_bytes().into_owned();
                let opened = sealer.open_stream(&key, bytes, &robot, channel, applied, &windows);
                let body = match opened {
                    Ok((_, body, _)) => body,
                    Err(err) => {
                        debug!(%err, "sample dropped");
                        return;
                    }
                };
                let ok = sink.try_send(Bytes::from(frame::sample(id, &body))).is_ok();
                if let Some(gw) = gw.upgrade() {
                    let c = &gw.data[counters];
                    if ok { &c.forwarded } else { &c.dropped }.fetch_add(1, Ordering::Relaxed);
                }
            })
            .await
            .map_err(|e| e.to_string())?;
        Ok((subscriber, spec.channel))
    }

    pub async fn attach(
        self: &Arc<Self>,
        bearer: &Bearer,
        priority: Option<PriorityClass>,
        out: mpsc::Sender<Outbound>,
    ) -> Result<BrowserLink, SessionError> {
        if let Some(priority) = priority
            && priority > self.max_priority
        {
            return Err(SessionError::Rejected(CtlError::new(
                CtlStatus::NotAuthorized,
                format!(
                    "{priority:?} is above this gateway's --max-priority {:?}",
                    self.max_priority
                ),
            )));
        }
        let id = random_id("web")?;
        let (roles, class) = match priority {
            Some(priority) => (vec![Role::Controller], priority),
            None => (vec![Role::Observer], PriorityClass::Scripted),
        };
        let mut config =
            ParticipantConfig::new(self.tenant.clone(), self.session, id.clone(), roles, class);
        config.name = format!("browser via {}", self.observer.id());
        config.credential = Some(self.credential_of(bearer));
        // Its own would renew leases for a dead browser: it relays the browser's instead.
        config.heartbeat_period = Duration::from_secs(3600);
        config.clock = MonotonicClock::new().shared();
        let participant = Participant::attach(self.transport.clone(), config).await?;
        let (echoes, mut opened) = mpsc::unbounded_channel();
        participant.relay_heartbeats(echoes);
        let echo_out = out.clone();
        let relay = tokio::spawn(async move {
            while let Some(echo) = opened.recv().await {
                let frame = frame::tagged(frame::ECHO, &codec::encode_echo(&echo));
                let _ = echo_out.try_send(Outbound::Binary(Bytes::from(frame)));
            }
        });
        let link = BrowserLink {
            gw: self.clone(),
            participant: Arc::new(participant),
            id,
            controller: priority.is_some(),
            out,
            chunks: Mutex::new(BTreeMap::new()),
            bound: Arc::new(Mutex::new(Vec::new())),
            tasks: vec![relay],
        };
        Ok(link)
    }
}

pub async fn detached(participant: &Participant) {
    let id = participant.id().clone();
    let mut view = participant.watch();
    let gone = view
        .wait_for(|v| v.as_ref().is_some_and(|s| s.participant(&id).is_none()))
        .await
        .is_ok();
    if !gone {
        std::future::pending::<()>().await;
    }
}

pub struct BrowserLink {
    gw: Arc<Gateway>,
    participant: Arc<Participant>,
    id: ParticipantId,
    controller: bool,
    out: mpsc::Sender<Outbound>,
    chunks: Mutex<BTreeMap<ChannelId, zenoh::pubsub::Publisher<'static>>>,
    bound: Arc<Mutex<Vec<ChannelId>>>,
    tasks: Vec<JoinHandle<()>>,
}

fn commandable(view: &AuthoritySnapshot) -> Vec<ChannelId> {
    let mut channels: Vec<ChannelId> = view
        .parts
        .iter()
        .filter(|p| p.command.is_some())
        .map(|p| p.channel)
        .collect();
    channels.sort();
    channels
}

async fn rebind(
    participant: &Participant,
    bound: &Mutex<Vec<ChannelId>>,
) -> Result<(), SessionError> {
    let Some(view) = participant.authority() else {
        return Ok(());
    };
    let channels = commandable(&view);
    let mut bound = bound.lock().await;
    if channels.is_empty() || *bound == channels {
        return Ok(());
    }
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"rlmesh-gateway/identity/1\0");
    hasher.update(participant.id().as_str().as_bytes());
    for c in &channels {
        hasher.update(&c.0.to_le_bytes());
    }
    let digest = hasher.finalize();
    let mut fingerprint = [0_u8; 8];
    fingerprint.copy_from_slice(&digest.as_bytes()[..8]);
    let paths: Vec<String> = channels
        .iter()
        .filter_map(|c| view.part(*c))
        .map(|p| format!("{}/{}", p.owner, p.path))
        .collect();
    let table = json!({"binding": "identity", "by": "rlmesh-gateway", "parts": paths}).to_string();
    participant
        .declare_binding(Fingerprint(fingerprint), &table, channels.clone(), 0.0)
        .await?;
    debug!(participant = %participant.id(), ?paths, "bound");
    *bound = channels;
    Ok(())
}

fn refusal(err: &SessionError) -> CtlError {
    match err.refusal() {
        Some(refusal) => refusal.clone(),
        None if matches!(err, SessionError::NotStopped { .. }) => {
            CtlError::new(CtlStatus::InvalidRequest, err.to_string())
        }
        None => CtlError::new(CtlStatus::InvalidRequest, format!("gateway: {err}")),
    }
}

impl BrowserLink {
    pub fn id(&self) -> &ParticipantId {
        &self.id
    }

    pub async fn detached(&self) {
        detached(&self.participant).await;
    }

    pub fn hello(&self, priority: &str) -> String {
        json!({
            "type": "hello",
            "participant": self.id.as_str(),
            "tenant": self.gw.tenant.as_str(),
            "session": self.gw.session.to_string(),
            "priority": priority,
            "heartbeat_ms": 50,
            "gateway": env!("CARGO_PKG_VERSION"),
        })
        .to_string()
    }

    pub fn state_frame(&self) -> Option<Bytes> {
        let view = self.participant.authority()?;
        Some(Bytes::from(frame::tagged(
            frame::STATE,
            &codec::encode_state(&view),
        )))
    }

    pub async fn start(&mut self, out: mpsc::Sender<Outbound>) -> Result<(), SessionError> {
        if self.controller {
            rebind(&self.participant, &self.bound).await?;
            let (participant, bound) = (self.participant.clone(), self.bound.clone());
            let mut view = self.participant.watch();
            self.tasks.push(tokio::spawn(async move {
                while view.changed().await.is_ok() {
                    if let Err(err) = rebind(&participant, &bound).await {
                        warn!(participant = %participant.id(), %err, "binding");
                    }
                }
            }));
        }
        let mut updates = self.gw.state.subscribe();
        let gw = self.gw.clone();
        self.tasks.push(tokio::spawn(async move {
            loop {
                match updates.recv().await {
                    Ok(state) => {
                        let frame =
                            Outbound::Binary(Bytes::from(frame::tagged(frame::STATE, &state)));
                        let c = &gw.control;
                        if out.try_send(frame).is_ok() {
                            &c.forwarded
                        } else {
                            &c.dropped
                        }
                        .fetch_add(1, Ordering::Relaxed);
                    }
                    Err(broadcast::error::RecvError::Lagged(n)) => {
                        gw.control.dropped.fetch_add(n, Ordering::Relaxed);
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        }));
        Ok(())
    }

    pub async fn on_frame(&self, frame_bytes: Bytes) -> Option<Outbound> {
        let (&tag, _) = frame_bytes.split_first()?;
        match tag {
            frame::HEARTBEAT => self.on_heartbeat(frame_bytes.slice(1..)).await,
            frame::CHUNK => self.on_chunk(frame_bytes.slice(1..)).await,
            frame::REQUEST => {
                let id = frame::read_id(&frame_bytes)?;
                self.on_request(id, &frame_bytes[5..]).await
            }
            other => Some(report("error", format!("unexpected frame 0x{other:02x}"))),
        }
    }

    async fn on_heartbeat(&self, body: Bytes) -> Option<Outbound> {
        match codec::decode_heartbeat(&body) {
            Ok(hb) if hb.participant == self.id => {
                if let Err(err) = self.participant.send_heartbeat(&hb).await {
                    warn!(participant = %self.id, %err, "heartbeat");
                }
                None
            }
            Ok(hb) => Some(report(
                "error",
                format!(
                    "a heartbeat for {} on {}'s connection",
                    hb.participant, self.id
                ),
            )),
            Err(err) => Some(report("error", format!("heartbeat: {err}"))),
        }
    }

    async fn on_chunk(&self, body: Bytes) -> Option<Outbound> {
        let chunk = match codec::decode_chunk(body.clone()) {
            Ok(chunk) => chunk,
            Err(err) => return Some(report("error", format!("chunk: {err}"))),
        };
        if chunk.source != self.id {
            return Some(report(
                "error",
                format!("a chunk from {} on {}'s connection", chunk.source, self.id),
            ));
        }
        let view = self.participant.authority()?;
        let Some(part) = view.part(chunk.channel).filter(|p| p.command.is_some()) else {
            return Some(report(
                "error",
                format!("{} is not a commandable part", chunk.channel),
            ));
        };
        // Only the edge fences: a chunk this snapshot would refuse is reported and still forwarded.
        let verdict = view
            .check_fence(chunk.channel, chunk.lease_token, chunk.epoch)
            .err();
        if let Err(err) = self.publish_chunk(part, &view, &chunk).await {
            return Some(report("error", format!("chunk: {err}")));
        }
        verdict.map(|fence| {
            Outbound::Text(
                json!({
                    "type": "fence",
                    "channel": chunk.channel.0,
                    "token": chunk.lease_token.0,
                    "reason": fence.to_string(),
                    "forwarded": true,
                })
                .to_string(),
            )
        })
    }

    async fn publish_chunk(
        &self,
        part: &PartSpec,
        view: &AuthoritySnapshot,
        chunk: &ActionChunk,
    ) -> Result<(), SessionError> {
        let key = self.gw.keys.commands(&part.owner, part.path.as_str());
        let sealed = self
            .participant
            .sealer()
            .seal_chunk(&key, &part.owner, chunk)?;
        let mut chunks = self.chunks.lock().await;
        let publisher = match chunks.entry(part.channel) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => {
                let stream = part.stream().map_err(|reason| SessionError::WrongChannel {
                    part: part.qualified(),
                    reason,
                })?;
                let qos = stream_qos(&stream, view.clock_mode);
                let publisher = self
                    .gw
                    .transport
                    .session(TrafficClass::of(part.priority))
                    .declare_publisher(key)
                    .priority(qos.priority)
                    .reliability(qos.reliability)
                    .congestion_control(qos.congestion)
                    .express(qos.express)
                    .await?;
                e.insert(publisher)
            }
        };
        publisher.put(sealed).wait()?;
        Ok(())
    }

    async fn on_request(&self, id: u32, body: &[u8]) -> Option<Outbound> {
        let request = match codec::decode_request(body) {
            Ok(request) => request,
            Err(err) => return Some(report("error", format!("request: {err}"))),
        };
        let p = &self.participant;
        let result: Result<Vec<crate::wire::Lease>, CtlError> = if request.from != self.id {
            Err(CtlError::new(
                CtlStatus::Forbidden,
                format!("{} cannot send verbs as {}", self.id, request.from),
            ))
        } else {
            match request.command {
                Command::GrantLease {
                    channels,
                    release,
                    ttl_ns,
                    ..
                } => p
                    .grant_leases(channels, release, ttl_ns.map(Duration::from_nanos))
                    .await
                    .map_err(|e| refusal(&e)),
                Command::ReleaseLease { to: Some(_), .. } => Err(CtlError::new(
                    CtlStatus::Unsupported,
                    "the gateway does not forward a hand-back (lease.handback)",
                )),
                Command::ReleaseLease {
                    channels,
                    token,
                    to: None,
                } => p
                    .release_leases(channels, token)
                    .await
                    .map(|_| Vec::new())
                    .map_err(|e| refusal(&e)),
                Command::Arm => p.arm().await.map(|_| Vec::new()).map_err(|e| refusal(&e)),
                Command::Rearm { robot } => p
                    .rearm(&robot)
                    .await
                    .map(|_| Vec::new())
                    .map_err(|e| refusal(&e)),
                Command::Disarm => p
                    .disarm()
                    .await
                    .map(|_| Vec::new())
                    .map_err(|e| refusal(&e)),
                Command::Estop { reason, .. } => match p.start_estop(reason).await {
                    Ok(stopping) => {
                        // The browser's next frames do not wait for the robots.
                        let (p, out) = (p.clone(), self.out.clone());
                        tokio::spawn(async move {
                            let stopped = stopping.applied().await.map(|()| Vec::new());
                            let stopped = stopped.map_err(|e| refusal(&e));
                            let _ = out.send(answer(&p, id, stopped)).await;
                        });
                        return None;
                    }
                    Err(err) => Err(refusal(&err)),
                },
                other => Err(CtlError::new(
                    CtlStatus::Forbidden,
                    format!("the gateway does not forward {}", verb_name(&other)),
                )),
            }
        };
        Some(answer(p, id, result))
    }
}

fn answer(p: &Participant, id: u32, result: Result<Vec<crate::wire::Lease>, CtlError>) -> Outbound {
    let Some(state) = p.authority() else {
        return report("error", "no authority snapshot");
    };
    let (result, leases) = match result {
        Ok(leases) => (Ok(()), leases),
        Err(err) => (Err(err), Vec::new()),
    };
    let reply = CtlReply {
        request_id: 0,
        result,
        state,
        leases,
        keys: Vec::new(),
    };
    Outbound::Binary(Bytes::from(frame::with_id(
        frame::REPLY,
        id,
        &codec::encode_reply(&reply),
    )))
}

impl Drop for BrowserLink {
    fn drop(&mut self) {
        for task in &self.tasks {
            task.abort();
        }
        info!(participant = %self.id, "browser left");
    }
}

fn verb_name(command: &Command) -> &'static str {
    match command {
        Command::Attach { .. } => "attach",
        Command::Detach { .. } => "detach",
        Command::DeclareParts { .. } => "declare_parts",
        Command::DeclareBinding { .. } => "declare_binding",
        Command::DemandAck { .. } => "demand_ack",
        Command::Clear => "clear",
        Command::EnterSafe { .. } => "enter_safe",
        Command::Keep { .. } => "keep",
        _ => "this verb",
    }
}

pub fn report(kind: &str, message: impl Into<String>) -> Outbound {
    Outbound::Text(json!({"type": kind, "message": message.into()}).to_string())
}
