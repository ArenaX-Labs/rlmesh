//! The host task: the IO half. It turns each receive and wake-up into an [`Input`], stamps it
//! once with the host clock, lets the [`HostState`] decide, and carries the [`Output`]s out in
//! order.

mod routes;

pub(super) use routes::Routes;

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use crate::wire::{AuthoritySnapshot, ParticipantId, ParticipantReport, SessionId, SessionKeys};
use tokio::sync::{broadcast, mpsc, oneshot, watch};
use tokio::time::MissedTickBehavior;
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};
use zenoh::Wait;
use zenoh::query::Query;
use zenoh::sample::SampleKind;

use crate::authority::AuthorityEvent;
use crate::clock::Clock;
use crate::error::SessionError;
use crate::host::history::{HistoryStore, HistorySync};
use crate::host::peer::{Echoes, Seals};
use crate::host::state::{HostState, Input, Io, Output, Paths, QueryId, Topic};
use crate::host::{AccessChange, KeepRecording};
use crate::metrics::ParticipantHealth;
use crate::transport::{CONTROL_PRIORITY, HEARTBEAT_CONGESTION, RESENT_CONGESTION, Transport};

const HEALTH_PERIOD: Duration = Duration::from_secs(1);

type Fifo<T> = zenoh::handlers::FifoChannelHandler<T>;
type Queries = zenoh::query::Queryable<Fifo<Query>>;

/// The IO a decision waits on: the recording callback and the datagram relay's routes.
pub(super) struct Ports {
    pub(super) session: SessionId,
    pub(super) keep: Option<KeepRecording>,
    pub(super) datagram: Option<Routes>,
}

impl Io for Ports {
    fn keep(&mut self, label: &str) -> Result<String, String> {
        match &self.keep {
            Some(keep) => keep(self.session, label),
            None => Err("this host records nothing to keep".into()),
        }
    }

    fn paths(&mut self) -> Option<&mut dyn Paths> {
        self.datagram
            .as_mut()
            .map(|routes| routes as &mut dyn Paths)
    }
}

/// How often the host wakes itself.
pub(super) struct Periods {
    pub(super) tick: Duration,
    pub(super) republish: Duration,
    pub(super) health_log: Option<Duration>,
}

pub(super) struct HostActor {
    pub(super) state: HostState,
    pub(super) ports: Ports,
    pub(super) periods: Periods,
    pub(super) clock: Arc<dyn Clock>,
    pub(super) transport: Transport,
    pub(super) keys: SessionKeys,
    /// Shared with the echo callback.
    pub(super) epoch: Arc<AtomicU64>,
    /// Shared with the heartbeat and report callbacks and the history store.
    pub(super) seals: Seals,
    pub(super) echoes: Echoes,
    pub(super) publisher: zenoh::pubsub::Publisher<'static>,
    /// Signed `host/health`.
    pub(super) health_out: zenoh::pubsub::Publisher<'static>,
    pub(super) snapshot_tx: watch::Sender<AuthoritySnapshot>,
    pub(super) health_tx: watch::Sender<Vec<ParticipantHealth>>,
    pub(super) events: broadcast::Sender<AuthorityEvent>,
    pub(super) store: HistoryStore,
    /// The history subscriptions' thread, when history is on.
    pub(super) history: Option<HistorySync>,
    /// The queries the decision half has yet to answer or drop.
    pub(super) queries: HashMap<QueryId, Query>,
    pub(super) next_query: u64,
}

impl HostActor {
    pub(super) async fn start(&mut self) {
        let now = self.clock.now_ns();
        let outputs = self.state.start(now);
        self.apply(outputs, &mut None).await;
    }

    pub(super) async fn run(
        &mut self,
        cancel: CancellationToken,
        mut heartbeats: mpsc::Receiver<(ParticipantId, crate::wire::Heartbeat, i64)>,
        mut reports: mpsc::Receiver<(ParticipantId, u32, ParticipantReport)>,
        mut access: mpsc::UnboundedReceiver<AccessChange>,
        (handshakes, ctl, state, views): (Queries, Queries, Queries, Queries),
        presence: zenoh::pubsub::Subscriber<Fifo<zenoh::sample::Sample>>,
    ) {
        let interval = |period: Duration| {
            let mut interval = tokio::time::interval(period.max(Duration::from_millis(1)));
            interval.set_missed_tick_behavior(MissedTickBehavior::Delay);
            interval
        };
        let mut tick = interval(self.periods.tick);
        let mut republish = interval(self.periods.republish);
        let mut health = interval(self.periods.health_log.unwrap_or(Duration::from_secs(1)));
        let mut health_out = interval(HEALTH_PERIOD);

        loop {
            let mut done = None;
            let input = tokio::select! {
                () = cancel.cancelled() => break,
                query = handshakes.recv_async() => match query {
                    Ok(query) => {
                        let payload = query.payload().map(|p| p.to_bytes().into_owned());
                        Input::Handshake { query: self.hold(query), payload }
                    }
                    Err(_) => break,
                },
                query = ctl.recv_async() => match query {
                    Ok(query) => {
                        let payload = query
                            .payload()
                            .map(|p| p.to_bytes().into_owned())
                            .unwrap_or_default();
                        Input::Ctl { query: self.hold(query), payload }
                    }
                    Err(_) => break,
                },
                query = state.recv_async() => match query {
                    Ok(query) => Input::StateQuery { query: self.hold(query) },
                    Err(_) => break,
                },
                query = views.recv_async() => match query {
                    Ok(query) => {
                        let key = query.key_expr().as_str().to_owned();
                        Input::ViewQuery { query: self.hold(query), key }
                    }
                    Err(_) => break,
                },
                Some((from, heartbeat, t2_ns)) = heartbeats.recv() => {
                    Input::Heartbeat { from, heartbeat, t2_ns }
                }
                Some((from, generation, report)) = reports.recv() => {
                    Input::Report { from, generation, report }
                }
                Some((change, applied)) = access.recv() => {
                    done = Some(applied);
                    Input::Access(change)
                }
                sample = presence.recv_async() => match sample {
                    Ok(sample) => Input::Presence {
                        key: sample.key_expr().as_str().to_owned(),
                        deleted: sample.kind() == SampleKind::Delete,
                    },
                    Err(_) => break,
                },
                _ = tick.tick() => {
                    let mut queued = Vec::new();
                    while let Ok(heartbeat) = heartbeats.try_recv() {
                        queued.push(heartbeat);
                    }
                    Input::Tick { heartbeats: queued }
                }
                _ = republish.tick() => Input::Republish,
                _ = health_out.tick() => Input::HealthOut,
                _ = health.tick() => Input::Health,
            };
            let now = self.clock.now_ns();
            let outputs = self.state.step(now, input, &mut self.ports);
            self.apply(outputs, &mut done).await;
        }
        debug!(session = %self.ports.session, "session host stopped");
    }

    fn hold(&mut self, query: Query) -> QueryId {
        let id = QueryId(self.next_query);
        self.next_query += 1;
        self.queries.insert(id, query);
        id
    }

    async fn apply(
        &mut self,
        outputs: Vec<Output>,
        done: &mut Option<oneshot::Sender<Result<(), SessionError>>>,
    ) {
        let mut outputs = VecDeque::from(outputs);
        while let Some(output) = outputs.pop_front() {
            match output {
                Output::Reply { query, payload } => {
                    if let Some(query) = self.queries.remove(&query) {
                        reply(query, payload);
                    }
                }
                Output::StateReply {
                    query,
                    state,
                    header,
                } => {
                    if let Some(query) = self.queries.remove(&query) {
                        let at = self.transport.control().new_timestamp();
                        reply_state(query, state, header, at);
                    }
                }
                Output::Discard { query } => {
                    if let Some(query) = self.queries.remove(&query) {
                        tokio::task::spawn_blocking(move || drop(query));
                    }
                }
                Output::Publish { topic, payload } => {
                    if let Err(err) = self.put(&topic, payload).await {
                        let unsent = self.unsent(topic, &err);
                        for output in unsent.into_iter().rev() {
                            outputs.push_front(output);
                        }
                    }
                }
                Output::DeclareEcho {
                    participant,
                    generation,
                } => self.declare_echo(participant, generation).await,
                Output::DropEcho {
                    participant,
                    generation,
                } => {
                    if let Ok(mut echoes) = self.echoes.write()
                        && echoes
                            .get(&participant)
                            .is_some_and(|(g, _)| *g == generation)
                    {
                        echoes.remove(&participant);
                    }
                }
                Output::Peer(seal) => self.seals.set(seal),
                Output::PeerGone {
                    participant,
                    generation,
                } => self.seals.retire(&participant, generation),
                Output::Snapshot(snapshot) => {
                    self.snapshot_tx.send_replace(snapshot);
                }
                Output::Health(rows) => {
                    self.health_tx.send_replace(rows);
                }
                Output::Event(event) => {
                    let _ = self.events.send(event);
                }
                Output::Epoch(epoch) => self.epoch.store(epoch.0, Ordering::Relaxed),
                Output::HistoryAccess(access) => {
                    if let Ok(mut shared) = self.store.access.write() {
                        *shared = access;
                    }
                }
                Output::HistoryWanted(wanted) => {
                    if let Some(history) = &mut self.history {
                        history.set(wanted);
                    }
                }
                Output::Changed(applied) => {
                    if let Some(done) = done.take() {
                        let _ = done.send(applied);
                    }
                }
            }
        }
    }

    async fn put(&self, topic: &Topic, payload: Vec<u8>) -> Result<(), zenoh::Error> {
        let key = match topic {
            Topic::HostState => return self.publisher.put(payload).await,
            Topic::HostHealth => return self.health_out.put(payload).await,
            Topic::HostView(robot) => self.keys.host_view(robot),
            Topic::ParticipantView(robot) => self.keys.participant_view(robot),
            Topic::Keys(participant) => self.keys.participant_keys(participant),
        };
        self.transport
            .control()
            .put(key, payload)
            .priority(CONTROL_PRIORITY)
            .congestion_control(RESENT_CONGESTION)
            .express(true)
            .await
    }

    fn unsent(&mut self, topic: Topic, err: &zenoh::Error) -> Vec<Output> {
        match topic {
            Topic::HostState => {
                warn!(%err, "authority publish failed");
                Vec::new()
            }
            Topic::HostHealth => {
                debug!(%err, "health publish failed");
                Vec::new()
            }
            Topic::Keys(participant) => {
                warn!(%participant, %err, "key delivery failed");
                Vec::new()
            }
            Topic::ParticipantView(robot) => {
                warn!(%robot, %err, "sealed device view publish failed");
                self.state.view_unsent(&robot);
                Vec::new()
            }
            Topic::HostView(robot) => {
                warn!(%robot, %err, "device view publish failed");
                self.state.view_unsent(&robot);
                Vec::new()
            }
        }
    }

    async fn declare_echo(&self, id: ParticipantId, generation: u32) {
        let declared = self
            .echoes
            .read()
            .is_ok_and(|echoes| echoes.get(&id).is_some_and(|(g, _)| *g == generation));
        if declared {
            return;
        }
        match self
            .transport
            .control()
            .declare_publisher(self.keys.heartbeat_echo(&id))
            .priority(CONTROL_PRIORITY)
            .congestion_control(HEARTBEAT_CONGESTION)
            .express(true)
            .await
        {
            Ok(publisher) => {
                if let Ok(mut echoes) = self.echoes.write() {
                    echoes.insert(id, (generation, Arc::new(publisher)));
                }
            }
            Err(err) => warn!(%id, %err, "echo publisher"),
        }
    }
}

fn reply(query: Query, payload: Vec<u8>) {
    tokio::task::spawn_blocking(move || {
        if let Err(err) = query
            .reply(query.key_expr().clone(), payload)
            .express(true)
            .wait()
        {
            warn!(%err, "reply failed");
        }
    });
}

fn reply_state(
    query: Query,
    signed: Vec<u8>,
    header: Result<Vec<u8>, String>,
    at: zenoh::time::Timestamp,
) {
    tokio::task::spawn_blocking(move || {
        let key = query.key_expr().clone();
        let sent = query
            .reply(key.clone(), signed)
            .timestamp(at)
            .express(true)
            .wait()
            .map_err(|err| err.to_string())
            .and(header)
            .and_then(|header| {
                query
                    .reply(key, header)
                    .express(true)
                    .wait()
                    .map_err(|err| err.to_string())
            });
        if let Err(err) = sent {
            warn!(%err, "reply failed");
        }
    });
}
