//! The session's robots on the host's datagram path: their routes, kept in
//! step with their parts and bindings, and the fallbacks either end makes.

mod fallback;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use rlmesh_protocol::datagram::{self, HEADER_LEN, MAX_DATAGRAM};
use tracing::{info, warn};

use crate::clock::nanos;
use crate::host::HostActor;
use crate::host::datagram::{DatagramRelay, Down, RobotPath, Up};
use crate::metrics::PathTime;
use crate::transport::{TrafficClass, declare_publisher, stream_qos};
use crate::wire::version::LINK_DATAGRAM;
use crate::wire::{
    AuthoritySnapshot, ChannelId, ChannelPriority, DataPath, DatagramRoute, DatagramRoutes,
    DatagramStats, PartSpec, ParticipantId, Role,
};
use fallback::{Fall, Fallback, Seen, Verdict};

const HEALTHY: Duration = Duration::from_millis(300);

pub(in crate::host) struct DatagramSession {
    pub(in crate::host) relay: Arc<DatagramRelay>,
    robots: BTreeMap<ParticipantId, Entry>,
}

struct Entry {
    path: Arc<RobotPath>,
    downs: Vec<Arc<Down>>,
    ups: Vec<Arc<Up>>,
    /// The realtime parts the routes were made for, by channel.
    parts: Vec<ChannelId>,
    fallback: Fallback,
}

impl DatagramSession {
    pub(in crate::host) fn new(relay: Arc<DatagramRelay>) -> Self {
        Self {
            relay,
            robots: BTreeMap::new(),
        }
    }

    fn remove(&mut self, robot: &ParticipantId) {
        if let Some(mut entry) = self.robots.remove(robot) {
            drop_routes(&self.relay, &mut entry);
            self.relay.remove_probe(&entry.path);
        }
    }
}

fn drop_routes(relay: &DatagramRelay, entry: &mut Entry) {
    for down in entry.downs.drain(..) {
        relay.remove_down(&down);
    }
    for up in entry.ups.drain(..) {
        relay.remove_up(&up);
    }
}

fn chunk_too_large(state: &AuthoritySnapshot, part: &PartSpec) -> Option<(usize, String, u32)> {
    let stride = part
        .command
        .as_ref()?
        .layout()
        .ok()
        .and_then(|l| l.stride())?;
    state
        .bindings
        .iter()
        .filter(|b| b.channels.contains(&part.channel))
        .filter_map(|b| {
            let grid = b.grids.iter().find(|g| g.channel == part.channel)?;
            (grid.chunk > 0).then(|| {
                let bound = datagram::chunk_bound(
                    part.channel,
                    &b.participant,
                    b.contracts.len(),
                    grid.chunk,
                    stride,
                );
                (bound, b.participant.to_string(), grid.chunk)
            })
        })
        .find(|(bound, _, _)| !datagram::fits(*bound))
}

const ROOM: usize = MAX_DATAGRAM - HEADER_LEN;

impl HostActor {
    pub(super) async fn sync_datagram(&mut self) {
        let Some(mut session) = self.datagram.take() else {
            return;
        };
        let state = self.snapshot();
        let eligible: Vec<_> = state
            .roster
            .iter()
            .filter(|p| {
                p.present
                    && p.has_role(Role::Embodiment)
                    && p.supports.iter().any(|f| f == LINK_DATAGRAM)
            })
            .map(|p| (p.id.clone(), p.generation))
            .collect();
        let gone: Vec<ParticipantId> = session
            .robots
            .iter()
            .filter(|(id, entry)| {
                !eligible
                    .iter()
                    .any(|(e, g)| e == *id && *g == entry.path.generation)
            })
            .map(|(id, _)| id.clone())
            .collect();
        for robot in gone {
            session.remove(&robot);
        }
        for (robot, generation) in eligible {
            if !session.robots.contains_key(&robot) {
                let peer = self
                    .peers
                    .read()
                    .ok()
                    .and_then(|p| p.current.get(&robot).cloned())
                    .filter(|p| p.identity.generation == generation);
                let Some(peer) = peer else {
                    continue;
                };
                let probe_key = self.keys.datagram_probe(&robot);
                let Some(path) =
                    session
                        .relay
                        .add_robot(robot.clone(), peer, probe_key, self.host_keys.clone())
                else {
                    warn!(%robot, "no free datagram route: its realtime parts ride TCP");
                    continue;
                };
                session.robots.insert(
                    robot.clone(),
                    Entry {
                        path,
                        downs: Vec::new(),
                        ups: Vec::new(),
                        parts: Vec::new(),
                        fallback: Fallback::new(self.now()),
                    },
                );
            }
            self.sync_routes(&mut session, &state, &robot).await;
        }
        self.datagram = Some(session);
    }

    async fn sync_routes(
        &mut self,
        session: &mut DatagramSession,
        state: &AuthoritySnapshot,
        robot: &ParticipantId,
    ) {
        let Some(entry) = session.robots.get_mut(robot) else {
            return;
        };
        if !lock_active(&entry.path) {
            return;
        }
        let parts: Vec<&PartSpec> = state
            .parts
            .iter()
            .filter(|p| &p.owner == robot && p.priority == ChannelPriority::Realtime)
            .collect();
        let channels: Vec<ChannelId> = parts.iter().map(|p| p.channel).collect();
        if channels == entry.parts {
            let mut kept = Vec::with_capacity(entry.downs.len());
            for down in entry.downs.drain(..) {
                let too_large = parts
                    .iter()
                    .find(|p| p.channel == down.channel)
                    .and_then(|p| Some((p, chunk_too_large(state, p)?)));
                match too_large {
                    Some((part, (bound, by, chunk))) => {
                        session.relay.remove_down(&down);
                        self.warn_chunk_too_large(part, bound, &by, chunk);
                    }
                    None => kept.push(down),
                }
            }
            entry.downs = kept;
            return;
        }
        drop_routes(&session.relay, entry);
        entry.parts = channels;
        let path = entry.path.clone();
        let clock = state.clock_mode;
        let mut downs = Vec::new();
        let mut ups = Vec::new();
        for part in &parts {
            if part.command.is_some() {
                match chunk_too_large(state, part) {
                    Some((bound, by, chunk)) => self.warn_chunk_too_large(part, bound, &by, chunk),
                    None => {
                        let key = self.keys.commands(robot, part.path.as_str());
                        let realtime = self.transport.session(TrafficClass::Realtime).clone();
                        if let Some(down) = session
                            .relay
                            .add_down(&path, part.channel, &realtime, key)
                            .await
                        {
                            downs.push(down);
                        }
                    }
                }
            }
            let streams = [
                part.stream().ok(),
                part.applied_stream().and_then(Result::ok),
            ];
            for stream in streams.into_iter().flatten() {
                if stream.event {
                    continue;
                }
                let bound = datagram::sample_bound(&stream);
                if !datagram::fits(bound) {
                    if let Some(held_back) =
                        self.quiet
                            .admit("sample too large", &stream.qualified(), self.now())
                    {
                        warn!(
                            part = %stream.qualified(),
                            bytes = bound,
                            room = ROOM,
                            held_back,
                            "its samples stay on TCP: a sealed sample can be {bound} bytes, past \
                             the datagram path's {ROOM}; send smaller samples, or keep the part \
                             on TCP (as it is now)"
                        );
                    }
                    continue;
                }
                let key = self.keys.data(robot, &stream.path);
                let qos = stream_qos(&stream, clock);
                let publisher = match declare_publisher(
                    &self.transport,
                    TrafficClass::Realtime,
                    key.clone(),
                    qos,
                )
                .await
                {
                    Ok(publisher) => publisher,
                    Err(err) => {
                        warn!(part = %stream.qualified(), %err, "no relay publisher: its samples stay on TCP");
                        continue;
                    }
                };
                if let Some(up) =
                    session
                        .relay
                        .add_up(&path, stream.channel, stream.applied, key, publisher)
                {
                    ups.push(up);
                }
            }
        }
        let board = self.links.get(robot).and_then(|l| l.datagram);
        let Some(entry) = session.robots.get_mut(robot) else {
            return;
        };
        let routed = !downs.is_empty() || !ups.is_empty();
        entry
            .fallback
            .routed(self.now(), entry.path.counts(), board, routed);
        info!(
            %robot,
            port = session.relay.port(),
            down = downs.len(),
            up = ups.len(),
            "realtime parts on the datagram path (UDP)"
        );
        entry.downs = downs;
        entry.ups = ups;
    }

    fn warn_chunk_too_large(&mut self, part: &PartSpec, bound: usize, by: &str, chunk: u32) {
        let name = format!("{}:{}", part.owner, part.path);
        if let Some(held_back) = self.quiet.admit("chunk too large", &name, self.now()) {
            warn!(
                part = %name,
                bytes = bound,
                room = ROOM,
                held_back,
                "its chunks stay on TCP: {by}'s binding sends up to {chunk} actions a chunk, up to \
                 {bound} bytes sealed, past the datagram path's {ROOM}; send fewer actions per \
                 chunk, or keep the part on TCP (as it is now)"
            );
        }
    }

    pub(super) async fn check_datagram(&mut self) {
        let Some(mut session) = self.datagram.take() else {
            return;
        };
        let now_ns = self.now();
        let strict = self.config.datagram_strict;
        let mut changed = false;
        let mut retried = false;
        let robots: Vec<ParticipantId> = session.robots.keys().cloned().collect();
        for robot in robots {
            let healthy = self
                .links
                .get(&robot)
                .and_then(|l| l.stats.last_arrival_ns())
                .is_some_and(|at| now_ns.saturating_sub(at) < nanos(HEALTHY));
            let board = self.links.get(&robot).and_then(|l| l.datagram);
            let Some(entry) = session.robots.get_mut(&robot) else {
                continue;
            };
            let seen = Seen {
                active: lock_active(&entry.path),
                healthy,
                host: entry.path.counts(),
                board,
                probe_age: entry.path.probe_age(),
            };
            let verdict = entry.fallback.judge(&seen, strict, now_ns);
            if !seen.active {
                if let Verdict::Return(time) = verdict {
                    entry.path.reactivate();
                    entry.parts.clear();
                    info!(
                        %robot,
                        returns = time.returns,
                        on_udp_s = time.datagram.as_secs(),
                        on_tcp_s = time.session.as_secs(),
                        "its probes arrive again: its realtime parts go back on the datagram path"
                    );
                    retried = true;
                }
                continue;
            }
            if !matches!(verdict, Verdict::FallBack(Fall { by_board: true, .. })) {
                changed |= self.drop_oversize(&session.relay, entry);
            }
            match verdict {
                Verdict::FallBack(fall) => {
                    Self::move_back(&session.relay, entry, &robot, fall);
                    changed = true;
                }
                Verdict::Strict(why) => {
                    if let Some(held_back) =
                        self.quiet.admit("datagram broken", robot.as_str(), now_ns)
                    {
                        warn!(
                            %robot,
                            held_back,
                            "{why}, but the session is strict (--board-data udp-only): its realtime \
                             parts stay on the datagram path"
                        );
                    }
                }
                Verdict::Stay | Verdict::Return(_) => {}
            }
        }
        self.datagram = Some(session);
        if retried {
            self.sync_datagram().await;
            changed = true;
        }
        if changed {
            self.publish().await;
        }
    }

    fn drop_oversize(&self, relay: &DatagramRelay, entry: &mut Entry) -> bool {
        let oversize: Vec<(ChannelId, usize)> = entry
            .downs
            .iter()
            .filter_map(|d| Some((d.channel, d.oversize()?)))
            .collect();
        for &(channel, bytes) in &oversize {
            if let Some(at) = entry.downs.iter().position(|d| d.channel == channel) {
                let down = entry.downs.remove(at);
                relay.remove_down(&down);
            }
            let name = self.authority.part_name(channel);
            warn!(
                part = %name,
                bytes,
                room = ROOM,
                "its chunks go back to TCP: one sealed chunk was {bytes} bytes, past the \
                 datagram path's {ROOM}; send fewer actions per chunk, or keep the part on TCP"
            );
        }
        !oversize.is_empty()
    }

    fn move_back(relay: &DatagramRelay, entry: &mut Entry, robot: &ParticipantId, fall: Fall) {
        entry.path.fall_back();
        drop_routes(relay, entry);
        let Fall {
            why, retry, time, ..
        } = fall;
        warn!(
            %robot,
            fallbacks = time.fallbacks,
            on_udp_s = time.datagram.as_secs(),
            on_tcp_s = time.session.as_secs(),
            retry_s = retry.as_secs(),
            "{why}: its realtime parts ride TCP, and go back on the datagram path when its \
             probes arrive, from {}s on (is UDP port {} open both ways?)",
            retry.as_secs(),
            relay.port()
        );
    }

    pub(in crate::host) fn routes_of(&self, robot: &ParticipantId) -> Option<DatagramRoutes> {
        let entry = self.datagram.as_ref()?.robots.get(robot)?;
        if !lock_active(&entry.path) {
            return None;
        }
        let downs = entry.downs.iter().map(|d| DatagramRoute {
            route: d.id,
            channel: d.channel,
            up: false,
        });
        let ups = entry.ups.iter().map(|u| DatagramRoute {
            route: u.id,
            channel: u.channel,
            up: true,
        });
        Some(DatagramRoutes {
            probe: entry.path.probe,
            routes: downs.chain(ups).collect(),
        })
    }

    pub(in crate::host) fn data_path(
        &self,
        robot: &ParticipantId,
    ) -> (DataPath, Option<DatagramStats>) {
        let (path, stats, _) = self.data_path_time(robot);
        (path, stats)
    }

    pub(in crate::host) fn data_path_time(
        &self,
        robot: &ParticipantId,
    ) -> (DataPath, Option<DatagramStats>, Option<PathTime>) {
        let is_robot = self
            .authority
            .participant(robot)
            .is_some_and(|p| p.has_role(Role::Embodiment));
        if !is_robot {
            return (DataPath::Unknown, None, None);
        }
        let Some(entry) = self.datagram.as_ref().and_then(|d| d.robots.get(robot)) else {
            return (DataPath::Session, None, None);
        };
        let stats = entry.path.stats();
        let routed = !entry.downs.is_empty() || !entry.ups.is_empty();
        let path = if stats.active && routed {
            DataPath::Datagram
        } else {
            DataPath::Session
        };
        (path, Some(stats), Some(entry.fallback.time(self.now())))
    }

    pub(in crate::host) fn datagram_relay(
        &self,
        robot: &ParticipantId,
    ) -> Option<crate::metrics::RelayTiming> {
        let entry = self.datagram.as_ref()?.robots.get(robot)?;
        Some(entry.path.relay_timing())
    }

    pub(super) fn log_data_path(&self, robot: &ParticipantId) {
        let Some(info) = self.authority.participant(robot) else {
            return;
        };
        if !info.has_role(Role::Embodiment) {
            return;
        }
        let asks = info.supports.iter().any(|f| f == LINK_DATAGRAM);
        let path = match (&self.datagram, asks) {
            (Some(_), true) => "udp",
            (Some(_), false) => "tcp (the robot does not take the datagram path)",
            (None, _) => "tcp",
        };
        info!(%robot, "realtime parts over {path}");
    }
}

fn lock_active(path: &RobotPath) -> bool {
    path.stats().active
}
