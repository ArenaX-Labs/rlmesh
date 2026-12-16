//! The session's robots on the host's datagram path: which routes they get, kept in step with
//! their parts and bindings, and the fallbacks either end makes. The routes themselves are the
//! IO half's ([`Paths`]); this side keeps what it asked for.

mod fallback;

use core::time::Duration;
use std::sync::Arc;

use rlmesh_protocol::datagram::{self, HEADER_LEN, MAX_DATAGRAM};
use tracing::{info, warn};

use crate::clock::nanos;
use crate::host::datagram::PathCounts;
use crate::host::peer::Peer;
use crate::host::state::{HostState, Io};
use crate::metrics::{PathTime, RelayTiming};
use crate::wire::version::LINK_DATAGRAM;
use crate::wire::{
    AuthoritySnapshot, ChannelId, ChannelPriority, ClockMode, DataPath, DatagramRoute,
    DatagramRoutes, DatagramStats, PartSpec, ParticipantId, Role, StreamSpec,
};
use fallback::{Fall, Fallback, Seen, Verdict};

const HEALTHY: Duration = Duration::from_millis(300);

/// The datagram relay's routes for this session's robots, as the IO half keeps them.
pub(in crate::host) trait Paths {
    /// The relay's UDP port.
    fn port(&self) -> u16;

    /// Puts `robot` on the path with its probe route; `None` when no route is free.
    fn add_robot(&mut self, robot: &ParticipantId, peer: Arc<Peer>) -> Option<u16>;

    /// Takes `robot` and every route of it off the path.
    fn remove_robot(&mut self, robot: &ParticipantId);

    /// A route carrying the chunks published on `key` down to `robot`.
    fn add_down(&mut self, robot: &ParticipantId, channel: ChannelId, key: String) -> Option<u16>;

    /// A route carrying `robot`'s samples of `stream` up, published on `key`.
    fn add_up(
        &mut self,
        robot: &ParticipantId,
        stream: &StreamSpec,
        key: String,
        clock: ClockMode,
    ) -> Option<u16>;

    fn remove_route(&mut self, robot: &ParticipantId, route: u16);

    /// The path stops carrying `robot`'s parts.
    fn fall_back(&mut self, robot: &ParticipantId);

    /// The path carries `robot`'s parts again.
    fn reactivate(&mut self, robot: &ParticipantId);

    /// The relay's counters for `robot`.
    fn seen(&self, robot: &ParticipantId) -> Option<PathSeen>;
}

/// What the relay counted of one robot's path.
#[derive(Clone, Debug)]
pub(in crate::host) struct PathSeen {
    pub(in crate::host) counts: PathCounts,
    pub(in crate::host) stats: DatagramStats,
    pub(in crate::host) relay: RelayTiming,
    /// How long ago its newest probe arrived.
    pub(in crate::host) probe_age: Option<Duration>,
    /// Down routes a chunk too large for a datagram arrived on, with its size.
    pub(in crate::host) oversize: Vec<(u16, usize)>,
}

pub(super) struct Robot {
    generation: u32,
    probe: u16,
    /// The path carries its realtime parts.
    active: bool,
    downs: Vec<(u16, ChannelId)>,
    ups: Vec<(u16, ChannelId)>,
    /// The realtime parts the routes were made for, by channel.
    parts: Vec<ChannelId>,
    fallback: Fallback,
}

impl Robot {
    fn drop_routes(&mut self, robot: &ParticipantId, paths: &mut dyn Paths) {
        for (route, _) in self.downs.drain(..) {
            paths.remove_route(robot, route);
        }
        for (route, _) in self.ups.drain(..) {
            paths.remove_route(robot, route);
        }
    }

    fn routed(&self) -> bool {
        !self.downs.is_empty() || !self.ups.is_empty()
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

impl HostState {
    pub(super) fn sync_datagram(&mut self, io: &mut dyn Io) {
        if self.config.datagram.is_none() {
            return;
        }
        let Some(paths) = io.paths() else {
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
        let gone: Vec<ParticipantId> = self
            .paths
            .iter()
            .filter(|(id, robot)| {
                !eligible
                    .iter()
                    .any(|(e, g)| e == *id && *g == robot.generation)
            })
            .map(|(id, _)| id.clone())
            .collect();
        for robot in gone {
            self.paths.remove(&robot);
            paths.remove_robot(&robot);
        }
        for (robot, generation) in eligible {
            if !self.paths.contains_key(&robot) {
                let peer = self
                    .peers
                    .read()
                    .ok()
                    .and_then(|p| p.current.get(&robot).cloned())
                    .filter(|p| p.identity.generation == generation);
                let Some(peer) = peer else {
                    continue;
                };
                let Some(probe) = paths.add_robot(&robot, peer) else {
                    warn!(%robot, "no free datagram route: its realtime parts ride TCP");
                    continue;
                };
                self.paths.insert(
                    robot.clone(),
                    Robot {
                        generation,
                        probe,
                        active: true,
                        downs: Vec::new(),
                        ups: Vec::new(),
                        parts: Vec::new(),
                        fallback: Fallback::new(self.now()),
                    },
                );
            }
            self.sync_routes(paths, &state, &robot);
        }
    }

    fn sync_routes(
        &mut self,
        paths: &mut dyn Paths,
        state: &AuthoritySnapshot,
        robot: &ParticipantId,
    ) {
        let Some(mut entry) = self.paths.remove(robot) else {
            return;
        };
        self.route(&mut entry, paths, state, robot);
        self.paths.insert(robot.clone(), entry);
    }

    fn route(
        &mut self,
        entry: &mut Robot,
        paths: &mut dyn Paths,
        state: &AuthoritySnapshot,
        robot: &ParticipantId,
    ) {
        if !entry.active {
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
            for (route, channel) in entry.downs.drain(..) {
                let too_large = parts
                    .iter()
                    .find(|p| p.channel == channel)
                    .and_then(|p| Some((p, chunk_too_large(state, p)?)));
                match too_large {
                    Some((part, (bound, by, chunk))) => {
                        paths.remove_route(robot, route);
                        self.warn_chunk_too_large(part, bound, &by, chunk);
                    }
                    None => kept.push((route, channel)),
                }
            }
            entry.downs = kept;
            return;
        }
        entry.drop_routes(robot, paths);
        entry.parts = channels;
        let clock = state.clock_mode;
        for part in &parts {
            if part.command.is_some() {
                match chunk_too_large(state, part) {
                    Some((bound, by, chunk)) => self.warn_chunk_too_large(part, bound, &by, chunk),
                    None => {
                        let key = self.keys.commands(robot, part.path.as_str());
                        if let Some(route) = paths.add_down(robot, part.channel, key) {
                            entry.downs.push((route, part.channel));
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
                if let Some(route) = paths.add_up(robot, &stream, key, clock) {
                    entry.ups.push((route, stream.channel));
                }
            }
        }
        let board = self.links.get(robot).and_then(|l| l.datagram);
        let counts = paths.seen(robot).map(|s| s.counts).unwrap_or_default();
        entry
            .fallback
            .routed(self.now(), counts, board, entry.routed());
        info!(
            %robot,
            port = paths.port(),
            down = entry.downs.len(),
            up = entry.ups.len(),
            "realtime parts on the datagram path (UDP)"
        );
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

    pub(super) fn check_datagram(&mut self, io: &mut dyn Io) {
        if self.config.datagram.is_none() {
            return;
        }
        let Some(paths) = io.paths() else {
            return;
        };
        let now_ns = self.now();
        let strict = self.config.datagram_strict;
        let mut changed = false;
        let mut retried = false;
        let robots: Vec<ParticipantId> = self.paths.keys().cloned().collect();
        for robot in robots {
            let healthy = self
                .links
                .get(&robot)
                .and_then(|l| l.stats.last_arrival_ns())
                .is_some_and(|at| now_ns.saturating_sub(at) < nanos(HEALTHY));
            let board = self.links.get(&robot).and_then(|l| l.datagram);
            let Some(mut entry) = self.paths.remove(&robot) else {
                continue;
            };
            let relay = paths.seen(&robot);
            let seen = Seen {
                active: entry.active,
                healthy,
                host: relay.as_ref().map(|s| s.counts).unwrap_or_default(),
                board,
                probe_age: relay.as_ref().and_then(|s| s.probe_age),
            };
            let verdict = entry.fallback.judge(&seen, strict, now_ns);
            if !seen.active {
                if let Verdict::Return(time) = verdict {
                    paths.reactivate(&robot);
                    entry.active = true;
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
                self.paths.insert(robot, entry);
                continue;
            }
            if !matches!(verdict, Verdict::FallBack(Fall { by_board: true, .. })) {
                let oversize = relay.map(|s| s.oversize).unwrap_or_default();
                changed |= self.drop_oversize(paths, &robot, &mut entry, &oversize);
            }
            match verdict {
                Verdict::FallBack(fall) => {
                    Self::move_back(paths, &mut entry, &robot, fall);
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
            self.paths.insert(robot, entry);
        }
        if retried {
            self.sync_datagram(io);
            changed = true;
        }
        if changed {
            self.publish();
        }
    }

    fn drop_oversize(
        &self,
        paths: &mut dyn Paths,
        robot: &ParticipantId,
        entry: &mut Robot,
        oversize: &[(u16, usize)],
    ) -> bool {
        let mut dropped = false;
        for &(route, bytes) in oversize {
            let Some(at) = entry.downs.iter().position(|(r, _)| *r == route) else {
                continue;
            };
            let (_, channel) = entry.downs.remove(at);
            paths.remove_route(robot, route);
            dropped = true;
            let name = self.authority.part_name(channel);
            warn!(
                part = %name,
                bytes,
                room = ROOM,
                "its chunks go back to TCP: one sealed chunk was {bytes} bytes, past the \
                 datagram path's {ROOM}; send fewer actions per chunk, or keep the part on TCP"
            );
        }
        dropped
    }

    fn move_back(paths: &mut dyn Paths, entry: &mut Robot, robot: &ParticipantId, fall: Fall) {
        paths.fall_back(robot);
        entry.active = false;
        entry.drop_routes(robot, paths);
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
            paths.port()
        );
    }

    pub(super) fn routes_of(&self, robot: &ParticipantId) -> Option<DatagramRoutes> {
        let entry = self.paths.get(robot)?;
        if !entry.active {
            return None;
        }
        let downs = entry.downs.iter().map(|&(route, channel)| DatagramRoute {
            route,
            channel,
            up: false,
        });
        let ups = entry.ups.iter().map(|&(route, channel)| DatagramRoute {
            route,
            channel,
            up: true,
        });
        Some(DatagramRoutes {
            probe: entry.probe,
            routes: downs.chain(ups).collect(),
        })
    }

    pub(super) fn data_path_time(
        &self,
        robot: &ParticipantId,
        paths: Option<&dyn Paths>,
    ) -> (DataPath, Option<DatagramStats>, Option<PathTime>) {
        let is_robot = self
            .authority
            .participant(robot)
            .is_some_and(|p| p.has_role(Role::Embodiment));
        if !is_robot {
            return (DataPath::Unknown, None, None);
        }
        let Some((entry, seen)) = self.paths.get(robot).zip(paths.and_then(|p| p.seen(robot)))
        else {
            return (DataPath::Session, None, None);
        };
        let stats = seen.stats;
        let path = if stats.active && entry.routed() {
            DataPath::Datagram
        } else {
            DataPath::Session
        };
        (path, Some(stats), Some(entry.fallback.time(self.now())))
    }

    pub(super) fn datagram_relay(
        &self,
        robot: &ParticipantId,
        paths: Option<&dyn Paths>,
    ) -> Option<RelayTiming> {
        self.paths.get(robot)?;
        Some(paths?.seen(robot)?.relay)
    }

    pub(super) fn log_data_path(&self, robot: &ParticipantId) {
        let Some(info) = self.authority.participant(robot) else {
            return;
        };
        if !info.has_role(Role::Embodiment) {
            return;
        }
        let asks = info.supports.iter().any(|f| f == LINK_DATAGRAM);
        let path = match (self.config.datagram.is_some(), asks) {
            (true, true) => "udp",
            (true, false) => "tcp (the robot does not take the datagram path)",
            (false, _) => "tcp",
        };
        info!(%robot, "realtime parts over {path}");
    }
}
