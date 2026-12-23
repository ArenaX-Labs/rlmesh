use alloc::string::String;
use alloc::vec::Vec;

use rlmesh_protocol::datagram::{self, Arrivals, Header as DatagramHeader, Kind as DatagramKind};
use rlmesh_protocol::wire::{ChannelId, DatagramRoutes, DatagramStats};

use super::{Action, Dropped, Phase, Received, Robot, SUB_COMMANDS, class_of, copied, ns};

/// How often a robot on the host's datagram path probes it once a chunk datagram arrived: the
/// host follows a new address within this.
pub const PROBE_MS: u32 = 1000;
/// How often it probes until one has.
pub const PROBE_FIRST_MS: u32 = 100;
/// The datagram lane its probes take: a newer probe replaces one not sent.
pub const PROBE_LANE: &str = "probe";

#[derive(Debug, Clone, Copy)]
pub(super) struct DownRoute {
    pub(super) route: u16,
    pub(super) part: usize,
}

#[derive(Debug)]
pub(super) struct DatagramLink {
    pub(super) port: u16,
    probe_key: String,
    pub(super) probe: u16,
    pub(super) down: Vec<DownRoute>,
    pub(super) up: Vec<(ChannelId, u16)>,
    pub(super) active: bool,
    pub(super) open: bool,
    seq: u32,
    sent: u64,
    arrivals: Arrivals,
    pub(super) next_probe: u64,
    reopen_at: u64,
    heard: bool,
}

impl DatagramLink {
    pub(super) fn offered(port: u16, probe_key: String) -> Self {
        Self {
            port,
            probe_key,
            probe: 0,
            down: Vec::new(),
            up: Vec::new(),
            active: false,
            open: false,
            seq: 0,
            sent: 0,
            arrivals: Arrivals::default(),
            next_probe: 0,
            reopen_at: 0,
            heard: false,
        }
    }

    pub(super) fn up_route(&self, channel: ChannelId) -> Option<u16> {
        self.up
            .iter()
            .find(|(c, _)| *c == channel)
            .map(|(_, r)| *r)
            .filter(|_| self.active)
    }

    pub(super) fn frame(
        &mut self,
        kind: DatagramKind,
        route: u16,
        payload: &[u8],
    ) -> Option<Vec<u8>> {
        let datagram = DatagramHeader {
            kind,
            route,
            seq: self.seq,
        }
        .frame(payload)?;
        self.seq = self.seq.wrapping_add(1);
        self.sent += 1;
        Some(datagram)
    }

    pub(super) fn stats(&self) -> DatagramStats {
        DatagramStats {
            active: self.active,
            sent: self.sent,
            received: self.arrivals.received,
            lost: self.arrivals.lost,
            reordered: self.arrivals.reordered,
            unopened: self.arrivals.unopened,
            fallbacks: 0,
        }
    }
}

/// Where a robot's realtime parts rode while it ran, over every attach: time on the host's
/// datagram path and on the session's links, and the moves between them the host made.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PathTime {
    /// Microseconds running with its parts on the datagram path.
    pub datagram_us: u64,
    /// Microseconds running with them on the session's links.
    pub session_us: u64,
    /// Times they went back to the session's links from the datagram path.
    pub fallbacks: u32,
    /// Times they came back to the datagram path in the same attach.
    pub returns: u32,
    pub(super) at: Option<u64>,
}

impl Robot {
    /// Whether it takes the host's datagram path when the host offers it (the default):
    /// `false` keeps every part on the session's links.
    pub fn use_datagram(&mut self, on: bool) {
        self.datagram_wanted = on;
    }

    /// Its end of the host's datagram path this attach: `None` when the host offered none, or
    /// it does not take it.
    pub fn datagram_stats(&self) -> Option<DatagramStats> {
        self.datagram.as_ref().map(DatagramLink::stats)
    }

    /// Times its parts went back to the session's links from the datagram path, over every
    /// attach.
    pub fn datagram_fallbacks(&self) -> u32 {
        self.path_time.fallbacks
    }

    /// Its realtime parts' time on each path, over every attach.
    pub fn path_time(&self) -> PathTime {
        self.path_time
    }

    /// A datagram from the host on the socket of [`Action::DatagramOpen`]: a chunk for one of
    /// its parts.
    pub fn datagram(&mut self, datagram: &[u8], now_us: u64) {
        let Some(link) = self.datagram.as_mut().filter(|d| d.active) else {
            return;
        };
        if !crate::heap::room() {
            link.arrivals.refused();
            return self.drop(Received::Chunk, Dropped::NoMemory);
        }
        let route = match DatagramHeader::parse(datagram) {
            Ok((header, _)) if header.kind == DatagramKind::Chunk => header,
            _ => return link.arrivals.refused(),
        };
        let Some(at) = link.down.iter().position(|d| d.route == route.route) else {
            return link.arrivals.refused();
        };
        let part = link.down[at].part;
        let Some(payload) = copied(&datagram[datagram::HEADER_LEN..]) else {
            link.arrivals.refused();
            return self.drop(Received::Chunk, Dropped::NoMemory);
        };
        let opened = self.chunk(part, payload, ns(now_us));
        let Some(link) = self.datagram.as_mut() else {
            return;
        };
        if !opened {
            return link.arrivals.refused();
        }
        link.arrivals.opened(route.seq);
        link.heard = true;
    }

    /// A datagram it asked to send failed (the socket refused it, or could not open): the
    /// socket is opened again, at most every [`PROBE_MS`].
    pub fn datagram_failed(&mut self, now_us: u64) {
        let Some(link) = self.datagram.as_mut().filter(|d| d.open) else {
            return;
        };
        if now_us < link.reopen_at {
            return;
        }
        link.reopen_at = now_us + u64::from(PROBE_MS) * 1000;
        self.out.push(Action::DatagramOpen { port: link.port });
    }

    pub(super) fn tend_datagram(&mut self, now_us: u64) {
        let on = self.datagram.as_ref().is_some_and(|d| d.active);
        let paths = &mut self.path_time;
        if let Some(at) = paths.at {
            let spent = now_us.saturating_sub(at);
            if on {
                paths.datagram_us = paths.datagram_us.saturating_add(spent);
            } else {
                paths.session_us = paths.session_us.saturating_add(spent);
            }
        }
        paths.at = Some(now_us);
        let Some(link) = self.datagram.as_mut().filter(|d| d.open) else {
            return;
        };
        if now_us < link.next_probe {
            return;
        }
        let every = if link.heard { PROBE_MS } else { PROBE_FIRST_MS };
        link.next_probe = now_us + u64::from(every) * 1000;
        let (probe, key) = (link.probe, link.probe_key.clone());
        let Some(sealed) = self.link.as_mut().and_then(|l| l.datagram_probe(&key).ok()) else {
            return;
        };
        if let Some(payload) = self
            .datagram
            .as_mut()
            .and_then(|l| l.frame(DatagramKind::Probe, probe, &sealed))
        {
            self.out.push(Action::Datagram {
                lane: String::from(PROBE_LANE),
                payload,
            });
        }
    }

    fn leave_datagram(&mut self) {
        let Some(link) = self.datagram.as_mut().filter(|d| d.active) else {
            return;
        };
        link.active = false;
        link.up.clear();
        let parts: Vec<usize> = link.down.drain(..).map(|d| d.part).collect();
        self.path_time.fallbacks = self.path_time.fallbacks.saturating_add(1);
        for part in parts {
            self.subscribe_commands(part);
        }
    }

    pub(super) fn follow_routes(&mut self) {
        let Some(link) = self.datagram.as_ref() else {
            return;
        };
        let routes = self
            .view
            .as_ref()
            .and_then(|v| v.datagram.as_ref())
            .filter(|r| !r.routes.is_empty());
        if !link.active {
            if self.phase == Phase::Running
                && let Some(routes) = routes.cloned()
            {
                self.return_to_datagram(&routes);
            }
            return;
        }
        let Some(routes) = routes else {
            return self.leave_datagram();
        };
        let Some(link) = self.datagram.as_mut() else {
            return;
        };
        link.up
            .retain(|(channel, route)| routes.up(*channel) == Some(*route));
        let mut gone = Vec::new();
        link.down.retain(|d| {
            let kept = routes.routes.iter().any(|r| !r.up && r.route == d.route);
            if !kept {
                gone.push(d.part);
            }
            kept
        });
        if link.down.is_empty() && link.up.is_empty() {
            return self.leave_datagram();
        }
        for part in gone {
            self.subscribe_commands(part);
        }
    }

    fn return_to_datagram(&mut self, routes: &DatagramRoutes) {
        let mut down = Vec::new();
        for (part, spec) in self.parts.iter().enumerate() {
            if spec.command.is_none() {
                continue;
            }
            if let Some(route) = routes.down(spec.channel) {
                down.push(DownRoute { route, part });
            }
        }
        let up: Vec<(ChannelId, u16)> = self
            .samples
            .iter()
            .chain(&self.applied_streams)
            .flatten()
            .filter_map(|s| Some((s.spec.channel, routes.up(s.spec.channel)?)))
            .collect();
        if down.is_empty() && up.is_empty() {
            return;
        }
        for d in &down {
            self.unsubscribe_commands(d.part);
        }
        let Some(link) = self.datagram.as_mut() else {
            return;
        };
        link.probe = routes.probe;
        link.down = down;
        link.up = up;
        link.active = true;
        link.next_probe = 0;
        if !link.open {
            link.open = true;
            self.out.push(Action::DatagramOpen { port: link.port });
        }
        self.path_time.returns = self.path_time.returns.saturating_add(1);
    }

    fn unsubscribe_commands(&mut self, part: usize) {
        if self.subscribed.get(part) != Some(&true) {
            return;
        }
        let Ok(sub) = u8::try_from(usize::from(SUB_COMMANDS) + part) else {
            return;
        };
        self.subscribed[part] = false;
        self.out.push(Action::Unsubscribe { sub });
    }

    fn subscribe_commands(&mut self, part: usize) {
        let (Some(spec), Some(false)) = (self.parts.get(part), self.subscribed.get(part).copied())
        else {
            return;
        };
        let Ok(sub) = u8::try_from(usize::from(SUB_COMMANDS) + part) else {
            return;
        };
        let key = self.keys.commands(&self.config.name, spec.path.as_str());
        let class = class_of(spec.priority);
        self.subscribed[part] = true;
        self.out.push(Action::Subscribe { class, sub, key });
    }
}
