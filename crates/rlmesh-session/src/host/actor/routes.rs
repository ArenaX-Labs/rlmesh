//! This session's routes on the datagram relay: what [`Paths`] asks for, made and dropped.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use rlmesh_protocol::auth::Keyring;
use tracing::warn;
use zenoh::Wait;

use crate::error::SessionError;
use crate::host::datagram::{DatagramRelay, Down, RobotPath, Up};
use crate::host::peer::Peer;
use crate::host::state::{PathSeen, Paths};
use crate::transport::{TrafficClass, Transport, stream_qos};
use crate::wire::{ChannelId, ClockMode, ParticipantId, SessionKeys, StreamSpec};

pub(in crate::host) struct Routes {
    relay: Arc<DatagramRelay>,
    transport: Transport,
    keys: SessionKeys,
    host_keys: Arc<Mutex<Keyring>>,
    robots: BTreeMap<ParticipantId, Entry>,
}

struct Entry {
    path: Arc<RobotPath>,
    downs: Vec<Arc<Down>>,
    ups: Vec<Arc<Up>>,
}

impl Routes {
    pub(in crate::host) fn new(
        relay: Arc<DatagramRelay>,
        transport: Transport,
        keys: SessionKeys,
        host_keys: Arc<Mutex<Keyring>>,
    ) -> Self {
        Self {
            relay,
            transport,
            keys,
            host_keys,
            robots: BTreeMap::new(),
        }
    }
}

impl Paths for Routes {
    fn port(&self) -> u16 {
        self.relay.port()
    }

    fn add_robot(&mut self, robot: &ParticipantId, peer: Arc<Peer>) -> Option<u16> {
        let probe_key = self.keys.datagram_probe(robot);
        let path = self
            .relay
            .add_robot(robot.clone(), peer, probe_key, self.host_keys.clone())?;
        let probe = path.probe;
        self.robots.insert(
            robot.clone(),
            Entry {
                path,
                downs: Vec::new(),
                ups: Vec::new(),
            },
        );
        Some(probe)
    }

    fn remove_robot(&mut self, robot: &ParticipantId) {
        if let Some(entry) = self.robots.remove(robot) {
            for down in &entry.downs {
                self.relay.remove_down(down);
            }
            for up in &entry.ups {
                self.relay.remove_up(up);
            }
            self.relay.remove_probe(&entry.path);
        }
    }

    fn add_down(&mut self, robot: &ParticipantId, channel: ChannelId, key: String) -> Option<u16> {
        let entry = self.robots.get_mut(robot)?;
        let realtime = self.transport.session(TrafficClass::Realtime);
        let down = self.relay.add_down(&entry.path, channel, realtime, key)?;
        let route = down.id;
        entry.downs.push(down);
        Some(route)
    }

    fn add_up(
        &mut self,
        robot: &ParticipantId,
        stream: &StreamSpec,
        key: String,
        clock: ClockMode,
    ) -> Option<u16> {
        let entry = self.robots.get_mut(robot)?;
        let qos = stream_qos(stream, clock);
        let publisher = self
            .transport
            .session(TrafficClass::Realtime)
            .declare_publisher(key.clone())
            .priority(qos.priority)
            .reliability(qos.reliability)
            .congestion_control(qos.congestion)
            .express(qos.express)
            .wait()
            .map_err(SessionError::from);
        let publisher = match publisher {
            Ok(publisher) => publisher,
            Err(err) => {
                warn!(part = %stream.qualified(), %err, "no relay publisher: its samples stay on TCP");
                return None;
            }
        };
        let up = self
            .relay
            .add_up(&entry.path, stream.channel, stream.applied, key, publisher)?;
        let route = up.id;
        entry.ups.push(up);
        Some(route)
    }

    fn remove_route(&mut self, robot: &ParticipantId, route: u16) {
        let Some(entry) = self.robots.get_mut(robot) else {
            return;
        };
        if let Some(at) = entry.downs.iter().position(|d| d.id == route) {
            let down = entry.downs.remove(at);
            self.relay.remove_down(&down);
        } else if let Some(at) = entry.ups.iter().position(|u| u.id == route) {
            let up = entry.ups.remove(at);
            self.relay.remove_up(&up);
        }
    }

    fn fall_back(&mut self, robot: &ParticipantId) {
        if let Some(entry) = self.robots.get(robot) {
            entry.path.fall_back();
        }
    }

    fn reactivate(&mut self, robot: &ParticipantId) {
        if let Some(entry) = self.robots.get(robot) {
            entry.path.reactivate();
        }
    }

    fn seen(&self, robot: &ParticipantId) -> Option<PathSeen> {
        let entry = self.robots.get(robot)?;
        Some(PathSeen {
            counts: entry.path.counts(),
            stats: entry.path.stats(),
            relay: entry.path.relay_timing(),
            probe_age: entry.path.probe_age(),
            oversize: entry
                .downs
                .iter()
                .filter_map(|d| Some((d.id, d.oversize()?)))
                .collect(),
        })
    }
}
