//! Heartbeats, presence and link health, and which echo publishers to declare.

use crate::wire::codec;
use crate::wire::{HostHealth, LinkHealth, ParticipantId, ParticipantReport};
use rlmesh_protocol::crypto::SignedKind;
use tracing::debug;

use crate::host::lock;
use crate::host::state::{HostState, Io, Output, Topic};
use crate::metrics::{ParticipantHealth, Report};

impl HostState {
    pub(super) fn on_heartbeat(
        &mut self,
        id: ParticipantId,
        heartbeat: crate::wire::Heartbeat,
        t2: i64,
    ) {
        let Some(link) = self.links.get_mut(&id) else {
            return;
        };
        link.stats.on_heartbeat(t2);
        link.rejected = heartbeat.rejected;
        link.clock_refused = heartbeat.clock_refused;
        link.chunk_timing = heartbeat.chunk_timing;
        link.chunks_accepted = heartbeat.chunks_accepted;
        link.datagram = heartbeat.datagram;
        link.stats.on_report(Report {
            last_seq_seen: heartbeat.last_seq_seen,
            last_chunk_accepted: heartbeat.last_chunk_accepted,
            last_chunk_applied: heartbeat.last_chunk_applied,
            queue_depth: heartbeat.queue_depth,
            health: heartbeat.health,
        });
        if let Some(sample) = heartbeat.previous
            && link.estimator.add(sample)
        {
            link.stats
                .on_round_trip(sample.rtt_ns().max(0).unsigned_abs());
        }
        self.authority.heartbeat(&id, heartbeat.epoch, t2);
    }

    pub(super) fn on_report(
        &mut self,
        id: &ParticipantId,
        generation: u32,
        report: ParticipantReport,
    ) {
        let Some(peer) = self
            .peers
            .read()
            .ok()
            .and_then(|p| p.current.get(id).cloned())
        else {
            return;
        };
        if peer.identity.generation == generation {
            *lock(&peer.report) = Some(report);
        }
    }

    pub(super) fn on_presence(&mut self, key: &str, deleted: bool) {
        let Some(id) = self.keys.participant_of(key) else {
            return;
        };
        if deleted {
            debug!(%id, "participant liveliness withdrawn: checking its heartbeats");
            self.authority.presence_hint(&id, self.now());
        }
    }

    fn health(&self, now: i64, io: &mut dyn Io) -> HostHealth {
        let peers = self.peers.read().ok();
        let paths = io.paths();
        let paths = paths.as_deref();
        let links = self
            .links
            .iter()
            .map(|(id, link)| {
                let row = link.stats.health(id, link.estimator.estimate(now), now);
                let report = peers
                    .as_ref()
                    .and_then(|p| p.current.get(id))
                    .and_then(|peer| lock(&peer.report).clone());
                let (data_path, datagram_host, _) = self.data_path_time(id, paths);
                LinkHealth {
                    participant: Some(id.clone()),
                    heartbeats: row.heartbeats,
                    rtt_ns: row.rtt_ns.unwrap_or(0),
                    jitter_ns: row.jitter_ns,
                    heartbeat_gap_max_ns: row.heartbeat_gap_max_ns,
                    last_heartbeat_age_ns: row.last_heartbeat_age_ns.unwrap_or(0),
                    offset: row.offset.map(|o| (o.offset_ns, o.error_ns)),
                    last_chunk_accepted: row.report.last_chunk_accepted,
                    last_chunk_applied: row.report.last_chunk_applied,
                    queue_depth: row.report.queue_depth,
                    health: row.report.health,
                    rejected: link.rejected.clone(),
                    clock_refused: link.clock_refused.clone(),
                    report,
                    last_seq_seen: row.report.last_seq_seen,
                    chunk_timing: link.chunk_timing.clone(),
                    chunks_accepted: link.chunks_accepted,
                    data_path,
                    datagram_board: link.datagram,
                    datagram_host,
                }
            })
            .collect();
        HostHealth {
            epoch: self.authority.epoch(),
            host_ns: now,
            links,
        }
    }

    pub(super) fn publish_health(&mut self, io: &mut dyn Io) {
        let now = self.now();
        let health = self.health(now, io);
        let signed = self.signer.sign(
            SignedKind::HostHealth,
            &self.keys.host_health(),
            &codec::encode_health(&health),
        );
        match signed {
            Ok(signed) => self.publish_on(Topic::HostHealth, signed),
            Err(err) => debug!(%err, "health publish failed"),
        }
    }

    pub(super) fn health_rows(&self, io: &mut dyn Io) -> Vec<ParticipantHealth> {
        let now = self.now();
        let paths = io.paths();
        let paths = paths.as_deref();
        self.links
            .iter()
            .map(|(id, link)| {
                let mut row = link.stats.health(id, link.estimator.estimate(now), now);
                row.parts = row
                    .report
                    .last_seq_seen
                    .iter()
                    .map(|(channel, _)| *channel)
                    .chain(link.chunk_timing.iter().map(|t| t.channel))
                    .map(|channel| (channel, self.authority.part_name(channel)))
                    .collect();
                row.chunk_timing = link.chunk_timing.clone();
                row.chunks_accepted = link.chunks_accepted;
                (row.data_path, row.datagram_host, row.path_time) = self.data_path_time(id, paths);
                row.datagram_relay = self.datagram_relay(id, paths);
                row.datagram_board = link.datagram;
                row
            })
            .collect()
    }

    pub(super) fn declare_echo(&mut self, id: &ParticipantId) -> u32 {
        let Some(peer) = self
            .peers
            .read()
            .ok()
            .and_then(|p| p.current.get(id).cloned())
        else {
            return 0;
        };
        let generation = peer.identity.generation;
        self.out.push(Output::DeclareEcho {
            participant: id.clone(),
            generation,
        });
        generation
    }
}
