//! Link and lag metrics per participant, as the host sees them,
//! plus what each participant reports in its heartbeats.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;

use crate::wire::{ChannelId, ChunkTiming, DataPath, DatagramStats, Health, ParticipantId};

use crate::clock::OffsetEstimate;

/// Heartbeat arrival gaps and round-trip jitter over a sliding window.
#[derive(Clone, Debug)]
pub struct LinkStats {
    window: usize,
    gaps_ns: VecDeque<u64>,
    last_arrival_ns: Option<i64>,
    last_rtt_ns: Option<u64>,
    jitter_ns: f64,
    heartbeats: u64,
    report: Report,
}

/// What the latest heartbeat reported.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    /// The newest sample seq received per subscribed channel.
    pub last_seq_seen: Vec<(ChannelId, u64)>,
    /// Edges: the newest accepted chunk's seq.
    pub last_chunk_accepted: u64,
    /// Edges: the newest applied chunk's seq.
    pub last_chunk_applied: u64,
    /// Edges: queued actions.
    pub queue_depth: u32,
    /// Self-reported health.
    pub health: Health,
}

impl LinkStats {
    /// When the newest heartbeat arrived (host clock).
    pub fn last_arrival_ns(&self) -> Option<i64> {
        self.last_arrival_ns
    }

    /// Stats over the last `window` heartbeat gaps.
    pub fn new(window: usize) -> Self {
        Self {
            window: window.max(1),
            gaps_ns: VecDeque::new(),
            last_arrival_ns: None,
            last_rtt_ns: None,
            jitter_ns: 0.0,
            heartbeats: 0,
            report: Report::default(),
        }
    }

    /// A heartbeat arrived at host time `arrival_ns`.
    pub fn on_heartbeat(&mut self, arrival_ns: i64) {
        if let Some(last) = self.last_arrival_ns {
            if self.gaps_ns.len() == self.window {
                self.gaps_ns.pop_front();
            }
            self.gaps_ns
                .push_back((arrival_ns - last).max(0).unsigned_abs());
        }
        self.last_arrival_ns = Some(arrival_ns);
        self.heartbeats += 1;
    }

    /// Keeps the latest heartbeat's channel and edge report.
    pub fn on_report(&mut self, report: Report) {
        self.report = report;
    }

    /// A completed exchange measured round trip `rtt_ns`.
    pub fn on_round_trip(&mut self, rtt_ns: u64) {
        if let Some(last) = self.last_rtt_ns {
            let d = rtt_ns.abs_diff(last) as f64;
            self.jitter_ns += (d - self.jitter_ns) / 16.0;
        }
        self.last_rtt_ns = Some(rtt_ns);
    }

    /// The health row at host time `now_ns`.
    pub fn health(
        &self,
        participant: &ParticipantId,
        estimate: Option<OffsetEstimate>,
        now_ns: i64,
    ) -> ParticipantHealth {
        ParticipantHealth {
            participant: participant.clone(),
            heartbeats: self.heartbeats,
            rtt_ns: self.last_rtt_ns,
            jitter_ns: self.jitter_ns.round() as u64,
            heartbeat_gap_max_ns: self.gaps_ns.iter().copied().max().unwrap_or(0),
            last_heartbeat_age_ns: self
                .last_arrival_ns
                .map(|at| (now_ns - at).max(0).unsigned_abs()),
            offset: estimate,
            report: self.report.clone(),
            parts: BTreeMap::new(),
            chunk_timing: Vec::new(),
            chunks_accepted: 0,
            data_path: DataPath::Unknown,
            datagram_board: None,
            datagram_host: None,
            path_time: None,
            datagram_relay: None,
        }
    }
}

/// One participant's link health, as the host measured it.
#[derive(Clone, Debug, PartialEq)]
pub struct ParticipantHealth {
    /// Whose link.
    pub participant: ParticipantId,
    /// Heartbeats received.
    pub heartbeats: u64,
    /// The latest round trip.
    pub rtt_ns: Option<u64>,
    /// Smoothed round-trip jitter.
    pub jitter_ns: u64,
    /// Largest gap between heartbeat arrivals in the window.
    pub heartbeat_gap_max_ns: u64,
    /// Time since the last heartbeat.
    pub last_heartbeat_age_ns: Option<u64>,
    /// The clock mapping; its `rtt_ns` is the window minimum.
    pub offset: Option<OffsetEstimate>,
    /// The latest heartbeat's report.
    pub report: Report,
    /// The report's streams and timed parts by name, `robot:path`.
    pub parts: BTreeMap<ChannelId, String>,
    /// Edges: how each commanded part's chunks arrived, and how many were
    /// accepted (its latest heartbeat).
    pub chunk_timing: Vec<ChunkTiming>,
    /// Edges: chunks accepted since attach.
    pub chunks_accepted: u64,
    /// Robots: the path their realtime parts ride.
    pub data_path: DataPath,
    /// Robots on the datagram path: the board's counters (its heartbeat)
    /// and the host's for it.
    pub datagram_board: Option<DatagramStats>,
    /// The host's counters for it.
    pub datagram_host: Option<DatagramStats>,
    /// Robots offered the datagram path: where their realtime parts rode
    /// since they attached.
    pub path_time: Option<PathTime>,
    /// Robots offered the datagram path: how long the host took to relay
    /// their chunks, from its subscriber to the socket.
    pub datagram_relay: Option<RelayTiming>,
}

/// How long the host took to relay a robot's chunks: from its subscriber
/// receiving each to the datagram written to the socket, in buckets of
/// milliseconds as an edge times chunks (`[0, 1)`, `[1, 2)`, `[2, 4)`, ...
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RelayTiming {
    /// Chunks by the time they took.
    pub ms: [u64; crate::wire::LATE_BUCKETS],
    /// The longest any took, in microseconds.
    pub max_us: u64,
}

impl RelayTiming {
    pub(crate) fn add(&mut self, took: std::time::Duration) {
        let us = u64::try_from(took.as_micros()).unwrap_or(u64::MAX);
        self.max_us = self.max_us.max(us);
        let ms = us / 1000;
        // [0, 1) is bucket 0, then one per power of two.
        let bucket = if ms == 0 { 0 } else { 1 + ms.ilog2() as usize };
        self.ms[bucket.min(self.ms.len() - 1)] += 1;
    }
}

/// Where a robot's realtime parts rode since it attached: time on the
/// host's datagram path and on the session's links, and the moves the host
/// made between them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PathTime {
    /// On the datagram path.
    pub datagram: std::time::Duration,
    /// On the session's links.
    pub session: std::time::Duration,
    /// Moves back to the session's links.
    pub fallbacks: u32,
    /// Moves onto the path again.
    pub returns: u32,
}

fn ms(ns: u64) -> f64 {
    ns as f64 / 1e6
}

impl fmt::Display for ParticipantHealth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} hb={}", self.participant, self.heartbeats)?;
        if let Some(rtt) = self.rtt_ns {
            write!(f, " rtt={:.3}ms", ms(rtt))?;
        }
        write!(
            f,
            " jitter={:.3}ms gap_max={:.1}ms",
            ms(self.jitter_ns),
            ms(self.heartbeat_gap_max_ns)
        )?;
        if let Some(age) = self.last_heartbeat_age_ns {
            write!(f, " last_hb={:.1}ms ago", ms(age))?;
        }
        if let Some(o) = self.offset {
            write!(
                f,
                " offset={:+.3}ms ±{:.3}ms (rtt_min={:.3}ms)",
                o.offset_ns as f64 / 1e6,
                ms(o.error_ns),
                ms(o.rtt_ns)
            )?;
        }
        for (channel, seq) in &self.report.last_seq_seen {
            match self.parts.get(channel) {
                Some(part) => write!(f, " {part}#{seq}")?,
                None => write!(f, " {channel}#{seq}")?,
            }
        }
        if self.report.last_chunk_accepted > 0 {
            write!(
                f,
                " chunks accepted#{} applied#{} queue={}",
                self.report.last_chunk_accepted,
                self.report.last_chunk_applied,
                self.report.queue_depth
            )?;
        }
        if self.data_path != DataPath::Unknown {
            write!(f, " path={}", self.data_path.name())?;
        }
        if let (Some(board), Some(host)) = (self.datagram_board, self.datagram_host) {
            write!(
                f,
                " udp down sent={} got={} lost={} unopened={} up sent={} got={} lost={} unopened={}",
                host.sent,
                board.received,
                board.lost,
                board.unopened,
                board.sent,
                host.received,
                host.lost,
                host.unopened
            )?;
        }
        if let Some(r) = self.datagram_relay.filter(|r| r.ms.iter().any(|n| *n > 0)) {
            write!(f, " relay ms")?;
            for (bucket, n) in ["<1", "1-2", "2-4", "4-8", "8-16", "16-32", "32-64", ">=64"]
                .iter()
                .zip(r.ms)
                .filter(|(_, n)| *n > 0)
            {
                write!(f, " {bucket}:{n}")?;
            }
            write!(f, " max={:.1}ms", r.max_us as f64 / 1e3)?;
        }
        if let Some(t) = self.path_time {
            write!(
                f,
                " on udp={:.1}s tcp={:.1}s fallbacks={} returns={}",
                t.datagram.as_secs_f64(),
                t.session.as_secs_f64(),
                t.fallbacks,
                t.returns
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaps_and_jitter_track_the_window() {
        let mut stats = LinkStats::new(3);
        for at in [0, 10, 20, 75, 85, 95, 105] {
            stats.on_heartbeat(at);
        }
        let id = ParticipantId::new("p").expect("id");
        assert_eq!(stats.health(&id, None, 105).heartbeat_gap_max_ns, 10);
        stats.on_round_trip(100);
        stats.on_round_trip(260);
        let health = stats.health(&id, None, 205);
        assert_eq!(health.jitter_ns, 10);
        assert_eq!(health.last_heartbeat_age_ns, Some(100));
        assert_eq!(health.rtt_ns, Some(260));
    }
    #[test]
    fn the_gap_window_keeps_its_newest_gaps_and_jitter_smooths_each_change() {
        let mut stats = LinkStats::new(3);
        for at in [0, 50, 60] {
            stats.on_heartbeat(at);
        }
        let id = ParticipantId::new("p").expect("id");
        assert_eq!(stats.health(&id, None, 60).heartbeat_gap_max_ns, 50);
        for rtt in [100, 260, 100] {
            stats.on_round_trip(rtt);
        }
        assert_eq!(stats.health(&id, None, 60).jitter_ns, 19);
    }

    #[test]
    fn a_relay_time_lands_in_its_power_of_two_millisecond_bucket() {
        let mut timing = RelayTiming::default();
        for us in [999, 1_000, 3_500, 4_000, 70_000, 900_000] {
            timing.add(std::time::Duration::from_micros(us));
        }
        assert_eq!(timing.ms, [1, 1, 1, 1, 0, 0, 0, 2]);
        assert_eq!(timing.max_us, 900_000);
    }
}
