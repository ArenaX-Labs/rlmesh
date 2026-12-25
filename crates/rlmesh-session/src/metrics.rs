use std::collections::{BTreeMap, VecDeque};
use std::fmt;

use crate::wire::{ChannelId, ChunkTiming, DataPath, DatagramStats, Health, ParticipantId};

use crate::clock::OffsetEstimate;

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

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    pub last_seq_seen: Vec<(ChannelId, u64)>,
    pub last_chunk_accepted: u64,
    pub last_chunk_applied: u64,
    pub queue_depth: u32,
    pub health: Health,
}

impl LinkStats {
    pub fn last_arrival_ns(&self) -> Option<i64> {
        self.last_arrival_ns
    }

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

    pub fn on_report(&mut self, report: Report) {
        self.report = report;
    }

    pub fn on_round_trip(&mut self, rtt_ns: u64) {
        if let Some(last) = self.last_rtt_ns {
            let d = rtt_ns.abs_diff(last) as f64;
            self.jitter_ns += (d - self.jitter_ns) / 16.0;
        }
        self.last_rtt_ns = Some(rtt_ns);
    }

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

#[derive(Clone, Debug, PartialEq)]
pub struct ParticipantHealth {
    pub participant: ParticipantId,
    pub heartbeats: u64,
    pub rtt_ns: Option<u64>,
    pub jitter_ns: u64,
    pub heartbeat_gap_max_ns: u64,
    pub last_heartbeat_age_ns: Option<u64>,
    /// Its `rtt_ns` is the window's minimum.
    pub offset: Option<OffsetEstimate>,
    pub report: Report,
    pub parts: BTreeMap<ChannelId, String>,
    pub chunk_timing: Vec<ChunkTiming>,
    pub chunks_accepted: u64,
    pub data_path: DataPath,
    pub datagram_board: Option<DatagramStats>,
    pub datagram_host: Option<DatagramStats>,
    pub path_time: Option<PathTime>,
    pub datagram_relay: Option<RelayTiming>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RelayTiming {
    pub ms: [u64; crate::wire::LATE_BUCKETS],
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PathTime {
    pub datagram: std::time::Duration,
    pub session: std::time::Duration,
    pub fallbacks: u32,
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
