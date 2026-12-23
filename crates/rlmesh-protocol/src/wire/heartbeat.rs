#[allow(unused_imports)]
use crate::prelude::*;

use crate::wire::authority::Mode;
use crate::wire::ids::{ChannelId, Epoch, ParticipantId};

/// `t1`/`t4` in the participant's clock, `t2`/`t3` in the host's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimingSample {
    pub seq: u64,
    pub t1_ns: i64,
    pub t2_ns: i64,
    pub t3_ns: i64,
    pub t4_ns: i64,
}

impl TimingSample {
    /// θ = ((t2 − t1) + (t3 − t4)) / 2, floored: for any non-negative one-way delays the true
    /// offset lies within δ/2 of it.
    pub fn offset_ns(&self) -> i64 {
        let sum = (i128::from(self.t2_ns) - i128::from(self.t1_ns))
            + (i128::from(self.t3_ns) - i128::from(self.t4_ns));
        i64::try_from(sum.div_euclid(2)).unwrap_or(if sum < 0 { i64::MIN } else { i64::MAX })
    }

    /// δ = (t4 − t1) − (t3 − t2).
    pub fn rtt_ns(&self) -> i64 {
        let rtt = (i128::from(self.t4_ns) - i128::from(self.t1_ns))
            - (i128::from(self.t3_ns) - i128::from(self.t2_ns));
        i64::try_from(rtt).unwrap_or(if rtt < 0 { i64::MIN } else { i64::MAX })
    }

    /// Both clocks moved forward across it.
    pub fn is_valid(&self) -> bool {
        self.t4_ns >= self.t1_ns && self.t3_ns >= self.t2_ns && self.rtt_ns() >= 0
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Health {
    /// An older peer, or not reported.
    #[default]
    Unknown,
    Ok,
    Degraded,
    /// Should not be trusted with a lease.
    Unhealthy,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Heartbeat {
    /// Must match the key.
    pub participant: ParticipantId,
    pub epoch: Epoch,
    pub mode: Mode,
    pub seq: u64,
    pub t1_ns: i64,
    /// Completed with its t4.
    pub previous: Option<TimingSample>,
    /// The newest seq received per subscribed channel.
    pub last_seq_seen: Vec<(ChannelId, u64)>,
    /// Zero when none.
    pub last_chunk_accepted: u64,
    /// Zero when none.
    pub last_chunk_applied: u64,
    pub queue_depth: u32,
    pub health: Health,
    /// Since attach, nonzero only.
    pub rejected: Vec<(crate::edge::Rejection, u64)>,
    /// One per edge whose newest clock judgement refused a chunk.
    pub clock_refused: Vec<ClockRefusal>,
    pub chunk_timing: Vec<ChunkTiming>,
    pub chunks_accepted: u64,
    /// A board on the datagram path: its end's counters.
    pub datagram: Option<DatagramStats>,
}

/// `[0, 1)` ms, then `[2^(i-1), 2^i)` ms for `i` in 1..7, and the last from 64 ms up.
pub const LATE_BUCKETS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkTiming {
    pub channel: ChannelId,
    /// Whatever became of them.
    pub received: u64,
    pub accepted: u64,
    /// Gaps in the seqs of accepted chunks under one lease token.
    pub lost: u32,
    /// Accepted chunks by lateness on arrival against their first slot.
    pub late_ms: [u32; LATE_BUCKETS],
    pub late_max_us: u32,
    /// Between two accepted chunks under one lease token.
    pub gap_max_us: u32,
}

impl Default for ChunkTiming {
    fn default() -> Self {
        Self {
            channel: ChannelId(0),
            received: 0,
            accepted: 0,
            lost: 0,
            late_ms: [0; LATE_BUCKETS],
            late_max_us: 0,
            gap_max_us: 0,
        }
    }
}

impl ChunkTiming {
    pub fn bucket(late_ns: i64) -> usize {
        let ms = late_ns.max(0).unsigned_abs() / 1_000_000;
        if ms == 0 {
            0
        } else {
            (u64::BITS - ms.leading_zeros()).min(LATE_BUCKETS as u32 - 1) as usize
        }
    }

    pub fn late(&mut self, late_ns: i64) {
        let slot = &mut self.late_ms[Self::bucket(late_ns)];
        *slot = slot.saturating_add(1);
        let us = u32::try_from(late_ns.max(0).unsigned_abs() / 1000).unwrap_or(u32::MAX);
        self.late_max_us = self.late_max_us.max(us);
    }

    pub fn gap(&mut self, gap_ns: i64) {
        let us = u32::try_from(gap_ns.max(0).unsigned_abs() / 1000).unwrap_or(u32::MAX);
        self.gap_max_us = self.gap_max_us.max(us);
    }
}

/// One end's: what it sent, and what it received by the other end's statistics sequence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DatagramStats {
    /// It carries the robot's realtime parts now.
    pub active: bool,
    pub sent: u64,
    pub received: u64,
    pub lost: u64,
    pub reordered: u64,
    pub unopened: u64,
    /// Times this end gave the path up for the session's own.
    pub fallbacks: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClockRefusal {
    pub channel: ChannelId,
    /// Whose clock mapping is over the bound.
    pub participant: ParticipantId,
    pub error_ns: u64,
    pub bound_ns: u64,
}

impl ClockRefusal {
    /// Names the worst clock; `None` when every one is within `bound_ns`.
    pub fn judge(
        channel: ChannelId,
        bound_ns: u64,
        clocks: [(&ParticipantId, u64); 2],
    ) -> Option<Self> {
        let [first, second] = clocks;
        let (participant, error_ns) = if second.1 > first.1 { second } else { first };
        (error_ns > bound_ns).then(|| Self {
            channel,
            participant: participant.clone(),
            error_ns,
            bound_ns,
        })
    }

    pub fn explain(&self, robot: &ParticipantId, path: &str) -> String {
        let whose = if self.participant == *robot {
            String::new()
        } else {
            format!("{}'s ", self.participant)
        };
        format!(
            "{robot}:{path} refuses chunks: {whose}clock error {} ms is above its {} ms bound; \
             raise max_clock_error_ms or improve the link",
            millis_text(self.error_ns),
            millis_text(self.bound_ns),
        )
    }
}

fn millis_text(ns: u64) -> String {
    let tenths = ns.saturating_add(50_000) / 100_000;
    match tenths % 10 {
        0 => format!("{}", tenths / 10),
        decimal => format!("{}.{decimal}", tenths / 10),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeartbeatEcho {
    pub seq: u64,
    pub t1_ns: i64,
    pub t2_ns: i64,
    pub t3_ns: i64,
    pub epoch: Epoch,
}

impl HeartbeatEcho {
    pub fn complete(&self, t4_ns: i64) -> TimingSample {
        TimingSample {
            seq: self.seq,
            t1_ns: self.t1_ns,
            t2_ns: self.t2_ns,
            t3_ns: self.t3_ns,
            t4_ns,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symmetric_delay_recovers_the_offset_exactly() {
        let s = TimingSample {
            seq: 1,
            t1_ns: 1_000_000 - 5_000_000_000,
            t2_ns: 1_300_000,
            t3_ns: 1_320_000,
            t4_ns: 1_620_000 - 5_000_000_000,
        };
        assert_eq!(s.offset_ns(), 5_000_000_000);
        assert_eq!(s.rtt_ns(), 600_000);
        assert!(s.is_valid());
    }

    #[test]
    fn a_sample_is_usable_only_when_both_clocks_move_forward() {
        let sample = |t1_ns, t2_ns, t3_ns, t4_ns| TimingSample {
            seq: 1,
            t1_ns,
            t2_ns,
            t3_ns,
            t4_ns,
        };
        assert!(sample(0, 100, 100, 200).is_valid(), "no hold time");
        assert!(
            !sample(0, 100, 50, 200).is_valid(),
            "host clock stepped back"
        );
        assert!(
            !sample(100, 0, 10, 50).is_valid(),
            "participant clock stepped back"
        );
    }

    #[test]
    fn a_refusal_names_the_worst_clock_and_reads_in_milliseconds() {
        let robot = ParticipantId::new("eye-1").expect("id");
        let controller = ParticipantId::new("controller").expect("id");
        let channel = ChannelId(4);
        assert_eq!(
            ClockRefusal::judge(channel, 5_000_000, [(&robot, 5_000_000), (&controller, 1)]),
            None
        );
        let refusal =
            ClockRefusal::judge(channel, 5_000_000, [(&robot, 19_500_000), (&controller, 1)])
                .expect("over");
        assert_eq!(
            refusal.explain(&robot, "eyes"),
            "eye-1:eyes refuses chunks: clock error 19.5 ms is above its 5 ms bound; \
             raise max_clock_error_ms or improve the link"
        );
        let refusal =
            ClockRefusal::judge(channel, 5_000_000, [(&robot, 1), (&controller, 7_000_000)])
                .expect("over");
        assert_eq!(refusal.participant, controller);
        assert!(
            refusal
                .explain(&robot, "eyes")
                .contains("controller's clock error 7 ms"),
        );
    }

    #[test]
    fn extreme_timestamps_saturate_instead_of_overflowing() {
        let s = TimingSample {
            seq: 1,
            t1_ns: i64::MIN,
            t2_ns: i64::MAX,
            t3_ns: i64::MAX,
            t4_ns: i64::MIN,
        };
        assert_eq!(s.offset_ns(), i64::MAX);
        let back = TimingSample {
            seq: 1,
            t1_ns: i64::MAX,
            t2_ns: i64::MIN,
            t3_ns: i64::MIN,
            t4_ns: i64::MAX,
        };
        assert_eq!(back.offset_ns(), i64::MIN);
        let long = TimingSample {
            seq: 1,
            t1_ns: i64::MIN,
            t2_ns: i64::MAX,
            t3_ns: i64::MIN,
            t4_ns: i64::MAX,
        };
        let short = TimingSample {
            seq: 1,
            t1_ns: i64::MAX,
            t2_ns: i64::MIN,
            t3_ns: i64::MAX,
            t4_ns: i64::MIN,
        };
        assert_eq!((long.rtt_ns(), short.rtt_ns()), (i64::MAX, i64::MIN));
        let echo = HeartbeatEcho {
            seq: 4,
            t1_ns: 1,
            t2_ns: 2,
            t3_ns: 3,
            epoch: Epoch(1),
        };
        assert_eq!(echo.complete(5).t4_ns, 5);
    }
}
