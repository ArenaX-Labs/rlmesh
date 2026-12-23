//! Relayed to observers, so they can show why a robot is or isn't moving.

#[allow(unused_imports)]
use crate::prelude::*;

use crate::edge::Rejection;
use crate::wire::heartbeat::{ChunkTiming, ClockRefusal, DatagramStats, Health};
use crate::wire::ids::{ChannelId, Epoch, ParticipantId};
use crate::wire::report::ParticipantReport;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LinkHealth {
    pub participant: Option<ParticipantId>,
    pub heartbeats: u64,
    /// 0: none yet.
    pub rtt_ns: u64,
    pub jitter_ns: u64,
    pub heartbeat_gap_max_ns: u64,
    pub last_heartbeat_age_ns: u64,
    /// `(offset_ns, error_ns)`.
    pub offset: Option<(i64, u64)>,
    pub last_chunk_accepted: u64,
    pub last_chunk_applied: u64,
    pub queue_depth: u32,
    pub health: Health,
    /// Since attach.
    pub rejected: Vec<(Rejection, u64)>,
    /// One per edge whose newest clock judgement refused a chunk.
    pub clock_refused: Vec<ClockRefusal>,
    pub report: Option<ParticipantReport>,
    pub last_seq_seen: Vec<(ChannelId, u64)>,
    pub chunk_timing: Vec<ChunkTiming>,
    pub chunks_accepted: u64,
    /// Unknown for all but robots.
    pub data_path: DataPath,
    /// The board's counters, from its heartbeat.
    pub datagram_board: Option<DatagramStats>,
    /// The host's counters.
    pub datagram_host: Option<DatagramStats>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DataPath {
    /// Not a robot, or not reported.
    #[default]
    Unknown,
    Session,
    Datagram,
}

impl DataPath {
    pub fn name(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Session => "tcp",
            Self::Datagram => "udp",
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HostHealth {
    pub epoch: Epoch,
    pub host_ns: i64,
    pub links: Vec<LinkHealth>,
}

impl HostHealth {
    pub fn link(&self, participant: &ParticipantId) -> Option<&LinkHealth> {
        self.links
            .iter()
            .find(|l| l.participant.as_ref() == Some(participant))
    }
}
