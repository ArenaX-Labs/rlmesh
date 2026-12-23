//! Counters are cumulative since attach, so a lost report loses nothing. Nothing in the session
//! acts on a report.

#[allow(unused_imports)]
use crate::prelude::*;

use crate::wire::ids::{ChannelId, Epoch, ParticipantId};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParticipantReport {
    /// Must match the key.
    pub participant: ParticipantId,
    pub epoch: Epoch,
    /// On the sender's clock.
    pub sent_ns: i64,
    pub streams: Vec<PublisherCounters>,
    pub run: Option<RunCounters>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PublisherCounters {
    pub channel: ChannelId,
    /// The stream's last seq.
    pub published: u64,
    /// By the publication plan or the `send` ceiling.
    pub coalesced: u64,
}

impl PublisherCounters {
    pub fn produced(&self) -> u64 {
        self.published.saturating_add(self.coalesced)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RunCounters {
    pub starts: u64,
    pub completions: u64,
    pub busy_skips: u64,
    pub waiting_for: u64,
    pub stale_input: u64,
    pub window_gap: u64,
    pub decode: u64,
    pub no_lease: u64,
    pub chunks_sent: u64,
    /// Of the inference in flight; 0 when none is.
    pub pending_ns: u64,
    /// 0: none yet.
    pub latency_p50_ns: u64,
    /// 0: none yet.
    pub latency_p99_ns: u64,
    pub drifting: bool,
}
