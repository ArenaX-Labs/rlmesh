#[allow(unused_imports)]
use crate::prelude::*;

use bytes::Bytes;

use crate::wire::ids::{ChannelId, Epoch, Fingerprint, LeaseToken, ParticipantId};

/// A window, or one sample when `seq_first == seq_last`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct InputRange {
    pub channel: ChannelId,
    pub seq_first: u64,
    pub seq_last: u64,
}

impl InputRange {
    pub fn one(channel: ChannelId, seq: u64) -> Self {
        Self {
            channel,
            seq_first: seq,
            seq_last: seq,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActionChunk {
    pub channel: ChannelId,
    pub epoch: Epoch,
    /// Fences preempted or rebound controllers.
    pub lease_token: LeaseToken,
    /// Per lease token, increasing.
    pub seq: u64,
    /// The edge refuses a source that does not hold the lease.
    pub source: ParticipantId,
    /// The lease's; the edge refuses any other.
    pub binding: Fingerprint,
    pub based_on: Vec<InputRange>,
    /// Session time of the first action's slot.
    pub t0_ns: i64,
    /// Zero takes the action grid of the lease's binding, else the part's control period.
    pub dt_ns: u64,
    /// Keep committed actions before this; replace from here.
    pub replace_from_ns: i64,
    /// The whole chunk is void at and after this.
    pub valid_until_ns: i64,
    pub count: u32,
    /// At the command stride.
    pub actions: Bytes,
    /// On the sender's clock.
    pub publish_ns: i64,
    /// 0 in wall mode.
    pub tick: u64,
}

impl ActionChunk {
    pub fn action(&self, i: usize, stride: usize) -> Option<Bytes> {
        let start = i.checked_mul(stride)?;
        let end = start.checked_add(stride)?;
        (end <= self.actions.len()).then(|| self.actions.slice(start..end))
    }
}
