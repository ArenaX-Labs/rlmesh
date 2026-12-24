use crate::prelude::*;

use core::fmt;

use bytes::Bytes;

use crate::wire::authority::ReasonCode;
use crate::wire::ids::{ChannelId, Epoch, LeaseToken};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum EdgeMode {
    /// No lease, or nothing applied under it yet.
    Idle,
    Driving,
    /// Waiting (at most `hold_max`) for a valid action.
    Hold,
    Safe,
    Estop,
}

impl EdgeMode {
    /// In stats order.
    pub const ALL: [Self; 5] = [
        Self::Idle,
        Self::Driving,
        Self::Hold,
        Self::Safe,
        Self::Estop,
    ];
}

impl fmt::Display for EdgeMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Idle => "idle",
            Self::Driving => "driving",
            Self::Hold => "hold",
            Self::Safe => "safe",
            Self::Estop => "estop",
        })
    }
}

/// What the edge dispatched on one tick, after clamping, and on whose authority.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Applied {
    pub mode: EdgeMode,
    /// Driving, or a position-type Hold. Without a value the sample has no payload.
    pub present: bool,
    /// Of the dispatched action's chunk.
    pub lease_token: LeaseToken,
    pub chunk_seq: u64,
    pub action_index: u32,
    /// The edge's own cause, or the host's `mode_reason`.
    pub reason: ReasonCode,
    /// Whether the part's own safe function has worked since its last command and since the
    /// e-stop began. `None` when the robot's loop does not say: then a second sample in ESTOP
    /// says only that the loop was told, and came back.
    pub made_safe: Option<bool>,
}

impl Applied {
    pub fn absent(mode: EdgeMode) -> Self {
        Self {
            mode,
            present: false,
            lease_token: LeaseToken(0),
            chunk_seq: 0,
            action_index: 0,
            reason: ReasonCode::Unspecified,
            made_safe: None,
        }
    }
}

/// A gap in `seq` is a loss, and a consumer judges age from `capture_ns`, so it never silently
/// freezes on an old value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sample {
    pub channel: ChannelId,
    pub epoch: Epoch,
    /// Per stream, from 1.
    pub seq: u64,
    /// Publisher clock (wall mode) or session time.
    pub capture_ns: i64,
    /// Publisher clock.
    pub publish_ns: i64,
    /// 0 in wall mode.
    pub tick: u64,
    pub payload: Bytes,
    /// Applied streams only.
    pub applied: Option<Applied>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampleMeta {
    pub seq: u64,
    pub capture_ns: i64,
    pub tick: u64,
    /// Applied streams only.
    pub applied: Option<Applied>,
}

/// Inclusive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SeqRange {
    pub first: u64,
    pub last: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SampleBatch {
    pub channel: ChannelId,
    /// Batches never span epochs.
    pub epoch: Epoch,
    /// On the sender's clock.
    pub publish_ns: i64,
    /// One per sample, in seq order.
    pub samples: Vec<SampleMeta>,
    pub payload: Bytes,
    /// Retention ran out before the requested range.
    pub truncated: bool,
    /// Known missing.
    pub gaps: Vec<SeqRange>,
    pub request_id: u64,
}

impl SampleBatch {
    /// `stride` is `None` for an unbatchable stream, whose batch holds at most one sample.
    pub fn split(&self, stride: Option<usize>) -> Result<Vec<Sample>, String> {
        let n = self.samples.len();
        let expected = match stride {
            Some(stride) => n.checked_mul(stride).ok_or("overflow")?,
            None if n <= 1 => self.payload.len(),
            None => return Err(format!("{n} samples of an unbatchable stream")),
        };
        if self.payload.len() != expected {
            return Err(format!(
                "{} payload bytes for {n} samples, expected {expected}",
                self.payload.len()
            ));
        }
        let range = |i: usize| match stride {
            Some(stride) => i * stride..(i + 1) * stride,
            None => 0..self.payload.len(),
        };
        Ok(self
            .samples
            .iter()
            .enumerate()
            .map(|(i, meta)| Sample {
                channel: self.channel,
                epoch: self.epoch,
                seq: meta.seq,
                capture_ns: meta.capture_ns,
                publish_ns: self.publish_ns,
                tick: meta.tick,
                payload: self.payload.slice(range(i)),
                applied: meta.applied,
            })
            .collect())
    }
}

/// `after_seq < seq <= until_seq`, the newest `limit` of them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HistoryQuery {
    /// Another epoch's samples are never served.
    pub epoch: Epoch,
    pub after_seq: u64,
    /// `None`: unbounded.
    pub until_seq: Option<u64>,
    /// `None`: the store's cap.
    pub limit: Option<u32>,
    /// Rises per participant generation.
    pub request_id: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_batch_splits_into_samples_at_the_stride() {
        let meta = |seq: u64| SampleMeta {
            seq,
            capture_ns: i64::try_from(seq).expect("seq") * 10,
            tick: 0,
            applied: None,
        };
        let batch = SampleBatch {
            channel: ChannelId(4),
            epoch: Epoch(2),
            publish_ns: 99,
            samples: vec![meta(3), meta(5)],
            payload: Bytes::from((0..16_u8).collect::<Vec<_>>()),
            truncated: false,
            gaps: vec![SeqRange { first: 4, last: 4 }],
            request_id: 0,
        };
        let samples = batch.split(Some(8)).expect("split");
        assert_eq!(samples[1].seq, 5);
        assert_eq!(&samples[1].payload[..], &[8, 9, 10, 11, 12, 13, 14, 15]);
        assert!(batch.split(Some(16)).is_err());
        assert!(batch.split(None).is_err(), "unbatchable streams hold one");
        let one = SampleBatch {
            samples: vec![meta(7)],
            ..batch
        };
        assert_eq!(one.split(None).expect("one").len(), 1);
    }
}
