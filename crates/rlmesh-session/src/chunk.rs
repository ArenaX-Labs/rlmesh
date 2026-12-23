use std::sync::{Arc, Mutex};

use crate::wire::codec;
use crate::wire::part::MAX_CHUNK_ACTIONS;
use crate::wire::{
    ActionChunk, ClockMode, Epoch, Fingerprint, InputRange, Lease, LeaseToken, PartSpec,
    ParticipantId,
};
use bytes::Bytes;
use zenoh::Wait;

use crate::clock::Clock;
use crate::error::SessionError;
use crate::participant::Sealer;
use crate::transport::{TrafficClass, Transport, declare_publisher, stream_qos};

/// Times are session time.
#[derive(Clone, Debug, Default)]
pub struct ChunkDraft {
    pub based_on: Vec<InputRange>,
    pub t0_ns: i64,
    /// Zero takes the action grid of the lease's binding, else the part's control period.
    pub dt_ns: u64,
    pub replace_from_ns: i64,
    pub valid_until_ns: i64,
    pub actions: Bytes,
    pub tick: u64,
}

pub struct ChunkPublisher {
    publisher: zenoh::pubsub::Publisher<'static>,
    key: String,
    sealer: Sealer,
    spec: PartSpec,
    stride: usize,
    source: ParticipantId,
    token: LeaseToken,
    binding: Fingerprint,
    epoch: Epoch,
    // Held across a chunk's seq, seal and send, so chunks leave in order.
    seq: Mutex<u64>,
    clock: Arc<dyn Clock>,
}

impl ChunkPublisher {
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn declare(
        transport: &Transport,
        key: String,
        spec: PartSpec,
        source: ParticipantId,
        lease: &Lease,
        epoch: Epoch,
        clock_mode: ClockMode,
        clock: Arc<dyn Clock>,
        sealer: Sealer,
    ) -> Result<Self, SessionError> {
        let wrong = |reason: String| SessionError::WrongChannel {
            part: spec.qualified(),
            reason,
        };
        let stride = spec
            .command
            .as_ref()
            .ok_or_else(|| wrong("not a commandable part".into()))?
            .layout()
            .map_err(wrong)?
            .stride()
            .ok_or_else(|| wrong("a text command".into()))?;
        let stream = spec.stream().map_err(wrong)?;
        let publisher = declare_publisher(
            transport,
            TrafficClass::of(spec.priority),
            key.clone(),
            stream_qos(&stream, clock_mode),
        )
        .await?;
        Ok(Self {
            publisher,
            key,
            sealer,
            spec,
            stride,
            source,
            token: lease.token,
            binding: lease.binding,
            epoch,
            seq: Mutex::new(0),
            clock,
        })
    }

    pub fn token(&self) -> LeaseToken {
        self.token
    }

    pub fn spec(&self) -> &PartSpec {
        &self.spec
    }

    pub fn stride(&self) -> usize {
        self.stride
    }

    pub fn send(&self, draft: ChunkDraft) -> Result<u64, SessionError> {
        let invalid = |reason: String| SessionError::InvalidValue {
            part: self.spec.qualified(),
            reason,
        };
        let len = draft.actions.len();
        if len == 0 || !len.is_multiple_of(self.stride) {
            return Err(invalid(format!(
                "{len} action bytes is not a whole number of {}-byte actions",
                self.stride
            )));
        }
        let count = len / self.stride;
        if count > MAX_CHUNK_ACTIONS {
            return Err(invalid(format!(
                "{count} actions (at most {MAX_CHUNK_ACTIONS})"
            )));
        }
        let mut last = self
            .seq
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let seq = *last + 1;
        let chunk = ActionChunk {
            channel: self.spec.channel,
            epoch: self.epoch,
            lease_token: self.token,
            seq,
            source: self.source.clone(),
            binding: self.binding,
            based_on: draft.based_on,
            t0_ns: draft.t0_ns,
            dt_ns: draft.dt_ns,
            replace_from_ns: draft.replace_from_ns,
            valid_until_ns: draft.valid_until_ns,
            count: u32::try_from(count).unwrap_or(u32::MAX),
            actions: draft.actions,
            publish_ns: self.clock.now_ns(),
            tick: draft.tick,
        };
        codec::encode_chunk(&chunk).map_err(|err| invalid(err.to_string()))?;
        let sealed = self
            .sealer
            .seal_chunk(&self.key, &self.spec.owner, &chunk)?;
        self.publisher.put(sealed).wait()?;
        *last = seq;
        Ok(seq)
    }
}
