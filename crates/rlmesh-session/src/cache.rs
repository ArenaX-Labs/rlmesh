use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::schedule::InputStats;
use crate::spec::Binding;
use crate::spec::apply::{ApplyError, Value};
use crate::wire::{ChannelId, ContractMode, Epoch, HistoryQuery, StreamSpec};
use bytes::Bytes;
use tracing::warn;

use crate::error::SessionError;
use crate::media::decode_payload;
use crate::participant::{AuthorityView, Participant};
use crate::sample::{Received, SampleSubscriber, SubscribeOptions};

pub use rlmesh_protocol::cache::{Cached, InputCache, InputSnapshot, Skip, Snapshot};

pub const LOSS_WARNING_GAP: Duration = Duration::from_secs(5);

#[derive(Clone, Copy, Debug, Default)]
struct LossWarning {
    warned: u64,
    at: Option<i64>,
}

impl LossWarning {
    fn due(&mut self, lost: u64, now_ns: i64) -> Option<u64> {
        let gap = i64::try_from(LOSS_WARNING_GAP.as_nanos()).unwrap_or(i64::MAX);
        if lost <= self.warned || self.at.is_some_and(|at| now_ns.saturating_sub(at) < gap) {
            return None;
        }
        let since = lost - self.warned;
        self.warned = lost;
        self.at = Some(now_ns);
        Some(since)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Observation {
    pub values: Vec<(String, Value)>,
    pub meta: Snapshot,
}

impl Observation {
    pub fn value(&self, entry: &str) -> Option<&Value> {
        self.values.iter().find(|(e, _)| e == entry).map(|(_, v)| v)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ObserveError {
    #[error("start skipped: {0:?}")]
    Skipped(Skip),
    #[error("{entry}: {source}")]
    Decode {
        entry: String,
        source: SessionError,
    },
    #[error("{entry}: {source}")]
    Apply {
        entry: String,
        source: ApplyError,
    },
}

pub struct Inputs {
    binding: Binding,
    cache: Arc<Mutex<InputCache>>,
    view: AuthorityView,
    me: crate::wire::ParticipantId,
    streams: Vec<SampleSubscriber>,
    losses: Mutex<Vec<Option<LossWarning>>>,
    decoded: Mutex<Vec<Option<(Decoded, Value)>>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Decoded {
    epoch: Epoch,
    seqs: Vec<u64>,
    padded: u32,
}

impl Inputs {
    pub async fn open(participant: &Participant, binding: &Binding) -> Result<Self, SessionError> {
        let cache = Arc::new(Mutex::new(InputCache::new(binding)));
        let view = participant.authority_view();
        let mut streams = Vec::new();
        let bound: Vec<(ChannelId, usize)> = cache
            .lock()
            .map(|c| c.channels().map(|ch| (ch, c.depth(ch))).collect())
            .unwrap_or_default();
        for (channel, depth) in bound {
            let stream: StreamSpec = view
                .with(|v| v.and_then(|v| v.stream(channel)))
                .ok_or_else(|| SessionError::UnknownPart(channel.to_string()))?;
            let feed = {
                let (cache, view, owner) = (cache.clone(), view.clone(), stream.owner.clone());
                move |received: &Received| {
                    let sample = &received.sample;
                    let mapping = view.with(|v| {
                        v.and_then(|v| match v.clock_mode {
                            crate::wire::ClockMode::Wall => {
                                v.clock(&owner).map(|c| (c.offset_ns, c.error_ns))
                            }
                            _ => Some((0, 0)),
                        })
                    });
                    let cached = Cached {
                        seq: sample.seq,
                        capture_ns: mapping
                            .map(|(offset, _)| sample.capture_ns.saturating_add(offset)),
                        error_ns: mapping.map_or(0, |(_, e)| e),
                        payload: sample.payload.clone(),
                        applied: sample.applied,
                    };
                    if let Ok(mut cache) = cache.lock() {
                        cache.push(sample.channel, sample.epoch, cached);
                    }
                }
            };
            // An event is published once per episode: a late controller would wait for it forever.
            let options = SubscribeOptions {
                on_sample: Some(Arc::new(feed)),
                window: depth,
                warm_from_history: depth > 1 || stream.event,
            };
            streams.push(participant.subscribe_stream(stream, options).await?);
        }
        let losses = streams
            .iter()
            .map(|s| {
                let channel = s.spec().channel;
                binding
                    .contracts
                    .iter()
                    .any(|c| {
                        c.channel == channel
                            && matches!(c.mode, ContractMode::Every | ContractMode::History)
                    })
                    .then(LossWarning::default)
            })
            .collect();
        Ok(Self {
            decoded: Mutex::new(vec![None; binding.inputs.len()]),
            losses: Mutex::new(losses),
            binding: binding.clone(),
            cache,
            view,
            me: participant.id().clone(),
            streams,
        })
    }

    pub fn observe(&self, now_session_ns: i64) -> Result<Observation, ObserveError> {
        let meta = self
            .snapshot(now_session_ns)
            .map_err(ObserveError::Skipped)?;
        let epoch = self.view.epoch();
        let mut memo = self
            .decoded
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut values = Vec::with_capacity(meta.inputs.len());
        for (i, (row, input)) in self.binding.inputs.iter().zip(&meta.inputs).enumerate() {
            let stream = row
                .channel
                .and_then(|c| self.streams.iter().find(|s| s.spec().channel == c))
                .map(SampleSubscriber::spec);
            let encoded = stream.filter(|spec| spec.encoding != crate::wire::Encoding::Raw);
            let key = (encoded.is_some() && !input.samples.is_empty()).then(|| Decoded {
                epoch,
                seqs: input.samples.iter().map(|s| s.seq).collect(),
                padded: input.padded,
            });
            if let (Some(key), Some(Some((seen, value)))) = (&key, memo.get(i))
                && key == seen
            {
                values.push((row.entry.clone(), value.clone()));
                continue;
            }
            let decoded: Vec<Bytes> = match encoded {
                Some(spec) => input
                    .samples
                    .iter()
                    .map(|s| decode_payload(spec, &s.payload).map(Bytes::from))
                    .collect::<Result<_, _>>()
                    .map_err(|source| ObserveError::Decode {
                        entry: row.entry.clone(),
                        source,
                    })?,
                None => input.samples.iter().map(|s| s.payload.clone()).collect(),
            };
            let refs: Vec<&[u8]> = decoded.iter().map(|b| b.as_ref()).collect();
            let value = row.apply(&refs).map_err(|source| ObserveError::Apply {
                entry: row.entry.clone(),
                source,
            })?;
            if let (Some(key), Some(slot)) = (key, memo.get_mut(i)) {
                *slot = Some((key, value.clone()));
            }
            values.push((row.entry.clone(), value));
        }
        drop(memo);
        Ok(Observation { values, meta })
    }

    pub fn stats(&self) -> Vec<InputStats> {
        self.binding
            .inputs
            .iter()
            .filter_map(|row| {
                let stream = self
                    .streams
                    .iter()
                    .find(|s| Some(s.spec().channel) == row.channel)?;
                let stats = stream.stats();
                Some(InputStats {
                    entry: row.entry.clone(),
                    part: stream.spec().qualified(),
                    received: stats.received,
                    lost: stats.lost,
                })
            })
            .collect()
    }

    fn warn_losses(&self, now_session_ns: i64) {
        let Ok(mut losses) = self.losses.lock() else {
            return;
        };
        for (stream, loss) in self.streams.iter().zip(losses.iter_mut()) {
            let Some(loss) = loss else {
                continue;
            };
            if let Some(lost) = loss.due(stream.stats().lost, now_session_ns) {
                let part = stream.spec().qualified();
                warn!(
                    controller = %self.me,
                    %part,
                    lost,
                    "{part}: {lost} samples never arrived (seq gaps); \
                     a congested link drops best-effort samples"
                );
            }
        }
    }

    pub fn snapshot(&self, now_session_ns: i64) -> Result<Snapshot, Skip> {
        self.warn_losses(now_session_ns);
        let self_error = self
            .view
            .with(|v| v.and_then(|v| v.clock(&self.me)).map_or(0, |c| c.error_ns));
        let epoch = self.view.epoch();
        match self.cache.lock() {
            Ok(mut cache) => {
                cache.advance(epoch);
                cache.snapshot(now_session_ns, self_error)
            }
            Err(_) => Err(Skip::default()),
        }
    }

    pub async fn recover(&self, participant: &Participant) -> Result<usize, SessionError> {
        let gaps: Vec<(StreamSpec, Epoch, u64, u64)> = {
            let Ok(cache) = self.cache.lock() else {
                return Ok(0);
            };
            self.streams
                .iter()
                .filter_map(|s| {
                    cache
                        .gap(s.spec().channel)
                        .map(|(epoch, after, until)| (s.spec().clone(), epoch, after, until))
                })
                .collect()
        };
        let mut filled = 0;
        for (stream, epoch, after_seq, until_seq) in gaps {
            let pages = participant
                .query_history(
                    &stream,
                    HistoryQuery {
                        epoch,
                        after_seq,
                        until_seq: Some(until_seq),
                        limit: None,
                        request_id: 0,
                    },
                )
                .await?;
            let mapping = self.view.with(|v| {
                v.and_then(|v| v.clock(&stream.owner))
                    .map(|c| (c.offset_ns, c.error_ns))
            });
            let stride = stream.layout.stride().filter(|_| stream.batchable());
            let Ok(mut cache) = self.cache.lock() else {
                break;
            };
            for page in pages.iter().filter(|p| p.epoch == epoch) {
                let Ok(samples) = page.split(stride) else {
                    continue;
                };
                for sample in samples {
                    filled += 1;
                    cache.push(
                        stream.channel,
                        sample.epoch,
                        Cached {
                            seq: sample.seq,
                            capture_ns: mapping
                                .map(|(offset, _)| sample.capture_ns.saturating_add(offset)),
                            error_ns: mapping.map_or(0, |(_, e)| e),
                            payload: sample.payload,
                            applied: sample.applied,
                        },
                    );
                }
            }
        }
        Ok(filled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: i64 = 1_000_000_000;

    #[test]
    fn losses_are_warned_of_at_most_once_per_gap_with_what_was_lost_since() {
        let mut loss = LossWarning::default();
        assert_eq!(loss.due(0, 0), None, "nothing lost");
        assert_eq!(loss.due(3, S), Some(3), "the first loss at once");
        assert_eq!(loss.due(5, 2 * S), None, "within the gap");
        assert_eq!(loss.due(9, 5 * S), None, "still within it");
        assert_eq!(loss.due(9, 6 * S), Some(6), "what was lost since, once due");
        assert_eq!(loss.due(9, 20 * S), None, "nothing new");
        assert_eq!(
            loss.due(10, 20 * S),
            Some(1),
            "a new loss after a quiet spell"
        );
    }
}
