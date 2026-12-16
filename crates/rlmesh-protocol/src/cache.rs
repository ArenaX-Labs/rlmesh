//! The controller's input cache and history windows, sans-IO.
//!
//! [`InputCache`] keeps one slot per bound stream plus a ring as deep as the deepest window on
//! it, fed sample by sample and snapshotted at each controller start. Every time is passed in
//! (`now_ns`, session time). The freshness, window and epoch rules are documented on
//! `rlmesh_session::cache`.

#[allow(unused_imports)]
use crate::prelude::*;

use alloc::collections::{BTreeMap, VecDeque};
use core::time::Duration;

use crate::spec::Binding;
use crate::wire::{Applied, ChannelId, Epoch, InputRange};
use bytes::Bytes;

/// One sample as the cache keeps it.
#[derive(Clone, Debug, PartialEq)]
pub struct Cached {
    /// Its seq.
    pub seq: u64,
    /// Its capture time in session time; `None` without a clock mapping
    /// for its publisher (never fresh).
    pub capture_ns: Option<i64>,
    /// The publisher's mapping error ε_pub.
    pub error_ns: u64,
    /// The packed value (empty for an applied tick that dispatched
    /// nothing).
    pub payload: Bytes,
    /// Applied metadata, on an applied stream.
    pub applied: Option<Applied>,
}

impl Cached {
    fn has_value(&self) -> bool {
        self.applied.is_none_or(|a| a.present)
    }
}

#[derive(Clone, Debug, PartialEq)]
struct EntryRule {
    entry: String,
    channel: Option<ChannelId>,
    history: usize,
    max_age: Option<Duration>,
    hold: bool,
    warmup: bool,
    event: bool,
}

#[derive(Debug, Default)]
struct Ring {
    epoch: Epoch,
    depth: usize,
    /// An event stream: its last value survives a new epoch.
    event: bool,
    /// In seq order.
    samples: VecDeque<Cached>,
    /// The newest sample carrying a value (an applied stream's last
    /// dispatched value outlives the ring).
    held: Option<(u64, Bytes)>,
}

impl Ring {
    fn push(&mut self, epoch: Epoch, sample: Cached) {
        if epoch < self.epoch {
            return;
        }
        if epoch > self.epoch {
            self.epoch = epoch;
            if !self.event {
                self.samples.clear();
                self.held = None;
            }
        }
        if sample.has_value() && self.held.as_ref().is_none_or(|(seq, _)| sample.seq > *seq) {
            self.held = Some((sample.seq, sample.payload.clone()));
        }
        match self.samples.binary_search_by_key(&sample.seq, |s| s.seq) {
            Ok(_) => {}
            Err(i) if i == 0 && self.samples.len() >= self.depth => {}
            Err(i) => {
                self.samples.insert(i, sample);
                while self.samples.len() > self.depth {
                    self.samples.pop_front();
                }
            }
        }
    }
}

/// One input in a snapshot.
#[derive(Clone, Debug, PartialEq)]
pub struct InputSnapshot {
    /// The entry.
    pub entry: String,
    /// Its samples, oldest first: one, or the window (empty when blank).
    pub samples: Vec<Cached>,
    /// The newest sample's conservative age (`None`: blank, or unmapped).
    pub age_ns: Option<i64>,
    /// Older than its bound, unmapped or from the future (delivered only
    /// under `allow: hold`).
    pub stale: bool,
    /// Stamped in the future beyond the error bounds.
    pub future: bool,
    /// Window slots filled by repeating the first sample (`allow: warmup`).
    pub padded: u32,
    /// Bound to a constant (an absent optional part).
    pub blank: bool,
}

/// What one controller start sees (`obs` and `obs.meta`).
#[derive(Clone, Debug, PartialEq)]
pub struct Snapshot {
    /// Every input, in controller order.
    pub inputs: Vec<InputSnapshot>,
    /// The newest capture minus the oldest, over the inputs' newest samples.
    pub skew_ns: i64,
    /// Per stream, the seq range used: a chunk's `based_on`.
    pub based_on: Vec<InputRange>,
}

impl Snapshot {
    /// The input of `entry`.
    pub fn input(&self, entry: &str) -> Option<&InputSnapshot> {
        self.inputs.iter().find(|i| i.entry == entry)
    }
}

/// Why a start is skipped, by entry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Skip {
    /// Never received in this epoch, or a window not yet full
    /// (`waiting_for`).
    pub waiting: Vec<String>,
    /// Stale without `allow: hold` (`stale_input`).
    pub stale: Vec<String>,
    /// A seq gap inside the window (`window_gap`).
    pub gaps: Vec<String>,
}

impl Skip {
    /// The reason the start counts under, most specific first.
    pub fn reason(&self) -> crate::schedule::SkipReason {
        use crate::schedule::SkipReason;
        if !self.gaps.is_empty() {
            SkipReason::WindowGap
        } else if !self.stale.is_empty() {
            SkipReason::StaleInput
        } else {
            SkipReason::Waiting
        }
    }

    fn is_empty(&self) -> bool {
        self.waiting.is_empty() && self.stale.is_empty() && self.gaps.is_empty()
    }
}

/// The sans-IO cache of one binding's inputs.
#[derive(Debug)]
pub struct InputCache {
    rules: Vec<EntryRule>,
    rings: BTreeMap<ChannelId, Ring>,
}

impl InputCache {
    /// The cache for `binding`'s inputs.
    pub fn new(binding: &Binding) -> Self {
        let rules: Vec<EntryRule> = binding
            .inputs
            .iter()
            .map(|r| EntryRule {
                entry: r.entry.clone(),
                channel: r.channel,
                history: r.history.max(1) as usize,
                max_age: r.max_age,
                hold: r.hold,
                warmup: r.warmup,
                event: r.part.as_ref().is_some_and(|p| p.event),
            })
            .collect();
        let mut rings: BTreeMap<ChannelId, Ring> = BTreeMap::new();
        for rule in &rules {
            if let Some(channel) = rule.channel {
                let ring = rings.entry(channel).or_default();
                ring.depth = ring.depth.max(rule.history);
                ring.event |= rule.event;
            }
        }
        Self { rules, rings }
    }

    /// The bound streams.
    pub fn channels(&self) -> impl Iterator<Item = ChannelId> + '_ {
        self.rings.keys().copied()
    }

    /// The deepest window on `channel` (its ring depth).
    pub fn depth(&self, channel: ChannelId) -> usize {
        self.rings.get(&channel).map_or(0, |r| r.depth)
    }

    /// The session moved to `epoch`: state streams start empty, event
    /// streams keep their last value; older samples are dropped from now on.
    pub fn advance(&mut self, epoch: Epoch) {
        for ring in self.rings.values_mut() {
            if ring.epoch < epoch {
                ring.epoch = epoch;
                if !ring.event {
                    ring.samples.clear();
                    ring.held = None;
                }
            }
        }
    }

    /// Takes one sample of `channel` from `epoch`.
    pub fn push(&mut self, channel: ChannelId, epoch: Epoch, sample: Cached) {
        if let Some(ring) = self.rings.get_mut(&channel) {
            ring.push(epoch, sample);
        }
    }

    /// The seqs a window on `channel` misses: `(after, until)` of the first
    /// gap among the newest `depth` samples, for a history query.
    pub fn gap(&self, channel: ChannelId) -> Option<(Epoch, u64, u64)> {
        let ring = self.rings.get(&channel)?;
        let tail: Vec<&Cached> = ring.samples.iter().rev().take(ring.depth).collect();
        tail.windows(2)
            .find(|w| w[0].seq != w[1].seq + 1)
            .map(|w| (ring.epoch, w[1].seq, w[0].seq - 1))
    }

    /// The snapshot at a controller start at session time `now_ns`, with this
    /// controller's mapping error `self_error_ns`: every input, or why the start is
    /// skipped.
    pub fn snapshot(&self, now_ns: i64, self_error_ns: u64) -> Result<Snapshot, Skip> {
        let mut skip = Skip::default();
        let mut inputs = Vec::with_capacity(self.rules.len());
        let mut used: BTreeMap<ChannelId, (u64, u64)> = BTreeMap::new();
        for rule in &self.rules {
            let Some(channel) = rule.channel else {
                inputs.push(InputSnapshot {
                    entry: rule.entry.clone(),
                    samples: Vec::new(),
                    age_ns: None,
                    stale: false,
                    future: false,
                    padded: 0,
                    blank: true,
                });
                continue;
            };
            let Some(ring) = self.rings.get(&channel) else {
                continue;
            };
            let Some(newest) = ring.samples.back() else {
                skip.waiting.push(rule.entry.clone());
                continue;
            };
            let slack =
                i64::try_from(newest.error_ns.saturating_add(self_error_ns)).unwrap_or(i64::MAX);
            let (age_ns, future) = match newest.capture_ns {
                Some(capture) => (
                    Some(now_ns.saturating_sub(capture).saturating_add(slack)),
                    capture > now_ns.saturating_add(slack),
                ),
                None => (None, false),
            };
            let stale = future
                || match (rule.max_age, age_ns) {
                    (None, _) => false,
                    (Some(_), None) => true,
                    (Some(bound), Some(age)) => {
                        u128::try_from(age).is_ok_and(|age| age > bound.as_nanos())
                    }
                };
            if stale && !rule.hold {
                skip.stale.push(rule.entry.clone());
                continue;
            }
            let want = rule.history;
            let mut window: Vec<Cached> = ring
                .samples
                .iter()
                .rev()
                .take(want)
                .rev()
                .cloned()
                .collect();
            if window.windows(2).any(|w| w[1].seq != w[0].seq + 1) {
                skip.gaps.push(rule.entry.clone());
                continue;
            }
            let older = ring.samples.len() - window.len();
            let first = window.first().map_or(0, |s| s.seq);
            let mut carried = ring
                .samples
                .iter()
                .take(older)
                .rev()
                .find(|s| s.has_value())
                .map(|s| s.payload.clone())
                .or_else(|| {
                    ring.held
                        .as_ref()
                        .filter(|(seq, _)| *seq < first)
                        .map(|(_, value)| value.clone())
                });
            for sample in &mut window {
                if sample.has_value() {
                    carried = Some(sample.payload.clone());
                } else if let Some(value) = &carried {
                    sample.payload = value.clone();
                }
            }
            if window
                .iter()
                .any(|s| !s.has_value() && s.payload.is_empty())
            {
                skip.waiting.push(rule.entry.clone());
                continue;
            }
            let mut padded = 0;
            if window.len() < want {
                if !rule.warmup {
                    skip.waiting.push(rule.entry.clone());
                    continue;
                }
                padded = (want - window.len()) as u32;
                let first = window[0].clone();
                window.splice(0..0, core::iter::repeat_n(first, padded as usize));
            }
            let (first, last) = (window[padded as usize].seq, newest.seq);
            used.entry(channel)
                .and_modify(|r| *r = (r.0.min(first), r.1.max(last)))
                .or_insert((first, last));
            inputs.push(InputSnapshot {
                entry: rule.entry.clone(),
                samples: window,
                age_ns,
                stale,
                future,
                padded,
                blank: false,
            });
        }
        if !skip.is_empty() {
            return Err(skip);
        }
        let captures: Vec<i64> = inputs
            .iter()
            .filter_map(|i| i.samples.last().and_then(|s| s.capture_ns))
            .collect();
        let skew_ns = match (captures.iter().max(), captures.iter().min()) {
            (Some(max), Some(min)) => max - min,
            _ => 0,
        };
        Ok(Snapshot {
            inputs,
            skew_ns,
            based_on: used
                .into_iter()
                .map(|(channel, (seq_first, seq_last))| InputRange {
                    channel,
                    seq_first,
                    seq_last,
                })
                .collect(),
        })
    }
}

#[cfg(test)]
mod tests;
