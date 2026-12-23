//! Every time is on the edge's own clock, so the queue works with the host unreachable.

#[allow(unused_imports)]
use crate::prelude::*;

use alloc::collections::VecDeque;
use alloc::sync::Arc;

use crate::wire::{Epoch, InputRange, LeaseToken, ParticipantId};
use bytes::Bytes;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Delivery {
    #[default]
    EveryTick,
    /// Only the first tick of a slot delivers it: a step is never repeated.
    Once,
}

#[derive(Debug, PartialEq, Eq)]
pub struct ChunkMeta {
    pub source: ParticipantId,
    pub epoch: Epoch,
    pub lease_token: LeaseToken,
    pub seq: u64,
    pub based_on: Vec<InputRange>,
    pub receive_ns: i64,
    /// On the edge's clock, within `max_action_age`, less the error of both clocks.
    pub valid_until_ns: i64,
}

#[derive(Clone, Debug)]
pub struct QueuedAction {
    pub chunk: Arc<ChunkMeta>,
    pub index: u32,
    pub slot_ns: i64,
    pub dt_ns: i64,
    pub value: Bytes,
    delivered: bool,
}

impl QueuedAction {
    pub fn end_ns(&self) -> i64 {
        self.slot_ns.saturating_add(self.dt_ns)
    }

    pub fn delivered(&self) -> bool {
        self.delivered
    }

    fn overlaps(&self, start: i64, end: i64) -> bool {
        self.slot_ns < end && start < self.end_ns()
    }
}

#[derive(Debug)]
pub struct Splice {
    pub chunk: Arc<ChunkMeta>,
    pub t0_ns: i64,
    pub dt_ns: i64,
    pub replace_from_ns: i64,
    pub actions: Vec<Bytes>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpliceOutcome {
    pub queued: u64,
    pub dropped_past: u64,
    pub dropped_void: u64,
    pub replaced: u64,
    pub kept_committed: u64,
    pub fenced: u64,
    /// Dropped for want of memory: the queue is as the fence left it.
    pub no_memory: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QueueStats {
    pub queued: u64,
    pub dropped_past: u64,
    /// At or past `valid_until` on arrival.
    pub dropped_void: u64,
    pub replaced: u64,
    /// Not queued: a committed action covered their slot.
    pub kept_committed: u64,
    pub fenced: u64,
    /// Their slot ended before any tick delivered them.
    pub skipped: u64,
    /// Reached `valid_until` while queued.
    pub expired: u64,
    /// Dropped by a fallback, or because the group switched to another member.
    pub purged: u64,
}

impl QueueStats {
    fn add(&mut self, o: SpliceOutcome) {
        self.queued += o.queued;
        self.dropped_past += o.dropped_past;
        self.dropped_void += o.dropped_void;
        self.replaced += o.replaced;
        self.kept_committed += o.kept_committed;
    }
}

#[derive(Clone, Debug)]
pub struct Due {
    pub action: QueuedAction,
    pub first: bool,
}

#[derive(Debug, Default)]
pub struct ActionQueue {
    items: VecDeque<QueuedAction>,
    delivery: Delivery,
    stats: QueueStats,
    /// Where the last delivered slot of a delta ended: the next chunk's grid.
    grid_ns: Option<i64>,
}

impl ActionQueue {
    pub fn new(delivery: Delivery) -> Self {
        Self {
            items: VecDeque::new(),
            delivery,
            stats: QueueStats::default(),
            grid_ns: None,
        }
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn stats(&self) -> QueueStats {
        self.stats
    }

    pub fn fence(&mut self, epoch: Epoch, token: LeaseToken) -> u64 {
        let before = self.items.len();
        self.items
            .retain(|a| a.chunk.epoch == epoch && a.chunk.lease_token == token);
        let fenced = (before - self.items.len()) as u64;
        self.stats.fenced += fenced;
        fenced
    }

    pub fn clear(&mut self) -> u64 {
        let cleared = self.items.len() as u64;
        self.items.clear();
        self.stats.purged += cleared;
        cleared
    }

    /// A chunk with nothing left to play leaves what is queued: never a gap.
    pub fn splice(&mut self, splice: Splice, now_ns: i64) -> SpliceOutcome {
        let mut outcome = SpliceOutcome {
            fenced: self.fence(splice.chunk.epoch, splice.chunk.lease_token),
            ..SpliceOutcome::default()
        };
        let dt = splice.dt_ns.max(1);
        let onto_grid = self.onto_grid(splice.t0_ns, dt);
        let t0_ns = splice.t0_ns.saturating_add(onto_grid);
        let n = splice.actions.len();
        let mut candidates = Vec::new();
        let mut fresh = Vec::new();
        if candidates.try_reserve_exact(n).is_err()
            || fresh.try_reserve_exact(n).is_err()
            || self.items.try_reserve(n).is_err()
        {
            outcome.no_memory = n as u64;
            self.stats.add(outcome);
            return outcome;
        }
        for (i, value) in splice.actions.into_iter().enumerate() {
            let i = i64::try_from(i).unwrap_or(i64::MAX);
            let slot_ns = t0_ns.saturating_add(i.saturating_mul(dt));
            // A late action is dropped, never shifted forward.
            if slot_ns.saturating_add(dt) <= now_ns {
                outcome.dropped_past += 1;
            } else if slot_ns >= splice.chunk.valid_until_ns {
                outcome.dropped_void += 1;
            } else {
                candidates.push((i, slot_ns, value));
            }
        }
        let Some(first_ns) = candidates.first().map(|(_, slot, _)| *slot) else {
            self.stats.add(outcome);
            return outcome;
        };
        let replace_from_ns = splice
            .replace_from_ns
            .saturating_add(onto_grid)
            .max(first_ns);
        let once = self.delivery == Delivery::Once;
        let before = self.items.len();
        self.items
            .retain(|a| a.slot_ns < replace_from_ns || (once && a.delivered));
        outcome.replaced = (before - self.items.len()) as u64;

        for (i, slot_ns, value) in candidates {
            let end_ns = slot_ns.saturating_add(dt);
            if self.items.iter().any(|a| {
                a.overlaps(slot_ns, end_ns) && (slot_ns < replace_from_ns || (once && a.delivered))
            }) {
                outcome.kept_committed += 1;
            } else {
                fresh.push(QueuedAction {
                    chunk: splice.chunk.clone(),
                    index: u32::try_from(i).unwrap_or(u32::MAX),
                    slot_ns,
                    dt_ns: dt,
                    value,
                    delivered: false,
                });
            }
        }
        outcome.queued = fresh.len() as u64;
        self.items.extend(fresh);
        // Stable: a committed action stays ahead of a replacement that starts in the same slot.
        self.items.make_contiguous().sort_by_key(|a| a.slot_ns);
        self.stats.add(outcome);
        outcome
    }

    /// Half a slot at most: a chunk that starts a hair before the last delivered slot ends would
    /// lose its first step to it.
    fn onto_grid(&self, t0_ns: i64, dt_ns: i64) -> i64 {
        let queued = || self.items.front().map(|a| a.slot_ns);
        let grid = self.grid_ns.or_else(queued);
        let Some(grid) = grid.filter(|_| self.delivery == Delivery::Once) else {
            return 0;
        };
        let past = t0_ns.saturating_sub(grid).rem_euclid(dt_ns);
        if past < dt_ns - past {
            -past
        } else {
            dt_ns - past
        }
    }

    pub fn due(&mut self, now_ns: i64) -> Option<Due> {
        let bridge = self.delivery == Delivery::EveryTick;
        loop {
            let front = self.items.front()?;
            let next = self.items.get(1);
            // The earlier action bridges a gap of less than a slot between two chunks.
            let bridged = bridge
                && next.is_some_and(|next| {
                    now_ns < next.slot_ns
                        && next.slot_ns.saturating_sub(front.end_ns()) < front.dt_ns
                });
            let ended = front.end_ns() <= now_ns && !bridged;
            let void = now_ns >= front.chunk.valid_until_ns;
            let superseded = next.is_some_and(|next| next.slot_ns <= now_ns);
            if !(ended || void || superseded) {
                break;
            }
            if let Some(dropped) = self.items.pop_front() {
                if void && dropped.end_ns() > now_ns {
                    self.stats.expired += 1;
                } else if !dropped.delivered {
                    self.stats.skipped += 1;
                }
            }
        }
        let front = self.items.front_mut()?;
        if front.slot_ns > now_ns {
            return None;
        }
        let first = !front.delivered;
        front.delivered = true;
        self.grid_ns = Some(front.end_ns());
        Some(Due {
            action: front.clone(),
            first,
        })
    }
}

#[cfg(test)]
mod tests;
