//! How many ticks one play of a lane group may run, and which of them must carry an
//! observation.
//!
//! A play hands an env a run of queued actions at once. It may never run a tick the per-tick path
//! would not have reached with exactly those actions, so it ends at the first of: the shortest
//! lane queue, a roll (played alone), a step cap, and the size limit. For an env that chunks
//! itself it starts and ends on its chunk's boundaries, counted from the episode's reset, except
//! at a step cap.

#[allow(unused_imports)]
use crate::prelude::*;

/// One lane of a group, as the planner sees it when a play would start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaneView {
    /// Actions queued for the lane that a play may carry, the next tick's first.
    pub queued: u32,
    /// The lane's tick: actions run since its episode's reset.
    pub step: u64,
    /// The tick whose observation the lane's next predict reads, `None` while a chunk is in
    /// inference (that chunk starts no earlier than the end of the lane's queue).
    pub next_observed: Option<u64>,
    /// The next tick is a roll: the env starts a new episode and ignores the action.
    pub rolling: bool,
    /// The tick the run ends the lane's episode on, when it caps it.
    pub cap: Option<u64>,
}

/// One play.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlayPlan {
    /// The ticks it runs.
    pub count: u32,
    /// The offsets, ascending, whose observation a lane's next predict reads. The last tick
    /// always carries one as well.
    pub observe_at: Vec<u32>,
    /// The env's chunk to hand over ahead (0: none).
    pub plan_every: u32,
}

/// The play a group starting now may send, at most `max_ticks` ticks, for an env whose chunk is
/// `env_chunk` (1: it does not chunk). `None` when no play can start here: a lane has nothing
/// queued, the next tick is not on the env's chunk boundary, or a whole chunk does not fit.
pub fn plan_play(lanes: &[LaneView], max_ticks: u32, env_chunk: u32) -> Option<PlayPlan> {
    let first = lanes.first()?;
    let mut count = lanes.iter().map(|lane| lane.queued).min()?.min(max_ticks);
    if count == 0 {
        return None;
    }
    if lanes.iter().any(|lane| lane.rolling) {
        return Some(PlayPlan {
            count: 1,
            observe_at: Vec::new(),
            plan_every: 0,
        });
    }
    let to_cap = lanes
        .iter()
        .filter_map(|lane| lane.cap.map(|cap| cap.saturating_sub(lane.step)))
        .min();
    let capped = to_cap.is_some_and(|left| left <= u64::from(count));
    if let Some(left) = to_cap {
        count = count.min(u32::try_from(left).unwrap_or(u32::MAX));
    }
    let mut plan_every = 0;
    if env_chunk > 1 {
        if !first.step.is_multiple_of(u64::from(env_chunk))
            || lanes.iter().any(|lane| lane.step != first.step)
        {
            return None;
        }
        if !capped {
            count -= count % env_chunk;
        }
        plan_every = env_chunk;
    }
    if count == 0 {
        return None;
    }
    let mut observe_at: Vec<u32> = lanes
        .iter()
        .filter_map(|lane| {
            let ahead = lane.next_observed?.checked_sub(lane.step)?;
            (ahead >= 1 && ahead < u64::from(count)).then(|| (ahead - 1) as u32)
        })
        .collect();
    observe_at.sort_unstable();
    observe_at.dedup();
    Some(PlayPlan {
        count,
        observe_at,
        plan_every,
    })
}

/// The most ticks a play may carry so that its replies, `tick_bytes` each, stay within
/// `budget` bytes: at least 1, at most [`MAX_REPLAN_EVERY`](super::MAX_REPLAN_EVERY).
pub fn ticks_within(budget: u64, tick_bytes: u64) -> u32 {
    let ticks = budget.checked_div(tick_bytes).unwrap_or(u64::MAX).max(1);
    u32::try_from(ticks)
        .unwrap_or(u32::MAX)
        .min(super::MAX_REPLAN_EVERY)
}

#[cfg(test)]
mod tests;
