//! A play never runs a tick the per-tick path would not have reached with exactly those actions.

#[allow(unused_imports)]
use crate::prelude::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaneView {
    /// That a play may carry, the next tick's first.
    pub queued: u32,
    /// Actions run since its episode's reset.
    pub step: u64,
    /// `None` while a chunk is in inference, which starts no earlier than the end of the lane's
    /// queue.
    pub next_observed: Option<u64>,
    /// The env starts a new episode on the next tick and ignores the action.
    pub rolling: bool,
    /// The tick the run ends the lane's episode on.
    pub cap: Option<u64>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlayPlan {
    pub count: u32,
    /// Ascending. The last tick always carries an observation as well.
    pub observe_at: Vec<u32>,
    /// 0: none.
    pub plan_every: u32,
}

/// `None` when a lane has nothing queued, the next tick is not on the env's chunk boundary, or a
/// whole chunk does not fit.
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlaySizes {
    /// Below the window a retry can still read.
    pub reply_budget: u64,
    pub request_budget: u64,
    /// Besides observations and renders, for every lane.
    pub tick_bytes: u64,
    /// One observation of every lane.
    pub frame_bytes: u64,
    pub observe_every: bool,
    pub action_bytes: u64,
    /// 0: none.
    pub render_every: u32,
    /// One render of every lane.
    pub render_bytes: u64,
}

impl PlaySizes {
    pub fn reply(&self, plan: &PlayPlan) -> u64 {
        let count = u64::from(plan.count);
        let frames = if self.observe_every {
            count
        } else {
            plan.observe_at.len() as u64 + 1
        };
        let renders = match self.render_every {
            0 => 0,
            every => count / u64::from(every) + 1,
        };
        count * self.tick_bytes + frames * self.frame_bytes + renders * self.render_bytes
    }
}

/// A single tick always fits: it is what the per-tick path would send.
pub fn fit_play(
    lanes: &[LaneView],
    max_ticks: u32,
    env_chunk: u32,
    sizes: &PlaySizes,
) -> Option<PlayPlan> {
    let mut max = max_ticks.min(ticks_within(sizes.request_budget, sizes.action_bytes));
    loop {
        let plan = plan_play(lanes, max, env_chunk)?;
        if plan.count <= 1 || sizes.reply(&plan) <= sizes.reply_budget {
            return Some(plan);
        }
        max = plan.count - 1;
    }
}

/// At least 1, at most `MAX_REPLAN_EVERY`.
pub fn ticks_within(budget: u64, tick_bytes: u64) -> u32 {
    let ticks = budget.checked_div(tick_bytes).unwrap_or(u64::MAX).max(1);
    u32::try_from(ticks)
        .unwrap_or(u32::MAX)
        .min(super::MAX_REPLAN_EVERY)
}

#[cfg(test)]
mod tests;
