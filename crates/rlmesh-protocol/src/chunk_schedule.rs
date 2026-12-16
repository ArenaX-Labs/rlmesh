//! When each action chunk of one lane is predicted, and from which observation, under a
//! simulated inference delay. Sans-IO: steps are counted, never timed.
//!
//! Steps count on one lane from its episode's reset observation, step 0; the observation of
//! step `k` exists once `k` actions have run. With `H` actions executed from each chunk (the
//! execution horizon) and an inference delay of `d` steps:
//!
//! - A chunk starts when the executed part of the one before it ends.
//! - It is computed from the newest observation at least `d` steps before its start: the
//!   predict for the chunk starting at step `s` is issued once the observation of step `s - d`
//!   exists.
//! - An episode's first chunk is computed from the reset observation and starts on step 0, a
//!   delay of 0. Every later chunk gets `d`.
//! - `d = 0` computes every chunk from the observation of the step it starts on.
//! - `d` may not exceed `H` ([`check_inference_delay`]): one chunk is in inference at a time.
//! - An episode that ends mid-chunk drops the lane's chunks, the one in inference included
//!   ([`LaneChunks::restart`]).

#[allow(unused_imports)]
use crate::prelude::*;

/// A chunk: the step it starts on and the step of the observation it is computed from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkPlan {
    /// The step of the chunk's first action.
    pub start: u64,
    /// The step of the observation the chunk is computed from.
    pub observed: u64,
}

impl ChunkPlan {
    /// How many steps old the observation is when the chunk starts.
    pub fn delay(&self) -> u64 {
        self.start - self.observed
    }
}

/// An inference delay longer than the execution horizon.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error(
    "inference_delay={inference_delay} exceeds execution_horizon={execution_horizon}: a chunk \
     would be computed from an observation older than the start of the chunk before it, and only \
     one chunk is in inference at a time; use an inference_delay of at most {execution_horizon}"
)]
pub struct DelayBeyondHorizon {
    /// The inference delay asked for, in steps.
    pub inference_delay: u64,
    /// The execution horizon, in actions.
    pub execution_horizon: u32,
}

/// Checks `inference_delay` against `execution_horizon` and returns it.
///
/// # Errors
///
/// [`DelayBeyondHorizon`] when the delay exceeds the horizon.
pub fn check_inference_delay(
    inference_delay: u64,
    execution_horizon: u32,
) -> Result<u32, DelayBeyondHorizon> {
    match u32::try_from(inference_delay) {
        Ok(delay) if delay <= execution_horizon => Ok(delay),
        _ => Err(DelayBeyondHorizon {
            inference_delay,
            execution_horizon,
        }),
    }
}

/// One lane's chunk schedule: the lane's step, the next chunk to predict, and the chunk in
/// inference.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaneChunks {
    delay: u32,
    step: u64,
    next: ChunkPlan,
    in_flight: Option<ChunkPlan>,
}

impl LaneChunks {
    /// A lane at its episode's reset observation, with an inference delay of `inference_delay`
    /// steps (checked with [`check_inference_delay`]).
    pub fn new(inference_delay: u32) -> Self {
        Self {
            delay: inference_delay,
            step: 0,
            next: ChunkPlan {
                start: 0,
                observed: 0,
            },
            in_flight: None,
        }
    }

    /// The lane's episode starts again at its reset observation: its chunks are dropped, the
    /// one in inference included, and its first chunk is due.
    pub fn restart(&mut self) {
        *self = Self::new(self.delay);
    }

    /// The lane ran one action.
    pub fn advance(&mut self) {
        self.step += 1;
    }

    /// The step of the lane's newest observation.
    pub fn step(&self) -> u64 {
        self.step
    }

    /// The next chunk's predict is due: its observation exists and no chunk is in inference.
    pub fn due(&self) -> bool {
        self.in_flight.is_none() && self.step >= self.next.observed
    }

    /// Issues the next chunk's predict, computed from the newest observation, and returns its
    /// plan. Call when [`due`](Self::due).
    pub fn issue(&mut self) -> ChunkPlan {
        let plan = ChunkPlan {
            start: self.next.start.max(self.step),
            observed: self.step,
        };
        self.in_flight = Some(plan);
        plan
    }

    /// The chunk in inference, if any.
    pub fn in_flight(&self) -> Option<ChunkPlan> {
        self.in_flight
    }

    /// The chunk in inference arrived with `executed` actions to run: returns its plan and plans
    /// the one after it. `None` when no chunk is in inference (a restart dropped it), so the
    /// arrival is discarded.
    ///
    /// A chunk shorter than the delay moves the next one's observation up to its own start.
    pub fn receive(&mut self, executed: u64) -> Option<ChunkPlan> {
        let plan = self.in_flight.take()?;
        let start = plan.start + executed;
        self.next = ChunkPlan {
            start,
            observed: start.saturating_sub(u64::from(self.delay)).max(plan.start),
        };
        Some(plan)
    }
}

#[cfg(test)]
mod tests;
