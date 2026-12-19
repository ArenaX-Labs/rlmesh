//! When each action chunk of one lane is requested, from which observation, and on which tick it
//! takes effect, on the stepped clock. Sans-IO: ticks are counted, never timed.
//!
//! Ticks count on one lane from its episode's reset observation, tick 0; the observation of
//! tick `k` exists once `k` actions have run. A [`ChunkSchedule`] holds the run's replan cadence
//! `R` (`replan_every`), its latency `L`, the env's chunk and the model's chunk length:
//!
//! - A chunk takes effect when the executed part of the one before it ends: chunk `i` on tick
//!   `i * R` when every chunk runs `R` actions.
//! - It is computed from the newest observation at least `L` ticks before it takes effect: the
//!   request for the chunk taking effect on tick `s` goes out once the observation of tick
//!   `s - L` exists.
//! - An episode's first chunk is computed from the reset observation and takes effect on tick 0,
//!   a latency of 0. Every later chunk gets `L`.
//! - `L` may not exceed `R`: one chunk is in inference at a time.
//! - The world waits for the model, so a chunk never arrives after it takes effect and its head
//!   loses nothing ([`ChunkSchedule::head_lost`]).
//! - An episode that ends mid-chunk drops the lane's chunks, the one in inference included
//!   ([`LaneChunks::restart`]).

#[allow(unused_imports)]
use crate::prelude::*;

/// The most ticks a run may replan after.
pub const MAX_REPLAN_EVERY: u32 = 1024;

/// A chunk: the tick it takes effect on and the tick of the observation it is computed from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkPlan {
    /// The tick of the chunk's first action.
    pub start: u64,
    /// The tick of the observation the chunk is computed from.
    pub observed: u64,
}

impl ChunkPlan {
    /// How many ticks old the observation is when the chunk takes effect: its latency.
    pub fn delay(&self) -> u64 {
        self.start - self.observed
    }
}

/// One chunk of an episode in which every chunk runs `replan_every` actions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkTiming {
    /// The tick the chunk is requested on.
    pub requested: u64,
    /// The tick of the observation it reads.
    pub observed: u64,
    /// The tick its first action takes effect on.
    pub effective: u64,
    /// How many actions at its head are dropped because their ticks passed before it arrived.
    pub head_lost: u32,
}

impl ChunkTiming {
    /// How many ticks old its observation is when it takes effect.
    pub fn latency(&self) -> u64 {
        self.effective - self.observed
    }
}

/// One rule a [`ChunkSchedule`] breaks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScheduleProblem {
    /// `replan_every` is 0.
    ReplanEveryZero,
    /// `replan_every` is above [`MAX_REPLAN_EVERY`].
    ReplanEveryTooLarge {
        /// The cadence asked for, in ticks.
        replan_every: u32,
    },
    /// The env's chunk is 0.
    EnvChunkZero,
    /// The latency exceeds `replan_every`.
    LatencyBeyondReplan {
        /// The latency asked for, in ticks.
        latency: u32,
        /// The cadence, in ticks.
        replan_every: u32,
        /// Whether a cadence of `latency` ticks would itself follow every rule.
        replan_at_latency_fits: bool,
    },
    /// `replan_every` is not a multiple of the env's chunk.
    ReplanNotEnvChunkMultiple {
        /// The cadence, in ticks.
        replan_every: u32,
        /// The env's chunk, in ticks.
        env_chunk: u32,
    },
    /// The model's chunk is shorter than `replan_every`.
    ModelChunkShort {
        /// The model's declared chunk length, in actions.
        model_chunk: u32,
        /// The cadence, in ticks.
        replan_every: u32,
    },
    /// The latency equals `replan_every` for a model that reads observation history.
    LatencyRereadsReset {
        /// The latency, in ticks.
        latency: u32,
        /// The cadence, in ticks.
        replan_every: u32,
    },
}

impl core::fmt::Display for ScheduleProblem {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match *self {
            Self::ReplanEveryZero => f.write_str("replan_every must be at least 1 tick, got 0"),
            Self::ReplanEveryTooLarge { replan_every } => write!(
                f,
                "replan_every={replan_every} ticks is above the most a run replans after, \
                 {MAX_REPLAN_EVERY}"
            ),
            Self::EnvChunkZero => f.write_str("the env's chunk must be at least 1 tick, got 0"),
            Self::LatencyBeyondReplan {
                latency,
                replan_every,
                replan_at_latency_fits,
            } => {
                write!(
                    f,
                    "latency={latency} ticks exceeds replan_every={replan_every} ticks: only \
                     one chunk is in inference at a time, so a chunk is charged at most the \
                     ticks between two replans; use a latency of at most {replan_every} ticks"
                )?;
                if replan_at_latency_fits {
                    write!(f, ", or replan_every={latency} or more")?;
                }
                Ok(())
            }
            Self::ReplanNotEnvChunkMultiple {
                replan_every,
                env_chunk,
            } => write!(
                f,
                "replan_every={replan_every} ticks is not a multiple of the env's chunk of \
                 {env_chunk} ticks: the env must be handed its whole chunk ahead; replan every \
                 {} ticks",
                (replan_every / env_chunk).max(1) * env_chunk
            ),
            Self::ModelChunkShort {
                model_chunk,
                replan_every,
            } => write!(
                f,
                "replan_every={replan_every} ticks exceeds the model's chunk of {model_chunk} \
                 actions: it cannot produce that many actions per predict; replan every \
                 {model_chunk} ticks or fewer"
            ),
            Self::LatencyRereadsReset {
                latency,
                replan_every,
            } => write!(
                f,
                "latency={latency} ticks equals replan_every={replan_every} ticks and the model \
                 reads observation history: an episode's second chunk would be computed from \
                 the reset observation its first chunk read, which a model that reads history \
                 cannot take twice; use a latency below {replan_every} ticks"
            ),
        }
    }
}

/// A schedule the run cannot follow: every rule it breaks, each naming its numbers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScheduleRefused {
    /// The rules broken, in the order they are checked.
    pub problems: Vec<ScheduleProblem>,
}

impl core::fmt::Display for ScheduleRefused {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        for (index, problem) in self.problems.iter().enumerate() {
            if index > 0 {
                f.write_str("; ")?;
            }
            write!(f, "{problem}")?;
        }
        Ok(())
    }
}

impl core::error::Error for ScheduleRefused {}

/// The chunk schedule of a stepped run: how often a lane replans, how many ticks each chunk's
/// inference is charged, the env's chunk and the model's chunk length. Checked when built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkSchedule {
    replan_every: u32,
    latency: u32,
    env_chunk: u32,
    model_chunk: Option<u32>,
}

impl ChunkSchedule {
    /// A schedule that replans every `replan_every` ticks and charges each chunk after an
    /// episode's first `latency` ticks, against an env that steps `env_chunk` ticks per chunk
    /// and a model whose chunk is `model_chunk` actions long (`None` when it declares none).
    ///
    /// # Errors
    ///
    /// [`ScheduleRefused`] naming every rule broken: `replan_every` from 1 to
    /// [`MAX_REPLAN_EVERY`] and a multiple of `env_chunk`, `latency` at most `replan_every`, and
    /// `model_chunk`, when declared, at least `replan_every`.
    pub fn new(
        replan_every: u32,
        latency: u32,
        env_chunk: u32,
        model_chunk: Option<u32>,
    ) -> Result<Self, ScheduleRefused> {
        let mut problems = Vec::new();
        if replan_every == 0 {
            problems.push(ScheduleProblem::ReplanEveryZero);
        }
        if replan_every > MAX_REPLAN_EVERY {
            problems.push(ScheduleProblem::ReplanEveryTooLarge { replan_every });
        }
        if env_chunk == 0 {
            problems.push(ScheduleProblem::EnvChunkZero);
        } else if !replan_every.is_multiple_of(env_chunk) {
            problems.push(ScheduleProblem::ReplanNotEnvChunkMultiple {
                replan_every,
                env_chunk,
            });
        }
        if latency > replan_every {
            problems.push(ScheduleProblem::LatencyBeyondReplan {
                latency,
                replan_every,
                replan_at_latency_fits: latency <= MAX_REPLAN_EVERY
                    && env_chunk != 0
                    && latency.is_multiple_of(env_chunk)
                    && model_chunk.is_none_or(|chunk| chunk >= latency),
            });
        }
        if let Some(model_chunk) = model_chunk
            && model_chunk < replan_every
        {
            problems.push(ScheduleProblem::ModelChunkShort {
                model_chunk,
                replan_every,
            });
        }
        if problems.is_empty() {
            Ok(Self {
                replan_every,
                latency,
                env_chunk,
                model_chunk,
            })
        } else {
            Err(ScheduleRefused { problems })
        }
    }

    /// One tick per chunk and no latency: every action is predicted from the observation of
    /// the tick it runs on.
    pub fn synchronous() -> Self {
        Self {
            replan_every: 1,
            latency: 0,
            env_chunk: 1,
            model_chunk: None,
        }
    }

    /// This schedule for a route whose model reads observation history.
    ///
    /// # Errors
    ///
    /// [`ScheduleRefused`] when `reads_history` and a non-zero latency equals `replan_every`.
    pub fn for_route(self, reads_history: bool) -> Result<Self, ScheduleRefused> {
        if reads_history && self.latency > 0 && self.latency >= self.replan_every {
            return Err(ScheduleRefused {
                problems: vec![ScheduleProblem::LatencyRereadsReset {
                    latency: self.latency,
                    replan_every: self.replan_every,
                }],
            });
        }
        Ok(self)
    }

    /// Ticks between replans: the actions run from each chunk.
    pub fn replan_every(&self) -> u32 {
        self.replan_every
    }

    /// Ticks each chunk after an episode's first is charged.
    pub fn latency(&self) -> u32 {
        self.latency
    }

    /// The env's chunk, in ticks.
    pub fn env_chunk(&self) -> u32 {
        self.env_chunk
    }

    /// The model's declared chunk length, in actions.
    pub fn model_chunk(&self) -> Option<u32> {
        self.model_chunk
    }

    /// Chunk `index` of an episode in which every chunk runs `replan_every` actions: `None`
    /// when its tick is beyond the last a `u64` counts.
    pub fn chunk(&self, index: u64) -> Option<ChunkTiming> {
        let effective = index.checked_mul(u64::from(self.replan_every))?;
        let latency = if index == 0 {
            0
        } else {
            u64::from(self.latency)
        };
        let observed = effective - latency;
        Some(ChunkTiming {
            requested: observed,
            observed,
            effective,
            head_lost: self.head_lost(effective, observed),
        })
    }

    /// The actions at a chunk's head whose ticks passed before it arrived on tick `arrived`,
    /// for a chunk that takes effect on tick `effective`: none when it arrived in time, and at
    /// most the chunk's actions (the model's chunk, else `replan_every`) however late.
    pub fn head_lost(&self, effective: u64, arrived: u64) -> u32 {
        let late = u32::try_from(arrived.saturating_sub(effective)).unwrap_or(u32::MAX);
        late.min(self.model_chunk.unwrap_or(self.replan_every))
    }

    /// The group tick a lane's first chunk ends on, for a lane of a group that steps every lane in
    /// one call and keeps them in phase, whose episode reset on group tick `reset`. The group
    /// replans on the multiples of `replan_every`; the first chunk is cut so the lane joins the
    /// group's next replan whose observation is the lane's own (strictly after its reset for a
    /// route that reads history, which may not read the reset observation twice). When that
    /// replan is beyond the chunk, `frames` actions or the model's declared chunk if shorter, the
    /// chunk ends on the last replan tick within it whose observation is the lane's own, or runs
    /// whole when none is.
    pub fn first_chunk_end(&self, reset: u64, reads_history: bool, frames: u64) -> u64 {
        let every = u64::from(self.replan_every);
        let latency = u64::from(self.latency);
        let rereads = latency > 0 && reads_history;
        let earliest = reset + latency + u64::from(rereads);
        let mut end = (earliest / every + 1) * every;
        if earliest.is_multiple_of(every) && earliest > reset {
            end = earliest;
        }
        let chunk = self
            .model_chunk
            .map_or(frames, |declared| frames.min(u64::from(declared)));
        let limit = reset + chunk;
        if end > limit {
            end = (limit / every) * every;
            if end <= reset || (rereads && end - latency <= reset) {
                end = limit;
            }
        }
        end
    }

    /// The group tick a lane's chunk ends on, for a lane kept in phase whose episode reset on
    /// group tick `reset` and whose chunk starts on its tick `start` (0 at the reset): its first
    /// chunk as [`first_chunk_end`](Self::first_chunk_end), and each later one on the group's
    /// next replan, so a lane whose first chunk could not reach the group's replan joins it at
    /// the next. The caller cuts the end to the actions the chunk has.
    pub fn lane_chunk_end(&self, reset: u64, start: u64, reads_history: bool, frames: u64) -> u64 {
        if start == 0 {
            return self.first_chunk_end(reset, reads_history, frames);
        }
        let every = u64::from(self.replan_every);
        ((reset + start) / every + 1) * every
    }

    /// A lane at its episode's reset observation, following this schedule.
    pub fn lane(&self) -> LaneChunks {
        LaneChunks::new(self.latency)
    }
}

/// One lane's chunk schedule: the lane's tick, the next chunk to request, and the chunk in
/// inference.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaneChunks {
    delay: u32,
    step: u64,
    next: ChunkPlan,
    in_flight: Option<ChunkPlan>,
}

impl LaneChunks {
    /// A lane at its episode's reset observation, charging each chunk after the first `latency`
    /// ticks (checked by [`ChunkSchedule::new`]).
    pub fn new(latency: u32) -> Self {
        Self {
            delay: latency,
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

    /// The tick of the lane's newest observation.
    pub fn step(&self) -> u64 {
        self.step
    }

    /// The next chunk's request is due: its observation exists and no chunk is in inference.
    pub fn due(&self) -> bool {
        self.in_flight.is_none() && self.step >= self.next.observed
    }

    /// Requests the next chunk, computed from the newest observation, and returns its plan.
    /// Call when [`due`](Self::due).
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

    /// The next chunk to request: the tick it takes effect on and the observation it reads, once
    /// the chunk in inference (if any) has arrived.
    pub fn next(&self) -> ChunkPlan {
        self.next
    }

    /// The chunk in inference arrived with `executed` actions to run: returns its plan and plans
    /// the one after it. `None` when no chunk is in inference (a restart dropped it), so the
    /// arrival is discarded.
    ///
    /// A chunk shorter than the latency moves the next one's observation up to its own start.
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

pub mod play;

#[cfg(test)]
mod tests;
