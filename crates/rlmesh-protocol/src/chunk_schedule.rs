//! Ticks count on one lane from its episode's reset observation, tick 0; the observation of tick
//! `k` exists once `k` actions have run.
//!
//! Action `k` of a chunk is meant for the tick `k` after its observation, so a chunk that takes
//! effect `latency` ticks after it starts with action `latency`. One chunk is in inference at a
//! time, so the latency never exceeds `replan_every`.

#[allow(unused_imports)]
use crate::prelude::*;

pub const MAX_REPLAN_EVERY: u32 = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkPlan {
    pub start: u64,
    pub observed: u64,
}

impl ChunkPlan {
    pub fn delay(&self) -> u64 {
        self.start - self.observed
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkTiming {
    pub requested: u64,
    pub observed: u64,
    pub effective: u64,
    /// The chunk before it played their ticks.
    pub head_dropped: u32,
}

impl ChunkTiming {
    pub fn latency(&self) -> u64 {
        self.effective - self.observed
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScheduleProblem {
    ReplanEveryZero,
    ReplanEveryTooLarge {
        replan_every: u32,
    },
    EnvChunkZero,
    LatencyBeyondReplan {
        latency: u32,
        replan_every: u32,
        /// Whether a cadence of `latency` ticks would itself follow every rule.
        replan_at_latency_fits: bool,
    },
    ReplanNotEnvChunkMultiple {
        replan_every: u32,
        env_chunk: u32,
    },
    ModelChunkShort {
        model_chunk: u32,
        replan_every: u32,
        latency: u32,
        env_chunk: u32,
    },
    TooManyActions {
        replan_every: u32,
        latency: u32,
        env_chunk: u32,
    },
    ChunkSpent {
        returned: u64,
        latency: u32,
    },
    LatencyRereadsReset {
        latency: u32,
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
                latency,
                env_chunk,
            } => {
                if latency == 0 || model_chunk <= 1 {
                    return write!(
                        f,
                        "replan_every={replan_every} ticks exceeds the model's chunk of \
                         {model_chunk} actions: it cannot produce that many actions per predict; \
                         replan every {model_chunk} ticks or fewer"
                    );
                }
                write!(
                    f,
                    "replan_every={replan_every} and latency={latency} ticks need {} actions per \
                     predict and the model's chunk is {model_chunk}: a late chunk starts with the \
                     action for the tick it starts on, which drops its first {latency}; ",
                    u64::from(replan_every) + u64::from(latency)
                )?;
                write_advice(f, model_chunk, latency, env_chunk)
            }
            Self::TooManyActions {
                replan_every,
                latency,
                env_chunk,
            } => {
                write!(
                    f,
                    "replan_every={replan_every} and latency={latency} ticks need {} actions per \
                     predict, and a run takes at most {MAX_REPLAN_EVERY}; ",
                    u64::from(replan_every) + u64::from(latency)
                )?;
                write_advice(f, MAX_REPLAN_EVERY, latency, env_chunk)
            }
            Self::ChunkSpent { returned, latency } => write!(
                f,
                "the model returned {returned} actions, and at latency={latency} ticks a late \
                 chunk drops its first {latency}, so the next tick has none to play; return more \
                 than {latency} actions, or use latency={}",
                returned.saturating_sub(1)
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

fn longest_replan(model_chunk: u32, latency: u32, env_chunk: u32) -> u32 {
    let env_chunk = env_chunk.max(1);
    model_chunk.saturating_sub(latency).min(MAX_REPLAN_EVERY) / env_chunk * env_chunk
}

/// Each setting named must work as written, also for a model that reads history, whose latency
/// stays below `replan_every`.
fn write_advice(
    f: &mut core::fmt::Formatter<'_>,
    model_chunk: u32,
    latency: u32,
    env_chunk: u32,
) -> core::fmt::Result {
    let less = (1..latency.min(model_chunk)).rev().find_map(|less| {
        let every = longest_replan(model_chunk, less, env_chunk);
        (every > less).then_some((every, less))
    });
    let every = longest_replan(model_chunk, latency, env_chunk);
    if every >= latency {
        write!(f, "use replan_every={every}")?;
        if every > latency {
            return Ok(());
        }
        return match less {
            Some((every, less)) => write!(
                f,
                ", or replan_every={every} with latency={less} for a model that reads \
                 observation history"
            ),
            None => f.write_str(", or no latency for a model that reads observation history"),
        };
    }
    match (less, longest_replan(model_chunk, 0, env_chunk)) {
        (Some((every, less)), _) => write!(f, "use replan_every={every} with latency={less}"),
        (None, 0) => write!(f, "the env needs chunks of at least {env_chunk} actions"),
        (None, every) => write!(f, "use replan_every={every} without a latency"),
    }
}

/// One action at a time is no chunk: it plays whatever its latency.
fn lasts(model_chunk: u32, replan_every: u32, latency: u32) -> bool {
    model_chunk >= replan_every
        && (model_chunk == 1
            || u64::from(model_chunk) >= u64::from(replan_every) + u64::from(latency))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScheduleRefused {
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkSchedule {
    replan_every: u32,
    latency: u32,
    env_chunk: u32,
    model_chunk: Option<u32>,
}

impl ChunkSchedule {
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
                    && model_chunk.is_none_or(|chunk| lasts(chunk, latency, latency)),
            });
        }
        if latency > 0
            && replan_every <= MAX_REPLAN_EVERY
            && latency <= replan_every
            && replan_every + latency > MAX_REPLAN_EVERY
            && model_chunk.is_none_or(|chunk| chunk > MAX_REPLAN_EVERY)
        {
            problems.push(ScheduleProblem::TooManyActions {
                replan_every,
                latency,
                env_chunk,
            });
        } else if let Some(model_chunk) = model_chunk
            && !lasts(model_chunk, replan_every, latency)
        {
            problems.push(ScheduleProblem::ModelChunkShort {
                model_chunk,
                replan_every,
                latency,
                env_chunk,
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

    pub fn synchronous() -> Self {
        Self {
            replan_every: 1,
            latency: 0,
            env_chunk: 1,
            model_chunk: None,
        }
    }

    /// A model that reads history may not read the reset observation twice.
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

    pub fn replan_every(&self) -> u32 {
        self.replan_every
    }

    pub fn latency(&self) -> u32 {
        self.latency
    }

    pub fn env_chunk(&self) -> u32 {
        self.env_chunk
    }

    pub fn model_chunk(&self) -> Option<u32> {
        self.model_chunk
    }

    /// `None` when its tick is beyond the last a `u64` counts.
    pub fn chunk(&self, index: u64) -> Option<ChunkTiming> {
        let effective = index.checked_mul(u64::from(self.replan_every))?;
        let latency = if index == 0 {
            0
        } else {
            u64::from(self.latency)
        };
        let observed = effective - latency;
        let head_dropped = match self.model_chunk {
            Some(1) => 0,
            _ if index == 0 => 0,
            _ => self.latency,
        };
        Some(ChunkTiming {
            requested: observed,
            observed,
            effective,
            head_dropped,
        })
    }

    pub fn actions_needed(&self) -> u32 {
        match self.model_chunk {
            Some(1) => 1,
            _ => self.replan_every + self.latency,
        }
    }

    /// `None` when the chunk ends before that tick. A lone action plays whatever its delay, as the
    /// model has no other.
    pub fn first_action(delay: u64, returned: u64) -> Option<u64> {
        match returned {
            1 => Some(0),
            _ => (delay < returned).then_some(delay),
        }
    }

    /// Whole env chunks under a latency, so a chunk of undeclared length never leaves the env a
    /// part of one. Fewer than one are returned as they are, for the env's refusal to count.
    pub fn playable(&self, left: u64) -> u64 {
        let env_chunk = u64::from(self.env_chunk);
        match self.latency {
            0 => left,
            _ if left < env_chunk => left,
            _ => left - left % env_chunk,
        }
    }

    /// A group steps its lanes in one call and keeps them in phase: the first chunk is cut so the
    /// lane joins the group's next replan whose observation is the lane's own. When that replan is
    /// beyond the chunk, it ends on the last such tick within it, or runs whole when there is none.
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

    /// The caller cuts the end to the actions the chunk has.
    pub fn lane_chunk_end(&self, reset: u64, start: u64, reads_history: bool, frames: u64) -> u64 {
        if start == 0 {
            return self.first_chunk_end(reset, reads_history, frames);
        }
        let every = u64::from(self.replan_every);
        ((reset + start) / every + 1) * every
    }

    pub fn lane(&self) -> LaneChunks {
        LaneChunks::new(self.latency)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaneChunks {
    delay: u32,
    step: u64,
    next: ChunkPlan,
    in_flight: Option<ChunkPlan>,
    spent: Option<u64>,
}

impl LaneChunks {
    /// `ChunkSchedule::new` checked `latency`.
    pub fn new(latency: u32) -> Self {
        Self {
            delay: latency,
            step: 0,
            next: ChunkPlan {
                start: 0,
                observed: 0,
            },
            in_flight: None,
            spent: None,
        }
    }

    /// Drops the chunk in inference too.
    pub fn restart(&mut self) {
        *self = Self::new(self.delay);
    }

    pub fn advance(&mut self) {
        self.step += 1;
    }

    pub fn step(&self) -> u64 {
        self.step
    }

    pub fn due(&self) -> bool {
        self.in_flight.is_none() && self.step >= self.next.observed
    }

    /// Call when `due`.
    pub fn issue(&mut self) -> ChunkPlan {
        let plan = ChunkPlan {
            start: self.next.start.max(self.step),
            observed: self.step,
        };
        self.in_flight = Some(plan);
        plan
    }

    pub fn in_flight(&self) -> Option<ChunkPlan> {
        self.in_flight
    }

    /// Once the chunk in inference, if any, has arrived.
    pub fn next(&self) -> ChunkPlan {
        self.next
    }

    /// `None` when a restart dropped the chunk: the arrival is discarded. One that plays fewer
    /// actions than the latency moves the next observation up to its own start, so no tick is
    /// without an action.
    pub fn receive(&mut self, executed: u64) -> Option<ChunkPlan> {
        let plan = self.in_flight.take()?;
        let start = plan.start + executed;
        self.next = ChunkPlan {
            start,
            observed: start.saturating_sub(u64::from(self.delay)).max(plan.start),
        };
        Some(plan)
    }

    /// All of its actions were for ticks that passed.
    pub fn receive_spent(&mut self, returned: u64) {
        if self.receive(0).is_some() {
            self.spent = Some(returned);
        }
    }

    /// An episode that ends before the next tick never needs the action.
    pub fn spent(&self) -> Option<u64> {
        self.spent.filter(|_| self.due())
    }
}

pub mod play;

#[cfg(test)]
mod tests;
