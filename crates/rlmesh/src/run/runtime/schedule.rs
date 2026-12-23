//! A custom driver resolves its stepped clock with the steps `Model.run` takes:
//! [`ModelClock::new`], [`ModelClock::for_env`], [`EnvClock::resolve_options`],
//! [`EnvClock::for_route`], then [`RuntimeDriver::with_clock`](super::RuntimeDriver::with_clock).

use rlmesh_protocol::chunk_schedule::ChunkSchedule;

use crate::clock::{ClockPlan, ClockSummary, Stepped};
use crate::model::handler::{ModelHandler, ResolveOptions, RouteNeeds};
use crate::run::{CadenceDecl, EnvChunk, Replan, replan_cadence};
use crate::{Error, Result};

#[derive(Clone, Copy, Debug)]
pub struct ModelClock {
    pub(crate) plan: ClockPlan,
}

impl ModelClock {
    /// For a model served elsewhere pass [`CadenceDecl::default()`] and `None`: `handler` is asked.
    /// `has_chunk` is `Some(false)` for a model with no chunked predict.
    pub async fn new(
        stepped: Stepped,
        declared: CadenceDecl,
        has_chunk: Option<bool>,
        handler: Option<&mut (dyn ModelHandler + '_)>,
    ) -> Result<Self> {
        let clock = Self::derive(stepped, declared, has_chunk, handler).await?;
        clock.plan.warn_known_unchunked()?;
        Ok(clock)
    }

    /// Without the warning, which `Model.run` gives later.
    pub(crate) async fn derive(
        stepped: Stepped,
        declared: CadenceDecl,
        has_chunk: Option<bool>,
        mut handler: Option<&mut (dyn ModelHandler + '_)>,
    ) -> Result<Self> {
        let replan = Replan::of_clock(&stepped);
        // With a latency, what a chunk leaves room for depends on the env's chunk too: `for_env`.
        let cadence = CadenceDecl {
            native_chunk: declared.native_chunk.filter(|_| !stepped.has_latency()),
            ..declared
        };
        let decided =
            replan_cadence(replan, cadence, handler.as_deref_mut(), EnvChunk::Unknown).await?;
        let has_chunk = match handler {
            Some(handler) if has_chunk.is_none() => handler.reported_chunks().await?,
            _ => has_chunk,
        };
        let default_replan = match replan {
            Replan::Model => decided,
            _ => Some(1),
        };
        let plan = ClockPlan {
            stepped,
            default_replan,
            model_chunk: declared.native_chunk,
            has_chunk,
        };
        plan.check_known()?;
        Ok(Self { plan })
    }

    pub fn for_env(&self, contract: &rlmesh_spaces::EnvContract) -> Result<EnvClock> {
        let (schedule, summary) = self.plan.resolve(contract)?;
        Ok(EnvClock {
            plan: self.plan,
            schedule,
            summary,
        })
    }
}

#[derive(Clone, Debug)]
pub struct EnvClock {
    plan: ClockPlan,
    schedule: ChunkSchedule,
    summary: ClockSummary,
}

impl EnvClock {
    /// One predict must return the cadence and the latency a late chunk drops.
    pub fn resolve_options(&self) -> ResolveOptions {
        ResolveOptions {
            execution_horizon: match self.plan.has_chunk {
                Some(false) => self.schedule.replan_every(),
                _ => self.schedule.actions_needed(),
            },
            delivers_history: true,
        }
    }

    /// `needs` is what the adapter resolve answered (`None`: no route setup). A latency equal to
    /// the cadence is refused for a route that reads observation history. On an error the caller
    /// releases the adapter it resolved.
    pub async fn for_route(
        self,
        needs: Option<&RouteNeeds>,
        handler: &mut (dyn ModelHandler + '_),
    ) -> Result<RouteClock> {
        let env_chunk = self.schedule.env_chunk();
        let reads_history = needs.is_some_and(|needs| needs.history.is_some());
        let mut chunks = self.plan.has_chunk;
        if let Some(needs) = needs {
            chunks = needs.chunks.or(chunks);
        }
        if chunks.is_none() && env_chunk > 1 {
            chunks = handler.reported_chunks().await?;
        }
        let (mut schedule, mut summary) = (self.schedule, self.summary);
        if let Some(needs) = needs {
            (schedule, summary) =
                self.plan
                    .with_route_chunk(schedule, summary, needs.native_chunk)?;
            self.plan.check_route(schedule, &summary, reads_history)?;
        }
        needs_chunks(env_chunk, chunks)?;
        Ok(RouteClock {
            schedule,
            summary,
            reads_history,
        })
    }
}

#[derive(Clone, Debug)]
pub struct RouteClock {
    pub(crate) schedule: ChunkSchedule,
    pub(crate) summary: ClockSummary,
    pub(crate) reads_history: bool,
}

impl RouteClock {
    pub fn schedule(&self) -> ChunkSchedule {
        self.schedule
    }

    /// Before the transport is known.
    pub fn summary(&self) -> &ClockSummary {
        &self.summary
    }

    pub fn reads_history(&self) -> bool {
        self.reads_history
    }
}

fn needs_chunks(env_chunk: u32, chunks: Option<bool>) -> Result<()> {
    match (env_chunk > 1, chunks) {
        (true, Some(false)) => Err(Error::invalid_argument(format!(
            "the model defines no predict_chunk() and replans every tick; the env plays \
             {env_chunk} ticks per call and needs them ahead: give the model a predict_chunk() \
             of at least {env_chunk} actions"
        ))),
        (true, None) => Err(Error::invalid_argument(format!(
            "the env plays {env_chunk} ticks per call and needs them ahead, and the model does \
             not say it computes chunks: a served model's describe must list predict_chunk or \
             predict_chunk_batch among its corners (or declare native_chunk)"
        ))),
        _ => Ok(()),
    }
}
