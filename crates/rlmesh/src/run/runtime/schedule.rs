//! A custom driver resolves its stepped clock with the steps `Model.run` takes, so the two
//! follow one set of rules:
//!
//! 1. Before it connects, [`ModelClock::new`] reads the model's side.
//! 2. Once the env is connected, [`ModelClock::for_env`] resolves the clock against the env's
//!    contract.
//! 3. The driver resolves the model's adapter for the route with
//!    [`EnvClock::resolve_options`], then [`EnvClock::for_route`] checks the clock against
//!    the answer.
//! 4. [`RuntimeDriver::with_clock`](super::RuntimeDriver::with_clock) takes the result, and
//!    the run's report carries its summary.

use rlmesh_protocol::chunk_schedule::ChunkSchedule;

use crate::clock::{ClockPlan, ClockSummary, Stepped};
use crate::model::{ModelHandler, ResolveOptions, RouteNeeds};
use crate::run::{CadenceDecl, EnvChunk, Replan, replan_cadence};
use crate::{Error, Result};

/// A stepped clock and the model's side of it, before the env is known.
#[derive(Clone, Copy, Debug)]
pub struct ModelClock {
    pub(crate) plan: ClockPlan,
}

impl ModelClock {
    /// The clock `stepped` for a model, with the model's side read as `Model.run` reads it.
    ///
    /// `declared` and `has_chunk` are what the caller knows of the model's declarations. For
    /// a model served elsewhere, pass [`CadenceDecl::default()`] and `None`, and pass its
    /// [`ServedModel`](crate::lockstep::ServedModel) as `handler`, which reports them.
    /// `has_chunk` is `Some(false)` for a model with no chunked predict. When `stepped` names
    /// no cadence, `handler` is asked for the one its server reports. When `has_chunk` is
    /// `None`, `handler` is asked whether the model computes chunks.
    ///
    /// Warns, as `Model.run` does, when a cadence above 1 in ticks meets a model with no
    /// chunked predict.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] with `Model.run`'s wording for a setting already known to
    /// break the schedule's rules, and the error of a failed probe.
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

    /// [`new`](Self::new) without its warning, which `Model.run` gives later.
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

    /// The clock resolved against the env whose contract is `contract`, at the chunk and tick
    /// rate it declares. A custom driver passes its env info's
    /// [`contract`](crate::lockstep::GymEnvInfo::contract).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] with `Model.run`'s wording for:
    ///
    /// - a time with no tick rate, or a given rate that contradicts the env's
    /// - a cadence that is not a multiple of the env's chunk, or a latency above the cadence
    /// - an env that chunks and a model with no chunked predict
    pub fn for_env(&self, contract: &rlmesh_spaces::EnvContract) -> Result<EnvClock> {
        let (schedule, summary) = self.plan.resolve(contract)?;
        Ok(EnvClock {
            plan: self.plan,
            schedule,
            summary,
        })
    }
}

/// A clock resolved against its env, before the model's adapter is resolved for the route.
#[derive(Clone, Debug)]
pub struct EnvClock {
    plan: ClockPlan,
    schedule: ChunkSchedule,
    summary: ClockSummary,
}

impl EnvClock {
    /// The options to resolve the model's adapter with for the route: the actions one predict
    /// must return (the cadence, and the latency a late chunk drops), with observation history
    /// offered.
    pub fn resolve_options(&self) -> ResolveOptions {
        ResolveOptions {
            execution_horizon: match self.plan.has_chunk {
                Some(false) => self.schedule.replan_every(),
                _ => self.schedule.actions_needed(),
            },
            delivers_history: true,
        }
    }

    /// The clock checked against the route. `needs` is what the adapter resolve answered, or
    /// `None` for a model with no route setup. When the env chunks and neither the model nor
    /// the route says whether the model computes chunks, `handler` is asked.
    ///
    /// This applies the observation history rule: the driver refuses a latency equal to the
    /// cadence for a route that reads history.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] with `Model.run`'s wording for:
    ///
    /// - a route chunk shorter than the cadence and the latency together
    /// - a latency equal to the cadence for a route that reads observation history
    /// - an env that chunks and a model that does not compute chunks
    ///
    /// Also the error of a failed probe. On an error the caller releases the adapter it
    /// resolved.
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

/// A clock resolved for its route, for
/// [`RuntimeDriver::with_clock`](super::RuntimeDriver::with_clock). It holds the schedule the
/// driver follows and the summary its report carries.
#[derive(Clone, Debug)]
pub struct RouteClock {
    pub(crate) schedule: ChunkSchedule,
    pub(crate) summary: ClockSummary,
    pub(crate) reads_history: bool,
}

impl RouteClock {
    /// The schedule the driver follows.
    pub fn schedule(&self) -> ChunkSchedule {
        self.schedule
    }

    /// The clock as the run's report gives it, before the transport is known.
    pub fn summary(&self) -> &ClockSummary {
        &self.summary
    }

    /// Whether the route reads observation history, which the driver then delivers.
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
