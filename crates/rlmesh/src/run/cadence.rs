//! The replan cadence of a run or a bind: who names it, and what it is.

use super::options::{check_horizon, resolve_execution_horizon};
use crate::Result;
use crate::clock::{Span, Stepped};
use crate::model::ModelHandler;

/// What a model declares about its own replan cadence, read once after its `load`. Values are
/// as given, so a bad one is refused by name when a run or bind follows the model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CadenceDecl {
    /// The execution horizon its `load` chose.
    pub execution_horizon: Option<i128>,
    /// Its `ModelSpec`'s `timing.execution`.
    pub timing_execution: Option<i128>,
    /// The most actions one predict returns (`native_chunk`).
    pub native_chunk: Option<u32>,
}

/// Who names the replan cadence of a run or a bind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Replan {
    /// The caller, in ticks: a bind's `replan_every`, or a stepped clock's given in ticks.
    Ticks(u32),
    /// The caller's stepped clock, in time, which it turns into ticks at its rate.
    Clock,
    /// The model: what a model served elsewhere reports, else what it declares.
    Model,
}

impl Replan {
    /// Who names the cadence of a run on `clock`.
    pub fn of_clock(clock: &Stepped) -> Self {
        match clock.replan_every_span() {
            Some(Span::Ticks(ticks)) => Self::Ticks(ticks),
            Some(_) => Self::Clock,
            None => Self::Model,
        }
    }
}

/// What a run or bind knows of its env's chunk when it decides its cadence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnvChunk {
    /// The env is not connected yet.
    Unknown,
    /// The env's chunk, in ticks (1: it does not chunk).
    Known(u32),
}

/// The replan cadence a run or bind follows when `replan` names who decides. [`Replan::Ticks`]
/// is checked against `declared.native_chunk` and kept; [`Replan::Clock`] is 1, which the clock
/// replaces; [`Replan::Model`] asks `handler` what its server reports (only then, so a caller
/// naming its own cadence never probes a served model), and otherwise takes the model's
/// declarations in the order [`resolve_execution_horizon`] gives them. A model that declares
/// none follows the env's chunk: `None` while `env` is [`EnvChunk::Unknown`], so the caller
/// decides again once it connects, and checks that depend on the cadence wait until then.
///
/// # Errors
/// [`Error::InvalidArgument`](crate::Error) naming the setting that is out of range or exceeds
/// the model's native chunk, and the error of a failed probe.
pub async fn replan_cadence(
    replan: Replan,
    declared: CadenceDecl,
    handler: Option<&mut (dyn ModelHandler + '_)>,
    env: EnvChunk,
) -> Result<Option<u32>> {
    let native_chunk = declared.native_chunk;
    let declared = declared_cadence(replan, declared, handler).await?;
    Ok(match env {
        EnvChunk::Known(chunk) => {
            let cadence = default_cadence(declared, chunk);
            check_horizon(cadence, native_chunk)?;
            Some(cadence)
        }
        EnvChunk::Unknown => declared,
    })
}

async fn declared_cadence(
    replan: Replan,
    declared: CadenceDecl,
    handler: Option<&mut (dyn ModelHandler + '_)>,
) -> Result<Option<u32>> {
    let horizon = match replan {
        Replan::Ticks(ticks) => ticks,
        Replan::Clock => return Ok(Some(1)),
        Replan::Model => {
            let reported = match handler {
                Some(handler) => handler.reported_execution_horizon().await?,
                None => None,
            };
            let loaded = reported.map(i128::from).or(declared.execution_horizon);
            if loaded.is_none() && declared.timing_execution.is_none() {
                return Ok(None);
            }
            resolve_execution_horizon(
                None,
                loaded,
                declared.timing_execution,
                declared.native_chunk,
            )?
        }
    };
    check_horizon(horizon, declared.native_chunk)?;
    Ok(Some(horizon))
}

/// [`replan_cadence`] once the env is known, from what the model declared before: its cadence,
/// else the env's chunk (1 for an env that declares none).
pub(crate) fn default_cadence(model: Option<u32>, env_chunk: u32) -> u32 {
    model.unwrap_or(env_chunk.max(1))
}
