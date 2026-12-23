#![allow(missing_docs)]

use super::options::{check_horizon, resolve_execution_horizon};
use crate::Result;
use crate::clock::{Span, Stepped};
use crate::model::handler::ModelHandler;

/// Values are as given, so a bad one is refused by name when a run or bind follows the model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CadenceDecl {
    pub execution_horizon: Option<i128>,
    pub timing_execution: Option<i128>,
    pub native_chunk: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Replan {
    Ticks(u32),
    /// In time; its rate turns it into ticks.
    Clock,
    Model,
}

impl Replan {
    pub fn of_clock(clock: &Stepped) -> Self {
        match clock.replan_every_span() {
            Some(Span::Ticks(ticks)) => Self::Ticks(ticks),
            Some(_) => Self::Clock,
            None => Self::Model,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnvChunk {
    Unknown,
    /// In ticks; 1 for an env that does not chunk.
    Known(u32),
}

/// Only [`Replan::Model`] asks `handler`, so a caller that names its cadence never probes a served
/// model. `None` while `env` is [`EnvChunk::Unknown`]: decide again once it is connected.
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

pub(crate) fn default_cadence(model: Option<u32>, env_chunk: u32) -> u32 {
    model.unwrap_or(env_chunk.max(1))
}
