//! What a vector env is asked; it answers with the lockstep types.
#![allow(missing_docs)]

use rlmesh_spaces as spaces;

pub use crate::lockstep::{Reset as ResetResult, Step as StepResult};

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ResetRequest {
    pub seeds: Vec<i64>,
    pub options: Option<spaces::MetaMap>,
    /// Empty is the whole vector; an env that cannot reset single lanes refuses any other list.
    /// `seeds` align with it.
    pub env_indices: Vec<i32>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct StepRequest {
    pub actions: Vec<spaces::SpaceValue>,
}
