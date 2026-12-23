//! The async shape the wire serves; authors implement the sync [`crate::Env`].
#![allow(missing_docs)]

use async_trait::async_trait;

use super::error::EnvRuntimeError;
use super::request::{
    CloseRequest, CloseResult, RenderRequest, RenderResult, ResetRequest, ResetResult, StepRequest,
    StepResult,
};
use super::types::{
    CloseResult as VectorCloseResult, ResetRequest as VectorResetRequest,
    ResetResult as VectorResetResult, StepRequest as VectorStepRequest,
    StepResult as VectorStepResult,
};
use crate::binding::spaces;
use crate::timing::EndpointPhases;

#[async_trait]
pub trait Env: Send {
    fn observation_space(&self) -> &spaces::SpaceSpec;
    fn action_space(&self) -> &spaces::SpaceSpec;
    fn env_contract(&self) -> &spaces::EnvContract;

    async fn reset(
        &mut self,
        req: ResetRequest,
    ) -> std::result::Result<ResetResult, EnvRuntimeError>;

    async fn step(&mut self, req: StepRequest) -> std::result::Result<StepResult, EnvRuntimeError>;

    async fn plan(
        &mut self,
        actions: Vec<spaces::SpaceValue>,
    ) -> std::result::Result<(), EnvRuntimeError> {
        let _ = actions;
        Ok(())
    }

    async fn render(
        &mut self,
        req: RenderRequest,
    ) -> std::result::Result<RenderResult, EnvRuntimeError>;

    async fn close(
        &mut self,
        req: CloseRequest,
    ) -> std::result::Result<CloseResult, EnvRuntimeError>;

    /// Cleared by the read.
    fn take_last_phases(&mut self) -> EndpointPhases {
        EndpointPhases::default()
    }
}

#[async_trait]
pub trait VectorEnv: Send + Sync {
    fn observation_space(&self) -> &spaces::SpaceSpec;
    fn action_space(&self) -> &spaces::SpaceSpec;
    fn num_envs(&self) -> usize;
    fn env_contract(&self) -> &spaces::EnvContract;

    async fn reset(
        &mut self,
        req: VectorResetRequest,
    ) -> std::result::Result<VectorResetResult, EnvRuntimeError>;

    /// No `env_indices` means every lane.
    async fn reset_subset(
        &mut self,
        req: VectorResetRequest,
    ) -> std::result::Result<VectorResetResult, EnvRuntimeError> {
        if req.env_indices.is_empty() {
            self.reset(req).await
        } else {
            Err(EnvRuntimeError::Runtime(format!(
                "partial reset of sub-envs {:?} is not supported by this environment. \
                 Per-lane reset is only available for an env that overrides \
                 `VectorEnv::reset_subset`. Use NEXT_STEP autoreset (the env resets done lanes \
                 itself), run with num_envs == 1, or ensure all lanes terminate on the same \
                 step so the whole vector resets together.",
                req.env_indices
            )))
        }
    }

    /// A step that answers a single tick holds the async worker that asked for it until it returns.
    async fn step(
        &mut self,
        req: VectorStepRequest,
    ) -> std::result::Result<VectorStepResult, EnvRuntimeError>;

    async fn render(
        &mut self,
        req: RenderRequest,
    ) -> std::result::Result<RenderResult, EnvRuntimeError>;

    async fn close(
        &mut self,
        req: CloseRequest,
    ) -> std::result::Result<VectorCloseResult, EnvRuntimeError>;

    /// Cleared by the read.
    fn take_last_phases(&mut self) -> EndpointPhases {
        EndpointPhases::default()
    }

    /// On threads of the env's own, not on the async runtime's workers.
    fn steps_off_runtime(&self) -> bool {
        false
    }
}
