pub use crate::env::error::EnvRuntimeError;
pub use crate::env::lanes::call_stop;
pub use crate::env::request::{
    RenderFrame, RenderRequest, RenderResult, ResetRequest, ResetResult, StepRequest, StepResult,
};
pub use crate::env::sync_wire::UNKNOWN_ENV_ID;
pub use crate::env::traits::{Env, VectorEnv};
pub use crate::env::vector_request::{
    ResetRequest as VectorResetRequest, ResetResult as VectorResetResult,
    StepRequest as VectorStepRequest, StepResult as VectorStepResult,
};
pub use crate::env::wire::{WireEnvAdapter, WireLaneAdapter};
pub use crate::timing::{EndpointPhases, lane_skew_ns};

pub use crate::env::client::{CoreConnect, EnvClientCore};

/// `None` is a timeout; `Some` is a stop, its serve error included.
pub fn env_server_wait(
    server: &crate::EnvServer,
    timeout: Option<std::time::Duration>,
) -> crate::Result<Option<crate::Result<()>>> {
    server.wait_outcome(timeout)
}

pub fn check_env_chunk(contract: &rlmesh_spaces::EnvContract) -> crate::Result<()> {
    crate::clock::declared_env_chunk(contract)
        .map(|_| ())
        .map_err(crate::Error::invalid_argument)
}

pub use crate::env::client::normalize_connect_address;

/// `None` and zero are no timeout.
pub use crate::env::client::timeout_from_secs as client_timeout_from_secs;

pub use crate::env::client::decode_render_frame;
