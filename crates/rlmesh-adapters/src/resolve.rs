use crate::binder;
use crate::error::{AdapterResolutionError, ErrorCode};
use crate::join::{JoinError, join};
use crate::plans::Binding as ResolvedAdapter;
use crate::space_view::SpaceView;
use crate::spec::{EnvTags, ModelSpec};

fn err(code: ErrorCode, message: String) -> AdapterResolutionError {
    AdapterResolutionError::new(code, message)
}

pub fn resolve(
    env_tags: &EnvTags,
    observation_space: &SpaceView,
    action_space: &SpaceView,
    model_spec: &ModelSpec,
    trust_entrypoints: bool,
) -> Result<ResolvedAdapter, AdapterResolutionError> {
    // Applying a default for a modifier this build never read is worse than refusing.
    crate::spec::reject_bare_fields_env(env_tags).map_err(|message| {
        err(
            ErrorCode::UnsupportedKind,
            format!(
                "the env's tags are newer than this model's rlmesh ({}) reads: {message}",
                env!("CARGO_PKG_VERSION")
            ),
        )
    })?;
    crate::spec::reject_bare_fields_model(model_spec).map_err(|message| {
        err(
            ErrorCode::UnsupportedKind,
            format!(
                "the model's spec is newer than this rlmesh ({}) reads: {message}",
                env!("CARGO_PKG_VERSION")
            ),
        )
    })?;
    let model = binder::declare(model_spec)?;
    let features = join(env_tags, observation_space, action_space).map_err(|error| {
        let code = match error {
            JoinError::ActionRoleOnObservation { .. } => ErrorCode::ActionRoleOnObservation,
            _ => ErrorCode::InvalidTag,
        };
        err(code, error.to_string())
    })?;
    binder::bind(&model, &features, trust_entrypoints)
}

#[cfg(test)]
mod tests;
