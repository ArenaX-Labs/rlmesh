//! [`resolve`]: an env's tags and spaces bound to a model's spec.

use crate::error::{AdapterResolutionError, ErrorCode};
use crate::join::{JoinError, join};
use crate::plans::Binding as ResolvedAdapter;
use crate::role;
use crate::space_view::SpaceView;
use crate::spec::{EnvTags, ModelSpec};

fn err(code: ErrorCode, message: String) -> AdapterResolutionError {
    AdapterResolutionError::new(code, message)
}

/// Derive the binding of an env/model pair.
///
/// The env side is its [`EnvTags`] tree over its observation and action spaces; [`join`] derives
/// the keyed env features (with widths and ranges) they imply, and the binder matches each model
/// input leaf to an env feature by role. A model role may be reused across leaves (one camera
/// feeding several input slots).
pub fn resolve(
    env_tags: &EnvTags,
    observation_space: &SpaceView,
    action_space: &SpaceView,
    model_spec: &ModelSpec,
    trust_entrypoints: bool,
) -> Result<ResolvedAdapter, AdapterResolutionError> {
    // A bare unknown field on a recognized kind is must-understand: an old core silently
    // applying its own default for a modifier it never parsed is worse than failing.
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
    let model = role::declare(model_spec)?;
    let features = join(env_tags, observation_space, action_space).map_err(|error| {
        let code = match error {
            JoinError::ActionRoleOnObservation { .. } => ErrorCode::ActionRoleOnObservation,
            _ => ErrorCode::InvalidTag,
        };
        err(code, error.to_string())
    })?;
    role::bind(&model, &features, trust_entrypoints)
}

#[cfg(test)]
mod tests;
