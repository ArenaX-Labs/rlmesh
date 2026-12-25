mod jpeg;
pub(crate) mod lookup;
pub(crate) mod obs;
mod text;
pub(crate) mod value;

use std::collections::BTreeMap;

use rlmesh_protocol::spec::apply::Tensor as Array;
use rlmesh_spaces::{DType, Tensor};

pub use crate::error::ApplyError;
pub use jpeg::Jpeg;
pub use value::Value;

use crate::plans::Binding as ResolvedAdapter;

/// Un-suffixed names are cv2's and torch's kernels, `_aa` names PIL's. Bare `bicubic` and
/// `lanczos3` are left out: the two libraries' kernels differ.
pub const RESAMPLES: [&str; 5] = [
    "bilinear",
    "bilinear_aa",
    "bicubic_aa",
    "lanczos3_aa",
    "area",
];

pub trait CustomTransform {
    fn apply(
        &self,
        model_key: &str,
        entrypoint: &str,
        raw_obs: &BTreeMap<String, Value>,
    ) -> Result<Option<Value>, ApplyError>;
}

pub struct NoCustoms;

impl CustomTransform for NoCustoms {
    fn apply(
        &self,
        model_key: &str,
        _entrypoint: &str,
        _raw_obs: &BTreeMap<String, Value>,
    ) -> Result<Option<Value>, ApplyError> {
        Err(ApplyError::new(format!(
            "custom input '{model_key}' requires a host-language transform; \
             provide a CustomTransform implementation"
        )))
    }
}

/// Leaves custom inputs out of the payload, for the host to fill.
pub struct SkipCustoms;

impl CustomTransform for SkipCustoms {
    fn apply(
        &self,
        _model_key: &str,
        _entrypoint: &str,
        _raw_obs: &BTreeMap<String, Value>,
    ) -> Result<Option<Value>, ApplyError> {
        Ok(None)
    }
}

/// Stateless: a stacked input gives its one frame, a previous-action part its `fill`.
pub fn transform_obs(
    adapter: &ResolvedAdapter,
    raw_obs: &BTreeMap<String, Value>,
    customs: &dyn CustomTransform,
) -> Result<Value, ApplyError> {
    obs::transform_obs(&adapter.obs_plans, raw_obs, customs, None)
}

pub fn transform_action(
    adapter: &ResolvedAdapter,
    raw_action: &Value,
) -> Result<Tensor, ApplyError> {
    let action = lookup::numeric_vector(raw_action)?;
    let env = adapter.action_plan.apply(&action).map_err(from_core)?;
    Ok(value::tensor_from_f32(vec![env.len() as i64], &env))
}

pub(crate) fn from_core(error: rlmesh_protocol::spec::apply::ApplyError) -> ApplyError {
    ApplyError::new(error.0)
}

pub(crate) fn to_core(error: ApplyError) -> rlmesh_protocol::spec::apply::ApplyError {
    rlmesh_protocol::spec::apply::ApplyError(error.message)
}

pub(crate) fn from_array(array: Array) -> Result<Tensor, ApplyError> {
    let dtype = DType::try_from(array.dtype.code() as i32).map_err(ApplyError::new)?;
    let shape = array.shape.iter().map(|&d| i64::from(d)).collect();
    Tensor::from_vec(array.data, shape, dtype).map_err(|err| ApplyError::new(err.to_string()))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::{NoCustoms, SkipCustoms, Value, obs};
    use crate::path::NodePath;
    use crate::plans::{CustomPlan, ObsPlan};

    #[test]
    fn no_customs_refuses_a_custom_input_and_skip_customs_leaves_it_out() {
        let placement = NodePath::root().push_key("extra");
        let plans = [ObsPlan::Custom(CustomPlan {
            placement_key: placement.to_string(),
            placement,
            transform: "host:extra".to_owned(),
        })];
        let raw = BTreeMap::new();
        let err = obs::transform_obs(&plans, &raw, &NoCustoms, None).unwrap_err();
        assert!(err.message.contains("custom input 'extra'"), "{err:?}");
        let payload = obs::transform_obs(&plans, &raw, &SkipCustoms, None).expect("skips");
        assert_eq!(payload, Value::Map(BTreeMap::new()));
    }
}
