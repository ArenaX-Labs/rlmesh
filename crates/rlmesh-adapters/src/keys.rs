pub const ENV_METADATA_KEY: &str = "rlmesh.adapters.v1.env_tags";

/// Names every declared discriminant, defaults applied, so a reader never derives it from the
/// construction params.
pub const ENV_BRANCH_METADATA_KEY: &str = "rlmesh.adapters.v1.env_branch";

pub const MODEL_METADATA_KEY: &str = "rlmesh.adapters.v1.model_spec";

pub const DESCRIBE_METADATA_KEY: &str = "rlmesh.describe.v1";

/// Additive fields keep it; a breaking change moves it together with the `v1` of
/// [`DESCRIBE_METADATA_KEY`].
pub const DESCRIBE_SCHEMA_VERSION: u32 = 1;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_keys_are_v1() {
        for key in [ENV_METADATA_KEY, MODEL_METADATA_KEY] {
            assert!(key.starts_with("rlmesh.adapters.v1."), "{key}");
        }
    }
}
