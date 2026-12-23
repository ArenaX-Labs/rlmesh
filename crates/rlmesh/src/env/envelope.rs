use rlmesh_adapters::v1::{ENV_METADATA_KEY, build_describe_envelope, space_spec_to_json};
use serde_json::{Value as Json, json};

use crate::describe::{Host, runtime_json};
use crate::specs::{EnvContract, value_to_json};
use crate::{Error, Result};

pub(crate) fn env_envelope(
    contract: &EnvContract,
    host: &Host,
    workflow_edition: &str,
    vector: bool,
) -> Result<String> {
    let space = |spec: &crate::spaces::SpaceSpec, which: &str| {
        space_spec_to_json(spec.wire())
            .map_err(|err| Error::invalid_argument(format!("{which}: {err}")))
    };
    let env_tags = match contract
        .metadata()
        .and_then(|metadata| metadata.get(ENV_METADATA_KEY))
    {
        Some(tags) => value_to_json(tags)?,
        None => Json::Null,
    };
    let mut runtime = runtime_json(host, workflow_edition);
    // Lanes are served with autoreset disabled; only a vector env keeps its own mode.
    let mode = if vector {
        contract.autoreset_mode()
    } else {
        rlmesh_spaces::AutoresetMode::Disabled
    };
    if let Some(defaults) = crate::editions::described_driver_defaults(workflow_edition, mode) {
        runtime["driver_defaults"] = defaults;
    }
    let mut pieces = json!({
        "target": {"entrypoint": null, "qualname": format!("native:{}", contract.id())},
        "params": {"param_spec":null,"signature_tier":[]},
        "env_spec": {
            "observation_space": space(contract.observation_space(), "observation_space")?,
            "action_space": space(contract.action_space(), "action_space")?,
        },
        "env_tags": env_tags,
        "runtime": runtime,
    });
    if vector {
        pieces["env_spec"]["num_envs"] = json!(contract.num_envs());
    }
    build_describe_envelope("env", &pieces.to_string(), None)
        .map_err(|err| Error::invalid_argument(format!("invalid describe envelope: {err}")))
}
