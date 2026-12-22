//! What this release's driver does with an env of a later one: each env here describes itself by
//! table 1, as a later env must to a driver of this release, and says one thing more.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use std::sync::{Arc, Mutex};

use rlmesh::lockstep::map::{GymEnvInfo, GymMap, contract_to_json};
use rlmesh::lockstep::session::GYM_HZ;
use rlmesh::lockstep::{ConnectOptions, GymError, LockstepClient};
use rlmesh_session::channel::{self, Call, ListenOptions, Serving, handler_fn};
use rlmesh_session::wire::{
    Answer, FieldSpec, LockstepDescription, LockstepResponse, LockstepResult, Operation,
    ParticipantId, ServerKind, codec, version,
};
use rlmesh_spaces::{AutoresetMode, DType, EnvContract, SpaceSpec};
use serde_json::json;

fn described(contract: EnvContract) -> LockstepDescription {
    let info = GymEnvInfo {
        contract,
        workflow_edition: "2026.12".into(),
        capabilities: Vec::new(),
        driver_defaults: None,
    };
    let mut map = GymMap::new(info, GYM_HZ).unwrap();
    rlmesh::lockstep::pair::describe(&ParticipantId::new("later").unwrap(), &mut map).unwrap()
}

/// The catalog env, its tags edited after its parts were built from today's.
fn tagged(edit: impl FnOnce(&mut serde_json::Value)) -> LockstepDescription {
    let mut contract = common::catalog_contract(1, AutoresetMode::Disabled);
    let mut description = described(contract.clone());
    let mut tags = common::catalog_tags();
    edit(&mut tags);
    contract.metadata.as_mut().unwrap().insert(
        rlmesh::lockstep::adapters::ENV_METADATA_KEY.to_string(),
        common::native(&tags),
    );
    let info = description.parts[0].attrs.get_mut("gym_env").unwrap();
    let text: String = serde_json::from_str(info).unwrap();
    let mut json: serde_json::Value = serde_json::from_str(&text).unwrap();
    json["contract"] = contract_to_json(&contract);
    *info = json!(json.to_string()).to_string();
    description
}

/// Serves `description`, and answers everything else with the env failure `failure`.
async fn serve(description: LockstepDescription, failure: &'static str) -> Serving {
    let description = Arc::new(description);
    let handler = handler_fn(move |call: Call| {
        let description = description.clone();
        async move {
            Ok(match call.operation {
                Operation::EnvDescribe => Answer::EnvDescription(Box::new((*description).clone())),
                _ => Answer::Env(LockstepResponse {
                    request_id: 0,
                    result: LockstepResult::Failure(failure.into()),
                }),
            })
        }
    });
    let options = ListenOptions {
        supports: version::pair_server_features(ServerKind::Env),
        ..ListenOptions::default()
    };
    channel::listen("127.0.0.1:0/eval/later", ServerKind::Env, handler, options)
        .await
        .unwrap()
}

async fn drive(description: LockstepDescription) -> Result<LockstepClient, GymError> {
    let serving = serve(description, "{}").await;
    let options = ConnectOptions {
        direct: false,
        ..ConnectOptions::default()
    };
    let driven = rlmesh::lockstep::connect(&serving.invite().unwrap(), options).await;
    if let Ok(client) = &driven {
        client.close().await;
    }
    serving.close().await;
    driven
}

async fn refusal(description: LockstepDescription) -> String {
    drive(description).await.err().expect("refused").to_string()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_failure_code_it_does_not_know_is_a_failure_of_the_env_all_the_same() {
    let failure = r#"{"code": "LICENSE_EXPIRED", "message": "the sim licence ran out",
                      "recoverable": true, "class": "TimeoutError", "later": 1}"#;
    let serving = serve(described(common::echo_contract()), failure).await;
    let options = ConnectOptions {
        direct: false,
        ..ConnectOptions::default()
    };
    let env = rlmesh::lockstep::connect(&serving.invite().unwrap(), options)
        .await
        .unwrap();
    let Err(GymError::Env(err)) = env.reset(&[], &[], None, None).await else {
        panic!("not the env's failure");
    };
    assert_eq!(err.code, rlmesh::ErrorCode::Internal);
    assert_eq!(err.message, "the sim licence ran out");
    assert!(err.is_recoverable);
    assert_eq!(err.class.as_deref(), Some("TimeoutError"));
    env.close().await;
    serving.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_tag_key_it_does_not_know_is_skipped_with_a_warning_that_names_it() {
    let heard = Arc::new(Mutex::new(Vec::new()));
    let hear = heard.clone();
    rlmesh::set_warning_handler(Some(Box::new(move |warning| {
        hear.lock().unwrap().push(warning.message.clone());
        Ok(())
    })));
    drive(tagged(|_| {})).await.unwrap();
    drive(tagged(|tags| {
        tags["observation"]["x-calib"] = json!({"type": "pinhole"});
    }))
    .await
    .unwrap();
    assert_eq!(
        *heard.lock().unwrap(),
        [""; 0],
        "neither today's tags nor a marked key warn"
    );
    drive(tagged(|tags| {
        tags["calibration"] = json!({"cam": [1, 2]});
        tags["action"]["rate"] = json!(20);
        tags["observation"]["cam"]["lens"] = json!("fisheye");
    }))
    .await
    .unwrap();
    rlmesh::set_warning_handler(None);
    let heard = heard.lock().unwrap();
    let [warning] = heard.as_slice() else {
        panic!("{heard:?}");
    };
    for named in ["calibration", "action.rate", "observation.cam.lens"] {
        assert!(warning.contains(named), "{named}: {warning}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_tag_value_it_cannot_read_refuses_the_env_by_name() {
    let why = refusal(tagged(|tags| {
        tags["observation"]["cam"]["layout"] = json!("hwc_planar");
    }))
    .await;
    for named in ["observation.cam.layout", "hwc_planar", "A newer rlmesh"] {
        assert!(why.contains(named), "{named}: {why}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_space_nested_31_levels_deep_is_driven() {
    let name = "a_key_of_exactly_32_characters__";
    let nested = |levels: usize| -> SpaceSpec {
        (0..levels).fold(common::boxed(DType::Float32, &[2]), |space, _| {
            common::dict(vec![(name, space)])
        })
    };
    let mut contract = common::echo_contract();
    contract.observation_space = Some(nested(31));
    contract.action_space = Some(nested(31));
    drive(described(contract)).await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_description_over_its_limits_is_refused_by_both_sides() {
    let mut description = described(common::echo_contract());
    description.parts[0].names = vec![String::new(); codec::MAX_DESCRIPTION_ENTRIES];
    let env = codec::check_description(&description)
        .unwrap_err()
        .to_string();
    let driver = refusal(description).await;
    for why in [env, driver] {
        assert!(why.contains("more than 65536 parts, fields"), "{why}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_env_whose_bytes_lie_otherwise_than_its_map_says_is_refused() {
    let echo = || described(common::echo_contract());
    let mut encoded = echo();
    encoded.parts[0].encoding = rlmesh_session::wire::Encoding::Jpeg { quality: 90 };
    let mut commanded = echo();
    commanded.parts[1].command.as_mut().unwrap().fields = vec![FieldSpec::new(
        "value",
        rlmesh_session::wire::DType::F32,
        &[3],
    )];
    let mut lanes = echo();
    lanes.lanes = 2;
    for (description, named) in [
        (encoded, "part obs is declared with"),
        (commanded, "part action is declared with"),
        (lanes, "describes 2 lanes and its contract declares 1"),
    ] {
        let why = refusal(description).await;
        assert!(why.contains(named), "{why}");
    }
}
