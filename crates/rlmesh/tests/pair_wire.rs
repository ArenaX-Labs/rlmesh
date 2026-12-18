//! What a served env and model state on the pair channel, and what a driver refuses there.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use std::sync::Arc;

use common::CatalogEnv;
use rlmesh::lockstep::{ConnectOptions, GymError, ServeOptions};
use rlmesh_session::channel::{self, Call, DialOptions, ListenOptions, Serving, handler_fn};
use rlmesh_session::wire::{Answer, ClockMode, LockstepDescription, Operation, ServerKind};
use rlmesh_spaces::AutoresetMode;
use tokio_util::sync::CancellationToken;

async fn serve_env(name: &str) -> (String, CancellationToken) {
    let binding = rlmesh::lockstep::bind_env(&format!("127.0.0.1:0/{name}"), false)
        .await
        .unwrap();
    assert!(!binding.is_session());
    let address = binding.address();
    let cancel = CancellationToken::new();
    tokio::spawn(binding.serve(
        Arc::new(CatalogEnv::new(1, AutoresetMode::Disabled, false)),
        ServeOptions::default(),
        cancel.clone(),
    ));
    (address, cancel)
}

fn over_the_wire() -> ConnectOptions {
    ConnectOptions {
        direct: false,
        ..ConnectOptions::default()
    }
}

fn dial() -> DialOptions {
    DialOptions {
        ride: false,
        ..DialOptions::default()
    }
}

/// A pair server that answers a describe with `description` and nothing else.
async fn describing(description: LockstepDescription) -> Serving {
    let description = Arc::new(description);
    channel::listen(
        "127.0.0.1:0/eval/odd",
        ServerKind::Env,
        handler_fn(move |call: Call| {
            let description = description.clone();
            async move {
                match call.operation {
                    Operation::EnvDescribe => {
                        Ok(Answer::EnvDescription(Box::new((*description).clone())))
                    }
                    _ => Err(rlmesh_session::wire::CtlError::new(
                        rlmesh_session::wire::CtlStatus::Unsupported,
                        "a describe only",
                    )),
                }
            }
        }),
        ListenOptions {
            supports: rlmesh_session::wire::version::pair_server_features(ServerKind::Env),
            ..ListenOptions::default()
        },
    )
    .await
    .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_served_env_describes_itself_as_stepped_one_tick_per_request() {
    let (address, cancel) = serve_env("stepped").await;
    let connection = channel::connect(&address, ServerKind::Env, dial())
        .await
        .unwrap();
    let Answer::EnvDescription(description) =
        connection.call(Operation::EnvDescribe).await.unwrap()
    else {
        panic!("not a description");
    };
    assert_eq!(description.clocks, vec![ClockMode::Stepped]);
    assert_eq!(description.chunk_ticks, 1);
    connection.close().await;
    cancel.cancel();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_driver_refuses_an_env_without_the_stepped_clock_naming_both() {
    let serving = describing(LockstepDescription {
        clocks: vec![ClockMode::Wall],
        lanes: 1,
        ..LockstepDescription::default()
    })
    .await;
    let err = rlmesh::lockstep::connect(&serving.invite().unwrap(), over_the_wire())
        .await
        .err()
        .expect("refused");
    let why = err.to_string();
    assert!(matches!(err, GymError::Config(_)), "{err:?}");
    assert!(why.contains("[wall]") && why.contains("stepped"), "{why}");
    serving.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_driver_refuses_an_env_whose_chunk_it_cannot_run() {
    let serving = describing(LockstepDescription {
        clocks: vec![ClockMode::Stepped],
        chunk_ticks: 16,
        lanes: 1,
        ..LockstepDescription::default()
    })
    .await;
    let err = rlmesh::lockstep::connect(&serving.invite().unwrap(), over_the_wire())
        .await
        .err()
        .expect("refused");
    let why = err.to_string();
    assert!(matches!(err, GymError::Config(_)), "{err:?}");
    assert!(
        why.contains("16 ticks") && why.contains("one tick per request"),
        "{why}"
    );
    serving.close().await;
}

struct Echo;

#[rlmesh::binding::async_trait]
impl rlmesh::binding::model::ModelHandler for Echo {
    async fn predict(
        &mut self,
        observation: rlmesh::binding::model::ModelObservation,
    ) -> rlmesh::Result<Vec<rlmesh_spaces::SpaceValue>> {
        observation.decoded_lanes()
    }
}

async fn serve_model(name: &str) -> (String, CancellationToken) {
    let binding = rlmesh::lockstep::ModelBinding::bind(&format!("127.0.0.1:0/{name}"))
        .await
        .unwrap();
    let address = binding.address();
    let cancel = CancellationToken::new();
    let service = Arc::new(rlmesh::lockstep::ModelService::new(Echo, String::new()));
    tokio::spawn(binding.serve(service, std::time::Duration::from_secs(10), cancel.clone()));
    (address, cancel)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_served_env_and_model_state_their_features_and_a_driver_requires_the_env_describe() {
    use rlmesh_session::wire::version::{PAIR_ENV_FEATURES, PAIR_MODEL_FEATURES};
    let (env, stop_env) = serve_env("featured").await;
    let (model, stop_model) = serve_model("policy").await;
    for (address, kind, features) in [
        (&env, ServerKind::Env, PAIR_ENV_FEATURES),
        (&model, ServerKind::Model, PAIR_MODEL_FEATURES),
    ] {
        let connection = channel::connect(address, kind, dial()).await.unwrap();
        assert_eq!(connection.accept().supports, features, "{kind}");
        connection.close().await;
    }
    let lacking = channel::connect(
        &env,
        ServerKind::Env,
        DialOptions {
            requires: vec!["stream.exchange".into()],
            ..dial()
        },
    )
    .await
    .err()
    .expect("refused");
    assert!(lacking.to_string().contains("stream.exchange"), "{lacking}");
    rlmesh::lockstep::connect(&env, over_the_wire())
        .await
        .unwrap()
        .close()
        .await;
    stop_env.cancel();
    stop_model.cancel();
}
