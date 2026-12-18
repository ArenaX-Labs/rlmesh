//! A pair server stopping with a call that never ends: it stops announcing, stops listening and
//! returns its timeout within its deadline.

#![allow(clippy::unwrap_used, clippy::expect_used, unsafe_code)]

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::echo_contract;
use rlmesh::binding::model::{
    EpisodeInfo, ModelHandler, ModelObservation, ModelRouteContext, ResolveOptions,
};
use rlmesh::lockstep::{GymError, ModelBinding, ModelService, ServedModel};
use rlmesh_spaces::leaves::encode_leaf_slab;
use rlmesh_spaces::{DType, SpaceValue, Tensor};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

#[derive(Clone, Default)]
struct Stalled(Arc<Notify>);

#[rlmesh::binding::async_trait]
impl ModelHandler for Stalled {
    async fn predict(&mut self, _: ModelObservation) -> rlmesh::Result<Vec<SpaceValue>> {
        self.0.notify_one();
        std::future::pending().await
    }
}

fn observation(route: &str) -> ModelObservation {
    let bytes = [1.0_f32, -1.0]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let row = SpaceValue::Box(Tensor::from_vec(bytes, vec![2], DType::Float32).unwrap());
    let space = echo_contract().observation_space.unwrap();
    ModelObservation {
        observation: Some(encode_leaf_slab(&[row], &space).unwrap()),
        route: ModelRouteContext {
            env_id: route.into(),
            episodes: vec![EpisodeInfo::default()],
            ..ModelRouteContext::default()
        },
        num_envs: 1,
        ..ModelObservation::default()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_model_server_with_a_predict_that_never_ends_stops_within_its_timeout() {
    let ready = tempfile::tempdir().unwrap();
    let ready_file = ready.path().join("ready.json");
    // SAFETY: nextest runs each test in a process of its own, and nothing else here reads it.
    unsafe { std::env::set_var("RLMESH_READY_FILE", &ready_file) };
    let binding = ModelBinding::bind("127.0.0.1:0/stalled").await.unwrap();
    let probe = binding.probe();
    let address = binding.address();
    let stalled = Stalled::default();
    let started = stalled.0.clone();
    let service = Arc::new(ModelService::new(stalled, String::new()));
    let shutdown = CancellationToken::new();
    let served = tokio::spawn(binding.serve(service, Duration::from_millis(300), shutdown.clone()));

    let mut model = ServedModel::new(address, Duration::from_secs(10));
    model
        .route_setup()
        .unwrap()
        .resolve_adapter(
            "r",
            &echo_contract(),
            ResolveOptions {
                execution_horizon: 1,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert!(ready_file.exists(), "the server announced itself");
    let predict = tokio::spawn(async move { model.predict(observation("r")).await });
    started.notified().await;

    shutdown.cancel();
    let stopped = tokio::time::timeout(Duration::from_secs(10), served)
        .await
        .expect("the serve returns though its predict never ends")
        .unwrap();
    assert!(matches!(stopped, Err(GymError::Timeout(_))), "{stopped:?}");
    assert!(!ready_file.exists(), "it no longer announces itself");
    assert!(probe.port().is_none(), "it no longer listens");
    predict.abort();
}
