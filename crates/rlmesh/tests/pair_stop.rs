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

/// A model whose route resolves wait for a permit, and that counts its releases.
#[derive(Clone)]
struct Routes {
    gate: Arc<tokio::sync::Semaphore>,
    released: Arc<tokio::sync::Notify>,
}

impl Default for Routes {
    fn default() -> Self {
        Self {
            gate: Arc::new(tokio::sync::Semaphore::new(0)),
            released: Arc::default(),
        }
    }
}

#[rlmesh::binding::async_trait]
impl rlmesh::binding::model::ModelRouteSetup for Routes {
    async fn resolve_adapter(
        &self,
        _env_id: &str,
        _env_contract: &rlmesh_spaces::EnvContract,
        _options: ResolveOptions,
    ) -> rlmesh::Result<rlmesh::binding::model::RouteNeeds> {
        self.gate.acquire().await.unwrap().forget();
        Ok(Default::default())
    }

    async fn release_adapter(&self, _env_id: &str) -> rlmesh::Result<()> {
        self.released.notify_one();
        Ok(())
    }
}

#[rlmesh::binding::async_trait]
impl ModelHandler for Routes {
    async fn predict(&mut self, observation: ModelObservation) -> rlmesh::Result<Vec<SpaceValue>> {
        observation.decoded_lanes()
    }

    fn route_setup(&self) -> Option<Arc<dyn rlmesh::binding::model::ModelRouteSetup>> {
        Some(Arc::new(self.clone()))
    }
}

async fn serve_routes(
    name: &str,
    routes: Routes,
) -> (
    String,
    rlmesh::lockstep::ModelServerProbe,
    CancellationToken,
) {
    let binding = ModelBinding::bind(&format!("127.0.0.1:0/{name}"))
        .await
        .unwrap();
    let probe = binding.probe();
    let address = binding.address();
    let shutdown = CancellationToken::new();
    let service = Arc::new(ModelService::new(routes, String::new()));
    tokio::spawn(binding.serve(service, Duration::from_secs(5), shutdown.clone()));
    (address, probe, shutdown)
}

fn resolve(route: &str) -> rlmesh_session::wire::ModelRequest {
    rlmesh_session::wire::ModelRequest::Resolve(rlmesh_session::wire::ModelResolve {
        route: route.into(),
        contract_json: rlmesh::lockstep::map::contract_to_json(&echo_contract()).to_string(),
        execution_horizon: 1,
        delivers_history: false,
        reads_advisories: false,
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_route_whose_resolve_its_driver_gave_up_on_is_released() {
    let routes = Routes::default();
    let (address, probe, shutdown) = serve_routes("abandoned", routes.clone()).await;
    let connection =
        rlmesh::lockstep::ModelConnection::connect(&address, "driver-a", Duration::from_secs(10))
            .await
            .unwrap();
    let late = connection
        .link
        .call(resolve("r"), Some(Duration::from_millis(200)))
        .await;
    assert!(matches!(late, Err(GymError::Timeout(_))), "{late:?}");
    tokio::time::timeout(Duration::from_secs(10), probe.until_abandoned(1))
        .await
        .expect("the server hears the driver give up");
    routes.gate.add_permits(1);
    tokio::time::timeout(Duration::from_secs(10), routes.released.notified())
        .await
        .expect("the abandoned route is released");
    assert!(probe.routes().is_empty(), "{:?}", probe.routes());
    connection.close().await;
    shutdown.cancel();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_routes_of_a_driver_whose_connection_ended_are_released() {
    let routes = Routes::default();
    routes.gate.add_permits(8);
    let (address, probe, shutdown) = serve_routes("ended", routes.clone()).await;
    let gone = rlmesh::lockstep::ModelConnection::connect(
        &address,
        "driver-gone",
        Duration::from_secs(10),
    )
    .await
    .unwrap();
    let stays = rlmesh::lockstep::ModelConnection::connect(
        &address,
        "driver-stays",
        Duration::from_secs(10),
    )
    .await
    .unwrap();
    gone.link.call(resolve("gone"), None).await.unwrap();
    stays.link.call(resolve("stays"), None).await.unwrap();
    assert_eq!(probe.routes().len(), 2);
    gone.close().await;
    tokio::time::timeout(Duration::from_secs(10), routes.released.notified())
        .await
        .expect("the ended connection's route is released");
    let held: Vec<String> = probe.routes().into_iter().map(|(route, _)| route).collect();
    assert_eq!(held, ["stays"], "only that connection's route");
    stays.close().await;
    shutdown.cancel();
}
