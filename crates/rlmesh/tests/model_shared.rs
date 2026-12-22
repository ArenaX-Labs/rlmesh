//! This process's one connection to a served model: whose runtime runs it, and how callers with
//! their own deadlines share a dial.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::echo_contract;
use rlmesh::binding::model::{
    EpisodeInfo, ModelHandler, ModelObservation, ModelRouteContext, ResolveOptions,
};
use rlmesh::lockstep::{ModelBinding, ModelService, ServedModel, model_dials};
use rlmesh_spaces::leaves::encode_leaf_slab;
use rlmesh_spaces::{DType, SpaceValue, Tensor};
use tokio_util::sync::CancellationToken;

struct Still;

#[rlmesh::binding::async_trait]
impl rlmesh::binding::model::ModelHandler for Still {
    async fn predict(
        &mut self,
        observation: rlmesh::binding::model::ModelObservation,
    ) -> rlmesh::Result<Vec<rlmesh_spaces::SpaceValue>> {
        observation.decoded_lanes()
    }
}

async fn serve(name: &str) -> (String, CancellationToken) {
    let (address, cancel, _) = serve_at(&format!("127.0.0.1:0/{name}")).await;
    (address, cancel)
}

async fn serve_at(
    address: &str,
) -> (
    String,
    CancellationToken,
    tokio::task::JoinHandle<Result<(), rlmesh::lockstep::GymError>>,
) {
    let binding = ModelBinding::bind(address).await.unwrap();
    let address = binding.address();
    let cancel = CancellationToken::new();
    let service = Arc::new(ModelService::new(Still, r#"{"runtime":{}}"#.into()));
    let served = tokio::spawn(binding.serve(service, Duration::from_secs(10), cancel.clone()));
    (address, cancel, served)
}

async fn resolved(model: &ServedModel, route: &str) -> rlmesh::Result<()> {
    model
        .route_setup()
        .unwrap()
        .resolve_adapter(
            route,
            &echo_contract(),
            ResolveOptions {
                execution_horizon: 1,
                ..Default::default()
            },
        )
        .await
        .map(|_| ())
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lost_shared_connection_is_dropped_by_every_holder_and_its_routes_must_resolve_again() {
    let (address, cancel, served) = serve_at("127.0.0.1:0/restarted").await;
    let mut keyless = rlmesh_session::address::Address::participant(&address).unwrap();
    keyless.key = None;
    let keyless = keyless.to_string();

    let mut a = ServedModel::new(keyless.clone(), Duration::from_secs(10));
    let mut b = ServedModel::new(keyless.clone(), Duration::from_secs(10));
    resolved(&a, "a").await.unwrap();
    resolved(&b, "b").await.unwrap();
    a.predict(observation("a")).await.unwrap();
    b.predict(observation("b")).await.unwrap();

    cancel.cancel();
    served.await.unwrap().unwrap();
    let (_, cancel, _served) = serve_at(&keyless).await;

    let lost = a
        .predict(observation("a"))
        .await
        .expect_err("the old server is gone");
    assert!(matches!(lost, rlmesh::Error::Connection(_)), "{lost:?}");
    let dials = model_dials();
    b.describe()
        .await
        .expect("a describe dials the new server, not the lost connection");
    assert_eq!(model_dials(), dials + 1, "one fresh dial");
    let stale = b
        .predict(observation("b"))
        .await
        .expect_err("route b was resolved on the lost connection");
    assert!(
        stale.to_string().contains("resolve the route again"),
        "{stale}"
    );
    resolved(&b, "b").await.unwrap();
    b.predict(observation("b"))
        .await
        .expect("a route resolved again predicts");
    a.on_close().await.unwrap();
    b.on_close().await.unwrap();
    cancel.cancel();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_model_server_that_is_gone_is_not_dialled_to_forget_what_it_held() {
    let (address, cancel, served) = serve_at("127.0.0.1:0/gone").await;
    let mut model = ServedModel::new(address, Duration::from_secs(10));
    resolved(&model, "a").await.unwrap();
    cancel.cancel();
    served.await.unwrap().unwrap();
    let dials = model_dials();
    let gone = model.predict(observation("a")).await;
    assert!(
        matches!(gone, Err(rlmesh::Error::Connection(_))),
        "{gone:?}"
    );
    let routes = model.route_setup().unwrap();
    routes.reset_adapter("a", &["e".into()]).await.unwrap();
    routes.release_adapter("a").await.unwrap();
    model.on_close().await.unwrap();
    assert_eq!(model_dials(), dials);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_shared_connection_answers_while_the_runtime_that_first_dialled_it_sits_idle() {
    let (address, cancel) = serve("idle-first").await;

    let (dialled, dialled_rx) = std::sync::mpsc::channel();
    let (release, released) = std::sync::mpsc::channel::<()>();
    let first = {
        let address = address.clone();
        std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            let model = ServedModel::new(address, Duration::from_secs(10));
            runtime.block_on(model.describe()).unwrap();
            dialled.send(()).unwrap();
            released.recv().unwrap();
            drop(model);
            drop(runtime);
        })
    };
    dialled_rx.recv().unwrap();
    let dials = model_dials();

    let second = ServedModel::new(address, Duration::from_secs(10))
        .with_request_timeout(Duration::from_secs(5));
    let described = tokio::time::timeout(Duration::from_secs(20), second.describe())
        .await
        .expect("the second caller's describe is answered while the first runtime idles");
    assert!(described.is_ok(), "{described:?}");
    assert_eq!(
        model_dials(),
        dials,
        "the second caller shares the first one's connection"
    );

    release.send(()).unwrap();
    first.join().unwrap();
    cancel.cancel();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_short_connect_limit_holds_behind_another_callers_long_dial_of_an_absent_model() {
    let port = rlmesh_session::transport::free_local_tcp_endpoints(1)
        .unwrap()
        .remove(0)
        .rsplit(':')
        .next()
        .unwrap()
        .parse::<u16>()
        .unwrap();
    let address = format!("127.0.0.1:{port}/absent");
    let long = ServedModel::new(address.clone(), Duration::from_secs(60));
    let mut long = Box::pin(long.describe());
    assert!(
        futures::poll!(long.as_mut()).is_pending(),
        "the long caller dials"
    );

    let short = ServedModel::new(address, Duration::from_millis(200));
    let failed = tokio::time::timeout(Duration::from_secs(10), short.describe())
        .await
        .expect("the short limit holds though another caller's dial is still waiting");
    let err = failed.expect_err("no model listens there");
    assert!(
        matches!(err, rlmesh::Error::Timeout(limit, _) if limit == Duration::from_millis(200)),
        "{err:?}"
    );
    assert!(
        futures::poll!(long.as_mut()).is_pending(),
        "the long dial is still waiting"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn callers_waiting_on_one_failed_dial_share_its_failure() {
    let squatter = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = squatter.local_addr().unwrap().port();
    let address = format!("127.0.0.1:{port}/absent");
    let dials = model_dials();
    let first = ServedModel::new(address.clone(), Duration::from_millis(500));
    let mut dialling = Box::pin(first.describe());
    assert!(
        futures::poll!(dialling.as_mut()).is_pending(),
        "the first caller dials"
    );
    let waiters = (0..3).map(|_| {
        let model = ServedModel::new(address.clone(), Duration::from_secs(20));
        tokio::spawn(async move { model.describe().await })
    });
    let waiters: Vec<_> = waiters.collect();
    let _ = dialling.await;
    for waiter in waiters {
        let failed = waiter.await.unwrap();
        assert!(
            !matches!(failed, Ok(_) | Err(rlmesh::Error::Timeout(..))),
            "the first caller's dial's own failure: {failed:?}"
        );
    }
    assert_eq!(model_dials() - dials, 1, "one dial for the four callers");
    drop(squatter);
}
