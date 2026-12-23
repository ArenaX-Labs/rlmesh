//! A served model on the pair channel: what a driver sends to reach it, what either side sends at
//! rest, two drivers at once, and the same evaluation with the model served or called directly.
//! These tests set process environment variables, so they take one lock.

#![allow(clippy::unwrap_used, clippy::expect_used, unsafe_code)]

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use common::echo_contract;
use common::toy::{Steps, Toy, links_to, model};
use rlmesh::binding::model::{
    EpisodeInfo, ModelHandler, ModelObservation, ModelRouteContext, ResolveOptions,
};
use rlmesh::lockstep::pair::IN_PROCESS_WIRE_VAR;
use rlmesh::lockstep::{
    ModelBinding, ModelConnection, ModelServerProbe, ModelService, ServedModel, model_dials,
};
use rlmesh::{EnvServer, EnvServerOptions, ModelServeOptions, RunOptions};
use rlmesh_session::wire::{ModelEpisode, ModelGroup, ModelReply, ModelRequest, ModelResolve};
use rlmesh_spaces::leaves::encode_leaf_slab;
use rlmesh_spaces::{DType, SpaceValue, Tensor};
use tokio_util::sync::CancellationToken;

static ENV: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn set_wire(on: bool) {
    // SAFETY: every test in this binary holds `ENV` while it reads or writes the environment.
    unsafe {
        if on {
            std::env::set_var(IN_PROCESS_WIRE_VAR, "1");
        } else {
            std::env::remove_var(IN_PROCESS_WIRE_VAR);
        }
    }
}

async fn wired() -> tokio::sync::MutexGuard<'static, ()> {
    let held = ENV.lock().await;
    set_wire(true);
    held
}

fn wire(on: bool) -> tokio::sync::MutexGuard<'static, ()> {
    let held = ENV.blocking_lock();
    set_wire(on);
    held
}

#[derive(Clone, Default)]
struct Slow(Arc<AtomicU64>);

impl Slow {
    fn pause(&self, ms: u64) {
        self.0.store(ms, Ordering::SeqCst);
    }
}

#[rlmesh::binding::async_trait]
impl ModelHandler for Slow {
    async fn predict(&mut self, observation: ModelObservation) -> rlmesh::Result<Vec<SpaceValue>> {
        tokio::time::sleep(Duration::from_millis(self.0.load(Ordering::SeqCst))).await;
        observation.decoded_lanes()
    }
}

async fn serve(name: &str, handler: Slow) -> (String, ModelServerProbe, CancellationToken) {
    let binding = ModelBinding::bind(&format!("127.0.0.1:0/{name}"))
        .await
        .unwrap();
    let probe = binding.probe();
    let address = binding.address();
    let cancel = CancellationToken::new();
    let service = Arc::new(ModelService::new(handler, String::new()));
    tokio::spawn(binding.serve(service, Duration::from_secs(10), cancel.clone()));
    (address, probe, cancel)
}

fn row() -> SpaceValue {
    let bytes = [1.0_f32, -1.0]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    SpaceValue::Box(Tensor::from_vec(bytes, vec![2], DType::Float32).unwrap())
}

fn encoded() -> Vec<bytes::Bytes> {
    encode_leaf_slab(
        &[row()],
        echo_contract().observation_space.as_ref().unwrap(),
    )
    .unwrap()
}

fn observation(route: &str) -> ModelObservation {
    ModelObservation {
        observation: Some(encoded()),
        route: ModelRouteContext {
            env_id: route.into(),
            episodes: vec![EpisodeInfo::default()],
            ..ModelRouteContext::default()
        },
        num_envs: 1,
        ..ModelObservation::default()
    }
}

fn predict(route: &str) -> ModelRequest {
    ModelRequest::Predict(vec![ModelGroup {
        route: route.into(),
        episodes: vec![ModelEpisode {
            id: format!("{route}-0"),
            seed: Some(0),
        }],
        observation: encoded(),
        history: Vec::new(),
        step: Some(0),
        starts: Vec::new(),
    }])
}

fn resolve(route: &str) -> ModelRequest {
    ModelRequest::Resolve(ModelResolve {
        route: route.into(),
        contract_json: rlmesh::lockstep::map::contract_to_json(&echo_contract()).to_string(),
        replan_every: 1,
        delivers_history: false,
        reads_advisories: false,
    })
}

async fn resolved(model: ServedModel, route: &str) -> ServedModel {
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
        .unwrap();
    model
}

#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cold_driver_reaches_its_first_predict_with_one_link_one_handshake_and_one_hello() {
    let _wire = wired().await;
    let (address, probe, cancel) = serve("count", Slow::default()).await;
    let port = probe.port().unwrap();
    assert_eq!(probe.stats().unwrap(), Default::default());
    assert_eq!(links_to(port), 0);
    let dials = model_dials();

    let mut model = resolved(ServedModel::new(address, Duration::from_secs(10)), "a").await;
    let stats = probe.stats().unwrap();
    assert_eq!(model_dials(), dials + 1, "one dial");
    assert_eq!(links_to(port), 1, "one link");
    assert_eq!(stats.handshakes, 1, "one handshake exchange");
    assert_eq!(stats.requests, 2, "the hello and the resolve: {stats:?}");
    assert_eq!(probe.live().len(), 1);

    assert_eq!(model.predict(observation("a")).await.unwrap(), vec![row()]);
    let stats = probe.stats().unwrap();
    assert_eq!(stats.handshakes, 1);
    assert_eq!(stats.requests, 3, "then the predict: {stats:?}");
    assert_eq!(
        probe.counts().requests,
        2,
        "the model ran the resolve and the predict"
    );
    assert_eq!(links_to(port), 1);
    assert_eq!(model_dials(), dials + 1);
    model.on_close().await.unwrap();
    cancel.cancel();
}

#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_drivers_use_one_model_on_their_own_connections_and_one_failing_leaves_the_other() {
    let _wire = wired().await;
    let slow = Slow::default();
    slow.pause(400);
    let (address, probe, cancel) = serve("shared", slow).await;
    let port = probe.port().unwrap();
    let a = ModelConnection::connect(&address, "driver-a", Duration::from_secs(10))
        .await
        .unwrap();
    let b = ModelConnection::connect(&address, "driver-b", Duration::from_secs(10))
        .await
        .unwrap();
    assert_eq!(probe.live().len(), 2, "two connections");
    assert_eq!(links_to(port), 2, "two links");
    a.link.call(resolve("a"), None).await.unwrap();
    b.link.call(resolve("b"), None).await.unwrap();

    let b_link = b.link.clone();
    let b_predict = tokio::spawn(async move { b_link.call(predict("b"), None).await });
    let (reply, _) = a.link.call(predict("unresolved"), None).await.unwrap();
    let ModelReply::Predicted(outcomes) = reply else {
        panic!("{reply:?}")
    };
    assert!(outcomes[0].is_err(), "a's predict fails: {outcomes:?}");

    let a_link = a.link.clone();
    let a_predict = tokio::spawn(async move { a_link.call(predict("a"), None).await });
    tokio::time::sleep(Duration::from_millis(100)).await;
    a_predict.abort();
    a.close().await;

    let (reply, _) = b_predict.await.unwrap().unwrap();
    assert!(
        matches!(&reply, ModelReply::Predicted(o) if o[0].is_ok()),
        "{reply:?}"
    );
    let started = Instant::now();
    while probe.live().len() != 1 && started.elapsed() < Duration::from_secs(2) {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(probe.live().len(), 1, "a's connection ended, b's stayed");
    let (reply, _) = b.link.call(predict("b"), None).await.unwrap();
    assert!(
        matches!(&reply, ModelReply::Predicted(o) if o[0].is_ok()),
        "{reply:?}"
    );
    b.close().await;
    cancel.cancel();
}

#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_served_model_rests_silent_and_a_slow_predict_keeps_its_connection_until_its_deadline() {
    let _wire = wired().await;
    let slow = Slow::default();
    let (address, probe, cancel) = serve("quiet", slow.clone()).await;
    let port = probe.port().unwrap();
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(
        probe.stats().unwrap(),
        Default::default(),
        "a model with no driver hears and sends nothing"
    );
    assert_eq!(links_to(port), 0);

    let mut model = resolved(
        ServedModel::new(address.clone(), Duration::from_secs(10)),
        "a",
    )
    .await;
    let live = probe.live();
    let before = probe.stats().unwrap();
    // Longer than a quarter of the idle timeout (30 s), when the first working notice is due.
    slow.pause(9_000);
    let started = Instant::now();
    assert_eq!(model.predict(observation("a")).await.unwrap(), vec![row()]);
    assert!(started.elapsed() >= Duration::from_secs(9));
    let after = probe.stats().unwrap();
    assert_eq!(after.handshakes, before.handshakes, "the same connection");
    assert_eq!(probe.live(), live, "the same connection");
    assert!(
        after.replies >= before.replies + 2,
        "a working notice and the answer: {before:?} then {after:?}"
    );
    model.on_close().await.unwrap();

    slow.pause(5_000);
    let mut bounded = resolved(
        ServedModel::new(address, Duration::from_secs(10))
            .with_request_timeout(Duration::from_secs(1)),
        "b",
    )
    .await;
    let started = Instant::now();
    let err = bounded.predict(observation("b")).await.unwrap_err();
    let waited = started.elapsed();
    assert!(matches!(err, rlmesh::Error::Timeout(..)), "{err}");
    assert!(
        (Duration::from_secs(1)..Duration::from_secs(5)).contains(&waited),
        "ended by its 1 s timeout, before the 5 s predict: {waited:?}"
    );
    bounded.on_close().await.unwrap();
    cancel.cancel();
}

const SEEDS: [i64; 4] = [3, 11, 4, 8];

struct Ran {
    rows: Vec<String>,
    episodes: Vec<String>,
}

fn ran(run: impl FnOnce(RunOptions<'_>) -> rlmesh::RunResult) -> Ran {
    let mut steps = Steps::default();
    let result = run(RunOptions {
        seeds: Some(SEEDS.to_vec()),
        hooks: Some(&mut steps),
        ..Default::default()
    });
    Ran {
        rows: steps.rows,
        episodes: result
            .episodes
            .iter()
            .map(|e| {
                format!(
                    "{} {:?} {} {} {} {} {:?} {:?}",
                    e.index,
                    e.seed,
                    e.steps,
                    e.reward,
                    e.terminated,
                    e.truncated,
                    e.success,
                    e.trial
                )
            })
            .collect(),
    }
}

struct ServedPolicy {
    address: String,
    cancel: rlmesh::ext::CancelToken,
    thread: std::thread::JoinHandle<rlmesh::Result<()>>,
}

fn serve_policy() -> ServedPolicy {
    let base =
        rlmesh_session::transport::free_local_base(std::net::Ipv4Addr::LOCALHOST.into()).unwrap();
    let address = format!("{base}/policy");
    let cancel = rlmesh::ext::CancelToken::new();
    let thread = {
        let (address, cancel) = (address.clone(), cancel.clone());
        std::thread::spawn(move || {
            model().serve(
                &address,
                ModelServeOptions {
                    cancel: Some(cancel),
                    ..Default::default()
                },
            )
        })
    };
    ServedPolicy {
        address,
        cancel,
        thread,
    }
}

impl ServedPolicy {
    fn remote(&self) -> rlmesh::RemoteModel {
        rlmesh::RemoteModel::new(
            rlmesh::RemoteModelOptions::default()
                .address(&self.address)
                .connect_timeout(Duration::from_secs(20)),
        )
        .unwrap()
    }

    fn stop(self) {
        self.cancel.cancel();
        assert_eq!(self.thread.join().unwrap(), Err(rlmesh::Error::Cancelled));
    }
}

#[test]
fn a_default_run_of_a_served_model_dials_it_once_through_its_first_predict() {
    let _wire = wire(true);
    let served = serve_policy();
    let remote = served.remote();
    let dials = model_dials();
    let ran = ran(|options| rlmesh::run(&remote, &mut Toy::new(), options).unwrap());
    assert!(!ran.rows.is_empty(), "the run predicted");
    assert_eq!(
        model_dials() - dials,
        1,
        "the horizon's describe and the run share one connection"
    );
    drop(remote);
    served.stop();
}

#[test]
fn one_seeded_evaluation_is_the_same_with_the_model_served_on_the_pair_or_called_directly() {
    let held = wire(false);
    let dials = model_dials();
    let direct = ran(|options| model().run(&mut Toy::new(), options).unwrap());
    assert_eq!(
        model_dials(),
        dials,
        "a model in this process is never dialled"
    );
    drop(held);

    let _wire = wire(true);
    let served = serve_policy();
    let remote = served.remote();
    let local_env = ran(|options| rlmesh::run(&remote, &mut Toy::new(), options).unwrap());
    let server = EnvServer::new(
        Toy::new(),
        EnvServerOptions {
            address: Some("127.0.0.1:0/toy".into()),
            ..Default::default()
        },
    )
    .unwrap();
    server.start().unwrap();
    let served_env = ran(|options| rlmesh::run(&remote, server.address(), options).unwrap());
    server.shutdown().unwrap();
    assert!(model_dials() > dials, "the served model was dialled");
    drop(remote);
    served.stop();

    assert_eq!(direct.episodes.len(), SEEDS.len());
    assert!(direct.rows.len() > SEEDS.len() * 3, "{:?}", direct.rows);
    for (name, other) in [
        ("a served model and an env in this process", &local_env),
        ("a served model and a served env", &served_env),
    ] {
        assert_eq!(direct.episodes, other.episodes, "episodes with {name}");
        assert_eq!(direct.rows, other.rows, "steps with {name}");
    }
}

/// Drivers in one process share a connection to a served model only under the same pair
/// policy, and an address spelled with an ignored extension shares it with the plain one.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn drivers_share_a_model_connection_only_under_one_policy_whatever_ignored_extension() {
    let _wire = wired().await;
    let (address, probe, cancel) = serve("shared", Slow::default()).await;
    let extended = address.replacen("/shared", ".naa/shared", 1);
    assert_ne!(extended, address);
    let dials = model_dials();
    let classical = rlmesh::PairSuites::parse("classical").unwrap();
    let mut models = Vec::new();
    let dial = |address: &String, suites: Option<rlmesh::PairSuites>, override_: bool| {
        ServedModel::new(address.clone(), Duration::from_secs(10)).with_suites(suites, override_)
    };
    for model in [
        dial(&address, None, false),
        dial(&extended, None, false),
        dial(&address, Some(classical.clone()), false),
    ] {
        models.push(resolved(model, &format!("r{}", models.len())).await);
    }
    assert_eq!(
        model_dials(),
        dials + 1,
        "one server, one policy: an ignored extension and an explicit classical list that \
         resolves as the default share the connection"
    );
    for model in [
        dial(&address, Some(classical.clone()), true),
        dial(&extended, Some(classical), true),
    ] {
        models.push(resolved(model, &format!("r{}", models.len())).await);
    }
    assert_eq!(
        model_dials(),
        dials + 2,
        "another override, another connection"
    );
    assert_eq!(probe.live().len(), 2);
    for mut model in models {
        model.on_close().await.unwrap();
    }
    cancel.cancel();
}

/// A served model's describe answer states the suites its listener enforces, from its options,
/// not what the environment would give a server started without them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_served_models_describe_states_the_suites_its_listener_enforces() {
    let _wire = wired().await;
    // SAFETY: every test in this binary holds `ENV` while it reads or writes the environment.
    unsafe { std::env::set_var("RLMESH_PAIR_SUITES", "quantum") };
    assert_eq!(
        rlmesh::pair_suites(),
        Vec::<&str>::new(),
        "unbound: nothing to serve"
    );
    let serve = rlmesh::ServeOptions {
        suites: Some(rlmesh::PairSuites::parse("classical").unwrap()),
        ..rlmesh::ServeOptions::default()
    };
    let binding = ModelBinding::bind_with("127.0.0.1:0/described", &serve).await;
    // SAFETY: as above.
    unsafe { std::env::remove_var("RLMESH_PAIR_SUITES") };
    let binding = binding.unwrap();
    let address = binding.address();
    let cancel = CancellationToken::new();
    let service = Arc::new(ModelService::new(
        Slow::default(),
        r#"{"runtime":{"pair_suites":["stale"]}}"#.into(),
    ));
    tokio::spawn(binding.serve(service, Duration::from_secs(10), cancel.clone()));
    let mut model = ServedModel::new(address, Duration::from_secs(10));
    let described: serde_json::Value =
        serde_json::from_str(&model.describe().await.unwrap()).unwrap();
    assert_eq!(
        described["runtime"]["pair_suites"],
        serde_json::json!(["classical"])
    );
    model.on_close().await.unwrap();
    cancel.cancel();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_served_model_whose_describe_fails_against_a_chunking_env_leaves_no_route() {
    let _wire = wired().await;
    let binding = ModelBinding::bind("127.0.0.1:0/broken").await.unwrap();
    let probe = binding.probe();
    let address = binding.address();
    let cancel = CancellationToken::new();
    let service = Arc::new(ModelService::new(Slow::default(), "not json".to_string()));
    tokio::spawn(binding.serve(service, Duration::from_secs(10), cancel.clone()));
    let mut chunking = echo_contract();
    chunking.metadata = Some(
        [(
            rlmesh::ENV_CHUNK_KEY.to_string(),
            rlmesh_spaces::meta::MetaValue::Int(4),
        )]
        .into_iter()
        .collect(),
    );
    let model = ServedModel::new(address, Duration::from_secs(10));
    let refused = model
        .route_setup()
        .unwrap()
        .resolve_adapter(
            "a",
            &chunking,
            ResolveOptions {
                execution_horizon: 4,
                ..Default::default()
            },
        )
        .await;
    assert!(refused.is_err(), "the describe is not JSON");
    assert_eq!(
        probe.counts().requests,
        1,
        "the model answered the describe and never resolved the route"
    );
    cancel.cancel();
}
