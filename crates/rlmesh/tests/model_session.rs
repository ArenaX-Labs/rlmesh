#![allow(clippy::unwrap_used)]

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::echo_contract;
use rlmesh::binding::model::{ModelHandler, ModelObservation, PredictFrames};
use rlmesh::lockstep::map::contract_to_json;
use rlmesh::lockstep::{ModelBinding, ModelConnection, ModelService};
use rlmesh_session::wire::{ModelEpisode, ModelGroup, ModelReply, ModelRequest, ModelResolve};
use rlmesh_spaces::leaves::{decode_leaf_slab, encode_leaf_slab};
use rlmesh_spaces::{DType, EnvContract, SpaceValue, Tensor};

struct Echo;

fn plus(value: &SpaceValue, n: f32) -> SpaceValue {
    let SpaceValue::Box(t) = value else {
        panic!("a box")
    };
    let data: Vec<f32> = t
        .to_contiguous_bytes()
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()) + n)
        .collect();
    let bytes = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    SpaceValue::Box(Tensor::from_vec(bytes, vec![2], DType::Float32).unwrap())
}

#[rlmesh::binding::async_trait]
impl ModelHandler for Echo {
    async fn predict(&mut self, observation: ModelObservation) -> rlmesh::Result<Vec<SpaceValue>> {
        observation.decoded_lanes()
    }

    async fn predict_chunked(
        &mut self,
        observation: ModelObservation,
    ) -> rlmesh::Result<PredictFrames> {
        let lanes = observation.decoded_lanes()?;
        Ok(PredictFrames {
            replay: (1..3)
                .map(|n| lanes.iter().map(|v| plus(v, n as f32)).collect())
                .collect(),
            actions: lanes,
        })
    }
}

fn value(v: f32) -> SpaceValue {
    let bytes = [v, -v].iter().flat_map(|x| x.to_le_bytes()).collect();
    SpaceValue::Box(Tensor::from_vec(bytes, vec![2], DType::Float32).unwrap())
}

fn group(route: &str, values: &[f32]) -> ModelGroup {
    let rows: Vec<SpaceValue> = values.iter().map(|v| value(*v)).collect();
    ModelGroup {
        route: route.into(),
        episodes: (0..rows.len())
            .map(|i| ModelEpisode {
                id: format!("{route}-{i}"),
                seed: Some(i as i64),
            })
            .collect(),
        observation: encode_leaf_slab(&rows, echo_contract().observation_space.as_ref().unwrap())
            .unwrap(),
        history: Vec::new(),
        step: Some(0),
    }
}

fn resolve(route: &str, horizon: u32) -> ModelRequest {
    ModelRequest::Resolve(ModelResolve {
        route: route.into(),
        contract_json: contract_to_json(&echo_contract()).to_string(),
        execution_horizon: horizon,
        delivers_history: false,
        reads_advisories: false,
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_served_model_answers_each_group_of_a_predict_with_its_own_outcome() {
    let binding = ModelBinding::bind(":0/echo").await.unwrap();
    let address = binding.address();
    let cancel = tokio_util::sync::CancellationToken::new();
    let service = Arc::new(ModelService::new(Echo, "{\"kind\":\"model\"}".into()));
    let served = tokio::spawn(binding.serve(service, Duration::from_secs(10), cancel.clone()));
    let model = ModelConnection::connect(&address, "driver", Duration::from_secs(10))
        .await
        .unwrap();
    let call = |request: ModelRequest| {
        let link = &model.link;
        async move { link.call(request, None).await.unwrap().0 }
    };

    assert_eq!(
        call(ModelRequest::Describe).await,
        ModelReply::Described("{\"kind\":\"model\"}".into())
    );
    assert!(matches!(
        call(resolve("a", 3)).await,
        ModelReply::Resolved(_)
    ));
    let ModelReply::Predicted(outcomes) = call(ModelRequest::Predict(vec![
        group("a", &[1.0, 2.0]),
        group("b", &[3.0]),
    ]))
    .await
    else {
        panic!("a predict reply")
    };
    let space = echo_contract().action_space.unwrap();
    let frames = outcomes[0].as_ref().unwrap();
    assert_eq!(frames.len(), 3, "frame 0 and two replay frames");
    assert_eq!(
        decode_leaf_slab(&frames[0], &space, 2).unwrap(),
        vec![value(1.0), value(2.0)]
    );
    assert_eq!(
        decode_leaf_slab(&frames[2], &space, 2).unwrap(),
        vec![plus(&value(1.0), 2.0), plus(&value(2.0), 2.0)]
    );
    let fault = outcomes[1].as_ref().unwrap_err();
    assert!(
        fault.message.contains("\"b\" was not resolved"),
        "{fault:?}"
    );

    let (_, timing) = model
        .link
        .call(ModelRequest::Predict(vec![group("a", &[1.0])]), None)
        .await
        .unwrap();
    let timing = timing.expect("a predict is timed");
    assert!(
        timing.total_ns.is_some() && timing.user_ns.is_some(),
        "{timing:?}"
    );
    assert!(timing.total_ns >= timing.user_ns, "{timing:?}");
    assert_eq!(timing.in_flight, Some(1));

    assert_eq!(
        call(ModelRequest::Reset {
            route: "a".into(),
            episode_ids: vec!["a-0".into()],
        })
        .await,
        ModelReply::Done
    );
    assert_eq!(
        call(ModelRequest::Release { route: "a".into() }).await,
        ModelReply::Done
    );
    let ModelReply::Predicted(outcomes) =
        call(ModelRequest::Predict(vec![group("a", &[1.0])])).await
    else {
        panic!("a predict reply")
    };
    assert!(outcomes[0].is_err());

    model.close().await;
    cancel.cancel();
    served.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_served_model_is_a_handler_a_driver_drives_like_a_local_one() {
    use rlmesh::binding::model::{EpisodeInfo, ModelRouteContext, ResolveOptions};
    use rlmesh::lockstep::ServedModel;

    let binding = ModelBinding::bind(":0/echo").await.unwrap();
    let address = binding.address();
    let cancel = tokio_util::sync::CancellationToken::new();
    let service = Arc::new(ModelService::new(Echo, String::new()));
    let served = tokio::spawn(binding.serve(service, Duration::from_secs(10), cancel.clone()));

    let mut model = ServedModel::new(address, Duration::from_secs(10));
    let routes = model.route_setup().unwrap();
    routes
        .resolve_adapter(
            "a",
            &echo_contract(),
            ResolveOptions {
                execution_horizon: 3,
                delivers_history: false,
            },
        )
        .await
        .unwrap();
    let group = group("a", &[1.0, 2.0]);
    let observation = ModelObservation {
        observation: Some(group.observation),
        route: ModelRouteContext {
            env_id: "a".into(),
            episodes: vec![EpisodeInfo::default(), EpisodeInfo::default()],
            ..ModelRouteContext::default()
        },
        num_envs: 2,
        ..ModelObservation::default()
    };
    let frames = model.predict_chunked(observation).await.unwrap();
    assert_eq!(frames.actions, vec![value(1.0), value(2.0)]);
    assert_eq!(frames.replay.len(), 2);
    let unknown = ModelObservation {
        route: ModelRouteContext {
            env_id: "b".into(),
            episodes: vec![EpisodeInfo::default()],
            ..ModelRouteContext::default()
        },
        num_envs: 1,
        ..ModelObservation::default()
    };
    let err = model.predict(unknown).await.unwrap_err();
    assert!(err.to_string().contains("\"b\" was not resolved"), "{err}");

    model.on_close().await.unwrap();
    cancel.cancel();
    served.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_served_model_runs_no_invitation_into_a_session() {
    let binding = ModelBinding::bind(":0/echo").await.unwrap();
    let address = binding.address();
    let probe = binding.probe();
    let cancel = tokio_util::sync::CancellationToken::new();
    let service = Arc::new(ModelService::new(Echo, String::new()));
    let served = tokio::spawn(binding.serve(service, Duration::from_secs(10), cancel.clone()));
    let model = ModelConnection::connect(&address, "driver", Duration::from_secs(10))
        .await
        .unwrap();

    for request in [
        ModelRequest::Join {
            session: "127.0.0.1:1/run".into(),
        },
        ModelRequest::Leave {
            session: "127.0.0.1:1/run".into(),
        },
    ] {
        let err = model.link.call(request, None).await.unwrap_err();
        assert!(err.to_string().contains("joins no session"), "{err}");
    }
    assert_eq!(probe.counts().requests, 0, "the model ran an invitation");
    assert!(matches!(
        model
            .link
            .call(ModelRequest::Describe, None)
            .await
            .unwrap()
            .0,
        ModelReply::Described(_)
    ));

    model.close().await;
    cancel.cancel();
    served.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_served_models_declared_edition_reaches_its_driver_through_describe() {
    use rlmesh::lockstep::ServedModel;

    let binding = ModelBinding::bind(":0/echo").await.unwrap();
    let address = binding.address();
    let cancel = tokio_util::sync::CancellationToken::new();
    let declared = rlmesh::current_workflow_edition();
    let service = Arc::new(
        ModelService::new(Echo, String::new())
            .declaring(Some(declared))
            .unwrap(),
    );
    let served = tokio::spawn(binding.serve(service, Duration::from_secs(10), cancel.clone()));
    let mut model = ServedModel::new(address, Duration::from_secs(10));

    assert_eq!(
        model.workflow_edition().await.unwrap().as_deref(),
        Some(declared)
    );

    model.on_close().await.unwrap();
    cancel.cancel();
    served.await.unwrap().unwrap();
}

#[test]
fn a_served_model_whose_declaration_and_envelope_disagree_is_refused() {
    let declared = rlmesh::current_workflow_edition();
    let envelope = serde_json::json!({"runtime": {"workflow_edition": "2025.01"}}).to_string();
    let refused = ModelService::new(Echo, envelope.clone()).declaring(Some(declared));
    let Err(err) = refused else {
        panic!("a conflicting declaration is refused");
    };
    assert!(err.to_string().contains("2025.01"), "{err}");
    assert!(
        ModelService::new(Echo, envelope)
            .declaring(Some("2025.01"))
            .is_ok(),
        "an envelope that agrees is kept"
    );
}

fn reserve_session_port() -> (u16, tokio::net::TcpSocket) {
    let socket = tokio::net::TcpSocket::new_v4().unwrap();
    socket.set_reuseaddr(true).unwrap();
    socket.bind(([127, 0, 0, 1], 0).into()).unwrap();
    (socket.local_addr().unwrap().port(), socket)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_driver_waits_for_a_model_not_up_yet_and_never_hosts_its_session() {
    let (port, reserved) = reserve_session_port();
    let address = format!("127.0.0.1:{port}/echo");
    let connecting = tokio::spawn({
        let address = address.clone();
        async move { ModelConnection::connect(&address, "driver", Duration::from_secs(10)).await }
    });
    tokio::time::sleep(Duration::from_millis(300)).await;
    let listening = std::net::TcpStream::connect(("127.0.0.1", port)).is_ok();
    assert!(!listening, "the driver hosted the model's session");

    let binding = ModelBinding::bind(&address).await.unwrap();
    drop(reserved);
    let cancel = tokio_util::sync::CancellationToken::new();
    let service = Arc::new(ModelService::new(Echo, String::new()));
    let served = tokio::spawn(binding.serve(service, Duration::from_secs(10), cancel.clone()));
    let first = connecting.await.unwrap().unwrap();
    first.close().await;
    let again = ModelConnection::connect(&address, "driver", Duration::from_secs(10))
        .await
        .unwrap();
    again.close().await;
    cancel.cancel();
    served.await.unwrap().unwrap();
}

#[derive(Clone, Default)]
struct Fused(Arc<std::sync::Mutex<Vec<usize>>>);

impl Fused {
    fn calls(&self) -> Vec<usize> {
        self.0.lock().unwrap().clone()
    }
}

#[rlmesh::binding::async_trait]
impl ModelHandler for Fused {
    async fn predict(&mut self, observation: ModelObservation) -> rlmesh::Result<Vec<SpaceValue>> {
        observation.decoded_lanes()
    }

    async fn predict_grouped(
        &mut self,
        observations: Vec<ModelObservation>,
    ) -> Vec<rlmesh::Result<PredictFrames>> {
        self.0.lock().unwrap().push(observations.len());
        observations
            .into_iter()
            .map(|observation| {
                let lanes = observation.decoded_lanes()?;
                Ok(PredictFrames {
                    actions: lanes,
                    replay: Vec::new(),
                })
            })
            .collect()
    }

    fn fuses_groups(&self) -> bool {
        true
    }
}

fn batched<H: ModelHandler + 'static>(
    handler: H,
    options: rlmesh::BatchOptions,
) -> Arc<ModelService<H>> {
    Arc::new(
        ModelService::new(handler, String::new())
            .batching(options)
            .unwrap(),
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn predicts_from_several_drivers_coalesce_into_one_handler_call() {
    use rlmesh::binding::model::{EpisodeInfo, ModelRouteContext, ResolveOptions};
    use rlmesh::lockstep::ServedModel;

    let records = tempfile::tempdir().unwrap();
    let path = records.path().join("batches.jsonl");
    let binding = ModelBinding::bind(":0/fused").await.unwrap();
    let address = binding.address();
    let cancel = tokio_util::sync::CancellationToken::new();
    let fused = Fused::default();
    let service = batched(
        fused.clone(),
        rlmesh::BatchOptions {
            batch_window_ms: 500,
            batch_records: Some(path.clone()),
            ..Default::default()
        },
    );
    let served = tokio::spawn(binding.serve(service, Duration::from_secs(10), cancel.clone()));

    let mut drivers = Vec::new();
    for route in ["a", "b"] {
        let model = ServedModel::new(address.clone(), Duration::from_secs(10));
        model
            .route_setup()
            .unwrap()
            .resolve_adapter(
                route,
                &echo_contract(),
                ResolveOptions {
                    execution_horizon: 1,
                    delivers_history: false,
                },
            )
            .await
            .unwrap();
        drivers.push((route, model));
    }
    let predicts = drivers.into_iter().map(|(route, mut model)| {
        tokio::spawn(async move {
            let observation = ModelObservation {
                observation: Some(group(route, &[1.0]).observation),
                route: ModelRouteContext {
                    env_id: route.into(),
                    episodes: vec![EpisodeInfo::default()],
                    ..ModelRouteContext::default()
                },
                num_envs: 1,
                ..ModelObservation::default()
            };
            let actions = model.predict(observation).await;
            model.on_close().await.unwrap();
            actions
        })
    });
    for predict in predicts.collect::<Vec<_>>() {
        assert_eq!(predict.await.unwrap().unwrap(), vec![value(1.0)]);
    }
    assert_eq!(fused.calls(), vec![2], "one handler call for both drivers");

    cancel.cancel();
    served.await.unwrap().unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let records: Vec<serde_json::Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(records.len(), 1, "{text}");
    let record = records[0].as_object().unwrap();
    let mut keys: Vec<&str> = record.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        [
            "at",
            "componentId",
            "endpoint",
            "endpointTotalMs",
            "fill",
            "forwardWallMs",
            "inFlightAtDispatch",
            "maxSize",
            "ok",
            "queueWaitMs",
            "size"
        ]
    );
    assert_eq!(record["size"], 2);
    let key = address
        .split_once('#')
        .unwrap()
        .1
        .split('/')
        .next()
        .unwrap();
    assert!(key.len() > 16, "{address}");
    assert!(
        !text.contains(key),
        "the invite's key is in a batch record: {text}"
    );
    assert_eq!(
        record["endpoint"],
        rlmesh_session::address::redact(&address).as_str()
    );
    assert_eq!(record["componentId"], "fused");
    assert_eq!(record["ok"], true);
    assert!(record["queueWaitMs"]["max"].as_f64().unwrap() > 0.0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn predicts_from_two_connections_coalesce_into_one_handler_call() {
    let binding = ModelBinding::bind(":0/fused2").await.unwrap();
    let probe = binding.probe();
    let address = binding.address();
    let cancel = tokio_util::sync::CancellationToken::new();
    let fused = Fused::default();
    let service = batched(
        fused.clone(),
        rlmesh::BatchOptions {
            batch_window_ms: 500,
            ..Default::default()
        },
    );
    let served = tokio::spawn(binding.serve(service, Duration::from_secs(10), cancel.clone()));

    let mut connections = Vec::new();
    for (route, driver) in [("a", "driver-a"), ("b", "driver-b")] {
        let connection = ModelConnection::connect(&address, driver, Duration::from_secs(10))
            .await
            .unwrap();
        connection.link.call(resolve(route, 1), None).await.unwrap();
        connections.push((route, connection));
    }
    assert_eq!(probe.live().len(), 2, "two connections");
    let predicts = connections.iter().map(|(route, connection)| {
        let link = connection.link.clone();
        let seen = if *route == "a" { 1.0 } else { 2.0 };
        let request = ModelRequest::Predict(vec![group(route, &[seen])]);
        tokio::spawn(async move { (seen, link.call(request, None).await.unwrap().0) })
    });
    let space = echo_contract().action_space.unwrap();
    for predict in predicts.collect::<Vec<_>>() {
        let (seen, reply) = predict.await.unwrap();
        let ModelReply::Predicted(outcomes) = reply else {
            panic!("a predict: {reply:?}");
        };
        let frames = outcomes.into_iter().next().unwrap().unwrap();
        assert_eq!(
            decode_leaf_slab(&frames[0], &space, 1).unwrap(),
            vec![value(seen)],
            "each connection gets its own action"
        );
    }
    assert_eq!(
        fused.calls(),
        vec![2],
        "one handler call for both connections"
    );
    for (_, connection) in connections {
        connection.close().await;
    }
    cancel.cancel();
    served.await.unwrap().unwrap();
}

#[derive(Default)]
struct Proxy(Option<rlmesh::binding::env::EndpointPhases>);

#[rlmesh::binding::async_trait]
impl ModelHandler for Proxy {
    async fn predict(&mut self, observation: ModelObservation) -> rlmesh::Result<Vec<SpaceValue>> {
        tokio::time::sleep(Duration::from_millis(100)).await;
        let lanes = observation.decoded_lanes()?;
        let SpaceValue::Box(t) = &lanes[0] else {
            panic!("a box")
        };
        let v = f32::from_le_bytes(t.to_contiguous_bytes()[..4].try_into().unwrap()) as u64;
        let ms = 1_000_000 * v;
        self.0 = (v > 0).then(|| rlmesh::binding::env::EndpointPhases {
            decode_ns: ms,
            user_ns: 3 * ms,
            encode_ns: 2 * ms,
            queue_ns: ms,
            ..Default::default()
        });
        Ok(lanes)
    }

    fn take_endpoint_timing(
        &mut self,
    ) -> Option<(Option<u64>, rlmesh::binding::env::EndpointPhases)> {
        self.0.take().map(|phases| (Some(4_000_000), phases))
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_proxied_model_reports_its_backends_phases_not_the_hop() {
    let binding = ModelBinding::bind(":0/proxy").await.unwrap();
    let address = binding.address();
    let cancel = tokio_util::sync::CancellationToken::new();
    let service = Arc::new(ModelService::new(Proxy::default(), String::new()));
    let served = tokio::spawn(binding.serve(service, Duration::from_secs(10), cancel.clone()));
    let model = ModelConnection::connect(&address, "driver", Duration::from_secs(10))
        .await
        .unwrap();
    for route in ["a", "b", "c"] {
        model.link.call(resolve(route, 1), None).await.unwrap();
    }
    let predict = |route: &'static str, v: f32| {
        let link = &model.link;
        async move {
            link.call(ModelRequest::Predict(vec![group(route, &[v])]), None)
                .await
                .unwrap()
        }
    };
    let (a, b, c) = tokio::join!(predict("a", 1.0), predict("b", 2.0), predict("c", 0.0));
    const MS: u64 = 1_000_000;
    for (v, (reply, timing)) in [(1, a), (2, b), (0, c)] {
        assert!(matches!(reply, ModelReply::Predicted(o) if o[0].is_ok()));
        let timing = timing.expect("a predict is timed");
        assert!(timing.total_ns >= Some(100 * MS), "{v}: {timing:?}");
        if v == 0 {
            assert!(timing.user_ns >= Some(100 * MS), "{v}: {timing:?}");
            continue;
        }
        assert_eq!(timing.user_ns, Some(3 * v * MS), "{v}: {timing:?}");
        let adds = |got: Option<u64>, backend: u64| got.is_some_and(|got| got >= backend);
        assert!(
            adds(timing.decode_ns, v * MS)
                && adds(timing.encode_ns, 2 * v * MS)
                && adds(timing.queue_ns, v * MS),
            "{v}: {timing:?}"
        );
        assert!(
            timing.decode_ns < Some(v * MS + 50 * MS)
                && timing.encode_ns < Some(2 * v * MS + 50 * MS),
            "{v}: {timing:?}"
        );
    }
    model.close().await;
    cancel.cancel();
    served.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn drivers_on_one_model_at_once_each_get_their_own_connection_and_answers() {
    let binding = ModelBinding::bind(":0/echo").await.unwrap();
    let address = binding.address();
    let probe = binding.probe();
    let cancel = tokio_util::sync::CancellationToken::new();
    let handler = Fused::default();
    let service = Arc::new(ModelService::new(handler.clone(), String::new()));
    let served = tokio::spawn(binding.serve(service, Duration::from_secs(2), cancel.clone()));

    let dials = (0..4).map(|i| {
        let address = address.clone();
        tokio::spawn(async move {
            ModelConnection::connect(&address, &format!("driver-{i}"), Duration::from_secs(5))
                .await
                .unwrap()
        })
    });
    let mut drivers = Vec::new();
    for dial in dials.collect::<Vec<_>>() {
        drivers.push(dial.await.unwrap());
    }
    assert_eq!(probe.live().len(), 4, "one connection per driver");
    let link = &drivers[0].link;
    link.call(resolve("a", 1), None).await.unwrap();
    let (reply, _) = link
        .call(ModelRequest::Predict(vec![group("a", &[1.0])]), None)
        .await
        .unwrap();
    assert!(matches!(reply, ModelReply::Predicted(_)), "{reply:?}");
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(handler.calls(), [1]);

    for driver in drivers {
        driver.close().await;
    }
    cancel.cancel();
    served.await.unwrap().unwrap();
}

type CloseFn = Arc<
    dyn Fn() -> std::pin::Pin<Box<dyn std::future::Future<Output = rlmesh::Result<()>> + Send>>
        + Send
        + Sync,
>;

#[derive(Clone)]
struct Held {
    log: Arc<std::sync::Mutex<Vec<&'static str>>>,
    started: Arc<tokio::sync::Notify>,
    go: Arc<tokio::sync::Semaphore>,
    fuses: bool,
    close_in: Option<&'static str>,
    close: Arc<std::sync::OnceLock<CloseFn>>,
    releases_fail: bool,
}

impl Held {
    fn new(fuses: bool) -> Self {
        Self {
            log: Arc::default(),
            started: Arc::default(),
            go: Arc::new(tokio::sync::Semaphore::new(0)),
            fuses,
            close_in: None,
            close: Arc::default(),
            releases_fail: false,
        }
    }

    fn log(&self) -> Vec<&'static str> {
        self.log.lock().unwrap().clone()
    }

    async fn close_from(&self, callback: &str) {
        if self.close_in == Some(callback) {
            let asked = std::time::Instant::now();
            let closed = (self.close.get().unwrap())().await;
            self.log.lock().unwrap().push(match closed {
                Ok(()) => "closed",
                Err(rlmesh::Error::Timeout(..)) if asked.elapsed() < Duration::from_secs(2) => {
                    "close timed out"
                }
                Err(_) => "close failed",
            });
        }
    }
}

#[rlmesh::binding::async_trait]
impl ModelHandler for Held {
    async fn predict(&mut self, observation: ModelObservation) -> rlmesh::Result<Vec<SpaceValue>> {
        let lanes = observation.decoded_lanes()?;
        assert!(!lanes.contains(&value(-1.0)), "the handler panicked");
        self.log.lock().unwrap().push("start");
        self.close_from("predict").await;
        let (log, started, go) = (self.log.clone(), self.started.clone(), self.go.clone());
        tokio::task::spawn_blocking(move || {
            started.notify_one();
            let go = tokio::time::timeout(Duration::from_secs(10), go.acquire());
            let handle = tokio::runtime::Handle::current();
            handle.block_on(go).unwrap().unwrap().forget();
            log.lock().unwrap().push("end");
        })
        .await
        .unwrap();
        Ok(lanes)
    }

    fn fuses_groups(&self) -> bool {
        self.fuses
    }

    fn route_setup(&self) -> Option<Arc<dyn rlmesh::binding::model::ModelRouteSetup>> {
        self.releases_fail
            .then(|| Arc::new(FailingReleases(self.log.clone())) as _)
    }

    async fn on_close(&mut self) -> rlmesh::Result<()> {
        self.log.lock().unwrap().push("on_close");
        self.close_from("on_close").await;
        Ok(())
    }
}

struct FailingReleases(Arc<std::sync::Mutex<Vec<&'static str>>>);

#[rlmesh::binding::async_trait]
impl rlmesh::binding::model::ModelRouteSetup for FailingReleases {
    async fn resolve_adapter(
        &self,
        _env_id: &str,
        _env_contract: &EnvContract,
        _options: rlmesh::binding::model::ResolveOptions,
    ) -> rlmesh::Result<rlmesh::binding::model::RouteNeeds> {
        Ok(Default::default())
    }

    async fn release_adapter(&self, _env_id: &str) -> rlmesh::Result<()> {
        self.0.lock().unwrap().push("release");
        Err(rlmesh::Error::model("release failed"))
    }
}

fn held(handler: &Held) -> Arc<ModelService<Held>> {
    batched(
        handler.clone(),
        rlmesh::BatchOptions {
            batch_window_ms: 200,
            ..Default::default()
        },
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_close_waits_for_accepted_work_however_its_request_ends_and_closes_once() {
    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Ends {
        Answered,
        Cancelled,
        TimedOut,
        Panicked,
    }
    for (fuses, ends, want) in [
        (false, Ends::Answered, &["start", "end", "on_close"][..]),
        (true, Ends::Answered, &["start", "end", "on_close"]),
        (false, Ends::Cancelled, &["start", "end", "on_close"]),
        (true, Ends::Cancelled, &["start", "end", "on_close"]),
        (true, Ends::TimedOut, &["start", "end", "on_close"]),
        (false, Ends::Panicked, &["on_close"]),
        (true, Ends::Panicked, &["on_close"]),
    ] {
        let case = format!("fuses {fuses}, {ends:?}");
        let handler = Held::new(fuses);
        let service = held(&handler);
        service.answer(resolve("a", 1)).await;
        let observation = if ends == Ends::Panicked { -1.0 } else { 1.0 };
        let started = handler.started.notified();
        let accept = || {
            let service = Arc::clone(&service);
            tokio::spawn(async move {
                service
                    .answer(ModelRequest::Predict(vec![group("a", &[observation])]))
                    .await
                    .0
            })
        };
        let answered = match ends {
            Ends::Panicked => {
                let reply = accept().await;
                assert!(
                    reply.is_err()
                        || matches!(reply, Ok(ModelReply::Predicted(ref o)) if o[0].is_err()),
                    "{case}: {reply:?}"
                );
                None
            }
            Ends::Cancelled => {
                let accepted = accept();
                started.await;
                accepted.abort();
                assert!(accepted.await.unwrap_err().is_cancelled(), "{case}");
                None
            }
            Ends::TimedOut => {
                service.answer(resolve("b", 1)).await;
                let predict = service.answer(ModelRequest::Predict(vec![group("a", &[1.0])]));
                assert!(tokio::time::timeout(Duration::ZERO, predict).await.is_err());
                None
            }
            Ends::Answered => {
                let accepted = accept();
                started.await;
                let (_, timing) = service.answer(ModelRequest::Describe).await;
                assert_eq!(timing.in_flight, Some(2), "{case}");
                Some(accepted)
            }
        };
        if ends != Ends::Panicked {
            let early = service.close(Duration::from_millis(100)).await;
            assert!(
                matches!(early, Err(rlmesh::Error::Timeout(..))),
                "{case}: {early:?}"
            );
            let (late, _) = service
                .answer(ModelRequest::Predict(vec![group("a", &[1.0])]))
                .await;
            assert!(matches!(late, ModelReply::Fault(_)), "{case}: {late:?}");
            assert!(!handler.log().contains(&"on_close"), "{case}");
            handler.go.add_permits(1);
        }
        let (first, second) = tokio::join!(
            service.close(Duration::from_secs(10)),
            service.close(Duration::from_secs(10))
        );
        first.unwrap();
        second.unwrap();
        service.close(Duration::from_secs(10)).await.unwrap();
        assert_eq!(handler.log(), want, "{case}");
        if let Some(answered) = answered {
            let reply = answered.await.unwrap();
            assert!(
                matches!(reply, ModelReply::Predicted(ref o) if o[0].is_ok()),
                "{case}: {reply:?}"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_failed_release_still_releases_every_route_and_closes_the_handler() {
    let mut handler = Held::new(false);
    handler.releases_fail = true;
    let service = held(&handler);
    service.answer(resolve("a", 1)).await;
    service.answer(resolve("b", 1)).await;
    for _ in 0..2 {
        let err = service.close(Duration::from_secs(10)).await.unwrap_err();
        assert!(err.to_string().contains("release failed"), "{err}");
    }
    assert_eq!(handler.log(), ["release", "release", "on_close"]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_close_from_a_models_own_callback_waits_out_its_deadline_and_of_another_closes_it() {
    let other = Arc::new(ModelService::new(Echo, String::new()));
    for (fuses, close_in, itself, want) in [
        (
            false,
            "predict",
            true,
            &["start", "close timed out", "end", "on_close"][..],
        ),
        (
            true,
            "predict",
            true,
            &["start", "close timed out", "end", "on_close"],
        ),
        (
            false,
            "on_close",
            true,
            &["start", "end", "on_close", "close timed out"],
        ),
        (
            false,
            "predict",
            false,
            &["start", "closed", "end", "on_close"],
        ),
    ] {
        let mut handler = Held::new(fuses);
        handler.close_in = Some(close_in);
        handler.go.add_permits(1);
        let service = held(&handler);
        let close: CloseFn = if itself {
            let service = Arc::downgrade(&service);
            Arc::new(move || {
                let service = service.upgrade().unwrap();
                Box::pin(async move { service.close(Duration::from_millis(200)).await })
            })
        } else {
            let other = Arc::clone(&other);
            Arc::new(move || {
                let other = Arc::clone(&other);
                Box::pin(async move { other.close(Duration::from_secs(10)).await })
            })
        };
        let _ = handler.close.set(close);
        service.answer(resolve("a", 1)).await;
        let (reply, _) = service
            .answer(ModelRequest::Predict(vec![group("a", &[1.0])]))
            .await;
        assert!(
            matches!(reply, ModelReply::Predicted(ref o) if o[0].is_ok()),
            "{reply:?}"
        );
        service.close(Duration::from_secs(10)).await.unwrap();
        assert_eq!(
            handler.log(),
            want,
            "fuses {fuses}, from {close_in}, itself {itself}"
        );
    }
}
