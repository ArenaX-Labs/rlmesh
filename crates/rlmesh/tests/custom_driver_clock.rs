//! A custom driver resolves its clock through the runtime's clock stages and gets the schedule,
//! the summary and the refusals `Model.run` gives for the same env, model and clock.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use common::toy::Toy;
use rlmesh::binding::CadenceDecl;
use rlmesh::binding::model::{
    HistoryNeeds, LockstepEnv, ModelHandler, ModelObservation, ModelRouteSetup, PreparedModel,
    ResolveOptions, RouteNeeds,
};
use rlmesh::binding::runtime::{
    ChunkSchedule, ModelClock, NoopRuntimeHooks, RuntimeDriver, RuntimeSessionSpec,
};
use rlmesh::clock::{ClockSummary, PerTickReason, Stepped, TransportKind};
use rlmesh::lockstep::{ConnectOptions, ServedModel};
use rlmesh::{Clock, EnvServer, EnvServerOptions, ModelServeOptions, RunOptions};
use rlmesh_spaces::{EnvContract, SpaceValue};

const SEEDS: [i64; 3] = [3, 11, 4];

/// The toy, declaring a chunk and a tick rate when given.
struct Declaring {
    toy: Toy,
    chunk: Option<i64>,
    tick_hz: Option<f64>,
}

impl rlmesh::Env for Declaring {
    fn observation_space(&self) -> rlmesh::spaces::Space {
        self.toy.observation_space()
    }

    fn action_space(&self) -> rlmesh::spaces::Space {
        self.toy.action_space()
    }

    fn id(&self) -> Option<String> {
        self.toy.id()
    }

    fn metadata(&self) -> Option<rlmesh::Metadata> {
        let mut metadata = rlmesh::Metadata::new();
        if let Some(chunk) = self.chunk {
            metadata.insert(rlmesh::ENV_CHUNK_KEY, rlmesh::Value::Int(chunk));
        }
        if let Some(tick_hz) = self.tick_hz {
            metadata.insert(rlmesh::ENV_TICK_HZ_KEY, rlmesh::Value::Float(tick_hz));
        }
        Some(metadata)
    }

    fn reset(
        &mut self,
        seed: Option<i64>,
        options: Option<&rlmesh::InfoDict>,
    ) -> rlmesh::Result<(rlmesh::Value, rlmesh::InfoDict)> {
        self.toy.reset(seed, options)
    }

    fn step(
        &mut self,
        action: Option<rlmesh::Value>,
    ) -> rlmesh::Result<(rlmesh::Value, f64, bool, bool, rlmesh::InfoDict)> {
        self.toy.step(action)
    }

    fn plan(&mut self, _actions: &[rlmesh::Value]) -> rlmesh::Result<()> {
        Ok(())
    }
}

fn serve_env(chunk: Option<i64>, tick_hz: Option<f64>) -> EnvServer {
    let server = EnvServer::new(
        Declaring {
            toy: Toy::new(),
            chunk,
            tick_hz,
        },
        EnvServerOptions {
            address: Some("127.0.0.1:0/declaring".into()),
            ..Default::default()
        },
    )
    .unwrap();
    server.start().unwrap();
    server
}

/// The toy model with a chunked predict.
struct Chunked;

impl rlmesh::Policy for Chunked {
    const CORNERS: rlmesh::Corners = rlmesh::Corners::PREDICT.union(rlmesh::Corners::PREDICT_CHUNK);

    fn predict(&mut self, observation: rlmesh::Value) -> rlmesh::Result<rlmesh::Value> {
        match observation {
            rlmesh::Value::Int(seen) => Ok(rlmesh::Value::Int(seen % 3)),
            other => Err(rlmesh::Error::invalid_argument(format!("{other:?}"))),
        }
    }

    fn predict_chunk(
        &mut self,
        observation: rlmesh::Value,
        horizon: u32,
    ) -> rlmesh::Result<rlmesh::Value> {
        let rlmesh::Value::Int(seen) = observation else {
            return Err(rlmesh::Error::invalid_argument("an Int observation"));
        };
        Ok(rlmesh::Value::List(
            (0..i64::from(horizon))
                .map(|k| rlmesh::Value::Int((seen + k) % 3))
                .collect(),
        ))
    }
}

struct ServedPolicy {
    address: String,
    cancel: rlmesh::ext::CancelToken,
    thread: std::thread::JoinHandle<rlmesh::Result<()>>,
}

/// The toy model with no chunked predict.
struct Unchunked;

impl rlmesh::Policy for Unchunked {
    fn predict(&mut self, observation: rlmesh::Value) -> rlmesh::Result<rlmesh::Value> {
        Chunked.predict(observation)
    }
}

fn serve_policy(policy: impl rlmesh::Policy + Send + 'static) -> ServedPolicy {
    let base =
        rlmesh_session::transport::free_local_base(std::net::Ipv4Addr::LOCALHOST.into()).unwrap();
    let address = format!("{base}/chunked");
    let cancel = rlmesh::ext::CancelToken::new();
    let thread = {
        let (address, cancel) = (address.clone(), cancel.clone());
        std::thread::spawn(move || {
            rlmesh::Model::new(policy, rlmesh::ModelOptions::default())
                .unwrap()
                .serve(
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
    fn stop(self) {
        self.cancel.cancel();
        assert_eq!(self.thread.join().unwrap(), Err(rlmesh::Error::Cancelled));
    }
}

fn options(clock: Stepped) -> RunOptions<'static> {
    RunOptions {
        seeds: Some(SEEDS.to_vec()),
        clock: clock.into(),
        ..Default::default()
    }
}

/// The session a custom driver runs, as `Model.run` builds it for `options`.
fn spec(contract: &EnvContract, connected_lanes: usize, subset_step: bool) -> RuntimeSessionSpec {
    RuntimeSessionSpec {
        num_envs: connected_lanes,
        subset_step,
        episode_seeds: SEEDS.to_vec(),
        max_episodes: Some(SEEDS.len() as u64),
        ..common::runner_spec(&contract.id, contract)
    }
}

/// What a custom driver resolved and reported: the schedule, and the report's clock.
type Driven = Result<(ChunkSchedule, ClockSummary), String>;

/// A custom driver of the model served at `model` against the env at `env`, on `clock`.
fn custom_served(model: &str, env: &str, clock: Stepped) -> Driven {
    let (model, env) = (model.to_string(), env.to_string());
    rlmesh::binding::block_on_library(async move {
        let mut handler = ServedModel::new(model, Duration::from_secs(20));
        let model_clock = ModelClock::new(clock, CadenceDecl::default(), None, Some(&mut handler))
            .await
            .map_err(|e| e.to_string())?;
        let connected = LockstepEnv::connect(&env, ConnectOptions::default())
            .await
            .unwrap();
        let mut spec = spec(
            &connected.contract,
            connected.num_envs,
            connected.subset_step,
        );
        spec.driver_defaults = connected.driver_defaults().clone();
        let env_clock = model_clock
            .for_env(&connected.contract)
            .map_err(|e| e.to_string())?;
        let setup = handler
            .route_setup()
            .expect("a served model resolves routes");
        let needs = setup
            .resolve_adapter(
                &spec.env_id,
                &connected.contract,
                env_clock.resolve_options(),
            )
            .await
            .unwrap();
        let route = match env_clock.for_route(Some(&needs), &mut handler).await {
            Ok(route) => route,
            Err(refused) => {
                setup.release_adapter(&spec.env_id).await.unwrap();
                return Err(refused.to_string());
            }
        };
        let schedule = route.schedule();
        let report = RuntimeDriver::new(
            spec,
            connected.env,
            handler,
            connected.contract,
            Arc::new(NoopRuntimeHooks),
        )
        .with_clock(route)
        .run()
        .await
        .unwrap();
        Ok((
            schedule,
            report.clock.expect("a driver given its clock reports it"),
        ))
    })
}

/// `Model.run`'s clock for the model served at `model` against the env at `env`.
fn model_run_served(model: &str, env: &str, clock: Stepped) -> Result<ClockSummary, String> {
    let remote = rlmesh::RemoteModel::new(
        rlmesh::RemoteModelOptions::default()
            .address(model)
            .connect_timeout(Duration::from_secs(20)),
    )
    .unwrap();
    rlmesh::run(&remote, env, options(clock))
        .map(|result| result.clock.expect("Model.run reports its clock"))
        .map_err(|e| e.to_string())
}

/// `driven`'s schedule is the one its summary reports, and its summary is `Model.run`'s.
fn assert_same(driven: Driven, ran: Result<ClockSummary, String>) -> ClockSummary {
    let (schedule, summary) = driven.unwrap();
    let ran = ran.unwrap();
    assert_eq!(summary, ran);
    assert_eq!(
        (
            schedule.replan_every(),
            schedule.latency(),
            schedule.env_chunk(),
            schedule.model_chunk()
        ),
        (
            summary.replan_every,
            summary.latency,
            summary.env_chunk,
            summary.model_chunk
        )
    );
    assert!(
        summary.transport.is_some(),
        "the report carries its transport"
    );
    summary
}

#[test]
fn a_custom_driver_resolves_and_reports_the_clock_model_run_does() {
    let policy = serve_policy(Chunked);
    let compare = |chunk: Option<i64>, tick_hz: Option<f64>, clock: Stepped| {
        let server = serve_env(chunk, tick_hz);
        let address = server.address().to_string();
        let driven = custom_served(&policy.address, &address, clock);
        let ran = model_run_served(&policy.address, &address, clock);
        server.shutdown().unwrap();
        (driven, ran)
    };

    let (driven, ran) = compare(None, None, Clock::stepped());
    let summary = assert_same(driven, ran);
    assert_eq!((summary.replan_every, summary.latency), (1, 0));

    let (driven, ran) = compare(Some(16), None, Clock::stepped());
    let summary = assert_same(driven, ran);
    assert_eq!((summary.replan_every, summary.env_chunk), (16, 16));

    let (driven, ran) = compare(Some(16), None, Clock::stepped().replan_every(6));
    let refused = driven.unwrap_err();
    assert_eq!(refused, ran.unwrap_err());
    assert!(
        refused.contains("not a multiple of the env's chunk of 16"),
        "{refused}"
    );

    let (driven, ran) = compare(
        None,
        Some(20.0),
        Clock::stepped()
            .replan_every(4)
            .latency(Duration::from_millis(50)),
    );
    let summary = assert_same(driven, ran);
    assert_eq!(
        (summary.replan_every, summary.latency, summary.tick_hz),
        (4, 1, Some(20.0))
    );

    policy.stop();
}

#[test]
fn a_model_with_no_chunk_reports_that_its_run_stepped_every_tick() {
    let policy = serve_policy(Unchunked);
    let server = serve_env(None, None);
    let address = server.address().to_string();
    let clock = Clock::stepped().replan_every(4);
    let (_, driven) = custom_served(&policy.address, &address, clock).unwrap();
    let ran = model_run_served(&policy.address, &address, clock).unwrap();
    server.shutdown().unwrap();
    policy.stop();
    assert_eq!(driven, ran);
    assert_eq!(driven.replan_every, 1, "{:?}", driven.note);
    let transport = driven.transport.unwrap();
    assert_eq!(
        (transport.kind, transport.plays),
        (TransportKind::PerTick(PerTickReason::ReplansEveryTick), 0)
    );
}

/// A model whose route reads observation history.
#[derive(Clone)]
struct ReadsHistory;

#[async_trait]
impl ModelRouteSetup for ReadsHistory {
    async fn resolve_adapter(
        &self,
        _env_id: &str,
        _contract: &EnvContract,
        _options: ResolveOptions,
    ) -> rlmesh::Result<RouteNeeds> {
        Ok(RouteNeeds {
            history: Some(HistoryNeeds::default()),
            chunks: Some(true),
            ..RouteNeeds::default()
        })
    }
}

#[async_trait]
impl ModelHandler for ReadsHistory {
    async fn predict(&mut self, _observation: ModelObservation) -> rlmesh::Result<Vec<SpaceValue>> {
        unreachable!("the run is refused before its first predict")
    }

    fn route_setup(&self) -> Option<Arc<dyn ModelRouteSetup>> {
        Some(Arc::new(self.clone()))
    }
}

#[test]
fn a_custom_driver_refuses_a_history_route_whose_latency_is_its_cadence_as_model_run_does() {
    let clock = Clock::stepped().replan_every(4).latency(4);
    let server = serve_env(None, None);
    let address = server.address().to_string();
    let ran = rlmesh::binding::model::run_prepared(
        PreparedModel {
            handler: Box::new(ReadsHistory),
            presentation: None,
            run_gate: Arc::default(),
            run_lease: None,
            cadence: CadenceDecl::default(),
            workflow_edition: None,
            has_chunk: Some(true),
        },
        address.as_str().into(),
        options(clock),
    )
    .map(|_| ())
    .unwrap_err()
    .to_string();
    let driven = rlmesh::binding::block_on_library(async move {
        let mut handler = ReadsHistory;
        let model_clock = ModelClock::new(clock, CadenceDecl::default(), Some(true), None)
            .await
            .unwrap();
        let connected = LockstepEnv::connect(&address, ConnectOptions::default())
            .await
            .unwrap();
        let env_clock = model_clock.for_env(&connected.contract).unwrap();
        let needs = handler
            .route_setup()
            .unwrap()
            .resolve_adapter("route", &connected.contract, env_clock.resolve_options())
            .await
            .unwrap();
        env_clock
            .for_route(Some(&needs), &mut handler)
            .await
            .map(|_| ())
            .unwrap_err()
            .to_string()
    });
    server.shutdown().unwrap();
    assert_eq!(driven, ran);
    assert!(ran.contains("the model reads observation history"), "{ran}");
}
