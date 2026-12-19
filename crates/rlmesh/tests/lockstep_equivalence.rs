#![allow(clippy::unwrap_used, clippy::print_stderr)]

mod common;

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use common::{CATALOG_MODEL_SPEC, CatalogEnv, Trace, fnv, golden, mix};
use rlmesh::adapters::{ModelSpec, SpecMetadata};
use rlmesh::prelude::*;
use rlmesh::{
    Clock, DType, EpisodeResult, Model, ModelOptions, RunHooks, RunOptions, StepEvent, Tensor,
};
use rlmesh_spaces::AutoresetMode;

struct CatalogPolicy {
    log: Arc<Mutex<Vec<String>>>,
}

impl CatalogPolicy {
    fn action(&self, observation: &Value, frames: usize) -> rlmesh::Result<Value> {
        let seen = format!("{observation:?}");
        let h = fnv(seen.as_bytes());
        let values: Vec<f32> = (0..frames * 7)
            .map(|i| ((mix(h ^ i as u64) % 2400) as f32 / 1000.0) - 1.2)
            .collect();
        self.log
            .lock()
            .unwrap()
            .push(format!("{frames}x {h:016x} -> {values:?}"));
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let shape: &[usize] = if frames == 1 { &[7] } else { &[frames, 7] };
        Ok(Value::Tensor(Tensor::new(&bytes, shape, DType::Float32)?))
    }
}

impl Policy for CatalogPolicy {
    const CORNERS: Corners = Corners::PREDICT
        .union(Corners::PREDICT_CHUNK)
        .union(Corners::PREDICT_BATCH);

    fn predict(&mut self, observation: Value) -> rlmesh::Result<Value> {
        self.action(&observation, 1)
    }

    fn predict_chunk(&mut self, observation: Value, horizon: u32) -> rlmesh::Result<Value> {
        self.action(&observation, horizon as usize)
    }

    fn predict_batch(&mut self, observations: Vec<Value>) -> rlmesh::Result<Vec<Value>> {
        self.log
            .lock()
            .unwrap()
            .push(format!("batch of {}", observations.len()));
        observations.iter().map(|o| self.action(o, 1)).collect()
    }
}

#[derive(Default)]
struct Steps {
    events: Vec<(Option<i64>, i64, String)>,
    episodes: Vec<String>,
}

struct Hooks(Arc<Mutex<Steps>>);

impl RunHooks for Hooks {
    fn on_step(&mut self, event: &StepEvent) -> rlmesh::Result<rlmesh::Flow> {
        self.0.lock().unwrap().events.push((
            event.seed,
            event.step,
            format!(
                "obs={:016x} action={:?} reward={:016x} term={} trunc={} info={:?}",
                fnv(format!("{:?}", event.observation).as_bytes()),
                event.action,
                event.reward.to_bits(),
                event.terminated,
                event.truncated,
                event.info
            ),
        ));
        Ok(rlmesh::Flow::Continue)
    }

    fn on_episode_end(&mut self, result: &EpisodeResult) -> rlmesh::Result<()> {
        self.0.lock().unwrap().episodes.push(format!(
            "seed={:?} steps={} reward={:016x} term={} trunc={} success={:?}",
            result.seed,
            result.steps,
            result.reward.to_bits(),
            result.terminated,
            result.truncated,
            result.success
        ));
        Ok(())
    }
}

#[derive(Debug, PartialEq)]
struct Traces {
    env: BTreeMap<usize, Vec<String>>,
    model: Vec<String>,
    steps: Vec<(Option<i64>, i64, String)>,
    episodes: Vec<String>,
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .unwrap()
}

fn serve(rt: &tokio::runtime::Runtime, env: CatalogEnv) -> String {
    let binding = rt
        .block_on(rlmesh::lockstep::bind_env(":0/catalog", false))
        .unwrap();
    let address = binding.address();
    rt.spawn(binding.serve(
        Arc::new(env),
        rlmesh::lockstep::ServeOptions::default(),
        tokio_util::sync::CancellationToken::new(),
    ));
    address
}

fn options(env: &CatalogEnv) -> Trace {
    env.trace.clone()
}

struct Shape {
    num_envs: u32,
    autoreset: AutoresetMode,
    lanes: bool,
    episodes: u64,
    seeds: Option<Vec<i64>>,
    horizon: u32,
    inference_delay: u32,
    unordered: bool,
}

fn run_once(shape: &Shape) -> Traces {
    let rt = runtime();
    let env = CatalogEnv::new(shape.num_envs, shape.autoreset, shape.lanes);
    let trace = options(&env);
    let address = serve(&rt, env);
    let log = Arc::new(Mutex::new(Vec::new()));
    let model = Model::new(
        CatalogPolicy { log: log.clone() },
        ModelOptions {
            spec: Some(ModelSpec::from_json(CATALOG_MODEL_SPEC).unwrap().into()),
            ..Default::default()
        },
    )
    .unwrap();
    let steps = Arc::new(Mutex::new(Steps::default()));
    let mut hooks = Hooks(steps.clone());
    let result = model
        .run(
            address.as_str(),
            RunOptions {
                episodes: Some(shape.episodes),
                seeds: shape.seeds.clone(),
                clock: Clock::stepped()
                    .replan_every(shape.horizon)
                    .latency(shape.inference_delay)
                    .into(),
                hooks: Some(&mut hooks),
                ..Default::default()
            },
        )
        .unwrap();
    model.close().unwrap();
    assert_eq!(result.num_episodes() as u64, shape.episodes);
    drop(rt);
    let mut steps = std::mem::take(&mut *steps.lock().unwrap());
    let mut model_log = std::mem::take(&mut *log.lock().unwrap());
    if shape.unordered {
        steps.events.sort();
        steps.episodes.sort();
        model_log.retain(|l| !l.starts_with("batch of"));
        model_log.sort();
    }
    let mut env = std::mem::take(&mut *trace.lock().unwrap());
    if shape.unordered {
        let mut episodes: Vec<String> = env
            .values()
            .flat_map(|lines| {
                let mut out: Vec<Vec<String>> = Vec::new();
                for line in lines {
                    if line.starts_with("reset") || out.is_empty() {
                        out.push(Vec::new());
                    }
                    out.last_mut().unwrap().push(line.clone());
                }
                out.into_iter().map(|e| e.join("\n"))
            })
            .collect();
        episodes.sort();
        env = episodes
            .into_iter()
            .enumerate()
            .map(|(i, e)| (i, vec![e]))
            .collect();
    }
    Traces {
        env,
        model: model_log,
        steps: steps.events,
        episodes: steps.episodes,
    }
}

fn assert_traces(name: &str, traces: &Traces) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden/lockstep")
        .join(format!("{name}.txt"));
    golden::assert_golden(
        &path,
        &format!("{traces:#?}\n"),
        &format!(
            "rerun with {}=1 only for a deliberate change",
            golden::UPDATE
        ),
    );
}

fn assert_equivalent(name: &str, shape: &Shape) {
    let traces = run_once(shape);
    assert!(!traces.steps.is_empty() && !traces.model.is_empty());
    assert_traces(name, &traces);
}

#[test]
fn a_scalar_env_with_chunking_and_an_inference_delay_runs_unchanged_on_lockstep() {
    assert_equivalent(
        "scalar_chunked",
        &Shape {
            num_envs: 1,
            autoreset: AutoresetMode::Disabled,
            lanes: false,
            episodes: 3,
            seeds: Some(vec![11, -12, 13]),
            horizon: 3,
            inference_delay: 2,
            unordered: false,
        },
    );
}

#[test]
fn a_next_step_vector_env_with_batched_predict_runs_unchanged_on_lockstep() {
    assert_equivalent(
        "vector_next_step",
        &Shape {
            num_envs: 4,
            autoreset: AutoresetMode::NextStep,
            lanes: false,
            episodes: 10,
            seeds: None,
            horizon: 1,
            inference_delay: 0,
            unordered: false,
        },
    );
}

#[test]
fn a_lane_endpoint_with_partial_resets_and_per_lane_seeds_runs_unchanged_on_lockstep() {
    assert_equivalent(
        "lane_endpoint",
        &Shape {
            num_envs: 3,
            autoreset: AutoresetMode::Disabled,
            lanes: true,
            episodes: 7,
            seeds: Some(vec![21, 22, 23, 24, 25, 26, 27]),
            horizon: 2,
            inference_delay: 0,
            unordered: true,
        },
    );
}

use rlmesh::binding::model::{LockstepEnv, ResolveOptions};
use rlmesh::binding::runtime::{NoopRuntimeHooks, RuntimeDriver, RuntimeSessionSpec};
use rlmesh::lockstep::{ModelBinding, ModelService, ServedModel};

async fn drive_managed(
    env_address: &str,
    model_address: &str,
    episodes: u64,
) -> rlmesh::binding::runtime::RuntimeReport {
    let client = rlmesh::lockstep::connect(env_address, Default::default())
        .await
        .unwrap();
    let contract = client.info().contract.clone();
    let model = ServedModel::new(model_address, Duration::from_secs(10));
    let routes = rlmesh::binding::model::ModelHandler::route_setup(&model).unwrap();
    routes
        .resolve_adapter(
            "catalog",
            &contract,
            ResolveOptions {
                execution_horizon: 1,
                delivers_history: true,
            },
        )
        .await
        .unwrap();
    let spec = RuntimeSessionSpec {
        base_seed: Some(5),
        max_episodes: Some(episodes),
        ..common::runner_spec("catalog", &contract)
    };
    RuntimeDriver::new(
        spec,
        LockstepEnv::new(client),
        model,
        contract,
        Arc::new(NoopRuntimeHooks),
    )
    .with_history(true)
    .run()
    .await
    .unwrap()
}

fn run_managed() -> Traces {
    let rt = runtime();
    let env = CatalogEnv::new(4, AutoresetMode::NextStep, false);
    let trace = options(&env);
    let env_address = serve(&rt, env);
    let log = Arc::new(Mutex::new(Vec::new()));
    let model = Model::new(
        CatalogPolicy { log: log.clone() },
        ModelOptions {
            spec: Some(ModelSpec::from_json(CATALOG_MODEL_SPEC).unwrap().into()),
            ..Default::default()
        },
    )
    .unwrap();
    let cancel = tokio_util::sync::CancellationToken::new();
    let report = rt.block_on(async {
        let binding = ModelBinding::bind(":0/model").await.unwrap();
        let model_address = binding.address();
        let service = Arc::new(ModelService::new(
            rlmesh::binding::model::model_handler(&model),
            String::new(),
        ));
        let served = tokio::spawn(binding.serve(service, Duration::from_secs(10), cancel.clone()));
        let report = drive_managed(&env_address, &model_address, 9).await;
        cancel.cancel();
        served.await.unwrap().unwrap();
        report
    });
    model.close().unwrap();
    drop(rt);
    let env = std::mem::take(&mut *trace.lock().unwrap());
    let model_log = std::mem::take(&mut *log.lock().unwrap());
    Traces {
        env,
        model: model_log,
        steps: Vec::new(),
        episodes: report
            .episodes
            .iter()
            .map(|e| {
                format!(
                    "lane={} seed={:?} steps={} reward={:016x} term={} trunc={} success={:?}",
                    e.env_index,
                    e.seed,
                    e.step_count,
                    e.cumulative_reward.to_bits(),
                    e.terminated,
                    e.truncated,
                    e.success
                )
            })
            .collect(),
    }
}

#[test]
fn a_model_served_on_a_session_drives_a_lockstep_env_unchanged() {
    let traces = run_managed();
    assert!(!traces.model.is_empty() && traces.episodes.len() >= 9);
    assert_traces("served_model", &traces);
}

#[test]
fn a_golden_names_its_first_differing_line_and_an_update_still_fails() {
    let dir = std::env::temp_dir().join(format!("rlmesh-lockstep-golden-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("trace.txt");
    let (stored, changed) = ("reset 1\nstep 2\n", "reset 1\nstep 3\n");
    std::fs::write(&path, stored).unwrap();
    let read = || std::fs::read_to_string(&path).unwrap();
    assert_eq!(
        golden::compare(&path, changed, false),
        Err("line 2 differs\n  old: step 2\n  new: step 3".into())
    );
    assert_eq!(read(), stored);
    assert!(golden::compare(&path, changed, true).is_err(), "rewritten");
    assert_eq!(read(), changed);
    assert_eq!(golden::compare(&path, changed, true), Ok(()));
    assert_eq!(
        golden::compare(&path, "reset 1\n", false),
        Err("line 2 differs\n  old: step 3\n  new: (none)".into())
    );
    assert_eq!(
        golden::compare(&dir.join("absent.txt"), changed, false),
        Err("no stored file".into())
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

fn run_stacked(horizon: u32, latency: u32) -> rlmesh::Result<rlmesh::RunResult> {
    let rt = runtime();
    let address = serve(&rt, CatalogEnv::new(1, AutoresetMode::Disabled, false));
    let spec = CATALOG_MODEL_SPEC.replacen(r#""width": 4}"#, r#""width": 4, "stack": 2}"#, 1);
    let model = Model::new(
        CatalogPolicy {
            log: Arc::default(),
        },
        ModelOptions {
            spec: Some(ModelSpec::from_json(&spec).unwrap().into()),
            ..Default::default()
        },
    )
    .unwrap();
    let result = model.run(
        address.as_str(),
        RunOptions {
            episodes: Some(4),
            seeds: Some(vec![1, 2, 3, 4]),
            clock: Clock::stepped()
                .replan_every(horizon)
                .latency(latency)
                .into(),
            ..Default::default()
        },
    );
    model.close().unwrap();
    drop(rt);
    result
}

#[test]
fn a_stacked_model_runs_under_an_inference_delay_below_the_horizon_and_refuses_one_equal_to_it() {
    for horizon in [2, 3] {
        let result = run_stacked(horizon, horizon - 1).unwrap();
        assert_eq!(result.num_episodes(), 4, "horizon {horizon}");
        let refused = run_stacked(horizon, horizon).unwrap_err();
        assert_eq!(refused.class(), rlmesh::ErrorClass::ValueError, "{refused}");
        assert!(
            refused.to_string().starts_with(&format!(
                "latency={horizon} ticks equals replan_every={horizon} ticks and the model \
                 reads observation history"
            )),
            "{refused}"
        );
        assert!(
            refused
                .to_string()
                .ends_with(&format!("use a latency below {horizon} ticks")),
            "{refused}"
        );
    }
}

struct SingleCatalogPolicy;

impl Policy for SingleCatalogPolicy {
    const CORNERS: Corners = Corners::PREDICT;

    fn predict(&mut self, observation: Value) -> rlmesh::Result<Value> {
        CatalogPolicy {
            log: Arc::default(),
        }
        .action(&observation, 1)
    }
}

#[test]
fn an_unchunked_stacked_model_is_refused_a_latency_that_rereads_the_reset() {
    let rt = runtime();
    let address = serve(&rt, CatalogEnv::new(1, AutoresetMode::Disabled, false));
    let spec = CATALOG_MODEL_SPEC.replacen(r#""width": 4}"#, r#""width": 4, "stack": 2}"#, 1);
    let model = Model::new(
        SingleCatalogPolicy,
        ModelOptions {
            spec: Some(ModelSpec::from_json(&spec).unwrap().into()),
            ..Default::default()
        },
    )
    .unwrap();
    let result = model.run(
        address.as_str(),
        RunOptions {
            episodes: Some(1),
            seeds: Some(vec![1]),
            clock: Clock::stepped().replan_every(8).latency(2).into(),
            ..Default::default()
        },
    );
    model.close().unwrap();
    drop(rt);
    let refused = result.unwrap_err().to_string();
    assert!(
        refused.starts_with("latency=2 ticks cannot run"),
        "{refused}"
    );
    assert!(refused.contains("defines no predict_chunk()"), "{refused}");
    assert!(refused.contains("reads observation history"), "{refused}");
}

#[test]
fn an_unchunked_stacked_model_runs_a_cadence_with_no_latency_every_tick() {
    let rt = runtime();
    let address = serve(&rt, CatalogEnv::new(1, AutoresetMode::Disabled, false));
    let spec = CATALOG_MODEL_SPEC.replacen(r#""width": 4}"#, r#""width": 4, "stack": 2}"#, 1);
    let model = Model::new(
        SingleCatalogPolicy,
        ModelOptions {
            spec: Some(ModelSpec::from_json(&spec).unwrap().into()),
            ..Default::default()
        },
    )
    .unwrap();
    let result = model.run(
        address.as_str(),
        RunOptions {
            episodes: Some(1),
            seeds: Some(vec![1]),
            clock: Clock::stepped().replan_every(8).into(),
            ..Default::default()
        },
    );
    model.close().unwrap();
    drop(rt);
    let clock = result.unwrap().clock.expect("a run reports its clock");
    assert_eq!((clock.replan_every, clock.latency), (1, 0));
}
