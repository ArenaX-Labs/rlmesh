#![allow(dead_code)]

use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use futures::channel::{mpsc, oneshot};
use futures::future::Shared;
use rlmesh::binding::model::{ModelHandler, ModelObservation, PredictFrames};
use rlmesh::binding::runtime::{
    ActionReceivedEvent, EndpointPhases, EnvResetRequest, EnvStepRequest, HookError, RuntimeDriver,
    RuntimeEnv, RuntimeEnvReset, RuntimeEnvStep, RuntimeError, RuntimeHooks, RuntimeSessionSpec,
};
use rlmesh_spaces::{
    AutoresetMode, DType, EnvContract, MetaMap, MetaValue, SpaceSpec, SpaceValue, Tensor,
};

#[derive(Debug, thiserror::Error)]
#[error("simulated transport failure")]
pub struct FakeTransportError;

#[derive(Clone)]
pub struct TestEnv {
    pub closed: Arc<AtomicBool>,
    pub step_count: Arc<AtomicUsize>,
    pub reset_seeds: Arc<Mutex<Vec<Vec<i64>>>>,
    pub reset_options: Arc<Mutex<Vec<Option<MetaMap>>>>,
    pub terminal_after: usize,
    pub final_info: Option<MetaMap>,
    pub endpoint_total_ns: Option<u64>,
    pub phases: EndpointPhases,
    pub step_delay: Option<Duration>,
    pub fail_reset: bool,
    pub fail_step_at: Option<usize>,
    pub panic_step_at: Option<usize>,
    pub step_gate: Option<StepGate>,
}

#[derive(Clone)]
pub struct StepGate {
    pub at: usize,
    pub entered: mpsc::UnboundedSender<()>,
    pub release: Shared<oneshot::Receiver<()>>,
}

impl Default for TestEnv {
    fn default() -> Self {
        Self {
            closed: Arc::new(AtomicBool::new(false)),
            step_count: Arc::new(AtomicUsize::new(0)),
            reset_seeds: Arc::new(Mutex::new(Vec::new())),
            reset_options: Arc::new(Mutex::new(Vec::new())),
            terminal_after: 1,
            final_info: None,
            endpoint_total_ns: None,
            phases: EndpointPhases::default(),
            step_delay: None,
            fail_reset: false,
            fail_step_at: None,
            panic_step_at: None,
            step_gate: None,
        }
    }
}

#[async_trait]
impl RuntimeEnv for TestEnv {
    async fn reset(&mut self, request: EnvResetRequest) -> Result<RuntimeEnvReset, RuntimeError> {
        self.reset_seeds
            .lock()
            .expect("reset seed recorder lock poisoned")
            .push(request.seeds);
        self.reset_options
            .lock()
            .expect("reset option recorder lock poisoned")
            .push(request.options);
        self.step_count.store(0, Ordering::SeqCst);
        if self.fail_reset {
            return Err(RuntimeError::env_rpc("env.reset", 0, FakeTransportError));
        }
        Ok(RuntimeEnvReset {
            observation: vec![payload([1])],
            infos: Some(info_map("phase", "reset")),
            endpoint_total_ns: self.endpoint_total_ns,
            phases: self.phases,
        })
    }

    async fn step(&mut self, _request: EnvStepRequest) -> Result<RuntimeEnvStep, RuntimeError> {
        if let Some(delay) = self.step_delay {
            tokio::time::sleep(delay).await;
        }
        let step = self.step_count.fetch_add(1, Ordering::SeqCst) + 1;
        if let Some(gate) = self.step_gate.as_ref().filter(|gate| gate.at == step) {
            let _ = gate.entered.unbounded_send(());
            let _ = gate.release.clone().await;
        }
        if self.panic_step_at == Some(step) {
            panic!("env step {step} panicked");
        }
        if self.fail_step_at == Some(step) {
            return Err(RuntimeError::env_rpc("env.step", 0, FakeTransportError));
        }
        let terminal = step >= self.terminal_after;
        let mut infos = info_map("phase", "step");
        if terminal && let Some(final_info) = &self.final_info {
            infos.insert("final_info".to_string(), MetaValue::Map(final_info.clone()));
        }
        Ok(RuntimeEnvStep {
            observation: vec![payload([step as u8])],
            rewards: vec![1.0],
            terminated: vec![terminal],
            truncated: vec![false],
            infos: Some(infos),
            endpoint_total_ns: self.endpoint_total_ns,
            phases: self.phases,
        })
    }

    async fn close(&mut self, _timeout: Duration) -> Result<(), String> {
        self.closed.store(true, Ordering::SeqCst);
        Ok(())
    }
}

pub type Lifecycle = Arc<Mutex<Vec<(&'static str, Vec<String>)>>>;
pub type LedgerEntry = (Vec<(i64, u8)>, (i64, u8));
pub type Ledger = Arc<Mutex<Vec<LedgerEntry>>>;

#[derive(Clone, Default)]
pub struct TestModel {
    pub closed: Arc<AtomicBool>,
    pub release_adapter_hangs: bool,
    pub predicts: Arc<AtomicUsize>,
    pub predict_delay: Option<Duration>,
    pub seen_observations: Arc<Mutex<Vec<Vec<u8>>>>,
    pub reset_adapters: Arc<Mutex<Vec<Vec<String>>>>,
    pub lifecycle: Lifecycle,
    pub replay_frames: usize,
    pub wants_history: bool,
    pub ledger: Ledger,
    pub reset_adapter_hangs: bool,
    pub fail_predict_at: Option<usize>,
    pub held: Option<(u64, u64)>,
    pub adapter_ns: u64,
    pub endpoint: Option<(Option<u64>, EndpointPhases)>,
    pub group_size: Option<u64>,
    pub gate: Option<Shared<oneshot::Receiver<()>>>,
    pub gate_at: usize,
    pub arrived: Arc<AtomicUsize>,
    pub arrivals: Option<mpsc::UnboundedSender<()>>,
    pub batches: Arc<Mutex<Vec<Vec<Vec<Bytes>>>>>,
}

impl TestModel {
    fn predict_one(&self, observation: &ModelObservation) -> rlmesh::Result<PredictFrames> {
        let call = self.predicts.fetch_add(1, Ordering::SeqCst) + 1;
        self.lifecycle
            .lock()
            .expect("lifecycle lock poisoned")
            .push(("predict", observation.episode_ids()));
        if self.fail_predict_at == Some(call) {
            return Err(rlmesh::Error::model(FakeTransportError.to_string()));
        }
        let first_byte = |leaves: Option<&Vec<Bytes>>| {
            leaves
                .and_then(|leaves| leaves.first())
                .and_then(|leaf| leaf.first().copied())
                .unwrap_or(0)
        };
        self.ledger.lock().expect("ledger poisoned").push((
            observation
                .history
                .iter()
                .map(|row| (row.step, first_byte(row.observation.as_ref())))
                .collect(),
            (
                observation.step.unwrap_or(-1),
                first_byte(observation.observation.as_ref()),
            ),
        ));
        let observation_bytes = observation
            .observation
            .as_ref()
            .and_then(|leaves| leaves.first())
            .map(|leaf| leaf.to_vec())
            .unwrap_or_default();
        self.seen_observations
            .lock()
            .expect("model observation recorder lock poisoned")
            .push(observation_bytes);
        let frame = |byte: u8| vec![action(byte); observation.num_envs];
        Ok(PredictFrames {
            actions: frame(0),
            replay: (0..self.replay_frames)
                .map(|i| frame(100u8.wrapping_add(i as u8)))
                .collect(),
        })
    }
}

#[async_trait]
impl ModelHandler for TestModel {
    async fn predict(&mut self, observation: ModelObservation) -> rlmesh::Result<Vec<SpaceValue>> {
        Ok(self.predict_chunked(observation).await?.actions)
    }

    async fn predict_chunked(
        &mut self,
        observation: ModelObservation,
    ) -> rlmesh::Result<PredictFrames> {
        self.predict_grouped(vec![observation])
            .await
            .pop()
            .expect("one group, one result")
    }

    async fn predict_grouped(
        &mut self,
        observations: Vec<ModelObservation>,
    ) -> Vec<rlmesh::Result<PredictFrames>> {
        if let Some(arrivals) = &self.arrivals {
            let _ = arrivals.unbounded_send(());
        }
        self.batches.lock().expect("batch recorder poisoned").push(
            observations
                .iter()
                .map(|o| o.observation.clone().unwrap_or_default())
                .collect(),
        );
        if let Some(gate) = &self.gate
            && self.arrived.fetch_add(1, Ordering::SeqCst) == self.gate_at
        {
            let _ = gate.clone().await;
        }
        if let Some(delay) = self.predict_delay {
            tokio::time::sleep(delay).await;
        }
        observations.iter().map(|o| self.predict_one(o)).collect()
    }

    fn held_state(&self) -> Option<rlmesh::binding::model::HeldState> {
        self.held
            .map(|(episodes, bytes)| rlmesh::binding::model::HeldState { episodes, bytes })
    }

    fn take_adapter_ns(&mut self) -> u64 {
        self.adapter_ns
    }

    fn take_endpoint_timing(&mut self) -> Option<(Option<u64>, EndpointPhases)> {
        self.endpoint
    }

    fn take_group_size(&mut self) -> Option<u64> {
        self.group_size
    }

    fn route_setup(&self) -> Option<Arc<dyn rlmesh::binding::model::ModelRouteSetup>> {
        Some(Arc::new(TestRoutes {
            closed: Arc::clone(&self.closed),
            hangs: self.release_adapter_hangs,
        }))
    }

    async fn reset_adapter(
        &mut self,
        _env_id: &str,
        episode_ids: Vec<String>,
    ) -> rlmesh::Result<()> {
        self.lifecycle
            .lock()
            .expect("lifecycle lock poisoned")
            .push(("evict", episode_ids.clone()));
        self.reset_adapters
            .lock()
            .expect("reset_adapter recorder lock poisoned")
            .push(episode_ids);
        if self.reset_adapter_hangs {
            std::future::pending::<()>().await;
        }
        Ok(())
    }
}

struct TestRoutes {
    closed: Arc<AtomicBool>,
    hangs: bool,
}

#[async_trait]
impl rlmesh::binding::model::ModelRouteSetup for TestRoutes {
    async fn resolve_adapter(
        &self,
        _env_id: &str,
        _env_contract: &EnvContract,
        _options: rlmesh::binding::model::ResolveOptions,
    ) -> rlmesh::Result<rlmesh::binding::model::RouteNeeds> {
        Ok(Default::default())
    }

    async fn release_adapter(&self, _env_id: &str) -> rlmesh::Result<()> {
        if self.hangs {
            std::future::pending::<()>().await;
        }
        self.closed.store(true, Ordering::SeqCst);
        Ok(())
    }
}

pub fn action(byte: u8) -> SpaceValue {
    SpaceValue::Box(Tensor::from_vec(vec![byte], vec![1], DType::Uint8).expect("a uint8 box"))
}

pub fn contract(spec: &RuntimeSessionSpec) -> EnvContract {
    let space = rlmesh_spaces::spaces::BoxSpaceBuilder::scalar(0.0, 255.0, vec![1])
        .dtype(DType::Uint8)
        .build()
        .expect("a uint8 box space");
    EnvContract {
        id: spec.env_id.clone(),
        action_space: Some(space.clone()),
        observation_space: Some(space),
        metadata: None,
        render_mode: String::new(),
        num_envs: spec.num_envs as u32,
        autoreset_mode: Default::default(),
    }
}

pub fn new_driver<E>(
    spec: RuntimeSessionSpec,
    env: E,
    model: TestModel,
    hooks: Arc<dyn RuntimeHooks>,
) -> RuntimeDriver<E, TestModel>
where
    E: RuntimeEnv + Clone + 'static,
{
    let contract = contract(&spec);
    let history = model.wants_history;
    RuntimeDriver::new(spec, env, model, contract, hooks).with_history(history)
}

pub fn meta_map(key: &str, value: MetaValue) -> MetaMap {
    [(key.to_string(), value)].into()
}

pub fn info_map(key: &str, value: &str) -> MetaMap {
    meta_map(key, MetaValue::String(value.to_string()))
}

#[derive(Debug, Clone)]
pub struct EmittedObservation {
    pub episode_ids: Vec<String>,
    pub observation: Vec<u8>,
    pub raw_observation: Option<Vec<u8>>,
    pub infos: Option<MetaMap>,
}

pub type StepFlags = (Vec<bool>, Vec<bool>, Vec<bool>);

#[derive(Default)]
pub struct RecordingHooks {
    pub actions: AtomicUsize,
    pub ended: AtomicUsize,
    pub failed: AtomicUsize,
    pub failure_reasons: Mutex<Vec<String>>,
    pub observation_marker: Option<u8>,
    pub fail_transform_on: Option<String>,
    pub ends_episodes: bool,
    pub emitted_observations: Mutex<Vec<EmittedObservation>>,
    pub step_infos: Mutex<Vec<Option<MetaMap>>>,
    pub step_flags: Mutex<Vec<StepFlags>>,
    pub step_timings: Mutex<Vec<(f64, f64)>>,
    pub started_seeds: Mutex<Vec<Option<i64>>>,
    pub completed_seeds: Mutex<Vec<Option<i64>>>,
    pub started_trials: Mutex<Vec<Option<u64>>>,
    pub completed_trials: Mutex<Vec<Option<u64>>>,
    pub events: Mutex<Vec<(&'static str, Vec<String>)>>,
    pub telemetry_windows: AtomicUsize,
    pub telemetry_sessions: AtomicUsize,
    pub telemetry_session_rows: AtomicUsize,
}

impl RecordingHooks {
    pub fn note_event(&self, kind: &'static str, ids: Vec<String>) {
        self.events
            .lock()
            .expect("event recorder lock poisoned")
            .push((kind, ids));
    }

    pub fn events_for(&self, episode_id: &str) -> Vec<&'static str> {
        self.events
            .lock()
            .expect("event recorder lock poisoned")
            .iter()
            .filter(|(_, ids)| ids.iter().any(|id| id == episode_id))
            .map(|(kind, _)| *kind)
            .collect()
    }

    pub fn completed_ids(&self) -> Vec<String> {
        self.events
            .lock()
            .expect("event recorder lock poisoned")
            .iter()
            .filter(|(kind, _)| *kind == "completed")
            .flat_map(|(_, ids)| ids.clone())
            .collect()
    }
}

#[async_trait]
impl RuntimeHooks for RecordingHooks {
    fn directive(&self, episode_id: Option<&str>) -> rlmesh::Flow {
        match episode_id {
            Some(_) if self.ends_episodes => rlmesh::Flow::EndEpisode(None),
            _ => rlmesh::Flow::Continue,
        }
    }

    async fn action_received(&self, _event: ActionReceivedEvent) -> Result<(), HookError> {
        self.actions.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    async fn transform_observation(
        &self,
        event: &rlmesh::binding::runtime::ObservationEmittedEvent,
    ) -> Result<Option<Vec<Bytes>>, HookError> {
        if self.fail_transform_on.as_deref() == Some(event.route.env_id.as_str()) {
            return Err(HookError::Message("perturbation engine refused".into()));
        }
        let Some(marker) = self.observation_marker else {
            return Ok(None);
        };
        let mut leaves = event.observation.clone().unwrap_or_default();
        if let Some(first) = leaves.first_mut() {
            *first = Bytes::from([&[marker][..], first].concat());
        }
        Ok(Some(leaves))
    }

    async fn observation_emitted(
        &self,
        event: rlmesh::binding::runtime::ObservationEmittedEvent,
    ) -> Result<(), HookError> {
        let first_leaf = |leaves: Option<Vec<Bytes>>| {
            leaves
                .and_then(|leaves| leaves.into_iter().next())
                .map(|leaf| leaf.to_vec())
                .unwrap_or_default()
        };
        let raw_observation = event.raw_observation.map(|raw| first_leaf(Some(raw)));
        self.note_event("observation", event.episode_ids.clone());
        self.emitted_observations
            .lock()
            .expect("emitted observation recorder lock poisoned")
            .push(EmittedObservation {
                episode_ids: event.episode_ids,
                observation: first_leaf(event.observation),
                raw_observation,
                infos: event.infos,
            });
        Ok(())
    }

    async fn step_completed(
        &self,
        event: rlmesh::binding::runtime::StepCompletedEvent,
    ) -> Result<(), HookError> {
        self.note_event("step", vec![event.episode_id]);
        self.step_infos
            .lock()
            .expect("step info recorder lock poisoned")
            .push(event.infos);
        self.step_flags
            .lock()
            .expect("step flag recorder lock poisoned")
            .push((event.terminated, event.truncated, event.autoreset_roll));
        self.step_timings
            .lock()
            .expect("step timing recorder lock poisoned")
            .push((event.predict_ms, event.step_ms));
        Ok(())
    }

    async fn episode_started(
        &self,
        event: rlmesh::binding::runtime::EpisodeStartedEvent,
    ) -> Result<(), HookError> {
        self.note_event("started", vec![event.episode_id]);
        self.started_seeds
            .lock()
            .expect("started seed recorder lock poisoned")
            .push(event.seed);
        self.started_trials
            .lock()
            .expect("started trial recorder lock poisoned")
            .push(event.trial_index);
        Ok(())
    }

    async fn episode_completed(
        &self,
        event: rlmesh::binding::runtime::EpisodeCompletedEvent,
    ) -> Result<(), HookError> {
        self.note_event("completed", vec![event.episode_id]);
        self.completed_seeds
            .lock()
            .expect("completed seed recorder lock poisoned")
            .push(event.seed);
        self.completed_trials
            .lock()
            .expect("completed trial recorder lock poisoned")
            .push(event.trial_index);
        Ok(())
    }

    async fn session_ended(
        &self,
        _event: rlmesh::binding::runtime::SessionEndedEvent,
    ) -> Result<(), HookError> {
        self.ended.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    async fn on_telemetry(
        &self,
        event: rlmesh::binding::runtime::TelemetrySnapshotEvent,
    ) -> Result<(), HookError> {
        let rows = event.snapshot.rows.len();
        if event.snapshot.horizon == rlmesh::binding::runtime::telemetry::Horizon::Window {
            self.telemetry_windows.fetch_add(1, Ordering::SeqCst);
        } else if event.snapshot.horizon == rlmesh::binding::runtime::telemetry::Horizon::Session {
            self.telemetry_sessions.fetch_add(1, Ordering::SeqCst);
            self.telemetry_session_rows
                .fetch_max(rows, Ordering::SeqCst);
        }
        Ok(())
    }

    async fn session_failed(
        &self,
        event: rlmesh::binding::runtime::SessionFailedEvent,
    ) -> Result<(), HookError> {
        self.failed.fetch_add(1, Ordering::SeqCst);
        self.failure_reasons
            .lock()
            .expect("failure reason recorder lock poisoned")
            .push(event.reason);
        Ok(())
    }
}

pub fn one_episode_spec() -> RuntimeSessionSpec {
    RuntimeSessionSpec {
        session_id: "session-1".to_string(),
        env_id: "TestEnv-v0".to_string(),
        env_component_id: "env-1".to_string(),
        model_component_id: "model-1".to_string(),
        driver_defaults: rlmesh::binding::runtime::DriverDefaults::of(
            rlmesh::binding::Edition::E2026_12,
        ),
        env_contract: EnvContract {
            observation_space: Some(SpaceSpec::default()),
            action_space: Some(SpaceSpec::default()),
            num_envs: 1,
            ..Default::default()
        },
        num_envs: 1,
        episode_seeds: Vec::new(),
        base_seed: None,
        seed_key: "TestEnv-v0".to_string(),
        max_episodes: Some(1),
        trial_index_base: None,
        max_episode_steps: None,
        max_episode_seconds: None,
        close_env_on_end: true,
        close_model_on_end: false,
        subset_step: false,
        limits: Default::default(),
    }
}

pub fn payload<const N: usize>(data: [u8; N]) -> Bytes {
    Bytes::copy_from_slice(&data)
}

#[derive(Clone)]
pub struct VectorTestEnv {
    pub reset_seeds: Arc<Mutex<Vec<Vec<i64>>>>,
    pub reset_options: Arc<Mutex<Vec<Option<MetaMap>>>>,
    pub closed: Arc<AtomicBool>,
    pub terminal_after: Vec<usize>,
    pub lane_step: Vec<usize>,
    pub pending_autoreset: Vec<bool>,
}

impl VectorTestEnv {
    pub fn new(terminal_after: Vec<usize>) -> Self {
        let n = terminal_after.len();
        Self {
            reset_seeds: Arc::new(Mutex::new(Vec::new())),
            reset_options: Arc::new(Mutex::new(Vec::new())),
            closed: Arc::new(AtomicBool::new(false)),
            terminal_after,
            lane_step: vec![0; n],
            pending_autoreset: vec![false; n],
        }
    }
}

#[async_trait]
impl RuntimeEnv for VectorTestEnv {
    async fn reset(&mut self, request: EnvResetRequest) -> Result<RuntimeEnvReset, RuntimeError> {
        self.reset_seeds
            .lock()
            .expect("reset seed recorder lock poisoned")
            .push(request.seeds);
        self.reset_options
            .lock()
            .expect("reset option recorder lock poisoned")
            .push(request.options);
        let n = self.terminal_after.len();
        self.lane_step = vec![0; n];
        self.pending_autoreset = vec![false; n];
        Ok(RuntimeEnvReset {
            observation: vec![payload([0])],
            infos: None,
            endpoint_total_ns: None,
            phases: EndpointPhases::default(),
        })
    }

    async fn step(&mut self, _request: EnvStepRequest) -> Result<RuntimeEnvStep, RuntimeError> {
        let n = self.terminal_after.len();
        let mut rewards = vec![1.0; n];
        let mut terminated = vec![false; n];
        let mut final_info = false;
        let mut rolled = false;

        for lane in 0..n {
            if self.pending_autoreset[lane] {
                rolled = true;
                self.pending_autoreset[lane] = false;
                self.lane_step[lane] = 0;
                rewards[lane] = 0.0;
            } else {
                self.lane_step[lane] += 1;
                if self.lane_step[lane] >= self.terminal_after[lane] {
                    terminated[lane] = true;
                    final_info |= lane == 0;
                    self.pending_autoreset[lane] = true;
                }
            }
        }

        let infos = vector_infos(if rolled { "roll" } else { "step" }, n, final_info);
        Ok(RuntimeEnvStep {
            observation: vec![payload([0])],
            rewards,
            terminated,
            truncated: vec![false; n],
            infos: Some(infos),
            endpoint_total_ns: None,
            phases: EndpointPhases::default(),
        })
    }

    async fn close(&mut self, _timeout: Duration) -> Result<(), String> {
        self.closed.store(true, Ordering::SeqCst);
        Ok(())
    }
}

pub fn vector_infos(phase: &str, lanes: usize, lane0_ended: bool) -> MetaMap {
    let mut infos = info_map("phase", phase);
    if lane0_ended {
        let per_lane =
            |item: &dyn Fn(usize) -> MetaValue| MetaValue::List((0..lanes).map(item).collect());
        infos.insert(
            "final_info".to_string(),
            per_lane(&|lane| {
                MetaValue::Map(if lane == 0 {
                    meta_map("success", MetaValue::Int(0))
                } else {
                    MetaMap::default()
                })
            }),
        );
        infos.insert(
            "_final_info".to_string(),
            per_lane(&|lane| MetaValue::Bool(lane == 0)),
        );
    }
    infos
}

pub fn vector_spec(num_envs: usize, max_episodes: u64) -> RuntimeSessionSpec {
    RuntimeSessionSpec {
        session_id: "session-vec".to_string(),
        env_id: "VectorTestEnv-v0".to_string(),
        env_component_id: "env-vec".to_string(),
        model_component_id: "model-vec".to_string(),
        env_contract: EnvContract {
            num_envs: num_envs as u32,
            autoreset_mode: AutoresetMode::NextStep,
            ..one_episode_spec().env_contract
        },
        num_envs,
        seed_key: "VectorTestEnv-v0".to_string(),
        max_episodes: Some(max_episodes),
        ..one_episode_spec()
    }
}

pub fn delivered_steps(ledger: &[LedgerEntry]) -> Vec<i64> {
    ledger
        .iter()
        .flat_map(|(rows, own)| rows.iter().map(|row| row.0).chain([own.0]))
        .collect()
}

pub fn ledger_per_episode(model: &TestModel) -> Vec<(String, Vec<LedgerEntry>)> {
    let ledger = model.ledger.lock().expect("ledger poisoned").clone();
    let predicts: Vec<String> = model
        .lifecycle
        .lock()
        .expect("lifecycle lock poisoned")
        .iter()
        .filter(|(call, _)| *call == "predict")
        .map(|(_, ids)| ids.join(","))
        .collect();
    assert_eq!(predicts.len(), ledger.len());
    let mut episodes: Vec<(String, Vec<_>)> = Vec::new();
    for (id, entry) in predicts.into_iter().zip(ledger) {
        match episodes.iter_mut().find(|(known, _)| *known == id) {
            Some((_, entries)) => entries.push(entry),
            None => episodes.push((id, vec![entry])),
        }
    }
    episodes
}

pub fn trial_spec(episodes: u64, declared: &[&str]) -> RuntimeSessionSpec {
    let mut spec = one_episode_spec();
    spec.max_episodes = Some(episodes);
    declare_reset_options(&mut spec, declared);
    spec
}

pub fn declare_reset_options(spec: &mut RuntimeSessionSpec, declared: &[&str]) {
    if declared.is_empty() {
        return;
    }
    let options = MetaValue::List(
        declared
            .iter()
            .map(|key| MetaValue::String((*key).to_string()))
            .collect(),
    );
    spec.env_contract.metadata = Some(meta_map(
        rlmesh::binding::runtime::ENV_RESET_OPTIONS_KEY,
        options,
    ));
}

pub fn recorded_trial(options: &Option<MetaMap>) -> Option<i64> {
    match options.as_ref()?.get("trial_index")? {
        MetaValue::Int(value) => Some(*value),
        _ => None,
    }
}

#[derive(Clone)]
pub struct LaneTestEnv {
    pub inner: Arc<Mutex<LaneTestState>>,
    pub lanes: Vec<(usize, Duration)>,
    pub closed: Arc<AtomicUsize>,
}

#[derive(Default)]
pub struct LaneTestState {
    pub resets: Vec<(u32, Option<i64>)>,
    pub step: Vec<usize>,
}

impl LaneTestEnv {
    pub fn new(lanes: Vec<(usize, Duration)>) -> Self {
        let n = lanes.len();
        Self {
            inner: Arc::new(Mutex::new(LaneTestState {
                resets: Vec::new(),
                step: vec![0; n],
            })),
            lanes,
            closed: Arc::new(AtomicUsize::new(0)),
        }
    }
}

#[async_trait]
impl RuntimeEnv for LaneTestEnv {
    async fn reset(&mut self, request: EnvResetRequest) -> Result<RuntimeEnvReset, RuntimeError> {
        assert_eq!(
            request.env_indices.len(),
            1,
            "lane resets name exactly one lane"
        );
        let lane = request.env_indices[0] as usize;
        let mut state = self.inner.lock().expect("lane env state lock poisoned");
        state
            .resets
            .push((lane as u32, request.seeds.first().copied()));
        state.step[lane] = 0;
        Ok(RuntimeEnvReset {
            observation: vec![payload([0])],
            infos: None,
            endpoint_total_ns: None,
            phases: EndpointPhases::default(),
        })
    }

    async fn step(&mut self, request: EnvStepRequest) -> Result<RuntimeEnvStep, RuntimeError> {
        assert_eq!(
            request.env_indices.len(),
            1,
            "lane steps name exactly one lane"
        );
        let lane = request.env_indices[0] as usize;
        let (length, latency) = self.lanes[lane];
        tokio::time::sleep(latency).await;
        let mut state = self.inner.lock().expect("lane env state lock poisoned");
        state.step[lane] += 1;
        let done = state.step[lane] >= length;
        Ok(RuntimeEnvStep {
            observation: vec![payload([0])],
            rewards: vec![1.0],
            terminated: vec![done],
            truncated: vec![false],
            infos: None,
            endpoint_total_ns: None,
            phases: EndpointPhases::default(),
        })
    }

    async fn close(&mut self, _timeout: Duration) -> Result<(), String> {
        self.closed.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

pub fn lane_spec(num_envs: usize, max_episodes: u64, seeds: Vec<i64>) -> RuntimeSessionSpec {
    RuntimeSessionSpec {
        env_contract: EnvContract {
            autoreset_mode: AutoresetMode::Disabled,
            ..vector_spec(num_envs, max_episodes).env_contract
        },
        episode_seeds: seeds,
        subset_step: true,
        ..vector_spec(num_envs, max_episodes)
    }
}

#[derive(Clone, Default)]
pub struct EndlessEnv {
    pub inner: Arc<Mutex<EndlessEnvState>>,
}

#[derive(Default)]
pub struct EndlessEnvState {
    pub resets: usize,
    pub steps: usize,
}

#[async_trait]
impl RuntimeEnv for EndlessEnv {
    async fn reset(&mut self, _request: EnvResetRequest) -> Result<RuntimeEnvReset, RuntimeError> {
        self.inner.lock().expect("endless env lock poisoned").resets += 1;
        Ok(RuntimeEnvReset {
            observation: vec![payload([0])],
            infos: None,
            endpoint_total_ns: None,
            phases: EndpointPhases::default(),
        })
    }

    async fn step(&mut self, _request: EnvStepRequest) -> Result<RuntimeEnvStep, RuntimeError> {
        self.inner.lock().expect("endless env lock poisoned").steps += 1;
        Ok(RuntimeEnvStep {
            observation: vec![payload([0])],
            rewards: vec![1.0],
            terminated: vec![false],
            truncated: vec![false],
            infos: None,
            endpoint_total_ns: None,
            phases: EndpointPhases::default(),
        })
    }

    async fn close(&mut self, _timeout: Duration) -> Result<(), String> {
        Ok(())
    }
}

/// A vector env under `NEXT_STEP` autoreset whose observation byte mixes the lane, its step in the
/// episode and the action it last acted on, so feeding a lane any other action changes what it
/// observes next. `played` holds, per lane, the actions each episode acted on. A request that names
/// lanes (`env_indices`) resets or steps only those, as a lane endpoint does.
#[derive(Clone)]
pub struct EchoVectorEnv {
    pub first_lane: u8,
    pub terminal_after: Vec<usize>,
    pub played: Arc<Mutex<Vec<Vec<Vec<u8>>>>>,
    lanes: Arc<Mutex<Vec<(usize, u8, bool)>>>,
}

impl EchoVectorEnv {
    pub fn new(first_lane: u8, terminal_after: Vec<usize>) -> Self {
        Self {
            first_lane,
            played: Arc::new(Mutex::new(vec![Vec::new(); terminal_after.len()])),
            lanes: Arc::new(Mutex::new(vec![(0, 0, false); terminal_after.len()])),
            terminal_after,
        }
    }

    pub fn lane_played(&self, lane: usize) -> Vec<Vec<u8>> {
        self.played.lock().expect("played lock poisoned")[lane].clone()
    }

    fn observation(&self, lanes: &[(usize, u8, bool)], named: &[usize]) -> Vec<Bytes> {
        let bytes: Vec<u8> = named
            .iter()
            .map(|&lane| {
                let (step, last, _) = lanes[lane];
                (self.first_lane + lane as u8)
                    .wrapping_mul(50)
                    .wrapping_add((step as u8).wrapping_mul(7))
                    .wrapping_add(last)
            })
            .collect();
        vec![Bytes::from(bytes)]
    }

    fn named(&self, env_indices: &[u32]) -> Vec<usize> {
        if env_indices.is_empty() {
            (0..self.terminal_after.len()).collect()
        } else {
            env_indices.iter().map(|&lane| lane as usize).collect()
        }
    }
}

#[async_trait]
impl RuntimeEnv for EchoVectorEnv {
    async fn reset(&mut self, request: EnvResetRequest) -> Result<RuntimeEnvReset, RuntimeError> {
        let named = self.named(&request.env_indices);
        let mut lanes = self.lanes.lock().expect("lane lock poisoned");
        let mut played = self.played.lock().expect("played lock poisoned");
        for &lane in &named {
            lanes[lane] = (0, 0, false);
            played[lane].push(Vec::new());
        }
        Ok(RuntimeEnvReset {
            observation: self.observation(&lanes, &named),
            infos: None,
            endpoint_total_ns: None,
            phases: EndpointPhases::default(),
        })
    }

    async fn step(&mut self, request: EnvStepRequest) -> Result<RuntimeEnvStep, RuntimeError> {
        let named = self.named(&request.env_indices);
        let n = named.len();
        let actions = request.action.first().expect("one action leaf");
        assert_eq!(
            actions.len(),
            n,
            "a step carries one action per lane it names"
        );
        let mut lanes = self.lanes.lock().expect("lane lock poisoned");
        let mut played = self.played.lock().expect("played lock poisoned");
        let mut terminated = vec![false; n];
        for (row, &lane) in named.iter().enumerate() {
            let (step, last, rolling) = &mut lanes[lane];
            if *rolling {
                *rolling = false;
                *step = 0;
                *last = 0;
                played[lane].push(Vec::new());
                continue;
            }
            played[lane]
                .last_mut()
                .expect("an episode in progress")
                .push(actions[row]);
            *last = actions[row];
            *step += 1;
            if *step >= self.terminal_after[lane] {
                terminated[row] = true;
                *rolling = true;
            }
        }
        Ok(RuntimeEnvStep {
            observation: self.observation(&lanes, &named),
            rewards: vec![1.0; n],
            terminated,
            truncated: vec![false; n],
            infos: None,
            endpoint_total_ns: None,
            phases: EndpointPhases::default(),
        })
    }
}

/// Answers every row with a chunk derived from its own observation byte: frame `j` is
/// `observation + j`. Records each predict's row count and, per episode, the steps it was shown.
/// It answers `chunk + surplus` frames; a run replans every `chunk`. On a stamped route it keeps
/// each episode's frames by the step they run at, as a previous-action adapter does: from one
/// past its last frame or the request's step, after forgetting those the request's starts cut.
#[derive(Clone, Default)]
pub struct EchoModel {
    pub chunk: usize,
    pub surplus: usize,
    pub wants_history: bool,
    pub rows: Arc<Mutex<Vec<usize>>>,
    pub shown: Arc<Mutex<Vec<(String, i64, u8)>>>,
    pub ledger: Arc<Mutex<std::collections::BTreeMap<String, std::collections::BTreeMap<i64, u8>>>>,
    /// Episodes the driver evicted, and those a later predict carried again.
    pub evicted: Arc<Mutex<Vec<String>>>,
    /// Says it does not honour chunk starts, as a model server of an earlier build.
    pub ignores_starts: bool,
    pub revived: Arc<Mutex<Vec<String>>>,
}

#[async_trait]
impl ModelHandler for EchoModel {
    async fn predict(&mut self, observation: ModelObservation) -> rlmesh::Result<Vec<SpaceValue>> {
        Ok(self.predict_chunked(observation).await?.actions)
    }

    async fn takes_chunk_starts(&mut self) -> rlmesh::Result<bool> {
        Ok(!self.ignores_starts)
    }

    async fn reset_adapter(
        &mut self,
        _env_id: &str,
        episode_ids: Vec<String>,
    ) -> rlmesh::Result<()> {
        self.evicted
            .lock()
            .expect("evicted poisoned")
            .extend(episode_ids);
        Ok(())
    }

    async fn predict_chunked(
        &mut self,
        observation: ModelObservation,
    ) -> rlmesh::Result<PredictFrames> {
        self.rows
            .lock()
            .expect("row recorder poisoned")
            .push(observation.num_envs);
        let first_leaf = |leaves: Option<&Vec<Bytes>>| {
            leaves
                .and_then(|leaves| leaves.first())
                .expect("an observation leaf")
                .to_vec()
        };
        {
            let evicted = self.evicted.lock().expect("evicted poisoned");
            let carried = observation
                .history
                .iter()
                .flat_map(|frame| &frame.episodes)
                .chain(&observation.route.episodes);
            self.revived.lock().expect("revived poisoned").extend(
                carried
                    .filter(|episode| evicted.contains(&episode.episode_id))
                    .map(|episode| episode.episode_id.clone()),
            );
        }
        let mut shown = self.shown.lock().expect("shown recorder poisoned");
        for frame in &observation.history {
            let rows = first_leaf(frame.observation.as_ref());
            for (episode, byte) in frame.episodes.iter().zip(rows) {
                shown.push((episode.episode_id.clone(), frame.step, byte));
            }
        }
        let bytes = first_leaf(observation.observation.as_ref());
        for (episode, &byte) in observation.route.episodes.iter().zip(&bytes) {
            shown.push((
                episode.episode_id.clone(),
                observation.step.unwrap_or(-1),
                byte,
            ));
        }
        assert_eq!(bytes.len(), observation.num_envs, "one byte per row");
        if let Some(step) = observation.step {
            let mut ledger = self.ledger.lock().expect("ledger poisoned");
            for &(row, start) in &observation.starts {
                let episode = &observation.route.episodes[row as usize].episode_id;
                if let Some(frames) = ledger.get_mut(episode) {
                    frames.retain(|&at, _| at < start);
                }
            }
            for (episode, &byte) in observation.route.episodes.iter().zip(&bytes) {
                let frames = ledger.entry(episode.episode_id.clone()).or_default();
                let from = frames
                    .keys()
                    .next_back()
                    .map_or(step, |last| step.max(last + 1));
                let returned = self.chunk + self.surplus;
                // Action `k` is meant for `k` ticks after the observation; a lone one plays late.
                let first = if returned == 1 { from } else { step };
                for (at, offset) in (first..).zip(0..returned) {
                    if at >= from {
                        frames.insert(at, byte.wrapping_add(offset as u8));
                    }
                }
            }
        }
        let frame = |offset: usize| -> Vec<SpaceValue> {
            bytes
                .iter()
                .map(|byte| action(byte.wrapping_add(offset as u8)))
                .collect()
        };
        Ok(PredictFrames {
            actions: frame(0),
            replay: (1..self.chunk + self.surplus).map(frame).collect(),
        })
    }
}

pub async fn echo_run(env: EchoVectorEnv, model: EchoModel, max_episodes: u64) {
    echo_run_with(env, model, max_episodes, false).await;
}

/// [`echo_run`], with each lane its own endpoint when `subset_step` is set.
pub async fn echo_run_with(
    env: EchoVectorEnv,
    model: EchoModel,
    max_episodes: u64,
    subset_step: bool,
) {
    echo_run_delayed(env, model, max_episodes, subset_step, 0).await;
}

/// [`echo_run_with`] under an inference delay of `delay` steps.
pub async fn echo_run_delayed(
    env: EchoVectorEnv,
    model: EchoModel,
    max_episodes: u64,
    subset_step: bool,
    delay: u32,
) -> rlmesh::binding::runtime::RuntimeReport {
    let horizon = model.chunk as u32;
    let model = EchoModel {
        surplus: model.surplus.max(delay as usize),
        ..model
    };
    echo_run_scheduled(env, model, max_episodes, subset_step, (horizon, delay)).await
}

/// Runs `model`, which returns `chunk + surplus` actions whatever the `(replan_every, latency)`.
pub async fn echo_run_scheduled(
    env: EchoVectorEnv,
    model: EchoModel,
    max_episodes: u64,
    subset_step: bool,
    (horizon, delay): (u32, u32),
) -> rlmesh::binding::runtime::RuntimeReport {
    let history = model.wants_history;
    let spec = RuntimeSessionSpec {
        subset_step,
        ..vector_spec(env.terminal_after.len(), max_episodes)
    };
    let contract = contract(&spec);
    RuntimeDriver::new(
        spec,
        env,
        model,
        contract,
        Arc::new(RecordingHooks::default()),
    )
    .with_history(history)
    .with_schedule(
        rlmesh::binding::runtime::ChunkSchedule::new(horizon, delay, 1, None)
            .expect("a valid schedule"),
    )
    .run()
    .await
    .expect("the echo route completes")
}
