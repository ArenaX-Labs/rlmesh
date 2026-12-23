use super::*;

#[tokio::test(flavor = "multi_thread")]
async fn malformed_actions_are_recoverable_before_python_callbacks() {
    let env = crate::gate::attach(|py| {
        pyo3::types::PyModule::from_code(
            py,
            pyo3::ffi::c_str!(
                r#"import gymnasium as gym
class Env:
    observation_space = gym.spaces.Discrete(2)
    action_space = gym.spaces.Dict({'nested': gym.spaces.Dict({'choice': gym.spaces.Discrete(3)})})
    def reset(self, **kwargs): return 0, {}
    def step(self, action): return 0, 0.0, False, False, {}
    def close(self): pass
env = Env()
"#
            ),
            pyo3::ffi::c_str!("test_actions.py"),
            pyo3::ffi::c_str!("test_actions"),
        )
        .unwrap()
        .getattr("env")
        .unwrap()
        .unbind()
    });
    let mut env = PyEnvironment::new(env, false).unwrap();
    if !matches!(env.dispatch, Dispatch::Facade(..)) {
        env.dispatch = Dispatch::Pinned;
    }
    for policy in [
        ValidationPolicy::Warn,
        ValidationPolicy::Strict,
        ValidationPolicy::Off,
    ] {
        env.policy = policy;
        for (fields, text) in [
            (BTreeMap::new(), "$.nested: missing key 'choice'"),
            (
                BTreeMap::from([
                    ("choice".into(), SpaceValue::Discrete(1)),
                    ("extra".into(), SpaceValue::Discrete(0)),
                ]),
                "$.nested: unexpected key 'extra'",
            ),
        ] {
            let action = SpaceValue::Dict(BTreeMap::from([(
                "nested".into(),
                SpaceValue::Dict(fields),
            )]));
            let err = env
                .step_single(SingleStepRequest {
                    action: Some(action.clone()),
                    timeout_ms: 0,
                })
                .await
                .unwrap_err();
            assert_eq!(err.code, EnvErrorCode::InvalidAction);
            assert!(err.is_recoverable);
            assert_eq!(err.message, text);
            let err = env
                .step_vector(EnvStepRequest {
                    actions: vec![action],
                    ..Default::default()
                })
                .await
                .unwrap_err();
            assert!(matches!(err, EnvRuntimeError::InvalidValue(ref message) if message == text));
        }
        assert!(
            env.step_single(SingleStepRequest {
                action: None,
                timeout_ms: 0,
            })
            .await
            .is_ok()
        );
    }
}

const FILMED: &std::ffi::CStr = pyo3::ffi::c_str!(
    r#"import numpy as np, gymnasium as gym
class Filmed(gym.Env):
    """Its frame is its lane, its seed (else which episode it is on) and its step."""
    metadata = {'render_modes': ['rgb_array']}
    render_mode = 'rgb_array'
    observation_space = gym.spaces.Box(0.0, 1.0, (2,), np.float32)
    action_space = gym.spaces.Discrete(5)
    def __init__(self, lane): self.lane, self.seed, self.steps, self.resets = lane, 0, 0, 0
    def reset(self, *, seed=None, options=None):
        self.resets += 1
        self.seed, self.steps = self.resets if seed is None else seed, 0
        return np.zeros(2, np.float32), {}
    def step(self, action):
        self.steps += 1
        return np.zeros(2, np.float32), 1.0, self.steps >= 5 + self.seed % 3, False, {}
    def render(self): return np.full((2, 2, 3), (self.lane, self.seed, self.steps), np.uint8)
    def close(self): pass
lanes = [Filmed(lane) for lane in range(3)]
vector = gym.vector.SyncVectorEnv([lambda lane=lane: Filmed(lane) for lane in range(3)])
class Tiled(gym.vector.SyncVectorEnv):
    def render(self): return np.concatenate(super().render(), axis=1)
tiled = Tiled([lambda lane=lane: Filmed(lane) for lane in range(3)])
"#
);

struct Chunks(usize);

#[async_trait]
impl rlmesh::binding::model::ModelHandler for Chunks {
    async fn predict(
        &mut self,
        observation: rlmesh::binding::model::ModelObservation,
    ) -> rlmesh::Result<Vec<SpaceValue>> {
        Ok(vec![SpaceValue::Discrete(0); observation.num_envs])
    }

    async fn predict_chunked(
        &mut self,
        observation: rlmesh::binding::model::ModelObservation,
    ) -> rlmesh::Result<rlmesh::binding::model::PredictFrames> {
        let actions = vec![SpaceValue::Discrete(0); observation.num_envs];
        Ok(rlmesh::binding::model::PredictFrames {
            replay: vec![actions.clone(); self.0 - 1],
            actions,
        })
    }
}

/// The frames an observer got: the lane, seed (else episode) and step it was on, and what
/// the frame shows.
#[derive(Default)]
struct Film {
    lanes: rlmesh::binding::lock::Mutex<BTreeMap<u32, [i64; 3]>>,
    frames: rlmesh::binding::lock::Mutex<Vec<([i64; 3], [u8; 3])>>,
}

impl Film {
    fn keep(&self, renders: &[(u32, bytes::Bytes)]) {
        for (lane, png) in renders {
            let on = self.lanes.lock().unwrap()[lane];
            let shown = image::load_from_memory(png).unwrap().to_rgb8()[(0, 0)].0;
            self.frames.lock().unwrap().push((on, shown));
        }
    }
}

#[async_trait]
impl rlmesh::binding::RuntimeHooks for Film {
    async fn episode_started(
        &self,
        event: rlmesh::binding::EpisodeStartedEvent,
    ) -> Result<(), rlmesh::binding::HookError> {
        let lane = u32::try_from(event.env_index).unwrap();
        let mut lanes = self.lanes.lock().unwrap();
        let episode = lanes.get(&lane).map_or(1, |on| on[1] + 1);
        lanes.insert(lane, [lane.into(), event.seed.unwrap_or(episode), 0]);
        Ok(())
    }

    async fn observation_emitted(
        &self,
        event: rlmesh::binding::ObservationEmittedEvent,
    ) -> Result<(), rlmesh::binding::HookError> {
        self.keep(&event.renders);
        Ok(())
    }

    async fn step_completed(
        &self,
        event: rlmesh::binding::StepCompletedEvent,
    ) -> Result<(), rlmesh::binding::HookError> {
        let first = event.route.lane.unwrap_or(0);
        for (lane, _) in (first..).zip(&event.rewards) {
            self.lanes.lock().unwrap().get_mut(&lane).unwrap()[2] += 1;
        }
        self.keep(&event.renders);
        Ok(())
    }

    fn stream_needs(
        &self,
        _route: &rlmesh::binding::runtime::RuntimeEnvContext,
    ) -> rlmesh::binding::runtime::StreamNeeds {
        let mut renders = rlmesh::binding::runtime::RenderNeeds::every(1);
        renders.at_reset = true;
        let mut needs = rlmesh::binding::runtime::StreamNeeds::none();
        needs.renders = Some(renders);
        needs
    }
}

/// The frames of a run of six episodes on `served`: three lanes, a vector env, or a vector env
/// that renders its lanes as one frame.
async fn film(chunk: u32, served: &str, seeds: &[i64]) -> Vec<[i64; 3]> {
    use rlmesh::binding::env::{WireEnvAdapter, WireLaneAdapter};
    use rlmesh::binding::runtime::{ChunkSchedule, RuntimeDriver, RuntimeSessionSpec};
    let served = crate::gate::attach(|py| {
        let module = pyo3::types::PyModule::from_code(
            py,
            FILMED,
            pyo3::ffi::c_str!("test_filmed.py"),
            pyo3::ffi::c_str!("test_filmed"),
        )
        .unwrap();
        let env = module.getattr(served).unwrap();
        let env = match env.extract() {
            Ok(lanes) => build_lane_server_env(lanes, false),
            Err(_) => build_vector_server_env(env.unbind(), false),
        };
        match env.unwrap() {
            PyServerEnv::Vector(vector) => {
                Arc::new(WireEnvAdapter::new(*vector).unwrap()) as Arc<dyn rlmesh::lockstep::Served>
            }
            PyServerEnv::Lanes(lanes) => Arc::new(WireLaneAdapter::new(lanes).unwrap()),
        }
    });
    let binding = rlmesh::lockstep::bind_env("127.0.0.1:0/lanes")
        .await
        .unwrap();
    let address = binding.address();
    let shutdown = tokio_util::sync::CancellationToken::new();
    tokio::spawn(binding.serve(
        served,
        rlmesh::lockstep::ServeOptions::default(),
        shutdown.clone(),
    ));
    let env = rlmesh::binding::model::LockstepEnv::connect(&address, Default::default())
        .await
        .unwrap();
    let film = Arc::new(Film::default());
    let spec = RuntimeSessionSpec {
        session_id: "filmed".into(),
        env_id: "filmed".into(),
        env_component_id: "env".into(),
        model_component_id: "model".into(),
        driver_defaults: env.driver_defaults().clone(),
        env_contract: env.contract.clone(),
        num_envs: env.num_envs,
        episode_seeds: seeds.to_vec(),
        base_seed: None,
        seed_key: String::new(),
        max_episodes: Some(6),
        trial_index_base: None,
        max_episode_steps: None,
        max_episode_seconds: None,
        close_env_on_end: false,
        close_model_on_end: false,
        subset_step: env.subset_step,
        limits: Default::default(),
    };
    let model = Chunks(chunk as usize);
    let report = RuntimeDriver::new(spec, env.env, model, env.contract, film.clone())
        .with_schedule(ChunkSchedule::new(chunk, 0, 1, None).unwrap())
        .run()
        .await
        .unwrap();
    shutdown.cancel();
    assert_eq!(
        report.transport.unwrap().plays > 0,
        chunk > 1,
        "chunk {chunk}"
    );
    let mut frames = film.frames.lock().unwrap().clone();
    frames.sort_unstable();
    for (event, shown) in &frames {
        assert_eq!(*event, shown.map(i64::from), "chunk {chunk}");
    }
    frames.iter().map(|(event, _)| *event).collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_observer_gets_every_lanes_frames_of_a_python_env_in_plays_and_in_steps() {
    let seeds = [21, 22, 23, 24, 25, 26];
    for (served, seeds, lanes, episodes) in [
        ("lanes", &seeds[..], 3, &seeds[..]),
        ("vector", &[], 3, &[1, 1, 1, 2, 2, 2]),
        ("tiled", &[], 1, &[1, 2]),
    ] {
        let mut every_frame: Vec<[i64; 2]> = episodes
            .iter()
            .flat_map(|&id| (0..=5 + id % 3).map(move |step| [id, step]))
            .collect();
        every_frame.sort_unstable();
        for chunk in [1, 4] {
            let filmed = film(chunk, served, seeds).await;
            let filmed_lanes: HashSet<i64> = filmed.iter().map(|frame| frame[0]).collect();
            assert_eq!(
                filmed_lanes,
                (0..lanes).collect(),
                "{served}, chunk {chunk}"
            );
            let mut frames: Vec<[i64; 2]> =
                filmed.iter().map(|&[_, id, step]| [id, step]).collect();
            frames.sort_unstable();
            assert_eq!(frames, every_frame, "{served}, chunk {chunk}");
        }
    }
}
