use super::*;
use async_trait::async_trait;
use std::time::Duration;

struct SleepyEnv {
    obs_space: spaces::SpaceSpec,
    action_space: spaces::SpaceSpec,
    env_contract: spaces::EnvContract,
    delay: Duration,
    threads: std::sync::Arc<std::sync::Mutex<Vec<std::thread::ThreadId>>>,
    drop_block: Duration,
    blocks_in_place: bool,
    blocks_on_a_runtime: bool,
    planned: std::sync::Arc<std::sync::Mutex<Vec<usize>>>,
}

impl Drop for SleepyEnv {
    fn drop(&mut self) {
        std::thread::sleep(self.drop_block);
    }
}

impl SleepyEnv {
    fn new(
        delay: Duration,
        threads: std::sync::Arc<std::sync::Mutex<Vec<std::thread::ThreadId>>>,
    ) -> Self {
        let obs_space = spaces::spaces::BoxSpaceBuilder::scalar(0.0, 255.0, vec![1])
            .dtype(spaces::DType::Uint8)
            .build()
            .unwrap();
        let action_space = spaces::spaces::BoxSpaceBuilder::scalar(0.0, 1.0, vec![1])
            .dtype(spaces::DType::Uint8)
            .build()
            .unwrap();
        let env_contract = spaces::EnvContract {
            id: "SleepyEnv-v0".to_string(),
            autoreset_mode: Default::default(),
            observation_space: Some(obs_space.clone()),
            action_space: Some(action_space.clone()),
            metadata: None,
            render_mode: String::new(),
            num_envs: 1,
        };
        Self {
            obs_space,
            action_space,
            env_contract,
            delay,
            threads,
            drop_block: Duration::ZERO,
            blocks_in_place: false,
            blocks_on_a_runtime: false,
            planned: std::sync::Arc::default(),
        }
    }

    fn obs() -> spaces::SpaceValue {
        spaces::SpaceValue::Box(
            spaces::Tensor::from_vec(vec![0], vec![1], spaces::DType::Uint8).unwrap(),
        )
    }
}

#[async_trait]
impl Env for SleepyEnv {
    fn observation_space(&self) -> &spaces::SpaceSpec {
        &self.obs_space
    }

    fn action_space(&self) -> &spaces::SpaceSpec {
        &self.action_space
    }

    fn env_contract(&self) -> &spaces::EnvContract {
        &self.env_contract
    }

    async fn reset(
        &mut self,
        _req: spaces::request::ResetRequest,
    ) -> std::result::Result<spaces::request::ResetResult, spaces::EnvRuntimeError> {
        self.threads
            .lock()
            .unwrap()
            .push(std::thread::current().id());
        Ok(spaces::request::ResetResult {
            observation: Some(Self::obs()),
            info: None,
            episode_id: None,
        })
    }

    async fn step(
        &mut self,
        _req: spaces::request::StepRequest,
    ) -> std::result::Result<spaces::request::StepResult, spaces::EnvRuntimeError> {
        self.threads
            .lock()
            .unwrap()
            .push(std::thread::current().id());
        std::thread::sleep(self.delay);
        if self.blocks_in_place {
            tokio::task::block_in_place(|| ());
        }
        if self.blocks_on_a_runtime {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("a client's runtime")
                .block_on(tokio::time::sleep(Duration::from_millis(1)));
        }
        Ok(spaces::request::StepResult {
            observation: Some(Self::obs()),
            reward: 1.0,
            terminated: false,
            truncated: false,
            info: None,
        })
    }

    async fn plan(
        &mut self,
        actions: Vec<spaces::SpaceValue>,
    ) -> std::result::Result<(), spaces::EnvRuntimeError> {
        self.threads
            .lock()
            .unwrap()
            .push(std::thread::current().id());
        self.planned.lock().unwrap().push(actions.len());
        Ok(())
    }

    async fn render(
        &mut self,
        _req: RenderRequest,
    ) -> std::result::Result<RenderResult, spaces::EnvRuntimeError> {
        Ok(RenderResult::default())
    }

    async fn close(
        &mut self,
        _req: CloseRequest,
    ) -> std::result::Result<spaces::request::CloseResult, spaces::EnvRuntimeError> {
        Ok(spaces::request::CloseResult)
    }
}

#[test]
fn lanes_must_agree_with_lane_0_on_the_env_contract() {
    let threads = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut odd = SleepyEnv::new(Duration::ZERO, std::sync::Arc::clone(&threads));
    odd.env_contract.metadata = Some(MetaMap::from([(
        "action_role".to_string(),
        MetaValue::String("delta".to_string()),
    )]));
    let envs = vec![
        SleepyEnv::new(Duration::ZERO, std::sync::Arc::clone(&threads)),
        odd,
    ];
    let err = LaneEnv::new(envs)
        .err()
        .expect("mismatched lanes must be refused");
    assert!(
        err.to_string().contains("lane 1 disagrees with lane 0"),
        "{err}"
    );
}

#[test]
fn dropping_the_endpoint_joins_the_lane_threads_that_own_the_envs() {
    let threads = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let envs = (0..2)
        .map(|_| SleepyEnv::new(Duration::ZERO, std::sync::Arc::clone(&threads)))
        .collect();
    let lanes = LaneEnv::new(envs).expect("matching lanes");

    drop(lanes);

    assert_eq!(
        std::sync::Arc::strong_count(&threads),
        1,
        "lane threads must be joined (and their envs dropped) by LaneEnv::drop"
    );
}

#[test]
fn dropping_the_endpoint_gives_up_on_a_wedged_lane_instead_of_hanging() {
    let threads = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut wedged = SleepyEnv::new(Duration::ZERO, std::sync::Arc::clone(&threads));
    wedged.drop_block = Duration::from_secs(600);
    let lanes = LaneEnv::new(vec![wedged])
        .expect("one lane")
        .with_join_grace(Duration::from_millis(20));

    let (done, dropped) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        drop(lanes);
        let _ = done.send(());
    });

    dropped
        .recv_timeout(Duration::from_secs(30))
        .expect("LaneEnv::drop must give up on a wedged lane after the grace");
}

#[tokio::test]
async fn a_lane_call_may_block_in_place() {
    // A Python env callback can drop a Zenoh session, which blocks in place; that must not panic the lane.
    let threads = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut env = SleepyEnv::new(Duration::ZERO, threads);
    env.blocks_in_place = true;
    let lanes = LaneEnv::new(vec![env]).expect("one lane");
    let (result, _) = lanes
        .step(0, spaces::request::StepRequest::default(), true)
        .await
        .expect("step");
    assert_eq!(result.reward, 1.0);
}

#[tokio::test]
async fn a_lane_call_may_run_a_runtime_of_its_own() {
    let threads = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut env = SleepyEnv::new(Duration::ZERO, threads);
    env.blocks_on_a_runtime = true;
    let lanes = LaneEnv::new(vec![env]).expect("one lane");
    let (result, _) = lanes
        .step(0, spaces::request::StepRequest::default(), true)
        .await
        .expect("step");
    assert_eq!(result.reward, 1.0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lanes_plan_runs_on_its_thread_in_order_with_its_steps() {
    let threads = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let env = SleepyEnv::new(Duration::ZERO, std::sync::Arc::clone(&threads));
    let planned = std::sync::Arc::clone(&env.planned);
    let lanes = LaneEnv::new(vec![env]).unwrap();
    lanes
        .plan(0, vec![SleepyEnv::obs(), SleepyEnv::obs()], true)
        .await
        .unwrap();
    lanes
        .step(
            0,
            spaces::request::StepRequest {
                action: Some(SleepyEnv::obs()),
                timeout_ms: 0,
            },
            true,
        )
        .await
        .unwrap();
    assert_eq!(*planned.lock().unwrap(), vec![2]);
    let seen = threads.lock().unwrap().clone();
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0], seen[1]);
}

#[tokio::test]
async fn a_lane_s_own_call_that_waited_for_its_thread_past_the_stop_never_reaches_the_env() {
    let step = spaces::request::StepRequest::default;
    let threads = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let env = SleepyEnv::new(Duration::ZERO, std::sync::Arc::clone(&threads));
    let lanes = LaneEnv::new(vec![env]).unwrap();
    let stop = tokio_util::sync::CancellationToken::new();
    lanes.stopped_by(stop.clone());
    let (holding, wait) = std::sync::mpsc::channel::<()>();
    let (go, gone) = std::sync::mpsc::channel::<()>();
    let holder = std::thread::spawn({
        let threads = std::sync::Arc::clone(&threads);
        move || {
            let _held = threads.lock().unwrap();
            holding.send(()).unwrap();
            gone.recv().unwrap();
        }
    });
    wait.recv().unwrap();
    let mut calls = (
        Box::pin(lanes.step(0, step(), false)),
        Box::pin(lanes.step(0, step(), true)),
        Box::pin(lanes.step(0, step(), false)),
    );
    assert!(futures::poll!(&mut calls.0).is_pending());
    assert!(futures::poll!(&mut calls.1).is_pending());
    assert!(futures::poll!(&mut calls.2).is_pending());
    stop.cancel();
    go.send(()).unwrap();
    calls.0.await.unwrap();
    let refused = calls.1.await.map(drop).unwrap_err().to_string();
    assert!(refused.contains("the env stopped serving"), "{refused}");
    calls.2.await.unwrap();
    holder.join().unwrap();
    assert_eq!(threads.lock().unwrap().len(), 2);
}
