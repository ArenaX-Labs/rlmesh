use super::*;

use rlmesh::binding::runtime::{
    ChunkSchedule, EnvPlayRequest, EpisodeCompletedEvent, LogEvent, LogLevel, PlayEnded,
    RenderNeeds, RuntimeEnvContext, RuntimeEnvTick, RuntimeReport, StepCompletedEvent, StreamNeeds,
};
use rlmesh_protocol::wire::PlayStop;
use tokio::sync::Notify;

/// An env whose server is gone by its first render and by lane 1's first step or play.
#[derive(Clone)]
struct Leaving {
    env: LaneTestEnv,
    plays: bool,
    asked: Arc<Mutex<Vec<String>>>,
    /// Lane 1 waits for this before it finds the server gone.
    leave: Option<Arc<Notify>>,
    /// Told when lane 1 has found it gone. Lane 0's play returns only then.
    left: Option<Arc<Notify>>,
    /// Lane 0's play sends one tick once lane 1 has left, and never ends.
    stuck: bool,
    /// Lane 0's play fails by itself once lane 1 has left.
    jams: bool,
    /// Lane 0's play finds the server gone after this many ticks, which it sends together.
    stops_after: Option<u32>,
}

fn gone() -> RuntimeError {
    let gone = rlmesh::Error::Connection("the served env went away: it was told to stop".into());
    RuntimeError::env_rpc("env.step", 0, gone)
}

impl Leaving {
    fn new(lengths: &[usize], pause: Duration) -> Self {
        Self {
            env: LaneTestEnv::new(lengths.iter().map(|&length| (length, pause)).collect()),
            plays: true,
            asked: Arc::default(),
            leave: None,
            left: None,
            stuck: false,
            jams: false,
            stops_after: None,
        }
    }

    async fn ask(&self, what: &str, lane: u32) -> Result<(), RuntimeError> {
        self.asked
            .lock()
            .expect("asked")
            .push(format!("{what} {lane}"));
        if what == "reset" || (lane == 0 && what != "render") {
            return Ok(());
        }
        if let Some(leave) = &self.leave {
            leave.notified().await;
        }
        if let Some(left) = &self.left {
            left.notify_one();
        }
        Err(gone())
    }

    /// A run with one lane names none.
    fn named(env_indices: Vec<u32>) -> Vec<u32> {
        match env_indices.is_empty() {
            true => vec![0],
            false => env_indices,
        }
    }

    fn asked(&self) -> Vec<String> {
        self.asked.lock().expect("asked").clone()
    }
}

#[async_trait]
impl RuntimeEnv for Leaving {
    async fn reset(
        &mut self,
        mut request: EnvResetRequest,
    ) -> Result<RuntimeEnvReset, RuntimeError> {
        request.env_indices = Self::named(request.env_indices);
        self.ask("reset", request.env_indices[0]).await?;
        self.env.reset(request).await
    }

    async fn step(&mut self, mut request: EnvStepRequest) -> Result<RuntimeEnvStep, RuntimeError> {
        request.env_indices = Self::named(request.env_indices);
        self.ask("step", request.env_indices[0]).await?;
        self.env.step(request).await
    }

    async fn render(&mut self, lane: u32) -> Result<Option<Bytes>, RuntimeError> {
        self.ask("render", lane).await?;
        Ok(None)
    }

    fn plays(&self) -> bool {
        self.plays
    }

    async fn play(
        &mut self,
        request: EnvPlayRequest,
        ticks: tokio::sync::mpsc::UnboundedSender<RuntimeEnvTick>,
    ) -> Result<PlayEnded, RuntimeError> {
        let env_indices = Self::named(request.env_indices);
        self.ask("play", env_indices[0]).await?;
        if let Some(left) = self.left.as_ref().filter(|_| self.stuck) {
            left.notified().await;
        }
        let (mut played, mut stop) = (0, PlayStop::Count);
        let mut together = Vec::new();
        for action in request.actions {
            let env_indices = env_indices.clone();
            let step = self
                .env
                .step(EnvStepRequest {
                    env_indices,
                    action,
                })
                .await?;
            let ended = step.terminated[0];
            let tick = RuntimeEnvTick {
                offset: played,
                step,
                observed: true,
                renders: Vec::new(),
            };
            match self.stops_after {
                Some(_) => together.push(tick),
                None => drop(ticks.send(tick)),
            }
            if self.stuck {
                std::future::pending::<()>().await;
            }
            played += 1;
            if self.stops_after == Some(played) {
                together.into_iter().for_each(|tick| drop(ticks.send(tick)));
                return Err(gone());
            }
            if ended {
                stop = PlayStop::EpisodeEnd;
                break;
            }
        }
        if let Some(left) = &self.left {
            left.notified().await;
        }
        if self.jams {
            let jammed = rlmesh::Error::environment("the gripper jammed");
            return Err(RuntimeError::env_rpc("env.play", 0, jammed));
        }
        Ok(PlayEnded { played, stop })
    }
}

struct Watching {
    renders: Option<RenderNeeds>,
    /// How long it takes over a step, on a paused clock.
    takes: Option<Duration>,
    cancels: Option<tokio_util::sync::CancellationToken>,
    /// The step it ends every episode at.
    ends_at: Option<usize>,
    steps: AtomicUsize,
    completed: AtomicUsize,
    warnings: Mutex<Vec<String>>,
    /// Told when an episode has completed.
    ended: Arc<Notify>,
}

impl Watching {
    fn new(renders: Option<RenderNeeds>) -> Self {
        Self {
            renders,
            takes: None,
            cancels: None,
            ends_at: None,
            steps: AtomicUsize::new(0),
            completed: AtomicUsize::new(0),
            warnings: Mutex::default(),
            ended: Arc::default(),
        }
    }

    fn heard(&self) -> (usize, usize) {
        (
            self.steps.load(Ordering::SeqCst),
            self.completed.load(Ordering::SeqCst),
        )
    }

    fn warned_of_the_frame_at(&self, tick: u64) {
        let warnings = self.warnings.lock().expect("warnings");
        let [warning] = warnings.as_slice() else {
            panic!("one warning: {warnings:?}")
        };
        let frame = format!("did not render lane 0 at tick {tick} of episode");
        assert!(warning.contains(&frame), "{warning}");
        assert!(warning.contains("went away"), "{warning}");
    }
}

#[async_trait]
impl RuntimeHooks for Watching {
    fn stream_needs(&self, _route: &RuntimeEnvContext) -> StreamNeeds {
        let mut needs = StreamNeeds::none();
        needs.renders = self.renders;
        needs.ends_episodes = self.ends_at.is_some();
        needs
    }

    fn directive(&self, episode_id: Option<&str>) -> rlmesh::Flow {
        match episode_id {
            Some(_) if self.ends_at == Some(self.heard().0) => rlmesh::Flow::EndEpisode(None),
            _ => rlmesh::Flow::Continue,
        }
    }

    async fn step_completed(&self, _event: StepCompletedEvent) -> Result<(), HookError> {
        if let Some(takes) = self.takes {
            tokio::time::advance(takes).await;
            tokio::task::yield_now().await;
        }
        if let Some(cancellation) = &self.cancels {
            cancellation.cancel();
        }
        self.steps.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    async fn log(&self, event: LogEvent) -> Result<(), HookError> {
        if event.level == LogLevel::Warn {
            self.warnings.lock().expect("warnings").push(event.message);
        }
        Ok(())
    }

    async fn episode_completed(&self, _event: EpisodeCompletedEvent) -> Result<(), HookError> {
        self.completed.fetch_add(1, Ordering::SeqCst);
        self.ended.notify_one();
        Ok(())
    }
}

async fn run(
    spec: RuntimeSessionSpec,
    env: &Leaving,
    hooks: &Arc<Watching>,
    cancellation: tokio_util::sync::CancellationToken,
) -> Result<RuntimeReport, RuntimeError> {
    let model = TestModel {
        replay_frames: 3,
        ..TestModel::default()
    };
    new_driver(spec, env.clone(), model, hooks.clone())
        .with_schedule(ChunkSchedule::new(4, 0, 1, None).expect("a valid schedule"))
        .run_with_cancellation(cancellation)
        .await
}

fn went_away(result: Result<RuntimeReport, RuntimeError>) {
    let error = result.expect_err("the env went away");
    assert!(error.to_string().contains("told to stop"), "{error}");
    let RuntimeError::EnvRpc {
        source: Some(source),
        ..
    } = error
    else {
        panic!("a failed call of the env: {error}")
    };
    let source = source.downcast_ref();
    assert!(
        matches!(source, Some(rlmesh::Error::Connection(_))),
        "{source:?}"
    );
}

fn at_the_end() -> RenderNeeds {
    let mut needs = RenderNeeds::every(100);
    needs.at_episode_end = true;
    needs
}

#[tokio::test]
async fn a_step_whose_frame_finds_the_env_gone_is_kept_and_no_other_follows() {
    let mut env = Leaving::new(&[9], Duration::ZERO);
    env.plays = false;
    let hooks = Arc::new(Watching::new(Some(RenderNeeds::every(1))));

    went_away(
        run(
            lane_spec(1, 1, Vec::new()),
            &env,
            &hooks,
            Default::default(),
        )
        .await,
    );

    assert_eq!(hooks.heard(), (1, 0));
    hooks.warned_of_the_frame_at(1);
    assert_eq!(env.asked(), ["reset 0", "step 0", "render 0"]);
}

#[tokio::test]
async fn a_play_s_last_tick_whose_frame_finds_the_env_gone_is_kept() {
    for episodes in [1, 2] {
        let env = Leaving::new(&[3], Duration::ZERO);
        let hooks = Arc::new(Watching::new(Some(at_the_end())));

        let spec = lane_spec(1, episodes, Vec::new());
        let result = run(spec, &env, &hooks, Default::default()).await;

        match episodes {
            1 => assert_eq!(result.expect("all was played").total_steps, 3),
            _ => went_away(result),
        }
        assert_eq!(hooks.heard(), (3, 1));
        hooks.warned_of_the_frame_at(3);
        assert_eq!(env.asked(), ["reset 0", "play 0", "render 0"]);
    }
}

#[tokio::test(start_paused = true)]
async fn a_step_that_a_time_cap_ends_is_kept_when_its_frame_finds_the_env_gone() {
    for episodes in [1, 2] {
        let env = Leaving::new(&[9], Duration::from_secs(1));
        let hooks = Arc::new(Watching::new(Some(at_the_end())));

        let mut spec = lane_spec(1, episodes, Vec::new());
        spec.max_episode_seconds = Some(2.0);
        let result = run(spec, &env, &hooks, Default::default()).await;

        match episodes {
            1 => assert_eq!(result.expect("all was played").total_steps, 2),
            _ => went_away(result),
        }
        assert_eq!(hooks.heard(), (2, 1));
        hooks.warned_of_the_frame_at(2);
        assert_eq!(env.asked(), ["reset 0", "step 0", "step 0", "render 0"]);
    }
}

#[tokio::test(start_paused = true)]
async fn slow_hooks_hear_of_every_tick_that_was_played_before_the_env_was_gone() {
    let env = Leaving::new(&[9, 9], Duration::ZERO);
    let mut hooks = Watching::new(None);
    let spec = lane_spec(2, 2, Vec::new());
    hooks.takes = Some(spec.limits.service_close_timeout * 2);
    let hooks = Arc::new(hooks);

    went_away(run(spec, &env, &hooks, Default::default()).await);

    assert_eq!(hooks.heard(), (4, 0));
}

#[tokio::test]
async fn a_reset_held_back_by_its_play_is_not_sent_once_the_env_is_gone() {
    let hooks = Arc::new(Watching::new(None));
    let mut env = Leaving::new(&[2, 9], Duration::ZERO);
    env.leave = Some(Arc::clone(&hooks.ended));
    env.left = Some(Arc::default());

    went_away(
        run(
            lane_spec(2, 4, Vec::new()),
            &env,
            &hooks,
            Default::default(),
        )
        .await,
    );

    assert_eq!(hooks.heard(), (2, 1));
    let resets = env
        .asked()
        .iter()
        .filter(|a| a.starts_with("reset"))
        .count();
    assert_eq!(resets, 2);
}

#[tokio::test]
async fn an_env_s_own_error_after_the_env_is_gone_is_logged() {
    let log = tempfile::NamedTempFile::new().expect("a log");
    let subscriber = tracing_subscriber::fmt()
        .with_writer(Arc::new(log.reopen().expect("a log")))
        .with_ansi(false)
        .finish();
    let _logging = tracing::subscriber::set_default(subscriber);
    let mut env = Leaving::new(&[9, 9], Duration::ZERO);
    env.left = Some(Arc::default());
    env.jams = true;
    let hooks = Arc::new(Watching::new(None));

    let spec = lane_spec(2, 2, Vec::new());
    went_away(run(spec, &env, &hooks, Default::default()).await);

    assert_eq!(hooks.heard(), (4, 0));
    let log = std::fs::read_to_string(log.path()).expect("a log");
    let told: Vec<_> = log.lines().filter(|l| l.contains("jammed")).collect();
    assert_eq!(told.len(), 1, "{log}");
    assert!(told[0].contains("WARN"), "{log}");
}

#[tokio::test]
async fn a_hook_that_ends_the_episode_inside_a_cut_play_leaves_the_run_its_reason() {
    for at in [1, 2, 3] {
        let mut env = Leaving::new(&[9], Duration::ZERO);
        env.stops_after = Some(3);
        let mut hooks = Watching::new(None);
        hooks.ends_at = Some(at);
        let hooks = Arc::new(hooks);

        let spec = lane_spec(1, 2, vec![1, 2]);
        went_away(run(spec, &env, &hooks, Default::default()).await);

        assert_eq!(hooks.heard(), (at, 1));
        assert_eq!(env.asked(), ["reset 0", "play 0"]);
    }
}

/// A vector env that resets its own lanes, whose server is gone after `steps` steps.
#[derive(Clone)]
struct Rolling {
    env: VectorTestEnv,
    steps: usize,
}

#[async_trait]
impl RuntimeEnv for Rolling {
    async fn reset(&mut self, request: EnvResetRequest) -> Result<RuntimeEnvReset, RuntimeError> {
        self.env.reset(request).await
    }

    async fn step(&mut self, request: EnvStepRequest) -> Result<RuntimeEnvStep, RuntimeError> {
        if self.steps == 0 {
            return Err(gone());
        }
        self.steps -= 1;
        self.env.step(request).await
    }
}

#[tokio::test]
async fn episodes_that_end_on_the_last_step_before_the_env_is_gone_complete() {
    let env = Rolling {
        env: VectorTestEnv::new(vec![2, 2]),
        steps: 2,
    };
    let hooks = Arc::new(Watching::new(None));
    let result = new_driver(vector_spec(2, 9), env, TestModel::default(), hooks.clone())
        .run()
        .await;

    went_away(result);
    assert_eq!(hooks.heard(), (2, 2));
}

#[tokio::test(start_paused = true)]
async fn a_cancel_ends_the_wait_for_answers_of_an_env_that_is_gone() {
    let mut env = Leaving::new(&[9, 9], Duration::ZERO);
    env.left = Some(Arc::default());
    env.stuck = true;
    let cancellation = tokio_util::sync::CancellationToken::new();
    let mut hooks = Watching::new(None);
    hooks.cancels = Some(cancellation.clone());
    let hooks = Arc::new(hooks);
    let spec = lane_spec(2, 2, Vec::new());
    let sooner = spec.limits.service_close_timeout / 2;

    let result = tokio::time::timeout(sooner, run(spec, &env, &hooks, cancellation))
        .await
        .expect("the run does not wait for the answers first");

    let error = result.expect_err("the run was cancelled");
    assert!(
        matches!(error, RuntimeError::RouteCancelled { .. }),
        "{error}"
    );
    assert_eq!(hooks.heard(), (1, 0));
}
