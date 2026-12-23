use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use rlmesh_session::wire::{ParticipantId, TickLanes};
use rlmesh_spaces::leaves::encode_leaf_slab;
use rlmesh_spaces::{AutoresetMode, BoxBounds, BoxSpec, DType, SpaceKind, Tensor, UniformBounds};

use super::*;
use crate::lockstep::map::GymEnvInfo;

pub(crate) fn space() -> SpaceSpec {
    SpaceSpec {
        shape: vec![2],
        dtype: DType::Float32,
        spec: Some(SpaceKind::Box(BoxSpec {
            bounds: Some(BoxBounds::Uniform(UniformBounds {
                low: -1e6,
                high: 1e6,
            })),
        })),
    }
}

pub(crate) fn value(a: f32, b: f32) -> SpaceValue {
    let bytes = [a, b].iter().flat_map(|x| x.to_le_bytes()).collect();
    SpaceValue::Box(Tensor::from_vec(bytes, vec![2], DType::Float32).unwrap())
}

pub(crate) fn first(value: &SpaceValue) -> f32 {
    let SpaceValue::Box(tensor) = value else {
        panic!("{value:?}");
    };
    f32::from_le_bytes(tensor.to_contiguous_bytes()[..4].try_into().unwrap())
}

pub(crate) type Planned = (Vec<u32>, Vec<Vec<f32>>);

/// Lane `l` observes `[ticks since its reset, sum of its actions' first values]`, its reward is the
/// action's first value, and its episode ends after `ends_at` ticks.
pub(crate) struct Ticker {
    pub(crate) lanes: u32,
    pub(crate) subset: bool,
    pub(crate) ends_at: u64,
    pub(crate) pause: Duration,
    pub(crate) stall_at: Option<(u64, Duration)>,
    pub(crate) render_pause: Duration,
    /// Without yielding, as an env computing in one poll does.
    pub(crate) holds_thread: Vec<(u64, Duration)>,
    pub(crate) fail_at: Option<u64>,
    pub(crate) held_at: Option<(u64, Arc<tokio::sync::Semaphore>)>,
    pub(crate) reset_fails: std::sync::atomic::AtomicBool,
    pub(crate) panics_at: Option<u64>,
    pub(crate) plan_panics: bool,
    /// A paused clock does not advance while a blocking thread runs.
    pub(crate) off_runtime: bool,
    pub(crate) state: Mutex<Vec<(u64, f32)>>,
    pub(crate) steps: AtomicU64,
    stepped: tokio::sync::Notify,
    pub(crate) plans: Mutex<Vec<Planned>>,
    pub(crate) renders: AtomicU64,
    /// A render finds that this fired on its way to the env.
    pub(crate) stops_in_render: Option<CancellationToken>,
    pub(crate) chunk: Option<i64>,
}

impl Ticker {
    pub(crate) fn new(lanes: u32, ends_at: u64) -> Self {
        Self {
            lanes,
            subset: lanes > 1,
            ends_at,
            pause: Duration::ZERO,
            stall_at: None,
            render_pause: Duration::ZERO,
            holds_thread: Vec::new(),
            fail_at: None,
            held_at: None,
            reset_fails: false.into(),
            panics_at: None,
            plan_panics: false,
            off_runtime: true,
            state: Mutex::new(vec![(0, 0.0); lanes as usize]),
            steps: AtomicU64::new(0),
            stepped: tokio::sync::Notify::new(),
            plans: Mutex::default(),
            renders: AtomicU64::new(0),
            stops_in_render: None,
            chunk: None,
        }
    }

    pub(crate) async fn until_steps(&self, count: u64) {
        loop {
            let stepped = self.stepped.notified();
            tokio::pin!(stepped);
            stepped.as_mut().enable();
            if self.steps.load(Ordering::SeqCst) >= count {
                return;
            }
            stepped.await;
        }
    }

    fn picked(&self, lanes: &[u32]) -> Vec<usize> {
        if lanes.is_empty() {
            (0..self.lanes as usize).collect()
        } else {
            lanes.iter().map(|&lane| lane as usize).collect()
        }
    }
}

pub(crate) fn chunked(lanes: u32, chunk: Option<i64>) -> EnvContract {
    EnvContract {
        id: "Ticker-v0".into(),
        action_space: Some(space()),
        observation_space: Some(space()),
        metadata: chunk.map(|chunk| {
            [(
                crate::ENV_CHUNK_KEY.to_string(),
                rlmesh_spaces::meta::MetaValue::Int(chunk),
            )]
            .into_iter()
            .collect()
        }),
        render_mode: String::new(),
        num_envs: lanes,
        autoreset_mode: AutoresetMode::Disabled,
    }
}

#[async_trait]
impl Served for Ticker {
    fn contract(&self) -> EnvContract {
        chunked(self.lanes, self.chunk)
    }

    fn subset_step(&self) -> bool {
        self.subset
    }

    fn steps_off_runtime(&self) -> bool {
        self.off_runtime
    }

    async fn reset(
        &self,
        lanes: &[u32],
        _seeds: Vec<i64>,
        _options: Option<MetaMap>,
    ) -> Result<Reset, EnvironmentError> {
        let mut state = self.state.lock().unwrap();
        let picked = self.picked(lanes);
        for &lane in &picked {
            state[lane] = (0, 0.0);
            if self.reset_fails.swap(false, Ordering::SeqCst) {
                return Err(EnvironmentError {
                    code: ErrorCode::Internal,
                    message: "the toy failed to reset".into(),
                    is_recoverable: true,
                    class: None,
                });
            }
        }
        Ok(Reset {
            observations: picked.iter().map(|_| value(0.0, 0.0)).collect(),
            info: None,
        })
    }

    async fn step(
        &self,
        lanes: &[u32],
        actions: Vec<SpaceValue>,
    ) -> Result<Step, EnvironmentError> {
        let next = self.steps.load(Ordering::SeqCst) + 1;
        let pause = match self.stall_at {
            Some((at, pause)) if at == next => pause,
            _ => self.pause,
        };
        nap(pause).await;
        if let Some(&(_, held)) = self.holds_thread.iter().find(|(at, _)| *at == next) {
            let (gate, waiting) = std::sync::mpsc::channel::<()>();
            let _ = waiting.recv_timeout(held);
            drop(gate);
        }
        let n = self.steps.fetch_add(1, Ordering::SeqCst) + 1;
        self.stepped.notify_waiters();
        if let Some((at, go)) = &self.held_at {
            let lane = self.picked(lanes)[0];
            let tick = self.state.lock().unwrap()[lane].0 + 1;
            if tick == *at {
                go.acquire().await.unwrap().forget();
            }
        }
        assert_ne!(self.panics_at, Some(n), "the toy panicked");
        if self.fail_at == Some(n) {
            return Err(EnvironmentError {
                code: ErrorCode::Internal,
                message: "the toy failed".into(),
                is_recoverable: false,
                class: None,
            });
        }
        let mut state = self.state.lock().unwrap();
        let mut step = Step::default();
        for (lane, action) in self.picked(lanes).into_iter().zip(&actions) {
            let a = first(action);
            state[lane].0 += 1;
            state[lane].1 += a;
            step.observations
                .push(value(state[lane].0 as f32, state[lane].1));
            step.rewards.push(f64::from(a));
            step.terminated.push(state[lane].0 >= self.ends_at);
            step.truncated.push(false);
        }
        Ok(step)
    }

    async fn render(&self, lane: u32) -> Result<Option<Vec<u8>>, EnvironmentError> {
        nap(self.render_pause).await;
        if let Some(stop) = &self.stops_in_render {
            stop.cancel();
            return Err(GymError::Stopped.to_failure());
        }
        self.renders.fetch_add(1, Ordering::SeqCst);
        let ticks = self.state.lock().unwrap()[lane as usize].0;
        Ok(Some(format!("frame {lane} {ticks}").into_bytes()))
    }

    async fn plan(
        &self,
        lanes: &[u32],
        actions: Vec<Vec<SpaceValue>>,
    ) -> Result<(), EnvironmentError> {
        let firsts = actions
            .iter()
            .map(|tick| tick.iter().map(first).collect())
            .collect();
        self.plans.lock().unwrap().push((lanes.to_vec(), firsts));
        if self.plan_panics {
            nap(self.pause).await;
            panic!("the toy's plan panicked");
        }
        Ok(())
    }

    async fn close(&self) -> Result<(), EnvironmentError> {
        Ok(())
    }
}

async fn nap(pause: Duration) {
    if !pause.is_zero() {
        tokio::time::sleep(pause).await;
    }
}

pub(crate) fn served(env: Arc<Ticker>) -> GymEnv {
    let info = GymEnvInfo {
        contract: chunked(env.lanes, env.chunk),
        workflow_edition: String::new(),
        capabilities: Vec::new(),
        driver_defaults: None,
    };
    let mut map = GymMap::new(info, crate::lockstep::session::GYM_HZ).unwrap();
    crate::lockstep::pair::describe(&ParticipantId::new("ticker").unwrap(), &mut map).unwrap();
    GymEnv::new(env, map)
}

/// Tick-major, as a play's commands.
pub(crate) fn commands(gym: &GymEnv, firsts: &[f32], lanes: usize) -> Vec<PartValues> {
    let values: Vec<SpaceValue> = firsts.iter().map(|&a| value(a, 0.0)).collect();
    let leaves = encode_leaf_slab(&values, &space()).unwrap();
    let rows = firsts.len();
    assert_eq!(rows % lanes, 0);
    tagged(
        &gym.map().action,
        map::pack(&gym.map().action, &leaves, rows).unwrap(),
    )
}

#[derive(Default)]
struct Sent(Vec<LockstepTicks>);

impl TickOut for Sent {
    fn send(&mut self, ticks: LockstepTicks) -> Result<(), GymError> {
        self.0.push(ticks);
        Ok(())
    }
}

fn play(gym: &GymEnv, start: u64, firsts: &[f32]) -> LockstepPlay {
    LockstepPlay {
        start,
        count: firsts.len() as u32,
        commands: commands(gym, firsts, 1),
        max_hold_us: 60_000_000,
        max_reply_bytes: 1 << 20,
        observe_stop: true,
        ..LockstepPlay::default()
    }
}

fn observed(ticks: &[LockstepTicks]) -> Vec<u32> {
    ticks
        .iter()
        .flat_map(|t| t.observations.iter().map(|o| o.tick))
        .collect()
}

#[tokio::test]
async fn a_play_runs_its_ticks_and_sends_the_last_tick_s_observation() {
    let env = Arc::new(Ticker::new(1, 100));
    let gym = served(Arc::clone(&env));
    let mut sent = Sent::default();
    let last = gym
        .play(
            play(&gym, 0, &[1.0, 2.0, 3.0, 4.0]),
            &mut sent,
            &CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(sent.0.is_empty());
    assert_eq!((last.first, last.count), (0, 4));
    assert_eq!(
        last.end,
        Some(PlayEnd {
            played: 4,
            stop: PlayStop::Count
        })
    );
    assert_eq!(observed(std::slice::from_ref(&last)), vec![3]);
    let rewards: Vec<f64> = last
        .reward
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    assert_eq!(rewards, vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(last.timing.len(), 4);
    assert!(last.timing[0].decode_ns.is_some() && last.timing[1].decode_ns.is_none());
    assert_eq!(env.steps.load(Ordering::SeqCst), 4);
}

#[tokio::test]
async fn a_play_stops_on_the_tick_an_episode_ends() {
    let env = Arc::new(Ticker::new(1, 3));
    let gym = served(Arc::clone(&env));
    let last = gym
        .play(
            play(&gym, 0, &[1.0; 8]),
            &mut Sent::default(),
            &CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(
        last.end,
        Some(PlayEnd {
            played: 3,
            stop: PlayStop::EpisodeEnd
        })
    );
    assert_eq!(&last.terminated[..], &[0, 0, 1]);
    assert_eq!(observed(&[last]), vec![2]);
    assert_eq!(env.steps.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn a_play_that_does_not_continue_its_lanes_plays_nothing() {
    let env = Arc::new(Ticker::new(1, 100));
    let gym = served(Arc::clone(&env));
    let cancel = CancellationToken::new();
    let refused = gym
        .play(play(&gym, 2, &[1.0]), &mut Sent::default(), &cancel)
        .await
        .unwrap();
    assert_eq!(
        refused.end,
        Some(PlayEnd {
            played: 0,
            stop: PlayStop::NotContinuous
        })
    );
    assert_eq!(env.steps.load(Ordering::SeqCst), 0);
    gym.play(play(&gym, 0, &[1.0, 1.0]), &mut Sent::default(), &cancel)
        .await
        .unwrap();
    let stepped = gym
        .handle(Request::Step(LockstepStep {
            commands: commands(&gym, &[1.0], 1),
            ..LockstepStep::default()
        }))
        .await;
    assert!(stepped.is_ok());
    let continued = gym
        .play(play(&gym, 3, &[1.0]), &mut Sent::default(), &cancel)
        .await
        .unwrap();
    assert_eq!(continued.end.unwrap().stop, PlayStop::Count);
    gym.handle(Request::Reset(LockstepReset::default()))
        .await
        .unwrap();
    let restarted = gym
        .play(play(&gym, 0, &[1.0]), &mut Sent::default(), &cancel)
        .await
        .unwrap();
    assert_eq!(restarted.end.unwrap().stop, PlayStop::Count);
}

#[tokio::test]
async fn ticks_are_packed_to_a_size_and_sent_at_once_when_waited_on() {
    let env = Arc::new(Ticker::new(1, 100));
    let gym = served(Arc::clone(&env));
    let mut every = play(&gym, 0, &[1.0; 6]);
    every.observe_every = true;
    every.max_reply_bytes = 1;
    let mut sent = Sent::default();
    let last = gym
        .play(every, &mut sent, &CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(sent.0.len(), 5);
    assert!(sent.0.iter().all(|t| t.count == 1 && t.end.is_none()));
    assert_eq!(observed(&sent.0), vec![0, 1, 2, 3, 4]);
    assert_eq!((last.first, last.count), (5, 1));

    let mut sparse = play(&gym, 6, &[1.0; 6]);
    sparse.observe_at = vec![2];
    sparse.renders = vec![TickLanes {
        tick: 4,
        lanes: vec![0],
    }];
    let mut sent = Sent::default();
    let last = gym
        .play(sparse, &mut sent, &CancellationToken::new())
        .await
        .unwrap();
    let firsts: Vec<(u32, u32)> = sent.0.iter().map(|t| (t.first, t.count)).collect();
    assert_eq!(
        firsts,
        vec![(0, 3), (3, 1), (4, 1)],
        "tick 3 leaves before tick 4's render, which could block"
    );
    assert_eq!(observed(&sent.0), vec![2]);
    assert_eq!(sent.0[2].renders[0].png, Bytes::from_static(b"frame 0 11"));
    assert_eq!((last.first, last.count, observed(&[last])), (5, 1, vec![5]));
}

#[tokio::test]
async fn the_stop_tick_carries_its_observation_only_when_the_play_asks() {
    let gym = served(Arc::new(Ticker::new(1, 100)));
    let mut asked = play(&gym, 0, &[1.0; 3]);
    let last = gym
        .play(
            asked.clone(),
            &mut Sent::default(),
            &CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(observed(&[last]), vec![2]);
    asked.start = 3;
    asked.observe_stop = false;
    let last = gym
        .play(asked, &mut Sent::default(), &CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(observed(&[last]), Vec::<u32>::new(), "not asked, not sent");
}

#[tokio::test]
async fn a_cancelled_play_stops_between_ticks() {
    struct CancelAfter(usize, CancellationToken);
    impl TickOut for CancelAfter {
        fn send(&mut self, _ticks: LockstepTicks) -> Result<(), GymError> {
            self.0 -= 1;
            if self.0 == 0 {
                self.1.cancel();
            }
            Ok(())
        }
    }
    let env = Arc::new(Ticker::new(1, 100));
    let gym = served(Arc::clone(&env));
    let cancel = CancellationToken::new();
    let mut every = play(&gym, 0, &[1.0; 8]);
    every.observe_every = true;
    every.max_reply_bytes = 1;
    let stopped = gym
        .play(every, &mut CancelAfter(3, cancel.clone()), &cancel)
        .await;
    assert!(matches!(stopped, Err(GymError::Closed(_))), "{stopped:?}");
    assert_eq!(env.steps.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn a_stopped_server_s_env_gets_no_reset_step_plan_or_render() {
    let mut toy = Ticker::new(1, 100);
    toy.chunk = Some(1);
    let env = Arc::new(toy);
    let stop = CancellationToken::new();
    let gym = served(Arc::clone(&env)).stopped_by(stop.clone());
    let step = || {
        Request::Step(LockstepStep {
            commands: commands(&gym, &[1.0], 1),
            ..LockstepStep::default()
        })
    };
    gym.handle(step()).await.unwrap();
    let before = env.state.lock().unwrap().clone();

    stop.cancel();
    let plan = LockstepPlan {
        count: 1,
        commands: commands(&gym, &[1.0], 1),
        ..LockstepPlan::default()
    };
    let refused = [
        gym.handle(step()).await.map(drop),
        gym.handle(Request::Reset(LockstepReset::default()))
            .await
            .map(drop),
        gym.plan(plan).await,
        gym.render(0).await.map(drop),
    ];
    for refused in refused {
        assert!(matches!(refused, Err(GymError::Stopped)), "{refused:?}");
    }
    assert_eq!(*env.state.lock().unwrap(), before);
    assert!(env.plans.lock().unwrap().is_empty());
}

#[tokio::test]
async fn a_render_that_the_stop_overtakes_on_its_way_is_refused_as_the_server_s() {
    let stop = CancellationToken::new();
    let mut toy = Ticker::new(1, 100);
    toy.stops_in_render = Some(stop.clone());
    let gym = served(Arc::new(toy)).stopped_by(stop);
    let refused = gym.render(0).await;
    assert!(matches!(refused, Err(GymError::Stopped)), "{refused:?}");
}

#[tokio::test]
async fn the_tick_a_server_is_stopped_in_leaves_without_a_render() {
    let go = Arc::new(tokio::sync::Semaphore::new(0));
    let mut toy = Ticker::new(1, 100);
    toy.held_at = Some((1, Arc::clone(&go)));
    let env = Arc::new(toy);
    let stop = CancellationToken::new();
    let gym = served(Arc::clone(&env)).stopped_by(stop.clone());
    let mut asked = play(&gym, 0, &[1.0; 3]);
    asked.renders = vec![TickLanes {
        tick: 0,
        lanes: vec![0],
    }];
    let mut sent = Sent::default();
    let cancel = CancellationToken::new();
    let stopping = async {
        env.until_steps(1).await;
        stop.cancel();
        go.add_permits(1);
    };
    let (played, ()) = tokio::join!(gym.play(asked, &mut sent, &cancel), stopping);

    assert!(matches!(played, Err(GymError::Stopped)), "{played:?}");
    assert_eq!(sent.0.iter().map(|ticks| ticks.count).sum::<u32>(), 1);
    assert_eq!(env.renders.load(Ordering::SeqCst), 0);
}

#[tokio::test(start_paused = true)]
async fn a_send_that_fails_mid_step_lets_the_step_finish_and_stops_before_the_next() {
    struct Gone;
    impl TickOut for Gone {
        fn send(&mut self, _ticks: LockstepTicks) -> Result<(), GymError> {
            Err(GymError::Closed("the reader went away".into()))
        }
    }
    let mut toy = Ticker::new(1, 100);
    toy.stall_at = Some((2, Duration::from_millis(50)));
    let env = Arc::new(toy);
    let gym = served(Arc::clone(&env));
    let mut slow = play(&gym, 0, &[1.0; 4]);
    slow.max_hold_us = 5_000;
    let stopped = gym.play(slow, &mut Gone, &CancellationToken::new()).await;
    assert!(matches!(stopped, Err(GymError::Closed(_))), "{stopped:?}");
    assert_eq!(
        env.steps.load(Ordering::SeqCst),
        2,
        "step 2 ran to its end after tick 1's send failed during it, and no step 3 began"
    );
    let next = gym
        .play(
            play(&gym, 2, &[1.0]),
            &mut Sent::default(),
            &CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(
        next.end.map(|end| end.stop),
        Some(PlayStop::Count),
        "the env counted step 2, so a play from 2 continues"
    );
}

#[tokio::test]
async fn a_failure_partway_sends_the_ticks_before_it_then_fails() {
    let mut toy = Ticker::new(1, 100);
    toy.fail_at = Some(4);
    let env = Arc::new(toy);
    let gym = served(Arc::clone(&env));
    let mut sent = Sent::default();
    let long = play(&gym, 0, &[1.0; 8]);
    let failed = gym.play(long, &mut sent, &CancellationToken::new()).await;
    assert!(matches!(failed, Err(GymError::Env(_))), "{failed:?}");
    let played: Vec<(u32, u32)> = sent.0.iter().map(|t| (t.first, t.count)).collect();
    assert_eq!(played, vec![(0, 3)]);
}

#[tokio::test]
async fn a_chunking_env_gets_each_block_before_its_first_tick() {
    let mut toy = Ticker::new(1, 100);
    toy.chunk = Some(3);
    let env = Arc::new(toy);
    let gym = served(Arc::clone(&env));
    let chunked = play(&gym, 0, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    gym.play(chunked, &mut Sent::default(), &CancellationToken::new())
        .await
        .unwrap();
    let plans = env.plans.lock().unwrap().clone();
    let blocks: Vec<Vec<f32>> = plans
        .iter()
        .map(|(_, ticks)| ticks.iter().map(|lanes| lanes[0]).collect())
        .collect();
    assert_eq!(
        blocks,
        vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0], vec![7.0]]
    );
    let plan = |count: u32| LockstepPlan {
        lanes: Vec::new(),
        count,
        commands: commands(&gym, &vec![8.0; count as usize], 1),
    };
    for (count, why) in [
        (2, "off the chunk's boundary: the episode is at tick 7"),
        (0, "no actions"),
    ] {
        assert!(gym.plan(plan(count)).await.is_err(), "{why}");
    }
    gym.handle(Request::Reset(LockstepReset::default()))
        .await
        .unwrap();
    assert!(gym.plan(plan(4)).await.is_err(), "more than one chunk of 3");
    gym.plan(plan(2)).await.unwrap();
    assert_eq!(
        env.plans.lock().unwrap().last().unwrap().1,
        vec![vec![8.0], vec![8.0]],
        "a short chunk from the reset is the author's"
    );
    assert_eq!(
        env.plans.lock().unwrap().len(),
        4,
        "no refused plan reached the env"
    );
}

#[tokio::test]
async fn a_plan_is_refused_unless_every_lane_it_names_is_on_a_chunk_boundary() {
    let mut toy = Ticker::new(2, 100);
    toy.chunk = Some(3);
    let env = Arc::new(toy);
    let gym = served(Arc::clone(&env));
    let mut lane1 = play(&gym, 0, &[1.0]);
    lane1.lanes = vec![1];
    gym.play(lane1, &mut Sent::default(), &CancellationToken::new())
        .await
        .unwrap();
    let plans = env.plans.lock().unwrap().len();
    let plan = |lanes: Vec<u32>, count: u32| LockstepPlan {
        commands: commands(&gym, &vec![1.0; count as usize * lanes.len()], lanes.len()),
        lanes,
        count,
    };
    for (lanes, count, why) in [
        (vec![0, 1], 3, "lane 1 is at tick 1 of its episode"),
        (vec![1, 0], 3, "in either order"),
        (vec![0], 0, "no actions, on a boundary"),
    ] {
        assert!(gym.plan(plan(lanes, count)).await.is_err(), "{why}");
    }
    gym.plan(plan(vec![0], 3)).await.unwrap();
    assert_eq!(
        env.plans.lock().unwrap().len(),
        plans + 1,
        "only the valid plan reached the env"
    );
}

#[tokio::test]
async fn a_lane_scoped_play_counts_only_its_lanes() {
    let env = Arc::new(Ticker::new(3, 100));
    let gym = served(Arc::clone(&env));
    let cancel = CancellationToken::new();
    let mut lane1 = play(&gym, 0, &[1.0, 1.0]);
    lane1.lanes = vec![1];
    gym.play(lane1.clone(), &mut Sent::default(), &cancel)
        .await
        .unwrap();
    let mut lane2 = lane1.clone();
    lane2.lanes = vec![2];
    assert_eq!(
        gym.play(lane2, &mut Sent::default(), &cancel)
            .await
            .unwrap()
            .end
            .unwrap()
            .stop,
        PlayStop::Count
    );
    lane1.start = 2;
    assert_eq!(
        gym.play(lane1, &mut Sent::default(), &cancel)
            .await
            .unwrap()
            .end
            .unwrap()
            .stop,
        PlayStop::Count
    );
    assert_eq!(env.state.lock().unwrap()[1].0, 4);
}

#[tokio::test]
async fn a_play_after_an_episode_ended_on_the_last_tick_is_refused_until_a_step_or_reset() {
    let env = Arc::new(Ticker::new(1, 2));
    let gym = served(Arc::clone(&env));
    let cancel = CancellationToken::new();
    let ended = gym
        .play(play(&gym, 0, &[1.0, 1.0]), &mut Sent::default(), &cancel)
        .await
        .unwrap();
    assert_eq!(ended.end.unwrap().stop, PlayStop::EpisodeEnd);
    let stale = gym
        .play(play(&gym, 2, &[1.0]), &mut Sent::default(), &cancel)
        .await
        .unwrap();
    assert_eq!(stale.end.unwrap().stop, PlayStop::NotContinuous);
    assert_eq!(env.steps.load(Ordering::SeqCst), 2, "nothing played");
    gym.handle(Request::Reset(LockstepReset::default()))
        .await
        .unwrap();
    let after = gym
        .play(play(&gym, 0, &[1.0]), &mut Sent::default(), &cancel)
        .await
        .unwrap();
    assert_eq!(after.end.unwrap().stop, PlayStop::Count);
}

#[tokio::test]
async fn a_play_after_a_single_step_that_ended_an_episode_is_refused() {
    let env = Arc::new(Ticker::new(1, 1));
    let gym = served(Arc::clone(&env));
    let step = LockstepStep {
        commands: commands(&gym, &[1.0], 1),
        ..LockstepStep::default()
    };
    let ended = gym.handle(Request::Step(step)).await.unwrap();
    assert_eq!(&ended.terminated[..], &[1]);
    let stale = gym
        .play(
            play(&gym, 1, &[1.0]),
            &mut Sent::default(),
            &CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(stale.end.unwrap().stop, PlayStop::NotContinuous);
    assert_eq!(env.steps.load(Ordering::SeqCst), 1, "nothing played");
}

#[tokio::test]
async fn a_chunking_env_refuses_a_play_that_starts_inside_a_chunk() {
    let mut toy = Ticker::new(1, 100);
    toy.chunk = Some(3);
    let env = Arc::new(toy);
    let gym = served(Arc::clone(&env));
    gym.handle(Request::Step(LockstepStep {
        commands: commands(&gym, &[1.0], 1),
        ..LockstepStep::default()
    }))
    .await
    .unwrap();
    let inside = gym
        .play(
            play(&gym, 1, &[1.0, 1.0]),
            &mut Sent::default(),
            &CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(inside.end.unwrap().stop, PlayStop::NotContinuous);
}

#[tokio::test]
async fn a_play_renders_only_its_own_lanes() {
    let env = Arc::new(Ticker::new(2, 100));
    let gym = served(Arc::clone(&env));
    let mut other = play(&gym, 0, &[1.0]);
    other.lanes = vec![0];
    other.renders = vec![TickLanes {
        tick: 0,
        lanes: vec![1],
    }];
    let refused = gym
        .play(other, &mut Sent::default(), &CancellationToken::new())
        .await;
    assert!(
        matches!(&refused, Err(err) if err.to_string().contains("does not play")),
        "{refused:?}"
    );
    assert_eq!(env.steps.load(Ordering::SeqCst), 0);
}

#[derive(Default)]
struct Timed(Vec<(u32, u32, tokio::time::Instant)>);

impl TickOut for Timed {
    fn send(&mut self, ticks: LockstepTicks) -> Result<(), GymError> {
        self.0
            .push((ticks.first, ticks.count, tokio::time::Instant::now()));
        Ok(())
    }
}

#[tokio::test(start_paused = true)]
async fn a_slow_env_sends_each_tick_within_the_hold_and_a_fast_one_packs_them() {
    let mut toy = Ticker::new(1, 100);
    toy.pause = Duration::from_millis(40);
    let env = Arc::new(toy);
    let gym = served(Arc::clone(&env));
    let mut slow = play(&gym, 0, &[1.0; 4]);
    slow.max_hold_us = 5_000;
    let started = tokio::time::Instant::now();
    let mut sent = Timed::default();
    let last = gym
        .play(slow, &mut sent, &CancellationToken::new())
        .await
        .unwrap();
    let left: Vec<(u32, u32, u128)> = sent
        .0
        .iter()
        .map(|(first, count, at)| (*first, *count, (*at - started).as_millis()))
        .collect();
    assert_eq!(
        left,
        vec![(0, 1, 45), (1, 1, 85), (2, 1, 125)],
        "each tick leaves 5 ms after it was played, while the next step still runs"
    );
    assert_eq!((last.first, last.count), (3, 1));

    let fast = Arc::new(Ticker::new(1, 100));
    let gym = served(Arc::clone(&fast));
    let mut packed = play(&gym, 0, &[1.0; 16]);
    packed.max_hold_us = 5_000;
    let mut sent = Timed::default();
    let last = gym
        .play(packed, &mut sent, &CancellationToken::new())
        .await
        .unwrap();
    assert!(sent.0.is_empty(), "16 quick ticks ride one reply");
    assert_eq!(last.count, 16);
}

async fn a_fresh_link_after_a_panic(toy: Ticker, drop_caller: bool) {
    let env = Arc::new(toy);
    let gym = served(Arc::clone(&env));
    let mut lane0 = play(&gym, 0, &[1.0, 1.0]);
    lane0.lanes = vec![0];
    let gym: Arc<dyn LockstepHandler> = Arc::new(gym);
    let link = crate::lockstep::exchange::tests::link_to(&gym);
    let caller = tokio::spawn(async move {
        use crate::lockstep::exchange::LockstepLink;
        link.play(lane0, &mut Sent::default()).await
    });
    if drop_caller {
        nap(Duration::from_millis(5)).await;
        caller.abort();
        assert!(caller.await.unwrap_err().is_cancelled());
    } else {
        let err = caller.await.unwrap().expect_err("the call panicked");
        assert!(err.to_string().contains("panicked"), "{err}");
    }
    let fresh = crate::lockstep::exchange::tests::link_to(&gym);
    let reset = |lane: u32| {
        Request::Reset(LockstepReset {
            lanes: vec![lane],
            ..LockstepReset::default()
        })
    };
    let refused = {
        use crate::lockstep::exchange::LockstepLink;
        fresh.call(reset(0), None).await
    }
    .expect_err("lane 0's state is unknown");
    assert!(
        refused.to_string().contains("state is unknown"),
        "{refused}"
    );
    {
        use crate::lockstep::exchange::LockstepLink;
        fresh.call(reset(1), None).await
    }
    .expect("lane 1 played nothing");
}

fn panicking_step() -> Ticker {
    let mut toy = Ticker::new(2, 100);
    toy.pause = Duration::from_millis(10);
    toy.panics_at = Some(1);
    toy
}

fn panicking_plan() -> Ticker {
    let mut toy = Ticker::new(2, 100);
    toy.chunk = Some(2);
    toy.pause = Duration::from_millis(10);
    toy.plan_panics = true;
    toy
}

#[tokio::test(start_paused = true)]
async fn a_played_step_that_panics_fails_its_lanes_for_its_caller_and_every_later_link() {
    a_fresh_link_after_a_panic(panicking_step(), false).await;
}

#[tokio::test(start_paused = true)]
async fn a_played_step_that_panics_after_its_caller_left_fails_its_lanes() {
    a_fresh_link_after_a_panic(panicking_step(), true).await;
}

#[tokio::test(start_paused = true)]
async fn a_played_plan_that_panics_fails_its_lanes_for_its_caller_and_every_later_link() {
    a_fresh_link_after_a_panic(panicking_plan(), false).await;
}

#[tokio::test(start_paused = true)]
async fn a_played_plan_that_panics_after_its_caller_left_fails_its_lanes() {
    a_fresh_link_after_a_panic(panicking_plan(), true).await;
}
