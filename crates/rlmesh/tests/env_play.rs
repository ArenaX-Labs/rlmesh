//! A route run with plays on (`RLMESH_ENV_PLAY=1`) and off gives the same episodes, actions and
//! predicts, across a single env, RLMesh's lanes and vector envs, at several schedules; and every
//! case the driver cannot reproduce exactly takes one request per tick. These tests set a process
//! environment variable, so they take one lock.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::await_holding_lock,
    unsafe_code,
    dead_code
)]

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use rlmesh::Flow;
use rlmesh::binding::runtime::{
    ChunkSchedule, EnvPlayRequest, EnvResetRequest, EnvStepRequest, NoopRuntimeHooks, PlayEnded,
    RuntimeDriver, RuntimeEnv, RuntimeEnvReset, RuntimeEnvStep, RuntimeEnvTick, RuntimeError,
    RuntimeHooks, RuntimeReport, RuntimeSessionSpec, StreamNeeds,
};
use rlmesh::clock::{PerTickReason, TransportKind};
use rlmesh_spaces::AutoresetMode;

#[path = "runtime_common/mod.rs"]
mod common;

use common::{EchoModel, EchoVectorEnv, RecordingHooks, contract, vector_spec};

static ENV: Mutex<()> = Mutex::new(());

/// Every play of the next run fails once it delivered all its ticks.
static FAILS_AFTER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the env of the next run fails to render a lane at a tick of an episode:
/// `(lane, episode, tick)`, the episode counted from 1 at the lane's first reset.
type RenderFails = fn(u32, u64, u64) -> bool;

static RENDER_FAILS: Mutex<Option<RenderFails>> = Mutex::new(None);

fn render_fails() -> Option<RenderFails> {
    *RENDER_FAILS.lock().unwrap()
}

/// The env's own failure to render.
fn no_display() -> rlmesh::EnvironmentError {
    rlmesh::EnvironmentError {
        code: rlmesh::ErrorCode::Internal,
        message: "no display".into(),
        is_recoverable: false,
        class: None,
    }
}

fn switch(on: bool) {
    // SAFETY: every test in this binary holds `ENV` while it reads or writes the environment.
    unsafe { std::env::set_var("RLMESH_ENV_PLAY", if on { "1" } else { "0" }) }
}

/// A plan's lanes and actions, one per tick.
type Plan = (Vec<u32>, Vec<Vec<Bytes>>);

/// What the wrapped env was asked: plays, steps, ticks played, observations carried, plans.
#[derive(Default)]
struct Asked {
    resets: AtomicU64,
    plays: AtomicU64,
    steps: AtomicU64,
    ticks: AtomicU64,
    observed: AtomicU64,
    renders: AtomicU64,
    plans: Mutex<Vec<Plan>>,
}

/// An env that plays chunks the way a served env does: each tick is one step of the env it
/// wraps, it stops after the tick on which a lane's episode ends, and it carries the observation
/// only of the ticks asked for and the last.
#[derive(Clone)]
struct Playing<E> {
    inner: E,
    asked: Arc<Asked>,
    lane_ticks: Arc<Mutex<Vec<u64>>>,
    /// Per lane: its episode (counted from 1 at its first reset), its tick in that episode, and
    /// whether its next step is a roll.
    shown: Arc<Mutex<Vec<(u64, u64, bool)>>>,
    chunk: usize,
    /// A play's tick at this offset never finishes: it waits until the play is cancelled.
    stall_at: Option<usize>,
    /// A step of a lane that has run this many ticks since its reset fails, either way.
    fail_at: Option<u64>,
    /// A play that delivered every tick it was asked for then fails.
    fails_after: bool,
    /// Episodes end and render by their seed rather than by lane.
    seeded: Option<Arc<Seeded>>,
    /// The frames the env fails to render, which a play leaves out as a served env does.
    render_fails: Option<RenderFails>,
}

impl<E> Playing<E> {
    fn new(inner: E, lanes: usize) -> Self {
        Self {
            inner,
            asked: Arc::default(),
            lane_ticks: Arc::new(Mutex::new(vec![0; lanes])),
            shown: Arc::new(Mutex::new(vec![(0, 0, false); lanes])),
            chunk: 1,
            stall_at: None,
            fail_at: None,
            fails_after: false,
            seeded: None,
            render_fails: render_fails(),
        }
    }

    fn count(&self, env_indices: &[u32], reset: bool) {
        let mut ticks = self.lane_ticks.lock().unwrap();
        let lanes: Vec<usize> = if env_indices.is_empty() {
            (0..ticks.len()).collect()
        } else {
            env_indices.iter().map(|&lane| lane as usize).collect()
        };
        for lane in lanes {
            ticks[lane] = if reset { 0 } else { ticks[lane] + 1 };
        }
    }

    /// Moves what each lane shows past a reset (`step` `None`) or past `step`.
    fn show(&self, env_indices: &[u32], step: Option<&RuntimeEnvStep>) {
        let mut shown = self.shown.lock().unwrap();
        let lanes: Vec<usize> = if env_indices.is_empty() {
            (0..shown.len()).collect()
        } else {
            env_indices.iter().map(|&lane| lane as usize).collect()
        };
        for (row, lane) in lanes.into_iter().enumerate() {
            let (episode, tick, rolling) = &mut shown[lane];
            match step {
                None => (*episode, *tick, *rolling) = (*episode + 1, 0, false),
                Some(_) if *rolling => (*episode, *tick, *rolling) = (*episode + 1, 0, false),
                Some(step) => {
                    *tick += 1;
                    *rolling = step.terminated[row] || step.truncated[row];
                }
            }
        }
    }

    fn fails(&self, env_indices: &[u32]) -> Result<(), RuntimeError> {
        let ticks = self.lane_ticks.lock().unwrap();
        let lane = env_indices.first().map_or(0, |&lane| lane as usize);
        if Some(ticks[lane]) == self.fail_at {
            return Err(RuntimeError::env_rpc(
                "step",
                0,
                std::io::Error::other(format!("tick {} failed", ticks[lane])),
            ));
        }
        Ok(())
    }

    /// Whether the env fails to render `lane` at the tick it shows.
    fn render_fails(&self, lane: u32) -> bool {
        let (episode, tick, _) = self.shown.lock().unwrap()[lane as usize];
        self.render_fails
            .is_some_and(|fails| fails(lane, episode, tick))
    }

    fn frame(&self, lane: u32) -> Bytes {
        let (episode, tick, _) = self.shown.lock().unwrap()[lane as usize];
        if let Some(seeded) = &self.seeded {
            let seed = seeded.seed(lane);
            return Bytes::from(format!("seed {seed:?} tick {tick}"));
        }
        Bytes::from(format!("lane {lane} episode {episode} tick {tick}"))
    }

    /// Notes the seeds a reset starts the lanes' episodes with, and holds the next reset of a
    /// lane other than [`Seeded::first`]'s until that episode's end frame is being rendered.
    /// Whether it held the reset.
    async fn reset_seeded(&self, request: &EnvResetRequest) -> bool {
        let Some(seeded) = &self.seeded else {
            return false;
        };
        let mut holds = false;
        {
            let mut seeds = seeded.seeds.lock().unwrap();
            let lanes: Vec<usize> = if request.env_indices.is_empty() {
                (0..seeds.len()).collect()
            } else {
                request.env_indices.iter().map(|&l| l as usize).collect()
            };
            for (row, lane) in lanes.into_iter().enumerate() {
                let previous = seeds[lane];
                seeds[lane] = request.seeds.get(row).copied().or(previous);
                match previous {
                    Some(seed) if seed == seeded.first => {
                        seeded.first_settled.send_replace(true);
                    }
                    Some(_) => holds = true,
                    None => {}
                }
            }
        }
        if holds {
            let mut settled = seeded.first_settled.subscribe();
            settled.wait_for(|settled| *settled).await.unwrap();
        }
        holds
    }

    /// Holds [`Seeded::second`]'s second tick, mid-chunk, until [`Seeded::first`] has ended.
    async fn before_tick(&self, env_indices: &[u32]) {
        let Some(seeded) = &self.seeded else { return };
        let lane = env_indices.first().copied().unwrap_or(0);
        let tick = self.lane_ticks.lock().unwrap()[lane as usize] + 1;
        if seeded.seed(lane) == Some(seeded.second) && tick == 2 {
            let mut ended = seeded.first_ended.subscribe();
            ended.wait_for(|ended| *ended).await.unwrap();
            seeded.held.store(true, Ordering::SeqCst);
        }
    }

    /// Ends each lane's episode at the tick its seed names.
    fn end_seeded(&self, env_indices: &[u32], step: &mut RuntimeEnvStep) {
        let Some(seeded) = &self.seeded else { return };
        let ticks = self.lane_ticks.lock().unwrap();
        let lanes: Vec<usize> = if env_indices.is_empty() {
            (0..ticks.len()).collect()
        } else {
            env_indices.iter().map(|&lane| lane as usize).collect()
        };
        for (row, lane) in lanes.into_iter().enumerate() {
            let seed = seeded.seed(lane as u32);
            let ended = seed.is_some_and(|seed| ticks[lane] == Seeded::length(seed));
            step.terminated[row] = ended;
            if ended && seed == Some(seeded.first) {
                seeded.first_ended.send_replace(true);
            }
        }
    }

    /// Holds [`Seeded::first`]'s end frame until another lane has reset into a new episode.
    async fn render_seeded(&self, lane: u32) {
        let Some(seeded) = &self.seeded else { return };
        let tick = self.shown.lock().unwrap()[lane as usize].1;
        if seeded.seed(lane) == Some(seeded.first) && tick == Seeded::length(seeded.first) {
            seeded.first_settled.send_replace(true);
            let mut reset = seeded.other_reset.subscribe();
            reset.wait_for(|reset| *reset).await.unwrap();
            seeded.overlapped.store(true, Ordering::SeqCst);
        }
    }
}

/// A lanes env whose episodes are their seeds: an episode lasts its seed's last two digits in
/// ticks and its frames name its seed and tick, whichever lane runs it. Two gates force the
/// interleavings the lanes comparison needs, whatever the timing; neither waits on the driver
/// for anything but a request it must send anyway.
struct Seeded {
    seeds: Mutex<Vec<Option<i64>>>,
    /// Its end frame is rendered while another lane's next reset is in flight.
    first: i64,
    /// Its second tick, mid-chunk, waits until `first` has ended.
    second: i64,
    first_ended: tokio::sync::watch::Sender<bool>,
    /// `first`'s end frame is being rendered, or its lane has moved on without it.
    first_settled: tokio::sync::watch::Sender<bool>,
    /// Another lane has reset into a new episode.
    other_reset: tokio::sync::watch::Sender<bool>,
    overlapped: std::sync::atomic::AtomicBool,
    held: std::sync::atomic::AtomicBool,
    /// Per play a lane's episode ended in: its seed, the offset it ended at, the play's length.
    ends: Mutex<Vec<(i64, u32, u32)>>,
}

impl Seeded {
    fn new(lanes: usize, first: i64, second: i64) -> Self {
        Self {
            seeds: Mutex::new(vec![None; lanes]),
            first,
            second,
            first_ended: tokio::sync::watch::Sender::new(false),
            first_settled: tokio::sync::watch::Sender::new(false),
            other_reset: tokio::sync::watch::Sender::new(false),
            overlapped: std::sync::atomic::AtomicBool::new(false),
            held: std::sync::atomic::AtomicBool::new(false),
            ends: Mutex::default(),
        }
    }

    fn length(seed: i64) -> u64 {
        (seed % 100) as u64
    }

    fn seed(&self, lane: u32) -> Option<i64> {
        self.seeds.lock().unwrap()[lane as usize]
    }
}

#[async_trait]
impl<E: RuntimeEnv + Clone + Send + Sync + 'static> RuntimeEnv for Playing<E> {
    async fn reset(&mut self, request: EnvResetRequest) -> Result<RuntimeEnvReset, RuntimeError> {
        let held = self.reset_seeded(&request).await;
        self.asked.resets.fetch_add(1, Ordering::SeqCst);
        self.count(&request.env_indices, true);
        self.show(&request.env_indices, None);
        let reset = self.inner.reset(request).await;
        if let (true, Some(seeded)) = (held, &self.seeded) {
            seeded.other_reset.send_replace(true);
        }
        reset
    }

    async fn step(&mut self, request: EnvStepRequest) -> Result<RuntimeEnvStep, RuntimeError> {
        self.fails(&request.env_indices)?;
        self.before_tick(&request.env_indices).await;
        self.asked.steps.fetch_add(1, Ordering::SeqCst);
        self.count(&request.env_indices, false);
        let lanes = request.env_indices.clone();
        let mut step = self.inner.step(request).await?;
        self.end_seeded(&lanes, &mut step);
        self.show(&lanes, Some(&step));
        Ok(step)
    }

    async fn render(&mut self, lane: u32) -> Result<Option<Bytes>, RuntimeError> {
        self.asked.renders.fetch_add(1, Ordering::SeqCst);
        self.render_seeded(lane).await;
        if self.render_fails(lane) {
            return Err(RuntimeError::env_rpc("env.render", 0, no_display()));
        }
        Ok(Some(self.frame(lane)))
    }

    fn plays(&self) -> bool {
        true
    }

    fn plans(&self) -> bool {
        true
    }

    async fn play(
        &mut self,
        request: EnvPlayRequest,
        ticks: tokio::sync::mpsc::UnboundedSender<RuntimeEnvTick>,
    ) -> Result<PlayEnded, RuntimeError> {
        use rlmesh_protocol::wire::PlayStop;
        self.asked.plays.fetch_add(1, Ordering::SeqCst);
        let count = request.actions.len();
        let every = self.chunk.max(1);
        for (offset, action) in request.actions.iter().enumerate() {
            if self.stall_at == Some(offset) {
                std::future::pending::<()>().await;
            }
            self.fails(&request.env_indices)?;
            self.before_tick(&request.env_indices).await;
            if every > 1 && offset % every == 0 {
                let block = request.actions[offset..count.min(offset + every)].to_vec();
                self.plan(request.env_indices.clone(), block).await?;
            }
            let mut step = self
                .inner
                .step(EnvStepRequest {
                    env_indices: request.env_indices.clone(),
                    action: action.clone(),
                })
                .await?;
            self.count(&request.env_indices, false);
            self.end_seeded(&request.env_indices, &mut step);
            self.show(&request.env_indices, Some(&step));
            self.asked.ticks.fetch_add(1, Ordering::SeqCst);
            let ended = step.terminated.iter().chain(&step.truncated).any(|&d| d);
            if let (true, Some(seeded)) = (ended, &self.seeded) {
                let lane = request.env_indices.first().copied().unwrap_or(0);
                let seed = seeded.seed(lane).unwrap_or_default();
                seeded
                    .ends
                    .lock()
                    .unwrap()
                    .push((seed, offset as u32, count as u32));
            }
            let last = ended || offset + 1 == count;
            let observed =
                request.observe_every || last || request.observe_at.contains(&(offset as u32));
            if observed {
                self.asked.observed.fetch_add(1, Ordering::SeqCst);
            } else {
                step.observation = Vec::new();
            }
            let renders = request
                .renders
                .iter()
                .filter(|(tick, _)| *tick == offset as u32)
                .flat_map(|(_, lanes)| lanes.iter().copied())
                .filter(|&lane| !self.render_fails(lane))
                .map(|lane| (lane, self.frame(lane)))
                .collect();
            let tick = RuntimeEnvTick {
                offset: offset as u32,
                step,
                observed,
                renders,
            };
            if ticks.send(tick).is_err() {
                return Err(RuntimeError::Protocol("nobody reads the play".into()));
            }
            if ended {
                return Ok(PlayEnded {
                    played: offset as u32 + 1,
                    stop: PlayStop::EpisodeEnd,
                });
            }
        }
        if self.fails_after {
            return Err(RuntimeError::Protocol("the env lost the play's end".into()));
        }
        Ok(PlayEnded {
            played: count as u32,
            stop: PlayStop::Count,
        })
    }

    async fn plan(
        &mut self,
        env_indices: Vec<u32>,
        actions: Vec<Vec<Bytes>>,
    ) -> Result<(), RuntimeError> {
        self.asked
            .plans
            .lock()
            .unwrap()
            .push((env_indices, actions));
        Ok(())
    }
}

/// A route's shape: lane episode lengths, RLMesh's lanes or one vector, and how the env resets.
#[derive(Clone, Copy, Debug)]
struct Shape {
    lengths: &'static [usize],
    lanes: bool,
    autoreset: AutoresetMode,
}

const SINGLE_NEXT_STEP: Shape = Shape {
    lengths: &[5],
    lanes: false,
    autoreset: AutoresetMode::NextStep,
};
const SINGLE_DRIVER_RESET: Shape = Shape {
    lengths: &[6],
    lanes: false,
    autoreset: AutoresetMode::Disabled,
};
const LANES: Shape = Shape {
    lengths: &[4, 7, 5],
    lanes: true,
    autoreset: AutoresetMode::Disabled,
};
const VECTOR: Shape = Shape {
    lengths: &[4, 7, 5],
    lanes: false,
    autoreset: AutoresetMode::NextStep,
};
const VECTOR_WIDE: Shape = Shape {
    lengths: &[3, 6, 9, 5],
    lanes: false,
    autoreset: AutoresetMode::NextStep,
};

/// A schedule: replan cadence, latency, whether the model reads history, the env's chunk.
#[derive(Clone, Copy, Debug)]
struct Pace {
    every: u32,
    latency: u32,
    history: bool,
    env_chunk: u32,
}

const PACES: [Pace; 3] = [
    Pace {
        every: 4,
        latency: 0,
        history: false,
        env_chunk: 1,
    },
    Pace {
        every: 4,
        latency: 2,
        history: false,
        env_chunk: 1,
    },
    Pace {
        every: 8,
        latency: 0,
        history: true,
        env_chunk: 1,
    },
];

/// What a run did, for comparing two runs of one route.
#[derive(Debug, PartialEq)]
struct Outcome {
    played: Vec<Vec<Vec<u8>>>,
    rows: Vec<usize>,
    shown: Vec<(i64, u8)>,
    episodes: Vec<(i32, i64, u64, bool, bool)>,
}

struct Ran {
    outcome: Result<Outcome, String>,
    asked: Arc<Asked>,
    report: Option<RuntimeReport>,
}

type Tweak = dyn Fn(&mut RuntimeSessionSpec);

async fn run(
    shape: Shape,
    pace: Pace,
    hooks: Arc<dyn RuntimeHooks>,
    tweak: &Tweak,
    plays: bool,
) -> Ran {
    run_stalling(shape, pace, hooks, tweak, plays, None).await
}

/// [`run`], with every play stalling at tick `stall_at` until it is cancelled.
async fn run_stalling(
    shape: Shape,
    pace: Pace,
    hooks: Arc<dyn RuntimeHooks>,
    tweak: &Tweak,
    plays: bool,
    stall_at: Option<usize>,
) -> Ran {
    run_on(shape, pace, hooks, tweak, plays, stall_at, None).await
}

/// [`run_stalling`], with a lane's step failing once it has run `fail_at` ticks.
async fn run_on(
    shape: Shape,
    pace: Pace,
    hooks: Arc<dyn RuntimeHooks>,
    tweak: &Tweak,
    plays: bool,
    stall_at: Option<usize>,
    fail_at: Option<u64>,
) -> Ran {
    switch(plays);
    let echo = EchoVectorEnv::new(0, shape.lengths.to_vec());
    let mut env = Playing::new(echo.clone(), shape.lengths.len());
    env.chunk = pace.env_chunk as usize;
    env.stall_at = stall_at;
    env.fail_at = fail_at;
    env.fails_after = FAILS_AFTER.load(Ordering::SeqCst);
    let asked = Arc::clone(&env.asked);
    let model = EchoModel {
        chunk: pace.every as usize,
        surplus: 2 + pace.latency as usize,
        wants_history: pace.history,
        ..Default::default()
    };
    let mut spec = RuntimeSessionSpec {
        subset_step: shape.lanes,
        ..vector_spec(shape.lengths.len(), 9)
    };
    spec.env_contract.autoreset_mode = shape.autoreset;
    spec.base_seed = Some(7);
    tweak(&mut spec);
    let contract = contract(&spec);
    let report = RuntimeDriver::new(spec, env, model.clone(), contract, hooks)
        .with_history(pace.history)
        .with_schedule(ChunkSchedule::new(pace.every, pace.latency, pace.env_chunk, None).unwrap())
        .run()
        .await;
    let outcome = report.as_ref().map_err(ToString::to_string).map(|report| {
        let mut episodes: Vec<_> = report
            .episodes
            .iter()
            .map(|e| {
                (
                    e.env_index,
                    e.step_count,
                    e.cumulative_reward.to_bits(),
                    e.terminated,
                    e.truncated,
                )
            })
            .collect();
        episodes.sort_unstable();
        let mut shown: Vec<(i64, u8)> = model
            .shown
            .lock()
            .unwrap()
            .iter()
            .map(|(_, step, byte)| (*step, *byte))
            .collect();
        shown.sort_unstable();
        Outcome {
            played: echo.played.lock().unwrap().clone(),
            rows: model.rows.lock().unwrap().clone(),
            shown,
            episodes,
        }
    });
    Ran {
        outcome,
        asked,
        report: report.ok(),
    }
}

fn lock() -> std::sync::MutexGuard<'static, ()> {
    ENV.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn noop() -> Arc<dyn RuntimeHooks> {
    Arc::new(NoopRuntimeHooks)
}

/// The parts of two runs of one route that must be identical: everything, except what the env
/// itself played past a hook's end (void ticks) and, for RLMesh's lanes, which lane took which of
/// the run's last episodes (lanes claim the episode budget as they finish, whatever the path).
fn compared(
    outcome: &Result<Outcome, String>,
    shape: Shape,
    voids: bool,
    common: &[usize],
) -> Result<Outcome, String> {
    let outcome = outcome.as_ref().map_err(Clone::clone)?;
    let mut played = outcome.played.clone();
    if voids {
        played.clear();
    }
    if shape.lanes {
        for (lane, episodes) in played.iter_mut().zip(common) {
            lane.truncate(*episodes);
        }
        return Ok(Outcome {
            played,
            rows: Vec::new(),
            shown: Vec::new(),
            episodes: Vec::new(),
        });
    }
    Ok(Outcome {
        played,
        rows: outcome.rows.clone(),
        shown: outcome.shown.clone(),
        episodes: outcome.episodes.clone(),
    })
}

/// How many episodes each lane played in both runs.
fn common_episodes(on: &Result<Outcome, String>, off: &Result<Outcome, String>) -> Vec<usize> {
    let played = |outcome: &Result<Outcome, String>| -> Vec<usize> {
        let lanes = outcome.as_ref().map_or(&[][..], |outcome| &outcome.played);
        lanes.iter().map(Vec::len).collect()
    };
    let (on, off) = (played(on), played(off));
    on.into_iter()
        .zip(off)
        .map(|(on, off)| on.min(off))
        .collect()
}

/// Runs `shape` at `pace` both ways and asserts the results are identical, returning both.
async fn both_ways(
    shape: Shape,
    pace: Pace,
    hooks: Arc<dyn RuntimeHooks>,
    tweak: &Tweak,
) -> (Ran, Ran) {
    let voids = hooks
        .stream_needs(&rlmesh::binding::runtime::RuntimeEnvContext::default())
        .ends_episodes;
    let off = run(shape, pace, Arc::clone(&hooks), tweak, false).await;
    let on = run(shape, pace, hooks, tweak, true).await;
    assert!(
        off.outcome.is_ok() && on.outcome.is_ok(),
        "{shape:?} at {pace:?}: both arms finish: {:?} / {:?}",
        off.outcome.as_ref().err(),
        on.outcome.as_ref().err()
    );
    let stepped = |ran: &Ran| {
        ran.report
            .as_ref()
            .and_then(|report| report.transport)
            .map(|transport| transport.stepped_ticks)
    };
    assert_eq!(
        stepped(&off),
        Some(off.asked.steps.load(Ordering::SeqCst)),
        "{shape:?}: off, the run counted every tick it stepped alone"
    );
    let common = common_episodes(&on.outcome, &off.outcome);
    assert!(
        !shape.lanes || common.iter().sum::<usize>() >= 1,
        "{shape:?}: some lane played an episode in both runs"
    );
    assert_eq!(
        compared(&on.outcome, shape, voids, &common),
        compared(&off.outcome, shape, voids, &common),
        "{shape:?} at {pace:?}: plays on and off differ"
    );
    assert_eq!(
        off.asked.plays.load(Ordering::SeqCst),
        0,
        "{shape:?}: off plays nothing"
    );
    (off, on)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_is_the_same_with_plays_on_and_off_for_every_env_shape_and_schedule() {
    let _env = lock();
    for shape in [
        SINGLE_NEXT_STEP,
        SINGLE_DRIVER_RESET,
        LANES,
        VECTOR,
        VECTOR_WIDE,
    ] {
        for pace in PACES {
            let (off, on) = both_ways(shape, pace, noop(), &|_| {}).await;
            let outcome = off.outcome.as_ref().expect("the run completes");
            assert!(outcome.episodes.len() >= 9, "{shape:?}: {outcome:?}");
            let plays = on.asked.plays.load(Ordering::SeqCst);
            assert!(plays > 0, "{shape:?} at {pace:?}: plays are used");
            let (steps_off, steps_on) = (
                off.asked.steps.load(Ordering::SeqCst),
                on.asked.steps.load(Ordering::SeqCst) + plays,
            );
            assert!(
                steps_on < steps_off,
                "{shape:?} at {pace:?}: {steps_on} requests with plays, {steps_off} without"
            );
            if !shape.lanes {
                assert_eq!(
                    on.asked.ticks.load(Ordering::SeqCst) + on.asked.steps.load(Ordering::SeqCst),
                    off.asked.steps.load(Ordering::SeqCst),
                    "{shape:?} at {pace:?}: the env played every tick once and no more"
                );
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_single_env_takes_one_request_per_replan_and_carries_only_the_observations_read() {
    let _env = lock();
    let shape = Shape {
        lengths: &[16],
        lanes: false,
        autoreset: AutoresetMode::Disabled,
    };
    let pace = Pace {
        every: 8,
        latency: 0,
        history: false,
        env_chunk: 1,
    };
    let (off, on) = both_ways(shape, pace, noop(), &|spec| spec.max_episodes = Some(3)).await;
    assert_eq!(off.asked.steps.load(Ordering::SeqCst), 48);
    assert_eq!(
        on.asked.plays.load(Ordering::SeqCst),
        6,
        "two plays per 16-step episode"
    );
    assert_eq!(on.asked.steps.load(Ordering::SeqCst), 0);
    assert_eq!(
        on.asked.observed.load(Ordering::SeqCst),
        6,
        "one observation per play: the tick the next predict reads, its last"
    );
    let report = on.report.expect("a report");
    let ops: Vec<(String, String)> = report
        .telemetry
        .rows
        .iter()
        .map(|row| (row.source.op.to_string(), row.metric.name.to_string()))
        .collect();
    for metric in [
        "rpc.total",
        "request.bytes",
        "response.bytes",
        "play.ticks",
        "play.delivered",
    ] {
        assert!(
            ops.contains(&("env.play".to_string(), metric.to_string())),
            "env.play {metric}: {ops:?}"
        );
    }
    assert!(
        !ops.contains(&("env.step".to_string(), "rpc.total".to_string())),
        "a tick of a play has no round trip of its own"
    );
    let recorded = report
        .telemetry
        .rows
        .iter()
        .find(|row| row.source.op == "env.play" && row.metric.name == "rpc.total")
        .map(|row| row.count);
    assert_eq!(recorded, Some(6), "every play's round trip, once");

    let delayed = Pace { latency: 3, ..pace };
    let (_, on) = both_ways(shape, delayed, noop(), &|spec| spec.max_episodes = Some(3)).await;
    assert_eq!(
        on.asked.observed.load(Ordering::SeqCst),
        12,
        "under latency each play also carries the tick the next chunk reads, mid-play"
    );
}

/// The renders a step event carried, by its step.
type Frames = (i64, Vec<(u32, Bytes)>);

/// Chunk-safe hooks that read every tick and end the episode running at `end_at` steps.
struct Watching {
    end_at: Option<i64>,
    transforms: bool,
    fail_at: Option<i64>,
    renders: Option<u32>,
    frames: Mutex<Vec<Frames>>,
    steps: Mutex<Vec<(String, i64)>>,
    ended: Mutex<Vec<String>>,
}

impl Watching {
    fn new(end_at: Option<i64>) -> Self {
        Self {
            end_at,
            transforms: false,
            fail_at: None,
            renders: None,
            frames: Mutex::default(),
            steps: Mutex::default(),
            ended: Mutex::default(),
        }
    }
}

#[async_trait]
impl RuntimeHooks for Watching {
    async fn step_completed(
        &self,
        event: rlmesh::binding::runtime::StepCompletedEvent,
    ) -> Result<(), rlmesh::binding::runtime::HookError> {
        assert!(
            event.observation.is_some(),
            "an observing hook sees every tick's observation"
        );
        self.steps
            .lock()
            .unwrap()
            .push((event.episode_id.clone(), event.step));
        if !event.renders.is_empty() {
            self.frames
                .lock()
                .unwrap()
                .push((event.step, event.renders.clone()));
        }
        if self.end_at == Some(event.step) {
            self.ended.lock().unwrap().push(event.episode_id);
        }
        Ok(())
    }

    async fn transform_action(
        &self,
        event: &rlmesh::binding::runtime::ActionReceivedEvent,
    ) -> Result<Option<Vec<Bytes>>, rlmesh::binding::runtime::HookError> {
        if !self.transforms {
            return Ok(None);
        }
        if self.fail_at == Some(event.step) {
            return Err(rlmesh::binding::runtime::HookError::Message(format!(
                "no transform for step {}",
                event.step
            )));
        }
        Ok(event.action.as_ref().map(|leaves| {
            leaves
                .iter()
                .map(|leaf| leaf.iter().map(|byte| byte.wrapping_add(1)).collect())
                .collect()
        }))
    }

    fn directive(&self, episode_id: Option<&str>) -> Flow {
        match episode_id {
            Some(id) if self.ended.lock().unwrap().iter().any(|e| e == id) => {
                Flow::EndEpisode(None)
            }
            _ => Flow::Continue,
        }
    }

    fn stream_needs(&self, _route: &rlmesh::binding::runtime::RuntimeEnvContext) -> StreamNeeds {
        let mut needs = StreamNeeds::none();
        needs.every_tick = true;
        needs.ends_episodes = self.end_at.is_some();
        needs.transforms_actions = self.transforms.then(|| "Watching".to_string());
        needs.transforms_ahead = self.transforms;
        needs.renders = self
            .renders
            .map(rlmesh::binding::runtime::RenderNeeds::every);
        needs
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_observing_hook_gets_every_tick_and_a_hook_ending_an_episode_mid_play_voids_the_rest() {
    let _env = lock();
    let shape = SINGLE_DRIVER_RESET;
    let pace = Pace {
        every: 4,
        latency: 0,
        history: false,
        env_chunk: 1,
    };
    let watched = |end_at| -> Arc<dyn RuntimeHooks> { Arc::new(Watching::new(end_at)) };
    let (_, on) = both_ways(shape, pace, watched(None), &|_| {}).await;
    assert!(on.asked.plays.load(Ordering::SeqCst) > 0);
    assert_eq!(
        on.asked.observed.load(Ordering::SeqCst),
        on.asked.ticks.load(Ordering::SeqCst),
        "every tick carried its observation"
    );

    let (off, on) = both_ways(shape, pace, watched(Some(2)), &|_| {}).await;
    assert!(
        on.asked.plays.load(Ordering::SeqCst) > 0,
        "a seeded run plays"
    );
    let episodes = &off.outcome.as_ref().unwrap().episodes;
    assert!(
        episodes
            .iter()
            .all(|&(_, steps, _, _, truncated)| steps == 2 && truncated),
        "the hook truncated every episode at its second step: {episodes:?}"
    );
    assert!(
        on.asked.ticks.load(Ordering::SeqCst) >= off.asked.steps.load(Ordering::SeqCst),
        "the env may play void ticks past the end"
    );
    let report = on.report.as_ref().expect("a report");
    let total = |metric: &str| {
        row(report, "env.play", metric).map_or(0.0, |(count, avg)| count as f64 * avg)
    };
    assert_eq!(
        row(report, "env.play", "rpc.total").map(|(count, _)| count),
        Some(on.asked.plays.load(Ordering::SeqCst)),
        "every play is recorded, those a hook ended included"
    );
    assert_eq!(
        total("play.delivered") as u64,
        on.asked.ticks.load(Ordering::SeqCst),
        "the ticks the env delivered, void ones included"
    );
    assert!(
        total("play.delivered") > total("play.ticks"),
        "void ticks were delivered, not applied"
    );

    let unseeded = |spec: &mut RuntimeSessionSpec| spec.base_seed = None;
    let (_, on) = both_ways(shape, pace, watched(Some(2)), &unseeded).await;
    assert_eq!(
        on.asked.plays.load(Ordering::SeqCst),
        0,
        "an unseeded run whose hooks may end an episode takes one request per tick"
    );
    let partly: &Tweak = &|spec| {
        spec.base_seed = None;
        spec.episode_seeds = vec![5];
        spec.max_episodes = Some(3);
    };
    let (_, on) = both_ways(shape, pace, watched(Some(2)), partly).await;
    assert_eq!(
        on.asked.plays.load(Ordering::SeqCst),
        0,
        "one seed for three episodes leaves two unseeded: one request per tick"
    );
    assert_eq!(
        on.report.unwrap().transport.map(|transport| transport.kind),
        Some(TransportKind::PerTick(PerTickReason::Unseeded))
    );
    let partly: &Tweak = &|spec| {
        spec.base_seed = Some(9);
        spec.episode_seeds = vec![5];
        spec.max_episodes = Some(3);
    };
    let (_, on) = both_ways(shape, pace, watched(Some(2)), partly).await;
    assert_eq!(
        on.asked.plays.load(Ordering::SeqCst),
        0,
        "a base seed beside a short list: resets take the list, so two are still unseeded: one request per tick"
    );
    assert_eq!(
        on.report.unwrap().transport.map(|transport| transport.kind),
        Some(TransportKind::PerTick(PerTickReason::Unseeded))
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_case_the_driver_cannot_reproduce_takes_one_request_per_tick() {
    let _env = lock();
    let pace = PACES[0];
    let none: &Tweak = &|_| {};
    let undeclared: Arc<dyn RuntimeHooks> = Arc::new(RecordingHooks::default());
    let mut transforming = Watching::new(None);
    transforming.transforms = true;
    let transforming: Arc<dyn RuntimeHooks> = Arc::new(transforming);
    let timed: &Tweak = &|spec| spec.max_episode_seconds = Some(3600.0);
    type Case<'a> = (&'a str, Shape, Pace, Arc<dyn RuntimeHooks>, &'a Tweak);
    let cases: [Case<'_>; 4] = [
        (
            "an observer that declares nothing",
            SINGLE_DRIVER_RESET,
            pace,
            undeclared,
            none,
        ),
        (
            "a vector with an action transform",
            VECTOR,
            pace,
            transforming,
            none,
        ),
        ("a time cap", SINGLE_DRIVER_RESET, pace, noop(), timed),
        (
            "one tick per replan",
            SINGLE_DRIVER_RESET,
            Pace { every: 1, ..pace },
            noop(),
            none,
        ),
    ];
    for (name, shape, pace, hooks, tweak) in cases {
        let (_, on) = both_ways(shape, pace, hooks, tweak).await;
        assert_eq!(on.asked.plays.load(Ordering::SeqCst), 0, "{name}");
    }
    switch(false);
    let off = run(SINGLE_DRIVER_RESET, pace, noop(), none, false).await;
    assert_eq!(off.asked.plays.load(Ordering::SeqCst), 0, "the switch at 0");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_chunk_safe_action_transform_runs_ahead_with_the_same_results() {
    let _env = lock();
    let mut hooks = Watching::new(None);
    hooks.transforms = true;
    let hooks: Arc<dyn RuntimeHooks> = Arc::new(hooks);
    let (_, on) = both_ways(SINGLE_DRIVER_RESET, PACES[1], hooks, &|_| {}).await;
    assert!(on.asked.plays.load(Ordering::SeqCst) > 0);
}

#[tokio::test(start_paused = true)]
async fn a_lane_ended_by_a_hook_with_no_episode_left_to_start_gives_up_its_stalled_play() {
    let _env = lock();
    let budget: &Tweak = &|spec| spec.max_episodes = Some(2);
    let ran = tokio::time::timeout(
        Duration::from_secs(3600),
        run_stalling(
            LANES,
            PACES[0],
            Arc::new(Watching::new(Some(1))),
            budget,
            true,
            Some(1),
        ),
    )
    .await
    .expect("the run ends: the play its idle lane left behind is dropped");
    assert!(ran.outcome.is_ok(), "{:?}", ran.outcome.err());
    assert!(ran.asked.plays.load(Ordering::SeqCst) > 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_step_failing_mid_play_fails_the_run_at_that_step_as_it_does_tick_by_tick() {
    let _env = lock();
    let mut why = Vec::new();
    for plays in [false, true] {
        let ran = run_on(
            SINGLE_DRIVER_RESET,
            PACES[0],
            noop(),
            &|_| {},
            plays,
            None,
            Some(2),
        )
        .await;
        assert_eq!(
            ran.asked.plays.load(Ordering::SeqCst) > 0,
            plays,
            "plays {plays}"
        );
        why.push(ran.outcome.unwrap_err());
    }
    assert!(why[0].contains("tick 2 failed"), "{}", why[0]);
    assert_eq!(why[1], why[0], "the same step either way");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_ordinary_env_without_plays_takes_one_request_per_tick_and_says_why() {
    let _env = lock();
    switch(true);
    let echo = EchoVectorEnv::new(0, vec![6]);
    let mut spec = vector_spec(1, 3);
    spec.base_seed = Some(7);
    let contract = contract(&spec);
    let model = EchoModel {
        chunk: 4,
        ..Default::default()
    };
    let report = RuntimeDriver::new(spec, echo.clone(), model, contract, noop())
        .with_schedule(ChunkSchedule::new(4, 0, 1, None).unwrap())
        .run()
        .await
        .unwrap();
    assert_eq!(report.total_episodes, 3);
    assert_eq!(
        report.transport.map(|transport| transport.kind),
        Some(TransportKind::PerTick(PerTickReason::EnvCannotPlay))
    );
}

/// Hooks that read every tick and take a second over each.
struct Slow;

#[async_trait]
impl RuntimeHooks for Slow {
    async fn step_completed(
        &self,
        _event: rlmesh::binding::runtime::StepCompletedEvent,
    ) -> Result<(), rlmesh::binding::runtime::HookError> {
        tokio::time::advance(Duration::from_secs(1)).await;
        Ok(())
    }

    fn stream_needs(&self, _route: &rlmesh::binding::runtime::RuntimeEnvContext) -> StreamNeeds {
        let mut needs = StreamNeeds::none();
        needs.every_tick = true;
        needs
    }
}

fn row(report: &RuntimeReport, op: &str, metric: &str) -> Option<(u64, f64)> {
    report
        .telemetry
        .rows
        .iter()
        .find(|row| row.source.op == op && row.metric.name == metric)
        .map(|row| (row.count, row.avg))
}

#[tokio::test(start_paused = true)]
async fn a_play_s_round_trip_leaves_out_the_time_hooks_take() {
    let _env = lock();
    let ran = run(SINGLE_DRIVER_RESET, PACES[0], Arc::new(Slow), &|_| {}, true).await;
    let report = ran.report.expect("a report");
    let (plays, round_trip) = row(&report, "env.play", "rpc.total").expect("plays");
    assert!(plays > 0);
    assert!(
        round_trip < 1000.0,
        "the env answers at once and each hook takes a second: {round_trip} ms"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_tick_by_tick_route_times_its_plans_and_renders_apart_from_its_steps() {
    let _env = lock();
    let pace = Pace {
        env_chunk: 4,
        ..PACES[0]
    };
    let mut hooks = Watching::new(None);
    hooks.renders = Some(1);
    let ran = run(SINGLE_DRIVER_RESET, pace, Arc::new(hooks), &|_| {}, false).await;
    let report = ran.report.expect("a report");
    let plans = ran.asked.plans.lock().unwrap().len() as u64;
    assert_eq!(
        row(&report, "env.plan", "rpc.total").map(|row| row.0),
        Some(plans)
    );
    assert!(row(&report, "env.plan", "request.bytes").is_some());
    let steps = ran.asked.steps.load(Ordering::SeqCst);
    assert_eq!(
        row(&report, "env.render", "rpc.total").map(|row| row.0),
        Some(steps)
    );
    assert!(row(&report, "env.render", "response.bytes").is_some());
    assert_eq!(
        row(&report, "env.step", "rpc.total").map(|row| row.0),
        Some(steps)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_play_that_fails_after_its_last_tick_at_a_cap_fails_the_run() {
    let _env = lock();
    let capped: &Tweak = &|spec| {
        spec.max_episode_steps = Some(4);
        spec.max_episodes = Some(2);
    };
    FAILS_AFTER.store(true, Ordering::SeqCst);
    let ran = run(SINGLE_DRIVER_RESET, PACES[0], noop(), capped, true).await;
    FAILS_AFTER.store(false, Ordering::SeqCst);
    assert!(ran.asked.plays.load(Ordering::SeqCst) > 0);
    let why = ran.outcome.expect_err("the play's error is the run's");
    assert!(why.contains("lost the play's end"), "{why}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_transform_failing_ahead_fails_the_run_only_once_its_tick_is_dispatched() {
    let _env = lock();
    let failing = |step| -> Arc<dyn RuntimeHooks> {
        let mut hooks = Watching::new(None);
        hooks.transforms = true;
        hooks.fail_at = Some(step);
        Arc::new(hooks)
    };
    let (_, on) = both_ways(SINGLE_DRIVER_RESET, PACES[0], failing(7), &|_| {}).await;
    assert!(
        on.outcome.is_ok(),
        "a 6-step episode never dispatches step 7"
    );
    assert!(on.asked.plays.load(Ordering::SeqCst) > 0);

    let off = run(SINGLE_DRIVER_RESET, PACES[0], failing(3), &|_| {}, false).await;
    let on = run(SINGLE_DRIVER_RESET, PACES[0], failing(3), &|_| {}, true).await;
    let why = on.outcome.as_ref().unwrap_err();
    assert!(why.contains("no transform for step 3"), "{why}");
    assert_eq!(
        on.outcome.as_ref().unwrap_err(),
        off.outcome.as_ref().unwrap_err()
    );
    assert_eq!(off.asked.steps.load(Ordering::SeqCst), 2);
    assert_eq!(
        on.asked.ticks.load(Ordering::SeqCst),
        2,
        "the play stops at the ticks whose transforms succeeded"
    );

    let chunked = Pace {
        env_chunk: 4,
        ..PACES[0]
    };
    for plays in [false, true] {
        let ran = run(SINGLE_DRIVER_RESET, chunked, failing(3), &|_| {}, plays).await;
        let why = ran.outcome.unwrap_err();
        assert!(why.contains("no transform for step 3"), "{why}");
        assert!(
            ran.asked.plans.lock().unwrap().is_empty(),
            "an env that chunks itself gets no block it cannot have whole"
        );
        assert_eq!(ran.asked.steps.load(Ordering::SeqCst), 0);
        assert_eq!(ran.asked.ticks.load(Ordering::SeqCst), 0);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_env_that_chunks_itself_gets_the_same_plans_both_ways_whole_and_from_its_reset() {
    let _env = lock();
    let shape = Shape {
        lengths: &[30],
        lanes: false,
        autoreset: AutoresetMode::Disabled,
    };
    for every in [4, 8] {
        let pace = Pace {
            every,
            latency: 0,
            history: false,
            env_chunk: 4,
        };
        let capped: &Tweak = &|spec| {
            spec.max_episode_steps = Some(10);
            spec.max_episodes = Some(3);
        };
        let (off, on) = both_ways(shape, pace, noop(), capped).await;
        let plans = |ran: &Ran| ran.asked.plans.lock().unwrap().clone();
        assert_eq!(
            plans(&on),
            plans(&off),
            "R {every}: the same plans both ways"
        );
        let lengths: Vec<usize> = plans(&off)
            .iter()
            .map(|(_, actions)| actions.len())
            .collect();
        assert_eq!(
            lengths,
            [4, 4, 2].repeat(3),
            "R {every}: whole chunks, short at the cap"
        );
        if every == 8 {
            assert!(on.asked.plays.load(Ordering::SeqCst) > 0);
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_explicit_step_cap_above_the_default_bound_plans_to_the_cap_it_truncates_at() {
    let _env = lock();
    let shape = Shape {
        lengths: &[30],
        lanes: false,
        autoreset: AutoresetMode::Disabled,
    };
    let pace = Pace {
        every: 4,
        latency: 0,
        history: false,
        env_chunk: 4,
    };
    let capped: &Tweak = &|spec| {
        spec.driver_defaults.default_max_episode_steps = 6;
        spec.max_episode_steps = Some(10);
        spec.max_episodes = Some(2);
    };
    let (off, _) = both_ways(shape, pace, noop(), capped).await;
    let lengths: Vec<usize> = off
        .asked
        .plans
        .lock()
        .unwrap()
        .iter()
        .map(|(_, actions)| actions.len())
        .collect();
    assert_eq!(lengths, [4, 4, 2].repeat(2));
    let steps: Vec<i64> = off
        .report
        .unwrap()
        .episodes
        .iter()
        .map(|e| e.step_count)
        .collect();
    assert_eq!(steps, [10, 10]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_run_that_cannot_hand_a_chunking_env_its_chunks_ahead_is_refused_before_its_first_reset()
{
    let _env = lock();
    let pace = Pace {
        every: 4,
        latency: 0,
        history: false,
        env_chunk: 4,
    };
    let vector = run(VECTOR, pace, noop(), &|_| {}, true).await;
    let why = vector.outcome.unwrap_err();
    assert!(why.contains("RLMesh lanes"), "{why}");
    assert_eq!(vector.asked.resets.load(Ordering::SeqCst), 0);
    let undeclared: Arc<dyn RuntimeHooks> = Arc::new(RecordingHooks::default());
    let hooked = run(SINGLE_DRIVER_RESET, pace, undeclared, &|_| {}, true).await;
    let why = hooked.outcome.unwrap_err();
    assert!(why.contains("transform_action"), "{why}");
    assert_eq!(hooked.asked.resets.load(Ordering::SeqCst), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn renders_ride_the_play_and_show_the_frame_of_their_own_tick() {
    let _env = lock();
    for shape in [SINGLE_DRIVER_RESET, LANES] {
        let mut frames = Vec::new();
        for plays in [false, true] {
            let mut hooks = Watching::new(None);
            hooks.renders = Some(3);
            let hooks = Arc::new(hooks);
            let ran = run(shape, PACES[0], hooks.clone(), &|_| {}, plays).await;
            assert!(ran.outcome.is_ok());
            assert_eq!(
                ran.asked.plays.load(Ordering::SeqCst) > 0,
                plays,
                "{shape:?}"
            );
            let mut seen = hooks.frames.lock().unwrap().clone();
            seen.sort();
            frames.push(seen);
        }
        assert!(!frames[0].is_empty());
        for (step, renders) in &frames[0] {
            assert_eq!(step % 3, 0, "{shape:?}: every third step of an episode");
            for (lane, png) in renders {
                let png = std::str::from_utf8(png).unwrap();
                assert!(
                    png.starts_with(&format!("lane {lane} "))
                        && png.ends_with(&format!(" tick {step}")),
                    "{png}"
                );
            }
        }
        if !shape.lanes {
            assert_eq!(frames[1], frames[0], "{shape:?}: the same frames both ways");
        }
    }
}

/// A frame an event carried: the event's kind (`"step"` or `"reset"`), the lane, the lane's
/// episode and tick as the hook counts them, and the frame.
type Frame = (&'static str, u32, u64, u64, String);

/// Hooks that read renders as a recorder does: every third step, each episode's reset and end
/// frames, and only the episodes whose index is odd (the first, the third and so on). They count each lane's episode and tick
/// from the events, and note every frame that is not the one they expected.
struct Recorder {
    needs: rlmesh::binding::runtime::RenderNeeds,
    state: Mutex<RecorderState>,
    /// The frames the env fails to render, which no event carries.
    fails: Option<RenderFails>,
}

#[derive(Default)]
struct RecorderState {
    /// Per lane: episode (from 1), tick, and whether its running episode's renders are read
    /// (an episode past the run's budget is never asked about, and is not).
    lanes: std::collections::BTreeMap<u32, (u64, u64, bool)>,
    /// The lanes the last step rolled, whose reset frame rides on the next observation.
    rolled: Vec<u32>,
    frames: Vec<Frame>,
    wrong: Vec<String>,
    /// The frames the hooks read that the env failed to render: kind, lane, episode, tick.
    missed: Vec<(&'static str, u32, u64, u64)>,
    /// The warnings the driver logged to the hooks.
    warned: Vec<String>,
}

impl Recorder {
    fn new() -> Self {
        let mut needs = rlmesh::binding::runtime::RenderNeeds::every(3);
        needs.at_reset = true;
        needs.at_episode_end = true;
        Self {
            needs,
            state: Mutex::default(),
            fails: render_fails(),
        }
    }

    /// `expected`, less the lanes whose frame at their current tick the env fails to render,
    /// which are noted as missed.
    fn rendered(
        &self,
        state: &mut RecorderState,
        kind: &'static str,
        expected: Vec<u32>,
    ) -> Vec<u32> {
        let Some(fails) = self.fails else {
            return expected;
        };
        let mut rendered = Vec::new();
        for lane in expected {
            let (episode, tick, _) = state.lanes[&lane];
            if fails(lane, episode, tick) {
                state.missed.push((kind, lane, episode, tick));
            } else {
                rendered.push(lane);
            }
        }
        rendered
    }

    fn lanes(route: &rlmesh::binding::runtime::RuntimeEnvContext, width: usize) -> Vec<u32> {
        match route.lane {
            Some(lane) => vec![lane],
            None => (0..width as u32).collect(),
        }
    }
}

impl RecorderState {
    /// Checks that `renders` are exactly the frames of `expected` lanes, each the frame its lane
    /// shows, and keeps them.
    fn check(&mut self, kind: &'static str, expected: &[u32], renders: &[(u32, Bytes)]) {
        let mut carried: Vec<u32> = renders.iter().map(|(lane, _)| *lane).collect();
        carried.sort_unstable();
        let mut wanted = expected.to_vec();
        wanted.sort_unstable();
        if carried != wanted {
            self.wrong.push(format!(
                "{kind}: frames of lanes {carried:?}, expected {wanted:?}"
            ));
        }
        for (lane, png) in renders {
            let (episode, tick, _) = self.lanes.get(lane).copied().unwrap_or_default();
            let png = String::from_utf8(png.to_vec()).unwrap();
            if png != format!("lane {lane} episode {episode} tick {tick}") {
                self.wrong.push(format!(
                    "{kind}: lane {lane} at episode {episode} tick {tick} showed {png}"
                ));
            }
            self.frames.push((kind, *lane, episode, tick, png));
        }
    }
}

#[async_trait]
impl RuntimeHooks for Recorder {
    async fn log(
        &self,
        event: rlmesh::binding::runtime::LogEvent,
    ) -> Result<(), rlmesh::binding::runtime::HookError> {
        if event.level == rlmesh::binding::runtime::LogLevel::Warn {
            self.state.lock().unwrap().warned.push(event.message);
        }
        Ok(())
    }

    fn wants_renders(&self, episode: &rlmesh::binding::runtime::EpisodeStartedEvent) -> bool {
        let wanted = episode.episode_index % 2 == 1;
        let lane = u32::try_from(episode.env_index).unwrap();
        let mut state = self.state.lock().unwrap();
        state.lanes.entry(lane).or_default().2 = wanted;
        wanted
    }

    async fn observation_emitted(
        &self,
        event: rlmesh::binding::runtime::ObservationEmittedEvent,
    ) -> Result<(), rlmesh::binding::runtime::HookError> {
        let mut state = self.state.lock().unwrap();
        let restarted = if event.is_reset {
            Self::lanes(&event.route, event.num_envs as usize)
        } else {
            std::mem::take(&mut state.rolled)
        };
        for lane in &restarted {
            let (episode, tick, _) = state.lanes.entry(*lane).or_default();
            (*episode, *tick) = (*episode + 1, 0);
        }
        let expected: Vec<u32> = restarted
            .into_iter()
            .filter(|lane| state.lanes[lane].2)
            .collect();
        let expected = self.rendered(&mut state, "reset", expected);
        state.check("reset", &expected, &event.renders);
        Ok(())
    }

    async fn step_completed(
        &self,
        event: rlmesh::binding::runtime::StepCompletedEvent,
    ) -> Result<(), rlmesh::binding::runtime::HookError> {
        let mut state = self.state.lock().unwrap();
        let lanes = Self::lanes(&event.route, event.rewards.len());
        let mut expected = Vec::new();
        for (row, lane) in lanes.iter().enumerate() {
            if event.autoreset_roll[row] {
                state.rolled.push(*lane);
                continue;
            }
            let (_, tick, wanted) = state.lanes.entry(*lane).or_default();
            *tick += 1;
            let ended = event.terminated[row] || event.truncated[row];
            if *wanted && (tick.is_multiple_of(3) || ended) {
                expected.push(*lane);
            }
            if ended {
                *wanted = false;
            }
        }
        let expected = self.rendered(&mut state, "step", expected);
        state.check("step", &expected, &event.renders);
        Ok(())
    }

    fn stream_needs(&self, _route: &rlmesh::binding::runtime::RuntimeEnvContext) -> StreamNeeds {
        let mut needs = StreamNeeds::none();
        needs.renders = Some(self.needs);
        needs
    }
}

/// Runs `shape` both ways with a [`Recorder`], checks every frame either way, and returns the
/// frames of each run.
async fn recorded(shape: Shape, tweak: &Tweak) -> [Vec<Frame>; 2] {
    let mut frames = Vec::new();
    for plays in [false, true] {
        let hooks = Arc::new(Recorder::new());
        let ran = run(shape, PACES[0], hooks.clone(), tweak, plays).await;
        assert!(ran.outcome.is_ok(), "{shape:?}: {:?}", ran.outcome);
        let kind = ran
            .report
            .as_ref()
            .and_then(|r| r.transport)
            .map(|t| t.kind);
        let expected = if plays {
            TransportKind::Plays
        } else {
            TransportKind::PerTick(PerTickReason::Switch)
        };
        assert_eq!(kind, Some(expected), "{shape:?}");
        let state = std::mem::take(&mut *hooks.state.lock().unwrap());
        assert!(
            state.wrong.is_empty(),
            "{shape:?}, plays {plays}: {:#?}",
            state.wrong
        );
        frames.push(state.frames);
    }
    frames.try_into().unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn reset_end_and_stride_frames_of_the_episodes_a_recorder_keeps_are_the_same_both_ways() {
    let _env = lock();
    let single = |length: &'static [usize], autoreset| Shape {
        lengths: length,
        lanes: false,
        autoreset,
    };
    let capped: &Tweak = &|spec| spec.max_episode_steps = Some(5);
    let cases: [(&str, Shape, &Tweak); 5] = [
        (
            "ends off the stride",
            single(&[7], AutoresetMode::Disabled),
            &|_| {},
        ),
        (
            "ends on the stride",
            single(&[6], AutoresetMode::Disabled),
            &|_| {},
        ),
        (
            "ends at a step cap off the stride",
            single(&[30], AutoresetMode::Disabled),
            capped,
        ),
        (
            "rolls by itself",
            single(&[5], AutoresetMode::NextStep),
            &|_| {},
        ),
        (
            "a vector whose lanes end on different ticks",
            Shape {
                lengths: &[4, 6, 5],
                lanes: false,
                autoreset: AutoresetMode::NextStep,
            },
            &|_| {},
        ),
    ];
    for (case, shape, tweak) in cases {
        let [off, on] = recorded(shape, tweak).await;
        assert_eq!(on, off, "{case}: the same frames both ways");
        let kinds = |kind: &str| off.iter().filter(|frame| frame.0 == kind).count();
        assert!(kinds("reset") > 0 && kinds("step") > 0, "{case}: {off:?}");
        let episodes: std::collections::BTreeSet<(u32, u64)> =
            off.iter().map(|frame| (frame.1, frame.2)).collect();
        assert!(
            episodes.iter().all(|(_, episode)| episode % 2 == 1) || shape.lengths.len() > 1,
            "{case}: only every second episode: {episodes:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_recorded_episode_takes_its_frames_in_five_requests_with_plays_where_it_took_twenty_four()
{
    let _env = lock();
    let shape = Shape {
        lengths: &[16],
        lanes: false,
        autoreset: AutoresetMode::Disabled,
    };
    let pace = Pace {
        every: 8,
        ..PACES[0]
    };
    let one: &Tweak = &|spec| spec.max_episodes = Some(1);
    let mut asked = Vec::new();
    for plays in [false, true] {
        let hooks = Arc::new(Recorder::new());
        let ran = run(shape, pace, hooks.clone(), one, plays).await;
        let report = ran.report.expect("a report");
        let state = hooks.state.lock().unwrap();
        assert!(state.wrong.is_empty(), "{:#?}", state.wrong);
        let frames: Vec<u64> = state.frames.iter().map(|frame| frame.3).collect();
        assert_eq!(frames, [0, 3, 6, 9, 12, 15, 16], "plays {plays}");
        let a = &ran.asked;
        let renders = a.renders.load(Ordering::SeqCst);
        assert_eq!(
            row(&report, "env.render", "rpc.total").map(|row| row.0),
            Some(renders),
            "every render request is counted"
        );
        asked.push([
            a.resets.load(Ordering::SeqCst),
            a.steps.load(Ordering::SeqCst),
            a.plays.load(Ordering::SeqCst),
            renders,
        ]);
    }
    assert_eq!(asked[0], [1, 16, 0, 7], "per tick: reset, steps, renders");
    assert_eq!(
        asked[1],
        [1, 0, 2, 2],
        "plays: reset, two plays, the reset frame and the end frame off the stride"
    );
}

/// [`Playing`] served as a pair env: the served env's own loop plays its chunks, one step of
/// the wrapped env per tick, and its renders show what the wrapped env shows.
struct Served(
    Playing<common::EchoVectorEnv>,
    rlmesh_spaces::EnvContract,
    bool,
);

#[async_trait]
impl rlmesh::lockstep::Served for Served {
    fn contract(&self) -> rlmesh_spaces::EnvContract {
        self.1.clone()
    }

    fn subset_step(&self) -> bool {
        self.2
    }

    async fn reset(
        &self,
        lanes: &[u32],
        seeds: Vec<i64>,
        options: Option<rlmesh_spaces::MetaMap>,
    ) -> Result<rlmesh::lockstep::Reset, rlmesh::EnvironmentError> {
        let reset = self
            .0
            .clone()
            .reset(EnvResetRequest {
                env_indices: lanes.to_vec(),
                seeds,
                options,
            })
            .await
            .unwrap();
        Ok(rlmesh::lockstep::Reset {
            observations: self.values(&reset.observation),
            info: None,
        })
    }

    async fn step(
        &self,
        lanes: &[u32],
        actions: Vec<rlmesh_spaces::SpaceValue>,
    ) -> Result<rlmesh::lockstep::Step, rlmesh::EnvironmentError> {
        let space = self.1.action_space.as_ref().unwrap();
        let action = rlmesh_spaces::leaves::encode_leaf_slab(&actions, space).unwrap();
        let step = self
            .0
            .clone()
            .step(EnvStepRequest {
                env_indices: lanes.to_vec(),
                action,
            })
            .await
            .unwrap();
        Ok(rlmesh::lockstep::Step {
            observations: self.values(&step.observation),
            rewards: step.rewards,
            terminated: step.terminated,
            truncated: step.truncated,
            info: None,
        })
    }

    async fn render(&self, lane: u32) -> Result<Option<Vec<u8>>, rlmesh::EnvironmentError> {
        if self.0.render_fails(lane) {
            return Err(no_display());
        }
        let frame = self.0.clone().render(lane).await.unwrap();
        Ok(frame.map(|frame| frame.to_vec()))
    }

    async fn close(&self) -> Result<(), rlmesh::EnvironmentError> {
        Ok(())
    }
}

impl Served {
    fn values(&self, leaves: &[Bytes]) -> Vec<rlmesh_spaces::SpaceValue> {
        let space = self.1.observation_space.as_ref().unwrap();
        let width = leaves[0].len();
        rlmesh_spaces::leaves::decode_leaf_slab(leaves, space, width).unwrap()
    }
}

/// Runs `shape` against [`Served`] over the pair with a [`Recorder`], plays on or off: the
/// frames, the render requests the driver sent apart from its plays and the transport.
async fn served_frames(shape: Shape, plays: bool) -> (Vec<Frame>, u64, TransportKind) {
    let hooks = Arc::new(Recorder::new());
    let report = served_run(shape, plays, hooks.clone())
        .await
        .expect("the run completes");
    let state = std::mem::take(&mut *hooks.state.lock().unwrap());
    assert!(
        state.wrong.is_empty(),
        "{shape:?}, plays {plays}: {:#?}",
        state.wrong
    );
    let kind = report.transport.expect("a transport").kind;
    let renders = row(&report, "env.render", "rpc.total").map_or(0, |row| row.0);
    (state.frames, renders, kind)
}

/// Runs `shape` against [`Served`] over the pair with `hooks`, plays on or off.
async fn served_run(
    shape: Shape,
    plays: bool,
    hooks: Arc<dyn RuntimeHooks>,
) -> Result<RuntimeReport, RuntimeError> {
    switch(plays);
    let mut spec = RuntimeSessionSpec {
        subset_step: false,
        ..vector_spec(shape.lengths.len(), 9)
    };
    spec.env_contract.autoreset_mode = shape.autoreset;
    spec.base_seed = Some(7);
    let mut contract = contract(&spec);
    contract.autoreset_mode = shape.autoreset;
    let env = Playing::new(
        common::EchoVectorEnv::new(0, shape.lengths.to_vec()),
        shape.lengths.len(),
    );
    let binding = rlmesh::lockstep::bind_env("127.0.0.1:0/frames", false)
        .await
        .unwrap();
    let address = binding.address();
    let shutdown = tokio_util::sync::CancellationToken::new();
    tokio::spawn(binding.serve(
        Arc::new(Served(env, contract, false)),
        rlmesh::lockstep::ServeOptions::default(),
        shutdown.clone(),
    ));
    let connected = rlmesh::binding::model::LockstepEnv::connect(&address, Default::default())
        .await
        .unwrap();
    assert!(connected.env.plays(), "the pair env plays");
    spec.env_contract = connected.contract.clone();
    let model = EchoModel {
        chunk: PACES[0].every as usize,
        surplus: 2,
        ..Default::default()
    };
    let report = RuntimeDriver::new(spec, connected.env, model, connected.contract, hooks)
        .with_schedule(ChunkSchedule::new(PACES[0].every, 0, 1, None).unwrap())
        .run()
        .await;
    shutdown.cancel();
    report
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_pair_env_shows_the_tick_an_episode_ended_on_to_the_render_after_its_play_stops() {
    let _env = lock();
    for shape in [
        Shape {
            lengths: &[7],
            lanes: false,
            autoreset: AutoresetMode::Disabled,
        },
        Shape {
            lengths: &[5],
            lanes: false,
            autoreset: AutoresetMode::NextStep,
        },
        Shape {
            lengths: &[4, 6, 5],
            lanes: false,
            autoreset: AutoresetMode::NextStep,
        },
    ] {
        let (off, rendered_off, kind_off) = served_frames(shape, false).await;
        let (on, rendered_on, kind_on) = served_frames(shape, true).await;
        assert_eq!(kind_off, TransportKind::PerTick(PerTickReason::Switch));
        assert_eq!(kind_on, TransportKind::Plays, "{shape:?}");
        assert_eq!(on, off, "{shape:?}: the same frames both ways");
        assert!(
            off.iter().any(|frame| frame.0 == "step") && off.iter().any(|f| f.0 == "reset"),
            "{shape:?}: {off:?}"
        );
        assert!(
            rendered_on < rendered_off,
            "{shape:?}: {rendered_on} render requests with plays, {rendered_off} without"
        );
    }
}

/// The seed plan of the lanes comparison: each seed's last two digits are its episode's length.
/// Lengths 1, 5 and 9 end on the first tick of a four-tick chunk, 4, 8 and 12 on its last, and
/// 3, 6, 9 and 12 on the stride.
const LANE_PLAN: [i64; 12] = [
    105, 207, 304, 408, 501, 606, 709, 803, 912, 1002, 1111, 1204,
];

/// Every frame a [`SeedRecorder`] kept, by the episode's seed: the event's kind, the step, the frame.
type SeedFrames = std::collections::BTreeMap<i64, Vec<(&'static str, i64, String)>>;

/// Hooks that record renders by episode seed: every third step and each episode's reset and end
/// frames, of the episodes at even positions in [`LANE_PLAN`].
struct SeedRecorder {
    needs: rlmesh::binding::runtime::RenderNeeds,
    state: Mutex<SeedRecorderState>,
}

#[derive(Default)]
struct SeedRecorderState {
    /// Per lane: the running episode's seed, its tick, and whether its renders are read.
    lanes: std::collections::BTreeMap<u32, (i64, i64, bool)>,
    frames: SeedFrames,
    wrong: Vec<String>,
}

impl SeedRecorder {
    fn new() -> Self {
        Self {
            needs: Recorder::new().needs,
            state: Mutex::default(),
        }
    }

    fn wanted(seed: i64) -> bool {
        LANE_PLAN.iter().position(|&s| s == seed).unwrap() % 2 == 0
    }
}

impl SeedRecorderState {
    fn check(&mut self, kind: &'static str, step: i64, expected: &[u32], renders: &[(u32, Bytes)]) {
        let mut carried: Vec<u32> = renders.iter().map(|(lane, _)| *lane).collect();
        carried.sort_unstable();
        if carried != expected {
            self.wrong.push(format!(
                "{kind} at step {step}: frames of lanes {carried:?}, expected {expected:?}"
            ));
        }
        for (lane, png) in renders {
            let (seed, tick, _) = self.lanes[lane];
            let png = String::from_utf8(png.to_vec()).unwrap();
            if png != format!("seed Some({seed}) tick {tick}") || step != tick {
                self.wrong.push(format!(
                    "{kind}: lane {lane} at seed {seed} tick {tick}, step {step}, showed {png}"
                ));
            }
            self.frames.entry(seed).or_default().push((kind, step, png));
        }
    }
}

#[async_trait]
impl RuntimeHooks for SeedRecorder {
    fn wants_renders(&self, episode: &rlmesh::binding::runtime::EpisodeStartedEvent) -> bool {
        let seed = episode.seed.expect("every episode is seeded");
        let wanted = Self::wanted(seed);
        let lane = u32::try_from(episode.env_index).unwrap();
        self.state
            .lock()
            .unwrap()
            .lanes
            .insert(lane, (seed, 0, wanted));
        wanted
    }

    async fn observation_emitted(
        &self,
        event: rlmesh::binding::runtime::ObservationEmittedEvent,
    ) -> Result<(), rlmesh::binding::runtime::HookError> {
        let mut state = self.state.lock().unwrap();
        let lane = event.route.lane.expect("each lane is its own route");
        let expected: Vec<u32> = (event.is_reset && state.lanes.get(&lane).is_some_and(|l| l.2))
            .then_some(lane)
            .into_iter()
            .collect();
        state.check("reset", 0, &expected, &event.renders);
        Ok(())
    }

    async fn step_completed(
        &self,
        event: rlmesh::binding::runtime::StepCompletedEvent,
    ) -> Result<(), rlmesh::binding::runtime::HookError> {
        let mut state = self.state.lock().unwrap();
        let lane = event.route.lane.expect("each lane is its own route");
        let (_, tick, wanted) = state.lanes.get_mut(&lane).unwrap();
        *tick += 1;
        let ended = event.terminated[0] || event.truncated[0];
        let expected: Vec<u32> = (*wanted && (*tick % 3 == 0 || ended))
            .then_some(lane)
            .into_iter()
            .collect();
        if ended {
            *wanted = false;
        }
        state.check("step", event.step, &expected, &event.renders);
        Ok(())
    }

    fn stream_needs(&self, _route: &rlmesh::binding::runtime::RuntimeEnvContext) -> StreamNeeds {
        let mut needs = StreamNeeds::none();
        needs.renders = Some(self.needs);
        needs
    }
}

/// What a lanes run gave: the frames by seed, the gates' witnesses, the plays' ends, the transport.
struct LaneRun {
    frames: SeedFrames,
    seeded: Arc<Seeded>,
    kind: TransportKind,
}

/// Runs [`LANE_PLAN`] over three RLMesh lanes with a [`SeedRecorder`], plays on or off, against
/// the env in this process or served as a pair env.
async fn lane_run(plays: bool, served: bool) -> LaneRun {
    switch(plays);
    let lanes = 3;
    let mut spec = RuntimeSessionSpec {
        subset_step: true,
        ..vector_spec(lanes, LANE_PLAN.len() as u64)
    };
    spec.env_contract.autoreset_mode = AutoresetMode::Disabled;
    spec.episode_seeds = LANE_PLAN.to_vec();
    let mut contract = contract(&spec);
    contract.autoreset_mode = AutoresetMode::Disabled;
    let mut env = Playing::new(EchoVectorEnv::new(0, vec![1000; lanes]), lanes);
    let seeded = Arc::new(Seeded::new(lanes, LANE_PLAN[0], LANE_PLAN[1]));
    env.seeded = Some(Arc::clone(&seeded));
    let hooks = Arc::new(SeedRecorder::new());
    let model = EchoModel {
        chunk: PACES[0].every as usize,
        surplus: 2,
        ..Default::default()
    };
    let schedule = ChunkSchedule::new(PACES[0].every, 0, 1, None).unwrap();
    let report = if served {
        let binding = rlmesh::lockstep::bind_env("127.0.0.1:0/lanes", false)
            .await
            .unwrap();
        let address = binding.address();
        let shutdown = tokio_util::sync::CancellationToken::new();
        tokio::spawn(binding.serve(
            Arc::new(Served(env, contract, true)),
            rlmesh::lockstep::ServeOptions::default(),
            shutdown.clone(),
        ));
        let connected = rlmesh::binding::model::LockstepEnv::connect(&address, Default::default())
            .await
            .unwrap();
        assert!(connected.env.plays(), "the pair env plays");
        spec.env_contract = connected.contract.clone();
        let report = RuntimeDriver::new(
            spec,
            connected.env,
            model,
            connected.contract,
            hooks.clone(),
        )
        .with_schedule(schedule)
        .run()
        .await;
        shutdown.cancel();
        report
    } else {
        RuntimeDriver::new(spec, env, model, contract, hooks.clone())
            .with_schedule(schedule)
            .run()
            .await
    };
    let report = report.expect("the run completes");
    assert_eq!(report.total_episodes, LANE_PLAN.len() as i64);
    let state = std::mem::take(&mut *hooks.state.lock().unwrap());
    assert!(
        state.wrong.is_empty(),
        "served {served}, plays {plays}: {:#?}",
        state.wrong
    );
    LaneRun {
        frames: state.frames,
        seeded,
        kind: report.transport.expect("a transport").kind,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn each_episode_s_frames_over_rlmesh_lanes_are_the_same_both_ways_by_its_seed() {
    let _env = lock();
    let expected: SeedFrames = LANE_PLAN
        .iter()
        .filter(|&&seed| SeedRecorder::wanted(seed))
        .map(|&seed| {
            let length = Seeded::length(seed) as i64;
            let ticks = std::iter::once(0)
                .chain((3..length).step_by(3))
                .chain([length]);
            let frames = ticks
                .map(|tick| {
                    let kind = if tick == 0 { "reset" } else { "step" };
                    (kind, tick, format!("seed Some({seed}) tick {tick}"))
                })
                .collect();
            (seed, frames)
        })
        .collect();
    for served in [false, true] {
        let off = lane_run(false, served).await;
        let on = lane_run(true, served).await;
        assert_eq!(off.kind, TransportKind::PerTick(PerTickReason::Switch));
        assert_eq!(on.kind, TransportKind::Plays, "served {served}");
        assert_eq!(off.frames, expected, "served {served}, plays off");
        assert_eq!(
            on.frames, off.frames,
            "served {served}: the same frames both ways"
        );
        for (arm, ran) in [("off", &off), ("on", &on)] {
            assert!(
                ran.seeded.held.load(Ordering::SeqCst),
                "served {served}, {arm}: a lane was mid-chunk while another's episode ended"
            );
            assert!(
                ran.seeded.overlapped.load(Ordering::SeqCst),
                "served {served}, {arm}: a lane reset while another's end frame was fetched"
            );
        }
        if !served {
            let ends = on.seeded.ends.lock().unwrap().clone();
            assert!(
                ends.iter()
                    .any(|&(_, offset, count)| offset == 0 && count > 1),
                "an episode ended on a chunk's first tick: {ends:?}"
            );
            assert!(
                ends.iter()
                    .any(|&(_, offset, count)| count > 1 && offset + 1 == count),
                "an episode ended on a chunk's last tick: {ends:?}"
            );
        }
    }
}

#[path = "common/toy.rs"]
mod toy;

/// The toy model with a chunked predict: each frame acts on the observation it was computed from.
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

/// The toy's step recorder: a Rust hook that overrides nothing but `on_step`.
#[derive(Default)]
struct SafeSteps(toy::Steps);

impl rlmesh::RunHooks for SafeSteps {
    fn on_step(&mut self, event: &rlmesh::StepEvent) -> rlmesh::Result<Flow> {
        self.0.on_step(event)
    }
}

#[test]
fn a_served_env_run_through_the_public_api_is_the_same_with_plays_on_and_off() {
    use rlmesh::{Clock, EnvServer, EnvServerOptions, Model, ModelOptions, RunOptions};
    let _env = lock();
    let counted = Counted::default();
    let server = EnvServer::new(
        counted.clone(),
        EnvServerOptions {
            address: Some("127.0.0.1:0/toy".into()),
            ..Default::default()
        },
    )
    .unwrap();
    server.start().unwrap();
    let model = Model::new(Chunked, ModelOptions::default()).unwrap();
    let run = |plays: bool, hooked: bool| {
        switch(plays);
        let before = counted.counts();
        let mut steps = SafeSteps::default();
        let result = model
            .run(
                server.address(),
                RunOptions {
                    seeds: Some(vec![3, 11, 4, 8, 6]),
                    clock: Clock::stepped().replan_every(4).latency(1).into(),
                    hooks: hooked.then_some(&mut steps as &mut dyn rlmesh::RunHooks),
                    ..Default::default()
                },
            )
            .unwrap();
        let count = |op: &str| {
            result
                .telemetry
                .iter()
                .find(|row| row.op == op && row.metric == "rpc.total")
                .map_or(0, |row| u64::try_from(row.count).unwrap_or(0))
        };
        let after = counted.counts();
        let env = (
            after.0 - before.0,
            after.1 - before.1,
            count("env.play"),
            count("env.step"),
        );
        let played = env.2 > 0;
        let episodes: Vec<String> = result
            .episodes
            .iter()
            .map(|e| {
                format!(
                    "{} {:?} {} {} {}",
                    e.index, e.seed, e.steps, e.reward, e.terminated
                )
            })
            .collect();
        (episodes, steps.0.rows, played, env)
    };
    for hooked in [false, true] {
        let off = run(false, hooked);
        let on = run(true, hooked);
        assert!(
            !off.2 && on.2,
            "hooked {hooked}: plays only when switched on"
        );
        let ((resets, steps, _, stepped), (on_resets, on_steps, _, on_stepped)) = (off.3, on.3);
        assert_eq!(
            (on_resets, on_steps),
            (resets, steps),
            "the env reset and stepped alike"
        );
        assert_eq!(stepped, steps, "off: one request per step");
        assert!(
            on_stepped < steps,
            "on: plays carried steps, {on_stepped} of {steps} alone"
        );
        assert_eq!(on.0, off.0, "hooked {hooked}: episodes");
        assert_eq!(on.1, off.1, "hooked {hooked}: every step event");
        assert_eq!(off.0.len(), 5);
    }
    server.shutdown().unwrap();
}

/// The toy, counting the resets and steps it is asked for.
#[derive(Clone, Default)]
struct Counted {
    toy: Arc<Mutex<Option<toy::Toy>>>,
    resets: Arc<AtomicU64>,
    steps: Arc<AtomicU64>,
}

impl Counted {
    fn counts(&self) -> (u64, u64) {
        (
            self.resets.load(Ordering::SeqCst),
            self.steps.load(Ordering::SeqCst),
        )
    }

    fn with<T>(&self, call: impl FnOnce(&mut toy::Toy) -> T) -> T {
        call(self.toy.lock().unwrap().get_or_insert_with(toy::Toy::new))
    }
}

impl rlmesh::Env for Counted {
    fn observation_space(&self) -> rlmesh::spaces::Space {
        self.with(|toy| toy.observation_space())
    }

    fn action_space(&self) -> rlmesh::spaces::Space {
        self.with(|toy| toy.action_space())
    }

    fn reset(
        &mut self,
        seed: Option<i64>,
        options: Option<&rlmesh::InfoDict>,
    ) -> rlmesh::Result<(rlmesh::Value, rlmesh::InfoDict)> {
        self.resets.fetch_add(1, Ordering::SeqCst);
        self.with(|toy| toy.reset(seed, options))
    }

    fn step(
        &mut self,
        action: Option<rlmesh::Value>,
    ) -> rlmesh::Result<(rlmesh::Value, f64, bool, bool, rlmesh::InfoDict)> {
        self.steps.fetch_add(1, Ordering::SeqCst);
        self.with(|toy| toy.step(action))
    }
}

/// The toy, declaring a chunk of 2 and recording the length of every plan it is handed.
struct PlannedToy {
    toy: toy::Toy,
    plans: Arc<Mutex<Vec<usize>>>,
}

impl rlmesh::Env for PlannedToy {
    fn observation_space(&self) -> rlmesh::spaces::Space {
        self.toy.observation_space()
    }

    fn action_space(&self) -> rlmesh::spaces::Space {
        self.toy.action_space()
    }

    fn metadata(&self) -> Option<rlmesh::Metadata> {
        let mut metadata = rlmesh::Metadata::new();
        metadata.insert(rlmesh::ENV_CHUNK_KEY, rlmesh::Value::Int(2));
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

    fn plan(&mut self, actions: &[rlmesh::Value]) -> rlmesh::Result<()> {
        self.plans.lock().unwrap().push(actions.len());
        Ok(())
    }
}

#[test]
fn a_chunking_env_runs_with_a_rust_hook_that_overrides_nothing_local_and_served() {
    use rlmesh::{EnvServer, EnvServerOptions, Model, ModelOptions, RunOptions};
    let _env = lock();
    switch(true);
    let model = Model::new(Chunked, ModelOptions::default()).unwrap();
    fn options(steps: &mut SafeSteps) -> RunOptions<'_> {
        RunOptions {
            seeds: Some(vec![3, 11, 4]),
            hooks: Some(steps as &mut dyn rlmesh::RunHooks),
            ..Default::default()
        }
    }
    let plans = Arc::new(Mutex::new(Vec::new()));
    let mut env = PlannedToy {
        toy: toy::Toy::new(),
        plans: Arc::clone(&plans),
    };
    let mut local = SafeSteps::default();
    let ran = model.run(&mut env, options(&mut local)).unwrap();
    assert_eq!(ran.episodes.len(), 3);
    assert!(!plans.lock().unwrap().is_empty());
    assert!(
        !ran.telemetry.iter().any(|row| row.op == "env.play"),
        "an env object in this process steps one request per tick"
    );

    let served = Arc::new(Mutex::new(Vec::new()));
    let server = EnvServer::new(
        PlannedToy {
            toy: toy::Toy::new(),
            plans: Arc::clone(&served),
        },
        EnvServerOptions {
            address: Some("127.0.0.1:0/planned".into()),
            ..Default::default()
        },
    )
    .unwrap();
    server.start().unwrap();
    let mut remote = SafeSteps::default();
    let over_wire = model.run(server.address(), options(&mut remote)).unwrap();
    server.shutdown().unwrap();
    assert!(
        over_wire
            .telemetry
            .iter()
            .any(|row| row.op == "env.play" && row.metric == "rpc.total"),
        "a served env plays its chunks"
    );
    assert_eq!(*served.lock().unwrap(), *plans.lock().unwrap());
    assert_eq!(remote.0.rows, local.0.rows);
}

/// A hook that replaces every action through the binding-only transform without declaring it.
struct Undeclared;

impl rlmesh::RunHooks for Undeclared {
    fn transform_action(
        &mut self,
        _episode: i64,
        _step: i64,
        _action: &rlmesh::Value,
    ) -> rlmesh::Result<Option<rlmesh::Value>> {
        Ok(Some(rlmesh::Value::Int(0)))
    }
}

#[test]
fn an_action_transform_a_hook_did_not_declare_fails_the_run() {
    use rlmesh::{EnvServer, EnvServerOptions, Model, ModelOptions, RunOptions};
    let _env = lock();
    switch(true);
    let server = EnvServer::new(
        toy::Toy::new(),
        EnvServerOptions {
            address: Some("127.0.0.1:0/undeclared".into()),
            ..Default::default()
        },
    )
    .unwrap();
    server.start().unwrap();
    let model = Model::new(Chunked, ModelOptions::default()).unwrap();
    let mut hooks = Undeclared;
    let failed = model.run(
        server.address(),
        RunOptions {
            seeds: Some(vec![3]),
            clock: rlmesh::Clock::stepped().replan_every(4).into(),
            hooks: Some(&mut hooks as &mut dyn rlmesh::RunHooks),
            ..Default::default()
        },
    );
    server.shutdown().unwrap();
    let why = failed
        .expect_err("an undeclared transform is refused")
        .to_string();
    assert!(why.contains("did not declare"), "{why}");
}

/// A handler with no route setup that says it computes chunks: every row's chunk of two of the
/// toy's action 0.
struct ReportsChunks(bool);

#[async_trait]
impl rlmesh::binding::model::ModelHandler for ReportsChunks {
    async fn predict(
        &mut self,
        observation: rlmesh::binding::model::ModelObservation,
    ) -> rlmesh::Result<Vec<rlmesh_spaces::SpaceValue>> {
        Ok(vec![
            rlmesh_spaces::SpaceValue::Discrete(0);
            observation.num_envs
        ])
    }

    async fn predict_chunked(
        &mut self,
        observation: rlmesh::binding::model::ModelObservation,
    ) -> rlmesh::Result<rlmesh::binding::model::PredictFrames> {
        let rows = vec![rlmesh_spaces::SpaceValue::Discrete(0); observation.num_envs];
        Ok(rlmesh::binding::model::PredictFrames {
            actions: rows.clone(),
            replay: vec![rows],
        })
    }

    async fn reported_chunks(&mut self) -> rlmesh::Result<Option<bool>> {
        Ok(self.0.then_some(true))
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_worker_whose_handler_reports_chunks_runs_a_chunking_env() {
    use rlmesh::binding::model::{ModelWorker, RunLocalOptions};
    use rlmesh::{EnvServer, EnvServerOptions};
    let _env = lock();
    let plans = Arc::new(Mutex::new(Vec::new()));
    let server = EnvServer::new(
        PlannedToy {
            toy: toy::Toy::new(),
            plans: Arc::clone(&plans),
        },
        EnvServerOptions {
            address: Some("127.0.0.1:0/planned-worker".into()),
            ..Default::default()
        },
    )
    .unwrap();
    server.start().unwrap();
    let options = || {
        RunLocalOptions::parse(server.address())
            .unwrap()
            .for_episodes(2)
            .base_seed(1)
    };
    let silent = ModelWorker::new(ReportsChunks(false))
        .run_local_async(options())
        .await
        .unwrap_err()
        .to_string();
    assert!(
        silent.contains("does not say it computes chunks"),
        "{silent}"
    );
    let report = ModelWorker::new(ReportsChunks(true))
        .run_local_async(options())
        .await
        .unwrap();
    server.shutdown().unwrap();
    assert_eq!(report.total_episodes, 2);
    assert!(!plans.lock().unwrap().is_empty());
}

/// The warnings logged in this process, each its fields by name (`message` among them).
static WARNINGS: Mutex<Vec<std::collections::BTreeMap<String, String>>> = Mutex::new(Vec::new());

struct Warnings;

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Warnings {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        struct Fields(std::collections::BTreeMap<String, String>);
        impl tracing::field::Visit for Fields {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                self.0
                    .insert(field.name().to_string(), format!("{value:?}"));
            }
            fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
                self.0.insert(field.name().to_string(), value.to_string());
            }
        }
        if *event.metadata().level() == tracing::Level::WARN {
            let mut fields = Fields(std::collections::BTreeMap::new());
            event.record(&mut fields);
            WARNINGS.lock().unwrap().push(fields.0);
        }
    }
}

/// The warnings about failed renders logged since the last call.
fn render_warnings() -> Vec<std::collections::BTreeMap<String, String>> {
    use tracing_subscriber::layer::SubscriberExt;
    static INSTALLED: std::sync::Once = std::sync::Once::new();
    INSTALLED.call_once(|| {
        tracing::subscriber::set_global_default(tracing_subscriber::registry().with(Warnings))
            .unwrap();
    });
    std::mem::take(&mut *WARNINGS.lock().unwrap())
        .into_iter()
        .filter(|warning| warning["message"].contains("failed to render"))
        .collect()
}

/// The env fails to render lanes 0 and 2 at chosen ticks, among them reset, stride and end
/// frames, and lane 1 never.
fn fails_some(lane: u32, episode: u64, tick: u64) -> bool {
    lane != 1 && (u64::from(lane) + episode + tick).is_multiple_of(3)
}

/// What a run with a [`Recorder`] gave: its episodes, the frames the hooks got and the ones the
/// env failed to render, and the failed-render warnings it logged.
struct SoftRun {
    episodes: Vec<(i32, i64, u64, bool, bool)>,
    frames: Vec<Frame>,
    missed: Vec<(&'static str, u32, u64, u64)>,
    warnings: Vec<std::collections::BTreeMap<String, String>>,
    warned: Vec<String>,
    kind: TransportKind,
}

async fn soft_run(shape: Shape, plays: bool, served: bool) -> SoftRun {
    render_warnings();
    let hooks = Arc::new(Recorder::new());
    let report = if served {
        served_run(shape, plays, hooks.clone()).await
    } else {
        let ran = run(shape, PACES[0], hooks.clone(), &|_| {}, plays).await;
        ran.outcome
            .map_err(RuntimeError::Protocol)
            .map(|_| ran.report.unwrap())
    };
    let report = report.unwrap_or_else(|err| {
        panic!("{shape:?}, plays {plays}, served {served}: the run completes: {err}")
    });
    let state = std::mem::take(&mut *hooks.state.lock().unwrap());
    assert!(
        state.wrong.is_empty(),
        "{shape:?}, plays {plays}, served {served}: {:#?}",
        state.wrong
    );
    let mut episodes: Vec<_> = report
        .episodes
        .iter()
        .map(|e| {
            (
                e.env_index,
                e.step_count,
                e.cumulative_reward.to_bits(),
                e.terminated,
                e.truncated,
            )
        })
        .collect();
    episodes.sort_unstable();
    SoftRun {
        episodes,
        frames: state.frames,
        missed: state.missed,
        warnings: render_warnings(),
        warned: state.warned,
        kind: report.transport.expect("a transport").kind,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_render_the_env_fails_is_a_missing_frame_warned_once_per_episode_and_the_run_goes_on() {
    let _env = lock();
    for shape in [
        Shape {
            lengths: &[7],
            lanes: false,
            autoreset: AutoresetMode::Disabled,
        },
        Shape {
            lengths: &[5],
            lanes: false,
            autoreset: AutoresetMode::NextStep,
        },
        Shape {
            lengths: &[4, 6, 5],
            lanes: false,
            autoreset: AutoresetMode::NextStep,
        },
    ] {
        *RENDER_FAILS.lock().unwrap() = None;
        let clean = soft_run(shape, false, false).await;
        assert!(clean.missed.is_empty() && clean.warnings.is_empty());
        *RENDER_FAILS.lock().unwrap() = Some(fails_some);
        for served in [false, true] {
            let off = soft_run(shape, false, served).await;
            let on = soft_run(shape, true, served).await;
            let case = format!("{shape:?}, served {served}");
            assert_eq!(off.kind, TransportKind::PerTick(PerTickReason::Switch));
            assert_eq!(on.kind, TransportKind::Plays, "{case}");
            assert_eq!(
                off.episodes, clean.episodes,
                "{case}: the episodes a clean run has"
            );
            assert_eq!(
                on.episodes, off.episodes,
                "{case}: the same episodes both ways"
            );
            assert_eq!(on.frames, off.frames, "{case}: the same frames both ways");
            assert_eq!(
                on.missed, off.missed,
                "{case}: the same frames missed both ways"
            );
            let kept: Vec<&Frame> = clean
                .frames
                .iter()
                .filter(|frame| !fails_some(frame.1, frame.2, frame.3))
                .collect();
            assert_eq!(
                off.frames.iter().collect::<Vec<_>>(),
                kept,
                "{case}: every frame the env renders, on the event it rode on in a clean run"
            );
            let missed_kind = |kind: &str| off.missed.iter().any(|m| m.0 == kind);
            assert!(
                missed_kind("reset") && missed_kind("step"),
                "{case}: reset and step frames are missed: {:?}",
                off.missed
            );
            if shape.lengths == [7] {
                assert!(
                    off.missed.contains(&("step", 0, 5, 7)),
                    "{case}: an end frame off the stride is missed: {:?}",
                    off.missed
                );
            }
            let episodes: std::collections::BTreeSet<(u32, u64)> =
                off.missed.iter().map(|m| (m.1, m.2)).collect();
            let ticks: std::collections::BTreeSet<(String, String)> = off
                .missed
                .iter()
                .map(|m| (m.1.to_string(), m.3.to_string()))
                .collect();
            for (arm, ran) in [("off", &off), ("on", &on)] {
                let mut seen = std::collections::BTreeSet::new();
                for warning in &ran.warnings {
                    let message = &warning["message"];
                    assert!(message.contains("no display"), "{case}, {arm}: {message}");
                    let at = (warning["lane"].clone(), warning["tick"].clone());
                    assert!(
                        ticks.contains(&at),
                        "{case}, {arm}: {at:?} was not missed: {message}"
                    );
                    if let Some(id) = warning.get("episode_id") {
                        assert!(seen.insert(id.clone()), "{case}, {arm}: {id} warned twice");
                    }
                }
                let logged: Vec<&String> = ran
                    .warnings
                    .iter()
                    .filter(|warning| warning.contains_key("episode_id"))
                    .map(|warning| &warning["message"])
                    .collect();
                assert_eq!(
                    ran.warned.iter().collect::<Vec<_>>(),
                    logged,
                    "{case}, {arm}: the hooks get each warning the driver logs"
                );
            }
            let driver = |ran: &SoftRun| {
                ran.warnings
                    .iter()
                    .filter(|warning| warning.contains_key("episode_id"))
                    .count()
            };
            assert_eq!(
                off.warnings.len(),
                episodes.len(),
                "{case}, off: one warning per episode that missed a frame: {:#?}",
                off.warnings
            );
            assert_eq!(
                driver(&off),
                off.warnings.len(),
                "{case}: off, the driver warns"
            );
            if served {
                assert!(
                    on.warnings.len() >= episodes.len() && on.warnings.len() <= 2 * episodes.len(),
                    "{case}, on: each such episode warned once by the side that rendered it, \
                     at most once per side: {:#?}",
                    on.warnings
                );
                assert!(
                    driver(&on) < on.warnings.len(),
                    "{case}, on: the served env warned of a frame it left out of a play"
                );
            } else {
                assert!(
                    driver(&on) <= episodes.len(),
                    "{case}, on: {:#?}",
                    on.warnings
                );
            }
        }
    }
    *RENDER_FAILS.lock().unwrap() = None;
}
