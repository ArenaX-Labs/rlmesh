#![allow(clippy::unwrap_used)]

//! `Model::run` on the wall clock against a scripted robot in an in-process session.
//!
//! Every wait is on a condition: a hook's step count, a session snapshot, or a robot's edge
//! counters. Nothing asserts on how long anything took.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rlmesh::adapters::{ModelSpec, SpecMetadata};
use rlmesh::prelude::*;
use rlmesh::{
    Clock, DType, Flow, Model, ModelOptions, Priority, RunHooks, RunMode, RunOptions, RunResult,
    StepEvent, Tensor,
};
use rlmesh_session::SessionAddress;
use rlmesh_session::address::Address;
use rlmesh_session::edge::Robot;
use rlmesh_session::sdk::EmbeddedHost;

const WAIT: Duration = Duration::from_secs(20);

const VLA_ROBOT: &str = r#"{
    "scene/cam": {"kind": "camera", "width": 8, "height": 6, "hz": 30},
    "wrist/cam": {"kind": "camera", "width": 8, "height": 6, "hz": 30},
    "tcp": {"kind": "pose", "frame": "robot_base", "child": "tool0", "hz": 100,
            "command": "delta", "safe": "stop", "max_action_age_ms": 5000},
    "gripper": {"kind": "gripper", "hz": 100, "command": "position", "safe": "hold",
                "max_action_age_ms": 5000},
    "task": {"kind": "text"}
}"#;

const VLA_SPEC: &str = r#"{
  "input": {
    "primary": {"type": "image", "role": "image/primary", "height": 4, "width": 4,
                "fit": "stretch"},
    "wrist": {"type": "image", "role": "image/wrist", "height": 4, "width": 4,
              "fit": "stretch"},
    "instruction": {"type": "text", "role": "text/instruction"},
    "state": {"type": "state", "components": [
      {"dim": 3, "role": "proprio/eef_pos"},
      {"encoding": "axis_angle", "role": "proprio/eef_rot"},
      {"dim": 1, "role": "proprio/gripper"}]}
  },
  "output": {"components": [
    {"dim": 3, "role": "action/delta_eef_pos"},
    {"dim": 3, "encoding": "axis_angle", "role": "action/delta_eef_rot"},
    {"dim": 1, "role": "action/gripper"}]}
}"#;

/// A model that returns a chunk of small actions and counts its calls.
#[derive(Clone, Default)]
struct Steady {
    calls: Arc<AtomicU64>,
}

impl Policy for Steady {
    const CORNERS: Corners = Corners::PREDICT.union(Corners::PREDICT_CHUNK);

    fn predict(&mut self, observation: Value) -> rlmesh::Result<Value> {
        self.predict_chunk(observation, 1)
    }

    fn predict_chunk(&mut self, _: Value, horizon: u32) -> rlmesh::Result<Value> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let frames = horizon as usize;
        let values: Vec<f32> = (0..frames * 7).map(|i| (i % 7) as f32 * 0.01).collect();
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let shape: &[usize] = if frames == 1 { &[7] } else { &[frames, 7] };
        Value::Tensor(Tensor::new(&bytes, shape, DType::Float32)?).pipe(Ok)
    }
}

trait Pipe: Sized {
    fn pipe<T>(self, f: impl FnOnce(Self) -> T) -> T {
        f(self)
    }
}

impl<T> Pipe for T {}

fn model(steady: &Steady) -> Model {
    Model::new(
        steady.clone(),
        ModelOptions {
            spec: Some(ModelSpec::from_json(VLA_SPEC).unwrap().into()),
            ..Default::default()
        },
    )
    .unwrap()
}

/// Stops the run after `limit` steps, and reports each step's count.
struct StopAfter {
    limit: i64,
    seen: mpsc::Sender<i64>,
    gate: Option<Arc<AtomicBool>>,
}

impl RunHooks for StopAfter {
    fn on_step(&mut self, event: &StepEvent) -> rlmesh::Result<Flow> {
        let _ = self.seen.send(event.step);
        let open = self
            .gate
            .as_ref()
            .is_none_or(|gate| gate.load(Ordering::SeqCst));
        if open && event.step + 1 >= self.limit {
            return Ok(Flow::Stop(Some("enough".into())));
        }
        Ok(Flow::Continue)
    }
}

fn publish(robot: &Robot, path: &str, now: i64) {
    let f32s = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    match path {
        "scene/cam" | "wrist/cam" => {
            robot.publish(path, now, &[&[7_u8; 8 * 6 * 3]]).unwrap();
        }
        "tcp" => {
            let (pos, rot) = (f32s(&[0.1, 0.2, 0.3]), f32s(&[0.0, 0.0, 0.0, 1.0]));
            robot.publish(path, now, &[&pos, &rot]).unwrap();
        }
        "gripper" => {
            robot.publish(path, now, &[&f32s(&[0.5])]).unwrap();
        }
        "task" => {
            robot.publish(path, now, &[b"pick the cube"]).unwrap();
        }
        other => panic!("no sample for {other}"),
    }
}

/// A running robot loop: [`World::publishing`].
struct Publishing {
    stop: mpsc::Sender<()>,
    paths: Arc<Mutex<Vec<&'static str>>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Publishing {
    fn only(&self, paths: &[&'static str]) {
        *self.paths.lock().unwrap() = paths.to_vec();
    }
}

impl Drop for Publishing {
    fn drop(&mut self) {
        let _ = self.stop.send(());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

struct World {
    rt: tokio::runtime::Runtime,
    host: EmbeddedHost,
    robot: Arc<Robot>,
}

impl World {
    fn start(robot_json: &str) -> Self {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let (host, robot) = rt.block_on(async {
            let host = EmbeddedHost::start(
                &Address::session(":0/wall").unwrap(),
                Duration::from_millis(500),
            )
            .await
            .unwrap();
            let robot = rlmesh_session::sdk::connect_robot(host.address(), "arm", robot_json, WAIT)
                .await
                .unwrap();
            (host, Arc::new(robot))
        });
        Self { rt, host, robot }
    }

    fn session(&self) -> &SessionAddress {
        self.host.address()
    }

    fn address(&self) -> String {
        self.session().participant_invite("arm")
    }

    fn arm(&self) {
        self.rt.block_on(self.robot.participant().arm()).unwrap();
    }

    fn disarm(&self) {
        self.rt.block_on(self.robot.participant().disarm()).unwrap();
    }

    /// Waits until the session's state satisfies `done`.
    fn until(
        &self,
        what: &str,
        done: impl FnMut(&rlmesh_session::wire::AuthoritySnapshot) -> bool,
    ) {
        self.rt
            .block_on(self.robot.participant().wait_for(what, WAIT, done))
            .unwrap_or_else(|e| panic!("{what}: {e}"));
    }

    /// A robot loop that publishes the samples of `paths` until stopped, as a robot keeps
    /// publishing whether or not a model reads it: its period is the robot's, not a wait any
    /// assertion depends on.
    fn publishing(&self, paths: &[&'static str]) -> Publishing {
        let (stop, stopped) = mpsc::channel::<()>();
        let paths = Arc::new(Mutex::new(paths.to_vec()));
        let (robot, shared) = (self.robot.clone(), paths.clone());
        let thread = std::thread::spawn(move || {
            loop {
                let now = robot.participant().clock().now_ns();
                for path in shared.lock().unwrap().iter() {
                    publish(&robot, path, now);
                }
                match stopped.recv_timeout(Duration::from_millis(20)) {
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    _ => return,
                }
            }
        });
        Publishing {
            stop,
            paths,
            thread: Some(thread),
        }
    }

    fn accepted(&self, path: &str) -> u64 {
        self.robot.edge_stats(path).unwrap().accepted
    }

    /// Waits until the robot's edge accepted a chunk on `path`, as the session's own tests wait.
    fn until_accepted(&self, path: &str) {
        let started = Instant::now();
        while self.accepted(path) == 0 {
            assert!(started.elapsed() < WAIT, "no chunk reached {path}");
            std::thread::yield_now();
        }
    }
}

const ALL: [&str; 5] = ["scene/cam", "wrist/cam", "tcp", "gripper", "task"];

fn run(model: &Model, address: &str, options: RunOptions<'_>) -> rlmesh::Result<RunResult> {
    model.run(address, options)
}

#[test]
fn a_catalog_vla_spec_binds_a_robot_s_cameras_pose_and_gripper_and_commands_it() {
    let world = World::start(VLA_ROBOT);
    world.arm();
    let _robot = world.publishing(&ALL);
    let steady = Steady::default();
    let model = model(&steady);
    let (seen, _steps) = mpsc::channel();
    let mut hooks = StopAfter {
        limit: 3,
        seen,
        gate: None,
    };
    let result = run(
        &model,
        &world.address(),
        RunOptions {
            clock: Clock::wall().tick_hz(20.0).replan_every(4).into(),
            hooks: Some(&mut hooks),
            ..Default::default()
        },
    )
    .unwrap();
    let wall = result.wall.clone().expect("a wall-clock result");
    assert!(result.episodes.is_empty());
    assert_eq!(result.stop_reason.as_deref(), Some("enough"));
    assert_eq!(
        result.clock.as_ref().map(|c| c.kind),
        Some(rlmesh::clock::ClockKind::Wall)
    );
    assert!(wall.starts >= 3, "{wall:?}");
    assert!(wall.chunks_sent >= 3, "{wall:?}");
    assert_eq!(wall.skipped.len(), 8, "{wall:?}");
    let notes: Vec<&str> = result
        .advisories
        .iter()
        .map(|a| a.message.as_str())
        .collect();
    for line in [
        "image/primary is read from arm:scene/cam (camera)",
        "image/wrist is read from arm:wrist/cam (camera)",
        "text/instruction is read from arm:task (text)",
        "proprio/eef_pos is read from arm:tcp (pose, field pos)",
        "proprio/eef_rot is read from arm:tcp (pose, field rot)",
        "proprio/gripper is read from arm:gripper (gripper)",
        "action/delta_eef_pos commands arm:tcp (pose, delta)",
        "action/gripper commands arm:gripper (gripper, position)",
    ] {
        assert!(notes.contains(&line), "{line}: {notes:#?}");
    }
    world.until_accepted("tcp");
    world.until_accepted("gripper");
    assert!(steady.calls.load(Ordering::SeqCst) >= 3);
}

#[test]
fn a_shadow_run_predicts_and_commands_nothing() {
    let world = World::start(VLA_ROBOT);
    world.disarm();
    let _robot = world.publishing(&ALL);
    let steady = Steady::default();
    let model = model(&steady);
    let (seen, _steps) = mpsc::channel();
    let mut hooks = StopAfter {
        limit: 3,
        seen,
        gate: None,
    };
    let result = run(
        &model,
        &world.address(),
        RunOptions {
            clock: Clock::wall().tick_hz(20.0).replan_every(4).into(),
            mode: Some(RunMode::Shadow),
            hooks: Some(&mut hooks),
            ..Default::default()
        },
    )
    .unwrap();
    let wall = result.wall.unwrap();
    assert!(wall.shadow_predictions >= 3, "{wall:?}");
    assert_eq!(wall.chunks_sent, 0, "{wall:?}");
    assert_eq!(world.accepted("tcp"), 0);
    assert_eq!(world.accepted("gripper"), 0);
}

#[test]
fn starts_wait_for_an_input_that_never_came_and_skip_inputs_older_than_max_age() {
    let world = World::start(VLA_ROBOT);
    world.arm();
    let robot = world.publishing(&["scene/cam", "wrist/cam", "tcp", "task"]);
    let steady = Steady::default();
    let model = model(&steady);
    let address = world.address();
    let result = run(
        &model,
        &address,
        RunOptions {
            clock: Clock::wall().tick_hz(20.0).replan_every(2).into(),
            duration: Some(Duration::from_millis(500)),
            ..Default::default()
        },
    )
    .unwrap();
    let wall = result.wall.unwrap();
    assert_eq!(wall.starts, 0, "{wall:?}");
    assert!(wall.skipped["waiting_for"] > 0, "{wall:?}");

    robot.only(&ALL);
    let (seen, steps) = mpsc::channel();
    let result = std::thread::scope(|scope| {
        let running = scope.spawn(|| {
            let mut hooks = StopAfter {
                limit: i64::MAX,
                seen,
                gate: None,
            };
            run(
                &model,
                &address,
                RunOptions {
                    clock: Clock::wall()
                        .tick_hz(20.0)
                        .replan_every(2)
                        .max_age(Duration::from_millis(100))
                        .into(),
                    duration: Some(Duration::from_millis(1500)),
                    hooks: Some(&mut hooks),
                    ..Default::default()
                },
            )
        });
        steps.recv_timeout(WAIT).expect("a first step");
        robot.only(&["scene/cam", "wrist/cam", "tcp", "task"]);
        running.join().unwrap()
    })
    .unwrap();
    let wall = result.wall.unwrap();
    assert!(wall.starts >= 1, "{wall:?}");
    assert!(wall.skipped["stale_input"] > 0, "{wall:?}");
}

#[test]
fn a_run_takes_its_leases_again_after_a_disarm_and_a_re_arm() {
    let world = World::start(VLA_ROBOT);
    world.arm();
    let _robot = world.publishing(&ALL);
    let steady = Steady::default();
    let model = model(&steady);
    let (seen, steps) = mpsc::channel();
    let gate = Arc::new(AtomicBool::new(false));
    let address = world.address();
    let result = std::thread::scope(|scope| {
        let hook_gate = gate.clone();
        let running = scope.spawn(|| {
            let mut hooks = StopAfter {
                limit: 4,
                seen,
                gate: Some(hook_gate),
            };
            run(
                &model,
                &address,
                RunOptions {
                    clock: Clock::wall().tick_hz(20.0).replan_every(4).into(),
                    hooks: Some(&mut hooks),
                    ..Default::default()
                },
            )
        });
        steps.recv_timeout(WAIT).expect("a first step");
        world.disarm();
        world.until("the run's lease ended", |s| s.leases.is_empty());
        world.arm();
        world.until("the run holding its lease again", |s| !s.leases.is_empty());
        gate.store(true, Ordering::SeqCst);
        running.join().unwrap()
    })
    .unwrap();
    let wall = result.wall.unwrap();
    assert!(wall.starts >= 4, "{wall:?}");
    assert!(wall.chunks_sent >= 2, "{wall:?}");
}

#[test]
fn an_operator_run_preempts_a_model_run_and_hands_the_robot_back_when_it_ends() {
    let world = World::start(VLA_ROBOT);
    world.arm();
    let _robot = world.publishing(&ALL);
    let (driver, operator) = (Steady::default(), Steady::default());
    let (driver_model, operator_model) = (model(&driver), model(&operator));
    let address = world.address();
    let operator_done = Arc::new(AtomicBool::new(false));
    let after_hand_back = Arc::new(Mutex::new(Vec::new()));
    struct Driver {
        seen: mpsc::Sender<i64>,
        operator_done: Arc<AtomicBool>,
        after: Arc<Mutex<Vec<i64>>>,
    }
    impl RunHooks for Driver {
        fn on_step(&mut self, event: &StepEvent) -> rlmesh::Result<Flow> {
            let _ = self.seen.send(event.step);
            if self.operator_done.load(Ordering::SeqCst) {
                let mut after = self.after.lock().unwrap();
                after.push(event.step);
                if after.len() >= 2 {
                    return Ok(Flow::Stop(None));
                }
            }
            Ok(Flow::Continue)
        }
    }
    let (driver_result, operator_result) = std::thread::scope(|scope| {
        let (seen, driver_steps) = mpsc::channel();
        let mut hooks = Driver {
            seen,
            operator_done: operator_done.clone(),
            after: after_hand_back.clone(),
        };
        let (driver_model, driving_at) = (&driver_model, address.as_str());
        let driving = scope.spawn(move || {
            run(
                driver_model,
                driving_at,
                RunOptions {
                    clock: Clock::wall().tick_hz(20.0).replan_every(4).into(),
                    hooks: Some(&mut hooks),
                    ..Default::default()
                },
            )
        });
        driver_steps.recv_timeout(WAIT).expect("the model driving");
        let (seen, _operator_steps) = mpsc::channel();
        let mut stop = StopAfter {
            limit: 3,
            seen,
            gate: None,
        };
        let operated = run(
            &operator_model,
            &address,
            RunOptions {
                clock: Clock::wall().tick_hz(20.0).replan_every(4).into(),
                priority: Some(Priority::Operator),
                hooks: Some(&mut stop),
                ..Default::default()
            },
        );
        operator_done.store(true, Ordering::SeqCst);
        (driving.join().unwrap(), operated)
    });
    let operator_wall = operator_result.unwrap().wall.unwrap();
    assert!(operator_wall.chunks_sent >= 3, "{operator_wall:?}");
    let driver_wall = driver_result.unwrap().wall.unwrap();
    assert!(driver_wall.skipped["parked"] > 0, "{driver_wall:?}");
    assert!(driver_wall.parked > Duration::ZERO, "{driver_wall:?}");
    assert_eq!(after_hand_back.lock().unwrap().len(), 2);
}

#[test]
fn each_clock_refuses_the_other_s_target_in_one_sentence() {
    let world = World::start(VLA_ROBOT);
    let steady = Steady::default();
    let model = model(&steady);
    let refused = run(&model, &world.address(), RunOptions::default())
        .unwrap_err()
        .to_string();
    assert!(
        refused.contains("keeps wall-clock time") && refused.contains("clock=Clock.wall()"),
        "{refused}"
    );
    assert!(!refused.contains("realtime"), "{refused}");
}
