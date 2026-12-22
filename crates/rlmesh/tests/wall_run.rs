#![allow(clippy::unwrap_used)]

//! `Model::run` on the wall clock against a scripted robot in an in-process session.
//!
//! Every wait is on a condition: a hook's step count, a session snapshot, or a robot's edge
//! counters. Nothing asserts on how long anything took.

mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use common::arm::*;
use rlmesh::prelude::*;
use rlmesh::{
    Clock, DType, EnvServer, EnvServerOptions, Flow, Model, Priority, RunHooks, RunMode,
    RunOptions, RunResult, StepEvent, Tensor,
};

/// [`VLA_ROBOT`] with the parts' own defaults: an action is played for 200 ms, and the next one
/// waited for 100 ms.
fn on_defaults() -> World {
    let mut parts: serde_json::Value = serde_json::from_str(VLA_ROBOT).unwrap();
    for part in parts.as_object_mut().unwrap().values_mut() {
        part.as_object_mut().unwrap().remove("max_action_age_ms");
    }
    World::declared(&parts.to_string())
}

#[test]
fn a_run_that_would_stop_a_robot_on_its_defaults_is_refused_before_it_takes_it() {
    let world = on_defaults();
    world.arm();
    let robot = world.publishing(&ALL);
    let slow = |mode: RunMode| RunOptions {
        clock: Clock::wall().tick_hz(10.0).replan_every(4).into(),
        duration: Some(Duration::from_secs(1)),
        mode: Some(mode),
        ..Default::default()
    };
    let model = model(&Eight::default());
    let refused = run(&model, &world.address(), slow(RunMode::Command)).unwrap_err();
    let refused = refused.to_string();
    assert!(
        refused.contains("stops the robot between chunks"),
        "{refused}"
    );
    assert!(robot.dispatched.lock().unwrap().is_empty());
    let shadow = run(&model, &world.address(), slow(RunMode::Shadow)).unwrap();
    let mut said = shadow.advisories.iter().map(|a| a.message.as_str());
    assert!(said.any(|said| refused.contains(said)), "{shadow:?}");
}

#[test]
fn a_catalog_vla_spec_binds_a_robot_s_cameras_pose_and_gripper_and_commands_it() {
    let world = on_defaults();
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
    assert_eq!(wall.skipped.len(), 7, "{wall:?}");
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

/// Runs until a run counted a start skipped for `reason`; the test runner's timeout ends a
/// wait that never does.
fn until_skipped(model: &Model, address: &str, clock: Clock, reason: &str) {
    loop {
        let result = run(
            model,
            address,
            RunOptions {
                clock: Some(clock),
                duration: Some(Duration::from_millis(200)),
                ..Default::default()
            },
        )
        .unwrap();
        let wall = result.wall.unwrap();
        assert_eq!(wall.starts, 0, "{wall:?}");
        if wall.skipped[reason] > 0 {
            return;
        }
    }
}

#[test]
fn a_start_waits_for_an_input_that_never_came() {
    let world = World::start(VLA_ROBOT);
    world.arm();
    let _robot = world.publishing(&["scene/cam", "wrist/cam", "tcp", "task"]);
    let steady = Steady::default();
    let clock = Clock::wall().tick_hz(20.0).replan_every(2).into();
    until_skipped(&model(&steady), &world.address(), clock, "waiting_for");
    assert_eq!(steady.calls.load(Ordering::SeqCst), 0);
}

#[test]
fn a_start_skips_an_input_older_than_max_age_and_never_a_text() {
    let world = World::start(VLA_ROBOT);
    world.arm();
    let robot = world.publishing(&ALL);
    // Younger than the bound the part has of its own, three of its sample periods.
    robot.age(&["gripper"], Duration::from_millis(200));
    let steady = Steady::default();
    let model = model(&steady);
    let clock = Clock::wall().tick_hz(20.0).replan_every(2);
    let bounded: Clock = clock.max_age(Duration::from_millis(100)).into();
    until_skipped(&model, &world.address(), bounded, "stale_input");
    assert_eq!(steady.calls.load(Ordering::SeqCst), 0);
    let once = |clock: Option<Clock>| {
        let options = RunOptions {
            clock,
            ..Default::default()
        };
        let ((), result) = during(&model, &world.address(), options, |run| run.step(1));
        assert!(result.unwrap().wall.unwrap().starts >= 1);
    };
    once(clock.into());

    robot.age(&["task"], Duration::from_secs(60));
    once(Some(bounded));
}

#[test]
fn a_max_age_shorter_than_the_time_between_starts_is_met() {
    let world = World::start(VLA_ROBOT);
    world.arm();
    let _robot = world.publishing(&ALL);
    let clock = Clock::wall()
        .tick_hz(10.0)
        .replan_every(8)
        .max_age(Duration::from_millis(200));
    let options = RunOptions {
        clock: clock.into(),
        ..Default::default()
    };
    let model = model(&Steady::default());
    let ((), result) = during(&model, &world.address(), options, |run| run.step(2));
    assert!(result.unwrap().wall.unwrap().starts >= 2);
}

/// Answers ramps: eight actions, each a step further than the one before.
#[derive(Clone)]
struct Ramp;

impl Policy for Ramp {
    const CORNERS: Corners = Corners::PREDICT.union(Corners::PREDICT_CHUNK);
    const NATIVE_CHUNK: Option<u32> = Some(8);

    fn predict(&mut self, observation: Value) -> rlmesh::Result<Value> {
        self.predict_chunk(observation, 8)
    }

    fn predict_chunk(&mut self, _: Value, _: u32) -> rlmesh::Result<Value> {
        let rows = (1..=8_u8).flat_map(|i| [f32::from(i) / 100.0; 7]);
        let bytes: Vec<u8> = rows.flat_map(f32::to_le_bytes).collect();
        Ok(Value::Tensor(Tensor::new(&bytes, &[8, 7], DType::Float32)?))
    }
}

#[test]
fn a_chunk_s_actions_reach_the_robot_in_the_model_s_order() {
    let world = World::start(VLA_ROBOT);
    world.arm();
    let robot = world.publishing(&ALL);
    let options = RunOptions {
        clock: wall(20.0, 8),
        ..Default::default()
    };
    let (sent, result) = during(&model(&Ramp), &world.address(), options, |_| {
        robot.until("tcp", |v| v[0] > 0.07);
        robot.of("tcp")
    });
    let first: Vec<f32> = sent.iter().map(|v| v[0]).collect();
    assert!(first[0] < 0.07, "{first:?}");
    // A chunk's actions rise, so the value falls only where another chunk takes over.
    let falls = first.windows(2).filter(|pair| pair[1] < pair[0]).count() as u64;
    let chunks = result.unwrap().wall.unwrap().chunks_sent / 2;
    assert!(
        falls < chunks && first.len() as u64 > 2 * falls,
        "{first:?}"
    );
}

#[test]
fn a_chunk_longer_than_a_part_plays_of_it_is_said() {
    let short = VLA_ROBOT.replacen(
        "\"max_action_age_ms\": 5000",
        "\"max_action_age_ms\": 200",
        1,
    );
    let world = World::start(&short);
    world.arm();
    let _robot = world.publishing(&ALL);
    let options = RunOptions {
        clock: Some(Clock::wall().tick_hz(20.0).into()),
        ..Default::default()
    };
    let model = model(&Eight::default());
    let ((), result) = during(&model, &world.address(), options, |run| run.step(1));
    let advisories = result.unwrap().advisories;
    let said: Vec<_> = advisories
        .iter()
        .filter(|a| a.message.contains("a chunk covers 400 ms"))
        .map(|a| a.message.as_str())
        .collect();
    let [tcp] = said[..] else { panic!("{said:?}") };
    assert!(tcp.contains("arm:tcp's edge plays at most 200 ms"), "{tcp}");
}

#[test]
fn a_model_with_a_longer_native_chunk_sends_all_of_it() {
    let world = World::start(VLA_ROBOT);
    world.arm();
    let _robot = world.publishing(&ALL);
    let (seen, _steps) = mpsc::channel();
    let mut hooks = StopAfter {
        limit: 2,
        seen,
        gate: None,
    };
    let result = run(
        &model(&Eight::default()),
        &world.address(),
        RunOptions {
            clock: Clock::wall().tick_hz(20.0).replan_every(4).into(),
            hooks: Some(&mut hooks),
            ..Default::default()
        },
    )
    .unwrap();
    let clock = result.clock.unwrap();
    assert_eq!((clock.replan_every, clock.model_chunk), (4, Some(8)));
    assert!(result.wall.unwrap().chunks_sent >= 2);
    world.until_accepted("tcp");
}

/// A guard that refuses the first action it sees by ending the run, and counts the run's ends.
#[derive(Default)]
struct Guard {
    asked: bool,
    steps: u32,
    ends: Vec<RunResult>,
}

impl RunHooks for Guard {
    fn transform_action(
        &mut self,
        _: i64,
        _: i64,
        action: &Value,
    ) -> rlmesh::Result<Option<Value>> {
        assert!(matches!(action, Value::Tensor(_)), "{action:?}");
        self.asked = true;
        Ok(None)
    }

    fn take_flow(&mut self) -> Flow {
        match std::mem::take(&mut self.asked) {
            true => Flow::Stop(Some("unsafe".into())),
            false => Flow::Continue,
        }
    }

    fn on_step(&mut self, _: &StepEvent) -> rlmesh::Result<Flow> {
        self.steps += 1;
        Ok(Flow::Continue)
    }

    fn on_run_end(&mut self, result: &RunResult) -> rlmesh::Result<()> {
        self.ends.push(result.clone());
        Ok(())
    }
}

#[test]
fn an_action_a_guard_stops_the_run_on_is_never_sent() {
    let world = World::start(VLA_ROBOT);
    world.arm();
    let _robot = world.publishing(&ALL);
    let mut guard = Guard::default();
    let result = run(
        &model(&Steady::default()),
        &world.address(),
        RunOptions {
            clock: Clock::wall().tick_hz(20.0).replan_every(4).into(),
            hooks: Some(&mut guard),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(result.stop_reason.as_deref(), Some("unsafe"));
    let wall = result.wall.unwrap();
    assert_eq!((wall.starts, wall.chunks_sent), (1, 0), "{wall:?}");
    assert_eq!((guard.steps, guard.ends.len()), (0, 1));
    assert_eq!(world.accepted("tcp"), 0);
    assert_eq!(world.accepted("gripper"), 0);
}

#[test]
fn a_spec_the_robot_cannot_serve_is_refused_before_it_binds() {
    let robot = r#"{
        "skin": {"kind": "tactile", "shape": [4], "hz": 50},
        "gripper": {"kind": "gripper", "hz": 100, "command": "position", "safe": "hold"}
    }"#;
    let world = World::start(robot);
    let refused = |input: &str| {
        let spec = format!(
            r#"{{"input": {input}, "output": {{"components": [
                {{"dim": 1, "role": "action/gripper", "polarity": "open",
                  "range": [0, 1]}}]}}}}"#
        );
        let mut guard = Guard::default();
        let error = run(
            &spec_model(&Steady::default(), &spec),
            &world.address(),
            RunOptions {
                clock: Clock::wall().tick_hz(20.0).replan_every(2).into(),
                hooks: Some(&mut guard),
                ..Default::default()
            },
        )
        .unwrap_err()
        .to_string();
        assert_eq!(
            guard.ends.len(),
            1,
            "the run's end is reported once: {error}"
        );
        error
    };
    let missing = refused(
        r#"{"s": {"type": "state", "components": [{"dim": 3, "role": "proprio/eef_pos"}]}}"#,
    );
    for named in ["proprio/eef_pos", "skin (tactile)", "custom input"] {
        assert!(missing.contains(named), "{named}: {missing}");
    }
    let window = refused(
        r#"{"s": {"type": "state", "components": [
            {"dim": 1, "role": "proprio/gripper", "polarity": "open", "range": [0, 1]},
            {"dim": 1, "role": "action/gripper", "source": "action"}]}}"#,
    );
    assert!(window.contains("window of past steps"), "{window}");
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
            limit: 8,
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
        refused.contains("is a robot session") && refused.contains("on the wall clock"),
        "{refused}"
    );
    assert!(!refused.contains("realtime"), "{refused}");

    let server = EnvServer::new(
        common::toy::Toy::new(),
        EnvServerOptions {
            address: Some("127.0.0.1:0/toy".into()),
            ..Default::default()
        },
    )
    .unwrap();
    server.start().unwrap();
    let address = server.address().to_string();
    let (base, _) = address
        .split_once('#')
        .expect("the served address carries its key");
    let keyless = format!("{base}/toy");
    for env in [address.as_str(), keyless.as_str()] {
        let refused = run(
            &model,
            env,
            RunOptions {
                clock: Clock::wall().into(),
                ..Default::default()
            },
        )
        .unwrap_err()
        .to_string();
        assert!(
            refused.contains("serves an env") && refused.contains("on the stepped clock"),
            "{refused}"
        );
    }
    server.shutdown().unwrap();
}

#[test]
fn a_run_leases_and_commands_only_the_parts_its_spec_drives() {
    let world = World::start(UR10E);
    world.arm();
    let _robot = world.publishing(&["arm", "arm/tcp", "gripper"]);
    let address = world.address();
    for (spec, driven, line) in [
        (
            JOINT_SPEC,
            "arm",
            "action/joint_pos commands arm:arm (joints, position)",
        ),
        (
            EEF_SPEC,
            "arm/tcp",
            "action/delta_eef_pos commands arm:arm/tcp (pose, delta)",
        ),
    ] {
        let before = world.accepted(driven);
        let gate = Arc::new(AtomicBool::new(false));
        let (seen, steps) = mpsc::channel();
        let model = spec_model(&Zeros(6), spec);
        let result = std::thread::scope(|scope| {
            let mut hooks = gated(seen, &gate);
            let (model, at) = (&model, address.as_str());
            let running = scope.spawn(move || {
                run(
                    model,
                    at,
                    RunOptions {
                        clock: Clock::wall().tick_hz(20.0).into(),
                        hooks: Some(&mut hooks),
                        ..Default::default()
                    },
                )
            });
            steps.recv_timeout(WAIT).expect("a first step");
            world.until("only the driven part leased", |s| {
                let leased: Vec<String> = World::leased(s).into_iter().map(|(p, _)| p).collect();
                assert!(
                    leased.iter().all(|p| *p == format!("arm:{driven}")),
                    "{leased:?}"
                );
                !leased.is_empty()
            });
            while world.accepted(driven) == before {
                std::thread::yield_now();
            }
            gate.store(true, Ordering::SeqCst);
            running.join().unwrap()
        })
        .unwrap();
        assert_eq!(world.accepted("gripper"), 0);
        let commands: Vec<&str> = result
            .advisories
            .iter()
            .map(|a| a.message.as_str())
            .filter(|m| m.contains(" commands "))
            .collect();
        assert!(commands.contains(&line), "{commands:?}");
        assert!(
            commands
                .iter()
                .all(|m| m.contains(&format!("arm:{driven} "))),
            "{commands:?}"
        );
        world.until("the lease ended", |s| s.leases.is_empty());
    }
}

#[test]
fn two_runs_drive_two_parts_of_one_robot_at_once() {
    let world = World::start(UR10E);
    world.arm();
    let _robot = world.publishing(&["arm", "arm/tcp", "gripper"]);
    let address = world.address();
    let gate = Arc::new(AtomicBool::new(false));
    let models = [
        spec_model(&Zeros(6), JOINT_SPEC),
        spec_model(&Zeros(1), GRIPPER_SPEC),
    ];
    let results = std::thread::scope(|scope| {
        let mut waits = Vec::new();
        let runs: Vec<_> = models
            .iter()
            .map(|model| {
                let (seen, steps) = mpsc::channel();
                waits.push(steps);
                let mut hooks = gated(seen, &gate);
                let at = address.as_str();
                scope.spawn(move || {
                    run(
                        model,
                        at,
                        RunOptions {
                            clock: Clock::wall().tick_hz(20.0).into(),
                            hooks: Some(&mut hooks),
                            ..Default::default()
                        },
                    )
                })
            })
            .collect();
        for steps in &waits {
            steps.recv_timeout(WAIT).expect("a first step");
        }
        world.until("each run holding its own part", |s| {
            let leased = World::leased(s);
            matches!(&leased[..], [(arm, a), (gripper, g)]
                if arm == "arm:arm" && gripper == "arm:gripper" && a != g)
        });
        world.until_accepted("arm");
        world.until_accepted("gripper");
        gate.store(true, Ordering::SeqCst);
        runs.into_iter()
            .map(|r| r.join().unwrap().unwrap())
            .collect::<Vec<_>>()
    });
    for result in results {
        let wall = result.wall.unwrap();
        assert!(wall.chunks_sent > 0, "{wall:?}");
        assert_eq!(wall.skipped["parked"], 0, "{wall:?}");
    }
}

#[test]
fn an_operator_run_cancelled_inside_its_predict_hands_the_robot_back() {
    let world = World::start(VLA_ROBOT);
    world.arm();
    let _robot = world.publishing(&ALL);
    let address = world.address();
    let (inside, entered) = mpsc::channel();
    let (go, waits) = mpsc::channel();
    let hold = Arc::new(AtomicBool::new(false));
    let held = model(&Held {
        steady: Steady::default(),
        hold: hold.clone(),
        inside,
        go: Arc::new(Mutex::new(waits)),
    });
    let driver = model(&Steady::default());
    let gate = Arc::new(AtomicBool::new(false));
    let cancel = rlmesh::ext::CancelToken::new();
    let holder = |s: &rlmesh_session::wire::AuthoritySnapshot| {
        World::leased(s).first().map(|(_, holder)| holder.clone())
    };
    std::thread::scope(|scope| {
        let (seen, steps) = mpsc::channel();
        let mut hooks = gated(seen, &gate);
        let (driver, at) = (&driver, address.as_str());
        let model_run = scope.spawn(move || run(driver, at, driving(&mut hooks)));
        steps.recv_timeout(WAIT).expect("the model driving");
        let mut first = None;
        world.until("the model holding the robot", |s| {
            first = holder(s);
            first.is_some()
        });

        let (seen, operator_steps) = mpsc::channel();
        let (held, token) = (&held, cancel.clone());
        let operating = scope.spawn(move || {
            let mut hooks = StopAfter {
                limit: i64::MAX,
                seen,
                gate: None,
            };
            run(
                held,
                at,
                RunOptions {
                    priority: Some(Priority::Operator),
                    cancel: Some(token),
                    ..driving(&mut hooks)
                },
            )
        });
        operator_steps
            .recv_timeout(WAIT)
            .expect("the operator driving");
        world.until("the operator holding the robot", |s| holder(s) != first);
        hold.store(true, Ordering::SeqCst);
        entered.recv_timeout(WAIT).expect("the operator's predict");
        cancel.cancel();
        go.send(()).unwrap();
        let ended = operating.join().unwrap();
        assert!(matches!(ended, Err(rlmesh::Error::Cancelled)), "{ended:?}");
        world.until("the model holding the robot again", |s| holder(s) == first);
        gate.store(true, Ordering::SeqCst);
        model_run.join().unwrap().unwrap();
    });
}

/// Serves `Steady` from a server whose describe envelope is `envelope`, and runs it on the robot.
fn run_served(world: &World, envelope: &str) -> rlmesh::Result<RunResult> {
    use rlmesh::binding::model::model_handler;
    use rlmesh::lockstep::{ModelBinding, ModelService};

    let steady = model(&Steady::default());
    let cancel = tokio_util::sync::CancellationToken::new();
    let (address, serving) = world.rt.block_on(async {
        let binding = ModelBinding::bind(":0/vla").await.unwrap();
        let address = binding.address();
        let service = Arc::new(ModelService::new(model_handler(&steady), envelope.into()));
        let serving = tokio::spawn(binding.serve(service, WAIT, cancel.clone()));
        (address, serving)
    });
    let remote = rlmesh::RemoteModel::new(rlmesh::RemoteModelOptions {
        address: Some(address),
        ..Default::default()
    })
    .unwrap();
    let (seen, _steps) = mpsc::channel();
    let mut hooks = StopAfter {
        limit: 2,
        seen,
        gate: None,
    };
    let result = rlmesh::run(&remote, world.address().as_str(), driving(&mut hooks));
    cancel.cancel();
    world.rt.block_on(serving).unwrap().unwrap();
    result
}

#[test]
fn a_served_model_that_does_not_say_what_it_drives_is_refused_before_any_lease() {
    let world = World::start(VLA_ROBOT);
    world.arm();
    let _robot = world.publishing(&ALL);
    for silent in ["", r#"{"kind": "model", "model_spec": null}"#] {
        let refused = run_served(&world, silent).unwrap_err().to_string();
        assert!(
            refused.contains("does not say which parts of a robot it drives"),
            "{refused}"
        );
    }
    assert_eq!(world.accepted("tcp") + world.accepted("gripper"), 0);

    let spec = format!(r#"{{"kind": "model", "model_spec": {VLA_SPEC}}}"#);
    for stated in [spec.as_str(), r#"{"kind": "model", "spec_less": true}"#] {
        let wall = run_served(&world, stated).unwrap().wall.unwrap();
        assert_eq!(wall.starts, 2, "{stated}: {wall:?}");
    }
}

/// [`Steady`] until told to break, then a failing predict.
#[derive(Clone)]
struct Breaks(Steady, Arc<AtomicBool>);

impl Policy for Breaks {
    const CORNERS: Corners = Corners::PREDICT.union(Corners::PREDICT_CHUNK);

    fn predict(&mut self, observation: Value) -> rlmesh::Result<Value> {
        self.predict_chunk(observation, 1)
    }

    fn predict_chunk(&mut self, observation: Value, horizon: u32) -> rlmesh::Result<Value> {
        if self.1.load(Ordering::SeqCst) {
            return Err(rlmesh::Error::model("the operator's device went away"));
        }
        self.0.predict_chunk(observation, horizon)
    }
}

#[test]
fn a_run_that_resumes_on_its_own_takes_the_robot_back_from_an_operator_that_failed() {
    let world = World::start(VLA_ROBOT);
    world.arm();
    let _robot = world.publishing(&ALL);
    let address = world.address();
    let broken = Arc::new(AtomicBool::new(false));
    let operator = model(&Breaks(Steady::default(), broken.clone()));
    let driver = model(&Steady::default());
    let gate = Arc::new(AtomicBool::new(false));
    let holder = |s: &rlmesh_session::wire::AuthoritySnapshot| {
        World::leased(s).first().map(|(_, holder)| holder.clone())
    };
    std::thread::scope(|scope| {
        let (seen, steps) = mpsc::channel();
        let mut hooks = gated(seen, &gate);
        let (driver, operator, at) = (&driver, &operator, address.as_str());
        let model_run = scope.spawn(move || {
            run(
                driver,
                at,
                RunOptions {
                    resume: Some(rlmesh::Resume::Auto),
                    ..driving(&mut hooks)
                },
            )
        });
        steps.recv_timeout(WAIT).expect("the model driving");
        let mut first = None;
        world.until("the model holding the robot", |s| {
            first = holder(s);
            first.is_some()
        });
        let operator_run = scope.spawn(move || {
            run(
                operator,
                at,
                RunOptions {
                    clock: Clock::wall().tick_hz(20.0).replan_every(4).into(),
                    priority: Some(Priority::Operator),
                    ..Default::default()
                },
            )
        });
        world.until("the operator holding the robot", |s| {
            holder(s).is_some_and(|h| Some(h) != first)
        });
        broken.store(true, Ordering::SeqCst);
        let failed = operator_run.join().unwrap().unwrap_err().to_string();
        assert!(failed.contains("device went away"), "{failed}");
        world.until("the model holding the robot again", |s| holder(s) == first);
        gate.store(true, Ordering::SeqCst);
        model_run.join().unwrap().unwrap();
    });
}
