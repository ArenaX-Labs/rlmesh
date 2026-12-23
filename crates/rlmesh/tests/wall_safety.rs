#![allow(clippy::unwrap_used)]

//! What keeps a robot from moving when it should not: one test for each rule of the table in
//! `src/run/wall.rs`, by its name. Every wait is on a condition.

mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use common::arm::*;
use rlmesh::prelude::*;
use rlmesh::{Clock, DType, Flow, Priority, RunHooks, RunMode, RunOptions, StepEvent, Tensor};

fn at(clock: Option<Clock>) -> RunOptions<'static> {
    RunOptions {
        clock,
        ..Default::default()
    }
}

fn operating() -> RunOptions<'static> {
    RunOptions {
        priority: Some(Priority::Operator),
        ..at(wall(20.0, 1))
    }
}

const JOINT_GRIP_SPEC: &str = r#"{
  "input": {"q": {"type": "state", "components": [{"dim": 6, "role": "proprio/joint_pos", "unit": 1, "labels": ["shoulder_pan_joint",
    "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]}]}},
  "output": {"components": [
    {"dim": 6, "role": "action/joint_pos", "unit": 1, "labels": ["shoulder_pan_joint",
    "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]},
    {"dim": 1, "role": "action/gripper", "polarity": "open", "range": [0, 1]}]}
}"#;

/// Refused, before the robot was held or moved.
fn refused(world: &World, robot: &Publishing, spec: &str, action: Vec<f32>) -> String {
    let model = spec_model(&Always(action), spec);
    let options = RunOptions {
        duration: Some(Duration::from_secs(5)),
        ..at(wall(20.0, 1))
    };
    let refused = run(&model, &world.address(), options).unwrap_err();
    world.until("nobody holding the robot", |s| s.leases.is_empty());
    assert!(robot.dispatched.lock().unwrap().is_empty());
    refused.to_string()
}

#[test]
fn shadow_moves_nothing_on_an_armed_free_robot_nor_once_the_run_beside_it_ends() {
    let world = World::start(VLA_ROBOT);
    world.arm();
    let robot = world.publishing(&ALL);
    let shadowing = || RunOptions {
        mode: Some(RunMode::Shadow),
        ..at(wall(20.0, 1))
    };
    let address = world.address();
    let shadow = spec_model(&Always(vec![0.3; 7]), VLA_SPEC);
    let ((), result) = during(&shadow, &address, shadowing(), |run| run.step(3));
    let alone = result.unwrap().wall.unwrap();
    assert!(alone.shadow_predictions >= 3, "{alone:?}");
    assert_eq!(alone.chunks_sent, 0, "{alone:?}");
    world.until("nobody holding the robot", |s| s.leases.is_empty());

    let live = spec_model(&Always(vec![0.1; 7]), VLA_SPEC);
    let ((), result) = during(&shadow, &address, shadowing(), |shadow| {
        let ((), live) = during(&live, &address, at(wall(20.0, 1)), |_| {
            robot.until("tcp", |v| v[0] == 0.1);
            shadow.step(1);
        });
        live.unwrap();
        world.until("the live run gone", |s| s.leases.is_empty());
        shadow.step(4);
        world.until("nobody holding the robot", |s| s.leases.is_empty());
    });
    assert_eq!(result.unwrap().wall.unwrap().chunks_sent, 0);
    assert!(robot.of("tcp").iter().all(|v| v[0] == 0.1));
}

#[test]
fn units_say_what_a_command_means_whatever_limits_the_robot_declares() {
    let spec = r#"{"input": {}, "allow": ["convert_units"], "output": {"components": [
        {"dim": 2, "role": "action/joint_pos", "labels": ["a", "b"], "range": [-1, 1],
         "unit": 0.5}]}}"#;
    let model = spec_model(&Always(vec![0.0, 1.0]), spec);
    for limits in [
        "",
        r#", "limits": {"pos": [-170, 170]}"#,
        r#", "limits": {"pos": [0, 90]}"#,
    ] {
        let world = World::start(&format!(
            r#"{{"arm": {{"kind": "joints", "names": ["a", "b"], "fields": ["pos"], "hz": 100,
                "units": {{"pos": "deg"}}, "command": "position", "safe": "stop",
                "max_action_age_ms": 1000{limits}}}}}"#
        ));
        world.arm();
        let robot = world.publishing(&["arm"]);
        let (moved, result) = during(&model, &world.address(), at(wall(20.0, 1)), |_| {
            robot.until("arm", |_| true)
        });
        let half_a_radian = 0.5_f32.to_degrees();
        assert!(
            moved[0].abs() < 1e-3 && (moved[1] - half_a_radian).abs() < 1e-3,
            "{limits}: {moved:?}"
        );
        let said = result.unwrap().advisories;
        let bare = said
            .iter()
            .any(|a| a.message.contains("declares no limits for pos"));
        assert_eq!(bare, limits.is_empty(), "{said:?}");
        assert!(
            said.iter()
                .any(|a| a.message.contains("the first one at once")),
            "{said:?}"
        );
    }
}

#[test]
fn units_of_joints_are_stated_or_the_run_is_refused_and_convert_when_allowed() {
    let world = World::start(
        r#"{"arm": {"kind": "joints", "names": ["a", "b"], "fields": ["pos"], "hz": 100,
            "command": "position", "safe": "stop", "max_action_age_ms": 1000}}"#,
    );
    world.arm();
    let robot = world.publishing(&["arm"]);
    let spec = |unit: &str, allow: &str| {
        format!(
            r#"{{"input": {{}}, "allow": [{allow}], "output": {{"components": [
                {{"dim": 2, "role": "action/joint_pos", "labels": ["a", "b"]{unit}}}]}}}}"#
        )
    };
    let degrees = vec![45.0, 0.0];
    let silent = refused(&world, &robot, &spec("", ""), degrees.clone());
    assert!(
        silent.contains("does not state unit (1.0 on the robot, radians)"),
        "{silent}"
    );
    let unit = r#", "unit": 0.017453292519943295"#;
    let said = refused(&world, &robot, &spec(unit, ""), degrees.clone());
    assert!(
        said.contains(r#"add "convert_units" to the spec's allow"#),
        "{said}"
    );
    let model = spec_model(&Always(degrees), &spec(unit, r#""convert_units""#));
    let (moved, _) = during(&model, &world.address(), at(wall(20.0, 1)), |_| {
        robot.until("arm", |_| true)
    });
    assert!(
        (moved[0] - std::f32::consts::FRAC_PI_4).abs() < 1e-5,
        "{moved:?}"
    );
}

/// Answers its count as the pose's step, a hundred actions long, and waits inside a predict when told.
#[derive(Clone)]
struct Counted {
    count: Arc<Mutex<f32>>,
    hold: Arc<AtomicBool>,
    inside: mpsc::Sender<f32>,
    go: Arc<Mutex<mpsc::Receiver<()>>>,
}

impl Policy for Counted {
    const CORNERS: Corners = Corners::PREDICT.union(Corners::PREDICT_CHUNK);
    const NATIVE_CHUNK: Option<u32> = Some(100);

    fn predict(&mut self, observation: Value) -> rlmesh::Result<Value> {
        self.predict_chunk(observation, 100)
    }

    fn predict_chunk(&mut self, _: Value, _: u32) -> rlmesh::Result<Value> {
        let count = {
            let mut count = self.count.lock().unwrap();
            *count += 1.0;
            *count
        };
        if self.hold.swap(false, Ordering::SeqCst) {
            self.inside.send(count).unwrap();
            self.go.lock().unwrap().recv_timeout(WAIT).unwrap();
        }
        let row = [count / 1000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5];
        let bytes: Vec<u8> = (0..100)
            .flat_map(|_| row)
            .flat_map(f32::to_le_bytes)
            .collect();
        Ok(Value::Tensor(Tensor::new(
            &bytes,
            &[100, 7],
            DType::Float32,
        )?))
    }
}

/// Runs a model held inside a predict while `interrupt` stops the robot and gives it back, and
/// asserts that what it answered then never reached the robot.
fn a_chunk_from_before(interrupt: impl FnOnce(&World, &str)) {
    let world = World::start(VLA_ROBOT);
    world.arm();
    let robot = world.publishing(&ALL);
    let (inside, entered) = mpsc::channel();
    let (go, waits) = mpsc::channel();
    let counted = Counted {
        count: Arc::default(),
        hold: Arc::default(),
        inside,
        go: Arc::new(Mutex::new(waits)),
    };
    let model = spec_model(&counted, VLA_SPEC);
    let address = world.address();
    let ((), result) = during(&model, &address, at(wall(20.0, 4)), |_| {
        robot.until("tcp", |v| v[0] > 0.0);
        let mut me = None;
        world.until("the model holding the robot", |s| {
            me = holder(s, "tcp");
            me.is_some()
        });
        counted.hold.store(true, Ordering::SeqCst);
        let held = entered.recv_timeout(WAIT).unwrap();
        interrupt(&world, &address);
        world.until("the model holding the robot again", |s| {
            holder(s, "tcp") == me && holder(s, "gripper") == me
        });
        robot.tick(20);
        // The next predict is held too, so nothing but the first one's answer can be playing.
        counted.hold.store(true, Ordering::SeqCst);
        go.send(()).unwrap();
        entered.recv_timeout(WAIT).unwrap();
        robot.tick(20);
        let from_before = (held / 1000.0 - 1e-6)..(held / 1000.0 + 1e-6);
        let sent = robot.of("tcp");
        assert!(
            !sent.iter().any(|v| from_before.contains(&v[0])),
            "{sent:?}"
        );
        go.send(()).unwrap();
        robot.until("tcp", |v| v[0] > (held + 0.5) / 1000.0);
    });
    let wall = result.unwrap().wall.unwrap();
    assert_eq!(wall.dropped["lease_changed"], 1, "{wall:?}");
}

#[test]
fn lease_a_chunk_begun_before_a_disarm_is_dropped_after_the_re_arm() {
    a_chunk_from_before(|world, _| {
        world.disarm();
        world.until("the lease ended", |s| s.leases.is_empty());
        world.arm();
    });
}

#[test]
fn lease_a_chunk_begun_before_an_e_stop_is_dropped_after_the_re_arm() {
    a_chunk_from_before(|world, _| {
        let robot = world.robot.participant();
        world.rt.block_on(robot.estop("test")).unwrap();
        world.until("the lease ended", |s| s.leases.is_empty());
        world.robot.clear_estop();
        // The session clears once the robot's own loop has.
        while world.rt.block_on(robot.clear()).is_err() {}
        world.disarm();
        world.arm();
    });
}

#[test]
fn lease_a_chunk_begun_before_an_operator_drove_is_dropped_after_the_hand_back() {
    a_chunk_from_before(|_, address| {
        let operator = spec_model(&Always(vec![-0.5; 7]), VLA_SPEC);
        let ((), result) = during(&operator, address, operating(), |run| run.step(2));
        result.unwrap();
    });
}

/// [`VLA_SPEC`] with its gripper output and its delta as `gripper` and `delta` say.
fn vla(gripper: &str, delta: &str, allow: &str) -> String {
    let spec = VLA_SPEC
        .replace(
            r#"{"dim": 1, "role": "action/gripper", "polarity": "open", "range": [0, 1]}"#,
            &format!(r#"{{"dim": 1, "role": "action/gripper", {gripper}}}"#),
        )
        .replace(
            r#""role": "action/delta_eef_pos", "unit": 1.0"#,
            &format!(r#""role": "action/delta_eef_pos", {delta}"#),
        );
    let spec = spec.trim_end().strip_suffix('}').unwrap().to_string();
    let spec = format!(r#"{spec}, "allow": {allow}}}"#);
    assert_ne!(spec, VLA_SPEC);
    spec
}

#[test]
fn meaning_that_one_side_leaves_open_is_refused_and_what_both_state_is_converted() {
    let world = World::start(VLA_ROBOT);
    world.arm();
    let robot = world.publishing(&ALL);
    let close = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let (closes, five_cm) = (
        r#""polarity": "close", "range": [0, 1]"#,
        r#""unit": 0.05, "range": [-1, 1]"#,
    );
    let open = refused(
        &world,
        &robot,
        &vla(r#""binary": true"#, r#""invert": false"#, "[]"),
        close.clone(),
    );
    for named in [
        "action/gripper on arm:gripper: the spec does not state polarity",
        "action/delta_eef_pos on arm:tcp: the spec does not state unit",
        r#"Actuator("action/gripper", dim=1, range=(0.0, 1.0), binary=True, polarity="open")"#,
        "Check each one against how the model was trained",
    ] {
        assert!(open.contains(named), "{named}: {open}");
    }
    let turned = refused(&world, &robot, &vla(closes, five_cm, "[]"), close.clone());
    assert!(
        turned.contains("flip_gripper") || turned.contains("convert_units"),
        "{turned}"
    );

    let allowed = vla(closes, five_cm, r#"["flip_gripper", "convert_units"]"#);
    let model = spec_model(&Always(close), &allowed);
    let (moved, _) = during(&model, &world.address(), at(wall(20.0, 1)), |_| {
        let gripper = robot.until("gripper", |_| true);
        (robot.until("tcp", |_| true)[0], gripper[0])
    });
    assert!((moved.0 - 0.05).abs() < 1e-6, "one unit is 5 cm: {moved:?}");
    assert!(moved.1.abs() < 1e-6, "closed: {moved:?}");
}

#[test]
fn split_of_a_binary_gripper_is_the_middle_of_the_range_its_spec_states() {
    let world = World::start(VLA_ROBOT);
    world.arm();
    let address = world.address();
    let grips = |more: &str| {
        let more = format!(r#""polarity": "open", "binary": true{more}"#);
        vla(&more, r#""unit": 1.0"#, "[]")
    };
    let answer = |value: f32| vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, value];
    let robot = world.publishing(&ALL);
    let silent = refused(&world, &robot, &grips(""), answer(0.3));
    assert!(
        silent.contains("splits at the middle of its own range"),
        "{silent}"
    );
    drop(robot);
    for (value, level) in [(0.3, 1.0), (-0.3, 0.0), (0.0, 1.0)] {
        let robot = world.publishing(&ALL);
        let model = spec_model(&Always(answer(value)), &grips(r#", "range": [-1, 1]"#));
        let (moved, _) = during(&model, &address, at(wall(20.0, 1)), |_| {
            robot.until("gripper", |_| true)
        });
        assert_eq!(moved[0], level, "the model said {value}");
    }
    let robot = world.publishing(&ALL);
    let twice = grips(r#", "range": [-1, 1], "threshold": 0"#);
    let always_open = refused(&world, &robot, &twice, answer(-0.3));
    assert!(
        always_open.contains("binary=True, polarity=\"open\", threshold=0.0)"),
        "{always_open}"
    );
}

#[test]
fn frame_that_differs_or_has_no_word_is_refused_by_both_names() {
    let refused_in = |frame: &str, spec: &str| {
        let world = World::start(&VLA_ROBOT.replace("robot_base", frame));
        world.arm();
        let robot = world.publishing(&ALL);
        refused(&world, &robot, spec, vec![0.0; 7])
    };
    let other = refused_in("tool", VLA_SPEC);
    assert!(
        other.contains(r#"the spec's frame is "robot_base" and the robot's is "tool""#),
        "{other}"
    );
    let silent = VLA_SPEC.replace(r#", "frame": "robot_base""#, "");
    for spec in [VLA_SPEC, silent.as_str()] {
        let wordless = refused_in("base", spec);
        for named in [
            r#""base", which a spec has no word for"#,
            "x forward, y left and z up",
            "Changing only the part's frame name converts nothing",
            "x and y are reversed",
        ] {
            assert!(wordless.contains(named), "{named}: {wordless}");
        }
    }
}

#[test]
fn changed_parts_of_a_robot_that_came_back_end_the_run_before_it_moves() {
    let declared = |names: &str| {
        format!(
            r#"{{"arm": {{"kind": "joints", "names": {names}, "fields": ["pos"], "hz": 100,
                "command": "position", "safe": "stop", "max_action_age_ms": 1000}}}}"#
        )
    };
    let mut world = World::start(&declared(r#"["base", "wrist"]"#));
    world.arm();
    let robot = world.publishing(&["arm"]);
    let labels = r#""labels": ["base", "wrist"]"#;
    let spec = format!(
        r#"{{"input": {{"q": {{"type": "state", "components": [
            {{"role": "proprio/joint_pos", "unit": 1, {labels}}}]}}}},
          "output": {{"components": [{{"dim": 2, "role": "action/joint_pos", "unit": 1, {labels}}}]}}}}"#
    );
    let model = spec_model(&Always(vec![1.0, 0.0]), &spec);
    let address = world.address();
    let (ended, result) = during(&model, &address, at(wall(20.0, 1)), |run| {
        robot.until("arm", |v| v == [1.0, 0.0]);
        drop(robot);
        world.restart_robot(&declared(r#"["wrist", "base"]"#));
        let again = world.publishing(&["arm"]);
        let arm = rlmesh_session::wire::ParticipantId::new("arm").unwrap();
        let _ = world.rt.block_on(world.robot.participant().rearm(&arm));
        world.arm();
        while run.steps.recv_timeout(WAIT).is_ok() {}
        again.of("arm")
    });
    assert!(
        ended.is_empty(),
        "the robot that came back moved: {ended:?}"
    );
    let error = result.unwrap_err().to_string();
    for named in [r#"["base", "wrist"]"#, r#"["wrist", "base"]"#, "arm:arm"] {
        assert!(error.contains(named), "{named}: {error}");
    }
}

#[test]
fn rate_of_a_model_s_actions_is_the_clock_s_or_the_spec_s_and_never_the_robot_s() {
    let world = World::start(VLA_ROBOT);
    world.arm();
    let robot = world.publishing(&ALL);
    let address = world.address();
    let zeros = Always(vec![0.0; 7]);
    for model in [spec_model(&zeros, VLA_SPEC), model(&Eight::default())] {
        let refused = run(&model, &address, at(Clock::wall().into())).unwrap_err();
        let refused = refused.to_string();
        for named in [
            "the clock's tick_hz",
            "tick_hz in the spec's timing",
            "tcp at 100 Hz",
        ] {
            assert!(refused.contains(named), "{named}: {refused}");
        }
    }
    assert!(robot.of("tcp").is_empty());

    let timed = VLA_SPEC.trim_end().strip_suffix('}').unwrap();
    let timed = format!(r#"{timed}, "timing": {{"tick_hz": 10}}}}"#);
    let model = spec_model(&zeros, &timed);
    let ((), result) = during(&model, &address, at(Clock::wall().into()), |run| {
        run.step(1)
    });
    assert_eq!(result.unwrap().clock.unwrap().tick_hz, Some(10.0));

    let faster = run(&model, &address, at(wall(50.0, 1)))
        .unwrap_err()
        .to_string();
    assert!(
        faster.contains("tick_hz is 50") && faster.contains("5 times as fast"),
        "{faster}"
    );
    let allowed = timed.replacen('{', r#"{"allow": ["change_rate"], "#, 1);
    let model = spec_model(&zeros, &allowed);
    let ((), result) = during(&model, &address, at(wall(5.0, 1)), |run| run.step(1));
    let result = result.unwrap();
    assert_eq!(result.clock.unwrap().tick_hz, Some(5.0));
    let slower = |a: &rlmesh::adapters::Advisory| a.message.contains("0.5 times as fast");
    assert!(
        result.advisories.iter().any(slower),
        "{:?}",
        result.advisories
    );
}

#[test]
fn held_parts_refuse_a_run_by_their_holder_s_name_and_it_never_drives_after() {
    let world = World::start(VLA_ROBOT);
    world.arm();
    let robot = world.publishing(&ALL);
    let address = world.address();
    let first = spec_model(&Always(vec![0.1; 7]), VLA_SPEC);
    let second = spec_model(&Always(vec![0.3; 7]), VLA_SPEC);
    let ((), result) = during(&first, &address, operating(), |_| {
        robot.until("tcp", |v| v[0] == 0.1);
        let mut me = None;
        world.until("the first holding the robot", |s| {
            me = holder(s, "tcp");
            me.is_some()
        });
        for options in [operating(), at(wall(20.0, 1))] {
            // Without an end, a run the first no longer keeps out would go on for good.
            let ends = RunOptions {
                duration: Some(WAIT),
                ..options
            };
            let refused = run(&second, &address, ends).unwrap_err().to_string();
            let named = format!("is held by {} (operator)", me.as_ref().unwrap());
            assert!(refused.contains(&named), "{refused}");
        }
    });
    result.unwrap();
    world.until("the robot free", |s| s.leases.is_empty());
    assert!(robot.of("tcp").iter().all(|v| v[0] == 0.1));
}

#[test]
fn held_by_an_equal_after_a_person_let_go_ends_the_run_and_it_never_drives_again() {
    let world = World::start(UR10E);
    world.arm();
    let robot = world.publishing(&["arm", "arm/tcp", "gripper"]);
    let address = world.address();
    let both = spec_model(&Always(vec![0.1; 7]), JOINT_GRIP_SPEC);
    let person = spec_model(&Always(vec![0.2; 6]), JOINT_SPEC);
    let other = spec_model(&Always(vec![0.9]), GRIPPER_SPEC);
    let ((), ended) = during(&both, &address, at(wall(20.0, 1)), |run| {
        robot.until("arm", |v| v[0] == 0.1);
        let ((), operated) = during(&person, &address, operating(), |_| {
            robot.until("arm", |v| v[0] == 0.2);
            let ((), second) = during(&other, &address, at(wall(20.0, 1)), |_| {
                robot.until("gripper", |v| v[0] == 0.9);
                while run.steps.recv_timeout(WAIT).is_ok() {}
            });
            second.unwrap();
            robot.dispatched.lock().unwrap().clear();
        });
        operated.unwrap();
        world.until("the robot free", |s| s.leases.is_empty());
    });
    let why = ended.unwrap_err().to_string();
    assert!(why.contains("gripper is held by"), "{why}");
    assert!(why.contains("waits behind nobody"), "{why}");
    assert!(robot.of("arm").iter().all(|v| v[0] == 0.2));
}

/// A model drives `model`'s parts while an operator drives and gives back `operator`'s;
/// `meanwhile` sees who holds what then.
fn taken_over(
    model: (&str, usize),
    operator: (&str, usize),
    meanwhile: impl Fn(Option<String>, Option<String>, &str),
) -> rlmesh::WallRun {
    let world = World::start(UR10E);
    world.arm();
    let _robot = world.publishing(&["arm", "arm/tcp", "gripper"]);
    let address = world.address();
    let of = |(spec, width): (&str, usize)| spec_model(&Zeros(width), spec);
    let (model, operator) = (of(model), of(operator));
    let ((), result) = during(&model, &address, at(wall(20.0, 1)), |run| {
        run.step(1);
        let mut before = (None, None);
        world.until("the model holding its parts", |s| {
            before = (holder(s, "arm"), holder(s, "gripper"));
            before.0.is_some()
        });
        let me = before.0.clone().unwrap();
        let ((), operated) = during(&operator, &address, operating(), |operator| {
            operator.step(1);
            let mut now = (None, None);
            world.until("the model holding nothing", |s| {
                now = (holder(s, "arm"), holder(s, "gripper"));
                now.0.is_some() && now.0.as_ref() != Some(&me) && now.1.as_ref() != Some(&me)
            });
            meanwhile(now.0, now.1, &me);
            while run.steps.try_recv().is_ok() {}
            operator.step(3);
            // One predict may have been under way as the parts were taken.
            let predicted = run.steps.try_iter().count();
            assert!(predicted <= 1, "the model predicted meanwhile: {predicted}");
        });
        operated.unwrap();
        world.until("each part back where it was", |s| {
            (holder(s, "arm"), holder(s, "gripper")) == before
        });
        run.step(1);
    });
    result.unwrap().wall.unwrap()
}

#[test]
fn hand_back_returns_what_was_taken_and_frees_what_was_not() {
    let wall = taken_over((JOINT_SPEC, 6), (JOINT_GRIP_SPEC, 7), |arm, gripper, me| {
        assert_eq!(arm, gripper, "the operator holds both");
        assert_ne!(arm.as_deref(), Some(me));
    });
    assert!(wall.parked > Duration::ZERO, "{wall:?}");
}

#[test]
fn all_or_none_of_its_parts_are_a_run_s_while_a_person_holds_one() {
    let wall = taken_over((JOINT_GRIP_SPEC, 7), (JOINT_SPEC, 6), |_, gripper, _| {
        assert_eq!(gripper, None, "the gripper is given back, not kept");
    });
    assert!(wall.parked > Duration::ZERO, "{wall:?}");
}

/// Puts a value that is not finite in the first action it sees.
struct Breaks {
    seen: mpsc::Sender<i64>,
    broken: bool,
}

impl RunHooks for Breaks {
    fn transform_action(&mut self, _: i64, _: i64, _: &Value) -> rlmesh::Result<Option<Value>> {
        if std::mem::replace(&mut self.broken, true) {
            return Ok(None);
        }
        let mut row = [0.0_f32; 7];
        row[6] = f32::NAN;
        let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
        Ok(Some(Value::Tensor(Tensor::new(
            &bytes,
            &[7],
            DType::Float32,
        )?)))
    }

    fn on_step(&mut self, event: &StepEvent) -> rlmesh::Result<Flow> {
        let _ = self.seen.send(event.step);
        Ok(match event.step {
            0 => Flow::Continue,
            _ => Flow::Stop(None),
        })
    }
}

#[test]
fn finite_or_dropped_for_every_part_and_the_run_goes_on() {
    let world = World::start(VLA_ROBOT);
    world.arm();
    let robot = world.publishing(&ALL);
    let address = world.address();
    let binary = vla(
        r#""polarity": "open", "binary": true, "range": [0, 1]"#,
        r#""unit": 1.0"#,
        "[]",
    );
    for (spec, at, bad) in [
        (VLA_SPEC, 0, f32::INFINITY),
        (binary.as_str(), 6, f32::NAN),
        (binary.as_str(), 0, f32::NEG_INFINITY),
    ] {
        let mut action = vec![0.0; 7];
        action[at] = bad;
        let model = spec_model(&Always(action), spec);
        let options = self::at(wall(20.0, 1));
        let ((), result) = during(&model, &address, options, |run| run.step(3));
        let wall = result.unwrap().wall.unwrap();
        assert!(wall.dropped["not_finite"] >= 3, "{wall:?}");
        assert_eq!(wall.chunks_sent, 0, "{wall:?}");
    }
    assert!(robot.dispatched.lock().unwrap().is_empty());

    let (seen, _steps) = mpsc::channel();
    let mut breaks = Breaks {
        seen,
        broken: false,
    };
    let options = RunOptions {
        hooks: Some(&mut breaks),
        ..self::at(wall(20.0, 1))
    };
    let model = spec_model(&Always(vec![0.0; 7]), VLA_SPEC);
    let wall = run(&model, &address, options).unwrap().wall.unwrap();
    assert_eq!(wall.dropped["not_finite"], 1, "{wall:?}");
    assert_eq!(wall.chunks_sent, 2, "one start, two parts: {wall:?}");
}

#[test]
fn class_of_a_run_is_never_safety() {
    let world = World::start(VLA_ROBOT);
    let options = RunOptions {
        priority: Some(Priority::Safety),
        ..at(wall(20.0, 1))
    };
    let refused = run(&model(&Steady::default()), &world.address(), options).unwrap_err();
    let refused = refused.to_string();
    assert!(
        refused.contains("belongs to monitors and stops"),
        "{refused}"
    );
}

#[test]
fn finite_once_converted_to_the_robot_s_units_or_dropped_for_every_part() {
    let world = World::start(
        r#"{"arm": {"kind": "joints", "names": ["a"], "fields": ["pos"], "hz": 100,
                "units": {"pos": "deg"}, "command": "position", "safe": "stop"},
            "gripper": {"kind": "gripper", "hz": 100, "command": "position", "safe": "hold"}}"#,
    );
    world.arm();
    let robot = world.publishing(&["arm", "gripper"]);
    let spec = r#"{"input": {}, "output": {"components": [
        {"dim": 1, "role": "action/joint_pos", "labels": ["a"], "unit": 1},
        {"dim": 1, "role": "action/gripper", "polarity": "open", "range": [0, 1]}]}}"#;
    let model = spec_model(&Always(vec![1e37, 0.5]), spec);
    let options = at(wall(20.0, 1));
    let ((), result) = during(&model, &world.address(), options, |run| run.step(3));
    let wall = result.unwrap().wall.unwrap();
    assert!(wall.dropped["not_finite"] >= 3, "{wall:?}");
    assert_eq!(wall.chunks_sent, 0, "{wall:?}");
    assert!(robot.dispatched.lock().unwrap().is_empty());
}

/// Raises the gripper reading, and notes what an observation holds.
#[derive(Default)]
struct Raises {
    keys: Vec<String>,
    after: Option<Value>,
    refuses: bool,
    asked: bool,
}

impl RunHooks for Raises {
    fn transform_observation(
        &mut self,
        _: i64,
        _: i64,
        observation: &Value,
    ) -> rlmesh::Result<Option<Value>> {
        let Value::Dict(parts) = observation else {
            panic!("{observation:?}");
        };
        let mut parts = parts.clone();
        self.keys = parts.iter().map(|(key, _)| key.to_string()).collect();
        self.asked = self.refuses;
        let raised = Tensor::new(&9.0_f32.to_le_bytes(), &[1], DType::Float32)?;
        parts.insert("gripper", Value::Tensor(raised));
        Ok(Some(Value::Dict(parts)))
    }

    fn take_flow(&mut self) -> Flow {
        match std::mem::take(&mut self.asked) {
            true => Flow::Stop(Some("unsafe".into())),
            false => Flow::Continue,
        }
    }

    fn on_step(&mut self, event: &StepEvent) -> rlmesh::Result<Flow> {
        self.after = Some(event.observation.clone());
        Ok(Flow::Stop(None))
    }
}

fn watched(hooks: &mut Raises) -> RunOptions<'_> {
    RunOptions {
        clock: Clock::wall().tick_hz(20.0).into(),
        hooks: Some(hooks),
        ..Default::default()
    }
}

#[test]
fn seen_by_a_hook_is_only_what_the_model_reads_and_a_hook_can_change_or_refuse_it() {
    let world = World::start(VLA_ROBOT);
    world.arm();
    let _robot = world.publishing(&ALL);
    let model = spec_model(&Zeros(1), GRIPPER_SPEC);
    let mut raises = Raises::default();
    run(&model, &world.address(), watched(&mut raises)).unwrap();
    assert_eq!(raises.keys, ["gripper"]);
    let Some(Value::Dict(after)) = &raises.after else {
        panic!("{:?}", raises.after);
    };
    let nine = Tensor::new(&9.0_f32.to_le_bytes(), &[1], DType::Float32).unwrap();
    assert_eq!(after.get("gripper"), Some(&Value::Tensor(nine)));

    let mut refuses = Raises {
        refuses: true,
        ..Raises::default()
    };
    let result = run(&model, &world.address(), watched(&mut refuses)).unwrap();
    assert_eq!(result.stop_reason.as_deref(), Some("unsafe"));
    assert_eq!(result.wall.unwrap().chunks_sent, 0);
    assert!(refuses.after.is_none());
}

#[test]
fn a_robot_whose_host_goes_away_ends_the_run_in_words() {
    let mut world = World::start(VLA_ROBOT);
    world.arm();
    let _robot = world.publishing(&ALL);
    let address = world.address();
    let model = model(&Steady::default());
    let ((), result) = during(&model, &address, at(wall(20.0, 4)), |run| {
        run.step(1);
        world.close_host();
        while run.steps.recv_timeout(WAIT).is_ok() {}
    });
    let error = result.unwrap_err();
    assert!(matches!(error, rlmesh::Error::Connection(_)), "{error:?}");
    assert_eq!(
        error.to_string(),
        "the robot's session ended: its host went away"
    );
}

#[test]
fn gripper_values_out_of_its_range_are_sent_as_its_ends_and_counted_and_lost_steps_are_reported() {
    let world = World::start(VLA_ROBOT);
    world.arm();
    for (value, sent) in [(-1.0, 0.0), (255.0, 1.0)] {
        let robot = world.publishing(&ALL);
        let mut action = vec![0.0; 7];
        action[6] = value;
        let model = spec_model(&Always(action), VLA_SPEC);
        let (gripper, result) = during(&model, &world.address(), at(wall(20.0, 1)), |_| {
            robot.until("gripper", |_| true)[0]
        });
        let wall = result.unwrap().wall.unwrap();
        assert_eq!(gripper, sent);
        assert!(wall.clamped > 0 && wall.lost_steps.is_some(), "{wall:?}");
    }
}

/// A robot commanded by an absolute pose in `rotation`, and the spec of a model that gives one.
fn posed(rotation: &str, width: usize) -> (String, String) {
    let robot = format!(
        r#"{{"tcp": {{"kind": "pose", "frame": "robot_base", "child": "tool0", "hz": 100,
            "rotation": "{rotation}", "command": "absolute", "safe": "hold",
            "max_action_age_ms": 1000}}}}"#
    );
    let spec = format!(
        r#"{{"input": {{}}, "output": {{"components": [
            {{"dim": 3, "role": "action/eef_pos", "unit": 1, "frame": "robot_base"}},
            {{"dim": {width}, "role": "action/eef_rot", "frame": "robot_base",
              "encoding": "{rotation}"}}]}}}}"#
    );
    (robot, spec)
}

#[test]
fn turn_a_network_gives_is_sent_as_a_rotation_and_one_without_direction_is_dropped() {
    let given: [(&str, [&[f32]; 3]); 2] = [
        (
            "quat_xyzw",
            [
                &[0.0, 0.0, 0.48, 0.64],
                &[0.0, 0.0, 0.6, 0.8],
                &[0.0, 0.01, 0.0, -0.02],
            ],
        ),
        (
            "rot6d",
            [
                &[0.9, 0.0, 0.0, 0.3, 1.2, 0.0],
                &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                &[1.0, 0.0, 0.0, 1.0, 0.01, 0.0],
            ],
        ),
    ];
    for (rotation, [raw, proper, faint]) in given {
        let (robot, spec) = posed(rotation, raw.len());
        let world = World::start(&robot);
        world.arm();
        let robot = world.publishing(&["tcp"]);
        let action = |turn: &[f32]| [&[0.4, 0.0, 0.3], turn].concat();
        let model = spec_model(&Always(action(raw)), &spec);
        let (moved, result) = during(&model, &world.address(), at(wall(20.0, 1)), |_| {
            robot.until("tcp", |_| true)
        });
        let counted = result.unwrap().wall.unwrap();
        let turn = &moved[moved.len() - proper.len()..];
        let off = turn.iter().zip(proper).map(|(a, b)| (a - b).abs());
        assert!(off.fold(0.0, f32::max) < 1e-5, "{rotation}: {moved:?}");
        assert!(counted.refused.is_empty(), "{counted:?}");
        drop(robot);

        let robot = world.publishing(&["tcp"]);
        let model = spec_model(&Always(action(faint)), &spec);
        let ((), result) = during(&model, &world.address(), at(wall(20.0, 1)), |run| {
            run.step(3);
        });
        let counted = result.unwrap().wall.unwrap();
        assert_eq!(counted.chunks_sent, 0, "{counted:?}");
        assert!(counted.dropped["not_finite"] >= 2, "{counted:?}");
        assert!(robot.dispatched.lock().unwrap().is_empty());
    }
}

#[test]
fn taken_by_nothing_a_run_fails_and_says_why_the_robot_refused_its_chunks() {
    let world = World::start(
        r#"{"arm": {"kind": "joints", "names": ["a", "b"], "fields": ["pos"], "hz": 100,
            "command": "position", "safe": "stop", "max_action_age_ms": 1000,
            "max_clock_error_ms": 0.000001}}"#,
    );
    world.arm();
    let robot = world.publishing(&["arm"]);
    let spec = r#"{"input": {}, "output": {"components": [
        {"dim": 2, "role": "action/joint_pos", "labels": ["a", "b"], "unit": 1}]}}"#;
    let model = spec_model(&Always(vec![0.1, 0.1]), spec);
    let options = RunOptions {
        duration: Some(Duration::from_secs(1)),
        ..at(wall(20.0, 1))
    };
    let why = run(&model, &world.address(), options)
        .unwrap_err()
        .to_string();
    assert!(
        why.contains("the robot took none of the") && why.contains("clock_uncertain"),
        "{why}"
    );
    assert!(robot.dispatched.lock().unwrap().is_empty());
}
