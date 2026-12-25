use std::time::Duration;

use rlmesh_session::wire::{PartSpec, ParticipantId};

use super::spec::{self, Cadence};
use super::*;
use crate::clock::Clock;

pub(super) fn parts(robot_json: &str) -> Vec<PartSpec> {
    let mut parts = crate::lockstep::robot_env::tests::parts(robot_json);
    let mut next = 0;
    for part in &mut parts {
        part.owner = ParticipantId::new("arm").unwrap();
        next += 1;
        part.channel = rlmesh_session::wire::ChannelId(next);
        if part.command.is_some() {
            next += 1;
            part.applied_channel = Some(rlmesh_session::wire::ChannelId(next));
        }
    }
    parts
}

const VLA_ROBOT: &str = r#"{
    "scene/cam": {"kind": "camera", "width": 8, "height": 6, "hz": 30},
    "wrist/cam": {"kind": "camera", "width": 8, "height": 6, "hz": 30},
    "tcp": {"kind": "pose", "frame": "robot_base", "child": "tool0", "hz": 100,
            "command": "delta", "safe": "stop"},
    "gripper": {"kind": "gripper", "hz": 100, "command": "position", "safe": "hold"},
    "task": {"kind": "text"},
    "base/imu": {"kind": "imu", "frame": "base", "hz": 200, "fields": ["ang_vel"]}
}"#;

fn dotted_parts(parts: &[PartSpec]) -> Vec<(String, &PartSpec)> {
    parts.iter().map(|p| (dotted(p.path.as_str()), p)).collect()
}

#[test]
fn a_robot_s_parts_bind_to_the_controller_spec_a_run_writes_for_them() {
    let parts = parts(VLA_ROBOT);
    let entries = dotted_parts(&parts);
    let read: Vec<(&str, &PartSpec)> = entries
        .iter()
        .filter(|(entry, _)| entry != "base.imu")
        .map(|(entry, p)| (entry.as_str(), *p))
        .collect();
    let commanded: Vec<&PartSpec> = parts.iter().filter(|p| p.command.is_some()).collect();
    let cadence = Cadence {
        tick_hz: 10.0,
        tick_hz_given: true,
        replan_every: 4,
        chunk: 8,
    };
    let robot = ParticipantId::new("arm").unwrap();
    let controlled = spec::controlled(
        "model-x",
        &robot,
        &read,
        &commanded,
        &cadence,
        Some(Duration::from_millis(500)),
    )
    .unwrap();
    assert_eq!(controlled.spec.hz, 2.5);
    let names: Vec<(&str, &str)> = controlled
        .entries
        .iter()
        .map(|source| (source.input.as_str(), source.entry.as_str()))
        .collect();
    assert_eq!(
        names,
        [
            ("scene_cam", "scene.cam"),
            ("wrist_cam", "wrist.cam"),
            ("tcp", "tcp"),
            ("gripper", "gripper"),
            ("task", "task"),
        ]
    );
    for input in &controlled.spec.inputs {
        assert_eq!(input.max_age, Some(Duration::from_millis(500)), "{input:?}");
    }
    let binding =
        rlmesh_session::spec::bind(&controlled.spec, &parts, &controlled.options).unwrap();
    let bound: Vec<(&str, Option<String>)> = binding
        .inputs
        .iter()
        .map(|row| {
            (
                row.entry.as_str(),
                row.part.as_ref().map(|p| p.path.to_string()),
            )
        })
        .collect();
    assert_eq!(bound.len(), 5, "{}", binding.table_text());
    assert!(
        bound.iter().all(|(_, part)| part.is_some()),
        "{}",
        binding.table_text()
    );
    let actions: Vec<(&str, u32)> = binding
        .actions
        .iter()
        .map(|row| (row.entry.as_str(), row.chunk))
        .collect();
    assert_eq!(actions, [("gripper", 8), ("tcp", 8)]);
}

#[test]
fn the_action_grid_is_the_clock_s_rate_else_the_spec_s_and_never_the_robot_s() {
    let robot = parts(
        r#"{"a": {"kind": "joints", "count": 2, "hz": 100, "command": "position", "safe": "hold"}}"#,
    );
    let commanded: Vec<&PartSpec> = robot.iter().collect();
    let refused = spec::tick_rate(&Clock::wall(), None, false, "arm", &commanded)
        .unwrap_err()
        .to_string();
    for named in [
        "a at 100 Hz",
        "clock's tick_hz",
        "tick_hz in the spec's timing",
    ] {
        assert!(refused.contains(named), "{named}: {refused}");
    }
    let rate = |hz: Option<f64>, change| {
        let clock = hz.map_or(Clock::wall(), |hz| Clock::wall().tick_hz(hz));
        spec::tick_rate(&clock, Some(5.0), change, "arm", &commanded)
    };
    for same in [None, Some(5.0)] {
        assert_eq!(rate(same, false).unwrap(), (5.0, None));
    }
    let slower = rate(Some(2.5), false).unwrap_err().to_string();
    assert!(slower.contains("0.5 times as fast"), "{slower}");
    let (hz, said) = rate(Some(2.5), true).unwrap();
    assert!(hz == 2.5 && said.unwrap().contains("0.5 times as fast"));
}

#[test]
fn a_cadence_that_stops_the_robot_is_refused_and_only_said_in_shadow() {
    let robot = ParticipantId::new("arm").unwrap();
    let paced = |parts: &[PartSpec], (tick_hz, replan_every, chunk): (f64, u32, u32), shadow| {
        let commanded: Vec<&PartSpec> = parts.iter().filter(|p| p.command.is_some()).collect();
        let cadence = Cadence {
            tick_hz,
            tick_hz_given: true,
            replan_every,
            chunk,
        };
        spec::paced(&robot, &commanded, &cadence, shadow).map_err(|err| err.to_string())
    };
    // The parts' defaults: an action is played for 200 ms, and the next waited for 100 ms.
    let defaults = parts(VLA_ROBOT);
    assert_eq!(paced(&defaults, (10.0, 3, 8), false), Ok(Vec::new()));
    let refused = paced(&defaults, (10.0, 4, 8), false).unwrap_err();
    for named in [
        "arm:tcp (pose, delta) stops the robot between chunks (QUEUE_DRY)",
        "every 400 ms",
        "for 200 ms at most once its chunk arrives (max_action_age_ms)",
        "waits 100 ms for the next one (hold_max_ms)",
        "replan_every=2 or less",
        "if its owner agrees",
    ] {
        assert!(refused.contains(named), "{named}: {refused}");
    }
    let said = paced(&defaults, (10.0, 4, 8), true).unwrap();
    assert_eq!(said.len(), 2, "one for each part: {said:?}");
    assert_eq!(said[0], refused);
    let slow = paced(&defaults, (2.0, 1, 1), false).unwrap_err();
    assert!(
        slow.contains("answer more often: one of its ticks is 500 ms"),
        "{slow}"
    );

    let holds = parts(
        r#"{"lamp": {"kind": "value", "hz": 10, "command": "set", "safe": "hold", "latch": true}}"#,
    );
    assert_eq!(paced(&holds, (1.0, 1, 1), false), Ok(Vec::new()));

    let wheel = parts(
        r#"{"wheel": {"kind": "joints", "names": ["axle"], "hz": 100, "command": "velocity",
                      "safe": "stop"}}"#,
    );
    assert_eq!(paced(&wheel, (20.0, 1, 2), false), Ok(Vec::new()));
    for shadow in [false, true] {
        let gaps = paced(&wheel, (20.0, 1, 1), shadow).unwrap_err();
        assert!(gaps.contains("arm:wheel (joints, velocity)"), "{gaps}");
        assert!(gaps.contains("at least 3 actions at once"), "{gaps}");
    }
}

#[test]
fn each_clock_refuses_the_other_s_settings_by_name() {
    let settings = [("episodes", true), ("seeds", false)];
    let wall = [("duration", true), ("mode", true)];
    let refused = |clock: Clock| {
        let refused = check_clock_settings(&clock, &settings, &wall).unwrap_err();
        refused.to_string()
    };
    let stepped = refused(Clock::stepped().into());
    assert!(
        stepped.starts_with("duration, mode are refused: they belong to the wall clock"),
        "{stepped}"
    );
    let on_wall = refused(Clock::wall().into());
    assert!(
        on_wall.starts_with("episodes is refused: it belongs to the stepped clock"),
        "{on_wall}"
    );
    assert!(check_clock_settings(&Clock::wall().into(), &settings[1..], &wall).is_ok());
}

#[test]
fn replan_every_reads_a_time_as_the_stepped_clock_does() {
    let thirtieth = crate::clock::Span::Time(Duration::from_nanos(33_333_000));
    assert_eq!(crate::clock::wall_ticks(thirtieth, 30.0).unwrap(), 1);
    assert!(crate::clock::wall_ticks(crate::clock::Span::Ticks(0), 30.0).is_err());
}

#[test]
fn the_binding_lines_name_the_part_and_path_behind_each_role() {
    let parts = parts(VLA_ROBOT);
    let robot = ParticipantId::new("arm").unwrap();
    let contract = RobotContract::from_parts("arm", &parts, None, None).unwrap();
    let reads = vec![
        vec!["scene.cam".to_string()],
        vec!["tcp".to_string(), "pos".to_string()],
    ];
    let lines = binding_lines(&robot, &contract, Some(&reads));
    assert_eq!(
        lines,
        [
            "image/primary is read from arm:scene/cam (camera)",
            "proprio/eef_pos is read from arm:tcp (pose, field pos)",
            "action/delta_eef_pos commands arm:tcp (pose, delta)",
            "action/delta_eef_rot commands arm:tcp (pose, delta)",
            "action/gripper commands arm:gripper (gripper, position)",
        ]
    );
    let every = binding_lines(&robot, &contract, None);
    assert!(
        every.contains(&"proprio/base_ang_vel is read from arm:base/imu (imu)".to_string()),
        "{every:#?}"
    );
}

#[test]
fn a_run_names_the_observed_parts_no_role_covers() {
    let parts = parts(
        r#"{"tcp": {"kind": "pose", "frame": "robot_base", "child": "tool0", "hz": 100,
                    "command": "delta", "safe": "stop"},
            "skin": {"kind": "tactile", "shape": [4], "hz": 50}}"#,
    );
    let contract = RobotContract::from_parts("arm", &parts, None, None).unwrap();
    assert_eq!(uncovered(&contract, &parts), ["skin (tactile)"]);
}

fn agreed(robot: &str, spec: Option<&str>) -> std::result::Result<Vec<String>, String> {
    let spec: Option<ModelSpec> = spec.map(|spec| serde_json::from_str(spec).unwrap());
    let id = rlmesh_session::wire::ParticipantId::new("arm").unwrap();
    let (parts, contract) =
        agree::agree(&id, &parts(robot), spec.as_ref()).map_err(|e| e.to_string())?;
    let spec = spec.as_ref();
    Ok(agree::unproven(
        &id,
        &parts,
        &contract,
        spec,
        |_, _| true,
        8,
        10.0,
    ))
}

const UR10E: &str = include_str!("../../../../rlmesh-protocol/tests/fixtures/robots/ur10e.json");

#[test]
fn a_vla_that_leaves_its_values_open_is_told_every_line_to_write() {
    let spec = r#"{
      "input": {
        "primary": {"type": "image", "role": "image/primary", "height": 224, "width": 224},
        "instruction": {"type": "text", "role": "text/instruction"},
        "state": {"type": "state", "components": [
          {"dim": 3, "role": "proprio/eef_pos"},
          {"encoding": "axis_angle", "role": "proprio/eef_rot"},
          {"dim": 1, "role": "proprio/gripper"}]}},
      "output": {"components": [
        {"dim": 3, "role": "action/delta_eef_pos"},
        {"dim": 3, "encoding": "axis_angle", "role": "action/delta_eef_rot"},
        {"dim": 1, "role": "action/gripper"}]}}"#;
    let refused = agreed(UR10E, Some(spec)).unwrap_err();
    assert_eq!(refused, include_str!("ur10e_vla_refusal.txt").trim_end());
}

#[test]
fn a_reading_from_a_pose_that_may_not_be_the_end_effector_must_be_named() {
    let robot = r#"{"base/odom": {"kind": "pose", "frame": "world", "child": "base", "hz": 50},
        "gripper": {"kind": "gripper", "hz": 50, "command": "position", "safe": "hold"}}"#;
    let reads = |named: &str| {
        let spec = format!(
            r#"{{"input": {{"s": {{"type": "state", "components": [
                {{"role": "proprio/eef_pos", "frame": "world", "unit": 1{named}}}]}}}},
              "output": {{"components": [{{"dim": 1, "role": "action/gripper",
                "polarity": "open", "range": [0, 1]}}]}}}}"#
        );
        agreed(robot, Some(&spec))
    };
    let refused = reads("").unwrap_err();
    assert!(refused.contains("part=\"base_odom\""), "{refused}");
    let said = reads(r#", "part": "base_odom""#).unwrap();
    assert!(said[0].contains("the pose of \"base\""), "{said:?}");
}

#[test]
fn a_rotation_in_another_encoding_converts_from_radians_only() {
    let robot = r#"{"tcp": {"kind": "pose", "frame": "robot_base", "child": "tool0",
        "rotation": "quat_xyzw", "command": "absolute", "safe": "hold"}}"#;
    let turns = |unit: &str| {
        let spec = format!(
            r#"{{"input": {{}}, "allow": ["convert_units"], "output": {{"components": [
                {{"dim": 3, "role": "action/eef_pos", "unit": 1, "frame": "robot_base"}},
                {{"dim": 3, "role": "action/eef_rot", "unit": {unit}, "frame": "robot_base",
                  "encoding": "euler_xyz"}}]}}}}"#
        );
        agreed(robot, Some(&spec))
    };
    let refused = turns("0.0174533").unwrap_err();
    assert!(refused.contains("converted only from radians"), "{refused}");
    assert!(turns("1").is_ok());
}

fn reads(robot: &str, leaf: &str) -> std::result::Result<Vec<String>, String> {
    let spec = format!(
        r#"{{"input": {{"s": {{"type": "state", "components": [{{{leaf}}}]}}}},
          "output": {{"components": [{{"dim": 1, "role": "action/gripper",
            "polarity": "open", "range": [0, 1]}}]}}}}"#
    );
    let said = agreed(robot, Some(&spec))?;
    let read = |line: &String| line.contains("the model reads");
    Ok(said.into_iter().filter(read).collect())
}

#[test]
fn what_a_reading_s_own_scale_makes_of_the_robot_s_numbers_is_said() {
    let robot = r#"{
        "arm": {"kind": "joints", "names": ["a", "b"], "hz": 50, "units": {"pos": "deg"}},
        "tcp": {"kind": "pose", "frame": "robot_base", "child": "tool0", "hz": 50,
                "rotation": "quat_xyzw"},
        "wrist": {"kind": "wrench", "frame": "tool", "hz": 50},
        "gripper": {"kind": "gripper", "hz": 50, "command": "position", "safe": "hold"}}"#;
    let joint = r#""role": "proprio/joint_pos", "unit": 1, "labels": ["a", "b"]"#;
    let turn =
        r#""role": "proprio/eef_rot", "unit": 1, "frame": "robot_base", "encoding": "axis_angle""#;
    let wrench = r#""role": "proprio/eef_wrench", "unit": 1, "frame": "tool""#;
    for (leaf, more, said) in [
        (joint, "", None),
        (joint, r#", "offset": 0.5"#, None),
        (
            joint,
            r#", "scale": 2"#,
            Some("arm:arm (joints): the model reads 2 for 1 rad (57.3 degrees)."),
        ),
        (
            joint,
            r#", "axis_scale": [1, -1], "offset": 0.5"#,
            Some(
                "arm:arm (joints): the model reads 1.5 for 1 rad (57.3 degrees) of a, \
                 -0.5 for 1 rad (57.3 degrees) of b, and 0.5 for 0.",
            ),
        ),
        (
            turn,
            r#", "scale": 2"#,
            Some("arm:tcp (pose): the model reads 2 for 1 rad (57.3 degrees)."),
        ),
        (
            wrench,
            r#", "scale": 0.5"#,
            Some(
                "arm:wrist (wrench): the model reads 0.5 for 1 N of fx and fy and fz, \
                 0.5 for 1 N*m of tx and ty and tz.",
            ),
        ),
    ] {
        let lines = reads(robot, &format!("{leaf}{more}")).unwrap();
        assert_eq!(lines, Vec::from_iter(said), "{leaf}{more}");
    }
}

#[test]
fn a_line_to_paste_keeps_the_signs_of_a_quaternion() {
    let robot = r#"{"tcp": {"kind": "pose", "frame": "robot_base", "child": "tool0", "hz": 50},
        "gripper": {"kind": "gripper", "hz": 50, "command": "position", "safe": "hold"}}"#;
    let leaf =
        r#""role": "proprio/eef_rot", "encoding": "quat_wxyz", "axis_scale": [1, -1, -1, -1]"#;
    let refused = reads(robot, leaf).unwrap_err();
    assert!(refused.contains("the inverse rotation"), "{refused}");
    let line = refused
        .lines()
        .find(|line| line.trim().starts_with("State("));
    assert!(
        line.is_some_and(|line| line.contains("scale=[1") && line.contains("-1")),
        "{refused}"
    );
}

#[test]
fn a_quaternion_is_read_with_no_scale_but_the_sign() {
    let robot = r#"{"tcp": {"kind": "pose", "frame": "robot_base", "child": "tool0", "hz": 50},
        "gripper": {"kind": "gripper", "hz": 50, "command": "position", "safe": "hold"}}"#;
    for encoding in ["quat_wxyz", "quat_xyzw"] {
        let turn = |scale: &str| {
            let leaf = format!(
                r#""role": "proprio/eef_rot", "frame": "robot_base", "encoding": "{encoding}"{scale}"#
            );
            reads(robot, &leaf)
        };
        for kept in [
            "",
            r#", "scale": 1"#,
            r#", "scale": -1"#,
            r#", "axis_scale": [-1, -1, -1, -1]"#,
        ] {
            assert_eq!(turn(kept), Ok(vec![]), "{encoding}{kept}");
        }
        for bent in [
            r#", "scale": 2"#,
            r#", "scale": -0.5"#,
            r#", "axis_scale": [1, -1, -1, 0.5]"#,
            r#", "index": 3, "scale": 2"#,
        ] {
            let refused = turn(bent).unwrap_err();
            assert!(
                refused.contains(&format!("changes the size of numbers of the {encoding}")),
                "{refused}"
            );
            assert!(!refused.contains("scale="), "{refused}");
        }
        for part in [r#", "index": 3"#, r#", "dim": 3"#] {
            assert_eq!(turn(part), Ok(vec![]), "{encoding}{part}");
            let refused = turn(&format!(r#"{part}, "scale": -1"#)).unwrap_err();
            assert!(refused.contains("the sign of only the part"), "{refused}");
        }
        let inverse = match encoding {
            "quat_wxyz" => ["[1, -1, -1, -1]", "[-1, 1, 1, 1]"],
            _ => ["[-1, -1, -1, 1]", "[1, 1, 1, -1]"],
        };
        let other = ["[1, -1, 1, -1]", "[-1, -1, 1, 1]"];
        let signs = inverse.map(|signs| (signs, "the inverse rotation"));
        for (signs, turned) in signs
            .into_iter()
            .chain(other.map(|signs| (signs, "another rotation")))
        {
            let refused = turn(&format!(r#", "axis_scale": {signs}"#)).unwrap_err();
            assert!(refused.contains(&format!("makes it {turned}")), "{refused}");
        }
    }
}

#[test]
fn a_binary_gripper_splits_where_its_spec_says() {
    let robot = r#"{"gripper": {"kind": "gripper", "command": "position", "safe": "hold"}}"#;
    let grips = |more: &str| {
        let spec = format!(
            r#"{{"input": {{}}, "output": {{"components": [{{"dim": 1, "role": "action/gripper",
                "polarity": "open", "binary": true{more}}}]}}}}"#
        );
        agreed(robot, Some(&spec))
    };
    let refused = grips("").unwrap_err();
    assert!(refused.contains("splits at the middle"), "{refused}");
    assert!(grips(r#", "range": [-1, 1]"#).is_ok());
    assert!(grips(r#", "threshold": 0.2"#).is_ok());
}

#[test]
fn a_part_only_a_function_of_the_model_s_own_reads_is_said() {
    let robot = r#"{"arm": {"kind": "joints", "names": ["a"], "command": "position",
            "safe": "stop"},
        "skin": {"kind": "tactile", "shape": [4], "hz": 50}, "note": {"kind": "text"}}"#;
    let spec = r#"{"input": {}, "output": {"components": [
        {"dim": 1, "role": "action/joint_pos", "labels": ["a"], "unit": 1}]}}"#;
    let said = agreed(robot, Some(spec)).unwrap();
    assert!(
        said.iter()
            .any(|line| line.starts_with("arm:skin (tactile): a function")),
        "{said:?}"
    );
    assert!(!said.iter().any(|line| line.contains("note")), "{said:?}");
}

#[test]
fn a_model_without_a_spec_is_said_to_go_unchecked() {
    let robot = r#"{"arm": {"kind": "joints", "names": ["pan", "tilt"], "command": "position",
            "safe": "stop"},
        "dial": {"kind": "value", "command": "set", "safe": "hold"}}"#;
    let bare = agreed(robot, None).unwrap();
    assert!(
        bare[0].contains("no spec")
            && bare[0].contains("arm (joints, position), dial (value, set)"),
        "{bare:?}"
    );
}

#[test]
fn joints_a_robot_does_not_name_are_in_one_order_or_the_run_is_refused() {
    let robot = r#"{"arm": {"kind": "joints", "count": 2, "command": "position", "safe": "stop"}}"#;
    let reads = |order: &str| {
        let spec = format!(
            r#"{{"input": {{"s": {{"type": "state", "components": [
                {{"role": "proprio/joint_pos", "labels": {order}, "unit": 1}}]}}}},
              "output": {{"components": [{{"dim": 2, "role": "action/joint_pos",
                "labels": ["a", "b"], "unit": 1}}]}}}}"#
        );
        let spec: ModelSpec = serde_json::from_str(&spec).unwrap();
        let parts = parts(robot);
        let contract = RobotContract::from_parts("arm", &parts, Some(&spec), None).unwrap();
        agree::named(&parts, &contract, Some(&spec)).map(|named| named[0].names.clone())
    };
    assert_eq!(reads(r#"["a", "b"]"#).unwrap(), ["a", "b"]);
    let refused = reads(r#"["b", "a"]"#).unwrap_err().to_string();
    assert!(refused.contains("in two orders"), "{refused}");
}

struct Moved(std::sync::atomic::AtomicI64);

impl rlmesh_session::Clock for Moved {
    fn now_ns(&self) -> i64 {
        rlmesh_session::SystemMonotonicClock.now_ns()
            + self.0.load(std::sync::atomic::Ordering::SeqCst)
    }
}

struct AnHourLater(Arc<Moved>);

impl RunHooks for AnHourLater {
    fn on_step(&mut self, event: &crate::StepEvent) -> Result<crate::Flow> {
        assert!(event.step < 2, "the run goes on past its duration");
        if event.step == 1 {
            let hour = i64::try_from(Duration::from_secs(3600).as_nanos()).unwrap();
            self.0.0.store(hour, std::sync::atomic::Ordering::SeqCst);
        }
        Ok(crate::Flow::Continue)
    }
}

#[test]
fn a_run_ends_at_its_duration_on_the_session_s_clock() {
    let rt = crate::drive::runtime();
    let (host, robot) = rt.block_on(async {
        let host = rlmesh_session::sdk::EmbeddedHost::start(
            &rlmesh_session::address::Address::session(":0/clocked").unwrap(),
            Duration::from_secs(60),
        )
        .await
        .unwrap();
        let gripper = r#"{"gripper": {"kind": "gripper", "hz": 50, "command": "position",
                          "safe": "hold"}}"#;
        let robot = rlmesh_session::sdk::connect_robot(host.address(), "arm", gripper, WAIT)
            .await
            .unwrap();
        (host, robot)
    });
    let address = host.address().participant_invite("arm");
    let done = std::sync::atomic::AtomicBool::new(false);
    let result = std::thread::scope(|scope| {
        scope.spawn(|| {
            while !done.load(std::sync::atomic::Ordering::SeqCst) {
                let now = robot.participant().clock().now_ns();
                robot
                    .publish("gripper", now, &[&0.5_f32.to_le_bytes()])
                    .unwrap();
                std::thread::yield_now();
            }
        });
        let clock = Arc::new(Moved(std::sync::atomic::AtomicI64::new(0)));
        let joins: Arc<dyn rlmesh_session::Clock> = clock.clone();
        crate::lockstep::session::JOIN_CLOCK.with(|slot| *slot.borrow_mut() = Some(joins));
        let result = crate::run(
            crate::RANDOM_SAMPLE,
            address.as_str(),
            crate::RunOptions {
                clock: Clock::wall().tick_hz(20.0).into(),
                duration: Some(Duration::from_secs(3600)),
                mode: Some(RunMode::Shadow),
                hooks: Some(&mut AnHourLater(clock)),
                ..Default::default()
            },
        );
        done.store(true, std::sync::atomic::Ordering::SeqCst);
        result
    });
    assert_eq!(result.unwrap().wall.unwrap().starts, 2);
    drop(robot);
    rt.block_on(host.close()).unwrap();
}

struct Says(ModelSpec);

#[async_trait::async_trait]
impl ModelHandler for Says {
    async fn predict(
        &mut self,
        _: crate::model::types::ModelObservation,
    ) -> Result<Vec<rlmesh_spaces::SpaceValue>> {
        unreachable!("the run never starts")
    }

    async fn drives(&mut self) -> Result<Drives> {
        Ok(Drives::Spec(Box::new(self.0.clone())))
    }
}

fn call(spec: &str) -> WallCall<'static, 'static> {
    WallCall {
        settings: WallSettings {
            wall: Clock::wall().tick_hz(20.0),
            duration: None,
            mode: RunMode::Command,
            priority: Priority::Model,
            resume: Resume::Manual,
        },
        hooks: None,
        cancelled: CancellationToken::new(),
        handler: Box::new(Says(serde_json::from_str(spec).unwrap())),
        declared: CadenceDecl::default(),
        has_chunk: Some(false),
        context: LibraryContext::new(),
    }
}

#[test]
fn a_robot_that_changes_while_the_run_starts_is_refused_before_it_is_taken() {
    let joints = |names: &str| {
        format!(
            r#"{{"arm": {{"kind": "joints", "names": {names}, "fields": ["pos"], "hz": 50,
                "command": "position", "safe": "stop"}}}}"#
        )
    };
    let rt = crate::drive::runtime();
    let connect = |host: &rlmesh_session::sdk::EmbeddedHost, map: &str| {
        rt.block_on(rlmesh_session::sdk::connect_robot(
            host.address(),
            "arm",
            map,
            WAIT,
        ))
        .unwrap()
    };
    let host = rt
        .block_on(rlmesh_session::sdk::EmbeddedHost::start(
            &rlmesh_session::address::Address::session(":0/swapped").unwrap(),
            Duration::from_secs(60),
        ))
        .unwrap();
    let robot = connect(&host, &joints(r#"["base", "wrist"]"#));
    let address = host.address().participant_invite("arm");
    let reached = rt
        .block_on(reach(&address, "model-m", Priority::Model))
        .unwrap();
    drop(robot);
    let robot = connect(&host, &joints(r#"["wrist", "base"]"#));
    rt.block_on(
        reached
            .participant
            .wait_for("the other order", WAIT, |view| {
                view.parts.iter().any(|p| p.names == ["wrist", "base"])
            }),
    )
    .unwrap();
    let spec = r#"{"input": {}, "output": {"components": [{"dim": 2, "unit": 1,
        "role": "action/joint_pos", "labels": ["base", "wrist"]}]}}"#;
    let refused = match bind(call(spec), reached, "model-m") {
        Ok(_) => panic!("bound a robot in another order than the one it checked"),
        Err(refused) => refused.to_string(),
    };
    for named in [r#"["wrist", "base"]"#, "while this run was starting"] {
        assert!(refused.contains(named), "{named}: {refused}");
    }
    drop(robot);
    rt.block_on(host.close()).unwrap();
}
