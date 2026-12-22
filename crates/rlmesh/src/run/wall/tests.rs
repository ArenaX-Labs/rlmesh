use std::time::Duration;

use rlmesh_session::wire::{PartSpec, ParticipantId};

use super::spec::{self, Cadence};
use super::*;
use crate::clock::{Clock, Span};

pub(super) fn parts(robot_json: &str) -> Vec<PartSpec> {
    let map = crate::lockstep::session::lockstep_robot_map(robot_json).unwrap();
    let mut parts = rlmesh_session::spec::normalise(
        &ParticipantId::new("arm").unwrap(),
        rlmesh_session::wire::version::SPEC_VERSION,
        &map,
    )
    .unwrap();
    let mut next = 0;
    for part in &mut parts {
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
    parts
        .iter()
        .map(|p| (crate::lockstep::view::dotted(p.path.as_str()), p))
        .collect()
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
    let commanded: Vec<(&str, &PartSpec)> = entries
        .iter()
        .filter(|(_, p)| p.command.is_some())
        .map(|(entry, p)| (entry.as_str(), *p))
        .collect();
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
        .inputs
        .iter()
        .map(|(name, entry)| (name.as_str(), entry.as_str()))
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
fn the_action_grid_is_the_clock_s_rate_else_the_one_rate_the_commanded_parts_share() {
    let robot = parts(
        r#"{"a": {"kind": "joints", "count": 2, "hz": 100, "command": "position", "safe": "hold"},
            "b": {"kind": "gripper", "hz": 50, "command": "position", "safe": "hold"}}"#,
    );
    let commanded: Vec<&PartSpec> = robot.iter().collect();
    let refused = spec::tick_rate(&Clock::wall(), "arm", &commanded)
        .unwrap_err()
        .to_string();
    for named in ["a at 100 Hz", "b at 50 Hz", "tick_hz"] {
        assert!(refused.contains(named), "{named}: {refused}");
    }
    assert_eq!(
        spec::tick_rate(&Clock::wall().tick_hz(10.0), "arm", &commanded).unwrap(),
        (10.0, true)
    );
    assert_eq!(
        spec::tick_rate(&Clock::wall(), "arm", &commanded[..1]).unwrap(),
        (100.0, false)
    );
}

#[test]
fn replan_every_is_whole_ticks_at_the_grid_s_rate() {
    assert_eq!(spec::ticks(Span::Ticks(4), 10.0).unwrap(), 4);
    assert_eq!(
        spec::ticks(Span::Time(Duration::from_millis(400)), 10.0).unwrap(),
        4
    );
    let refused = spec::ticks(Span::Time(Duration::from_millis(150)), 10.0)
        .unwrap_err()
        .to_string();
    assert!(refused.contains("1.5 ticks at 10 Hz"), "{refused}");
    assert!(spec::ticks(Span::Ticks(0), 10.0).is_err());
}

#[test]
fn each_setting_belongs_to_one_clock() {
    let stepped = Clock::stepped().into();
    let wall = Clock::wall().into();
    let none = SetSettings::default();
    assert!(check_clock_settings(&stepped, &none).is_ok());
    assert!(check_clock_settings(&wall, &none).is_ok());
    for set in [
        SetSettings {
            duration: true,
            ..none
        },
        SetSettings { mode: true, ..none },
        SetSettings {
            priority: true,
            ..none
        },
        SetSettings {
            resume: true,
            ..none
        },
    ] {
        let refused = check_clock_settings(&stepped, &set)
            .unwrap_err()
            .to_string();
        assert!(refused.contains("belongs to the wall clock"), "{refused}");
        assert!(check_clock_settings(&wall, &set).is_ok());
    }
    for set in [
        SetSettings {
            episodes: true,
            ..none
        },
        SetSettings {
            seeds: true,
            ..none
        },
        SetSettings {
            max_episode_steps: true,
            ..none
        },
        SetSettings {
            max_episode_seconds: true,
            ..none
        },
        SetSettings {
            trial_index_base: true,
            ..none
        },
        SetSettings {
            suites: true,
            ..none
        },
        SetSettings {
            post_quantum_integrity: true,
            ..none
        },
    ] {
        let refused = check_clock_settings(&wall, &set).unwrap_err().to_string();
        assert!(
            refused.contains("belongs to the stepped clock"),
            "{refused}"
        );
        assert!(check_clock_settings(&stepped, &set).is_ok());
    }
}

#[test]
fn a_setting_is_found_by_its_own_name() {
    for mode in [RunMode::Command, RunMode::Shadow] {
        assert_eq!(mode.name().parse::<RunMode>().unwrap(), mode);
    }
    for resume in [Resume::Manual, Resume::Auto] {
        assert_eq!(resume.name().parse::<Resume>().unwrap(), resume);
    }
    for priority in [
        Priority::Scripted,
        Priority::Model,
        Priority::Operator,
        Priority::Safety,
    ] {
        assert_eq!(priority.name().parse::<Priority>().unwrap(), priority);
    }
    let refused = "boss".parse::<Priority>().unwrap_err().to_string();
    assert!(
        refused.contains("scripted, model, operator, safety"),
        "{refused}"
    );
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
    let texts =
        |lines: Vec<BoundRole>| -> Vec<String> { lines.into_iter().map(|l| l.text).collect() };
    let lines = texts(binding_lines(&robot, &contract, &parts, Some(&reads)));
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
    let every = texts(binding_lines(&robot, &contract, &parts, None));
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

#[test]
fn a_pose_away_from_an_end_effector_s_path_is_doubted() {
    let pose = r#"{"kind": "pose", "frame": "world", "child": "base", "hz": 50}"#;
    let robot = format!(
        r#"{{"base/odom": {pose}, "gripper": {{"kind": "gripper", "hz": 50,
            "command": "position", "safe": "hold"}}}}"#
    );
    let doubted = |robot: &str| -> Vec<String> {
        let parts = parts(robot);
        let contract = RobotContract::from_parts("arm", &parts, None, None).unwrap();
        let id = ParticipantId::new("arm").unwrap();
        binding_lines(&id, &contract, &parts, None)
            .into_iter()
            .filter(|line| line.doubtful)
            .map(|line| line.text)
            .collect()
    };
    assert_eq!(
        doubted(&robot),
        [
            "proprio/eef_pos is read from arm:base/odom (pose, field pos)",
            "proprio/eef_rot is read from arm:base/odom (pose, field rot)",
        ]
    );
    assert!(doubted(&robot.replace("base/odom", "left/arm/tcp")).is_empty());
}

/// The machine's clock, moved on by a test.
struct Moved(std::sync::atomic::AtomicI64);

impl rlmesh_session::Clock for Moved {
    fn now_ns(&self) -> i64 {
        rlmesh_session::SystemMonotonicClock.now_ns()
            + self.0.load(std::sync::atomic::Ordering::SeqCst)
    }
}

/// Moves the run's clock on by an hour at its second predict.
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
        crate::lockstep::session::test_clock::set(clock.clone());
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
