use std::time::Duration;

use rlmesh_session::wire::{PartSpec, ParticipantId};

use super::spec::{self, Cadence};
use super::*;
use crate::clock::Clock;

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

/// What [`agree`](agree::agree) says of `spec` on `robot`.
fn agreed(robot: &str, spec: Option<&str>) -> std::result::Result<Vec<String>, String> {
    let parts = parts(robot);
    let spec: Option<ModelSpec> = spec.map(|spec| serde_json::from_str(spec).unwrap());
    let contract = RobotContract::from_parts("arm", &parts, spec.as_ref(), None).unwrap();
    let id = ParticipantId::new("arm").unwrap();
    agree::agree(&id, &parts, &contract, spec.as_ref()).map_err(|e| e.to_string())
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
