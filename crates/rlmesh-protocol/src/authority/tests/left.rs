use super::*;

const DEVICE: &str = crate::auth::LOCAL_DEVICE;

impl Fixture {
    /// Who an e-stop names as gone, with the parts that may still move.
    fn left(&self) -> Vec<(String, String, String)> {
        let left = self.auth.snapshot(Vec::new(), 0);
        left.gone()
            .map(|l| (l.robot.to_string(), l.device, l.parts.join(" ")))
            .collect()
    }

    fn next_session(self, now: i64) -> Self {
        let kept = self.auth.close(now);
        let mut next = Authority::new(SessionId::named("authority"), AuthorityConfig::default());
        next.resume(kept);
        Self { auth: next }
    }

    fn join(&mut self, device: &str, generation: u32) {
        let access = DeviceAccess {
            roles: vec![Role::Embodiment],
            ..DeviceAccess::new(Some(PriorityClass::Model))
        };
        self.auth.config.access.set(device, access);
        let embodies = attach("robot", vec![Role::Embodiment], PriorityClass::Scripted);
        self.run_as(device, "robot", generation, embodies, 5)
            .expect("attach");
        self.run_as(device, "robot", generation, declare(&robot_map("")), 5)
            .expect("declare");
    }
}

fn named(device: &str, parts: &str) -> Vec<(String, String, String)> {
    vec![("robot".into(), device.into(), parts.into())]
}

fn driven(paths: &[&str]) -> Fixture {
    let mut f = Fixture::new();
    f.run("operator", Command::Arm, 0).expect("arm");
    f.grant_with("controller", paths, &[], 0).expect("lease");
    f
}

#[test]
fn a_robot_that_leaves_is_named_for_the_parts_it_did_not_make_safe() {
    let mut f = driven(&["cmd1", "cmd2", "cmd3"]);
    f.run("robot", leave(&["cmd1", "cmd4"], &["cmd2"]), 1)
        .expect("leave");
    assert_eq!(f.left(), named(DEVICE, "cmd1"), "nobody could command cmd4");

    let mut f = driven(&["cmd1"]);
    f.run("robot", leave(&[], &["cmd1"]), 1).expect("leave");
    assert_eq!(f.left(), []);
}

#[test]
fn a_robot_that_vanishes_is_named_for_every_part_someone_could_command() {
    type Goes = fn(&mut Fixture);
    let cases: [(&str, Goes); 2] = [
        ("revoked", |f| _ = f.auth.revoke(DEVICE, 1)),
        ("replaced on another device", |f| f.join("bench", 1)),
    ];
    for (how, goes) in cases {
        let mut f = driven(&["cmd2", "cmd1"]);
        goes(&mut f);
        assert_eq!(f.left(), named(DEVICE, "cmd1 cmd2"), "{how}");
    }

    let mut f = driven(&["cmd1"]);
    f.auth.participant_lost(&pid("robot"), 1);
    assert_eq!(f.left(), named(DEVICE, "cmd1"));
    assert_eq!(f.next_session(2).left(), named(DEVICE, "cmd1"));

    let mut idle = Fixture::new();
    idle.auth.participant_lost(&pid("robot"), 1);
    assert_eq!(idle.left(), []);
    assert_eq!(idle.next_session(2).left(), [], "nobody commanded it");
}

#[test]
fn the_next_session_forgets_a_robot_once_it_is_back_and_leaves_safe() {
    let mut f = driven(&["cmd1", "cmd2"]).next_session(1);
    assert_eq!(
        f.left(),
        named(DEVICE, "cmd1 cmd2"),
        "it was in the session to its end"
    );

    f.join(DEVICE, 1);
    assert_eq!(f.left(), [], "it is back, and answers for itself");
    f.run_as(DEVICE, "robot", 1, leave(&[], &["cmd1"]), 6)
        .expect("leave");
    assert_eq!(
        f.left(),
        named(DEVICE, "cmd2"),
        "nothing made this one safe"
    );

    f.join(DEVICE, 2);
    f.run_as(DEVICE, "robot", 2, leave(&[], &["cmd2"]), 7)
        .expect("leave");
    assert_eq!(f.left(), []);
}

#[test]
fn an_estop_outlives_its_session_until_someone_takes_it_back() {
    let stop = |f: &mut Fixture| {
        let reason = "smoke".into();
        let code = ReasonCode::EstopRemote;
        let (origin, at_ns) = (None, 0);
        let estop = Command::Estop {
            reason,
            code,
            origin,
            at_ns,
        };
        f.run("operator", estop, 1).expect("estop");
    };
    let mut f = Fixture::new();
    stop(&mut f);
    let mut f = f.next_session(2);
    let next = f.auth.snapshot(Vec::new(), 3);
    assert_eq!((next.mode, next.estop_latched), (Mode::Estop, true));
    assert_eq!(next.mode_reason.detail, "smoke");

    f.join(DEVICE, 1);
    let later = 3 * 3600 * 1_000_000_000 + 1;
    let refused = f
        .run_as(DEVICE, "robot", 1, Command::Arm, later)
        .expect_err("stopped");
    assert_eq!(refused.status, CtlStatus::EstopLatched);
    assert_eq!(
        refused.message,
        "operator set an e-stop 3 h ago (smoke): robot.clear_estop() clears it, on the robot that \
         set it or on one that joined with the session host's address; then disarm and arm"
    );
    f.run_as(DEVICE, "robot", 1, Command::Clear, 7)
        .expect("clear");
    let mut f = f.next_session(8);
    let cleared = f.auth.snapshot(Vec::new(), 9);
    assert_eq!((cleared.mode, cleared.estop_latched), (Mode::Estop, false));

    f.join(DEVICE, 1);
    f.run_as(DEVICE, "robot", 1, Command::Disarm, 9)
        .expect("disarm");
    assert_eq!(f.next_session(10).auth.mode(), Mode::Disarmed);
}

#[test]
fn a_reason_is_one_line_of_a_sane_length_wherever_it_shows() {
    let mut f = Fixture::new();
    let estop = Command::Estop {
        reason: format!("smoke\r\n\u{1b}[31m  ERROR\tfake {}", "é".repeat(500)),
        code: ReasonCode::EstopRemote,
        origin: None,
        at_ns: 0,
    };
    let events = f.run("operator", estop, 1).expect("estop").events;
    let stopped = f.auth.snapshot(Vec::new(), 2);
    let shown = stopped.estop_refusal().expect("stopped");
    let logged: Vec<String> = events.iter().map(ToString::to_string).collect();
    for text in logged.iter().chain([&shown]) {
        assert!(!text.contains(char::is_control), "{text:?}");
        assert!(text.chars().count() < 450, "{text}");
    }
    assert!(shown.contains("(smoke [31m ERROR fake éé"), "{shown}");
}

#[test]
fn a_robot_of_the_same_name_on_another_device_does_not_stand_in_for_it() {
    let mut f = driven(&["cmd1"]).next_session(1);
    f.join("bench", 1);
    assert_eq!(f.left(), named(DEVICE, "cmd1"));
    f.run_as("bench", "robot", 1, leave(&[], &["cmd1"]), 6)
        .expect("leave");
    assert_eq!(f.left(), named(DEVICE, "cmd1"));
}
