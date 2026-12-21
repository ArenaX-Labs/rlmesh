use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use rlmesh_protocol::wire::version::{PROTOCOL_MINOR, SPEC_VERSION};
use rlmesh_protocol::wire::{
    ActionChunk, AuthoritySnapshot, ChannelId, ClockMapping, Command, DeviceView, EdgeMode, Epoch,
    Fingerprint, InputRange, Lease, Mode, ParticipantId, PriorityClass, Request, Role,
};
use rlmesh_protocol::{Authority, AuthorityConfig};

use super::super::tests::{attached_with, robot_with};
use super::super::{Fault, HOST_LOST_MS, Phase, Robot, Tick, ns};

const WHEELS: &str = r#"{
    "left": {"kind": "joints", "names": ["axle"], "fields": ["pos"], "hz": 50,
        "command": "velocity", "safe": "stop"},
    "right": {"kind": "joints", "names": ["axle"], "fields": ["pos"], "hz": 50,
        "command": "velocity", "safe": "brake"},
    "eyes": {"kind": "joints", "names": ["pan"], "fields": ["pos"], "hz": 50}}"#;
const ARM: &str = r#"{
    "arm": {"kind": "joints", "names": ["elbow"], "fields": ["pos"], "hz": 50,
        "command": "position", "safe": "stop", "group": "arm"},
    "arm/speed": {"kind": "joints", "names": ["elbow"], "fields": ["pos"], "hz": 50,
        "command": "velocity", "safe": "stop", "group": "arm"}}"#;
const T0: u64 = 1_000_000;
const PERIOD_US: u64 = 20_000;
const LOST_US: u64 = HOST_LOST_MS as u64 * 1000;

/// A robot in a session with a controller that holds a lease on each part it drives.
struct Bench {
    robot: Box<Robot>,
    state: AuthoritySnapshot,
    controller: ParticipantId,
    binding: Fingerprint,
    leases: Vec<Lease>,
    seq: u64,
}

impl Bench {
    fn new(map: &str, leased: &[&str], ttl_ns: Option<u64>) -> Self {
        let (mut robot, _) = attached_with(map);
        let me = robot.config.name.clone();
        let controller = ParticipantId::new("controller").expect("id");
        let binding = Fingerprint::from(1);
        let mut auth = Authority::new(robot.config.session, AuthorityConfig::default());
        let mut run = |from: &ParticipantId, command| {
            let request = Request {
                from: from.clone(),
                epoch: Some(auth.epoch()),
                request_id: 0,
                command,
            };
            let applied = auth.apply(request, ns(T0)).expect("apply");
            (applied.leases, auth.snapshot(Vec::new(), ns(T0)))
        };
        for (id, role) in [(&me, Role::Embodiment), (&controller, Role::Controller)] {
            let attach = Command::Attach {
                name: id.to_string(),
                roles: alloc::vec![role],
                priority: PriorityClass::Model,
                protocol_minor: PROTOCOL_MINOR,
                supports: Vec::new(),
                requires: Vec::new(),
                workflow_edition: String::new(),
                estop: None,
            };
            run(id, attach);
        }
        let declare = Command::DeclareParts {
            spec_version: SPEC_VERSION,
            robot_json: String::from(map),
            seal: Vec::new(),
        };
        let parts = run(&me, declare).1.parts;
        let channels = |paths: &[&str]| -> Vec<ChannelId> {
            let named = parts.iter().filter(|p| paths.contains(&p.path.as_str()));
            named.map(|p| p.channel).collect()
        };
        let bind = Command::DeclareBinding {
            fingerprint: binding,
            revision: 1,
            table_json: String::from("{}"),
            channels: channels(leased),
            replan_hz: 0.0,
            contracts: Vec::new(),
            grids: Vec::new(),
        };
        run(&controller, bind);
        run(&controller, Command::Arm);
        let grant = Command::GrantLease {
            channels: channels(leased),
            release: Vec::new(),
            binding,
            ttl_ns,
        };
        let (leases, mut state) = run(&controller, grant);
        state.clocks = [&me, &controller]
            .map(|id| ClockMapping {
                participant: id.clone(),
                offset_ns: 0,
                error_ns: 0,
                rtt_ns: 0,
                sample_ns: ns(T0),
                drift_bound_ppm: 100.0,
            })
            .to_vec();
        robot.last_heard = T0;
        let mut bench = Self {
            robot,
            state,
            controller,
            binding,
            leases,
            seq: 0,
        };
        bench.declare(T0);
        bench
    }

    /// The host's view and the robot's edges, as an attach leaves them.
    fn declare(&mut self, now_us: u64) {
        let view = DeviceView::of(&self.state, &self.robot.config.name);
        assert!(self.robot.observe(view, ns(now_us)));
        assert!(self.robot.build_edges(&self.state.parts.clone()));
    }

    /// The session joined again, with its leases still held.
    fn rejoin(&mut self, now_us: u64) {
        let (fresh, _) = attached_with(&self.robot.config.robot_json);
        self.robot.link = fresh.link;
        self.robot.phase = Phase::Running;
        self.robot.last_heard = now_us;
        for lease in &mut self.state.leases {
            lease.expires_ns = ns(now_us) + 1_000_000_000;
        }
        self.declare(now_us);
    }

    /// A command for `path`, one action per control period from `now_us` for 100 ms.
    fn command(&mut self, path: &str, now_us: u64) {
        self.seq += 1;
        let (now, part) = (ns(now_us), self.robot.part(path).expect("part"));
        let channel = self.robot.parts[part].channel;
        let lease = self.leases.iter().find(|l| l.channel == channel);
        let chunk = ActionChunk {
            channel,
            epoch: self.state.epoch,
            lease_token: lease.expect("leased").token,
            seq: self.seq,
            source: self.controller.clone(),
            binding: self.binding,
            based_on: alloc::vec![InputRange::one(ChannelId(99), 1)],
            t0_ns: now,
            dt_ns: PERIOD_US * 1000,
            replace_from_ns: now,
            valid_until_ns: now + 100_000_000,
            count: 5,
            actions: [3.0_f32.to_le_bytes(), [0; 4]].concat().repeat(5).into(),
            publish_ns: now,
            tick: 0,
        };
        let edge = self.robot.edge_of[part].expect("an edge");
        let view = self.robot.view.as_ref();
        self.robot.edges[edge]
            .core
            .accept(chunk, now, view, now)
            .expect("accepted");
    }

    fn tick(&mut self, path: &str, now_us: u64) -> Answer {
        let part = self.robot.part(path).expect("part");
        Answer::of(self.robot.tick(part, now_us))
    }

    fn drive(&mut self, path: &str, now_us: u64) {
        self.command(path, now_us);
        assert_eq!(self.tick(path, now_us), Answer::Action(EdgeMode::Driving));
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Answer {
    NotReady,
    Nothing,
    Action(EdgeMode),
    Safe(EdgeMode, String),
}

impl Answer {
    fn of(tick: Option<Tick>) -> Self {
        let Some(Tick { tick, .. }) = tick else {
            return Self::NotReady;
        };
        match (tick.action, tick.safe_behavior) {
            (Some(_), _) => Self::Action(tick.mode),
            (None, Some(safe)) => Self::Safe(tick.mode, safe.to_string()),
            (None, None) => Self::Nothing,
        }
    }

    fn safe(name: &str) -> Self {
        Self::Safe(EdgeMode::Safe, name.into())
    }

    fn estop(name: &str) -> Self {
        Self::Safe(EdgeMode::Estop, name.into())
    }
}

#[test]
fn a_loop_blocked_until_the_host_is_lost_still_stops_its_motors() {
    let mut bench = Bench::new(WHEELS, &["left", "right"], None);
    bench.drive("left", T0);
    let back = T0 + LOST_US;
    let _ = bench.robot.poll(back);
    assert_eq!(bench.robot.fault(), Some(&Fault::HostLost));
    for i in 0..3 {
        let now = back + i * PERIOD_US;
        assert_eq!(bench.tick("left", now), Answer::safe("stop"));
        assert_eq!(bench.tick("right", now), Answer::NotReady, "never driven");
        assert_eq!(bench.tick("eyes", now), Answer::NotReady, "not commanded");
    }
}

#[test]
fn a_restart_stops_what_the_robot_drove() {
    let mut bench = Bench::new(WHEELS, &["left"], None);
    bench.drive("left", T0);
    bench.robot.fail(Fault::Internal, T0 + 1);
    assert_eq!(bench.tick("left", T0 + 2), Answer::safe("stop"));
    bench.robot.fail(Fault::NoReply, T0 + 3);
    assert_eq!(bench.tick("left", T0 + 4), Answer::safe("stop"));
}

/// Polls and ticks at the control rate from `T0` until the host is lost and a second past it.
fn answers_until_lost(mut bench: Bench, path: &str) -> Vec<(u64, Answer)> {
    bench.drive(path, T0);
    let steps = (LOST_US + 1_000_000) / PERIOD_US;
    let answers = (1..=steps)
        .map(|i| {
            let at = i * PERIOD_US;
            let _ = bench.robot.poll(T0 + at);
            (at, bench.tick(path, T0 + at))
        })
        .collect();
    assert_eq!(bench.robot.fault(), Some(&Fault::HostLost));
    answers
}

#[test]
fn a_lease_longer_than_the_hosts_silence_never_leaves_a_target_standing() {
    let latched = r#"{"valve": {"kind": "joints", "names": ["stem"], "fields": ["pos"], "hz": 50,
        "command": "position", "safe": "close", "latch": true}}"#;
    let bench = Bench::new(latched, &["valve"], Some(60_000_000_000));
    for (at, answer) in answers_until_lost(bench, "valve") {
        let expected = if at < LOST_US {
            Answer::Action(EdgeMode::Driving)
        } else {
            Answer::safe("close")
        };
        assert_eq!(answer, expected, "{at} us in");
    }
}

#[test]
fn a_hold_longer_than_the_hosts_silence_never_leaves_a_target_standing() {
    let patient = r#"{"arm": {"kind": "joints", "names": ["elbow"], "fields": ["pos"], "hz": 50,
        "command": "position", "safe": "stop", "hold_max_ms": 60000}}"#;
    let bench = Bench::new(patient, &["arm"], Some(60_000_000_000));
    for (at, answer) in answers_until_lost(bench, "arm") {
        let expected = match at {
            ..100_000 => Answer::Action(EdgeMode::Driving),
            100_000..LOST_US => Answer::Action(EdgeMode::Hold),
            LOST_US.. => Answer::safe("stop"),
        };
        assert_eq!(answer, expected, "{at} us in");
    }
}

#[test]
fn an_e_stop_with_no_host_stops_every_commanded_part() {
    let mut never_joined = robot_with(WHEELS);
    let tick = |robot: &mut Robot, part| Answer::of(robot.tick(part, T0));
    assert_eq!(tick(&mut never_joined, 0), Answer::NotReady);
    never_joined.estop("pin", T0);
    assert_eq!(tick(&mut never_joined, 0), Answer::estop("stop"));
    assert_eq!(tick(&mut never_joined, 1), Answer::estop("brake"));
    assert_eq!(tick(&mut never_joined, 2), Answer::NotReady);

    let mut bench = Bench::new(WHEELS, &["left"], None);
    bench.drive("left", T0);
    let _ = bench.robot.poll(T0 + LOST_US);
    bench.robot.estop("pin", T0 + LOST_US);
    assert_eq!(bench.tick("left", T0 + LOST_US), Answer::estop("stop"));
    assert_eq!(bench.tick("right", T0 + LOST_US), Answer::estop("brake"));
    bench.robot.clear_estop();
    assert_eq!(bench.tick("left", T0 + LOST_US), Answer::safe("stop"));
}

#[test]
fn an_e_stop_cleared_before_the_next_tick_still_stops_the_motor() {
    let mut bench = Bench::new(WHEELS, &["left"], None);
    bench.drive("left", T0);
    bench.robot.estop("pin", T0 + 1);
    bench.robot.clear_estop();
    assert_eq!(bench.tick("left", T0 + PERIOD_US), Answer::safe("stop"));
    assert_eq!(bench.tick("left", T0 + 2 * PERIOD_US), Answer::Nothing);
}

#[test]
fn after_a_rejoin_each_part_stops_once_before_the_command_that_waits() {
    for ticked_while_away in [false, true] {
        let mut bench = Bench::new(WHEELS, &["left", "right"], None);
        bench.drive("left", T0);
        bench.drive("right", T0);
        let back = T0 + LOST_US;
        let _ = bench.robot.poll(back);
        if ticked_while_away {
            assert_eq!(bench.tick("left", back), Answer::safe("stop"));
        }
        bench.rejoin(back);
        bench.command("left", back);
        bench.command("right", back);
        let next = back + PERIOD_US;
        assert_eq!(bench.tick("left", back), Answer::safe("stop"));
        assert_eq!(bench.tick("left", next), Answer::Action(EdgeMode::Driving));
        assert_eq!(bench.tick("right", next), Answer::safe("brake"));
        let after = next + PERIOD_US;
        assert_eq!(
            bench.tick("right", after),
            Answer::Action(EdgeMode::Driving)
        );
        assert_eq!(bench.tick("left", after), Answer::Action(EdgeMode::Driving));
    }
}

#[test]
fn a_part_nothing_drove_waits_for_no_stop_after_a_rejoin() {
    let mut bench = Bench::new(WHEELS, &["left"], None);
    let _ = bench.robot.poll(T0 + LOST_US);
    bench.rejoin(T0 + LOST_US);
    bench.drive("left", T0 + LOST_US);
}

#[test]
fn a_group_stops_whichever_member_is_ticked() {
    let mut bench = Bench::new(ARM, &["arm/speed"], None);
    bench.command("arm/speed", T0);
    assert_eq!(bench.tick("arm", T0), Answer::Action(EdgeMode::Driving));
    let _ = bench.robot.poll(T0 + LOST_US);
    for path in ["arm", "arm/speed"] {
        let part = bench.robot.part(path).expect("part");
        let tick = bench.robot.tick(part, T0 + LOST_US).expect("an answer");
        assert_eq!(tick.part, bench.robot.part("arm/speed"), "the one driven");
        assert_eq!(Answer::of(Some(tick)), Answer::safe("stop"));
    }
    let mut next = robot_with(ARM);
    next.follow(&bench.robot);
    for part in 0..2 {
        assert_eq!(Answer::of(next.tick(part, T0)), Answer::safe("stop"));
    }
}

#[test]
fn leaving_the_session_stops_what_the_robot_drove() {
    let mut bench = Bench::new(WHEELS, &["left"], None);
    bench.drive("left", T0);
    bench.robot.leave();
    assert_ne!(bench.robot.phase(), Phase::Running);
    assert_eq!(bench.tick("left", T0 + PERIOD_US), Answer::safe("stop"));
}

#[test]
fn a_robot_that_replaces_another_stops_what_that_one_drove() {
    let mut bench = Bench::new(WHEELS, &["right"], None);
    bench.drive("right", T0);
    bench.robot.leave();
    let mut next = robot_with(WHEELS);
    next.follow(&bench.robot);
    let [left, right] = [0, 1].map(|part| Answer::of(next.tick(part, T0)));
    assert_eq!((left, right), (Answer::NotReady, Answer::safe("brake")));

    bench.robot.estop("pin", T0);
    let mut latched = robot_with(WHEELS);
    latched.follow(&bench.robot);
    assert_eq!(latched.estop_reason(), bench.robot.estop_reason());
    bench.robot.clear_estop();
    let mut cleared = robot_with(WHEELS);
    cleared.follow(&bench.robot);
    assert!(cleared.rest.iter().all(|r| r.stopped.is_some()));
    assert_eq!(Answer::of(latched.tick(0, T0)), Answer::estop("stop"));

    let mut joined = Bench::new(WHEELS, &["right"], None);
    joined.robot.leave();
    joined.robot.follow(&next);
    joined.rejoin(T0);
    joined.command("right", T0);
    assert_eq!(joined.tick("right", T0), Answer::safe("brake"));
}

#[test]
fn a_commanded_part_without_a_safe_behaviour_is_refused() {
    let map = r#"{"wheel": {"kind": "joints", "count": 1, "hz": 50, "command": "velocity"}}"#;
    let mut config = robot_with(WHEELS).config.clone();
    config.robot_json = map.into();
    assert!(matches!(
        Robot::new(config),
        Err(super::super::ConfigError::Map(why)) if why.starts_with("wheel")
    ));
}

#[test]
fn a_stop_cleared_while_the_robot_was_away_still_needs_a_new_epoch() {
    for (pressed_away, rearmed) in [(true, false), (false, false), (true, true)] {
        let mut bench = Bench::new(WHEELS, &["left"], None);
        let back = T0 + LOST_US;
        if pressed_away {
            let _ = bench.robot.poll(back);
        }
        bench.robot.estop("pin", back);
        bench.robot.clear_estop();
        let _ = bench.robot.poll(back);
        bench.rejoin(back);
        assert_eq!(bench.tick("left", back), Answer::Nothing);
        if rearmed {
            bench.state.epoch = Epoch(bench.state.epoch.0 + 1);
            bench.state.revision += 1;
            let view = DeviceView::of(&bench.state, &bench.robot.config.name);
            assert!(bench.robot.observe(view, ns(back)));
        }
        let next = back + PERIOD_US;
        bench.command("left", next);
        let expected = if rearmed {
            Answer::Action(EdgeMode::Driving)
        } else {
            Answer::Nothing
        };
        assert_eq!(bench.tick("left", next), expected);
    }
}

#[test]
fn a_stop_only_the_host_still_holds_can_be_cleared() {
    let mut bench = Bench::new(WHEELS, &["left"], None);
    bench.robot.clear_estop();
    assert!(
        !bench.robot.queue.contains(&Command::Clear),
        "nothing to clear"
    );
    bench.state.mode = Mode::Estop;
    bench.state.revision += 1;
    let view = DeviceView::of(&bench.state, &bench.robot.config.name);
    assert!(bench.robot.observe(view, ns(T0)));
    bench.robot.clear_estop();
    bench.robot.clear_estop();
    let clears = bench.robot.queue.iter().filter(|c| **c == Command::Clear);
    assert_eq!(clears.count(), 1);
}

#[test]
fn a_part_that_falls_back_is_named_to_the_host() {
    let mut bench = Bench::new(WHEELS, &["left"], None);
    bench.drive("left", T0);
    bench.robot.queue.clear();
    let view = bench.robot.view.as_mut().expect("a view");
    view.leases[0].expires_ns = i64::MAX;
    for i in 1..20 {
        bench.tick("left", T0 + i * PERIOD_US);
    }
    let told = |c: &Command| match c {
        Command::EnterSafe { reason, .. } => Some(reason.clone()),
        _ => None,
    };
    let reasons: Vec<String> = bench.robot.queue.iter().filter_map(told).collect();
    assert_eq!(reasons, ["eyes:left: no valid action within hold_max"]);
}
