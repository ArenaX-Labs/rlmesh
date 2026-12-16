use std::io::Write;

use super::*;
use crate::host::datagram::PathCounts;
use crate::metrics::RelayTiming;
use crate::wire::version::LINK_DATAGRAM;
use crate::wire::{ActionGrid, DataPath, DatagramRoute, DatagramRoutes, DatagramStats, PartSpec};

const RT_ARM: &str = r#"{"arm": {"kind": "joints", "hz": 1000, "count": 6, "fields": ["pos"],
  "command": "position", "safe": "stop", "priority": "realtime", "group": "arm"}}"#;

const RT_ARM_AND_FT: &str = r#"{
  "arm": {"kind": "joints", "hz": 1000, "count": 6, "fields": ["pos"],
          "command": "position", "safe": "stop", "priority": "realtime", "group": "arm"},
  "ft": {"kind": "x/ft", "hz": 1000, "fields": {"wrench": ["float32", [6]]}, "priority": "realtime"}}"#;

const RT_BIG: &str = r#"{"big": {"kind": "x/big", "hz": 100, "fields": {"v": ["float32", [400]]},
  "priority": "realtime"}}"#;

const RT_BIG_AND_FT: &str = r#"{
  "big": {"kind": "x/big", "hz": 100, "fields": {"v": ["float32", [400]]}, "priority": "realtime"},
  "ft": {"kind": "x/ft", "hz": 1000, "fields": {"wrench": ["float32", [6]]}, "priority": "realtime"}}"#;

const TAKES: &[&str] = &[VIEW_DEVICE, LINK_DATAGRAM];

/// The datagram relay's routes as the IO half would keep them: what it was asked, in order.
#[derive(Default)]
pub(super) struct Fake {
    calls: Vec<String>,
    last_route: u16,
    seen: Option<PathSeen>,
}

impl Fake {
    fn route(&mut self) -> Option<u16> {
        self.last_route += 1;
        Some(self.last_route)
    }
}

impl Paths for Fake {
    fn port(&self) -> u16 {
        7447
    }

    fn add_robot(&mut self, robot: &ParticipantId, _peer: Arc<Peer>) -> Option<u16> {
        self.calls.push(format!("add {robot}"));
        self.route()
    }

    fn remove_robot(&mut self, robot: &ParticipantId) {
        self.calls.push(format!("remove {robot}"));
    }

    fn add_down(
        &mut self,
        _robot: &ParticipantId,
        channel: ChannelId,
        _key: String,
    ) -> Option<u16> {
        self.calls.push(format!("down {}", channel.0));
        self.route()
    }

    fn add_up(
        &mut self,
        _robot: &ParticipantId,
        stream: &StreamSpec,
        _key: String,
        _clock: crate::wire::ClockMode,
    ) -> Option<u16> {
        self.calls.push(format!("up {}", stream.channel.0));
        self.route()
    }

    fn remove_route(&mut self, _robot: &ParticipantId, route: u16) {
        self.calls.push(format!("remove route {route}"));
    }

    fn fall_back(&mut self, robot: &ParticipantId) {
        self.calls.push(format!("fall back {robot}"));
    }

    fn reactivate(&mut self, robot: &ParticipantId) {
        self.calls.push(format!("reactivate {robot}"));
    }

    fn seen(&self, _robot: &ParticipantId) -> Option<PathSeen> {
        self.seen.clone()
    }
}

fn offering(strict: bool) -> Host {
    let mut host = Host::configured(|c| {
        c.datagram = Some(DatagramOffer {
            port: 7447,
            version: rlmesh_protocol::datagram::VERSION,
        });
        c.datagram_strict = strict;
    });
    host.io.paths = Some(Fake::default());
    host
}

fn calls(host: &mut Host) -> Vec<String> {
    std::mem::take(&mut host.io.paths.as_mut().expect("a path").calls)
}

fn fake(host: &mut Host) -> &mut Fake {
    host.io.paths.as_mut().expect("a path")
}

fn part<'a>(state: &'a AuthoritySnapshot, path: &str) -> &'a PartSpec {
    state
        .parts
        .iter()
        .find(|p| p.path.as_str() == path)
        .expect(path)
}

fn routes(host: &mut Host, robot: &mut Client, now: i64) -> Option<DatagramRoutes> {
    let key = host.state.keys.host_view(&robot.id);
    let query = host.query();
    let outputs = host.step(
        now,
        Input::ViewQuery {
            query,
            key: key.clone(),
        },
    );
    let reply = reply_to(&outputs, query).expect("a view");
    robot.link.open_view(&key, reply).expect("signed").datagram
}

fn route(route: u16, channel: ChannelId, up: bool) -> DatagramRoute {
    DatagramRoute { route, channel, up }
}

fn board_beat(host: &mut Host, now: i64, robot: &Client, board: DatagramStats) -> Vec<Output> {
    let mut beat = host.beat(now, robot);
    beat.datagram = Some(board);
    host.step(
        now,
        Input::Heartbeat {
            from: robot.id.clone(),
            heartbeat: beat,
            t2_ns: now,
        },
    )
}

fn views(outputs: &[Output], robot: &ParticipantId) -> usize {
    published(outputs, &Topic::HostView(robot.clone())).len()
}

#[derive(Clone, Default)]
struct Logs(Arc<Mutex<Vec<u8>>>);

impl Write for Logs {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().expect("logs").extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn warned<T>(f: impl FnOnce() -> T) -> (T, String) {
    let logs = Logs::default();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_max_level(tracing::Level::WARN)
        .with_writer({
            let logs = logs.clone();
            move || logs.clone()
        })
        .finish();
    let out = tracing::subscriber::with_default(subscriber, f);
    let text = String::from_utf8(logs.0.lock().expect("logs").clone()).expect("utf-8");
    (out, text)
}

#[test]
fn a_robot_on_the_datagram_path_gets_routes_for_its_realtime_parts_and_any_other_rides_tcp() {
    type Routes = fn(&AuthoritySnapshot) -> (Vec<String>, Option<DatagramRoutes>);
    let cases: [(&str, bool, &[&str], &str, Routes); 4] = [
        ("a robot that takes it", true, TAKES, RT_ARM, |state| {
            let arm = part(state, "arm");
            let applied = arm.applied_channel.expect("commandable");
            (
                vec![
                    "add robot".into(),
                    format!("down {}", arm.channel.0),
                    format!("up {}", arm.channel.0),
                    format!("up {}", applied.0),
                ],
                Some(DatagramRoutes {
                    probe: 1,
                    routes: vec![
                        route(2, arm.channel, false),
                        route(3, arm.channel, true),
                        route(4, applied, true),
                    ],
                }),
            )
        }),
        ("a robot with no realtime part", true, TAKES, ARM, |_| {
            (
                vec!["add robot".into()],
                Some(DatagramRoutes {
                    probe: 1,
                    routes: Vec::new(),
                }),
            )
        }),
        (
            "a robot that does not take it",
            true,
            &[VIEW_DEVICE],
            RT_ARM,
            |_| (Vec::new(), None),
        ),
        ("a host that offers none", false, TAKES, RT_ARM, |_| {
            (Vec::new(), None)
        }),
    ];
    for (case, offers, supports, parts, expected) in cases {
        let mut host = if offers {
            offering(false)
        } else {
            let mut host = Host::new().0;
            host.io.paths = Some(Fake::default());
            host
        };
        let mut robot = host.robot(T0, "robot", supports, parts);
        let (asked, routed) = expected(&host.state.snapshot());
        assert_eq!(calls(&mut host), asked, "{case}");
        assert_eq!(routes(&mut host, &mut robot, T0), routed, "{case}");
    }
}

#[test]
fn a_robot_that_leaves_or_restarts_is_taken_off_the_path() {
    let mut host = offering(false);
    let _robot = host.robot(T0, "robot", TAKES, RT_ARM);
    calls(&mut host);
    let _restarted = host.robot(T0 + MS, "robot", TAKES, RT_ARM);
    let asked = calls(&mut host);
    assert_eq!(
        asked.first().map(String::as_str),
        Some("remove robot"),
        "{asked:?}"
    );
    assert_eq!(
        asked.get(1).map(String::as_str),
        Some("add robot"),
        "{asked:?}"
    );
}

#[test]
fn a_board_giving_the_path_up_moves_its_parts_to_tcp_and_its_probes_bring_them_back() {
    let mut host = offering(false);
    let mut robot = host.robot(T0, "robot", TAKES, RT_ARM);
    calls(&mut host);

    let fell = T0 + MS;
    let gave_up = DatagramStats {
        fallbacks: 1,
        ..DatagramStats::default()
    };
    board_beat(&mut host, fell, &robot, gave_up);
    let outputs = host.tick(fell);
    assert_eq!(
        calls(&mut host),
        [
            "fall back robot",
            "remove route 2",
            "remove route 3",
            "remove route 4"
        ]
    );
    assert_eq!(views(&outputs, &robot.id), 1, "{:?}", labels(&outputs));
    assert_eq!(routes(&mut host, &mut robot, fell), None);

    fake(&mut host).seen = Some(PathSeen {
        counts: PathCounts::default(),
        stats: DatagramStats::default(),
        relay: RelayTiming::default(),
        probe_age: Some(Duration::from_millis(500)),
        oversize: Vec::new(),
    });
    let back = fell + 5_000 * MS;
    for (now, returned) in [(fell + 1_000 * MS, false), (back, true)] {
        board_beat(&mut host, now, &robot, gave_up);
        let outputs = host.tick(now);
        let asked = calls(&mut host);
        if !returned {
            assert!(asked.is_empty(), "{asked:?}");
            assert_eq!(views(&outputs, &robot.id), 0);
            continue;
        }
        let arm = part(&host.state.snapshot(), "arm").clone();
        let applied = arm.applied_channel.expect("commandable");
        assert_eq!(
            asked,
            [
                "reactivate robot".to_string(),
                format!("down {}", arm.channel.0),
                format!("up {}", arm.channel.0),
                format!("up {}", applied.0),
            ]
        );
        assert_eq!(views(&outputs, &robot.id), 1);
        let routed = routes(&mut host, &mut robot, now).expect("routes");
        assert_eq!(
            routed.routes,
            [
                route(5, arm.channel, false),
                route(6, arm.channel, true),
                route(7, applied, true)
            ]
        );
    }
}

#[test]
fn a_broken_path_falls_back_unless_the_session_is_strict() {
    let cases = [("not strict", false, true), ("strict", true, false)];
    for (case, strict, falls) in cases {
        let mut host = offering(strict);
        let robot = host.robot(T0, "robot", TAKES, RT_ARM);
        calls(&mut host);
        fake(&mut host).seen = Some(PathSeen {
            counts: PathCounts {
                sent: 3,
                probes: 0,
                samples: 0,
            },
            stats: DatagramStats::default(),
            relay: RelayTiming::default(),
            probe_age: None,
            oversize: Vec::new(),
        });
        let silent = T0 + 2_000 * MS;
        board_beat(&mut host, silent, &robot, DatagramStats::default());
        let (outputs, warnings) = warned(|| host.tick(silent));
        let asked = calls(&mut host);
        assert_eq!(
            asked.first().map(String::as_str) == Some("fall back robot"),
            falls,
            "{case}: {asked:?}"
        );
        assert_eq!(views(&outputs, &robot.id), usize::from(falls), "{case}");
        assert_eq!(
            warnings.contains("the session is strict"),
            strict,
            "{case}: {warnings}"
        );
        assert!(
            warnings.contains("its chunks sent over UDP reach the board no more"),
            "{case}: {warnings}"
        );
    }
}

#[test]
fn a_chunk_the_relay_found_too_large_takes_its_part_back_to_tcp() {
    let mut host = offering(false);
    let mut robot = host.robot(T0, "robot", TAKES, RT_ARM);
    calls(&mut host);
    fake(&mut host).seen = Some(PathSeen {
        counts: PathCounts::default(),
        stats: DatagramStats::default(),
        relay: RelayTiming::default(),
        probe_age: None,
        oversize: vec![(2, 1500), (99, 1500)],
    });
    let outputs = host.tick(T0 + MS);
    assert_eq!(calls(&mut host), ["remove route 2"]);
    assert_eq!(views(&outputs, &robot.id), 1);
    let routed = routes(&mut host, &mut robot, T0 + MS).expect("routes");
    assert!(routed.routes.iter().all(|r| r.up), "{routed:?}");
}

#[test]
fn a_chunk_or_sample_too_large_for_a_datagram_stays_on_tcp_with_one_warning() {
    let (mut host, warnings) = warned(|| {
        let mut host = offering(false);
        let mut robot = host.robot(T0, "robot", TAKES, RT_ARM);
        let arm = part(&host.state.snapshot(), "arm").channel;
        calls(&mut host);
        let mut controller = host.attach(T0, "controller", Role::Controller);
        let declare = Command::DeclareBinding {
            fingerprint: Fingerprint::from(7),
            revision: 0,
            table_json: "{}".into(),
            channels: vec![arm],
            replan_hz: 0.0,
            contracts: Vec::new(),
            grids: vec![ActionGrid {
                channel: arm,
                dt: Duration::from_millis(1),
                chunk: 200,
            }],
        };
        host.call(T0, &mut controller, 2, declare)
            .result
            .expect("bound");
        assert_eq!(calls(&mut host), ["remove route 2"]);
        let redeclare = Command::DeclareParts {
            spec_version: SPEC_VERSION,
            robot_json: RT_ARM_AND_FT.into(),
            seal: Vec::new(),
        };
        host.call_view(T0 + MS, &mut robot, 3, redeclare)
            .result
            .expect("declared");
        let asked = calls(&mut host);
        assert!(asked.iter().all(|c| !c.starts_with("down")), "{asked:?}");
        let routed = routes(&mut host, &mut robot, T0 + MS).expect("routes");
        assert!(routed.routes.iter().all(|r| r.up), "{routed:?}");
        host
    });
    assert_eq!(
        warnings.matches("its chunks stay on TCP").count(),
        1,
        "{warnings}"
    );
    assert!(warnings.contains("up to 200 actions a chunk"), "{warnings}");

    let ((), warnings) = warned(|| {
        let mut robot = host.robot(T0 + 2 * MS, "board", TAKES, RT_BIG);
        let big = part(&host.state.snapshot(), "big").channel;
        let redeclare = Command::DeclareParts {
            spec_version: SPEC_VERSION,
            robot_json: RT_BIG_AND_FT.into(),
            seal: Vec::new(),
        };
        host.call_view(T0 + 3 * MS, &mut robot, 3, redeclare)
            .result
            .expect("declared");
        let asked = calls(&mut host);
        assert!(!asked.contains(&format!("up {}", big.0)), "{asked:?}");
        let routed = routes(&mut host, &mut robot, T0 + 3 * MS).expect("routes");
        assert!(routed.routes.iter().all(|r| r.channel != big), "{routed:?}");
        assert!(!routed.routes.is_empty(), "ft rides the path");
    });
    assert_eq!(
        warnings.matches("its samples stay on TCP").count(),
        1,
        "{warnings}"
    );
}

#[test]
fn a_robots_health_row_says_whether_its_parts_ride_the_datagram_path() {
    let mut host = offering(false);
    let robot = host.robot(T0, "robot", TAKES, RT_ARM);
    let _controller = host.attach(T0, "controller", Role::Controller);
    fake(&mut host).seen = Some(PathSeen {
        counts: PathCounts::default(),
        stats: DatagramStats {
            active: true,
            sent: 5,
            ..DatagramStats::default()
        },
        relay: RelayTiming {
            max_us: 7,
            ..RelayTiming::default()
        },
        probe_age: None,
        oversize: Vec::new(),
    });
    let paths = |host: &mut Host, now: i64| -> Vec<(String, DataPath, Option<u64>, Option<u64>)> {
        match host.step(now, Input::Health).pop() {
            Some(Output::Health(rows)) => rows
                .into_iter()
                .map(|r| {
                    (
                        r.participant.to_string(),
                        r.data_path,
                        r.datagram_host.map(|s| s.sent),
                        r.datagram_relay.map(|t| t.max_us),
                    )
                })
                .collect(),
            other => panic!("{other:?}"),
        }
    };
    assert_eq!(
        paths(&mut host, T0 + MS),
        [
            ("controller".to_string(), DataPath::Unknown, None, None),
            ("robot".to_string(), DataPath::Datagram, Some(5), Some(7)),
        ]
    );

    let gave_up = DatagramStats {
        fallbacks: 1,
        ..DatagramStats::default()
    };
    board_beat(&mut host, T0 + 2 * MS, &robot, gave_up);
    host.tick(T0 + 2 * MS);
    let rows = paths(&mut host, T0 + 3 * MS);
    assert_eq!(rows[1].1, DataPath::Session, "its routes are gone");
}
