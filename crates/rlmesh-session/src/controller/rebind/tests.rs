use super::*;
use crate::wire::CtlError;

const ALL: [CtlStatus; 18] = [
    CtlStatus::InvalidRequest,
    CtlStatus::NotAttached,
    CtlStatus::Forbidden,
    CtlStatus::InvalidTransition,
    CtlStatus::EstopLatched,
    CtlStatus::StaleEpoch,
    CtlStatus::StaleToken,
    CtlStatus::LeaseBusy,
    CtlStatus::UnknownPath,
    CtlStatus::Unsupported,
    CtlStatus::Incompatible,
    CtlStatus::GroupBusy,
    CtlStatus::NotBound,
    CtlStatus::NotReady,
    CtlStatus::Unauthenticated,
    CtlStatus::NotAuthorized,
    CtlStatus::Expired,
    CtlStatus::NotPresent,
];

fn refused(status: CtlStatus, message: &str) -> Failed {
    declare_failed(
        "driver",
        SessionError::Rejected(CtlError::new(status, message)),
    )
}

#[test]
fn a_rebind_refused_for_a_grant_that_raced_a_change_is_retried() {
    let raced = refused(
        CtlStatus::StaleEpoch,
        "the parts it covers changed while the lease's keys were delivered",
    );
    assert!(
        matches!(raced, Failed::Transient(SessionError::Rejected(e)) if e.status == CtlStatus::StaleEpoch)
    );
    let late = refused(CtlStatus::Expired, "request 3 is below the reply window");
    assert!(matches!(late, Failed::Transient(_)));
}

#[test]
fn a_rebind_refused_for_a_full_pending_grant_slot_is_retried() {
    for message in [
        "device ops already has 2 grants pending",
        "robot arm already has 4 grants pending",
        "preempted: a higher class's grant took this robot's last pending slot",
        "a robot did not install the lease's keys in time",
    ] {
        assert!(matches!(
            refused(CtlStatus::LeaseBusy, message),
            Failed::Transient(SessionError::Rejected(e)) if e.status == CtlStatus::LeaseBusy
        ));
    }
}

const BOUND: Duration = Duration::from_secs(10);
const T0: i64 = 1_000_000_000;

fn busy() -> Failed {
    refused(
        CtlStatus::LeaseBusy,
        "robot arm already has 4 grants pending",
    )
}

fn fail(sources: &mut Sources, failed: Failed, now_ns: i64) -> bool {
    sources.fail(failed, now_ns, BOUND, "driver").is_some()
}

#[test]
fn a_transient_refusal_stands_once_it_recurred_for_the_bind_timeout() {
    let bound = i64::try_from(BOUND.as_nanos()).unwrap();
    let mut sources = Sources::default();
    assert!(fail(&mut sources, busy(), T0));
    assert!(fail(&mut sources, busy(), T0 + 500_000_000));
    assert!(fail(&mut sources, busy(), T0 + bound - 1));
    assert_eq!(sources.failed, None);
    assert!(!fail(&mut sources, busy(), T0 + bound));
    assert_eq!(
        sources.failed.as_deref(),
        Some(
            "controller driver could not bind again within 10s (its bind timeout), so its \
             run stopped.\nrefused by the host: LeaseBusy: robot arm already has 4 grants \
             pending"
        )
    );
}

#[test]
fn a_rebind_that_succeeds_before_the_bound_starts_the_next_one_afresh() {
    let bound = i64::try_from(BOUND.as_nanos()).unwrap();
    let mut sources = Sources::default();
    assert!(fail(&mut sources, busy(), T0));
    sources.rebound(BTreeMap::new());
    let again = T0 + bound - 1;
    assert!(fail(&mut sources, busy(), again));
    assert!(fail(&mut sources, busy(), T0 + bound));
    assert!(fail(&mut sources, busy(), again + bound - 1));
    assert!(!fail(&mut sources, busy(), again + bound));
}

#[test]
fn a_permanent_refusal_stands_at_once_and_an_unbounded_timeout_never_ends_retries() {
    let mut sources = Sources::default();
    assert!(!fail(&mut sources, refused(CtlStatus::Forbidden, "no"), T0));
    assert_eq!(
        sources.failed.as_deref(),
        Some("the session refused controller driver's binding again: no")
    );
    let mut forever = Sources::default();
    assert!(forever.fail(busy(), 0, Duration::MAX, "driver").is_some());
    assert!(
        forever
            .fail(busy(), i64::MAX, Duration::MAX, "driver")
            .is_some()
    );
}

#[test]
fn every_other_refusal_of_a_rebind_stands() {
    for status in ALL.into_iter().filter(|s| {
        !matches!(
            s,
            CtlStatus::StaleEpoch | CtlStatus::Expired | CtlStatus::LeaseBusy
        )
    }) {
        match refused(status, "no") {
            Failed::Stands(why) => assert_eq!(
                why,
                "the session refused controller driver's binding again: no"
            ),
            Failed::Transient(err) => panic!("{status:?} retried: {err}"),
        }
    }
    assert!(matches!(
        declare_failed("driver", SessionError::Closed),
        Failed::Transient(_)
    ));
}

const SPEC: &str = r#"{"hz": 10,
    "inputs": {"q": {"kind": "joints", "at": "arm", "fields": ["pos"]},
               "ft": {"kind": "wrench", "at": "ft"}},
    "actions": {"arm": {"kind": "joints", "at": "arm", "chunk": 1}}}"#;

fn pid(name: &str) -> ParticipantId {
    ParticipantId::new(name).expect("id")
}

fn parts(robot: &str, first: u32) -> Vec<PartSpec> {
    let mut parts = crate::spec::normalise(
        &pid(robot),
        crate::wire::version::SPEC_VERSION,
        r#"{"arm": {"kind": "joints", "count": 2, "hz": 100, "command": "position", "safe": "stop"},
            "ft": {"kind": "wrench", "frame": "tool0", "hz": 100}}"#,
    )
    .expect("parts");
    for (i, part) in parts.iter_mut().enumerate() {
        let channel = first + 10 * u32::try_from(i).expect("few");
        part.channel = ChannelId(channel);
        part.applied_channel = part.command.as_ref().map(|_| ChannelId(channel + 1));
    }
    parts
}

fn redeclared(mut parts: Vec<PartSpec>, path: &str) -> Vec<PartSpec> {
    for part in parts.iter_mut().filter(|p| p.path.as_str() == path) {
        part.channel = ChannelId(part.channel.0 + 100);
    }
    parts
}

fn bound(robot: &str, parts: &[PartSpec]) -> Binding {
    let spec = ControllerSpec::parse(SPEC).expect("spec");
    let options = RunOptions::named("c").robot(robot).expect("robot");
    crate::spec::bind(&spec, parts, &options).expect("bound")
}

fn view(parts: Vec<PartSpec>) -> AuthoritySnapshot {
    let mut view = crate::authority::Authority::new(
        crate::wire::SessionId::new(),
        crate::authority::AuthorityConfig::default(),
    )
    .snapshot(Vec::new(), 0);
    view.parts = parts;
    view
}

#[test]
fn a_robot_is_gone_once_none_of_its_parts_is_declared_and_is_named_once() {
    let old = bound("a", &parts("a", 1));
    assert!(gone_robots(&view(parts("a", 1)), &old).is_empty());
    assert!(gone_robots(&view(redeclared(parts("a", 1), "ft")), &old).is_empty());
    assert_eq!(gone_robots(&view(parts("b", 1)), &old), [&pid("a")]);
}

#[test]
fn what_changed_compares_each_bound_part_with_its_own_path_now() {
    let old = bound("a", &parts("a", 1));
    let a = [pid("a")];
    let cases = [
        (parts("a", 1), "a declared other parts"),
        (
            redeclared(parts("a", 1), "ft"),
            "a:ft came back changed (declared again)",
        ),
        (
            parts("a", 1)
                .into_iter()
                .filter(|p| p.path.as_str() == "ft")
                .collect(),
            "a:arm is no longer declared",
        ),
        (
            parts("a", 1)
                .into_iter()
                .map(|p| PartSpec { hz: 50.0, ..p })
                .collect(),
            "a:arm came back changed (100 Hz, now 50 Hz); a:ft came back changed (100 Hz, now 50 Hz)",
        ),
    ];
    for (now, said) in cases {
        assert_eq!(what_changed(&view(now), &old, &a), said);
    }
}

#[test]
fn a_rebind_names_the_parts_that_moved_or_whose_robot_restarted() {
    let old = bound("a", &parts("a", 1));
    let a = pid("a");
    let cases: [(Binding, Vec<&ParticipantId>, Vec<&str>); 4] = [
        (old.clone(), vec![], vec![]),
        (old.clone(), vec![&a], vec!["a:arm", "a:ft"]),
        (
            bound("a", &redeclared(parts("a", 1), "ft")),
            vec![],
            vec!["a:ft"],
        ),
        (bound("b", &parts("b", 1)), vec![], vec!["b:arm", "b:ft"]),
    ];
    for (next, restarted, moved) in cases {
        let mut got = rebound_parts(&old, &next, &restarted);
        got.sort();
        assert_eq!(got, moved, "restarted {restarted:?}");
    }
}

#[test]
fn a_rebind_message_names_only_the_entries_it_changed() {
    let old = bound("a", &parts("a", 1));
    let a = pid("a");
    let source = |present| {
        BTreeMap::from([(
            a.clone(),
            Some(Source {
                present,
                generation: 1,
                parts: Vec::new(),
            }),
        )])
    };
    let redeclared = bound("a", &redeclared(parts("a", 1), "ft"));
    assert_eq!(
        rebound_message(&old, &redeclared, &[], &source(true)),
        "controller c bound again: \"ft\" is bound again to a:ft, declared again"
    );
    assert_eq!(
        rebound_message(&old, &old, &[], &source(true)),
        "controller c bound again"
    );
    let restarted = |present| {
        let message = rebound_message(&old, &old, &[&a], &source(present));
        let mut lines: Vec<String> = message
            .trim_start_matches("controller c bound again: ")
            .split("; ")
            .map(str::to_string)
            .collect();
        lines.sort();
        lines
    };
    assert_eq!(
        restarted(true),
        [
            "\"arm\" reads a:arm again: a restarted",
            "\"ft\" reads a:ft again: a restarted",
            "\"q\" reads a:arm again: a restarted",
        ]
    );
    assert_eq!(restarted(false)[0], "\"arm\" reads a:arm again: a is back");
}
