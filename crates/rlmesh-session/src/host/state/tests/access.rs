use super::*;
use crate::authority::DeviceAccess;
use crate::wire::ReasonCode;

/// A host enrolling `laptop` (seed 21) and knowing `spare` (seed 22) only by its credential.
fn with_laptop() -> (Host, Credential, Device, Credential) {
    let identity = Arc::new(HostIdentity::generate(&mut Counter(7)).expect("identity"));
    let access = DeviceAccess::new(Some(PriorityClass::Operator));
    let (laptop, on_laptop) = device("laptop", 21, access.clone(), &identity);
    let (spare, on_spare) = device("spare", 22, access, &identity);
    let mut config = settings(7);
    config.identity = identity;
    config.devices = vec![laptop];
    (Host::with(config, 7).0, on_laptop, spare, on_spare)
}

fn handshake_status(
    host: &mut Host,
    now: i64,
    name: &str,
    credential: &Credential,
) -> Option<CtlStatus> {
    host.shake(now, name, credential, |_| {})
        .0
        .err()
        .map(|e| e.status)
}

#[test]
fn a_change_naming_local_or_an_unknown_device_or_admitting_a_known_one_is_refused_alone() {
    let (_, _, spare, _) = with_laptop();
    let local = Device {
        id: LOCAL_DEVICE.into(),
        ..spare.clone()
    };
    let known = Device {
        id: "laptop".into(),
        ..spare
    };
    let entry = || DeviceAccess::new(Some(PriorityClass::Model));
    let cases = [
        (
            "set an unknown device",
            Change::Access("nobody".into(), entry()),
            "device nobody has no entry on this host",
        ),
        (
            "set local",
            Change::Access(LOCAL_DEVICE.into(), entry()),
            "device local has no entry on this host",
        ),
        (
            "admit local",
            Change::Admit(local),
            "device local is local or known already",
        ),
        (
            "admit a known device",
            Change::Admit(known),
            "device laptop is local or known already",
        ),
        (
            "revoke an unknown device",
            Change::Revoke("nobody".into()),
            "device nobody has no entry on this host",
        ),
        (
            "revoke local",
            Change::Revoke(LOCAL_DEVICE.into()),
            "device local has no entry on this host",
        ),
    ];
    for (case, change, message) in cases {
        let (mut host, on_laptop, _, _) = with_laptop();
        let _eye = host.robot_with(T0, "eye", &on_laptop, &[], ARM);
        let before = host.state.snapshot();
        let (applied, outputs) = host.change(T0 + MS, change);
        assert_eq!(labels(&outputs), ["changed"], "{case}");
        let refused = applied.expect_err(case);
        assert!(refused.contains(message), "{case}: {refused}");
        let after = host.state.snapshot();
        assert_eq!(
            (after.revision, after.roster.len()),
            (before.revision, before.roster.len()),
            "{case}"
        );
        assert!(host.state.access().get("laptop").is_some(), "{case}");
    }
}

#[test]
fn a_new_entry_detaches_the_devices_participants_but_keeps_its_robots_and_the_leases_on_them() {
    let (mut host, on_laptop, _, _) = with_laptop();
    let mut eye = host.robot_with(T0, "eye", &on_laptop, &[], ARM);
    let (mut observer, _) = host.handshake_with(T0, "observer", &on_laptop);
    host.call(T0, &mut observer, 1, attach("observer", Role::Observer))
        .result
        .expect("attached");
    let mut controller = host.attach(T0, "controller", Role::Controller);
    let arm = host.state.snapshot().parts[0].channel;
    let binding = Fingerprint::from(7);
    host.call(T0, &mut controller, 2, bind(binding, vec![arm]))
        .result
        .expect("bound");
    host.call(T0, &mut controller, 3, Command::Arm)
        .result
        .expect("armed");
    let sealed = controller.seal(4, &grant(arm, binding));
    let (query, outputs) = host.send(T0, sealed);
    let mut next = 3;
    let acked: Vec<Output> = host
        .ack(T0, &mut eye, &outputs, &mut next)
        .into_iter()
        .flatten()
        .collect();
    controller
        .open(&acked, query, 4)
        .expect("answered")
        .expect("sealed")
        .result
        .expect("granted");

    let (applied, outputs) = host.change(
        T0 + MS,
        Change::Access(
            "laptop".into(),
            DeviceAccess::new(Some(PriorityClass::Model)),
        ),
    );
    applied.expect("changed");
    let labels = labels(&outputs);
    assert_eq!(labels.first().map(String::as_str), Some("history access"));
    assert_eq!(labels.last().map(String::as_str), Some("changed"));
    let at = |label: &str| {
        labels
            .iter()
            .position(|l| l == label)
            .unwrap_or_else(|| panic!("{label} in {labels:?}"))
    };
    assert!(at("drop echo observer") < at("event Detached"));
    assert!(at("event Detached") < at("epoch"));
    assert!(at("event Detached") < at("publish state"));
    assert!(at("publish state") < at("changed"));

    let state = host.state.snapshot();
    assert!(state.participant(&pid("observer")).is_none(), "detached");
    assert!(
        state.participant(&eye.id).is_some_and(|p| p.present),
        "a robot stays"
    );
    assert_eq!(
        state.leases.len(),
        1,
        "a local holder keeps its lease on the robot"
    );
    let sealed = observer.seal(2, &Command::GetKeys);
    let (query, outputs) = host.send(T0 + 2 * MS, sealed);
    let refused = observer
        .open(&outputs, query, 2)
        .expect("a reply")
        .expect_err("its keys are gone");
    assert_eq!(refused.status, CtlStatus::Unauthenticated);
    host.call(T0 + 2 * MS, &mut eye, next, Command::GetKeys)
        .result
        .expect("the robot's keys stay");
}

#[test]
fn an_admitted_device_handshakes_from_then_on_and_a_revoked_one_never_again() {
    let (mut host, on_laptop, spare, on_spare) = with_laptop();
    assert_eq!(
        handshake_status(&mut host, T0, "other", &on_spare),
        Some(CtlStatus::Unauthenticated)
    );

    let (applied, outputs) = host.change(T0 + MS, Change::Admit(spare));
    applied.expect("admitted");
    assert_eq!(labels(&outputs), ["history access", "changed"]);
    assert!(host.state.access().get("spare").is_some());
    assert_eq!(
        handshake_status(&mut host, T0 + MS, "other", &on_spare),
        None
    );

    let _eye = host.robot_with(T0 + MS, "eye", &on_laptop, &[], ARM);
    let (mut observer, _) = host.handshake_with(T0 + MS, "observer", &on_laptop);
    host.call(
        T0 + MS,
        &mut observer,
        1,
        attach("observer", Role::Observer),
    )
    .result
    .expect("attached");
    let local = host.attach(T0 + MS, "local", Role::Observer);

    let (applied, outputs) = host.change(T0 + 2 * MS, Change::Revoke("laptop".into()));
    applied.expect("revoked");
    let labels = labels(&outputs);
    assert_eq!(labels.first().map(String::as_str), Some("history access"));
    let at = |label: &str| {
        labels
            .iter()
            .position(|l| l == label)
            .unwrap_or_else(|| panic!("{label} in {labels:?}"))
    };
    assert!(at("publish state") < at("changed"));
    assert!(
        labels[at("changed") + 1..]
            .iter()
            .all(|l| l.starts_with("publish keys")),
        "{labels:?}"
    );
    let detached = labels.iter().filter(|l| *l == "event Detached").count();
    assert_eq!(detached, 2, "{labels:?}");

    let state = host.state.snapshot();
    assert!(state.participant(&pid("eye")).is_none(), "its robot too");
    assert!(state.participant(&pid("observer")).is_none());
    assert!(state.participant(&local.id).is_some());
    assert!(host.state.access().get("laptop").is_none());
    assert_eq!(
        handshake_status(&mut host, T0 + 3 * MS, "eye", &on_laptop),
        Some(CtlStatus::Unauthenticated)
    );
}

#[test]
fn a_moved_or_removed_pin_loses_the_robot_and_a_first_pin_to_its_device_changes_nothing() {
    let pin = |device: &str| {
        Some(Pin {
            device: device.into(),
        })
    };
    type Pins = Vec<Option<Pin>>;
    let cases: [(&str, Pins, bool); 6] = [
        ("a first pin to its device", vec![pin(LOCAL_DEVICE)], false),
        ("a first pin to another device", vec![pin("laptop")], true),
        ("a pin moved", vec![pin(LOCAL_DEVICE), pin("laptop")], true),
        ("a pin removed", vec![pin(LOCAL_DEVICE), None], true),
        (
            "the same pin again",
            vec![pin(LOCAL_DEVICE), pin(LOCAL_DEVICE)],
            false,
        ),
        ("no pin removed", vec![None], false),
    ];
    for (case, pins, lost) in cases {
        let (mut host, _robot, _controller) = leased();
        let last = pins.len() - 1;
        for (n, pin) in pins.into_iter().enumerate() {
            let (applied, outputs) = host.change(T0 + MS, Change::Pin(pid("robot"), pin));
            applied.expect("a pin is never refused");
            if n < last {
                assert_eq!(labels(&outputs), ["changed"], "{case}");
                continue;
            }
            let labels = labels(&outputs);
            let state = host.state.snapshot();
            let entry = state
                .participant(&pid("robot"))
                .expect("a robot stays in the roster");
            assert_eq!(!entry.present, lost, "{case}");
            if lost {
                assert_eq!(
                    entry.left.as_ref().map(|r| r.code),
                    Some(ReasonCode::RobotLost),
                    "{case}"
                );
                assert!(state.leases.is_empty(), "{case}");
                assert!(
                    labels.contains(&"event Detached".to_string()),
                    "{case}: {labels:?}"
                );
                assert_eq!(labels.last().map(String::as_str), Some("changed"), "{case}");
            } else {
                assert_eq!(labels, ["changed"], "{case}");
                assert_eq!(host.leases(), 1, "{case}");
            }
        }
    }
}

#[test]
fn a_pin_to_another_device_refuses_the_robots_next_handshake_from_its_own() {
    let (mut host, _) = Host::new();
    let credential = host.local();
    host.change(
        T0,
        Change::Pin(
            pid("robot"),
            Some(Pin {
                device: "laptop".into(),
            }),
        ),
    )
    .0
    .expect("pinned");
    let (answer, _) = host.shake(T0, "robot", &credential, |_| {});
    let refused = answer.expect_err("refused");
    assert_eq!(
        (refused.status, refused.message.as_str()),
        (
            CtlStatus::NotAuthorized,
            "name robot belongs to device laptop"
        )
    );
}
