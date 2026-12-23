use rlmesh_protocol::auth::issuer::{GRANT_WAIT_NS, RETRY_NS};

use super::*;
use crate::authority::DeviceAccess;

const TWO_PARTS: &str = r#"{
  "arm": {"kind": "joints", "hz": 1000, "count": 6, "fields": ["pos"],
          "command": "position", "safe": "stop", "priority": "control", "group": "arm"},
  "wrist": {"kind": "joints", "hz": 1000, "count": 2, "fields": ["pos"],
            "command": "position", "safe": "stop", "priority": "control", "group": "wrist"}}"#;

fn answer(
    client: &mut Client,
    outputs: &[Output],
    query: QueryId,
    request_id: u64,
) -> Option<CtlReply> {
    client
        .open(outputs, query, request_id)
        .map(|r| r.expect("sealed"))
}

#[test]
fn a_grant_that_mints_no_token_is_answered_at_once_and_one_that_mints_waits_for_its_keys() {
    type Send = fn(&mut Host, &mut Client) -> (QueryId, Vec<Output>);
    let cases: [(&str, Send, bool); 3] = [
        (
            "a renewal",
            |host, controller| {
                let lease = host.state.snapshot().leases[0].clone();
                let sealed = controller.seal(5, &grant(lease.channel, lease.binding));
                host.send(T0 + MS, sealed)
            },
            false,
        ),
        (
            "a binding with no lease",
            |host, controller| {
                let release = Command::ReleaseLease {
                    channels: vec![host.state.snapshot().leases[0].channel],
                    token: host.state.snapshot().leases[0].token,
                    to: None,
                };
                host.call(T0 + MS, controller, 5, release)
                    .result
                    .expect("released");
                let arm = host.state.snapshot().parts[0].channel;
                let sealed = controller.seal(6, &bind(Fingerprint::from(8), vec![arm]));
                host.send(T0 + MS, sealed)
            },
            false,
        ),
        (
            "a rebinding of a held lease",
            |host, controller| {
                let arm = host.state.snapshot().parts[0].channel;
                let sealed = controller.seal(5, &bind(Fingerprint::from(8), vec![arm]));
                host.send(T0 + MS, sealed)
            },
            true,
        ),
    ];
    for (case, send, mints) in cases {
        let (mut host, robot, mut controller) = leased();
        let token = host.state.snapshot().leases[0].token;
        let (query, outputs) = send(&mut host, &mut controller);
        assert_eq!(reply_to(&outputs, query).is_none(), mints, "{case}");
        assert_eq!(!deliveries(&outputs, &robot.id).is_empty(), mints, "{case}");
        if !mints {
            let leases = host.state.snapshot().leases;
            assert!(leases.iter().all(|l| l.token == token), "{case}");
        }
    }
}

#[test]
fn a_pending_grant_is_refused_when_what_it_was_prepared_for_changes_before_its_keys_are_in() {
    type Change = fn(&mut Host, &mut Client, &mut Client) -> Vec<Output>;
    let cases: [(&str, Change, CtlStatus, &str); 3] = [
        (
            "its holder restarts",
            |host, _, _| {
                let (mut restarted, mut outputs) = host.handshake(T0 + 2 * MS, "controller");
                let sealed = restarted.seal(1, &attach("controller", Role::Controller));
                outputs.extend(host.send(T0 + 2 * MS, sealed).1);
                outputs
            },
            CtlStatus::NotAttached,
            "the holder or a robot left",
        ),
        (
            "its robot restarts",
            |host, _, _| {
                let (mut restarted, mut outputs) = host.handshake(T0 + 2 * MS, "robot");
                let sealed = restarted.seal(1, &attach("robot", Role::Embodiment));
                outputs.extend(host.send(T0 + 2 * MS, sealed).1);
                outputs
            },
            CtlStatus::NotAttached,
            "the holder or a robot left",
        ),
        (
            "the epoch changes",
            |host, robot, controller| {
                host.call(T0 + 2 * MS, controller, 5, Command::Disarm)
                    .result
                    .expect("disarmed");
                host.call(T0 + 2 * MS, controller, 6, Command::Arm)
                    .result
                    .expect("armed");
                let pending = host.step(T0 + 2 * MS + RETRY_NS, Input::Republish);
                let mut next = 3;
                let acked = host.ack(T0 + 3 * MS + RETRY_NS, robot, &pending, &mut next);
                acked.into_iter().flatten().collect()
            },
            CtlStatus::StaleEpoch,
            "the epoch changed while the lease's keys were delivered",
        ),
    ];
    for (case, change, status, message) in cases {
        let (mut host, mut robot, mut controller, arm, binding) = armed();
        let sealed = controller.seal(4, &grant(arm, binding));
        let (query, outputs) = host.send(T0 + MS, sealed);
        assert!(reply_to(&outputs, query).is_none(), "{case}: pending");

        let changed = change(&mut host, &mut robot, &mut controller);
        let reply = answer(&mut controller, &changed, query, 4).expect(case);
        let refused = reply.result.expect_err(case);
        assert_eq!(
            (refused.status, refused.message.as_str()),
            (status, message),
            "{case}"
        );
        assert!(
            host.state
                .snapshot()
                .leases
                .iter()
                .all(|l| l.holder != controller.id),
            "{case}"
        );
    }
}

#[test]
fn a_pending_grant_whose_parts_another_grant_took_meanwhile_is_refused() {
    let (mut host, mut robot, mut controller, arm, binding) =
        armed_on(Host::new().0, &[], TWO_PARTS);
    let wrist = host.state.snapshot().parts[1].channel;
    let first = controller.seal(4, &grant_of(vec![wrist], binding));
    let (first, outputs) = host.send(T0 + MS, first);
    let second = controller.seal(5, &grant_of(vec![arm, wrist], binding));
    let (second, more) = host.send(T0 + MS, second);
    assert!(reply_to(&outputs, first).is_none() && reply_to(&more, second).is_none());

    let pending = host.step(T0 + MS + RETRY_NS, Input::Republish);
    let mut next = 3;
    let acked: Vec<Output> = host
        .ack(T0 + 2 * MS + RETRY_NS, &mut robot, &pending, &mut next)
        .into_iter()
        .flatten()
        .collect();
    answer(&mut controller, &acked, first, 4)
        .expect("the first answered")
        .result
        .expect("granted");
    let refused = answer(&mut controller, &acked, second, 5)
        .expect("the second answered")
        .result
        .expect_err("refused");
    assert_eq!(
        (refused.status, refused.message.as_str()),
        (
            CtlStatus::StaleEpoch,
            "the parts it covers changed while the lease's keys were delivered"
        )
    );
    let held: Vec<ChannelId> = host
        .state
        .snapshot()
        .leases
        .iter()
        .map(|l| l.channel)
        .collect();
    assert_eq!(held, [wrist]);
}

struct Failing;

impl Rng for Failing {
    fn fill_bytes(&mut self, _: &mut [u8]) -> Result<(), RngError> {
        Err(RngError)
    }
}

#[test]
fn a_pending_grant_whose_holder_the_key_issuer_never_took_is_refused_when_the_holder_restarts() {
    let (mut host, _) = Host::new();
    let mut robot = host.robot(T0, "robot", &[], ARM);
    let (mut controller, _) = host.handshake(T0, "controller");
    let rng = std::mem::replace(&mut host.state.rng, Box::new(Failing));
    let attached = host.call(
        T0,
        &mut controller,
        1,
        attach("controller", Role::Controller),
    );
    host.state.rng = rng;
    attached.result.expect("attached");
    assert!(attached.keys.is_empty(), "no estop key drawn");
    let arm = host.state.snapshot().parts[0].channel;
    let binding = Fingerprint::from(7);
    host.call(T0, &mut controller, 2, bind(binding, vec![arm]))
        .result
        .expect("bound");
    host.call(T0, &mut controller, 3, Command::Arm)
        .result
        .expect("armed");
    let sealed = controller.seal(4, &grant(arm, binding));
    let (query, pending) = host.send(T0 + MS, sealed);
    assert!(reply_to(&pending, query).is_none(), "pending");

    let (mut restarted, _) = host.handshake(T0 + 2 * MS, "controller");
    let sealed = restarted.seal(1, &attach("controller", Role::Controller));
    let (_, outputs) = host.send(T0 + 2 * MS, sealed);
    assert!(reply_to(&outputs, query).is_none(), "still pending");
    let mut next = 3;
    let acked: Vec<Output> = host
        .ack(T0 + 3 * MS, &mut robot, &pending, &mut next)
        .into_iter()
        .flatten()
        .collect();
    let refused = answer(&mut controller, &acked, query, 4)
        .expect("answered")
        .result
        .expect_err("refused");
    assert_eq!(
        (refused.status, refused.message.as_str()),
        (
            CtlStatus::StaleEpoch,
            "the holder restarted while the lease's keys were delivered"
        )
    );
    assert_eq!(host.leases(), 0);
}

#[test]
fn a_pending_grant_is_refused_when_its_holder_restarts_and_the_key_issuer_cannot_draw_its_keys() {
    let (mut host, mut robot, mut controller, arm, binding) = armed();
    let sealed = controller.seal(4, &grant(arm, binding));
    let (query, pending) = host.send(T0 + MS, sealed);
    assert!(reply_to(&pending, query).is_none(), "pending");

    let (mut restarted, _) = host.handshake(T0 + 2 * MS, "controller");
    let sealed = restarted.seal(1, &attach("controller", Role::Controller));
    let rng = std::mem::replace(&mut host.state.rng, Box::new(Failing));
    let (attached, mut outputs) = host.send(T0 + 2 * MS, sealed);
    host.state.rng = rng;
    assert!(restarted.open(&outputs, attached, 1).is_some(), "attached");
    let mut next = 3;
    outputs.extend(
        host.ack(T0 + 3 * MS, &mut robot, &pending, &mut next)
            .into_iter()
            .flatten(),
    );
    let refused = answer(&mut controller, &outputs, query, 4)
        .expect("answered")
        .result
        .expect_err("refused");
    assert_eq!(
        (refused.status, refused.message.as_str()),
        (CtlStatus::NotAttached, "the holder or a robot left")
    );
    assert_eq!(host.leases(), 0);
}

fn attach_at(name: &str, priority: PriorityClass) -> Command {
    match attach(name, Role::Controller) {
        Command::Attach {
            name,
            roles,
            protocol_minor,
            supports,
            requires,
            workflow_edition,
            estop,
            ..
        } => Command::Attach {
            name,
            roles,
            priority,
            protocol_minor,
            supports,
            requires,
            workflow_edition,
            estop,
        },
        _ => unreachable!(),
    }
}

#[test]
fn a_robot_full_of_pending_grants_refuses_an_equal_class_and_a_higher_one_evicts_the_newest() {
    let identity = Arc::new(HostIdentity::generate(&mut Counter(7)).expect("identity"));
    let access = DeviceAccess::new(Some(PriorityClass::Operator));
    let devices: Vec<(Device, Credential)> = (1..=3)
        .map(|n| device(&format!("d{n}"), 10 + n, access.clone(), &identity))
        .collect();
    let mut config = settings(7);
    config.identity = identity;
    config.devices = devices.iter().map(|(d, _)| d.clone()).collect();
    let (mut host, _) = Host::with(config, 7);
    let _robot = host.robot(T0, "robot", &[], ARM);
    let arm = host.state.snapshot().parts[0].channel;
    let binding = Fingerprint::from(7);
    let members = [
        ("c1", 0, PriorityClass::Model),
        ("c2", 0, PriorityClass::Model),
        ("c3", 1, PriorityClass::Model),
        ("c4", 1, PriorityClass::Model),
        ("c5", 2, PriorityClass::Model),
        ("operator", 2, PriorityClass::Operator),
    ];
    let mut clients = Vec::new();
    for (name, on, class) in members {
        let (mut client, _) = host.handshake_with(T0, name, &devices[on].1);
        host.call(T0, &mut client, 1, attach_at(name, class))
            .result
            .expect("attached");
        host.call(T0, &mut client, 2, bind(binding, vec![arm]))
            .result
            .expect("bound");
        clients.push(client);
    }
    host.call(T0, &mut clients[0], 3, Command::Arm)
        .result
        .expect("armed");

    let mut queries = Vec::new();
    for client in &mut clients[..4] {
        let sealed = client.seal(4, &grant(arm, binding));
        let (query, outputs) = host.send(T0 + MS, sealed);
        assert!(reply_to(&outputs, query).is_none(), "{} pending", client.id);
        queries.push(query);
    }
    let sealed = clients[4].seal(4, &grant(arm, binding));
    let (query, outputs) = host.send(T0 + 2 * MS, sealed);
    let refused = answer(&mut clients[4], &outputs, query, 4)
        .expect("answered at once")
        .result
        .expect_err("refused");
    assert_eq!(
        (refused.status, refused.message.as_str()),
        (
            CtlStatus::LeaseBusy,
            "robot robot already has 4 grants pending"
        )
    );

    let sealed = clients[5].seal(4, &grant(arm, binding));
    let (query, outputs) = host.send(T0 + 3 * MS, sealed);
    assert!(
        reply_to(&outputs, query).is_none(),
        "the operator's grant waits"
    );
    for (n, client) in clients[..4].iter_mut().enumerate() {
        let answered = answer(client, &outputs, queries[n], 4);
        if n < 3 {
            assert!(answered.is_none(), "{} still pending", client.id);
            continue;
        }
        let refused = answered
            .expect("the newest answered")
            .result
            .expect_err("evicted");
        assert_eq!(
            (refused.status, refused.message.as_str()),
            (
                CtlStatus::LeaseBusy,
                "preempted: a higher class's grant took this robot's last pending slot"
            )
        );
    }
}

#[test]
fn a_grant_whose_robot_never_acknowledges_its_keys_is_refused_after_the_wait() {
    let cases = [(GRANT_WAIT_NS - 1, false), (GRANT_WAIT_NS, true)];
    for (after, refused) in cases {
        let (mut host, _robot, mut controller, arm, binding) = armed();
        let sent = T0 + MS;
        let sealed = controller.seal(4, &grant(arm, binding));
        let (query, _) = host.send(sent, sealed);
        let outputs = host.tick(sent + after);
        match answer(&mut controller, &outputs, query, 4) {
            Some(reply) if refused => {
                let err = reply.result.expect_err("refused");
                assert_eq!(
                    (err.status, err.message.as_str()),
                    (
                        CtlStatus::LeaseBusy,
                        "a robot did not install the lease's keys in time"
                    )
                );
            }
            None if !refused => {}
            other => panic!("{after} ns after: {other:?}"),
        }
        assert_eq!(host.leases(), 0);
    }
}

#[test]
fn a_robots_key_delivery_is_sent_again_each_retry_period_until_it_acknowledges() {
    let (mut host, mut robot, mut controller, arm, binding) = armed();
    let sent = T0 + MS;
    let sealed = controller.seal(4, &grant(arm, binding));
    let (query, first) = host.send(sent, sealed);
    assert_eq!(deliveries(&first, &robot.id).len(), 1);

    let cases = [
        (RETRY_NS - 1, 0),
        (RETRY_NS, 1),
        (2 * RETRY_NS - 1, 0),
        (2 * RETRY_NS, 1),
    ];
    let mut last = Vec::new();
    for (after, sent_again) in cases {
        let outputs = host.step(sent + after, Input::Republish);
        assert_eq!(
            deliveries(&outputs, &robot.id).len(),
            sent_again,
            "{after} ns after"
        );
        if sent_again > 0 {
            last = outputs;
        }
    }
    let mut next = 3;
    let acked: Vec<Output> = host
        .ack(sent + 2 * RETRY_NS, &mut robot, &last, &mut next)
        .into_iter()
        .flatten()
        .collect();
    answer(&mut controller, &acked, query, 4)
        .expect("answered")
        .result
        .expect("granted");
    let outputs = host.step(sent + 4 * RETRY_NS, Input::Republish);
    assert!(deliveries(&outputs, &robot.id).is_empty());
}

#[test]
fn a_retried_grant_is_answered_from_the_reply_cache_with_its_keys() {
    let (mut host, _robot, mut controller) = leased();
    let lease = host.state.snapshot().leases[0].clone();
    let sealed = controller.seal(4, &grant(lease.channel, lease.binding));
    let (query, outputs) = host.send(T0 + MS, sealed);
    assert_eq!(labels(&outputs), [format!("reply {}", query.0)]);
    let retried = answer(&mut controller, &outputs, query, 4).expect("answered");
    retried.result.expect("granted");
    assert_eq!(retried.state.mode, Mode::Active);
    assert_eq!(retried.leases[0].token, lease.token);
    assert!(
        retried
            .keys
            .iter()
            .any(|k| k.key_id == lease.key_id && k.send)
    );
}
