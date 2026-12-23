use super::*;
use crate::wire::ReasonCode;
use crate::wire::version::WIRE_REVISION;

const CANDIDATE_TTL: i64 = 10_000 * MS;

fn handshake_refusal(outputs: &[Output], query: QueryId) -> CtlError {
    let reply = reply_to(outputs, query).expect("a reply");
    codec::decode_handshake_reply(reply)
        .expect("decodes")
        .expect_err("refused")
}

#[test]
fn a_handshake_the_host_cannot_read_or_admit_is_refused_and_leaves_no_candidate() {
    type Send = fn(&mut Host) -> (QueryId, Vec<Output>);
    fn raw(host: &mut Host, payload: Option<Vec<u8>>) -> (QueryId, Vec<Output>) {
        let query = host.query();
        let outputs = host.step(T0, Input::Handshake { query, payload });
        (query, outputs)
    }
    fn edited(
        host: &mut Host,
        credential: &Credential,
        edit: fn(&mut HandshakeRequest),
    ) -> (QueryId, Vec<Output>) {
        let (_, outputs) = host.shake(T0, "late", credential, edit);
        (QueryId(host.queries), outputs)
    }
    let cases: [(&str, Send, CtlStatus, &str); 5] = [
        (
            "no msg 1",
            |host| raw(host, None),
            CtlStatus::InvalidRequest,
            "a handshake without msg 1",
        ),
        (
            "an empty msg 1",
            |host| raw(host, Some(Vec::new())),
            CtlStatus::InvalidRequest,
            "",
        ),
        (
            "not a handshake",
            |host| raw(host, Some(vec![0xff; 9])),
            CtlStatus::InvalidRequest,
            "",
        ),
        (
            "another wire revision",
            |host| {
                let credential = host.local();
                edited(host, &credential, |hello| {
                    hello.wire_revision = WIRE_REVISION - 1;
                })
            },
            CtlStatus::Incompatible,
            "wire revision",
        ),
        (
            "an unenrolled device",
            |host| {
                let keypair = StaticKeypair::generate(&mut Counter(99)).expect("key");
                let identity = host.state.config.identity.clone();
                let stranger = Credential::new(keypair, *identity.static_public());
                edited(host, &stranger, |_| {})
            },
            CtlStatus::Unauthenticated,
            "not enrolled",
        ),
    ];
    for (case, send, status, message) in cases {
        let (mut host, _) = Host::new();
        let (query, outputs) = send(&mut host);
        assert_eq!(labels(&outputs), [format!("reply {}", query.0)], "{case}");
        let refusal = handshake_refusal(&outputs, query);
        assert_eq!(refusal.status, status, "{case}: {}", refusal.message);
        assert!(
            refusal.message.contains(message),
            "{case}: {}",
            refusal.message
        );
        assert!(host.state.roster.by_key.is_empty(), "{case}");
    }
}

#[test]
fn a_candidate_that_never_attaches_is_forgotten_at_the_next_handshake_after_its_time_to_live() {
    let cases = [
        ("within its time to live", CANDIDATE_TTL - 1, true),
        ("at its time to live", CANDIDATE_TTL, false),
    ];
    for (case, after, kept) in cases {
        let (mut host, _) = Host::new();
        let mut early = host.attach(T0, "early", Role::Observer);
        let (mut late, _) = host.handshake(T0, "late");
        host.handshake(T0 + after, "other");

        let sealed = late.seal(1, &attach("late", Role::Observer));
        let (query, outputs) = host.send(T0 + after, sealed);
        match (late.open(&outputs, query, 1).expect("a reply"), kept) {
            (Ok(reply), true) => reply.result.expect("attached"),
            (Err(err), false) => {
                assert_eq!(err.status, CtlStatus::Unauthenticated, "{case}");
                assert!(err.message.contains("unknown or superseded"), "{case}");
            }
            (answer, _) => panic!("{case}: {answer:?}"),
        }
        let reply = host.call(T0 + after, &mut early, 2, Command::GetKeys);
        reply
            .result
            .expect("an attached participant is never forgotten");
    }
}

#[test]
fn a_new_generation_takes_effect_on_its_attach_and_ends_what_the_old_one_held() {
    let (mut host, _robot, mut controller) = leased();
    let token = host.state.snapshot().leases[0].token;
    let old = host
        .state
        .snapshot()
        .roster
        .iter()
        .find(|p| p.id == controller.id)
        .expect("in")
        .generation;

    let (mut restarted, _) = host.handshake(T0 + MS, "controller");
    host.call(T0 + MS, &mut controller, 5, Command::GetKeys)
        .result
        .expect("the old generation speaks until the new one attaches");
    assert_eq!(host.leases(), 1);

    let reply = host.call(
        T0 + 2 * MS,
        &mut restarted,
        1,
        attach("controller", Role::Controller),
    );
    reply.result.expect("attached");
    let entry = reply
        .state
        .participant(&restarted.id)
        .expect("in the roster");
    assert!(entry.generation > old);
    assert_eq!(entry.generation, restarted.link.accept().generation);
    assert_eq!(entry.device, LOCAL_DEVICE);
    assert_eq!(reply.state.mode, Mode::Armed);
    assert!(reply.state.leases.is_empty());
    assert!(
        reply
            .state
            .ended
            .iter()
            .any(|e| e.lease.token == token && e.reason.code == ReasonCode::HolderDetached)
    );

    let sealed = controller.seal(6, &Command::GetKeys);
    let (query, outputs) = host.send(T0 + 3 * MS, sealed);
    let refused = controller
        .open(&outputs, query, 6)
        .expect("a reply")
        .expect_err("superseded");
    assert_eq!(refused.status, CtlStatus::Unauthenticated);
    assert!(
        refused.message.contains("unknown or superseded"),
        "{}",
        refused.message
    );
}

#[test]
fn a_restarted_robot_voids_the_leases_on_its_parts_and_is_held() {
    let (mut host, _robot, _controller) = leased();
    let before = host.state.snapshot();
    let token = before.leases[0].token;

    let (mut restarted, _) = host.handshake(T0 + MS, "robot");
    let reply = host.call(
        T0 + MS,
        &mut restarted,
        1,
        attach("robot", Role::Embodiment),
    );
    reply.result.expect("attached");
    let state = reply.state;
    assert_eq!((state.mode, state.epoch), (Mode::Armed, before.epoch));
    assert!(state.leases.is_empty());
    assert!(
        state
            .ended
            .iter()
            .any(|e| e.lease.token == token && e.reason.code == ReasonCode::VoidedByEpoch)
    );
    assert_eq!(
        state
            .held
            .iter()
            .map(|h| h.robot.as_str())
            .collect::<Vec<_>>(),
        ["robot"]
    );
}

#[test]
fn an_older_candidate_attaching_after_a_newer_generation_took_effect_is_refused() {
    let (mut host, _) = Host::new();
    let (mut older, _) = host.handshake(T0, "twin");
    let (mut newer, _) = host.handshake(T0, "twin");
    host.call(T0, &mut newer, 1, attach("twin", Role::Observer))
        .result
        .expect("attached");

    let sealed = older.seal(1, &attach("twin", Role::Observer));
    let (query, outputs) = host.send(T0 + MS, sealed);
    let refused = older
        .open(&outputs, query, 1)
        .expect("a reply")
        .expect_err("refused");
    assert_eq!(refused.status, CtlStatus::Unauthenticated);
    assert!(
        refused.message.contains("unknown or superseded"),
        "{}",
        refused.message
    );
}

/// Each generation `outputs` put in effect or took out of it, in order.
fn seals(outputs: &[Output]) -> Vec<String> {
    outputs
        .iter()
        .filter_map(|o| match o {
            Output::Peer(seal) => Some(format!(
                "peer {} g{} k{}",
                seal.participant(),
                seal.generation(),
                seal.key_id()
            )),
            Output::PeerGone {
                participant,
                generation,
            } => Some(format!("gone {participant} g{generation}")),
            _ => None,
        })
        .collect()
}

fn in_effect(client: &Client) -> String {
    let accept = client.link.accept();
    format!(
        "peer {} g{} k{}",
        client.id, accept.generation, accept.up_key_id
    )
}

#[test]
fn an_attach_publishes_its_generation_before_its_reply_and_a_restart_only_the_new_one() {
    let (mut host, _) = Host::new();
    let (mut first, _) = host.handshake(T0, "twin");
    let (mut restarted, _) = host.handshake(T0 + MS, "twin");
    for (case, client) in [("first", &mut first), ("restarted", &mut restarted)] {
        let sealed = client.seal(1, &attach("twin", Role::Observer));
        let (query, outputs) = host.send(T0 + 2 * MS, sealed);
        client
            .open(&outputs, query, 1)
            .expect("a reply")
            .expect("sealed")
            .result
            .expect("attached");
        assert_eq!(seals(&outputs), [in_effect(client)], "{case}");
        let labels = labels(&outputs);
        assert_eq!(labels[0], "peer twin", "{case}: {labels:?}");
        assert!(
            !labels.contains(&"drop echo twin".to_string()),
            "{case}: {labels:?}"
        );
    }
}

#[test]
fn a_generation_that_detaches_or_is_lost_is_published_gone() {
    type Leave = fn(&mut Host, &mut Client) -> Vec<Output>;
    fn detach(host: &mut Host, client: &mut Client) -> Vec<Output> {
        let leave = Command::Detach {
            moving: Vec::new(),
            safe: Vec::new(),
        };
        let (reply, outputs) = host.call_with(T0 + MS, client, 2, leave);
        reply.result.expect("detached");
        outputs
    }
    fn lose(host: &mut Host, client: &mut Client) -> Vec<Output> {
        let key = host.state.keys.participant(&client.id);
        let mut outputs = host.step(T0, Input::Presence { key, deleted: true });
        let mut now = T0;
        while now <= T0 + GRACE {
            now += TICK;
            outputs.extend(host.tick(now));
        }
        outputs
    }
    let cases: [(&str, bool, Leave); 4] = [
        ("detached", false, detach),
        ("lost", false, lose),
        ("restarted, then detached", true, detach),
        ("restarted, then lost", true, lose),
    ];
    for (case, restart, leave) in cases {
        let (mut host, _) = Host::new();
        let mut twin = host.attach(T0, "twin", Role::Observer);
        if restart {
            twin = host.attach(T0, "twin", Role::Observer);
        }
        let generation = twin.link.accept().generation;
        let outputs = leave(&mut host, &mut twin);
        assert!(
            host.state.snapshot().participant(&twin.id).is_none(),
            "{case}"
        );
        assert_eq!(
            seals(&outputs),
            [format!("gone twin g{generation}")],
            "{case}"
        );
        let labels = labels(&outputs);
        let at = |label: &str| {
            labels
                .iter()
                .position(|l| l == label)
                .unwrap_or_else(|| panic!("{case}: {label} in {labels:?}"))
        };
        assert!(
            at("peer gone twin") < at("event Detached"),
            "{case}: {labels:?}"
        );
    }
}
