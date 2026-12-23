use rlmesh_protocol::crypto::Kind;

use super::*;
use crate::wire::{KeyPurpose, Request};

const KEEP_EVERY: i64 = 5_000 * MS;

/// A participant's handshake keys with no [`Link`] over them: it seals any body as anyone.
struct Bare {
    attached: Attached,
    ctl: String,
}

impl Bare {
    fn new(host: &mut Host, now: i64, name: &str) -> Self {
        let credential = host.local();
        let (attached, _) = host.shake(now, name, &credential, |_| {});
        Self {
            attached: attached.expect("accepted"),
            ctl: host.state.keys.ctl(),
        }
    }

    fn seal(&mut self, body: &[u8]) -> Vec<u8> {
        self.attached
            .up
            .seal(Kind::CtlRequest, &self.ctl, body)
            .expect("seal")
    }

    fn request(&mut self, from: &str, request_id: u64, command: Command) -> Vec<u8> {
        self.seal(&codec::encode_request(&Request {
            from: pid(from),
            epoch: None,
            request_id,
            command,
        }))
    }

    fn open(&mut self, outputs: &[Output], query: QueryId) -> CtlReply {
        let mut reply = reply_to(outputs, query).expect("a reply").to_vec();
        let opened = self
            .attached
            .down
            .open(&self.ctl, &mut reply)
            .expect("sealed");
        codec::decode_reply(opened.body).expect("a reply")
    }
}

fn plain_refusal(outputs: &[Output], query: QueryId) -> CtlError {
    let reply = reply_to(outputs, query).expect("a reply");
    codec::decode_reply(reply)
        .expect("a plain reply")
        .result
        .expect_err("refused")
}

#[test]
fn a_request_the_host_cannot_open_is_refused_unauthenticated_in_the_clear_and_changes_nothing() {
    type Forge = fn(&mut Client, Vec<u8>) -> Vec<u8>;
    let cases: [(&str, Forge, &str); 3] = [
        (
            "unsealed",
            |client, _| {
                codec::encode_request(&Request {
                    from: client.id.clone(),
                    epoch: None,
                    request_id: 3,
                    command: Command::Disarm,
                })
            },
            "requires authenticated participants",
        ),
        ("replayed", |_, sent| sent, "failed to open"),
        (
            "tampered",
            |client, _| {
                let mut sealed = client.seal(3, &Command::Disarm);
                if let Some(last) = sealed.last_mut() {
                    *last ^= 1;
                }
                sealed
            },
            "failed to open",
        ),
    ];
    for (case, forge, message) in cases {
        let (mut host, _) = Host::new();
        let mut twin = host.attach(T0, "twin", Role::Observer);
        let sent = twin.seal(2, &Command::Arm);
        host.send(T0, sent.clone());
        let revision = host.state.snapshot().revision;
        assert_eq!(host.state.authority.mode(), Mode::Armed, "{case}");

        let (query, outputs) = host.send(T0 + MS, forge(&mut twin, sent));
        assert_eq!(labels(&outputs), [format!("reply {}", query.0)], "{case}");
        let refused = plain_refusal(&outputs, query);
        assert_eq!(refused.status, CtlStatus::Unauthenticated, "{case}");
        assert!(
            refused.message.contains(message),
            "{case}: {}",
            refused.message
        );
        assert_eq!(host.state.snapshot().revision, revision, "{case}");
        assert_eq!(host.state.authority.mode(), Mode::Armed, "{case}");
    }
}

#[test]
fn a_refusal_in_the_clear_carries_the_state_header_and_nothing_of_the_session() {
    let (mut host, _robot, controller) = leased();
    let full = host.state.snapshot();
    assert!(!full.leases.is_empty() && !full.parts.is_empty() && !full.roster.is_empty());
    let unsealed = codec::encode_request(&Request {
        from: controller.id.clone(),
        epoch: None,
        request_id: 9,
        command: Command::Disarm,
    });
    let (query, outputs) = host.send(T0 + MS, unsealed);
    let reply = codec::decode_reply(reply_to(&outputs, query).expect("a reply")).expect("plain");
    assert_eq!(
        reply.result.expect_err("refused").status,
        CtlStatus::Unauthenticated
    );
    let header = reply.state;
    assert_eq!(
        (header.session, header.epoch, header.revision, header.mode),
        (full.session, full.epoch, full.revision, full.mode)
    );
    assert!(header.roster.is_empty());
    assert!(header.leases.is_empty());
    assert!(header.clocks.is_empty());
    assert!(header.parts.is_empty());
    assert!(header.bindings.is_empty());
    assert!(header.contract.is_empty());
    assert!(header.demands.is_empty());
    assert!(header.ended.is_empty());
    assert!(header.held.is_empty());
}

#[test]
fn a_request_sealed_under_one_participants_keys_but_sent_as_another_is_refused() {
    let cases = [("a candidate", false), ("an attached participant", true)];
    for (case, attached) in cases {
        let (mut host, _) = Host::new();
        let mut twin = Bare::new(&mut host, T0, "twin");
        if attached {
            let sealed = twin.request("twin", 1, attach("twin", Role::Observer));
            let (query, outputs) = host.send(T0, sealed);
            twin.open(&outputs, query).result.expect("attached");
        }
        let sealed = twin.request("other", 2, attach("other", Role::Observer));
        let (query, outputs) = host.send(T0 + MS, sealed);
        let refused = twin.open(&outputs, query).result.expect_err("refused");
        assert_eq!(refused.status, CtlStatus::Unauthenticated, "{case}");
        assert_eq!(
            refused.message, "sealed under twin's keys but sent as other",
            "{case}"
        );
        let state = host.state.snapshot();
        assert!(state.participant(&pid("other")).is_none(), "{case}");
        assert_eq!(
            state.participant(&pid("twin")).is_some(),
            attached,
            "{case}"
        );
    }
}

#[test]
fn a_candidate_that_sends_anything_but_attach_is_dropped_unanswered() {
    let cases = [
        ("arm", Command::Arm),
        ("get keys", Command::GetKeys),
        ("keep", Command::Keep { label: "x".into() }),
    ];
    for (case, command) in cases {
        let (mut host, _) = Host::new();
        let (mut candidate, _) = host.handshake(T0, "late");
        let sealed = candidate.seal(1, &command);
        let (query, outputs) = host.send(T0, sealed);
        assert_eq!(labels(&outputs), [format!("discard {}", query.0)], "{case}");
        assert!(host.state.snapshot().roster.is_empty(), "{case}");

        let reply = host.call(T0, &mut candidate, 2, attach("late", Role::Observer));
        reply.result.expect("its attach is still taken");
    }
}

#[test]
fn a_request_id_below_the_reply_window_is_refused_expired_and_one_inside_it_runs() {
    let (mut host, _) = Host::new();
    let mut twin = host.attach(T0, "twin", Role::Observer);
    host.call(T0, &mut twin, 70, Command::GetKeys)
        .result
        .expect("answered");

    let cases = [(6, Some(CtlStatus::Expired)), (7, None)];
    for (request_id, refusal) in cases {
        let reply = host.call(T0 + MS, &mut twin, request_id, Command::GetKeys);
        match (reply.result, refusal) {
            (Err(err), Some(status)) => {
                assert_eq!(err.status, status, "request {request_id}");
                assert!(
                    err.message.contains("below the reply window"),
                    "{}",
                    err.message
                );
            }
            (Ok(()), None) => {}
            (result, _) => panic!("request {request_id}: {result:?}"),
        }
    }
}

#[test]
fn an_undecodable_request_is_refused_invalid_request_and_the_next_request_still_runs() {
    let garbage = [0xff; 12];
    let decode_error = codec::decode_request(&garbage)
        .expect_err("undecodable")
        .to_string();
    let cases = [("a candidate", false), ("an attached participant", true)];
    for (case, attached) in cases {
        let (mut host, _) = Host::new();
        let mut twin = Bare::new(&mut host, T0, "twin");
        if attached {
            let sealed = twin.request("twin", 1, attach("twin", Role::Observer));
            let (query, outputs) = host.send(T0, sealed);
            twin.open(&outputs, query).result.expect("attached");
        }
        let sealed = twin.seal(&garbage);
        let (query, outputs) = host.send(T0 + MS, sealed);
        let reply = twin.open(&outputs, query);
        let refused = reply.result.expect_err("refused");
        assert_eq!(
            (refused.status, refused.message.as_str(), reply.request_id),
            (CtlStatus::InvalidRequest, decode_error.as_str(), 0),
            "{case}"
        );
        assert_eq!(
            host.state.snapshot().participant(&pid("twin")).is_some(),
            attached,
            "{case}"
        );

        let next = if attached {
            Command::GetKeys
        } else {
            attach("twin", Role::Observer)
        };
        let sealed = twin.request("twin", 2, next);
        let (query, outputs) = host.send(T0 + 2 * MS, sealed);
        let reply = twin.open(&outputs, query);
        assert_eq!(reply.request_id, 2, "{case}");
        reply.result.expect(case);
    }
}

#[test]
fn an_attach_carries_the_participants_estop_key_and_get_keys_its_current_keys() {
    let (mut host, _) = Host::new();
    let (mut twin, _) = host.handshake(T0, "twin");
    let attached = host.call(T0, &mut twin, 1, attach("twin", Role::Observer));
    let keys: Vec<_> = attached
        .keys
        .iter()
        .map(|k| (k.purpose, k.sender.clone(), k.send))
        .collect();
    assert_eq!(keys, [(KeyPurpose::Estop, Some(twin.id.clone()), true)]);

    let (mut host, mut robot, mut controller) = leased();
    let lease = host.state.snapshot().leases[0].clone();
    let holder = host.call(T0 + MS, &mut controller, 5, Command::GetKeys);
    let robot_keys = host.call(T0 + MS, &mut robot, 9, Command::GetKeys);
    for (who, reply, send) in [("holder", holder, true), ("robot", robot_keys, false)] {
        reply.result.expect("answered");
        let command = reply
            .keys
            .iter()
            .find(|k| k.key_id == lease.key_id)
            .unwrap_or_else(|| panic!("{who}: the lease's key"));
        assert_eq!(
            (command.purpose, command.token, command.send),
            (KeyPurpose::Command, lease.token, send),
            "{who}"
        );
    }
}

type Expected = Result<(), (CtlStatus, &'static str)>;

/// A Keep: when, its label, what the callback answers from then on, the reply, and whether the
/// callback was asked.
type KeepCase<'a> = (
    &'a str,
    i64,
    &'a str,
    Option<Result<String, String>>,
    Expected,
    bool,
);

#[test]
fn keep_is_refused_when_nothing_records_and_otherwise_once_an_interval_as_its_callback_says() {
    let (mut host, _) = Host::new();
    let mut observer = host.attach(T0, "observer", Role::Observer);
    let keep = |label: &str| Command::Keep {
        label: label.into(),
    };
    let reply = host.call(T0, &mut observer, 2, keep("froze"));
    let refused = reply.result.expect_err("nothing records");
    assert_eq!(refused.status, CtlStatus::Unsupported);
    assert!(host.io.kept.is_empty());

    let mut host = Host::configured(|c| c.keep = true);
    host.io.keep = Ok("incidents/froze".into());
    let mut observer = host.attach(T0, "observer", Role::Observer);
    let (long, longest) = ("x".repeat(65), "x".repeat(64));
    let soon = Err((CtlStatus::NotReady, "kept less than 5 s ago"));
    let full: Result<String, String> = Err("the disk is full".into());
    let cases: [KeepCase; 7] = [
        (
            "too long",
            T0,
            &long,
            None,
            Err((CtlStatus::InvalidRequest, "at most 64 bytes")),
            false,
        ),
        ("the longest", T0, &longest, None, Ok(()), true),
        ("too soon", T0 + KEEP_EVERY - 1, "again", None, soon, false),
        (
            "an interval on",
            T0 + KEEP_EVERY,
            "again",
            None,
            Ok(()),
            true,
        ),
        (
            "kept nowhere",
            T0 + 2 * KEEP_EVERY,
            "full",
            Some(full),
            Err((CtlStatus::NotReady, "the disk is full")),
            true,
        ),
        (
            "soon after a failed keep",
            T0 + 3 * KEEP_EVERY - 1,
            "soon",
            Some(Ok("incidents/soon".into())),
            soon,
            false,
        ),
        (
            "an interval after it",
            T0 + 3 * KEEP_EVERY,
            "later",
            None,
            Ok(()),
            true,
        ),
    ];
    let mut asked = Vec::new();
    for (request_id, (case, now, label, answer, expected, reached)) in (3..).zip(cases) {
        if let Some(answer) = answer {
            host.io.keep = answer;
        }
        let reply = host.call(now, &mut observer, request_id, keep(label));
        if reached {
            asked.push(label.to_string());
        }
        assert_eq!(host.io.kept, asked, "{case}");
        match (reply.result, expected) {
            (Ok(()), Ok(())) => {}
            (Err(err), Err((status, message))) => {
                assert_eq!(err.status, status, "{case}");
                assert!(err.message.contains(message), "{case}: {}", err.message);
            }
            (result, _) => panic!("{case}: {result:?}"),
        }
    }
}
