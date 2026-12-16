use rlmesh_protocol::auth::{self, Link, ReplyOutcome};
use rlmesh_protocol::crypto::{RngError, signed};

use super::*;
use crate::wire::version::{FEATURES, SPEC_VERSION};
use crate::wire::{
    ChannelId, Command, CtlReply, CtlStatus, Fingerprint, Health, Mode, PriorityClass, Role, codec,
};

const MS: i64 = 1_000_000;
const T0: i64 = 1_000 * MS;
const GRACE: i64 = 250 * MS;
const TICK: i64 = 10 * MS;

const ARM: &str = r#"{"arm": {"kind": "joints", "hz": 1000, "count": 6, "fields": ["pos"],
  "command": "position", "safe": "stop", "priority": "control", "group": "arm"}}"#;

struct Counter(u64);

impl Rng for Counter {
    fn fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), RngError> {
        for byte in dest {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            *byte = (self.0 >> 56) as u8;
        }
        Ok(())
    }
}

struct NoIo;

impl Io for NoIo {
    fn keep(&mut self, _label: &str) -> Result<String, String> {
        Err("kept nowhere".into())
    }

    fn paths(&mut self) -> Option<&mut dyn Paths> {
        None
    }
}

fn settings(seed: u64) -> Settings {
    Settings {
        tenant: TenantId::new("test").expect("tenant"),
        session: SessionId::named("host-state"),
        identity: Arc::new(HostIdentity::generate(&mut Counter(seed)).expect("identity")),
        lease_grace: Duration::from_nanos(GRACE.unsigned_abs()),
        presence_grace: Duration::from_secs(30),
        tick: Duration::from_nanos(TICK.unsigned_abs()),
        health_log: false,
        offset: OffsetEstimatorConfig::default(),
        supports: FEATURES.iter().map(ToString::to_string).collect(),
        seal: SealPolicy::None,
        devices: Vec::new(),
        pins: BTreeMap::new(),
        rearm_robots: false,
        history: None,
        keep: false,
        datagram: None,
        datagram_strict: false,
    }
}

/// A host on synthetic time, driven by protocol-level clients.
struct Host {
    state: HostState,
    instance: u64,
    queries: u64,
    draws: Counter,
}

struct Client {
    id: ParticipantId,
    link: Link,
    ctl: String,
}

impl Host {
    fn new() -> (Self, Vec<Output>) {
        Self::seeded(7)
    }

    fn seeded(seed: u64) -> (Self, Vec<Output>) {
        let mut state =
            HostState::new(settings(seed), Box::new(Counter(seed)), T0).expect("a host");
        let started = state.start(T0);
        let instance = started
            .iter()
            .find_map(|o| match o {
                Output::Publish {
                    topic: Topic::HostState,
                    payload,
                } => Some(signed::peek(payload).expect("signed").header.host_instance),
                _ => None,
            })
            .expect("a state publish");
        let host = Self {
            state,
            instance,
            queries: 0,
            draws: Counter(seed + 100),
        };
        (host, started)
    }

    fn query(&mut self) -> QueryId {
        self.queries += 1;
        QueryId(self.queries)
    }

    fn step(&mut self, now: i64, input: Input) -> Vec<Output> {
        self.state.step(now, input, &mut NoIo)
    }

    fn handshake(&mut self, now: i64, name: &str) -> (Client, Vec<Output>) {
        let id = ParticipantId::new(name).expect("id");
        let credential = self.state.config.identity.local_credential();
        let session = self.state.config.session.to_string();
        let (initiator, hello) = credential
            .start(&mut self.draws, "test", &session, self.instance, &id)
            .expect("msg 1");
        let query = self.query();
        let outputs = self.step(
            now,
            Input::Handshake {
                query,
                payload: Some(codec::encode_handshake_request(&hello)),
            },
        );
        let msg2 = codec::decode_handshake_reply(reply_to(&outputs, query).expect("a reply"))
            .expect("decodes")
            .expect("accepted");
        let attached = auth::finish(initiator, &msg2).expect("msg 2");
        let client = Client {
            id: id.clone(),
            link: Link::new(id, attached),
            ctl: self.state.keys.ctl(),
        };
        (client, outputs)
    }

    fn send(&mut self, now: i64, payload: Vec<u8>) -> (QueryId, Vec<Output>) {
        let query = self.query();
        let outputs = self.step(now, Input::Ctl { query, payload });
        (query, outputs)
    }

    fn call(
        &mut self,
        now: i64,
        client: &mut Client,
        request_id: u64,
        command: Command,
    ) -> CtlReply {
        let sealed = client.seal(request_id, &command);
        let (query, outputs) = self.send(now, sealed);
        client
            .open(&outputs, query, request_id)
            .expect("an answer")
            .expect("a sealed answer")
    }

    fn attach(&mut self, now: i64, name: &str, role: Role) -> Client {
        let (mut client, _) = self.handshake(now, name);
        let reply = self.call(now, &mut client, 1, attach(name, role));
        reply.result.expect("attached");
        client
    }

    fn tick(&mut self, now: i64) -> Vec<Output> {
        self.step(
            now,
            Input::Tick {
                heartbeats: Vec::new(),
            },
        )
    }

    fn heartbeat(&mut self, now: i64, client: &Client) -> Vec<Output> {
        let heartbeat = Heartbeat {
            participant: client.id.clone(),
            epoch: self.state.authority.epoch(),
            mode: self.state.authority.mode(),
            seq: 0,
            t1_ns: now,
            previous: None,
            last_seq_seen: Vec::new(),
            last_chunk_accepted: 0,
            last_chunk_applied: 0,
            queue_depth: 0,
            health: Health::default(),
            rejected: Vec::new(),
            clock_refused: Vec::new(),
            chunk_timing: Vec::new(),
            chunks_accepted: 0,
            datagram: None,
        };
        self.step(
            now,
            Input::Heartbeat {
                from: client.id.clone(),
                heartbeat,
                t2_ns: now,
            },
        )
    }

    /// Acknowledges every key delivery to `robot` in `outputs`: the outputs of each ack.
    fn ack(
        &mut self,
        now: i64,
        robot: &mut Client,
        outputs: &[Output],
        next: &mut u64,
    ) -> Vec<Vec<Output>> {
        let key = self.state.keys.participant_keys(&robot.id);
        let mut acked = Vec::new();
        for delivery in deliveries(outputs, &robot.id) {
            let mut bytes = delivery.to_vec();
            let ack = robot.link.keys(&key, &mut bytes, 0).expect("a delivery");
            let sealed = robot.seal(*next, &Command::KeysAck(ack));
            *next += 1;
            let (_, outputs) = self.send(now, sealed);
            acked.push(outputs);
        }
        acked
    }

    fn leases(&self) -> usize {
        self.state.authority.lease_count()
    }
}

impl Client {
    fn seal(&mut self, request_id: u64, command: &Command) -> Vec<u8> {
        self.link
            .resend(&self.ctl, request_id, None, command)
            .expect("seal")
    }

    fn open(
        &mut self,
        outputs: &[Output],
        query: QueryId,
        request_id: u64,
    ) -> Option<Result<CtlReply, CtlError>> {
        let mut reply = reply_to(outputs, query)?.to_vec();
        Some(
            match self.link.reply(&self.ctl, &mut reply, request_id, 0) {
                Ok(ReplyOutcome::Answer(reply)) => Ok(*reply),
                Ok(ReplyOutcome::Hint(refusal)) => Err(refusal),
                other => panic!("not an answer: {other:?}"),
            },
        )
    }
}

fn attach(name: &str, role: Role) -> Command {
    Command::Attach {
        name: name.into(),
        roles: vec![role],
        priority: match role {
            Role::Controller => PriorityClass::Model,
            _ => PriorityClass::Operator,
        },
        protocol_minor: 0,
        supports: Vec::new(),
        requires: Vec::new(),
        workflow_edition: String::new(),
        estop: None,
    }
}

fn reply_to(outputs: &[Output], query: QueryId) -> Option<&[u8]> {
    outputs.iter().find_map(|o| match o {
        Output::Reply { query: q, payload } if *q == query => Some(payload.as_slice()),
        _ => None,
    })
}

fn deliveries<'a>(outputs: &'a [Output], to: &ParticipantId) -> Vec<&'a [u8]> {
    outputs
        .iter()
        .filter_map(|o| match o {
            Output::Publish {
                topic: Topic::Keys(who),
                payload,
            } if who == to => Some(payload.as_slice()),
            _ => None,
        })
        .collect()
}

fn state_published(outputs: &[Output]) -> bool {
    outputs.iter().any(|o| {
        matches!(
            o,
            Output::Publish {
                topic: Topic::HostState,
                ..
            }
        )
    })
}

/// Each output, in order, as `what subject`.
fn labels(outputs: &[Output]) -> Vec<String> {
    outputs
        .iter()
        .map(|o| match o {
            Output::Reply { query, .. } => format!("reply {}", query.0),
            Output::StateReply { query, .. } => format!("state reply {}", query.0),
            Output::Discard { query } => format!("discard {}", query.0),
            Output::Publish { topic, .. } => match topic {
                Topic::HostState => "publish state".into(),
                Topic::HostView(robot) => format!("publish view {robot}"),
                Topic::ParticipantView(robot) => format!("publish sealed view {robot}"),
                Topic::Keys(to) => format!("publish keys {to}"),
                Topic::HostHealth => "publish health".into(),
            },
            Output::DeclareEcho { participant, .. } => format!("declare echo {participant}"),
            Output::DropEcho { participant, .. } => format!("drop echo {participant}"),
            Output::Snapshot(_) => "snapshot".into(),
            Output::Health(_) => "health".into(),
            Output::Event(event) => {
                let debug = format!("{event:?}");
                let variant = debug.split(|c: char| !c.is_alphanumeric()).next();
                format!("event {}", variant.unwrap_or_default())
            }
            Output::Epoch(_) => "epoch".into(),
            Output::HistoryAccess(_) => "history access".into(),
            Output::HistoryWanted(_) => "history wanted".into(),
            Output::Changed(_) => "changed".into(),
        })
        .collect()
}

fn labelled(expected: &[&str]) -> Vec<String> {
    expected.iter().map(ToString::to_string).collect()
}

/// A robot with an `arm`, and a controller bound to it in an armed session.
fn armed() -> (Host, Client, Client, ChannelId, Fingerprint) {
    let (mut host, _) = Host::new();
    let mut robot = host.attach(T0, "robot", Role::Embodiment);
    let declare = Command::DeclareParts {
        spec_version: SPEC_VERSION,
        robot_json: ARM.into(),
        seal: Vec::new(),
    };
    host.call(T0, &mut robot, 2, declare)
        .result
        .expect("declared");
    let mut controller = host.attach(T0, "controller", Role::Controller);
    let arm = host.state.snapshot().parts[0].channel;
    let binding = Fingerprint::from(7);
    let bind = Command::DeclareBinding {
        fingerprint: binding,
        revision: 0,
        table_json: "{}".into(),
        channels: vec![arm],
        replan_hz: 0.0,
        contracts: Vec::new(),
        grids: Vec::new(),
    };
    host.call(T0, &mut controller, 2, bind)
        .result
        .expect("bound");
    host.call(T0, &mut controller, 3, Command::Arm)
        .result
        .expect("armed");
    (host, robot, controller, arm, binding)
}

fn grant(arm: ChannelId, binding: Fingerprint) -> Command {
    Command::GrantLease {
        channels: vec![arm],
        release: Vec::new(),
        binding,
        ttl_ns: None,
    }
}

/// `armed`, with the controller's lease granted at `T0`: the host, the robot, the controller.
fn leased() -> (Host, Client, Client) {
    let (mut host, mut robot, mut controller, arm, binding) = armed();
    let sealed = controller.seal(4, &grant(arm, binding));
    let (query, mut outputs) = host.send(T0, sealed);
    let mut next = 3;
    for _ in 0..4 {
        if let Some(reply) = controller.open(&outputs, query, 4) {
            reply.expect("sealed").result.expect("granted");
            assert_eq!(host.leases(), 1);
            return (host, robot, controller);
        }
        let acked = host.ack(T0, &mut robot, &outputs, &mut next);
        outputs = acked.into_iter().flatten().collect();
    }
    panic!("the grant never resolved");
}

#[test]
fn a_stalled_host_listens_for_a_lease_grace_before_it_judges() {
    let ms = |n: i64| n * 1_000_000;
    let start = 3_000_000_000;
    let mut heard = Heard::new(start, Duration::from_millis(10), Duration::from_millis(250));
    assert!(heard.judge(start + ms(10)));
    assert!(heard.judge(start + ms(100)));
    assert!(heard.judge(start + ms(225)));
    let back = start + ms(700);
    assert!(!heard.judge(back));
    assert!(!heard.judge(back + ms(10)));
    assert!(!heard.judge(back + ms(250) - 1));
    assert!(heard.judge(back + ms(250)));
    assert!(heard.judge(back + ms(375)));
    assert!(!heard.judge(back + ms(1500)));
    assert!(heard.judge(back + ms(1760)));
}

#[test]
fn a_handshake_is_answered_alone_and_an_attach_is_answered_after_its_state_publish() {
    let (mut host, started) = Host::new();
    assert_eq!(labels(&started), labelled(&["snapshot", "publish state"]));

    let (mut operator, shaken) = host.handshake(T0, "operator");
    assert_eq!(labels(&shaken), labelled(&["reply 1"]));

    let sealed = operator.seal(1, &attach("operator", Role::Observer));
    let (query, outputs) = host.send(T0 + MS, sealed);
    assert_eq!(
        labels(&outputs),
        labelled(&[
            "declare echo operator",
            "event Attached",
            "epoch",
            "snapshot",
            "publish state",
            "reply 2",
        ])
    );
    let reply = operator
        .open(&outputs, query, 1)
        .expect("a reply")
        .expect("sealed");
    reply.result.expect("attached");
    assert!(reply.state.participant(&operator.id).is_some());
}

#[test]
fn a_request_under_an_unknown_or_superseded_key_is_refused_unauthenticated() {
    let (mut host, _) = Host::new();
    let mut first = host.attach(T0, "twin", Role::Observer);
    let mut second = host.attach(T0 + MS, "twin", Role::Observer);
    let (mut elsewhere, _) = Host::seeded(8);
    let mut stranger = elsewhere.attach(T0, "stranger", Role::Observer);

    let cases: [(&str, &mut Client, Option<&str>); 3] = [
        ("superseded", &mut first, Some("is unknown or superseded")),
        ("unknown", &mut stranger, Some("is unknown or superseded")),
        ("current", &mut second, None),
    ];
    for (case, client, refusal) in cases {
        let sealed = client.seal(2, &Command::Arm);
        let (query, outputs) = host.send(T0 + 2 * MS, sealed);
        let answer = client.open(&outputs, query, 2).expect("a reply");
        match (answer, refusal) {
            (Err(err), Some(refusal)) => {
                assert_eq!(err.status, CtlStatus::Unauthenticated, "{case}");
                assert!(err.message.contains(refusal), "{case}: {}", err.message);
                assert_eq!(labels(&outputs), [format!("reply {}", query.0)], "{case}");
            }
            (Ok(reply), None) => {
                reply.result.expect("armed");
            }
            (answer, _) => panic!("{case}: {answer:?}"),
        }
    }
}

#[test]
fn a_retried_request_is_answered_from_the_reply_cache_without_running_again() {
    let (mut host, _) = Host::new();
    let mut twin = host.attach(T0, "twin", Role::Observer);
    let first = host.call(T0, &mut twin, 2, Command::Arm);
    first.result.as_ref().expect("armed");
    host.call(T0, &mut twin, 3, Command::Disarm)
        .result
        .expect("disarmed");

    let sealed = twin.seal(2, &Command::Arm);
    let (query, outputs) = host.send(T0 + MS, sealed);
    assert_eq!(labels(&outputs), [format!("reply {}", query.0)]);
    let retried = twin
        .open(&outputs, query, 2)
        .expect("a reply")
        .expect("sealed");
    assert_eq!(retried, first, "the cached reply, sealed afresh");
    assert_eq!(host.state.authority.mode(), Mode::Disarmed);
}

#[test]
fn a_minting_grant_waits_for_the_robots_keys_and_a_retry_joins_it() {
    let (mut host, mut robot, mut controller, arm, binding) = armed();
    let sealed = controller.seal(4, &grant(arm, binding));
    let (first, outputs) = host.send(T0 + MS, sealed);
    assert!(reply_to(&outputs, first).is_none(), "deferred");
    assert!(
        !deliveries(&outputs, &robot.id).is_empty(),
        "the robot's keys go out"
    );
    assert_eq!(host.leases(), 0);

    let retry = controller.seal(4, &grant(arm, binding));
    let (second, joined) = host.send(T0 + 2 * MS, retry);
    assert!(reply_to(&joined, second).is_none(), "joined, not answered");

    let mut pending = outputs;
    let mut next = 3;
    let mut answered = None;
    for _ in 0..4 {
        let acked = host.ack(T0 + 3 * MS, &mut robot, &pending, &mut next);
        if let Some(outputs) = acked.iter().find(|o| reply_to(o, first).is_some()) {
            for query in [first, second] {
                let reply = controller
                    .open(outputs, query, 4)
                    .expect("answered")
                    .expect("sealed");
                reply.result.expect("granted");
                assert_eq!(reply.leases.len(), 1);
                assert_eq!(reply.leases[0].channel, arm);
                assert!(!reply.keys.is_empty(), "its keys in the reply");
                assert!(controller.link.keyring().holds(reply.leases[0].key_id));
            }
            answered = Some(labels(outputs));
            break;
        }
        pending = acked.into_iter().flatten().collect();
    }
    let answered = answered.expect("the grant resolved");
    let at = |label: &str| answered.iter().position(|l| l == label).expect(label);
    let reply = format!("reply {}", first.0);
    assert!(at("event LeaseGranted") < at("publish state"));
    assert!(at("publish state") < at(&reply));
    assert_eq!(at(&reply) + 1, at(&format!("reply {}", second.0)));
    assert_eq!(host.leases(), 1);
}

#[test]
fn a_lease_lapses_when_its_holders_heartbeats_stop_for_the_lease_grace() {
    let (mut host, _robot, controller) = leased();
    let last = T0 + 20 * MS;
    host.heartbeat(last, &controller);
    let mut now = T0;
    while now + TICK < last + GRACE {
        now += TICK;
        host.tick(now);
    }
    let cases = [(GRACE - 1, 1), (GRACE, 1), (GRACE + 1, 0)];
    for (after, leases) in cases {
        let outputs = host.tick(last + after);
        assert_eq!(host.leases(), leases, "{after} ns after its last heartbeat");
        let lapsed = labels(&outputs).contains(&"event LeaseEnded".to_string());
        assert_eq!(lapsed, leases == 0, "{after} ns after its last heartbeat");
    }
}

#[test]
fn after_a_gap_in_ticks_the_host_listens_for_a_lease_grace_before_it_judges() {
    let (mut host, _robot, controller) = leased();
    host.heartbeat(T0, &controller);
    host.tick(T0 + TICK);
    let back = T0 + 400 * MS;
    let cases = [
        (back, 1),
        (back + TICK, 1),
        (back + GRACE - 1, 1),
        (back + GRACE, 0),
    ];
    for (now, leases) in cases {
        let outputs = host.tick(now);
        assert_eq!(host.leases(), leases, "{} ns after the gap", now - back);
        assert!(state_published(&outputs), "{} ns after the gap", now - back);
    }
}

#[test]
fn a_held_lease_is_republished_every_quarter_of_the_lease_grace() {
    let (mut host, _robot, controller) = leased();
    let mut published = Vec::new();
    let mut now = T0;
    while now < T0 + 300 * MS {
        now += TICK;
        host.heartbeat(now, &controller);
        if state_published(&host.tick(now)) {
            published.push((now - T0) / MS);
        }
    }
    assert_eq!(published, [70, 140, 210, 280]);
    assert_eq!(host.leases(), 1);
}
