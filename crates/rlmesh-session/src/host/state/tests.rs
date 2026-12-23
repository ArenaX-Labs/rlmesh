use rlmesh_protocol::auth::{self, Attached, Credential, Link, ReplyOutcome};
use rlmesh_protocol::crypto::{RngError, StaticKeypair, signed};

use super::*;
use crate::wire::version::{FEATURES, SPEC_VERSION, VIEW_DEVICE};
use crate::wire::{
    ChannelId, Command, CtlReply, CtlStatus, Fingerprint, HandshakeRequest, Health, Mode,
    PriorityClass, Role, ViewReply, codec,
};

mod access;
mod ctl;
mod datagram;
mod grant;
mod handshake;
mod health;
mod publish;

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

/// The IO a decision waits on: what `keep` answers and was asked, and the datagram path's routes.
struct TestIo {
    keep: Result<String, String>,
    kept: Vec<String>,
    paths: Option<datagram::Fake>,
}

impl Default for TestIo {
    fn default() -> Self {
        Self {
            keep: Err("kept nowhere".into()),
            kept: Vec::new(),
            paths: None,
        }
    }
}

impl Io for TestIo {
    fn keep(&mut self, label: &str) -> Result<String, String> {
        self.kept.push(label.to_string());
        self.keep.clone()
    }

    fn paths(&mut self) -> Option<&mut dyn Paths> {
        self.paths.as_mut().map(|p| p as &mut dyn Paths)
    }
}

fn settings(seed: u64) -> Settings {
    Settings {
        kept: Kept::default(),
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
    io: TestIo,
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
        Self::with(settings(seed), seed)
    }

    fn configured(configure: impl FnOnce(&mut Settings)) -> Self {
        let mut config = settings(7);
        configure(&mut config);
        Self::with(config, 7).0
    }

    fn with(config: Settings, seed: u64) -> (Self, Vec<Output>) {
        let mut state = HostState::new(config, Box::new(Counter(seed)), T0).expect("a host");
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
            io: TestIo::default(),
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
        self.state.step(now, input, &mut self.io)
    }

    fn local(&self) -> Credential {
        self.state.config.identity.local_credential()
    }

    /// Msg 1 from `credential` as `name`, edited by `edit`: the host's answer, and its outputs.
    fn shake(
        &mut self,
        now: i64,
        name: &str,
        credential: &Credential,
        edit: impl FnOnce(&mut HandshakeRequest),
    ) -> (Result<Attached, CtlError>, Vec<Output>) {
        let id = ParticipantId::new(name).expect("id");
        let session = self.state.config.session.to_string();
        let (initiator, mut hello) = credential
            .start(&mut self.draws, "test", &session, self.instance, &id)
            .expect("msg 1");
        edit(&mut hello);
        let query = self.query();
        let outputs = self.step(
            now,
            Input::Handshake {
                query,
                payload: Some(codec::encode_handshake_request(&hello)),
            },
        );
        let answer = codec::decode_handshake_reply(reply_to(&outputs, query).expect("a reply"))
            .expect("decodes")
            .map(|msg2| auth::finish(initiator, &msg2).expect("msg 2"));
        (answer, outputs)
    }

    fn handshake(&mut self, now: i64, name: &str) -> (Client, Vec<Output>) {
        let credential = self.local();
        self.handshake_with(now, name, &credential)
    }

    fn handshake_with(
        &mut self,
        now: i64,
        name: &str,
        credential: &Credential,
    ) -> (Client, Vec<Output>) {
        let (attached, outputs) = self.shake(now, name, credential, |_| {});
        let client = self.client(name, attached.expect("accepted"));
        (client, outputs)
    }

    fn client(&self, name: &str, attached: Attached) -> Client {
        let id = ParticipantId::new(name).expect("id");
        Client {
            id: id.clone(),
            link: Link::new(id, attached),
            ctl: self.state.keys.ctl(),
        }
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
        self.call_with(now, client, request_id, command).0
    }

    fn call_with(
        &mut self,
        now: i64,
        client: &mut Client,
        request_id: u64,
        command: Command,
    ) -> (CtlReply, Vec<Output>) {
        let sealed = client.seal(request_id, &command);
        let (query, outputs) = self.send(now, sealed);
        let reply = client
            .open(&outputs, query, request_id)
            .expect("an answer")
            .expect("a sealed answer");
        (reply, outputs)
    }

    /// A call by a robot that asked for its device view: answered with its view.
    fn call_view(
        &mut self,
        now: i64,
        client: &mut Client,
        request_id: u64,
        command: Command,
    ) -> ViewReply {
        let sealed = client.seal(request_id, &command);
        let (query, outputs) = self.send(now, sealed);
        client
            .open_view(&outputs, query, request_id)
            .expect("a view answer")
    }

    fn attach(&mut self, now: i64, name: &str, role: Role) -> Client {
        let (mut client, _) = self.handshake(now, name);
        let reply = self.call(now, &mut client, 1, attach(name, role));
        reply.result.expect("attached");
        client
    }

    fn robot(&mut self, now: i64, name: &str, supports: &[&str], parts: &str) -> Client {
        let credential = self.local();
        self.robot_with(now, name, &credential, supports, parts)
    }

    fn robot_with(
        &mut self,
        now: i64,
        name: &str,
        credential: &Credential,
        supports: &[&str],
        parts: &str,
    ) -> Client {
        let (mut robot, _) = self.handshake_with(now, name, credential);
        let hello = attach_supporting(name, Role::Embodiment, supports);
        let declare = Command::DeclareParts {
            spec_version: SPEC_VERSION,
            robot_json: parts.into(),
            seal: Vec::new(),
        };
        if supports.contains(&VIEW_DEVICE) {
            self.call_view(now, &mut robot, 1, hello)
                .result
                .expect("attached");
            self.call_view(now, &mut robot, 2, declare)
                .result
                .expect("declared");
        } else {
            self.call(now, &mut robot, 1, hello)
                .result
                .expect("attached");
            self.call(now, &mut robot, 2, declare)
                .result
                .expect("declared");
        }
        robot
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
        let heartbeat = self.beat(now, client);
        self.step(
            now,
            Input::Heartbeat {
                from: client.id.clone(),
                heartbeat,
                t2_ns: now,
            },
        )
    }

    fn beat(&self, now: i64, client: &Client) -> Heartbeat {
        Heartbeat {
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
        }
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

    fn change(&mut self, now: i64, change: Change) -> (Result<(), String>, Vec<Output>) {
        let outputs = self.step(now, Input::Access(change));
        let applied = outputs
            .iter()
            .find_map(|o| match o {
                Output::Changed(applied) => {
                    Some(applied.as_ref().map(|_| ()).map_err(ToString::to_string))
                }
                _ => None,
            })
            .expect("a result");
        (applied, outputs)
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

    fn open_view(
        &mut self,
        outputs: &[Output],
        query: QueryId,
        request_id: u64,
    ) -> Option<ViewReply> {
        let mut reply = reply_to(outputs, query)?.to_vec();
        match self.link.reply_view(&self.ctl, &mut reply, request_id, 0) {
            Ok(ReplyOutcome::Answer(reply)) => Some(*reply),
            other => panic!("not a view answer: {other:?}"),
        }
    }
}

fn pid(name: &str) -> ParticipantId {
    ParticipantId::new(name).expect("id")
}

fn attach(name: &str, role: Role) -> Command {
    attach_supporting(name, role, &[])
}

fn attach_supporting(name: &str, role: Role, supports: &[&str]) -> Command {
    Command::Attach {
        name: name.into(),
        roles: vec![role],
        priority: match role {
            Role::Controller => PriorityClass::Model,
            _ => PriorityClass::Operator,
        },
        protocol_minor: 0,
        supports: supports.iter().map(ToString::to_string).collect(),
        requires: Vec::new(),
        workflow_edition: String::new(),
        estop: None,
    }
}

fn device(
    id: &str,
    seed: u64,
    access: crate::authority::DeviceAccess,
    identity: &HostIdentity,
) -> (Device, Credential) {
    let keypair = StaticKeypair::generate(&mut Counter(seed)).expect("key");
    let device = Device {
        id: id.into(),
        public: *keypair.public(),
        access,
    };
    (device, Credential::new(keypair, *identity.static_public()))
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

fn published<'a>(outputs: &'a [Output], topic: &Topic) -> Vec<&'a [u8]> {
    outputs
        .iter()
        .filter_map(|o| match o {
            Output::Publish { topic: t, payload } if t == topic => Some(payload.as_slice()),
            _ => None,
        })
        .collect()
}

fn state_published(outputs: &[Output]) -> bool {
    !published(outputs, &Topic::HostState).is_empty()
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
            Output::Peer(seal) => format!("peer {}", seal.participant()),
            Output::PeerGone { participant, .. } => format!("peer gone {participant}"),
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
    armed_on(Host::new().0, &[], ARM)
}

/// [`armed`] on `host`, its robot supporting `supports` with `parts`, the controller bound to
/// every commandable part: the first is returned.
fn armed_on(
    mut host: Host,
    supports: &[&str],
    parts: &str,
) -> (Host, Client, Client, ChannelId, Fingerprint) {
    let robot = host.robot(T0, "robot", supports, parts);
    let mut controller = host.attach(T0, "controller", Role::Controller);
    let commanded: Vec<ChannelId> = host
        .state
        .snapshot()
        .parts
        .iter()
        .filter(|p| p.command.is_some())
        .map(|p| p.channel)
        .collect();
    let binding = Fingerprint::from(7);
    host.call(T0, &mut controller, 2, bind(binding, commanded.clone()))
        .result
        .expect("bound");
    host.call(T0, &mut controller, 3, Command::Arm)
        .result
        .expect("armed");
    (host, robot, controller, commanded[0], binding)
}

fn bind(fingerprint: Fingerprint, channels: Vec<ChannelId>) -> Command {
    Command::DeclareBinding {
        fingerprint,
        revision: 0,
        table_json: "{}".into(),
        channels,
        replan_hz: 0.0,
        contracts: Vec::new(),
        grids: Vec::new(),
    }
}

fn grant(arm: ChannelId, binding: Fingerprint) -> Command {
    grant_of(vec![arm], binding)
}

fn grant_of(channels: Vec<ChannelId>, binding: Fingerprint) -> Command {
    Command::GrantLease {
        channels,
        release: Vec::new(),
        binding,
        ttl_ns: None,
    }
}

/// `armed`, with the controller's lease granted at `T0`: the host, the robot, the controller.
fn leased() -> (Host, Client, Client) {
    let (host, robot, controller, arm, binding) = armed();
    granted(host, robot, controller, arm, binding)
}

/// The controller's lease on `arm` granted at `T0`, its robot acknowledging its keys.
fn granted(
    mut host: Host,
    mut robot: Client,
    mut controller: Client,
    arm: ChannelId,
    binding: Fingerprint,
) -> (Host, Client, Client) {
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
            "peer operator",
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
fn a_lapsed_lease_leaves_its_holder_attached_and_the_session_armed_for_a_fresh_grant() {
    let (mut host, mut robot, mut controller) = leased();
    let token = host.state.snapshot().leases[0].token;
    let mut now = T0;
    while now <= T0 + GRACE {
        now += TICK;
        host.heartbeat(now, &robot);
        host.tick(now);
    }
    let state = host.state.snapshot();
    assert!(state.leases.is_empty());
    assert_eq!(state.mode, Mode::Armed);
    assert!(state.participant(&controller.id).is_some());

    let arm = state.parts[0].channel;
    let binding = state.bindings[0].fingerprint;
    let sealed = controller.seal(5, &grant(arm, binding));
    let (query, outputs) = host.send(now, sealed);
    let mut next = 50;
    let acked: Vec<Output> = host
        .ack(now, &mut robot, &outputs, &mut next)
        .into_iter()
        .flatten()
        .collect();
    let again = controller
        .open(&acked, query, 5)
        .expect("answered")
        .expect("sealed");
    again.result.expect("granted");
    assert_ne!(again.leases[0].token, token);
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

#[test]
fn the_history_store_is_told_every_parts_streams_and_bulk_ones_only_when_it_keeps_bulk() {
    const PARTS: &str = r#"{
      "arm": {"kind": "joints", "hz": 1000, "count": 6, "fields": ["pos"],
              "command": "position", "safe": "stop", "priority": "control", "group": "arm"},
      "cam": {"kind": "camera", "width": 8, "height": 8, "hz": 30, "priority": "bulk"}}"#;
    let cases = [
        ("no history", None, None),
        ("history", Some(false), Some(vec!["arm", "arm/_applied"])),
        (
            "history with bulk",
            Some(true),
            Some(vec!["arm", "arm/_applied", "cam"]),
        ),
    ];
    for (case, history, expected) in cases {
        let mut host = Host::configured(|c| c.history = history);
        let (mut robot, _) = host.handshake(T0, "robot");
        host.call(T0, &mut robot, 1, attach("robot", Role::Embodiment))
            .result
            .expect("attached");
        let declare = Command::DeclareParts {
            spec_version: SPEC_VERSION,
            robot_json: PARTS.into(),
            seal: Vec::new(),
        };
        let (_, outputs) = host.call_with(T0, &mut robot, 2, declare);
        let wanted = outputs.iter().find_map(|o| match o {
            Output::HistoryWanted(wanted) => Some(
                wanted
                    .keys()
                    .map(|(owner, path)| {
                        assert_eq!(owner, &robot.id, "{case}");
                        path.clone()
                    })
                    .collect::<Vec<_>>(),
            ),
            _ => None,
        });
        let expected = expected.map(|paths| paths.iter().map(ToString::to_string).collect());
        assert_eq!(wanted, expected, "{case}");
    }
}
