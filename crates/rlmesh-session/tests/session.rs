use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use bytes::Bytes;
use rlmesh_session::auth::{
    self, Credential, Device, HostIdentity, LOCAL_DEVICE, Link, Pin, ReplyOutcome,
};
use rlmesh_session::authority::DeviceAccess;
use rlmesh_session::crypto::sealed::Header;
use rlmesh_session::crypto::{
    IkResponder, Key, Kind, KindSet, Rng, RngError, SealSender, Security, SignedKind, SignedSender,
    StaticKeypair, handshake, signed,
};
use rlmesh_session::media::{Offer, decode_image, encode_jpeg, synthetic_frame};
use rlmesh_session::participant::{query_authority, wait_for_host};
#[cfg(feature = "fleet")]
use rlmesh_session::scene::Scene;
use rlmesh_session::spec::{ControllerSpec, RunOptions};
use rlmesh_session::transport::open_local_listener;
use rlmesh_session::wire::codec;
use rlmesh_session::wire::version::{VIEW_DEVICE, WIRE_REVISION, host_revision_mismatch};
use rlmesh_session::wire::{
    AuthoritySnapshot, AuthorityView, ChannelId, ClockMode, Command, ContractMode, CtlError,
    CtlReply, CtlStatus, Encoding, Epoch, EstopSignal, FenceError, Fingerprint, HandshakeAccept,
    HandshakeRequest, HistoryQuery, LastStop, Mode, ParticipantId, Plan, PriorityClass, Reason,
    ReasonCode, Request, Role, Sample, SessionId, SessionKeys, TenantId, ViewReply, VirtualTick,
    Watermark,
};
use rlmesh_session::{
    AuthorityEvent, ChunkDraft, HostConfig, MonotonicClock, Participant, ParticipantConfig,
    SessionError, SessionHost, SubscribeOptions, TrafficClass, Transport, TransportConfig,
    VirtualConfig,
};
use zenoh::query::ConsolidationMode;

const WAIT: Duration = Duration::from_secs(5);
const GRACE: Duration = Duration::from_millis(300);
const FT_MAX_AGE: Duration = Duration::from_millis(40);

fn robot_map(camera: &str) -> String {
    format!(
        r#"{{
        "arm": {{"kind": "joints", "hz": 1000, "count": 6, "fields": ["pos"],
                "command": "position", "safe": "stop", "priority": "control", "group": "arm"}},
        "arm/tcp": {{"kind": "x/tcp", "hz": 1000, "fields": {{"dpos": ["float32", [3]]}},
                    "command": "delta", "safe": "stop", "group": "arm"}},
        "ft": {{"kind": "x/ft", "hz": 1000, "fields": {{"wrench": ["float32", [18]]}},
               "priority": "realtime", "max_age_ms": 40}},
        "wrist/cam": {{"kind": "camera", "hz": 30, {camera}}}
    }}"#
    )
}

fn raw_camera() -> String {
    robot_map(r#""width": 8, "height": 8"#)
}

fn ft_payload(value: f32) -> Bytes {
    Bytes::from(
        std::iter::repeat_n(value.to_le_bytes(), 18)
            .flatten()
            .collect::<Vec<u8>>(),
    )
}

fn robot_id() -> ParticipantId {
    ParticipantId::new("robot").expect("id")
}

fn fingerprint_of(p: &Participant, revision: u64) -> Fingerprint {
    let id = p
        .id()
        .as_str()
        .bytes()
        .fold(0_u64, |h, b| h.wrapping_mul(31).wrapping_add(u64::from(b)));
    Fingerprint::from(id.wrapping_add(revision))
}

struct World {
    anchor: Instant,
    base: std::net::SocketAddr,
    tenant: TenantId,
    session: SessionId,
    host: SessionHost,
}

impl World {
    async fn start() -> Self {
        Self::start_with(|_| {}).await
    }

    async fn start_with(configure: impl FnOnce(&mut HostConfig)) -> Self {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(
                tracing_subscriber::EnvFilter::try_from_default_env()
                    .unwrap_or_else(|_| "warn".into()),
            )
            .with_test_writer()
            .try_init();
        let anchor = Instant::now();
        let (transport, base) = open_local_listener("127.0.0.1".parse().expect("ip"))
            .await
            .expect("host transport");
        let tenant = TenantId::new("test").expect("tenant");
        let session = SessionId::new();
        let mut config = HostConfig::new(tenant.clone(), session);
        config.clock = MonotonicClock::with_anchor(anchor, 0).shared();
        config.lease_grace = GRACE;
        config.health_log = Some(Duration::from_millis(100));
        configure(&mut config);
        let host = SessionHost::start(transport, config).await.expect("host");
        Self {
            anchor,
            base,
            tenant,
            session,
            host,
        }
    }

    async fn transport(&self) -> Transport {
        Transport::open(&TransportConfig::per_class_tcp(self.base))
            .await
            .expect("participant transport")
    }

    fn config(
        &self,
        id: &str,
        roles: Vec<Role>,
        priority: PriorityClass,
        shift_ns: i64,
    ) -> ParticipantConfig {
        let mut config = ParticipantConfig::new(
            self.tenant.clone(),
            self.session,
            ParticipantId::new(id).expect("id"),
            roles,
            priority,
        );
        config.clock = MonotonicClock::with_anchor(self.anchor, shift_ns).shared();
        config.heartbeat_period = Duration::from_millis(20);
        config.credential = Some(self.host.credential());
        config
    }

    async fn join(
        &self,
        id: &str,
        roles: Vec<Role>,
        priority: PriorityClass,
        shift_ns: i64,
    ) -> Participant {
        Participant::attach(
            self.transport().await,
            self.config(id, roles, priority, shift_ns),
        )
        .await
        .expect("attach")
    }

    async fn robot(&self) -> Participant {
        let robot = self
            .join("robot", vec![Role::Embodiment], PriorityClass::Scripted, 0)
            .await;
        robot.declare_parts(&raw_camera()).await.expect("declare");
        robot
    }

    async fn controller(&self, id: &str, priority: PriorityClass) -> Participant {
        let p = self.join(id, vec![Role::Controller], priority, 0).await;
        let view = p
            .wait_for("the robot's parts", WAIT, |s| {
                s.part_at(&robot_id(), "arm").is_some()
            })
            .await
            .expect("parts");
        let channels = view
            .parts
            .iter()
            .filter(|part| part.command.is_some())
            .map(|part| part.channel)
            .collect();
        p.declare_binding(fingerprint_of(&p, 0), "{}", channels, 0.0)
            .await
            .expect("bind");
        p
    }

    async fn model_controller(&self) -> Participant {
        self.controller("controller", PriorityClass::Model).await
    }

    async fn operator(&self) -> Participant {
        self.controller("operator", PriorityClass::Operator).await
    }
}

fn channel(p: &Participant, path: &str) -> ChannelId {
    p.part(&robot_id(), path).expect(path).channel
}

async fn arm_seen_by(by: &Participant, others: &[&Participant]) {
    let armed = by.arm().await.expect("arm");
    for p in others {
        p.wait_for("the armed epoch", WAIT, |s| s.epoch >= armed.epoch)
            .await
            .expect("view");
    }
}

fn status(err: SessionError) -> CtlStatus {
    match err {
        SessionError::Rejected(err) | SessionError::Unverified(err) => err.status,
        other => panic!("expected a refusal, got {other}"),
    }
}

async fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
    let started = Instant::now();
    while !done() {
        assert!(started.elapsed() < WAIT, "timed out waiting for {what}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

struct Os;

impl Rng for Os {
    fn fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), RngError> {
        use rand::TryRng;
        rand::rngs::SysRng
            .try_fill_bytes(dest)
            .map_err(|_| RngError)
    }
}

async fn ask(transport: &Transport, key: &str, payload: Option<Vec<u8>>) -> Vec<u8> {
    let mut get = transport.control().get(key).timeout(WAIT);
    if let Some(payload) = payload {
        get = get.payload(payload);
    }
    let reply = get
        .await
        .expect("query")
        .recv_async()
        .await
        .expect("a reply");
    reply
        .result()
        .expect("an ok reply")
        .payload()
        .to_bytes()
        .into_owned()
}

async fn replies(transport: &Transport, key: &str, payload: Vec<u8>) -> Vec<Vec<u8>> {
    let replies = transport
        .session(TrafficClass::Data)
        .get(key)
        .payload(payload)
        .timeout(Duration::from_secs(1))
        .await
        .expect("query");
    let mut out = Vec::new();
    while let Ok(reply) = replies.recv_async().await {
        if let Ok(sample) = reply.result() {
            out.push(sample.payload().to_bytes().into_owned());
        }
    }
    out
}

struct Raw {
    transport: Transport,
    ctl: String,
    link: Link,
    generation: u32,
}

impl World {
    async fn handshake(&self, id: &str, credential: &Credential) -> Result<Raw, CtlStatus> {
        self.handshake_on(id, credential, WIRE_REVISION)
            .await
            .map_err(|refusal| refusal.status)
    }

    async fn handshake_on(
        &self,
        id: &str,
        credential: &Credential,
        wire_revision: u32,
    ) -> Result<Raw, CtlError> {
        let transport = self.transport().await;
        let keys = self.host.keys();
        wait_for_host(&transport, keys, WAIT).await.expect("host");
        let state = ask(&transport, &keys.host_state(), None).await;
        let instance = signed::peek(&state).expect("signed").header.host_instance;
        let id = ParticipantId::new(id).expect("id");
        let (initiator, hello) = credential
            .start(
                &mut Os,
                self.tenant.as_str(),
                &self.session.to_string(),
                instance,
                &id,
            )
            .expect("msg 1");
        let hello = HandshakeRequest {
            wire_revision,
            ..hello
        };
        let reply = ask(
            &transport,
            &keys.handshake(),
            Some(codec::encode_handshake_request(&hello)),
        )
        .await;
        let msg2 = codec::decode_handshake_reply(&reply).expect("decode")?;
        let attached = auth::finish(initiator, &msg2).expect("msg 2");
        Ok(Raw {
            transport,
            ctl: keys.ctl(),
            generation: attached.accept.generation,
            link: Link::new(id, attached),
        })
    }

    async fn raw(&self, id: &str, role: Role) -> Raw {
        let mut raw = self
            .handshake(id, &self.host.credential())
            .await
            .expect("handshake");
        let reply = raw.call(1, attach(id, role)).await;
        reply.result.expect("attached");
        raw
    }
}

fn attach(name: &str, role: Role) -> Command {
    Command::Attach {
        name: name.into(),
        roles: vec![role],
        priority: PriorityClass::Operator,
        protocol_minor: 0,
        supports: Vec::new(),
        requires: Vec::new(),
        workflow_edition: String::new(),
        estop: None,
    }
}

impl Raw {
    fn seal(&mut self, request_id: u64, command: Command) -> Vec<u8> {
        self.link
            .resend(&self.ctl, request_id, None, &command)
            .expect("seal")
    }

    async fn send(&mut self, request_id: u64, sealed: Vec<u8>) -> Result<CtlReply, CtlError> {
        let mut reply = ask(&self.transport, &self.ctl, Some(sealed)).await;
        match self.link.reply(&self.ctl, &mut reply, request_id, 0) {
            Ok(ReplyOutcome::Answer(reply)) => Ok(*reply),
            Ok(ReplyOutcome::Hint(refusal)) => Err(refusal),
            other => panic!("not an answer: {other:?}"),
        }
    }

    async fn call(&mut self, request_id: u64, command: Command) -> CtlReply {
        let sealed = self.seal(request_id, command);
        self.send(request_id, sealed).await.expect("an answer")
    }

    async fn call_view(&mut self, request_id: u64, command: Command) -> ViewReply {
        let sealed = self.seal(request_id, command);
        let mut reply = ask(&self.transport, &self.ctl, Some(sealed)).await;
        match self.link.reply_view(&self.ctl, &mut reply, request_id, 0) {
            Ok(ReplyOutcome::Answer(reply)) => *reply,
            other => panic!("not an answer: {other:?}"),
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn attach_arm_and_grant_a_lease() {
    let world = World::start().await;
    let robot = world.robot().await;
    let controller = world.model_controller().await;
    let arm = channel(&controller, "arm");

    let roster = world.host.snapshot().roster;
    assert_eq!(roster.len(), 2);
    assert_eq!(controller.authority().expect("view").mode, Mode::Disarmed);

    let armed = controller.arm().await.expect("arm");
    assert_eq!((armed.mode, armed.epoch), (Mode::Armed, Epoch(2)));
    let lease = controller.grant_lease(arm, None).await.expect("grant");
    assert_eq!(lease.holder, *controller.id());
    assert_eq!(lease.binding, fingerprint_of(&controller, 0));

    let view = robot
        .wait_for("lease visible to the robot", WAIT, |s| {
            s.lease(arm).is_some()
        })
        .await
        .expect("update");
    assert_eq!(view.mode, Mode::Active);
    view.check_fence(arm, lease.token, view.epoch)
        .expect("fence");

    assert_eq!(
        status(robot.grant_lease(arm, None).await.expect_err("refused")),
        CtlStatus::Forbidden
    );
    controller.release_lease(&lease).await.expect("release");
    assert_eq!(world.host.snapshot().mode, Mode::Armed);
    controller.detach().await.expect("detach");
    robot.close().await;
    world.host.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn operator_preempts_the_model_and_fences_its_token() {
    let world = World::start().await;
    let robot = world.robot().await;
    let controller = world.model_controller().await;
    let operator = world.operator().await;
    let arm = channel(&controller, "arm");

    arm_seen_by(&operator, &[&controller]).await;
    let model = controller.grant_lease(arm, None).await.expect("model");
    let human = operator.grant_lease(arm, None).await.expect("preempt");
    assert!(human.token > model.token, "preemption bumps the token");

    let view = robot
        .wait_for("operator holds the lease", WAIT, |s| {
            s.lease(arm).is_some_and(|l| l.holder == *operator.id())
        })
        .await
        .expect("update");
    assert_eq!(
        view.check_fence(arm, model.token, view.epoch),
        Err(FenceError::StaleToken {
            channel: arm,
            current: human.token,
            got: model.token
        })
    );
    view.check_fence(arm, human.token, view.epoch)
        .expect("new token");

    assert_eq!(
        status(controller.release_lease(&model).await.expect_err("refused")),
        CtlStatus::StaleToken
    );
    assert_eq!(
        status(controller.grant_lease(arm, None).await.expect_err("busy")),
        CtlStatus::LeaseBusy
    );
    controller
        .wait_for("model sees the handoff", WAIT, |s| {
            s.lease(arm).is_some_and(|l| l.token == human.token)
        })
        .await
        .expect("model view");

    operator.release_lease(&human).await.expect("release");
    let again = controller.grant_lease(arm, None).await.expect("again");
    assert!(again.token > human.token);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_rebinding_reissues_the_lease_under_a_fresh_token() {
    let world = World::start().await;
    let robot = world.robot().await;
    let controller = world.model_controller().await;
    let arm = channel(&controller, "arm");
    controller.arm().await.expect("arm");
    let lease = controller.grant_lease(arm, None).await.expect("grant");

    let view = controller
        .declare_binding(
            fingerprint_of(&controller, 1),
            r#"{"rev": 2}"#,
            vec![arm],
            0.0,
        )
        .await
        .expect("rebind");
    let rebound = view.lease(arm).expect("kept").clone();
    assert!(rebound.token > lease.token, "a fresh token");
    assert_eq!(rebound.binding, fingerprint_of(&controller, 1));
    assert_eq!(view.mode, Mode::Active, "mode unchanged");
    let robot_view = robot
        .wait_for("the robot sees the new token", WAIT, |s| {
            s.lease(arm).is_some_and(|l| l.token == rebound.token)
        })
        .await
        .expect("view");
    assert!(matches!(
        robot_view.check_fence(arm, lease.token, robot_view.epoch),
        Err(FenceError::StaleToken { .. })
    ));
    assert_eq!(
        robot_view
            .binding(controller.id())
            .map(|b| b.table_json.as_str()),
        Some(r#"{"rev": 2}"#)
    );
    let renewed = controller.grant_lease(arm, None).await.expect("renew");
    assert_eq!(renewed.token, rebound.token);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_command_group_holds_one_member_and_switches_atomically() {
    let world = World::start().await;
    let _robot = world.robot().await;
    let controller = world.model_controller().await;
    let operator = world.operator().await;
    let (arm, tcp) = (channel(&controller, "arm"), channel(&controller, "arm/tcp"));
    arm_seen_by(&operator, &[&controller]).await;
    let joint = controller.grant_lease(arm, None).await.expect("arm");
    assert_eq!(
        status(controller.grant_lease(tcp, None).await.expect_err("busy")),
        CtlStatus::GroupBusy
    );
    assert_eq!(
        status(
            controller
                .grant_leases(vec![arm, tcp], Vec::new(), None)
                .await
                .expect_err("both")
        ),
        CtlStatus::InvalidRequest
    );
    let switched = controller
        .grant_leases(vec![tcp], vec![arm], None)
        .await
        .expect("switch");
    assert!(switched[0].token > joint.token);
    let view = controller.authority().expect("view");
    assert!(view.lease(arm).is_none() && view.lease(tcp).is_some());
    let revision = view.revision;
    operator.grant_lease(arm, None).await.expect("preempt");
    let view = operator.authority().expect("view");
    assert_eq!(view.revision, revision + 1);
    assert!(view.lease(tcp).is_none());
}

#[tokio::test(flavor = "multi_thread")]
async fn heartbeat_loss_lapses_the_lease_alone() {
    let world = World::start().await;
    let robot = world.robot().await;
    let controller = world.model_controller().await;
    let arm = channel(&controller, "arm");
    controller.arm().await.expect("arm");
    let lease = controller.grant_lease(arm, None).await.expect("grant");

    tokio::time::sleep(GRACE * 3).await;
    assert_eq!(world.host.snapshot().mode, Mode::Active);

    let stopped = Instant::now();
    controller.set_heartbeats_enabled(false);
    let view = robot
        .wait_for("the lease lapses", WAIT, |s| s.leases.is_empty())
        .await
        .expect("lapse");
    let elapsed = stopped.elapsed();
    assert_eq!(view.mode, Mode::Armed);
    assert!(elapsed >= GRACE - Duration::from_millis(30), "{elapsed:?}");
    assert!(elapsed < GRACE * 3, "lapse took {elapsed:?}");

    assert!(view.participant(controller.id()).is_some());
    controller.set_heartbeats_enabled(true);
    let again = controller.grant_lease(arm, None).await.expect("grant");
    assert_ne!(again.token, lease.token);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_vanished_holder_ends_its_lease_alone() {
    let world = World::start().await;
    let robot = world.robot().await;
    let controller = world.model_controller().await;
    let arm = channel(&controller, "arm");
    controller.arm().await.expect("arm");
    let lease = controller.grant_lease(arm, None).await.expect("grant");

    let gone = Instant::now();
    let id = controller.id().clone();
    let mut events = world.host.events();
    let transport = controller.transport().clone();
    drop(controller);
    transport.close().await.expect("close");
    let view = robot
        .wait_for("the holder gone", WAIT, |s| {
            s.leases.is_empty() && s.participant(&id).is_none()
        })
        .await
        .expect("gone");
    assert_eq!(view.mode, Mode::Armed);
    assert!(!view.ended.iter().any(|e| e.lease.holder == id));
    let code = loop {
        match events.try_recv().expect("the lease's end was told") {
            AuthorityEvent::HolderLost { holder, code, .. } if holder == id => break code,
            AuthorityEvent::LeaseEnded {
                lease: ended,
                reason,
                ..
            } if ended.token == lease.token => {
                break reason.code;
            }
            _ => {}
        }
    };
    assert!(
        matches!(code, ReasonCode::HeartbeatLapse | ReasonCode::HolderLost),
        "{code:?}"
    );
    tracing::info!("holder loss in {:?}", gone.elapsed());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_lost_robot_stays_in_the_roster_and_a_lost_host_is_reported() {
    let world = World::start().await;
    let robot = world.robot().await;
    let controller = world.model_controller().await;
    let arm = channel(&controller, "arm");
    controller.arm().await.expect("arm");
    let lease = controller.grant_lease(arm, None).await.expect("grant");

    let id = robot.id().clone();
    let transport = robot.transport().clone();
    drop(robot);
    transport.close().await.expect("close");
    let view = controller
        .wait_for("the robot lost", WAIT, |s| {
            s.participant(&id).is_some_and(|p| !p.present)
        })
        .await
        .expect("lost");
    assert_eq!(view.mode, Mode::Armed);
    let entry = view.participant(&id).expect("kept in the roster");
    assert!(!entry.present);
    assert_eq!(
        entry.left.as_ref().map(|r| r.code),
        Some(ReasonCode::RobotLost)
    );
    assert!(view.part_at(&id, "arm").is_some(), "its parts remain");
    assert!(
        view.ended
            .iter()
            .any(|e| { e.lease.token == lease.token && e.reason.code == ReasonCode::RobotLost })
    );

    assert!(controller.host_lost().is_none());
    world.host.shutdown().await;
    wait_until("HOST_LOST", || controller.host_lost().is_some()).await;
    assert_eq!(
        controller.host_lost().map(|r| r.code),
        Some(ReasonCode::HostLost)
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn estop_latches_until_a_local_clear_then_disarm_and_arm() {
    let world = World::start().await;
    let robot = world.robot().await;
    let controller = world.model_controller().await;
    let operator = world.operator().await;
    let arm = channel(&controller, "arm");
    arm_seen_by(&operator, &[&controller]).await;
    controller.grant_lease(arm, None).await.expect("grant");

    let key = world.host.keys().estop(controller.id());
    let signal = codec::encode_estop_signal(&EstopSignal {
        reason: "forged".into(),
        sent_ns: 0,
    });
    for key_id in [1, 9_999] {
        let mut forger = SealSender::new(
            key_id,
            Key::from_bytes([7; 32]),
            KindSet::ALL,
            Security::Mac,
        );
        let sealed = forger.seal(Kind::EstopSignal, &key, &signal).expect("seal");
        let put = operator.transport().control().put(&key, sealed).await;
        put.expect("put");
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!robot.estop_latched(), "never latched");

    controller.estop("test button").await.expect("estop");
    wait_until("the robot latched the signal", || robot.estop_latched()).await;
    let latch = robot.local_estop().expect("latched");
    assert_eq!(
        (latch.code, latch.by.as_str()),
        (ReasonCode::EstopSignal, "controller")
    );
    let stopped = operator
        .wait_for("ESTOP", WAIT, |s| s.mode == Mode::Estop && s.estop_latched)
        .await
        .expect("the host latched");
    assert!(stopped.leases.is_empty());
    assert_eq!(stopped.mode_reason.by, "controller");
    assert_eq!(
        stopped.mode_reason.verified,
        stopped.mode_reason.code == ReasonCode::EstopRemote
    );

    for refused in [operator.arm().await, operator.disarm().await] {
        assert_eq!(
            status(refused.expect_err("latched")),
            CtlStatus::EstopLatched
        );
    }
    assert_eq!(
        status(controller.grant_lease(arm, None).await.expect_err("estop")),
        CtlStatus::EstopLatched
    );
    assert_eq!(
        status(operator.clear().await.expect_err("not local")),
        CtlStatus::Forbidden
    );

    robot.clear_estop();
    let cleared = operator
        .wait_for("the local clear", WAIT, |s| !s.estop_latched)
        .await
        .expect("cleared");
    assert_eq!(cleared.mode, Mode::Estop);
    operator.disarm().await.expect("disarm");
    let armed = operator.arm().await.expect("arm");
    assert_eq!(armed.mode, Mode::Armed);
    assert_eq!(armed.epoch, stopped.epoch.next());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_late_observer_gets_the_snapshot_by_query() {
    let world = World::start().await;
    let _robot = world.robot().await;
    let controller = world.model_controller().await;
    let arm = channel(&controller, "arm");
    controller.arm().await.expect("arm");
    let lease = controller.grant_lease(arm, None).await.expect("grant");

    let transport = world.transport().await;
    let started = Instant::now();
    wait_for_host(&transport, world.host.keys(), WAIT)
        .await
        .expect("host present");
    let snapshot = query_authority(&transport, world.host.keys(), WAIT)
        .await
        .expect("query");
    tracing::info!("late join to snapshot in {:?}", started.elapsed());
    let host = world.host.snapshot();
    assert_eq!(
        (snapshot.epoch, snapshot.revision, snapshot.mode),
        (host.epoch, host.revision, host.mode)
    );
    assert_eq!(snapshot.lease(arm).map(|l| l.token), Some(lease.token));

    let viewer = world
        .join("twin", vec![Role::Observer], PriorityClass::Scripted, 0)
        .await;
    assert_eq!(
        viewer
            .authority()
            .expect("view")
            .lease(arm)
            .map(|l| l.token),
        Some(lease.token)
    );
    assert_eq!(
        status(viewer.grant_lease(arm, None).await.expect_err("observer")),
        CtlStatus::Forbidden
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_state_too_large_for_a_board_is_followed_by_its_header_alone() {
    let world = World::start().await;
    let controller = world
        .join(
            "controller",
            vec![Role::Controller],
            PriorityClass::Model,
            0,
        )
        .await;
    let transport = world.transport().await;
    let key = world.host.keys().host_state();
    let all = |consolidation| {
        let (control, key) = (transport.control().clone(), key.clone());
        async move {
            let replies = control
                .get(key)
                .consolidation(consolidation)
                .timeout(WAIT)
                .await
                .expect("query");
            let mut out = Vec::new();
            while let Ok(reply) = replies.recv_async().await {
                out.push(
                    reply
                        .result()
                        .expect("ok")
                        .payload()
                        .to_bytes()
                        .into_owned(),
                );
            }
            out
        }
    };
    let small = all(ConsolidationMode::None).await;
    assert_eq!(small.len(), 1);
    assert!(small[0].len() < 2048, "{} bytes", small[0].len());

    let table = format!(r#"{{"note": "{}"}}"#, "x".repeat(4096));
    controller
        .declare_binding(Fingerprint::from(7), &table, Vec::new(), 0.0)
        .await
        .expect("binding");
    let both = all(ConsolidationMode::None).await;
    assert_eq!(both.len(), 2, "the state, then its header");
    let (state, header) = (
        signed::peek(&both[0]).expect("signed"),
        signed::peek(&both[1]).expect("signed"),
    );
    assert!(both[0].len() > 4096);
    let decoded = codec::decode_state(state.body).expect("the full state");
    assert!(decoded.bindings.iter().any(|b| b.table_json == table));
    assert!(
        header.body.is_empty() && both[1].len() < 128,
        "{} bytes",
        both[1].len()
    );
    assert_eq!(header.header.kind, signed::SignedKind::AuthorityState);
    assert_eq!(header.header.host_instance, state.header.host_instance);
    assert!(
        codec::decode_state(header.body).is_err(),
        "a header alone is no state to anyone who reads one"
    );
    let latest = all(ConsolidationMode::Latest).await;
    assert_eq!(latest.len(), 1);
    let kept = codec::decode_state(signed::peek(&latest[0]).expect("signed").body);
    assert!(kept.is_ok_and(|s| s.bindings.iter().any(|b| b.table_json == table)));
    let fetched = controller.fetch_authority().await.expect("fetched");
    assert!(fetched.bindings.iter().any(|b| b.table_json == table));
    let queried = query_authority(&transport, world.host.keys(), WAIT)
        .await
        .expect("queried");
    assert!(queried.bindings.iter().any(|b| b.table_json == table));
}

#[tokio::test(flavor = "multi_thread")]
async fn heartbeats_estimate_each_participants_clock_offset_within_bound() {
    let world = World::start().await;
    let ahead = world
        .join(
            "ahead",
            vec![Role::Embodiment],
            PriorityClass::Scripted,
            5_000_000_000,
        )
        .await;
    let behind = world
        .join(
            "behind",
            vec![Role::Controller],
            PriorityClass::Model,
            -2_500_000_000,
        )
        .await;

    for (participant, true_offset) in [(&ahead, -5_000_000_000_i64), (&behind, 2_500_000_000)] {
        let snapshot = participant
            .wait_for("clock mapping", WAIT, |s| {
                s.clock(participant.id()).is_some()
            })
            .await
            .expect("mapping");
        let mapping = snapshot.clock(participant.id()).expect("mapping").clone();
        let error = (mapping.offset_ns - true_offset).unsigned_abs();
        assert!(
            error <= mapping.error_ns,
            "{}: |{} - {true_offset}| > {}",
            participant.id(),
            mapping.offset_ns,
            mapping.error_ns
        );
        assert!(
            mapping.error_ns < 50_000_000,
            "localhost bound should be well under 50 ms: {mapping:?}"
        );
        let (session_ns, _) = mapping.to_session_ns(0);
        assert!((session_ns - true_offset).unsigned_abs() <= mapping.error_ns);
        let local = participant.clock().now_ns();
        assert!(
            (participant.to_session_ns(local) - (local + true_offset)).unsigned_abs()
                <= mapping.error_ns
        );
    }

    let mut health = world.host.watch_health();
    let rows = tokio::time::timeout(
        WAIT,
        health.wait_for(|rows| {
            rows.len() == 2 && rows.iter().all(|r| r.rtt_ns.is_some() && r.heartbeats > 5)
        }),
    )
    .await
    .expect("health in time")
    .expect("health")
    .clone();
    for row in rows {
        tracing::info!("{row}");
        assert!(row.heartbeat_gap_max_ns > 0);
        assert!(row.offset.is_some());
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn parts_are_declared_through_the_host_and_late_joiners_see_them() {
    let world = World::start().await;
    let robot = world.robot().await;
    let revision = world.host.snapshot().revision;
    robot.declare_parts(&raw_camera()).await.expect("redeclare");
    assert_eq!(world.host.snapshot().revision, revision);

    let twin = world
        .join("twin", vec![Role::Observer], PriorityClass::Scripted, 0)
        .await;
    let view = twin.authority().expect("view");
    assert_eq!(view.parts.len(), 4);
    let ft = view.part_at(&robot_id(), "ft").expect("ft");
    assert_eq!(ft.owner, robot_id());
    assert_eq!(ft.max_age, Some(FT_MAX_AGE));
    assert_eq!(ft.stream().expect("stream").layout.stride(), Some(72));
    let arm = view.part_at(&robot_id(), "arm").expect("arm");
    assert!(
        arm.applied_channel.is_some(),
        "commandable: an applied stream"
    );

    assert_eq!(
        status(
            twin.declare_parts(&raw_camera())
                .await
                .expect_err("observer")
        ),
        CtlStatus::Forbidden
    );
    let err = robot
        .declare_parts(r#"{"ft": {"kind": "x/ft", "hz": 1000, "fields": {"w": ["float32", [6]]}, "colour": 1}}"#)
        .await
        .expect_err("unknown key");
    assert!(err.to_string().contains("ft"), "{err}");
    assert_eq!(
        status(
            robot
                .declare_parts(
                    r#"{"arm": {"kind": "joints", "names": ["a"], "hz": 500,
                        "command": "position", "safe": "stop", "merge": "blend"}}"#
                )
                .await
                .expect_err("a merge policy that is Later")
        ),
        CtlStatus::Unsupported
    );

    let controller = world.model_controller().await;
    controller.arm().await.expect("arm");
    assert_eq!(
        status(
            controller
                .grant_lease(ft.channel, None)
                .await
                .expect_err("sensor")
        ),
        CtlStatus::InvalidRequest
    );
    let unbound = world
        .join("unbound", vec![Role::Controller], PriorityClass::Model, 0)
        .await;
    unbound
        .wait_for("armed", WAIT, |s| s.mode == Mode::Armed)
        .await
        .expect("view");
    assert_eq!(
        status(
            unbound
                .grant_lease(arm.channel, None)
                .await
                .expect_err("no binding")
        ),
        CtlStatus::NotBound
    );

    robot.detach().await.expect("detach");
    twin.wait_for("parts removed", WAIT, |s| s.parts.is_empty())
        .await
        .expect("removed");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_participant_requiring_a_feature_the_session_lacks_is_refused() {
    let world = World::start().await;
    let mut config = world.config("future", vec![Role::Controller], PriorityClass::Model, 0);
    config.requires = vec!["merge.blend".into()];
    let err = Participant::attach(world.transport().await, config)
        .await
        .err()
        .expect("refused");
    assert_eq!(status(err), CtlStatus::Incompatible);
    assert!(world.host.snapshot().roster.is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_second_participant_under_a_live_id_is_refused_until_the_first_leaves() {
    let world = World::start().await;
    let first = world
        .join("robot", vec![Role::Embodiment], PriorityClass::Scripted, 0)
        .await;
    let config = || world.config("robot", vec![Role::Embodiment], PriorityClass::Scripted, 0);
    let err = Participant::attach(world.transport().await, config())
        .await
        .err()
        .expect("refused");
    assert!(
        err.to_string()
            .contains("participant robot is already in this session"),
        "{err}"
    );
    first.close().await;
    Participant::attach(world.transport().await, config())
        .await
        .expect("the id is free again");
}

const WINDOWED: &str = r#"{
    "hz": 50,
    "inputs": {"ft": {"kind": "x/ft", "at": "ft", "fields": {"wrench": ["float32", [18]]},
                      "history": 10}},
    "actions": {"arm": {"kind": "joints", "at": "arm", "hz": 100, "chunk": 5}}
}"#;

#[tokio::test(flavor = "multi_thread")]
async fn a_bound_controller_waits_for_its_streams_plans_and_receives_every_window_sample() {
    let world = World::start().await;
    let robot = world.robot().await;
    let controller = world
        .join(
            "controller",
            vec![Role::Controller],
            PriorityClass::Model,
            0,
        )
        .await;
    controller
        .wait_for("the robot's parts", WAIT, |s| {
            s.part_at(&robot_id(), "ft").is_some()
        })
        .await
        .expect("parts");
    let binding = controller
        .bind(
            &ControllerSpec::parse(WINDOWED).expect("controller"),
            &RunOptions::named("windowed"),
        )
        .expect("bound");
    let ft_channel = channel(&controller, "ft");
    assert_eq!(binding.contracts[0].mode, ContractMode::History);
    controller.declare_bound(&binding).await.expect("declare");
    arm_seen_by(&controller, &[&robot]).await;
    let arm = channel(&controller, "arm");

    let err = controller
        .grant_lease(arm, None)
        .await
        .expect_err("not ready");
    assert_eq!(status(err), CtlStatus::NotReady);
    let ft = robot.publisher("ft").await.expect("publisher");
    let view = controller
        .wait_for("ft's plan installed", WAIT, |s| {
            s.demand(ft_channel).is_some_and(|d| d.acked == d.revision)
        })
        .await
        .expect("acknowledged");
    let demand = view.demand(ft_channel).expect("demand");
    assert_eq!(
        demand.plan,
        Plan::Every,
        "a window: each sample as published"
    );
    assert_eq!(ft.plan(), (Some(demand.plan), demand.revision));
    let lease = controller
        .grant_lease(arm, None)
        .await
        .expect("ready: granted");
    assert_eq!(lease.binding, binding.fingerprint);
    assert_eq!(
        view.binding(controller.id()).and_then(|b| b.grid(arm)),
        Some(Duration::from_millis(10)),
        "the action grid rides the binding record"
    );

    let sub = controller
        .subscribe(
            &robot_id(),
            "ft",
            SubscribeOptions {
                window: 10,
                ..SubscribeOptions::default()
            },
        )
        .await
        .expect("subscribe");
    let started = Instant::now();
    while sub.stats().received == 0 {
        assert!(started.elapsed() < WAIT, "no probe reached the subscriber");
        ft.publish(robot.clock().now_ns(), ft_payload(0.0))
            .expect("probe")
            .expect("a window coalesces nothing");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let base = ft.last_seq();
    wait_until("the last probe", || sub.stats().last_seq == base).await;
    let probed = sub.stats();
    for i in 1..=25_u8 {
        let seq = ft
            .publish(robot.clock().now_ns(), ft_payload(f32::from(i)))
            .expect("publish")
            .expect("a window coalesces nothing");
        wait_until("the sample", || sub.stats().last_seq == seq).await;
    }
    let stats = sub.stats();
    assert_eq!(
        (stats.received - probed.received, stats.lost),
        (25, probed.lost)
    );
    assert_eq!(ft.coalesced(), 0);
    assert_eq!(
        sub.window()
            .iter()
            .map(|r| r.sample.seq)
            .collect::<Vec<_>>(),
        (base + 16..=base + 25).collect::<Vec<_>>()
    );

    controller.detach().await.expect("detach");
    robot
        .wait_for("the demand withdrawn", WAIT, |s| {
            s.demand(ft_channel).is_none()
        })
        .await
        .expect("withdrawn");
    wait_until("the default plan", || ft.plan() == (None, 0)).await;
}

fn listed_size(state: &AuthoritySnapshot) -> usize {
    let mut state = state.clone();
    state.revision = 0;
    state.host_ns = 0;
    state.epoch = Epoch::FIRST;
    state.mode = Mode::Disarmed;
    state.mode_reason = Reason::default();
    state.last_stop = LastStop::default();
    state.clocks.clear();
    codec::encode_state(&state).len()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_session_returns_to_its_state_size_after_controllers_bind_drive_and_leave() {
    let world = World::start_with(|c| c.presence_grace = Duration::from_millis(400)).await;
    let robot = world.robot().await;
    let ft = robot.publisher("ft").await.expect("publisher");
    let initial = robot
        .wait_for("the robot's clock", WAIT, |s| {
            s.clock(&robot_id()).is_some()
        })
        .await
        .expect("clock");
    let mut first = None;
    for round in 0..10 {
        let controller = world
            .join(
                "controller",
                vec![Role::Controller],
                PriorityClass::Model,
                0,
            )
            .await;
        controller
            .wait_for("the robot's parts", WAIT, |s| {
                s.part_at(&robot_id(), "ft").is_some()
            })
            .await
            .expect("parts");
        let binding = controller
            .bind(
                &ControllerSpec::parse(WINDOWED).expect("controller"),
                &RunOptions::named("windowed"),
            )
            .expect("bound");
        controller.declare_bound(&binding).await.expect("declare");
        if controller.authority().expect("view").mode == Mode::Disarmed {
            arm_seen_by(&controller, &[&robot]).await;
        }
        let ft_channel = channel(&controller, "ft");
        controller
            .wait_for("ft's plan installed", WAIT, |s| {
                s.demand(ft_channel).is_some_and(|d| d.acked == d.revision)
            })
            .await
            .expect("acknowledged");
        let lease = controller
            .grant_lease(channel(&controller, "arm"), None)
            .await
            .expect("lease");
        let now = controller.session_now_ns();
        controller
            .chunk_publisher(&lease)
            .await
            .expect("publisher")
            .send(ChunkDraft {
                based_on: Vec::new(),
                t0_ns: now + 1_000_000,
                dt_ns: 10_000_000,
                replace_from_ns: now,
                valid_until_ns: now + 100_000_000,
                actions: Bytes::from(vec![0; 24 * 5]),
                tick: 0,
            })
            .expect("send");
        controller
            .release_lease(&lease)
            .await
            .expect("release: a lease ending");
        let lease = controller
            .grant_lease(channel(&controller, "arm"), None)
            .await
            .expect("lease");
        assert!(
            controller
                .authority()
                .is_some_and(|s| s.lease(lease.channel).is_some())
        );
        if round % 2 == 0 {
            controller.detach().await.expect("detach");
        } else {
            controller.close().await;
        }
        let gone = |s: &AuthoritySnapshot| {
            !s.roster.iter().any(|p| p.id.as_str() == "controller")
                && !s
                    .clocks
                    .iter()
                    .any(|c| c.participant.as_str() == "controller")
        };
        let started = Instant::now();
        while !gone(&world.host.snapshot()) {
            assert!(
                started.elapsed() < WAIT,
                "round {round}: the controller never left"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let state = world.host.snapshot();
        assert!(
            state.bindings.is_empty(),
            "round {round}: {:?}",
            state.bindings
        );
        assert!(
            state.demands.is_empty(),
            "round {round}: {:?}",
            state.demands
        );
        assert!(state.ended.is_empty(), "round {round}: {:?}", state.ended);
        assert!(state.held.is_empty(), "round {round}: {:?}", state.held);
        assert_eq!(
            listed_size(&state),
            listed_size(&initial),
            "round {round}: {state:?}"
        );
        let size = codec::encode_state(&state).len();
        let first = *first.get_or_insert(size);
        assert!(
            size <= first + 8,
            "round {round}: {size} bytes, from {first}"
        );
    }
    drop(ft);
}

#[tokio::test(flavor = "multi_thread")]
async fn samples_carry_seq_and_a_late_subscriber_warms_from_the_paged_history() {
    let world = World::start().await;
    let robot = world.robot().await;
    let ft = robot.publisher("ft").await.expect("publisher");
    let early = world
        .join("early", vec![Role::Observer], PriorityClass::Scripted, 0)
        .await;
    let early_ft = early
        .subscribe(
            &robot_id(),
            "ft",
            SubscribeOptions {
                window: 4,
                ..SubscribeOptions::default()
            },
        )
        .await
        .expect("subscribe");
    let early_again = early
        .subscribe(&robot_id(), "ft", SubscribeOptions::default())
        .await
        .expect("subscribe");
    let started = Instant::now();
    while early_ft.stats().received == 0 || early_again.stats().received == 0 {
        assert!(started.elapsed() < WAIT, "no probe reached the subscribers");
        ft.publish(robot.clock().now_ns(), ft_payload(0.0))
            .expect("probe");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let base = ft.last_seq();
    wait_until("both subscriptions have the last probe", || {
        early_ft.stats().last_seq == base && early_again.stats().last_seq == base
    })
    .await;
    let (probed, probed_again) = (early_ft.stats(), early_again.stats());
    for i in 1..=6_u8 {
        let seq = base + u64::from(i);
        let published = ft
            .publish(robot.clock().now_ns(), ft_payload(f32::from(i)))
            .expect("publish");
        assert_eq!(published, Some(seq));
        wait_until("both subscriptions have the sample", || {
            early_ft.stats().last_seq == seq && early_again.stats().last_seq == seq
        })
        .await;
    }
    let stats = early_ft.stats();
    assert_eq!(
        (stats.received - probed.received, stats.lost),
        (6, probed.lost)
    );
    wait_until("the second subscription has all six too", || {
        early_again.stats().received == probed_again.received + 6
    })
    .await;
    let latest = early_ft.latest().expect("latest");
    assert_eq!(latest.received.sample.epoch, world.host.snapshot().epoch);
    assert_eq!(latest.received.sample.payload, ft_payload(6.0));
    assert_eq!(
        early_ft
            .window()
            .iter()
            .map(|r| r.sample.seq)
            .collect::<Vec<_>>(),
        (base + 3..=base + 6).collect::<Vec<_>>(),
        "a window of four"
    );
    assert!(matches!(
        ft.publish(0, Bytes::from(vec![0_u8; 8])),
        Err(SessionError::InvalidValue { .. })
    ));

    let stream = early
        .part(&robot_id(), "ft")
        .expect("ft")
        .stream()
        .expect("stream");
    let epoch = world.host.snapshot().epoch;
    let pages = early
        .query_history(
            &stream,
            HistoryQuery {
                epoch,
                after_seq: base + 1,
                until_seq: Some(base + 5),
                limit: Some(3),
                request_id: 0,
            },
        )
        .await
        .expect("history");
    let seqs: Vec<u64> = pages
        .iter()
        .flat_map(|p| p.samples.iter().map(|s| s.seq))
        .collect();
    assert_eq!(
        seqs,
        vec![base + 3, base + 4, base + 5],
        "the newest three up to the watermark"
    );
    assert!(!pages[0].truncated && pages[0].gaps.is_empty());
    let other_epoch = early
        .query_history(
            &stream,
            HistoryQuery {
                epoch: epoch.next(),
                ..HistoryQuery::default()
            },
        )
        .await
        .expect("history");
    assert!(other_epoch.iter().all(|p| p.samples.is_empty()));

    let mut reader = world.raw("reader", Role::Observer).await;
    let mut other = world.raw("other", Role::Observer).await;
    let (history, data) = (
        world.host.keys().history(&robot_id(), "ft"),
        world.host.keys().data(&robot_id(), "ft"),
    );
    let query = HistoryQuery {
        epoch,
        after_seq: base + 4,
        ..HistoryQuery::default()
    };
    let (id, sealed) = reader.link.history_query(&history, query).expect("seal");
    let pages = replies(&reader.transport, &history, sealed).await;
    assert_eq!(pages.len(), 1, "one page");
    assert!(Header::parse(&pages[0]).expect("sealed").encrypted);
    let page =
        |link: &mut Link| link.history_page(&history, &data, pages[0].clone(), id, &robot_id());
    assert!(page(&mut other.link).is_err(), "sealed for the reader only");
    let page = page(&mut reader.link).expect("the reader's page");
    let seqs: Vec<u64> = page.samples.iter().map(|s| s.seq).collect();
    assert_eq!((page.request_id, seqs), (id, vec![base + 5, base + 6]));
    let unsealed = codec::encode_history_query(&query);
    assert!(
        replies(&reader.transport, &history, unsealed)
            .await
            .is_empty()
    );

    let late = world
        .join("late", vec![Role::Observer], PriorityClass::Scripted, 0)
        .await;
    let late_ft = late
        .subscribe(
            &robot_id(),
            "ft",
            SubscribeOptions {
                window: 4,
                warm_from_history: true,
                ..SubscribeOptions::default()
            },
        )
        .await
        .expect("subscribe");
    let stats = late_ft.stats();
    assert_eq!(stats.last_seq, base + 6);
    assert_eq!((stats.received, stats.from_history), (4, 4), "the window");
    assert_eq!(stats.lost, 0, "history starts the seq count");
    let started = Instant::now();
    while late_ft.stats().last_seq == base + 6 {
        assert!(started.elapsed() < WAIT, "{:?}", late_ft.stats());
        ft.publish(robot.clock().now_ns(), ft_payload(7.0))
            .expect("publish");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let newest = ft.last_seq();
    wait_until("the live samples after history", || {
        late_ft.stats().last_seq == newest
    })
    .await;

    let mut health = world.host.watch_health();
    tokio::time::timeout(
        WAIT,
        health.wait_for(|rows| {
            rows.iter().any(|r| {
                r.participant == *late.id()
                    && r.report.last_seq_seen == vec![(stream.channel, newest)]
            })
        }),
    )
    .await
    .expect("reported in time")
    .expect("health");

    drop(ft);
    drop(robot);
    let started = Instant::now();
    let robot = loop {
        let config = world.config("robot", vec![Role::Embodiment], PriorityClass::Scripted, 0);
        match Participant::attach(world.transport().await, config).await {
            Ok(robot) => break robot,
            Err(err) => assert!(started.elapsed() < WAIT, "restart: {err}"),
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    };
    robot.declare_parts(&raw_camera()).await.expect("declare");
    let ft = robot.publisher("ft").await.expect("publisher");
    let before = late_ft.stats().received;
    let started = Instant::now();
    while late_ft.stats().received == before {
        assert!(started.elapsed() < WAIT, "{:?}", late_ft.stats());
        let _ = ft.publish(robot.clock().now_ns(), ft_payload(8.0));
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(
        late_ft.stats().last_seq <= ft.last_seq(),
        "{:?}",
        late_ft.stats()
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_late_subscriber_gets_an_event_published_once_from_its_publisher() {
    let world = World::start_with(|config| config.history.enabled = false).await;
    let robot = world
        .join("robot", vec![Role::Embodiment], PriorityClass::Scripted, 0)
        .await;
    robot
        .declare_parts(r#"{"task": {"kind": "text"}}"#)
        .await
        .expect("declare");
    let task = robot.publisher("task").await.expect("publisher");
    task.publish(robot.clock().now_ns(), Bytes::from_static(b"wave the arm"))
        .expect("publish");
    let late = world
        .join("late", vec![Role::Observer], PriorityClass::Scripted, 0)
        .await;
    let late_task = late
        .subscribe(
            &robot_id(),
            "task",
            SubscribeOptions {
                warm_from_history: true,
                ..SubscribeOptions::default()
            },
        )
        .await
        .expect("subscribe");
    let latest = late_task.latest().expect("the task, joined late");
    assert_eq!(
        latest.received.sample.payload,
        Bytes::from_static(b"wave the arm")
    );
    assert_eq!(late_task.stats().from_history, 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn seq_gaps_count_as_losses_and_old_samples_go_stale() {
    let world = World::start().await;
    let robot = world.robot().await;
    let viewer = world
        .join("viewer", vec![Role::Observer], PriorityClass::Scripted, 0)
        .await;
    let delays = Arc::new(AtomicU64::new(0));
    let ft = viewer
        .subscribe(
            &robot_id(),
            "ft",
            SubscribeOptions {
                on_sample: Some({
                    let delays = delays.clone();
                    Arc::new(move |r| {
                        assert!(r.delay_ns() >= 0, "same clock domain: {}", r.delay_ns());
                        delays.fetch_add(1, Ordering::Relaxed);
                    })
                }),
                ..SubscribeOptions::default()
            },
        )
        .await
        .expect("subscribe");
    tokio::time::sleep(Duration::from_millis(200)).await;

    let raw = world.transport().await;
    let key = robot.keys().data(robot.id(), "ft");
    let channel = ft.spec().channel;
    let epoch = world.host.snapshot().epoch;
    tokio::time::sleep(Duration::from_millis(200)).await;
    for seq in [1_u64, 2, 5, 6] {
        let sample = Sample {
            channel,
            epoch,
            seq,
            capture_ns: robot.clock().now_ns(),
            publish_ns: robot.clock().now_ns(),
            tick: 0,
            payload: ft_payload(0.5),
            applied: None,
        };
        let frame = robot
            .sealer()
            .seal_sample(&key, &sample, false)
            .expect("seal");
        raw.session(TrafficClass::Realtime)
            .put(&key, frame)
            .await
            .expect("put");
    }
    wait_until("four samples", || ft.stats().last_seq == 6).await;
    let stats = ft.stats();
    assert_eq!((stats.received, stats.lost), (4, 2));
    assert_eq!(delays.load(Ordering::Relaxed), 4);

    let fresh = ft.latest().expect("latest");
    assert!(!fresh.stale, "age {} ns", fresh.age_ns);
    tokio::time::sleep(FT_MAX_AGE * 2).await;
    let old = ft.latest().expect("latest");
    assert!(old.stale && old.age_ns > FT_MAX_AGE.as_nanos() as i64);
    assert_eq!(ft.stats().stale_reads, 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn each_class_rides_its_own_session_and_jpeg_frames_decode() {
    let world = World::start().await;
    let robot = world
        .join("robot", vec![Role::Embodiment], PriorityClass::Scripted, 0)
        .await;
    robot
        .declare_parts(&robot_map(
            r#""width": 64, "height": 48, "encoding": "jpeg", "quality": 80,
               "send": "latest(hz=30, max_mbps=4)""#,
        ))
        .await
        .expect("declare");
    let controller = world.model_controller().await;

    let transport = robot.transport();
    assert!(!transport.is_shared());
    let mut zids: Vec<_> = TrafficClass::ALL
        .iter()
        .map(|c| transport.session(*c).zid())
        .collect();
    zids.dedup();
    assert_eq!(zids.len(), 4);
    for class in TrafficClass::ALL {
        let peers: Vec<_> = transport.session(class).info().peers_zid().await.collect();
        assert!(!peers.is_empty(), "{} session has a peer", class.name());
    }

    let frames = Arc::new(std::sync::Mutex::new(Vec::new()));
    let cam_sub = controller
        .subscribe(
            &robot_id(),
            "wrist/cam",
            SubscribeOptions {
                on_sample: Some({
                    let frames = frames.clone();
                    Arc::new(move |r| {
                        if let Ok(mut f) = frames.lock() {
                            f.push(r.sample.clone());
                        }
                    })
                }),
                ..SubscribeOptions::default()
            },
        )
        .await
        .expect("subscribe");
    assert_eq!(cam_sub.spec().encoding, Encoding::Jpeg { quality: 80 });
    let images = robot
        .image_publisher("wrist/cam")
        .await
        .expect("image publisher");
    tokio::time::sleep(Duration::from_millis(300)).await;
    let mut frame = Vec::new();
    for t in 0..10 {
        synthetic_frame(64, 48, t, &mut frame);
        images.offer(robot.clock().now_ns(), &frame).expect("offer");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    wait_until("frames arrive", || {
        frames.lock().map(|f| f.len()).unwrap_or(0) >= 5
    })
    .await;
    let sample = frames.lock().expect("frames")[0].clone();
    let pixels = decode_image(cam_sub.spec(), &sample).expect("decode");
    assert_eq!(pixels.len(), 64 * 48 * 3);
    assert!(sample.payload.len() < pixels.len() / 2, "compressed");
    let stats = images.stats();
    assert!(stats.sent >= 5, "{stats:?}");
    assert!(
        stats.coalesced > 0 && stats.encoded + stats.coalesced == 10,
        "{stats:?}"
    );

    synthetic_frame(64, 48, 11, &mut frame);
    let jpeg = bytes::Bytes::from(encode_jpeg(&frame, 64, 48, 70).expect("encode"));
    let before = frames.lock().map(|f| f.len()).unwrap_or(0);
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(matches!(
        images.offer_jpeg(robot.clock().now_ns(), jpeg.clone()),
        Ok(Offer::Queued { .. })
    ));
    wait_until("the encoded frame arrives", || {
        frames.lock().map(|f| f.len()).unwrap_or(0) > before
    })
    .await;
    let passed = frames
        .lock()
        .expect("frames")
        .last()
        .cloned()
        .expect("frame");
    assert_eq!(passed.payload, jpeg);
    assert_eq!(images.stats().passed_through, 1);
    synthetic_frame(32, 24, 0, &mut frame);
    let small = bytes::Bytes::from(encode_jpeg(&frame, 32, 24, 70).expect("encode"));
    let refused = images
        .offer_jpeg(robot.clock().now_ns(), small)
        .expect_err("another size");
    assert!(refused.to_string().contains("32x24"), "{refused}");
    let refused = images
        .offer_jpeg(
            robot.clock().now_ns(),
            bytes::Bytes::from_static(b"not a jpeg"),
        )
        .expect_err("not a jpeg");
    assert!(refused.to_string().contains("not a JPEG"), "{refused}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_virtual_session_steps_through_the_tick_barrier() {
    const TICK_NS: u64 = 1_000_000;
    let world = World::start_with(|config| {
        config.virtual_clock = Some(VirtualConfig {
            tick_ns: TICK_NS,
            latency_ticks: 1,
            barrier_timeout_ns: 5_000_000_000,
        });
    })
    .await;
    let robot = world.robot().await;
    let controller = world
        .join(
            "controller",
            vec![Role::Controller],
            PriorityClass::Model,
            0,
        )
        .await;
    let arm = channel(&controller, "arm");
    controller
        .declare_binding(fingerprint_of(&controller, 0), "{}", vec![arm], 500.0)
        .await
        .expect("bind");
    arm_seen_by(&controller, &[&robot]).await;
    let view = controller.authority().expect("view");
    assert_eq!(
        (view.clock_mode, view.tick_ns),
        (ClockMode::Virtual, TICK_NS)
    );
    let lease = controller.grant_lease(arm, None).await.expect("grant");
    let chunks = controller.chunk_publisher(&lease).await.expect("publisher");
    let ft = robot.publisher("ft").await.expect("publisher");
    let mut robot_ticks = robot.virtual_ticks().await.expect("ticks");
    let mut controller_ticks = controller.virtual_ticks().await.expect("ticks");
    tokio::time::sleep(Duration::from_millis(200)).await;
    let ft_channel = ft.spec().channel;

    let controller = tokio::spawn(async move {
        let mut decided = Vec::new();
        while decided.len() < 3 {
            let tick = controller_ticks
                .wait_for(WAIT, |t| matches!(t, VirtualTick::Observe(_)))
                .await
                .expect("observe");
            let VirtualTick::Observe(state) = tick else {
                continue;
            };
            if !state.due.contains(controller.id()) {
                continue;
            }
            let k = state.tick;
            let t0 = i64::try_from((k + 1) * TICK_NS).expect("ns");
            let seq = chunks
                .send(ChunkDraft {
                    t0_ns: t0,
                    replace_from_ns: t0,
                    valid_until_ns: t0 + 50_000_000,
                    actions: Bytes::from(vec![0_u8; 24 * 4]),
                    tick: k,
                    ..ChunkDraft::default()
                })
                .expect("send");
            let reference = rlmesh_session::wire::ChunkRef {
                channel: arm,
                lease_token: lease.token,
                seq,
            };
            controller
                .decided(k, vec![reference])
                .await
                .expect("decided");
            decided.push((k, reference));
        }
        (controller, decided)
    });

    let mut steps = Vec::new();
    for k in 0..6_u64 {
        let seq = ft
            .publish_sample(
                i64::try_from(k * TICK_NS).expect("ns"),
                k,
                ft_payload(k as f32),
                None,
            )
            .expect("publish")
            .expect("virtual mode sends every sample");
        robot
            .ready(
                k,
                vec![Watermark {
                    channel: ft_channel,
                    seq,
                }],
            )
            .await
            .expect("ready");
        let step = robot_ticks
            .wait_for(WAIT, |t| matches!(t, VirtualTick::Step(s) if s.tick == k))
            .await
            .expect("step");
        let VirtualTick::Step(step) = step else {
            unreachable!("matched a step");
        };
        steps.push((step.tick, step.chunks));
    }
    let (_controller, decided) = controller.await.expect("controller");
    assert_eq!(
        decided.iter().map(|(k, _)| *k).collect::<Vec<_>>(),
        vec![0, 2, 4],
        "due on even ticks"
    );
    for (k, reference) in &decided {
        let (_, chunks) = &steps[usize::try_from(k + 1).expect("tick")];
        assert_eq!(chunks, &vec![*reference], "tick {}", k + 1);
    }
    assert!(steps[0].1.is_empty() && steps[2].1.is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn publishers_and_controllers_report_their_counters_to_observers() {
    let world = World::start().await;
    let robot = world.robot().await;
    let ft = robot.publisher("ft").await.expect("ft publisher");
    let controller = world.model_controller().await;
    let observer = world
        .join("cockpit", vec![Role::Observer], PriorityClass::Scripted, 0)
        .await;
    let plaintext = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let _raw = observer
        .transport()
        .session(TrafficClass::Data)
        .declare_subscriber(observer.keys().reports())
        .callback({
            let plaintext = plaintext.clone();
            move |sample| {
                if codec::decode_report(&sample.payload().to_bytes())
                    .is_ok_and(|r| !r.participant.as_str().is_empty())
                {
                    plaintext.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
        })
        .await
        .expect("subscribe");
    let reports = Arc::new(std::sync::Mutex::new(Vec::new()));
    let _health = observer
        .host_health({
            let reports = reports.clone();
            move |health| {
                let mut reports = reports.lock().expect("reports");
                reports.extend(health.links.into_iter().filter_map(|l| l.report));
            }
        })
        .await
        .expect("subscribe");
    for i in 0..5 {
        ft.publish(robot.clock().now_ns(), ft_payload(i as f32))
            .expect("publish");
    }
    controller.set_run_source(Some(Arc::new(|_| rlmesh_session::wire::RunCounters {
        starts: 7,
        busy_skips: 2,
        ..Default::default()
    })));
    let ft_channel = channel(&robot, "ft");
    wait_until("both reports", || {
        let reports = reports.lock().expect("reports");
        let from_robot = reports.iter().any(|r| {
            r.participant == robot_id()
                && r.run.is_none()
                && r.streams
                    .iter()
                    .any(|s| s.channel == ft_channel && s.produced() == 5)
        });
        let from_controller = reports.iter().any(|r| {
            r.participant.as_str() == "controller"
                && r.run
                    .is_some_and(|run| (run.starts, run.busy_skips) == (7, 2))
        });
        from_robot && from_controller
    })
    .await;
    assert!(
        !reports
            .lock()
            .expect("reports")
            .iter()
            .any(|r| r.participant.as_str() == "cockpit")
    );
    assert_eq!(plaintext.load(std::sync::atomic::Ordering::Relaxed), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn only_the_handshakes_keys_reach_the_host_and_only_its_signature_reaches_a_view() {
    let world = World::start().await;
    let robot = world.robot().await;
    let controller = world.model_controller().await;
    let host_static = *world.host.credential().host_static();

    let stranger = Credential::new(StaticKeypair::generate(&mut Os).expect("key"), host_static);
    let other = HostIdentity::generate(&mut Os).expect("identity");
    for credential in [stranger, other.local_credential()] {
        let mut config = world.config("intruder", vec![Role::Controller], PriorityClass::Safety, 0);
        config.credential = Some(credential);
        let err = Participant::attach(world.transport().await, config)
            .await
            .err()
            .expect("refused");
        assert_eq!(status(err), CtlStatus::Unauthenticated);
    }

    let transport = world.transport().await;
    let keys = world.host.keys();
    let forged = Request {
        from: robot.id().clone(),
        epoch: None,
        request_id: 1,
        command: Command::Arm,
    };
    let reply = ask(
        &transport,
        &keys.ctl(),
        Some(codec::encode_request(&forged)),
    )
    .await;
    let reply = codec::decode_reply(&reply).expect("a plain refusal");
    assert_eq!(
        reply.result.expect_err("refused").status,
        CtlStatus::Unauthenticated
    );
    assert_eq!(world.host.snapshot().mode, Mode::Disarmed);

    let mut twin = world.raw("twin", Role::Observer).await;
    let arm = twin.seal(2, Command::Arm);
    assert!(
        twin.send(2, arm.clone())
            .await
            .expect("answer")
            .result
            .is_ok()
    );
    let armed = world.host.snapshot();
    let replayed = twin.send(2, arm).await;
    assert_eq!(
        replayed.expect_err("replayed").status,
        CtlStatus::Unauthenticated
    );
    assert_eq!(world.host.snapshot().revision, armed.revision);

    let mut fake = armed.clone();
    fake.mode = Mode::Estop;
    fake.revision += 1_000;
    let rogue = transport
        .control()
        .declare_queryable(keys.ctl())
        .callback({
            let fake = CtlReply {
                result: Ok(()),
                state: fake.clone(),
                leases: Vec::new(),
                request_id: 0,
                keys: Vec::new(),
                assignment: None,
                run: None,
            };
            move |query| {
                let _ = zenoh::Wait::wait(
                    query.reply(query.key_expr().clone(), codec::encode_reply(&fake)),
                );
            }
        })
        .await
        .expect("rogue");
    transport
        .control()
        .put(keys.host_state(), codec::encode_state(&fake))
        .await
        .expect("forged state");
    let disarmed = controller.disarm().await.expect("the host's own reply");
    assert_eq!(disarmed.mode, Mode::Disarmed);
    tokio::time::sleep(Duration::from_millis(100)).await;
    for p in [&robot, &controller] {
        let view = p.authority().expect("view");
        assert_eq!(view.mode, Mode::Disarmed, "{}", p.id());
        assert!(view.revision < fake.revision);
    }
    drop(rogue);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_grant_that_outlives_its_call_stays_pending_and_resolves_with_its_keys() {
    let world = World::start_with(|c| c.presence_grace = Duration::from_secs(30)).await;
    let mut robot = world.raw("robot", Role::Embodiment).await;
    let keys = world.host.keys().participant_keys(&robot_id());
    let deliveries = robot
        .transport
        .control()
        .declare_subscriber(keys.clone())
        .await
        .expect("subscribe");
    let declare = Command::DeclareParts {
        spec_version: rlmesh_session::wire::version::SPEC_VERSION,
        robot_json: raw_camera(),
        seal: Vec::new(),
        board_id: None,
    };
    robot.call(2, declare).await.result.expect("declared");
    let mut config = world.config(
        "controller",
        vec![Role::Controller],
        PriorityClass::Model,
        0,
    );
    config.ctl_timeout = Duration::from_millis(300);
    let controller = Participant::attach(world.transport().await, config)
        .await
        .expect("attach");
    let view = controller
        .wait_for("the robot's parts", WAIT, |s| {
            s.part_at(&robot_id(), "arm").is_some()
        })
        .await
        .expect("parts");
    let arm = view.part_at(&robot_id(), "arm").expect("arm").channel;
    controller
        .declare_binding(fingerprint_of(&controller, 0), "{}", vec![arm], 0.0)
        .await
        .expect("bind");
    arm_seen_by(&controller, &[]).await;

    let err = controller
        .grant_lease(arm, None)
        .await
        .expect_err("not yet");
    let SessionError::Pending { pending, .. } = err else {
        panic!("expected a pending request, got {err}");
    };
    let reply = tokio::spawn(pending.reply());
    let mut request_id = 3;
    while !reply.is_finished() {
        let Ok(Ok(delivery)) =
            tokio::time::timeout(Duration::from_millis(50), deliveries.recv_async()).await
        else {
            continue;
        };
        let mut bytes = delivery.payload().to_bytes().into_owned();
        let ack = robot.link.keys(&keys, &mut bytes, 0).expect("a delivery");
        robot.call(request_id, Command::KeysAck(ack)).await;
        request_id += 1;
    }
    let reply = reply.await.expect("task").expect("answered");
    reply.result.expect("granted");
    assert!(!reply.keys.is_empty());
    let chunks = controller
        .chunk_publisher(&reply.leases[0])
        .await
        .expect("publisher");
    let now = controller.session_now_ns();
    chunks
        .send(ChunkDraft {
            t0_ns: now,
            replace_from_ns: now,
            valid_until_ns: now + 50_000_000,
            actions: Bytes::from(vec![0_u8; 24]),
            ..ChunkDraft::default()
        })
        .expect("sealed under the delivered k_cmd");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_retry_is_answered_once_and_a_new_process_replaces_the_old_one() {
    let world = World::start_with(|c| c.presence_grace = Duration::from_secs(30)).await;
    let _robot = world.robot().await;
    let controller = world.model_controller().await;
    let arm = channel(&controller, "arm");

    let mut twin = world.raw("twin", Role::Observer).await;
    let first = twin.call(2, Command::Arm).await;
    assert!(first.result.is_ok());
    assert!(twin.call(3, Command::Disarm).await.result.is_ok());
    let retried = twin.call(2, Command::Arm).await;
    assert_eq!(retried, first, "the cached reply, sealed afresh");
    assert_eq!(world.host.snapshot().mode, Mode::Disarmed);
    let first = twin.call(70, Command::Arm).await;
    assert!(first.result.is_ok());
    let expired = twin.call(2, Command::Arm).await;
    assert_eq!(
        expired.result.expect_err("expired").status,
        CtlStatus::Expired
    );

    controller
        .wait_for("the armed epoch", WAIT, |s| s.epoch == first.state.epoch)
        .await
        .expect("view");
    let lease = controller.grant_lease(arm, None).await.expect("grant");
    let old = world
        .host
        .snapshot()
        .participant(controller.id())
        .expect("controller")
        .generation;
    let mut restarted = world
        .handshake("controller", &world.host.credential())
        .await
        .expect("handshake");
    assert!(restarted.generation > old);
    let reply = restarted
        .call(1, attach("controller", Role::Controller))
        .await;
    reply.result.expect("attached");
    assert_eq!(reply.state.mode, Mode::Armed);
    assert!(
        reply.state.ended.iter().any(|e| {
            e.lease.token == lease.token && e.reason.code == ReasonCode::HolderDetached
        })
    );
    let entry = reply
        .state
        .participant(controller.id())
        .expect("controller");
    assert_eq!(
        (entry.generation, entry.device.as_str()),
        (restarted.generation, "local")
    );
    assert_eq!(
        status(controller.disarm().await.expect_err("superseded")),
        CtlStatus::Unauthenticated
    );

    let rearmed = twin.call(71, Command::Arm).await.state;
    let binding = rearmed
        .binding(controller.id())
        .expect("its binding")
        .fingerprint;
    let grant = Command::GrantLease {
        channels: vec![arm],
        release: Vec::new(),
        binding,
        ttl_ns: Some(30_000_000_000),
    };
    let first = restarted.seal(2, grant.clone());
    let _lost = ask(&restarted.transport, &restarted.ctl, Some(first)).await;
    let granted = restarted.call(2, grant).await;
    granted.result.expect("granted");
    assert!(!granted.keys.is_empty());
    assert!(restarted.link.keyring().holds(granted.leases[0].key_id));
    assert_eq!(granted.state.mode, Mode::Active);
    let mut robot = world
        .handshake("robot", &world.host.credential())
        .await
        .expect("handshake");
    let swapped = robot.call(1, attach("robot", Role::Embodiment)).await;
    swapped.result.expect("attached");
    let swapped = swapped.state;
    assert_eq!((swapped.mode, swapped.epoch), (Mode::Armed, rearmed.epoch));
    assert!(swapped.leases.is_empty());
    assert!(swapped.ended.iter().any(|e| {
        e.lease.token == granted.leases[0].token && e.reason.code == ReasonCode::VoidedByEpoch
    }));
}

#[tokio::test(flavor = "multi_thread")]
async fn an_idle_robots_device_view_keeps_coming() {
    let world = World::start().await;
    let keys = world.host.keys();
    let eye = world.raw("eye", Role::Observer).await;
    let seen = Arc::new(AtomicU64::new(0));
    let _sub = eye
        .transport
        .control()
        .declare_subscriber(keys.host_views())
        .callback({
            let seen = seen.clone();
            move |_| {
                seen.fetch_add(1, Ordering::Relaxed);
            }
        })
        .await
        .expect("subscribe");
    let mut config = world.config("robot", vec![Role::Embodiment], PriorityClass::Scripted, 0);
    config.supports.push(VIEW_DEVICE.into());
    let robot = Participant::attach(world.transport().await, config)
        .await
        .expect("attach");
    robot.declare_parts(&raw_camera()).await.expect("declare");
    wait_until("the first view", || seen.load(Ordering::Relaxed) > 0).await;
    for _ in 0..3 {
        tokio::time::sleep(Duration::from_millis(200)).await;
        let settled = seen.load(Ordering::Relaxed);
        tokio::time::sleep(Duration::from_secs(1)).await;
        assert!(seen.load(Ordering::Relaxed) > settled, "the view stopped");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_robot_that_asks_gets_its_signed_view_and_one_that_does_not_gets_none() {
    let world = World::start().await;
    let keys = world.host.keys();
    let eye = world.raw("eye", Role::Observer).await;
    let views = Arc::new(std::sync::Mutex::new(Vec::new()));
    let _sub = eye
        .transport
        .control()
        .declare_subscriber(keys.host_views())
        .callback({
            let views = views.clone();
            move |sample| {
                let key = sample.key_expr().to_string();
                let msg = sample.payload().to_bytes().into_owned();
                views.lock().expect("views").push((key, msg));
            }
        })
        .await
        .expect("subscribe");

    let mut config = world.config("robot", vec![Role::Embodiment], PriorityClass::Scripted, 0);
    config.supports.push(VIEW_DEVICE.into());
    let robot = Participant::attach(world.transport().await, config)
        .await
        .expect("attach");
    robot.declare_parts(&raw_camera()).await.expect("declare");
    let twin = world
        .join("twin", vec![Role::Embodiment], PriorityClass::Scripted, 0)
        .await;
    twin.declare_parts(&raw_camera()).await.expect("declare");
    let controller = world.model_controller().await;
    let arm = channel(&controller, "arm");
    controller.arm().await.expect("arm");
    let lease = controller.grant_lease(arm, None).await.expect("grant");

    let mut verifier = eye.link.host_verifier();
    let mut latest = None;
    wait_until("the robot's view of the lease", || {
        for (key, msg) in views.lock().expect("views").drain(..) {
            assert_eq!(
                key,
                keys.host_view(&robot_id()),
                "only the robot that asked"
            );
            let view = auth::open_view(&mut verifier, &key, &msg).expect("a signed view");
            latest = Some((view, msg.len()));
        }
        latest.as_ref().is_some_and(|(view, _)| {
            view.lease(arm).map(|l| l.token) == Some(lease.token)
                && view.clock(controller.id()).is_some()
        })
    })
    .await;
    let (view, size) = latest.expect("a view");
    assert_eq!(view.robot, robot_id());
    assert_eq!(view.parts.len(), 4, "its own parts only");
    eprintln!("signed device view of a 4-part robot under one lease: {size} bytes");
    assert!(size < 1024, "{size} bytes");

    let key = keys.host_view(&robot_id());
    let recovered = auth::open_view(
        &mut eye.link.host_verifier(),
        &key,
        &ask(&eye.transport, &key, None).await,
    )
    .expect("a signed view");
    assert_eq!(recovered.lease(arm).map(|l| l.token), Some(lease.token));
    let replies = eye
        .transport
        .control()
        .get(keys.host_view(twin.id()))
        .timeout(Duration::from_secs(1))
        .await
        .expect("query");
    while let Ok(reply) = replies.recv_async().await {
        assert!(
            reply.result().is_err(),
            "no view for a robot that didn't ask"
        );
    }

    let mut board = world
        .handshake("board", &world.host.credential())
        .await
        .expect("handshake");
    let mut hello = attach("board", Role::Embodiment);
    if let Command::Attach { supports, .. } = &mut hello {
        supports.push(VIEW_DEVICE.into());
    }
    let attached = board.call_view(1, hello).await;
    attached.result.expect("attached");
    assert_eq!(
        attached.view.map(|v| v.robot.to_string()),
        Some("board".into())
    );
    let declare = Command::DeclareParts {
        spec_version: rlmesh_session::wire::version::SPEC_VERSION,
        robot_json: r#"{"cam": {"kind": "camera", "width": 64, "height": 48, "hz": 10}}"#.into(),
        seal: Vec::new(),
        board_id: None,
    };
    let declared = board.call_view(2, declare).await;
    declared.result.expect("declared");
    let view = declared.view.expect("its view");
    assert!(view.parts.len() == 1 && view.parts[0].owner.as_str() == "board");
    let sealed = board.seal(3, Command::GetKeys);
    let mut reply = ask(&board.transport, &board.ctl, Some(sealed)).await;
    assert!(
        board.link.reply(&board.ctl, &mut reply, 3, 0).is_err(),
        "no state for the full decoder"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_board_other_than_the_pinned_one_is_refused_at_declare() {
    let board = [0xb0, 0xb1, 0, 0xb3, 0xb4, 0, 0, 0xb7];
    let world = World::start_with(|c| {
        let pin = Pin {
            device: LOCAL_DEVICE.into(),
            board_id: Some(board),
        };
        c.pins.insert(robot_id(), pin);
    })
    .await;
    let mut robot = world.raw("robot", Role::Embodiment).await;
    let declare = |board_id| Command::DeclareParts {
        spec_version: rlmesh_session::wire::version::SPEC_VERSION,
        robot_json: raw_camera(),
        seal: Vec::new(),
        board_id,
    };
    for (id, other) in [(2, Some([1; 8])), (3, None)] {
        let refused = robot.call(id, declare(other)).await.result;
        assert_eq!(
            refused.expect_err("another board").status,
            CtlStatus::NotAuthorized
        );
    }
    assert!(world.host.snapshot().parts.is_empty());
    let declared = robot.call(4, declare(Some(board))).await;
    declared.result.expect("its own board");
    assert!(!declared.state.parts.is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_devices_entry_bounds_its_class_verbs_and_reads_and_a_change_detaches_it() {
    let laptop = StaticKeypair::generate(&mut Os).expect("key");
    let public = *laptop.public();
    let world = World::start_with(|c| {
        c.devices.push(Device {
            id: "laptop".into(),
            public,
            access: DeviceAccess::new(Some(PriorityClass::Model)),
        });
    })
    .await;
    let robot = world.robot().await;
    let ft = robot.publisher("ft").await.expect("publisher");
    let credential = Credential::new(laptop, *world.host.credential().host_static());
    let as_laptop = |id: &str, roles: Vec<Role>, priority| {
        let mut config = world.config(id, roles, priority, 0);
        config.credential = Some(credential.clone());
        config
    };

    let config = as_laptop("spy", vec![Role::Controller], PriorityClass::Operator);
    let err = Participant::attach(world.transport().await, config)
        .await
        .err()
        .expect("above its cap");
    assert_eq!(status(err), CtlStatus::NotAuthorized);
    let config = as_laptop("eye", vec![Role::Observer], PriorityClass::Model);
    let eye = Participant::attach(world.transport().await, config)
        .await
        .expect("within its cap");
    assert_eq!(
        status(eye.arm().await.expect_err("no arm verb")),
        CtlStatus::NotAuthorized
    );

    let local = world
        .join("local", vec![Role::Observer], PriorityClass::Scripted, 0)
        .await;
    let options = SubscribeOptions::default;
    let eye_ft = eye
        .subscribe(&robot_id(), "ft", options())
        .await
        .expect("subscribe");
    let local_ft = local
        .subscribe(&robot_id(), "ft", options())
        .await
        .expect("subscribe");
    tokio::time::sleep(Duration::from_millis(200)).await;
    let mut value = 0.0;
    let mut publish_until = async |what: &str, received: u64| {
        let started = Instant::now();
        while local_ft.stats().received < received {
            assert!(started.elapsed() < WAIT, "timed out waiting for {what}");
            value += 1.0;
            ft.publish(robot.clock().now_ns(), ft_payload(value))
                .expect("publish");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    };
    publish_until("the first samples", 5).await;
    assert!(eye_ft.stats().received > 0, "the laptop reads ur10e");

    let mut narrowed = DeviceAccess::new(Some(PriorityClass::Model));
    narrowed.parts = vec!["ur5/**".into()];
    world
        .host
        .set_access("laptop", narrowed)
        .await
        .expect("changed");
    let roster = world.host.snapshot();
    assert!(roster.participant(eye.id()).is_none(), "detached");
    assert!(roster.participant(robot.id()).is_some());
    assert_eq!(
        status(eye.disarm().await.expect_err("its keys are gone")),
        CtlStatus::Unauthenticated
    );
    let seen = local_ft.stats().received;
    publish_until("the rotation", seen + 30).await;
    let stale = eye_ft.stats().received;
    publish_until("later samples", seen + 50).await;
    assert_eq!(
        eye_ft.stats().received,
        stale,
        "the old reader reads nothing new"
    );
}

#[cfg(feature = "fleet")]
#[tokio::test(flavor = "multi_thread")]
async fn a_scene_admits_its_members_binds_its_view_and_closes_into_every_device_view() {
    const SCENE: &str = r#"
[scene]
format = 1
name = "eyes"

[members.eye-l]
role = "robot"
place = { at = "eyes/left", pose = { xyz = [0.035, 0, 0.3], quat_xyzw = [0, 0, 0, 1] } }

[members.eye-r]
role = "robot"
place = { at = "eyes/right", pose = { xyz = [-0.035, 0, 0.3], quat_xyzw = [0, 0, 0, 1] } }

[members.tracker]
role = "controller"
device = "local"
"#;
    const EYE: &str = r#"{"gaze": {"kind": "joints", "names": ["pan", "tilt"], "fields": ["pos"],
        "hz": 50, "command": "position", "safe": "stop"}}"#;
    let scene = Scene::parse(SCENE).unwrap_or_else(|refusal| panic!("{refusal}"));
    let world = World::start_with(|c| {
        c.scene = Some(scene.host("r-7k2m", &c.pins));
        c.places = scene.places();
    })
    .await;
    let eye_l = ParticipantId::new("eye-l").expect("id");
    let mut config = world.config("eye-l", vec![Role::Embodiment], PriorityClass::Scripted, 0);
    config.supports.push(VIEW_DEVICE.into());
    let left = Participant::attach(world.transport().await, config)
        .await
        .expect("attach");
    left.declare_parts(EYE).await.expect("declare");
    let right = world
        .join("eye-r", vec![Role::Embodiment], PriorityClass::Scripted, 0)
        .await;
    right.declare_parts(EYE).await.expect("declare");

    let rogue = Participant::attach(
        world.transport().await,
        world.config("rogue", vec![Role::Controller], PriorityClass::Model, 0),
    )
    .await
    .err()
    .expect("not a member");
    assert_eq!(status(rogue), CtlStatus::NotAuthorized);
    let cockpit = world.raw("cockpit", Role::Observer).await;

    let tracker = world
        .join("tracker", vec![Role::Controller], PriorityClass::Model, 0)
        .await;
    tracker
        .wait_for("both eyes", WAIT, |s| {
            s.parts.len() == 2 && s.places.len() == 2
        })
        .await
        .expect("parts");
    let spec = ControllerSpec::parse(
        r#"{"hz": 30, "actions": {
            "left": {"kind": "joints", "at": "eyes/left/gaze"},
            "right": {"kind": "joints", "at": "eyes/right/gaze"}}}"#,
    )
    .expect("controller");
    let binding = tracker
        .bind(&spec, &RunOptions::named("tracker"))
        .unwrap_or_else(|err| panic!("{err}"));
    assert_eq!(binding.robot.as_str(), "scene");
    tracker.declare_bound(&binding).await.expect("declare");
    tracker.arm().await.expect("arm");
    let leases = tracker
        .grant_leases(binding.channels(), Vec::new(), None)
        .await
        .expect("grant");
    let holders: Vec<ParticipantId> = leases
        .iter()
        .filter_map(|l| {
            world
                .host
                .snapshot()
                .part(l.channel)
                .map(|p| p.owner.clone())
        })
        .collect();
    assert_eq!(holders, [eye_l.clone(), right.id().clone()]);

    world
        .host
        .close_scene(ReasonCode::SceneEnded, "cli.1a2b3c4d", "")
        .await
        .expect("close");
    let state = world.host.snapshot();
    assert_eq!(
        (state.mode, state.mode_reason.code),
        (Mode::Disarmed, ReasonCode::SceneEnded)
    );
    assert!(state.leases.is_empty());
    let scene = state.scene.as_deref().expect("a scene");
    assert_eq!(
        (scene.run.as_str(), scene.name.as_str()),
        ("r-7k2m", "eyes")
    );
    assert_eq!(
        scene.closing.as_ref().map(|r| r.code),
        Some(ReasonCode::SceneEnded)
    );
    let key = world.host.keys().host_view(&eye_l);
    let view = auth::open_view(
        &mut cockpit.link.host_verifier(),
        &key,
        &ask(&cockpit.transport, &key, None).await,
    )
    .expect("a signed view");
    assert_eq!(
        view.closing.map(|r| (r.code, r.by)),
        Some((ReasonCode::SceneEnded, "cli.1a2b3c4d".to_string()))
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn keep_is_a_host_verb_rate_limited_and_refused_by_a_host_that_records_nothing() {
    let world = World::start().await;
    let cockpit = world
        .join("cockpit", vec![Role::Observer], PriorityClass::Scripted, 0)
        .await;
    assert_eq!(
        status(cockpit.keep("froze").await.expect_err("nothing to keep")),
        CtlStatus::Unsupported
    );
    drop(cockpit);
    drop(world);

    let kept: Arc<std::sync::Mutex<Vec<(SessionId, String)>>> = Arc::default();
    let world = World::start_with({
        let kept = kept.clone();
        move |config| {
            config.keep = Some(Arc::new(move |session, label| {
                kept.lock()
                    .expect("kept")
                    .push((session, label.to_string()));
                Ok(format!("incidents/{session}/{label}"))
            }));
        }
    })
    .await;
    let cockpit = world
        .join("cockpit", vec![Role::Observer], PriorityClass::Scripted, 0)
        .await;
    cockpit.keep("eye-2 froze").await.expect("kept");
    assert_eq!(
        *kept.lock().expect("kept"),
        [(world.session, "eye-2 froze".to_string())]
    );
    assert_eq!(
        status(cockpit.keep("again").await.expect_err("too soon")),
        CtlStatus::NotReady
    );
    assert_eq!(
        status(cockpit.keep(&"x".repeat(65)).await.expect_err("too long")),
        CtlStatus::InvalidRequest
    );
    assert_eq!(kept.lock().expect("kept").len(), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_host_admits_only_its_own_wire_revision_and_refuses_another() {
    let world = World::start().await;
    let credential = world.host.credential();
    let mut raw = world
        .handshake_on("current", &credential, WIRE_REVISION)
        .await
        .unwrap_or_else(|refusal| panic!("revision {WIRE_REVISION} refused: {refusal:?}"));
    raw.call(1, attach("current", Role::Embodiment))
        .await
        .result
        .expect("attached");
    for (id, revision) in [("absent", 0), ("previous", 1)] {
        let refusal = world
            .handshake_on(id, &credential, revision)
            .await
            .err()
            .unwrap_or_else(|| panic!("revision {revision} reached attach"));
        assert_eq!(refusal.status, CtlStatus::Incompatible, "{refusal:?}");
    }
    let refusal = world
        .handshake_on("later", &credential, WIRE_REVISION + 1)
        .await
        .err()
        .expect("refused");
    assert_eq!(refusal.status, CtlStatus::Incompatible, "{refusal:?}");
    assert_eq!(
        refusal.message,
        format!(
            "participant later speaks session wire revision {} (a later pre-release); this host \
             speaks revision {WIRE_REVISION} (declared editions); rebuild both from the same release",
            WIRE_REVISION + 1
        )
    );
    world.host.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_participant_refuses_a_host_that_sends_no_wire_revision_at_once_and_by_name() {
    use zenoh::Wait as _;
    let (host, base) = open_local_listener("127.0.0.1".parse().expect("ip"))
        .await
        .expect("listener");
    let control = host.control().clone();
    let tenant = TenantId::new("test").expect("tenant");
    let session = SessionId::new();
    let keys = SessionKeys::new(&tenant, session);
    let instance = 0xfeed;
    let noise = Arc::new(StaticKeypair::generate(&mut Os).expect("static"));
    let signer = Arc::new(std::sync::Mutex::new(SignedSender::new(&[5; 32], instance)));
    let sign_key = signer.lock().expect("signer").verifying_key();

    let state_key = keys.host_state();
    let _state = control
        .declare_queryable(&state_key)
        .callback({
            let (signer, key) = (signer.clone(), state_key.clone());
            move |query| {
                let state = signer
                    .lock()
                    .expect("signer")
                    .sign(SignedKind::AuthorityState, &key, &[])
                    .expect("sign");
                let _ = query.reply(&key, state).wait();
            }
        })
        .await
        .expect("state");
    let hs_key = keys.handshake();
    let _hs = control
        .declare_queryable(&hs_key)
        .callback({
            let (noise, key, tenant) = (noise.clone(), hs_key.clone(), tenant.clone());
            move |query| {
                let request =
                    codec::decode_handshake_request(&query.payload().expect("msg 1").to_bytes())
                        .expect("hello");
                let prologue = handshake::prologue(
                    tenant.as_str(),
                    &session.to_string(),
                    instance,
                    request.participant.as_str(),
                )
                .expect("prologue");
                let responder =
                    IkResponder::read_request(&mut Os, &noise, &prologue, &request.noise)
                        .expect("msg 1");
                let accept = HandshakeAccept {
                    generation: 1,
                    device: "local".into(),
                    max_priority: Some(PriorityClass::Operator),
                    host_sign_key: sign_key,
                    host_instance: instance,
                    up_key_id: 1,
                    down_key_id: 2,
                    datagram: None,
                    wire_revision: 0,
                };
                let (msg2, _) = responder
                    .accept(&codec::encode_handshake_accept(&accept))
                    .expect("msg 2");
                let _ = query
                    .reply(&key, codec::encode_handshake_reply(&Ok(msg2)))
                    .wait();
            }
        })
        .await
        .expect("hs");
    let _alive = control
        .liveliness()
        .declare_token(keys.host_liveliness())
        .await
        .expect("token");

    let transport = Transport::open(&TransportConfig::per_class_tcp(base))
        .await
        .expect("participant transport");
    let mut config = ParticipantConfig::new(
        tenant,
        session,
        ParticipantId::new("controller").expect("id"),
        vec![Role::Controller],
        PriorityClass::Operator,
    );
    config.credential = Some(Credential::local(&[7; 32], *noise.public()));
    config.host_timeout = Duration::from_secs(20);
    let started = Instant::now();
    let err = Participant::attach(transport, config)
        .await
        .err()
        .expect("refused");
    let waited = started.elapsed();
    eprintln!("refused after {waited:?}: {err}");
    let refusal = err.refusal().expect("a refusal");
    assert_eq!(refusal.status, CtlStatus::Incompatible, "{err}");
    assert_eq!(
        Some(refusal.message.clone()),
        host_revision_mismatch(&format!("the host at {base}"), 0)
    );
    assert!(
        refusal.message.contains("four ports"),
        "{}",
        refusal.message
    );
    assert!(waited < Duration::from_secs(5), "refused after {waited:?}");
    host.close().await.expect("close");
}
