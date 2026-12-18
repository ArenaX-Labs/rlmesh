use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bytes::Bytes;
use rlmesh_session::address::AddressKey;
use rlmesh_session::crypto::{Key, Kind, KindSet, SealSender, Security};
use rlmesh_session::edge::{Edge, EdgeConfig, EdgeMode, EdgeTick, Rejection};
use rlmesh_session::transport::open_local_listener;
use rlmesh_session::wire::{
    ActionChunk, ChannelId, Fingerprint, InputRange, Lease, Mode, ParticipantId, PriorityClass,
    ReasonCode, Role, SessionId, TenantId, codec,
};
use rlmesh_session::{
    ChunkDraft, HostConfig, Participant, ParticipantConfig, SessionError, SessionHost,
    SubscribeOptions, SystemMonotonicClock, Transport, TransportConfig,
};
use serde_json::json;

const WAIT: Duration = Duration::from_secs(5);
const GRACE: Duration = Duration::from_millis(300);
const CHILD: &str = "RLMESH_EDGE_TEST_CHILD";
const WARMUP: Duration = Duration::from_millis(100);
// Budgets for a test whose holders must stay live: wider than a loaded machine stalls
// heartbeats and chunk delivery, or a live holder's lease lapses or its queue runs dry.
const LIVE_GRACE: Duration = Duration::from_secs(2);
const LIVE_AHEAD: Duration = Duration::from_secs(1);

const ROBOT: &str = r#"{
    "cmd": {"kind": "x/joints", "hz": 1000, "fields": {"pos": ["float32", [6]]},
            "command": "position", "safe": "stop", "priority": "control", "hold_max_ms": 100,
            "max_action_age_ms": 2000},
    "ft": {"kind": "x/ft", "hz": 1000, "fields": {"wrench": ["float32", [18]]},
           "priority": "realtime"},
    "arm": {"kind": "joints", "hz": 1000, "count": 6, "fields": ["pos"],
            "command": "position", "safe": "stop", "group": "arm", "hold_max_ms": 100,
            "max_action_age_ms": 2000},
    "arm/tcp": {"kind": "x/tcp", "hz": 1000, "fields": {"dpos": ["float32", [6]]},
                "command": "delta", "safe": "stop", "group": "arm", "hold_max_ms": 100}
}"#;

fn robot_id() -> ParticipantId {
    ParticipantId::new("robot").expect("id")
}

struct World {
    base: std::net::SocketAddr,
    tenant: TenantId,
    session: SessionId,
    key: AddressKey,
    host: SessionHost,
}

impl World {
    async fn start() -> Self {
        Self::start_with(GRACE).await
    }

    async fn start_with(lease_grace: Duration) -> Self {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(
                tracing_subscriber::EnvFilter::try_from_default_env()
                    .unwrap_or_else(|_| "warn".into()),
            )
            .with_test_writer()
            .try_init();
        let (transport, base) = open_local_listener("127.0.0.1".parse().expect("ip"))
            .await
            .expect("transport");
        let tenant = TenantId::new("edge").expect("tenant");
        let session = SessionId::new();
        let mut config = HostConfig::new(tenant.clone(), session);
        config.clock = SystemMonotonicClock.shared();
        config.lease_grace = lease_grace;
        // A holder's lease lapses before the holder is lost.
        config.presence_grace = config.presence_grace.max(lease_grace * 3);
        config.health_log = None;
        let key = AddressKey::of(&config.identity);
        let host = SessionHost::start(transport, config).await.expect("host");
        Self {
            base,
            tenant,
            session,
            key,
            host,
        }
    }

    async fn join(&self, id: &str, roles: Vec<Role>, priority: PriorityClass) -> Participant {
        join(
            self.base,
            &self.tenant,
            self.session,
            &self.key,
            id,
            roles,
            priority,
        )
        .await
    }

    async fn robot(&self) -> Participant {
        let robot = self
            .join("robot", vec![Role::Embodiment], PriorityClass::Scripted)
            .await;
        robot.declare_parts(ROBOT).await.expect("declare");
        robot
    }

    async fn controller(&self, id: &str, priority: PriorityClass) -> Participant {
        let p = self.join(id, vec![Role::Controller], priority).await;
        bind(&p, Fingerprint::from(priority as u64 + 1)).await;
        p
    }

    fn child(&self, scenario: &str, stdout: Stdio) -> Child {
        Command::new(std::env::current_exe().expect("test binary"))
            .args(["--exact", "child_process", "--nocapture"])
            .env(
                CHILD,
                format!(
                    "{},{},{},{},{scenario}",
                    self.base, self.session, self.tenant, self.key
                ),
            )
            .stdout(stdout)
            .spawn()
            .expect("spawn the child process")
    }
}

async fn join(
    base: std::net::SocketAddr,
    tenant: &TenantId,
    session: SessionId,
    key: &AddressKey,
    id: &str,
    roles: Vec<Role>,
    priority: PriorityClass,
) -> Participant {
    let transport = Transport::open(&TransportConfig::per_class_tcp(base))
        .await
        .expect("transport");
    let mut config = ParticipantConfig::new(
        tenant.clone(),
        session,
        ParticipantId::new(id).expect("id"),
        roles,
        priority,
    );
    config.clock = SystemMonotonicClock.shared();
    config.heartbeat_period = Duration::from_millis(20);
    config.credential = Some(key.credential());
    Participant::attach(transport, config)
        .await
        .expect("attach")
}

async fn bind(p: &Participant, fingerprint: Fingerprint) {
    let view = p
        .wait_for("the robot's parts", WAIT, |s| {
            s.part_at(&robot_id(), "arm/tcp").is_some()
        })
        .await
        .expect("parts");
    let channels = view
        .parts
        .iter()
        .filter(|part| part.command.is_some())
        .map(|part| part.channel)
        .collect();
    p.declare_binding(fingerprint, "{}", channels, 0.0)
        .await
        .expect("bind");
}

fn channel(p: &Participant, path: &str) -> ChannelId {
    p.part(&robot_id(), path).expect(path).channel
}

async fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
    let started = Instant::now();
    while !done() {
        assert!(started.elapsed() < WAIT, "timed out waiting for {what}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

async fn mapped(p: &Participant) {
    p.wait_for("a clock mapping", WAIT, |s| s.clock(p.id()).is_some())
        .await
        .expect("mapping");
}

fn tick_at_1khz(
    edge: Arc<Edge>,
    stop: Arc<AtomicBool>,
    ticks: Option<Arc<Mutex<Vec<EdgeTick>>>>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        while !stop.load(Ordering::Relaxed) {
            let tick = edge.tick();
            if tick.handover.is_some() {
                edge.handover_done();
            }
            if let Some(ticks) = &ticks
                && let Ok(mut ticks) = ticks.lock()
            {
                ticks.push(tick);
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    })
}

fn chunk(p: &Participant, n: usize, tag: u8, valid_for: Duration) -> ChunkDraft {
    let now = p.session_now_ns();
    ChunkDraft {
        based_on: vec![InputRange::one(ChannelId(99), 1)],
        t0_ns: now + 1_000_000,
        dt_ns: 1_000_000,
        replace_from_ns: now,
        valid_until_ns: now + i64::try_from(valid_for.as_nanos()).expect("ns"),
        actions: Bytes::from(vec![tag; 24 * n]),
        tick: 0,
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn the_edge_fences_a_preempted_controller_and_drops_expired_chunks() {
    let world = World::start().await;
    let robot = world.robot().await;
    let controller = world.controller("controller", PriorityClass::Model).await;
    let operator = world.controller("operator", PriorityClass::Operator).await;
    let cmd = channel(&controller, "cmd");
    let edge = Edge::attach(&robot, "cmd", EdgeConfig::default(), None)
        .await
        .expect("edge");
    for p in [&robot, &controller, &operator] {
        mapped(p).await;
    }

    let armed = operator.arm().await.expect("arm");
    controller
        .wait_for("armed", WAIT, |s| s.epoch == armed.epoch)
        .await
        .expect("view");
    let model = controller.grant_lease(cmd, None).await.expect("lease");
    robot
        .wait_for("robot sees the model lease", WAIT, |s| {
            s.lease(cmd).is_some_and(|l| l.token == model.token)
        })
        .await
        .expect("view");
    let model_tx = controller.chunk_publisher(&model).await.expect("publisher");
    tokio::time::sleep(Duration::from_millis(200)).await;
    model_tx
        .send(chunk(&controller, 1000, 1, Duration::from_secs(2)))
        .expect("send");
    wait_until("model chunk accepted", || edge.stats().accepted == 1).await;

    model_tx
        .send(chunk(&controller, 50, 1, Duration::ZERO))
        .expect("send");
    wait_until("expired chunk rejected", || {
        edge.stats().rejected(Rejection::Expired) == 1
    })
    .await;

    let human = operator.grant_lease(cmd, None).await.expect("preempt");
    robot
        .wait_for("robot sees the preemption", WAIT, |s| {
            s.lease(cmd).is_some_and(|l| l.token == human.token)
        })
        .await
        .expect("view");
    controller
        .wait_for("the model sees the preemption", WAIT, |s| {
            s.lease(cmd).is_some_and(|l| l.token == human.token)
        })
        .await
        .expect("view");
    let late = model_tx.send(chunk(&controller, 50, 1, Duration::from_millis(100)));
    assert!(matches!(late, Err(SessionError::Key(_))), "{late:?}");
    let now = operator.session_now_ns();
    let forged = ActionChunk {
        channel: cmd,
        epoch: robot.authority().expect("view").epoch,
        lease_token: human.token,
        seq: 1,
        source: operator.id().clone(),
        binding: human.binding,
        based_on: Vec::new(),
        t0_ns: now,
        dt_ns: 1_000_000,
        replace_from_ns: now,
        valid_until_ns: now + 100_000_000,
        count: 1,
        actions: Bytes::from(vec![9; 24]),
        publish_ns: now,
        tick: 0,
    };
    let mut forger = SealSender::new(
        human.key_id,
        Key::from_bytes([7; 32]),
        KindSet::ALL,
        Security::Mac,
    );
    let key = robot.keys().commands(robot.id(), "cmd");
    let body = codec::encode_chunk(&forged).expect("encode").to_vec();
    let sealed = forger.seal(Kind::ActionChunk, &key, &body).expect("seal");
    controller
        .transport()
        .control()
        .put(&key, sealed)
        .await
        .expect("put");
    wait_until("the forged chunk refused", || {
        edge.stats().rejected(Rejection::Unauthenticated) == 1
    })
    .await;
    let stats = edge.stats();
    assert_eq!(stats.rejected_total(), 2, "{stats:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn chunks_stream_through_a_preemption_mid_chunk_and_the_old_queue_is_fenced() {
    let world = World::start().await;
    let robot = world.robot().await;
    let controller = world.controller("controller", PriorityClass::Model).await;
    let operator = world.controller("operator", PriorityClass::Operator).await;
    let cmd = channel(&controller, "cmd");
    let edge = Arc::new(
        Edge::attach(&robot, "cmd", EdgeConfig::default(), None)
            .await
            .expect("edge"),
    );
    for p in [&robot, &controller, &operator] {
        mapped(p).await;
    }
    let armed = operator.arm().await.expect("arm");
    controller
        .wait_for("armed", WAIT, |s| s.epoch == armed.epoch)
        .await
        .expect("view");
    let model = controller.grant_lease(cmd, None).await.expect("lease");
    robot
        .wait_for("robot sees the model lease", WAIT, |s| {
            s.lease(cmd).is_some()
        })
        .await
        .expect("view");
    let model_tx = controller.chunk_publisher(&model).await.expect("publisher");
    tokio::time::sleep(Duration::from_millis(200)).await;

    let stop = Arc::new(AtomicBool::new(false));
    let ticks = Arc::new(Mutex::new(Vec::new()));
    let ticker = tick_at_1khz(edge.clone(), stop.clone(), Some(ticks.clone()));
    let streaming = Arc::new(AtomicBool::new(true));
    let model_loop = tokio::spawn({
        let streaming = streaming.clone();
        async move {
            while streaming.load(Ordering::Relaxed) {
                let _ = model_tx.send(chunk(&controller, 50, 1, Duration::from_millis(150)));
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            controller
        }
    });
    tokio::time::sleep(Duration::from_millis(300)).await;
    let human = operator.grant_lease(cmd, None).await.expect("preempt");
    let human_tx = operator.chunk_publisher(&human).await.expect("publisher");
    robot
        .wait_for("robot sees the preemption", WAIT, |s| {
            s.lease(cmd).is_some_and(|l| l.token == human.token)
        })
        .await
        .expect("view");
    for _ in 0..30 {
        let _ = human_tx.send(chunk(&operator, 50, 2, Duration::from_millis(150)));
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    streaming.store(false, Ordering::Relaxed);
    let _controller = model_loop.await.expect("model loop");
    stop.store(true, Ordering::Relaxed);
    ticker.join().expect("ticker");

    let ticks = std::mem::take(&mut *ticks.lock().expect("ticks"));
    let driving: Vec<(String, u8)> = ticks
        .iter()
        .filter(|a| a.mode == EdgeMode::Driving)
        .filter_map(|a| a.action.as_ref())
        .map(|q| (q.chunk.source.to_string(), q.value[0]))
        .collect();
    let first_human = driving
        .iter()
        .position(|(source, _)| source == "operator")
        .expect("the operator drove");
    assert!(
        first_human > 20,
        "the model drove first ({first_human} ticks)"
    );
    assert!(
        driving[first_human..]
            .iter()
            .all(|(source, tag)| source == "operator" && *tag == 2),
        "no model action after the operator's first"
    );
    let stats = edge.stats();
    assert!(
        stats.queue.fenced > 0,
        "the model's queued actions were dropped: {stats:?}"
    );
    assert_eq!(stats.mode(EdgeMode::Safe).entries, 0, "{stats:?}");
    assert_eq!(world.host.snapshot().mode, Mode::Active);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_controller_that_stops_sending_holds_then_the_edge_goes_safe_and_ends_its_lease() {
    let world = World::start().await;
    let robot = world.robot().await;
    let controller = world.controller("controller", PriorityClass::Model).await;
    let cmd = channel(&controller, "cmd");
    let edge = Arc::new(
        Edge::attach(&robot, "cmd", EdgeConfig::default(), None)
            .await
            .expect("edge"),
    );
    mapped(&robot).await;
    mapped(&controller).await;
    controller.arm().await.expect("arm");
    let lease = controller.grant_lease(cmd, None).await.expect("lease");
    robot
        .wait_for("robot sees the lease", WAIT, |s| s.lease(cmd).is_some())
        .await
        .expect("view");
    let tx = controller.chunk_publisher(&lease).await.expect("publisher");
    tokio::time::sleep(Duration::from_millis(200)).await;
    let stop = Arc::new(AtomicBool::new(false));
    let ticker = tick_at_1khz(edge.clone(), stop.clone(), None);
    tx.send(chunk(&controller, 20, 1, Duration::from_millis(150)))
        .expect("send");
    let snapshot = robot
        .wait_for("the edge's EnterSafe reaches the host", WAIT, |s| {
            s.ended.iter().any(|e| e.lease.token == lease.token)
        })
        .await
        .expect("the lease ended");
    assert!(snapshot.lease(cmd).is_none(), "its lease ends");
    assert_ne!(snapshot.mode, Mode::Safe);
    let ended = snapshot
        .ended
        .iter()
        .find(|e| e.lease.token == lease.token)
        .expect("ended");
    assert_eq!(
        (ended.reason.code, ended.reason.by.as_str()),
        (ReasonCode::VoidedBySafe, robot.id().as_str())
    );
    let part = format!("{}:cmd: ", robot.id());
    assert!(
        ended.reason.detail.starts_with(&part),
        "{}",
        ended.reason.detail
    );
    stop.store(true, Ordering::Relaxed);
    ticker.join().expect("ticker");
    let stats = edge.stats();
    assert_eq!(stats.safe_reports, 1, "{stats:?}");
    assert_eq!(stats.mode(EdgeMode::Safe).entries, 1);
    let hold = stats.mode(EdgeMode::Hold);
    assert!(
        (60_000_000..=140_000_000).contains(&hold.time_ns),
        "held {} ms",
        hold.time_ns / 1_000_000
    );
    assert_eq!(world.host.snapshot().mode, Mode::Armed);
}

async fn a_vanished_holder_leaves_the_other_driving(
    world: &World,
    dying: (&Participant, &str),
    staying: (&Participant, &str),
) {
    let one = world
        .join("one", vec![Role::Controller], PriorityClass::Model)
        .await;
    let two = world
        .join("two", vec![Role::Controller], PriorityClass::Model)
        .await;
    for (p, fingerprint) in [(&one, 1), (&two, 2)] {
        let view = p
            .wait_for("every part", WAIT, |s| {
                s.part_at(dying.0.id(), dying.1).is_some()
                    && s.part_at(staying.0.id(), staying.1).is_some()
            })
            .await
            .expect("parts");
        let channels = view
            .parts
            .iter()
            .filter(|part| part.command.is_some())
            .map(|part| part.channel)
            .collect();
        p.declare_binding(Fingerprint::from(fingerprint), "{}", channels, 0.0)
            .await
            .expect("bind");
    }
    let dying_part = one.part(dying.0.id(), dying.1).expect("part").channel;
    let staying_part = one.part(staying.0.id(), staying.1).expect("part").channel;
    let dying_edge = Arc::new(
        Edge::attach(dying.0, dying.1, EdgeConfig::default(), None)
            .await
            .expect("edge"),
    );
    let staying_edge = Arc::new(
        Edge::attach(staying.0, staying.1, EdgeConfig::default(), None)
            .await
            .expect("edge"),
    );
    for p in [dying.0, staying.0, &one, &two] {
        mapped(p).await;
    }
    let armed = one.arm().await.expect("arm");
    two.wait_for("armed", WAIT, |s| s.epoch == armed.epoch)
        .await
        .expect("view");
    let lost = one.grant_lease(dying_part, None).await.expect("lease");
    let kept = two.grant_lease(staying_part, None).await.expect("lease");
    for robot in [dying.0, staying.0] {
        robot
            .wait_for("both leases", WAIT, |s| {
                s.lease(dying_part).is_some() && s.lease(staying_part).is_some()
            })
            .await
            .expect("view");
    }
    let stop = Arc::new(AtomicBool::new(false));
    let tickers = [
        tick_at_1khz(dying_edge.clone(), stop.clone(), None),
        tick_at_1khz(staying_edge.clone(), stop.clone(), None),
    ];
    let vanished = AtomicBool::new(false);
    let vanish = async {
        let mut sent = None;
        stream_ahead(&one, &lost, 1, LIVE_AHEAD, WARMUP, || {
            sent.get_or_insert_with(Instant::now).elapsed() < Duration::from_millis(300)
        })
        .await;
        one.set_heartbeats_enabled(false);
        let view = two
            .wait_for("its lease ends", WAIT, |s| s.lease(dying_part).is_none())
            .await
            .expect("lapse");
        assert_eq!((view.mode, view.epoch), (Mode::Active, armed.epoch));
        assert!(view.lease(staying_part).is_some());
        wait_until("the lost part goes safe", || {
            dying_edge.stats().mode(EdgeMode::Safe).entries > 0
        })
        .await;
        vanished.store(true, Ordering::Relaxed);
    };
    let drive = stream_ahead(&two, &kept, 2, LIVE_AHEAD, WARMUP, || {
        !vanished.load(Ordering::Relaxed)
    });
    tokio::join!(drive, vanish);
    let last_driven = staying_edge.tick().mode;
    stop.store(true, Ordering::Relaxed);
    for ticker in tickers {
        ticker.join().expect("ticker");
    }
    assert_eq!(last_driven, EdgeMode::Driving);
    let (lost_stats, kept_stats) = (dying_edge.stats(), staying_edge.stats());
    assert_eq!(lost_stats.mode(EdgeMode::Safe).entries, 1, "{lost_stats:?}");
    assert_eq!(lost_stats.safe_reports, 0, "{lost_stats:?}");
    assert_eq!(kept_stats.mode(EdgeMode::Safe).entries, 0, "{kept_stats:?}");
    let snapshot = world.host.snapshot();
    assert_eq!((snapshot.mode, snapshot.epoch), (Mode::Active, armed.epoch));
    assert_eq!(
        snapshot.lease(staying_part).map(|l| l.token),
        Some(kept.token),
        "never interrupted"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn two_controllers_on_two_parts_of_one_robot_lose_one_and_the_other_drives() {
    let world = World::start_with(LIVE_GRACE).await;
    let robot = world.robot().await;
    a_vanished_holder_leaves_the_other_driving(&world, (&robot, "cmd"), (&robot, "arm")).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn with_the_host_gone_the_edge_falls_back_on_its_own_clock() {
    let world = World::start().await;
    let robot = world.robot().await;
    let controller = world.controller("controller", PriorityClass::Model).await;
    let cmd = channel(&controller, "cmd");
    let edge = Arc::new(
        Edge::attach(&robot, "cmd", EdgeConfig::default(), None)
            .await
            .expect("edge"),
    );
    mapped(&robot).await;
    mapped(&controller).await;
    controller.arm().await.expect("arm");
    let lease = controller.grant_lease(cmd, None).await.expect("lease");
    robot
        .wait_for("robot sees the lease", WAIT, |s| s.lease(cmd).is_some())
        .await
        .expect("view");
    let tx = controller.chunk_publisher(&lease).await.expect("publisher");
    tokio::time::sleep(Duration::from_millis(200)).await;
    tx.send(chunk(&controller, 1024, 1, Duration::from_secs(2)))
        .expect("send");
    wait_until("chunk accepted", || edge.stats().accepted == 1).await;
    let stop = Arc::new(AtomicBool::new(false));
    let ticker = tick_at_1khz(edge.clone(), stop.clone(), None);
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(edge.tick().mode, EdgeMode::Driving);

    let World { host, .. } = world;
    let gone = Instant::now();
    host.shutdown().await;
    wait_until("the edge falls back without the host", || {
        edge.stats().mode(EdgeMode::Safe).entries == 1
    })
    .await;
    let after = gone.elapsed();
    stop.store(true, Ordering::Relaxed);
    ticker.join().expect("ticker");
    assert!(after < GRACE + Duration::from_secs(2), "after {after:?}");
    let stats = edge.stats();
    assert_eq!(stats.mode(EdgeMode::Hold).ticks, 0, "no hold: {stats:?}");
    assert_eq!(stats.safe_reports, 0, "nobody is left to tell");
    let tick = edge.tick();
    assert_eq!(tick.mode, EdgeMode::Safe);
    assert_eq!(tick.safe_behavior.as_deref(), Some("stop"));
}

async fn stream(p: &Participant, lease: &Lease, tag: u8, duration: Duration, warmup: Duration) {
    let mut started = None;
    stream_ahead(p, lease, tag, Duration::from_millis(50), warmup, || {
        started.get_or_insert_with(Instant::now).elapsed() < duration
    })
    .await;
}

async fn stream_ahead(
    p: &Participant,
    lease: &Lease,
    tag: u8,
    ahead: Duration,
    warmup: Duration,
    mut going: impl FnMut() -> bool,
) {
    let tx = p.chunk_publisher(lease).await.expect("publisher");
    tokio::time::sleep(warmup).await;
    let stride = tx.stride();
    let n = usize::try_from(ahead.as_millis()).expect("actions");
    let every = (ahead / 10).max(Duration::from_millis(10));
    while going() {
        let mut draft = chunk(p, n, tag, ahead + Duration::from_millis(100));
        draft.actions = Bytes::from(vec![tag; stride * n]);
        tx.send(draft).expect("send");
        tokio::time::sleep(every).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn child_process() {
    let Ok(spec) = std::env::var(CHILD) else {
        return;
    };
    let mut parts = spec.split(',');
    let base: std::net::SocketAddr = parts.next().expect("base").parse().expect("base");
    let session: SessionId = parts.next().expect("session").parse().expect("session");
    let tenant = TenantId::new(parts.next().expect("tenant")).expect("tenant");
    let key: AddressKey = parts.next().expect("key").parse().expect("key");
    let scenario = parts.next().expect("scenario").to_string();
    if scenario == "observe-applied" {
        let observer = join(
            base,
            &tenant,
            session,
            &key,
            "observer",
            vec![Role::Observer],
            PriorityClass::Scripted,
        )
        .await;
        observer
            .wait_for("the robot's parts", WAIT, |s| {
                s.part_at(&robot_id(), "cmd").is_some()
            })
            .await
            .expect("parts");
        let seen = Arc::new(Mutex::new(Vec::new()));
        let _applied = observer
            .subscribe_applied(
                &robot_id(),
                "cmd",
                SubscribeOptions {
                    on_sample: Some({
                        let seen = seen.clone();
                        Arc::new(move |r| {
                            if let (Ok(mut seen), Some(applied)) = (seen.lock(), r.sample.applied) {
                                seen.push((applied, r.sample.payload.first().copied()));
                            }
                        })
                    }),
                    ..SubscribeOptions::default()
                },
            )
            .await
            .expect("subscribe");
        println!("CHILD_READY");
        let driving = |seen: &[(rlmesh_session::wire::Applied, Option<u8>)]| {
            seen.iter()
                .filter(|(a, _)| a.present && a.mode == rlmesh_session::wire::EdgeMode::Driving)
                .count()
        };
        let started = Instant::now();
        while driving(&seen.lock().expect("seen")) <= 100 && started.elapsed() < WAIT {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let seen = seen.lock().expect("seen").clone();
        let present: Vec<_> = seen.iter().filter(|(a, _)| a.present).collect();
        let report = json!({
            "samples": seen.len(),
            "present": present.len(),
            "driving": seen.iter().filter(|(a, _)| a.mode == rlmesh_session::wire::EdgeMode::Driving).count(),
            "tokens": present.iter().map(|(a, _)| a.lease_token.0).collect::<std::collections::BTreeSet<_>>(),
            "tags": present.iter().filter_map(|(_, tag)| *tag).collect::<std::collections::BTreeSet<_>>(),
            "seq_ordered": present.windows(2).all(|w| w[0].0.chunk_seq <= w[1].0.chunk_seq),
            "absent_empty": seen.iter().filter(|(a, _)| !a.present).all(|(_, tag)| tag.is_none()),
        });
        println!("CHILD_REPORT {report}");
        observer.close().await;
        std::process::exit(0);
    }
    let controller = join(
        base,
        &tenant,
        session,
        &key,
        "remote-controller",
        vec![Role::Controller],
        PriorityClass::Model,
    )
    .await;
    bind(&controller, Fingerprint::from(70)).await;
    let armed = controller
        .wait_for("armed", WAIT, |s| s.mode == Mode::Armed)
        .await
        .expect("armed");
    let cmd = armed.part_at(&robot_id(), "cmd").expect("cmd").channel;
    match scenario.as_str() {
        "crash" => {
            let lease = controller.grant_lease(cmd, None).await.expect("lease");
            stream(&controller, &lease, 7, Duration::from_millis(600), WARMUP).await;
            std::process::exit(0);
        }
        "rebind" => {
            let lease = controller.grant_lease(cmd, None).await.expect("lease");
            stream(&controller, &lease, 7, Duration::from_millis(400), WARMUP).await;
            let view = controller
                .declare_binding(Fingerprint::from(71), r#"{"rev": 2}"#, vec![cmd], 0.0)
                .await
                .expect("rebind");
            let rebound = view.lease(cmd).expect("rebound").clone();
            assert!(rebound.token > lease.token);
            stream(
                &controller,
                &rebound,
                8,
                Duration::from_millis(400),
                Duration::ZERO,
            )
            .await;
            controller.release_lease(&rebound).await.expect("release");
        }
        "handover" => {
            let (arm, tcp) = (
                armed.part_at(&robot_id(), "arm").expect("arm").channel,
                armed.part_at(&robot_id(), "arm/tcp").expect("tcp").channel,
            );
            let joint = controller.grant_lease(arm, None).await.expect("arm");
            stream(&controller, &joint, 1, Duration::from_millis(400), WARMUP).await;
            let leases = controller
                .grant_leases(vec![tcp], vec![arm], None)
                .await
                .expect("switch");
            stream(
                &controller,
                &leases[0],
                2,
                Duration::from_millis(400),
                Duration::ZERO,
            )
            .await;
            controller.release_lease(&leases[0]).await.expect("release");
        }
        other => panic!("unknown scenario {other}"),
    }
    controller.close().await;
    std::process::exit(0);
}

struct Driven {
    robot: Participant,
    edge: Arc<Edge>,
    stop: Arc<AtomicBool>,
    ticker: Option<std::thread::JoinHandle<()>>,
    ticks: Arc<Mutex<Vec<EdgeTick>>>,
}

impl Driven {
    async fn start(world: &World, path: &str) -> Self {
        let robot = world.robot().await;
        let edge = Arc::new(
            Edge::attach(&robot, path, EdgeConfig::default(), None)
                .await
                .expect("edge"),
        );
        mapped(&robot).await;
        robot.arm().await.expect("arm");
        let stop = Arc::new(AtomicBool::new(false));
        let ticks = Arc::new(Mutex::new(Vec::new()));
        let ticker = tick_at_1khz(edge.clone(), stop.clone(), Some(ticks.clone()));
        Self {
            robot,
            edge,
            stop,
            ticker: Some(ticker),
            ticks,
        }
    }

    fn stop(&mut self) -> Vec<EdgeTick> {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(ticker) = self.ticker.take() {
            ticker.join().expect("ticker");
        }
        std::mem::take(&mut *self.ticks.lock().expect("ticks"))
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_controller_in_another_process_drives_the_edge_and_its_crash_falls_back() {
    let world = World::start().await;
    let mut driven = Driven::start(&world, "cmd").await;
    let mut child = world.child("crash", Stdio::null());
    let remote = ParticipantId::new("remote-controller").expect("id");
    wait_until("the remote controller's chunks drive the edge", || {
        driven.edge.stats().mode(EdgeMode::Driving).ticks > 100
    })
    .await;
    let cmd = channel(&driven.robot, "cmd");
    let snapshot = driven
        .robot
        .wait_for(
            "the lease ended after the controller process died",
            WAIT,
            |s| s.lease(cmd).is_none(),
        )
        .await
        .expect("ended");
    assert!(snapshot.lease(cmd).is_none());
    wait_until("the edge latches safe", || {
        driven.edge.stats().mode(EdgeMode::Safe).entries == 1
    })
    .await;
    let ticks = driven.stop();
    assert!(child.wait().expect("child").success());

    assert!(
        ticks
            .iter()
            .filter_map(|a| a.action.as_ref())
            .all(|q| q.chunk.source == remote && q.value[0] == 7),
        "every applied action is attributed to the remote controller"
    );
    assert!(
        ticks.iter().any(|t| t.action.is_some()),
        "the remote controller drove"
    );
    let stats = driven.edge.stats();
    assert_eq!(stats.mode(EdgeMode::Safe).entries, 1, "{stats:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_controller_in_another_process_rebinds_and_its_old_token_is_fenced() {
    let world = World::start().await;
    let mut driven = Driven::start(&world, "cmd").await;
    let mut child = world.child("rebind", Stdio::null());
    assert!(child.wait().expect("child").success());
    let ticks = driven.stop();
    let remote = ParticipantId::new("remote-controller").expect("id");
    assert_eq!(
        world
            .host
            .snapshot()
            .binding(&remote)
            .map(|b| b.fingerprint),
        Some(Fingerprint::from(71)),
        "the host records the new binding"
    );
    let dispatched: Vec<(u64, u8)> = ticks
        .iter()
        .filter(|t| t.mode == EdgeMode::Driving)
        .filter_map(|t| t.action.as_ref())
        .map(|a| (a.chunk.lease_token.0, a.value[0]))
        .collect();
    let first_new = dispatched
        .iter()
        .position(|(_, tag)| *tag == 8)
        .expect("the rebound token drove");
    assert!(first_new > 0, "the first binding drove first");
    let (old, new) = (dispatched[0].0, dispatched[first_new].0);
    assert!(new > old, "a fresh token: {old} -> {new}");
    assert!(
        dispatched[..first_new].iter().all(|d| *d == (old, 7)),
        "the first binding's chunks under its own token"
    );
    assert!(
        dispatched[first_new..].iter().all(|d| *d == (new, 8)),
        "nothing of the old token after the new one drove"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_group_hands_over_between_members_driven_from_another_process() {
    let world = World::start().await;
    let mut driven = Driven::start(&world, "arm").await;
    assert_eq!(driven.edge.channels().len(), 2, "the whole group");
    let (arm, tcp) = (
        channel(&driven.robot, "arm"),
        channel(&driven.robot, "arm/tcp"),
    );
    let mut child = world.child("handover", Stdio::null());
    assert!(child.wait().expect("child").success());
    let ticks = driven.stop();
    let handovers: Vec<_> = ticks.iter().filter_map(|t| t.handover.clone()).collect();
    assert_eq!(handovers.len(), 1, "{handovers:?}");
    assert_eq!((handovers[0].from, handovers[0].to), (arm, tcp));
    assert_eq!(handovers[0].group, "arm");
    let at = ticks
        .iter()
        .position(|t| t.handover.is_some())
        .expect("handover tick");
    let driving = |t: &EdgeTick| t.mode == EdgeMode::Driving && t.action.is_some();
    assert!(
        ticks[..at]
            .iter()
            .filter(|t| driving(t))
            .all(|t| t.channel == Some(arm)),
        "only the joint member drove before"
    );
    let after: Vec<_> = ticks[at..].iter().filter(|t| driving(t)).collect();
    assert!(!after.is_empty(), "the Cartesian member drove after");
    assert!(
        after.iter().all(|t| t.channel == Some(tcp)),
        "never the joint member again"
    );
    for t in &ticks {
        assert_eq!(t.applied.len(), 2);
        let present: Vec<_> = t.applied.iter().filter(|a| a.applied.present).collect();
        assert!(present.len() <= 1);
        if let Some(a) = present.first() {
            assert_eq!(Some(a.part), t.channel);
        }
    }
    assert_eq!(driven.edge.stats().handovers, 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn the_applied_stream_reaches_an_observer_in_another_process() {
    let world = World::start().await;
    let mut driven = Driven::start(&world, "cmd").await;
    let controller = world.controller("controller", PriorityClass::Model).await;
    mapped(&controller).await;
    let cmd = channel(&controller, "cmd");
    let mut child = world.child("observe-applied", Stdio::piped());
    let mut lines = BufReader::new(child.stdout.take().expect("stdout")).lines();
    let ready = tokio::task::spawn_blocking(move || {
        for line in lines.by_ref() {
            if line.as_ref().is_ok_and(|l| l.contains("CHILD_READY")) {
                return lines;
            }
        }
        panic!("the child never got ready");
    })
    .await
    .expect("ready");
    controller
        .wait_for("armed", WAIT, |s| s.mode == Mode::Armed)
        .await
        .expect("armed");
    let lease = controller.grant_lease(cmd, None).await.expect("lease");
    let report = tokio::task::spawn_blocking(move || {
        for line in ready {
            let line = line.expect("line");
            if let Some(json) = line.split_once("CHILD_REPORT ").map(|(_, j)| j.to_string()) {
                return serde_json::from_str::<serde_json::Value>(&json).expect("json");
            }
        }
        panic!("no report");
    });
    let tx = controller.chunk_publisher(&lease).await.expect("publisher");
    tokio::time::sleep(WARMUP).await;
    let stride = tx.stride();
    while !report.is_finished() {
        let mut draft = chunk(&controller, 50, 5, Duration::from_millis(150));
        draft.actions = Bytes::from(vec![5; stride * 50]);
        tx.send(draft).expect("send");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let report = report.await.expect("report");
    assert!(child.wait().expect("child").success());
    driven.stop();
    assert!(report["samples"].as_u64().expect("n") > 100, "{report}");
    assert!(report["present"].as_u64().expect("n") > 100, "{report}");
    assert!(report["driving"].as_u64().expect("n") > 100, "{report}");
    assert_eq!(report["tokens"], json!([lease.token.0]), "{report}");
    assert_eq!(report["tags"], json!([5]), "{report}");
    assert_eq!(report["seq_ordered"], json!(true), "{report}");
    assert_eq!(report["absent_empty"], json!(true), "{report}");
}
