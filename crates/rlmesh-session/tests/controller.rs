use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rlmesh_session::edge::{EdgeConfig, EdgeMode, Robot};
use rlmesh_session::spec::apply::{Tensor, Value};
use rlmesh_session::spec::{ControllerSpec, RunOptions};
use rlmesh_session::transport::open_local_listener;
use rlmesh_session::wire::{
    DType, LeaseToken, Mode, PriorityClass, ReasonCode, Role, Sample, SessionId, TenantId,
};
use rlmesh_session::{
    AuthorityEvent, Controller, ControllerConfig, HostConfig, InputStats, Observation, Parked,
    Participant, ParticipantConfig, Predictor, RunConfig, RunError, RunEvent, Sent, SessionHost,
    SkipReason, SystemMonotonicClock, TrafficClass, Transport, TransportConfig,
};

const WAIT: Duration = Duration::from_secs(10);

const UR10E: &str = r#"{
    "arm": {"kind": "joints", "count": 6, "fields": ["pos"], "hz": 500,
            "command": "position", "safe": "stop", "hold_max_ms": 100, "max_action_age_ms": 1000},
    "wrist/ft": {"kind": "wrench", "frame": "tool0", "hz": 500}
}"#;

const CONTROLLER: &str = r#"{
    "hz": 50,
    "inputs": {"q": {"kind": "joints", "at": "arm", "fields": ["pos"]},
               "ft": {"kind": "wrench", "at": "wrist/ft", "frame": "tool0"}},
    "actions": {"arm": {"kind": "joints", "at": "arm", "command": "position",
                        "hz": 100, "chunk": 5}}
}"#;

const WINDOW_CONTROLLER: &str = r#"{
    "hz": 50,
    "inputs": {"q": {"kind": "joints", "at": "arm", "fields": ["pos"]},
               "ft": {"kind": "wrench", "at": "wrist/ft", "frame": "tool0", "history": 4}},
    "actions": {"arm": {"kind": "joints", "at": "arm", "command": "position",
                        "hz": 100, "chunk": 5}}
}"#;

struct World {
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
        let (transport, base) = open_local_listener("127.0.0.1".parse().expect("ip"))
            .await
            .expect("transport");
        let tenant = TenantId::new("controller").expect("tenant");
        let session = SessionId::new();
        let mut config = HostConfig::new(tenant.clone(), session);
        config.clock = SystemMonotonicClock.shared();
        config.lease_grace = Duration::from_millis(300);
        config.health_log = None;
        configure(&mut config);
        let host = SessionHost::start(transport, config).await.expect("host");
        Self {
            base,
            tenant,
            session,
            host,
        }
    }

    async fn join(&self, id: &str, role: Role, priority: PriorityClass) -> Participant {
        self.join_with(id, role, priority, |_| {}).await
    }

    async fn join_with(
        &self,
        id: &str,
        role: Role,
        priority: PriorityClass,
        configure: impl FnOnce(&mut ParticipantConfig),
    ) -> Participant {
        let transport = Transport::open(&TransportConfig::per_class_tcp(self.base))
            .await
            .expect("transport");
        let mut config = ParticipantConfig::new(
            self.tenant.clone(),
            self.session,
            rlmesh_session::wire::ParticipantId::new(id).expect("id"),
            vec![role],
            priority,
        );
        config.clock = SystemMonotonicClock.shared();
        config.heartbeat_period = Duration::from_millis(20);
        config.credential = Some(self.host.credential());
        configure(&mut config);
        Participant::attach(transport, config)
            .await
            .expect("attach")
    }

    async fn robot(&self) -> Arc<Robot> {
        let p = self
            .join("ur10e", Role::Embodiment, PriorityClass::Scripted)
            .await;
        let robot = Robot::declare(p, UR10E, EdgeConfig::default())
            .await
            .expect("declare");
        robot.participant().arm().await.expect("arm");
        Arc::new(robot)
    }

    async fn controller(&self, id: &str, priority: PriorityClass) -> Arc<Controller> {
        self.controller_with(id, priority, |_| {}).await
    }

    async fn controller_with(
        &self,
        id: &str,
        priority: PriorityClass,
        configure: impl FnOnce(&mut ParticipantConfig),
    ) -> Arc<Controller> {
        let p = self
            .join_with(id, Role::Controller, priority, configure)
            .await;
        let options = RunOptions::named(id).robot("ur10e").expect("robot");
        let controller = Controller::bind(
            Arc::new(p),
            &ControllerSpec::parse(CONTROLLER).expect("controller"),
            &options,
            ControllerConfig::default(),
        )
        .await
        .expect("bind");
        Arc::new(controller)
    }
}

fn f32s(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

type Log = Arc<Mutex<Vec<(Instant, EdgeMode, Option<f32>, Option<LeaseToken>)>>>;

fn spin(robot: Arc<Robot>, stop: Arc<AtomicBool>, log: Log) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let clock = robot.participant().clock().clone();
        let mut q = [0.5_f32; 6];
        while !stop.load(Ordering::Relaxed) {
            let now = clock.now_ns();
            robot
                .publish("arm", now, &[&f32s(&q)])
                .expect("publish arm");
            robot
                .publish("wrist/ft", now, &[&f32s(&[0.0; 3]), &f32s(&[0.0; 3])])
                .expect("publish ft");
            let due = robot.due("arm").expect("due");
            let entry = match &due {
                Some(due) => {
                    let value = due
                        .action
                        .as_ref()
                        .map(|a| f32::from_le_bytes(a.value[..4].try_into().expect("4 bytes")));
                    if let Some(v) = value {
                        q[0] = v;
                    }
                    (
                        due.mode,
                        value,
                        due.action.as_ref().map(|a| a.chunk.lease_token),
                    )
                }
                None => (EdgeMode::Idle, None, None),
            };
            log.lock()
                .expect("log")
                .push((Instant::now(), entry.0, entry.1, entry.2));
            std::thread::sleep(Duration::from_millis(2));
        }
    })
}

struct Constant {
    target: f32,
    seen: usize,
}

impl Predictor for Constant {
    type Error = String;

    fn predict(
        &mut self,
        observation: Observation,
        _: i64,
    ) -> Result<Vec<(String, Value)>, String> {
        let Some(Value::Tensor(q)) = observation.value("q") else {
            return Err("no q".into());
        };
        assert_eq!(q.shape, [6]);
        self.seen += 1;
        Ok(vec![(
            "arm".into(),
            Value::Tensor(Tensor::from_f64(
                DType::F32,
                vec![5, 6],
                &[f64::from(self.target); 30],
            )),
        )])
    }
}

fn run_in_thread(
    controller: &Arc<Controller>,
    target: f32,
) -> std::thread::JoinHandle<(Result<(), RunError<String>>, usize)> {
    let controller = controller.clone();
    std::thread::spawn(move || {
        let mut model = Constant { target, seen: 0 };
        let result = controller.run(
            &mut model,
            RunConfig::default().duration(Duration::from_secs(30)),
        );
        (result, model.seen)
    })
}

async fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
    let started = Instant::now();
    while !done() {
        assert!(started.elapsed() < WAIT, "timed out waiting for {what}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// Has the controller take its leases, as a run does.
async fn take_leases(controller: &Controller) {
    controller.want_leases();
    wait_until("the leases", || controller.holds()).await;
}

fn driven_to(log: &Log, target: f32) -> bool {
    let log = log.lock().expect("log");
    log.len() >= 5
        && log
            .iter()
            .rev()
            .take(5)
            .all(|(_, mode, value, _)| *mode == EdgeMode::Driving && *value == Some(target))
}

#[tokio::test(flavor = "multi_thread")]
async fn a_bound_controller_runs_warm_before_authority_and_the_robot_applies_its_chunks() {
    let world = World::start().await;
    let robot = world.robot().await;
    let model = world.controller("model", PriorityClass::Model).await;
    assert!(model.binding().table().contains("binding model on ur10e"));
    assert!(!model.holds(), "no lease before the inputs are warm");

    let (stop, log): (_, Log) = (Arc::new(AtomicBool::new(false)), Arc::default());
    let robot_loop = spin(robot.clone(), stop.clone(), log.clone());
    let run = run_in_thread(&model, 1.5);
    wait_until("the robot driven by the controller", || {
        driven_to(&log, 1.5)
    })
    .await;
    assert!(model.holds());
    let stats = model.stats();
    assert!(stats.completions > 0 && stats.chunks_sent > 0, "{stats:?}");
    assert_eq!(stats.send_errors, 0);

    model.stop();
    let (result, seen) = run.join().expect("run thread");
    result.expect("a clean stop");
    assert!(seen > 0);
    wait_until("the lease released", || !model.holds()).await;
    stop.store(true, Ordering::Relaxed);
    robot_loop.join().expect("robot loop");
    let safe = robot.edge_stats("arm").expect("stats").mode(EdgeMode::Safe);
    assert_eq!(safe.entries, 0, "a release never latches safe");
}

fn edge_mode(log: &Log) -> Option<EdgeMode> {
    log.lock().expect("log").last().map(|(_, mode, ..)| *mode)
}

fn parked_events(
    controller: &Controller,
    seen: &mut Vec<RunEvent>,
) -> Vec<(String, String, String)> {
    seen.extend(controller.drain_events());
    seen.iter()
        .filter_map(|e| match e {
            RunEvent::Parked { part, by, message } => {
                Some((part.clone(), by.clone(), message.clone()))
            }
            _ => None,
        })
        .collect()
}

async fn stays_parked(world: &World, controller: &Controller, log: &Log, n: u64) {
    let (skipped, sent) = {
        let stats = controller.stats();
        (stats.skipped(SkipReason::Parked), stats.chunks_sent)
    };
    wait_until("parked starts with the arm safe", || {
        controller.stats().skipped(SkipReason::Parked) >= skipped + n
            && edge_mode(log) == Some(EdgeMode::Safe)
    })
    .await;
    assert!(!controller.holds_any());
    assert_eq!(controller.stats().chunks_sent, sent, "sent while parked");
    assert!(
        world.host.snapshot().leases.is_empty(),
        "nobody holds the arm"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn an_operator_preempts_the_model_which_stays_stopped_until_resumed() {
    let world = World::start_with(|config| config.rearm_robots = true).await;
    let robot = world.robot().await;
    let model = world.controller("model", PriorityClass::Model).await;
    let operator = world.controller("operator", PriorityClass::Operator).await;
    let (stop, log): (_, Log) = (Arc::new(AtomicBool::new(false)), Arc::default());
    let robot_loop = spin(robot.clone(), stop.clone(), log.clone());
    let run = run_in_thread(&model, 1.0);
    wait_until("the model driving", || driven_to(&log, 1.0)).await;
    let model_token = model.leases()[0].token;

    take_leases(&operator).await;
    let leases = operator.leases();
    assert!(leases[0].token > model_token);
    wait_until("the model's lease gone", || !model.holds()).await;
    let operator_driving = Arc::new(AtomicBool::new(true));
    let streaming = {
        let (operator, driving) = (operator.clone(), operator_driving.clone());
        std::thread::spawn(move || {
            while driving.load(Ordering::Relaxed) {
                if let Ok((observation, at)) = operator.observe() {
                    let value = Value::Tensor(Tensor::from_f64(DType::F32, vec![5, 6], &[2.0; 30]));
                    operator
                        .send(&[("arm".into(), value)], &observation.meta.based_on, at)
                        .expect("send");
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        })
    };
    wait_until("the operator driving", || driven_to(&log, 2.0)).await;
    let operator_id = operator.participant().id().clone();
    let taken = Parked {
        part: "ur10e:arm".into(),
        by: operator_id.clone(),
        priority: PriorityClass::Operator,
    };
    assert_eq!(model.parked(), vec![taken.clone()]);
    let mut events = Vec::new();
    wait_until("the model says it is parked", || {
        !parked_events(&model, &mut events).is_empty()
    })
    .await;
    assert_eq!(
        parked_events(&model, &mut events),
        vec![(
            "ur10e:arm".to_string(),
            "operator".to_string(),
            "ur10e:arm was taken by operator (operator): this controller commands none of its \
             parts until it is handed back or the controller resumed"
                .to_string()
        )]
    );
    assert!(model.stats().skipped(SkipReason::Parked) > 0);

    operator_driving.store(false, Ordering::Relaxed);
    streaming.join().expect("operator thread");
    operator.release().await.expect("release");
    stays_parked(&world, &model, &log, 25).await;
    assert_eq!(model.parked(), vec![taken.clone()]);

    assert_eq!(model.resume(), vec!["ur10e:arm".to_string()]);
    assert!(model.parked().is_empty());
    wait_until("the model driving again", || driven_to(&log, 1.0)).await;
    let tokens: Vec<LeaseToken> = log
        .lock()
        .expect("log")
        .iter()
        .filter_map(|(_, _, value, token)| (*value == Some(1.0)).then_some(*token).flatten())
        .collect();
    let last = *tokens.last().expect("model tokens");
    assert!(last > leases[0].token, "a fresh token after the hand-back");
    assert!(tokens.contains(&model_token));

    take_leases(&operator).await;
    wait_until("the model preempted", || !model.holds()).await;
    operator.participant().set_heartbeats_enabled(false);
    drop(operator);
    wait_until("the operator's lease lapsed", || {
        world.host.snapshot().leases.is_empty()
    })
    .await;
    stays_parked(&world, &model, &log, 25).await;
    assert_eq!(model.parked(), vec![taken]);
    assert_eq!(parked_events(&model, &mut events).len(), 2, "{events:#?}");
    assert_eq!(model.resume(), vec!["ur10e:arm".to_string()]);
    wait_until("the model driving after a resume", || driven_to(&log, 1.0)).await;

    model.stop();
    run.join().expect("run thread").0.expect("clean stop");
    stop.store(true, Ordering::Relaxed);
    robot_loop.join().expect("robot loop");
}

#[tokio::test(flavor = "multi_thread")]
async fn every_other_loss_leaves_the_model_asking_again() {
    let world = World::start_with(|config| config.rearm_robots = true).await;
    let robot = world.robot().await;
    let (stop, log): (_, Log) = (Arc::new(AtomicBool::new(false)), Arc::default());
    let robot_loop = spin(robot.clone(), stop.clone(), log.clone());
    let other = world.controller("other", PriorityClass::Model).await;
    take_leases(&other).await;
    let model = world.controller("model", PriorityClass::Model).await;
    let run = run_in_thread(&model, 1.0);
    wait_until("the model waiting for the arm", || {
        model.stats().skipped(SkipReason::NoLease) >= 10
    })
    .await;
    assert!(model.parked().is_empty());
    other.release().await.expect("release");
    wait_until("the model driving once the arm is free", || {
        driven_to(&log, 1.0)
    })
    .await;

    robot.participant().disarm().await.expect("disarm");
    wait_until("the lease voided", || !model.holds_any()).await;
    robot.participant().arm().await.expect("arm");
    let armed = Instant::now();
    wait_until("the model driving after the arm", || {
        model.holds() && driven_since(&log, 1.0, armed)
    })
    .await;

    model.participant().set_heartbeats_enabled(false);
    wait_until("the model's lease lapsed", || {
        world.host.snapshot().leases.is_empty()
    })
    .await;
    model.participant().set_heartbeats_enabled(true);
    let back = Instant::now();
    wait_until("the model driving after its lapse", || {
        model.holds() && driven_since(&log, 1.0, back)
    })
    .await;
    assert!(model.parked().is_empty());
    assert_eq!(model.stats().skipped(SkipReason::Parked), 0);

    model.stop();
    run.join().expect("run thread").0.expect("clean stop");
    stop.store(true, Ordering::Relaxed);
    robot_loop.join().expect("robot loop");
}

struct Failing(usize);

impl Predictor for Failing {
    type Error = String;

    fn predict(&mut self, _: Observation, _: i64) -> Result<Vec<(String, Value)>, String> {
        self.0 += 1;
        if self.0 == 3 {
            return Err("the model crashed".into());
        }
        Ok(vec![(
            "arm".into(),
            Value::Tensor(Tensor::from_f64(DType::F32, vec![5, 6], &[0.25; 30])),
        )])
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_failing_model_stops_sending_and_lets_go_of_the_robot() {
    let world = World::start().await;
    let robot = world.robot().await;
    let model = world.controller("model", PriorityClass::Model).await;
    let (stop, log): (_, Log) = (Arc::new(AtomicBool::new(false)), Arc::default());
    let robot_loop = spin(robot.clone(), stop.clone(), log.clone());
    let result = {
        let model = model.clone();
        tokio::task::spawn_blocking(move || {
            model.run(&mut Failing(0), RunConfig::default().duration(WAIT))
        })
        .await
        .expect("run")
    };
    assert!(matches!(result, Err(RunError::Predict(ref e)) if e == "the model crashed"));
    assert!(!model.holds());
    assert!(model.leases().is_empty());
    let mut read = None;
    wait_until("fresh inputs", || {
        read = model.observe().ok();
        read.is_some()
    })
    .await;
    let (observation, at) = read.expect("just read");
    let wrong = Value::Tensor(Tensor::from_f64(DType::F32, vec![6], &[0.0; 6]));
    let err = model
        .send(&[("arm".into(), wrong)], &observation.meta.based_on, at)
        .expect_err("[6] is not [5, 6]");
    assert!(err.to_string().contains("expected [5, 6]"), "{err}");
    stop.store(true, Ordering::Relaxed);
    robot_loop.join().expect("robot loop");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_local_estop_stops_the_robot_at_once_and_reaches_the_host_before_its_clear() {
    let world = World::start().await;
    let robot = world.robot().await;
    let model = world.controller("model", PriorityClass::Model).await;
    let (stop, log): (_, Log) = (Arc::new(AtomicBool::new(false)), Arc::default());
    let robot_loop = spin(robot.clone(), stop.clone(), log.clone());
    let run = run_in_thread(&model, 1.5);
    wait_until("the robot driven by the controller", || {
        driven_to(&log, 1.5)
    })
    .await;

    robot.estop("button");
    let latched_at = Instant::now();
    robot.clear_estop();
    wait_until("the edge in ESTOP", || {
        log.lock()
            .expect("log")
            .iter()
            .any(|(at, mode, ..)| *at >= latched_at && *mode == EdgeMode::Estop)
    })
    .await;
    let p = robot.participant();
    let view = p
        .wait_for("ESTOP, cleared", WAIT, |s| {
            s.mode == Mode::Estop && s.mode_reason.code == ReasonCode::EstopCleared
        })
        .await
        .expect("cleared");
    assert!(!view.estop_latched);
    assert!(
        view.ended
            .iter()
            .any(|e| { e.reason.code == ReasonCode::VoidedByEstop && e.reason.by == "ur10e" })
    );
    p.disarm().await.expect("disarm");
    p.arm().await.expect("arm");
    let resumed = Instant::now();
    wait_until("driven again", || {
        driven_to(&log, 1.5)
            && log
                .lock()
                .expect("log")
                .last()
                .is_some_and(|e| e.0 > resumed)
    })
    .await;
    model.stop();
    run.join().expect("run thread").0.expect("a clean stop");
    stop.store(true, Ordering::Relaxed);
    robot_loop.join().expect("robot loop");
}

#[tokio::test(flavor = "multi_thread")]
async fn an_estop_returns_once_the_robots_edge_applied_it() {
    let world = World::start().await;
    let robot = world.robot().await;
    let (stop, log): (_, Log) = (Arc::new(AtomicBool::new(false)), Arc::default());
    let robot_loop = spin(robot.clone(), stop.clone(), log.clone());
    let operator = world
        .join("operator", Role::Controller, PriorityClass::Operator)
        .await;
    operator
        .wait_for("the robot's parts", WAIT, |s| !s.parts.is_empty())
        .await
        .expect("parts");
    operator.estop("test").await.expect("estop");
    let modes = robot.edge_stats("arm").expect("an edge").modes;
    let stopped = modes.iter().find(|(mode, _)| *mode == EdgeMode::Estop);
    assert!(stopped.is_some_and(|(_, stats)| stats.ticks > 0));
    stop.store(true, Ordering::Relaxed);
    robot_loop.join().expect("robot loop");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_run_stops_with_session_lost_when_its_robot_is_lost() {
    let world = World::start().await;
    let robot = world.robot().await;
    let model = world.controller("model", PriorityClass::Model).await;
    let (stop, log): (_, Log) = (Arc::new(AtomicBool::new(false)), Arc::default());
    let robot_loop = spin(robot.clone(), stop.clone(), log.clone());
    let run = run_in_thread(&model, 1.5);
    wait_until("the robot driven by the controller", || {
        driven_to(&log, 1.5)
    })
    .await;
    stop.store(true, Ordering::Relaxed);
    robot_loop.join().expect("robot loop");
    let robot = Arc::try_unwrap(robot).ok().expect("the only handle");
    let transport = robot.participant().transport().clone();
    drop(robot);
    transport.close().await.expect("close");
    let (result, _) = tokio::task::spawn_blocking(move || run.join().expect("run thread"))
        .await
        .expect("join");
    assert!(
        matches!(result, Err(RunError::Lost(ref r)) if r.code == ReasonCode::RobotLost),
        "{result:?}"
    );
    assert!(!model.holds());
}

#[tokio::test(flavor = "multi_thread")]
async fn camera_frames_keep_flowing_under_a_send_ceiling_and_a_contract() {
    let world = World::start().await;
    let p = world
        .join("ur10e", Role::Embodiment, PriorityClass::Scripted)
        .await;
    let robot = Robot::declare(
        p,
        r#"{"cam": {"kind": "camera", "width": 32, "height": 24, "hz": 20,
                    "send": "latest(hz=20)"}}"#,
        EdgeConfig::default(),
    )
    .await
    .expect("declare");
    let watcher = world
        .join("watcher", Role::Controller, PriorityClass::Model)
        .await;
    let controller = Controller::bind(
        Arc::new(watcher),
        &ControllerSpec::parse(r#"{"hz": 50, "inputs": {"cam": {"kind": "camera", "at": "cam"}}}"#)
            .expect("controller"),
        &RunOptions::named("watcher").robot("ur10e").expect("robot"),
        ControllerConfig::default(),
    )
    .await
    .expect("bind");
    let frame = vec![7_u8; 32 * 24 * 3];
    let clock = robot.participant().clock().clone();
    let mut newest = 0;
    let started = Instant::now();
    while newest < 10 {
        assert!(started.elapsed() < WAIT, "frames stopped at seq {newest}");
        robot
            .publish("cam", clock.now_ns(), &[&frame])
            .expect("offer");
        tokio::time::sleep(Duration::from_millis(30)).await;
        if let Ok((observation, _)) = controller.observe() {
            newest = observation.meta.based_on[0].seq_last;
        }
    }
}

const EYE: &str = r#"{
    "eyes": {"kind": "joints", "names": ["pan", "tilt"], "fields": ["pos"], "hz": 500,
             "command": "position", "safe": "hold", "hold_max_ms": 100}
}"#;

const EYES: &str = r#"{
    "hz": 50,
    "actions": {
        "one": {"kind": "joints", "at": "eye-1:eyes", "command": "position", "hz": 100,
                "chunk": 5},
        "two": {"kind": "joints", "at": "eye-2:eyes", "command": "position", "hz": 100,
                "chunk": 5}
    }
}"#;

struct Gaze {
    target: f32,
}

impl Predictor for Gaze {
    type Error = String;

    fn predict(&mut self, _: Observation, _: i64) -> Result<Vec<(String, Value)>, String> {
        let gaze = || {
            Value::Tensor(Tensor::from_f64(
                DType::F32,
                vec![5, 2],
                &[f64::from(self.target); 10],
            ))
        };
        Ok(vec![("one".into(), gaze()), ("two".into(), gaze())])
    }
}

fn spin_eye(robot: Arc<Robot>, stop: Arc<AtomicBool>, log: Log) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let clock = robot.participant().clock().clone();
        let mut gaze = [0.0_f32; 2];
        while !stop.load(Ordering::Relaxed) {
            let _ = robot.publish("eyes", clock.now_ns(), &[&f32s(&gaze)]);
            let due = robot.due("eyes").ok().flatten();
            let entry = match &due {
                Some(due) => {
                    let value = due
                        .action
                        .as_ref()
                        .map(|a| f32::from_le_bytes(a.value[..4].try_into().expect("4 bytes")));
                    if let Some(v) = value {
                        gaze[0] = v;
                    }
                    (
                        due.mode,
                        value,
                        due.action.as_ref().map(|a| a.chunk.lease_token),
                    )
                }
                None => (EdgeMode::Idle, None, None),
            };
            log.lock()
                .expect("log")
                .push((Instant::now(), entry.0, entry.1, entry.2));
            std::thread::sleep(Duration::from_millis(2));
        }
    })
}

fn driven_since(log: &Log, target: f32, since: Instant) -> bool {
    let log = log.lock().expect("log");
    let recent: Vec<_> = log.iter().filter(|(at, ..)| *at >= since).collect();
    recent.len() >= 5
        && recent
            .iter()
            .rev()
            .take(5)
            .all(|(_, mode, value, _)| *mode == EdgeMode::Driving && *value == Some(target))
}

#[tokio::test(flavor = "multi_thread")]
async fn one_controller_drives_two_eyes_and_neither_once_one_drops_off() {
    let world = World::start_with(|config| config.rearm_robots = true).await;
    let eye = |name: &'static str| {
        let world = &world;
        async move {
            let p = world
                .join(name, Role::Embodiment, PriorityClass::Scripted)
                .await;
            Arc::new(
                Robot::declare(p, EYE, EdgeConfig::default())
                    .await
                    .expect("declare"),
            )
        }
    };
    let (one, two) = (eye("eye-1").await, eye("eye-2").await);
    one.participant().arm().await.expect("arm");

    let p = world
        .join("tracker", Role::Controller, PriorityClass::Model)
        .await;
    let tracker = Arc::new(
        Controller::bind(
            Arc::new(p),
            &ControllerSpec::parse(EYES).expect("controller"),
            &RunOptions::named("tracker"),
            ControllerConfig::default(),
        )
        .await
        .expect("one binding over both eyes"),
    );
    let stop = Arc::new(AtomicBool::new(false));
    let (log_one, log_two): (Log, Log) = (Arc::default(), Arc::default());
    let loop_one = spin_eye(one.clone(), stop.clone(), log_one.clone());
    let stop_two = Arc::new(AtomicBool::new(false));
    let loop_two = spin_eye(two.clone(), stop_two.clone(), log_two.clone());
    let run = {
        let tracker = tracker.clone();
        std::thread::spawn(move || {
            tracker.run(
                &mut Gaze { target: 0.25 },
                RunConfig::default().duration(Duration::from_secs(60)),
            )
        })
    };
    let started = Instant::now();
    wait_until("both eyes driven by one controller", || {
        driven_since(&log_one, 0.25, started) && driven_since(&log_two, 0.25, started)
    })
    .await;

    let mut events = world.host.events();
    two.participant().set_heartbeats_enabled(false);
    stop_two.store(true, Ordering::Relaxed);
    loop_two.join().expect("eye 2 loop");
    let eye_two = rlmesh_session::wire::ParticipantId::new("eye-2").expect("id");
    wait_until("the host loses eye 2", || {
        world
            .host
            .snapshot()
            .participant(&eye_two)
            .is_some_and(|p| !p.present)
    })
    .await;
    wait_until("the other eye safe", || {
        edge_mode(&log_one) == Some(EdgeMode::Safe)
    })
    .await;
    let sent = tracker.stats().chunks_sent;
    let skipped = tracker.stats().skipped(SkipReason::NoLease);
    wait_until("starts skipped", || {
        tracker.stats().skipped(SkipReason::NoLease)
            + tracker.stats().skipped(SkipReason::PublisherGone)
            >= skipped + 10
    })
    .await;
    assert_eq!(tracker.stats().chunks_sent, sent);
    let eye_one = rlmesh_session::wire::ParticipantId::new("eye-1").expect("id");
    let mut told = Vec::new();
    loop {
        let event = match events.try_recv() {
            Ok(event) => event,
            Err(tokio::sync::broadcast::error::TryRecvError::Empty) => break,
            Err(err) => panic!("the host's events: {err}"),
        };
        told.push(event.to_string());
        match event {
            AuthorityEvent::ModeChanged { to, reason, .. } => assert!(
                !matches!(to, Mode::Safe | Mode::Estop),
                "one lost eye stopped the session: {reason}"
            ),
            AuthorityEvent::LeaseEnded { part, reason, .. } => assert!(
                !(part.starts_with("eye-1:") && reason.by == "eye-2"),
                "losing eye 2 ended eye 1's lease: {reason}"
            ),
            AuthorityEvent::RobotHeld { robot, reason } => assert!(
                !(robot == eye_one && reason.by == "eye-2"),
                "losing eye 2 held eye 1: {reason}"
            ),
            _ => {}
        }
    }
    assert!(
        told.iter().any(|e| e.contains("eye-2")),
        "the host told of eye 2's loss: {told:?}"
    );
    assert_ne!(
        world.host.snapshot().mode,
        Mode::Safe,
        "one lost eye never stops the session"
    );
    assert!(!run.is_finished(), "the controller keeps running");

    tracker.stop();
    run.join().expect("run thread").expect("a clean stop");
    stop.store(true, Ordering::Relaxed);
    loop_one.join().expect("eye 1 loop");
}

const EYE_ONE: &str = r#"{
    "hz": 50,
    "actions": {
        "one": {"kind": "joints", "at": "eye-1:eyes", "command": "position", "hz": 100,
                "chunk": 5}
    }
}"#;

#[tokio::test(flavor = "multi_thread")]
async fn an_operator_taking_one_eye_stops_the_tracker_on_both_until_it_is_resumed() {
    let world = World::start_with(|config| config.rearm_robots = true).await;
    let eye = |name: &'static str| {
        let world = &world;
        async move {
            let p = world
                .join(name, Role::Embodiment, PriorityClass::Scripted)
                .await;
            Arc::new(
                Robot::declare(p, EYE, EdgeConfig::default())
                    .await
                    .expect("declare"),
            )
        }
    };
    let (one, two) = (eye("eye-1").await, eye("eye-2").await);
    one.participant().arm().await.expect("arm");
    let bind = |name: &'static str, controller: &'static str, priority| {
        let world = &world;
        async move {
            let p = world.join(name, Role::Controller, priority).await;
            Arc::new(
                Controller::bind(
                    Arc::new(p),
                    &ControllerSpec::parse(controller).expect("controller"),
                    &RunOptions::named(name),
                    ControllerConfig::default(),
                )
                .await
                .expect("bind"),
            )
        }
    };
    let tracker = bind("tracker", EYES, PriorityClass::Model).await;
    let operator = bind("operator", EYE_ONE, PriorityClass::Operator).await;
    let stop = Arc::new(AtomicBool::new(false));
    let (log_one, log_two): (Log, Log) = (Arc::default(), Arc::default());
    let loops = [
        spin_eye(one.clone(), stop.clone(), log_one.clone()),
        spin_eye(two.clone(), stop.clone(), log_two.clone()),
    ];
    let run = {
        let tracker = tracker.clone();
        std::thread::spawn(move || {
            tracker.run(
                &mut Gaze { target: 0.25 },
                RunConfig::default().duration(Duration::from_secs(60)),
            )
        })
    };
    let started = Instant::now();
    wait_until("both eyes driven", || {
        driven_since(&log_one, 0.25, started) && driven_since(&log_two, 0.25, started)
    })
    .await;

    take_leases(&operator).await;
    operator.release().await.expect("and lets go");
    wait_until("both eyes safe", || {
        edge_mode(&log_one) == Some(EdgeMode::Safe) && edge_mode(&log_two) == Some(EdgeMode::Safe)
    })
    .await;
    let parked: Vec<String> = tracker.parked().into_iter().map(|p| p.part).collect();
    assert_eq!(parked, ["eye-1:eyes"]);
    let before = tracker.stats();
    wait_until("starts parked", || {
        tracker.stats().skipped(SkipReason::Parked) >= before.skipped(SkipReason::Parked) + 10
    })
    .await;
    let stats = tracker.stats();
    assert_eq!(stats.chunks_sent, before.chunks_sent);
    assert!(stats.parked > before.parked);
    assert!(world.host.snapshot().leases.is_empty());

    assert_eq!(tracker.resume(), vec!["eye-1:eyes".to_string()]);
    let resumed = Instant::now();
    wait_until("both eyes driven again", || {
        driven_since(&log_one, 0.25, resumed) && driven_since(&log_two, 0.25, resumed)
    })
    .await;

    let parked = tracker.stats().parked;
    let sent = tracker.stats().chunks_sent;
    wait_until("more chunks", || tracker.stats().chunks_sent > sent).await;
    assert_eq!(tracker.stats().parked, parked, "the count ended with it");

    tracker.stop();
    run.join().expect("run thread").expect("a clean stop");
    stop.store(true, Ordering::Relaxed);
    for spin in loops {
        spin.join().expect("eye loop");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn an_sdk_robot_the_host_dropped_joins_again_on_its_own() {
    use rlmesh_session::address::Address;
    use rlmesh_session::sdk;
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "warn".into()),
        )
        .with_test_writer()
        .try_init();
    let host = sdk::EmbeddedHost::start(
        &Address::session(":0").expect("address"),
        Duration::from_millis(300),
    )
    .await
    .expect("host");
    let address = host.address().clone();
    let join = |name: &'static str| {
        let address = address.clone();
        async move {
            let slot: sdk::RobotSlot = Arc::new(Mutex::new(Some(Arc::new(
                sdk::connect_robot(&address, name, EYE, WAIT)
                    .await
                    .expect("declare"),
            ))));
            let keeper = sdk::keep_joined(slot.clone(), address, name.into(), EYE.into());
            (slot, keeper)
        }
    };
    let ((one, keep_one), (two, keep_two)) = (join("eye-1").await, join("eye-2").await);
    let current = |slot: &sdk::RobotSlot| slot.lock().expect("slot").clone().expect("robot");
    current(&one).participant().arm().await.expect("arm");
    let joined = address
        .join(
            "tracker",
            vec![Role::Controller],
            PriorityClass::Model,
            WAIT,
        )
        .await
        .expect("join");
    let tracker = Arc::new(
        Controller::bind(
            Arc::new(joined),
            &ControllerSpec::parse(EYES).expect("controller"),
            &RunOptions::named("tracker"),
            ControllerConfig::default(),
        )
        .await
        .expect("one binding over both eyes"),
    );
    let spin = |slot: sdk::RobotSlot, stop: Arc<AtomicBool>, log: Log| {
        std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                let robot = slot.lock().expect("slot").clone().expect("robot");
                let now = robot.participant().clock().now_ns();
                let _ = robot.publish("eyes", now, &[&f32s(&[0.0, 0.0])]);
                let due = robot.due("eyes").ok().flatten();
                let value = due
                    .as_ref()
                    .and_then(|d| d.action.as_ref())
                    .map(|a| f32::from_le_bytes(a.value[..4].try_into().expect("4 bytes")));
                let mode = due.map_or(EdgeMode::Idle, |d| d.mode);
                log.lock()
                    .expect("log")
                    .push((Instant::now(), mode, value, None));
                std::thread::sleep(Duration::from_millis(2));
            }
        })
    };
    let stop = Arc::new(AtomicBool::new(false));
    let (log_one, log_two): (Log, Log) = (Arc::default(), Arc::default());
    let loops = [
        spin(one.clone(), stop.clone(), log_one.clone()),
        spin(two.clone(), stop.clone(), log_two.clone()),
    ];
    let run = {
        let tracker = tracker.clone();
        std::thread::spawn(move || {
            tracker.run(
                &mut Gaze { target: 0.25 },
                RunConfig::default().duration(Duration::from_secs(60)),
            )
        })
    };
    let started = Instant::now();
    wait_until("both eyes driven", || {
        driven_since(&log_one, 0.25, started) && driven_since(&log_two, 0.25, started)
    })
    .await;

    let first = current(&two);
    first.participant().set_heartbeats_enabled(false);
    wait_until("eye 2 joined again", || {
        !Arc::ptr_eq(&current(&two), &first)
    })
    .await;
    drop(first);
    let back = Instant::now();
    let driver = current(&one);
    driver.participant().arm().await.expect("a no-op");
    let eye_two = current(&two).participant().id().clone();
    wait_until("the controller sees eye 2 held", || {
        tracker.held_refusals().iter().any(|(r, _)| *r == eye_two)
    })
    .await;
    let (_, why) = tracker.held_refusals().remove(0);
    assert!(why.contains("robot.rearm(\"eye-2\")"), "{why}");
    wait_until("the run reports the hold", || {
        tracker.drain_events().iter().any(
            |e| matches!(e, rlmesh_session::RunEvent::RobotHeld { message } if message.contains("eye-2")),
        )
    })
    .await;
    driver
        .participant()
        .rearm(&eye_two)
        .await
        .expect("re-arm eye 2");
    wait_until("the controller sees eye 2 re-armed", || {
        tracker.held_refusals().is_empty()
    })
    .await;
    wait_until("eye 2 driven again", || driven_since(&log_two, 0.25, back)).await;
    wait_until("eye 1 driven again", || driven_since(&log_one, 0.25, back)).await;

    tracker.stop();
    run.join().expect("run thread").expect("a clean stop");
    stop.store(true, Ordering::Relaxed);
    for spin in loops {
        spin.join().expect("eye loop");
    }
    keep_one.abort();
    keep_two.abort();
    host.close().await.expect("close");
}

const COMMAND_ONLY: &str = r#"{
    "hz": 50,
    "actions": {"arm": {"kind": "joints", "at": "arm", "command": "position",
                        "hz": 100, "chunk": 5}}
}"#;

fn command_values() -> Vec<(String, Value)> {
    let tensor = Tensor::from_f64(DType::F32, vec![5, 6], &[0.0; 30]);
    vec![("arm".into(), Value::Tensor(tensor))]
}

/// [`COMMAND_ONLY`] with chunks that live 500 ms, so a loaded machine's transit and clock error
/// cannot expire one on its way.
const LONG_CHUNKS: &str = r#"{
    "hz": 50,
    "actions": {"arm": {"kind": "joints", "at": "arm", "command": "position",
                        "hz": 100, "chunk": 50}}
}"#;

fn long_chunk_values() -> Vec<(String, Value)> {
    let tensor = Tensor::from_f64(DType::F32, vec![50, 6], &[0.0; 300]);
    vec![("arm".into(), Value::Tensor(tensor))]
}

#[tokio::test(flavor = "multi_thread")]
async fn the_first_chunk_after_a_grant_is_accepted() {
    let world = World::start().await;
    let robot = world.robot().await;
    for round in 0..5 {
        let id = format!("op{round}");
        let p = world
            .join(&id, Role::Controller, PriorityClass::Operator)
            .await;
        let options = RunOptions::named(&id).robot("ur10e").expect("robot");
        let controller = Controller::bind(
            Arc::new(p),
            &ControllerSpec::parse(LONG_CHUNKS).expect("controller"),
            &options,
            ControllerConfig::default(),
        )
        .await
        .expect("bind");
        take_leases(&controller).await;
        let leases = controller.leases();
        wait_until("the robot's view to carry the granted lease", || {
            let view = robot.participant().authority();
            leases.iter().all(|lease| {
                view.as_ref()
                    .and_then(|view| view.lease(lease.channel))
                    .is_some_and(|held| held.token == lease.token)
            })
        })
        .await;
        let before = robot.edge_stats("arm").expect("stats").accepted;
        wait_until("the first chunk sent", || {
            let now = controller.participant().session_now_ns();
            let sent = controller
                .send(&long_chunk_values(), &[], now)
                .expect("send");
            matches!(sent[0].1, Sent::Seq(_))
        })
        .await;
        wait_until("the first chunk reaches the edge", || {
            let stats = robot.edge_stats("arm").expect("stats");
            stats.accepted > before || stats.rejected_total() > 0
        })
        .await;
        let stats = robot.edge_stats("arm").expect("stats");
        assert_eq!(stats.rejected_total(), 0, "round {round}: {stats:?}");
        controller.release().await.expect("release");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_bind_without_a_limit_completes() {
    let world = World::start().await;
    let _robot = world.robot().await;
    let p = world
        .join("unhurried", Role::Controller, PriorityClass::Operator)
        .await;
    let controller = Controller::bind(
        Arc::new(p),
        &ControllerSpec::parse(COMMAND_ONLY).expect("controller"),
        &RunOptions::named("unhurried")
            .robot("ur10e")
            .expect("robot"),
        ControllerConfig {
            bind_timeout: Duration::MAX,
            ..ControllerConfig::default()
        },
    )
    .await
    .expect("bind");
    take_leases(&controller).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn binding_to_a_robot_that_never_appears_names_it() {
    let world = World::start().await;
    let _robot = world.robot().await;
    let p = world
        .join("waiter", Role::Controller, PriorityClass::Model)
        .await;
    let Err(err) = Controller::bind(
        Arc::new(p),
        &ControllerSpec::parse(COMMAND_ONLY).expect("controller"),
        &RunOptions::named("waiter").robot("ghost").expect("robot"),
        ControllerConfig {
            bind_timeout: Duration::from_millis(100),
            ..ControllerConfig::default()
        },
    )
    .await
    else {
        panic!("bound");
    };
    assert!(
        err.to_string()
            .contains("waiting for robot ghost to declare its parts"),
        "{err}"
    );
}
#[tokio::test(flavor = "multi_thread")]
async fn a_bind_with_no_robot_yet_names_the_robots_its_entries_name() {
    let world = World::start().await;
    let controller = r#"{"hz": 50,
        "inputs": {"q": {"kind": "joints", "at": "b:arm", "fields": ["pos"]}},
        "actions": {"arm": {"kind": "joints", "at": "a:arm", "command": "position"}}}"#;
    let p = world
        .join("tracker", Role::Controller, PriorityClass::Model)
        .await;
    let Err(err) = Controller::bind(
        Arc::new(p),
        &ControllerSpec::parse(controller).expect("controller"),
        &RunOptions::named("tracker"),
        ControllerConfig {
            bind_timeout: Duration::from_millis(100),
            ..ControllerConfig::default()
        },
    )
    .await
    else {
        panic!("bound");
    };
    let text = err.to_string();
    assert!(
        text.contains("waiting for robots b, a to declare their parts; input \"q\""),
        "{text}"
    );
}

const READS_TRACKER: &str = r#"{
    "hz": 50,
    "inputs": {"q": {"kind": "joints", "at": "arm", "fields": ["pos"]},
               "target": {"kind": "joints", "at": "tracker:target", "fields": ["pos"]}}
}"#;

const TRACKER: &str = r#"{"target": {"kind": "joints", "count": 2, "fields": ["pos"], "hz": 50}}"#;

#[tokio::test(flavor = "multi_thread")]
async fn binding_waits_for_a_named_robot_that_starts_later() {
    let world = World::start().await;
    let _robot = world.robot().await;
    let p = world
        .join("reader", Role::Controller, PriorityClass::Model)
        .await;
    let options = RunOptions::named("reader").robot("ur10e").expect("robot");
    let spec = ControllerSpec::parse(READS_TRACKER).expect("controller");
    let binding = tokio::spawn(async move {
        Controller::bind(Arc::new(p), &spec, &options, ControllerConfig::default()).await
    });
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!binding.is_finished(), "it waits for the tracker");
    let tracker = world
        .join("tracker", Role::Embodiment, PriorityClass::Scripted)
        .await;
    tracker.declare_parts(TRACKER).await.expect("declare");
    let controller = binding.await.expect("join").expect("bound");
    assert!(controller.binding().input("target").is_some());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_robot_attached_with_no_parts_is_waited_for_and_one_lacking_the_part_is_refused() {
    let world = World::start().await;
    let _robot = world.robot().await;
    let tracker = world
        .join("tracker", Role::Embodiment, PriorityClass::Scripted)
        .await;
    let config = ControllerConfig {
        bind_timeout: Duration::from_secs(3600),
        ..ControllerConfig::default()
    };
    let p = world
        .join("reader", Role::Controller, PriorityClass::Model)
        .await;
    let binding = tokio::spawn({
        let config = config.clone();
        async move {
            Controller::bind(
                Arc::new(p),
                &ControllerSpec::parse(READS_TRACKER).expect("controller"),
                &RunOptions::named("reader").robot("ur10e").expect("robot"),
                config,
            )
            .await
        }
    });
    tracker.declare_parts(TRACKER).await.expect("declare");
    let controller = tokio::time::timeout(Duration::from_secs(60), binding)
        .await
        .expect("bound once the tracker declared")
        .expect("join")
        .expect("bound");
    assert!(controller.binding().input("target").is_some());

    let p = world
        .join("other", Role::Controller, PriorityClass::Model)
        .await;
    let spec = ControllerSpec::parse(
        r#"{"hz": 50, "inputs": {"aim": {"kind": "joints", "at": "tracker:aim", "fields": ["pos"]}}}"#,
    )
    .expect("controller");
    let options = RunOptions::named("other").robot("ur10e").expect("robot");
    let bind = Controller::bind(Arc::new(p), &spec, &options, config);
    let Err(err) = tokio::time::timeout(Duration::from_secs(60), bind)
        .await
        .expect("refused at once")
    else {
        panic!("bound");
    };
    assert!(
        err.to_string()
            .contains("no part matches; tracker's joints parts: target"),
        "{err}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_named_input_that_never_appears_says_which_robot_and_entry() {
    let world = World::start().await;
    let _robot = world.robot().await;
    let p = world
        .join("reader", Role::Controller, PriorityClass::Model)
        .await;
    let Err(err) = Controller::bind(
        Arc::new(p),
        &ControllerSpec::parse(READS_TRACKER).expect("controller"),
        &RunOptions::named("reader").robot("ur10e").expect("robot"),
        ControllerConfig {
            bind_timeout: Duration::from_millis(100),
            ..ControllerConfig::default()
        },
    )
    .await
    else {
        panic!("bound");
    };
    let text = err.to_string();
    assert!(
        text.contains("waiting for robot tracker to declare its parts"),
        "{text}"
    );
    assert!(text.contains("at \"tracker:target\""), "{text}");
}

struct Echo;

impl Predictor for Echo {
    type Error = String;

    fn predict(&mut self, _: Observation, _: i64) -> Result<Vec<(String, Value)>, Self::Error> {
        Ok(command_values())
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_run_on_a_disarmed_session_says_it_waits_to_be_armed() {
    let world = World::start().await;
    let p = world
        .join("ur10e", Role::Embodiment, PriorityClass::Scripted)
        .await;
    let robot = Arc::new(
        Robot::declare(p, UR10E, EdgeConfig::default())
            .await
            .expect("declare"),
    );
    let p = world
        .join("waiter", Role::Controller, PriorityClass::Model)
        .await;
    let controller = Arc::new(
        Controller::bind(
            Arc::new(p),
            &ControllerSpec::parse(COMMAND_ONLY).expect("controller"),
            &RunOptions::named("waiter").robot("ur10e").expect("robot"),
            ControllerConfig::default(),
        )
        .await
        .expect("bind"),
    );
    let waiting = controller.waiting().expect("disarmed");
    assert!(waiting.starts_with("the session is DISARMED"), "{waiting}");
    let run = {
        let controller = controller.clone();
        std::thread::spawn(move || controller.run(&mut Echo, RunConfig::default()))
    };
    let waits = |controller: &Controller| {
        controller
            .drain_events()
            .into_iter()
            .filter(|e| matches!(e, rlmesh_session::RunEvent::WaitingToArm { .. }))
            .count()
    };
    let mut seen = 0;
    wait_until("the run says it waits", || {
        seen += waits(&controller);
        seen > 0
    })
    .await;
    robot.participant().arm().await.expect("arm");
    wait_until("the run commands once armed", || controller.holds_any()).await;
    assert_eq!(controller.waiting(), None);
    controller.stop();
    run.join()
        .expect("run")
        .map_err(|e| e.to_string())
        .expect("ran");
    assert_eq!(seen + waits(&controller), 1, "warned once while disarmed");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_run_in_an_estop_says_once_who_set_it_though_the_time_since_grows() {
    let world = World::start().await;
    let robot = world.robot().await;
    let (stop, log): (_, Log) = (Arc::new(AtomicBool::new(false)), Arc::default());
    let robot_loop = spin(robot.clone(), stop.clone(), log);
    robot.participant().estop("smoke").await.expect("estop");
    let waiter = world
        .join("waiter", Role::Controller, PriorityClass::Model)
        .await;
    let waiter = Controller::bind(
        Arc::new(waiter),
        &ControllerSpec::parse(COMMAND_ONLY).expect("controller"),
        &RunOptions::named("waiter").robot("ur10e").expect("robot"),
        ControllerConfig::default(),
    )
    .await;
    let waiter = Arc::new(waiter.expect("bind"));
    let run = {
        let waiter = waiter.clone();
        std::thread::spawn(move || waiter.run(&mut Echo, RunConfig::default()))
    };
    let mut texts = std::collections::BTreeSet::new();
    wait_until("the time since it to grow twice", || {
        texts.extend(waiter.waiting());
        texts.len() > 2
    })
    .await;
    waiter.stop();
    run.join().expect("run thread").expect("a clean stop");
    let said: Vec<String> = waiter
        .drain_events()
        .into_iter()
        .filter_map(|e| match e {
            RunEvent::WaitingToArm { message } => Some(message),
            _ => None,
        })
        .collect();
    assert_eq!(said.len(), 1, "{said:?}");
    assert!(said[0].contains("(smoke)"), "{said:?}");
    stop.store(true, Ordering::Relaxed);
    robot_loop.join().expect("robot loop");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_run_that_the_host_dropped_says_so_and_ends() {
    let world = World::start().await;
    let robot = world.robot().await;
    let (stop, log): (_, Log) = (Arc::new(AtomicBool::new(false)), Arc::default());
    let robot_loop = spin(robot, stop.clone(), log.clone());
    let model = world.controller("model", PriorityClass::Model).await;
    let run = run_in_thread(&model, 1.0);
    wait_until("the model driving", || driven_to(&log, 1.0)).await;
    let operator = world.controller("operator", PriorityClass::Operator).await;
    let taken = run_in_thread(&operator, 2.0);
    wait_until("the operator driving", || driven_to(&log, 2.0)).await;

    operator.participant().set_heartbeats_enabled(false);
    wait_until("the operator's run over", || taken.is_finished()).await;
    let ended = taken.join().expect("run thread").0;
    assert!(
        matches!(&ended, Err(RunError::Lost(why)) if why.code == ReasonCode::HolderLost),
        "{ended:?}"
    );
    assert_eq!(model.parked().len(), 1);

    model.stop();
    run.join().expect("run thread").0.expect("a clean stop");
    stop.store(true, Ordering::Relaxed);
    robot_loop.join().expect("robot loop");
}

/// Reads one input and commands nothing.
struct Reads(Arc<AtomicU64>);

impl Predictor for Reads {
    type Error = String;

    fn predict(&mut self, _: Observation, _: i64) -> Result<Vec<(String, Value)>, String> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(Vec::new())
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_run_that_commands_nothing_predicts_without_a_lease_on_a_disarmed_session() {
    let world = World::start().await;
    let robot = world.robot().await;
    robot.participant().disarm().await.expect("disarm");
    let (stop, log): (_, Log) = (Arc::new(AtomicBool::new(false)), Arc::default());
    let robot_loop = spin(robot, stop.clone(), log);
    let watcher = world
        .join("watcher", Role::Controller, PriorityClass::Model)
        .await;
    let reads =
        r#"{"hz": 50, "inputs": {"q": {"kind": "joints", "at": "arm", "fields": ["pos"]}}}"#;
    let watcher = Controller::bind(
        Arc::new(watcher),
        &ControllerSpec::parse(reads).expect("controller"),
        &RunOptions::named("watcher").robot("ur10e").expect("robot"),
        ControllerConfig::default(),
    )
    .await;
    let watcher = Arc::new(watcher.expect("bind"));
    let predicts = Arc::new(AtomicU64::new(0));
    let run = {
        let (watcher, mut reads) = (watcher.clone(), Reads(predicts.clone()));
        std::thread::spawn(move || watcher.run(&mut reads, RunConfig::default()))
    };
    wait_until("predicts", || predicts.load(Ordering::Relaxed) >= 10).await;
    assert_eq!(world.host.snapshot().mode, Mode::Disarmed);
    assert!(world.host.snapshot().leases.is_empty());
    assert_eq!(watcher.stats().chunks_sent, 0);
    watcher.stop();
    run.join().expect("run thread").expect("a clean stop");
    stop.store(true, Ordering::Relaxed);
    robot_loop.join().expect("robot loop");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_controller_reading_its_own_part_is_refused_at_once() {
    let world = World::start().await;
    let _robot = world.robot().await;
    let p = world
        .join("tracker", Role::Controller, PriorityClass::Model)
        .await;
    let spec = ControllerSpec::parse(
        r#"{"hz": 50, "inputs": {"aim": {"kind": "joints", "at": "tracker:aim", "fields": ["pos"]}},
            "actions": {"arm": {"kind": "joints", "at": "arm", "command": "position"}}}"#,
    )
    .expect("controller");
    let started = Instant::now();
    let Err(err) = Controller::bind(
        Arc::new(p),
        &spec,
        &RunOptions::named("tracker").robot("ur10e").expect("robot"),
        ControllerConfig::default(),
    )
    .await
    else {
        panic!("bound");
    };
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "waited for itself"
    );
    let text = err.to_string();
    assert!(
        text.contains(r#"input "aim" (at "tracker:aim") names tracker, this controller itself"#),
        "{text}"
    );
}

const NO_LAPSE: Duration = Duration::from_secs(2);

const EYE_HOLDING: &str = r#"{
    "eyes": {"kind": "joints", "names": ["pan", "tilt"], "fields": ["pos"], "hz": 500,
             "command": "position", "safe": "hold", "hold_max_ms": 2000}
}"#;

fn stream(
    controller: &Arc<Controller>,
    entry: &'static str,
    target: f64,
) -> (Arc<AtomicBool>, std::thread::JoinHandle<()>) {
    let (controller, on) = (controller.clone(), Arc::new(AtomicBool::new(true)));
    let flag = on.clone();
    let handle = std::thread::spawn(move || {
        while flag.load(Ordering::Relaxed) {
            if let Ok((observation, at)) = controller.observe() {
                let value = Value::Tensor(Tensor::from_f64(DType::F32, vec![5, 2], &[target; 10]));
                controller
                    .send(&[(entry.into(), value)], &observation.meta.based_on, at)
                    .expect("send");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    });
    (on, handle)
}

#[tokio::test(flavor = "multi_thread")]
async fn an_operator_hands_back_the_eye_it_took_and_the_tracker_drives_both_again() {
    let world = World::start_with(|config| {
        config.rearm_robots = true;
        config.lease_grace = NO_LAPSE;
    })
    .await;
    let eye = |name: &'static str| {
        let world = &world;
        async move {
            let p = world
                .join(name, Role::Embodiment, PriorityClass::Scripted)
                .await;
            Arc::new(
                Robot::declare(p, EYE_HOLDING, EdgeConfig::default())
                    .await
                    .expect("declare"),
            )
        }
    };
    let (one, two) = (eye("eye-1").await, eye("eye-2").await);
    one.participant().arm().await.expect("arm");
    let bind = |name: &'static str, controller: &'static str, priority| {
        let world = &world;
        async move {
            let p = world.join(name, Role::Controller, priority).await;
            Arc::new(
                Controller::bind(
                    Arc::new(p),
                    &ControllerSpec::parse(controller).expect("controller"),
                    &RunOptions::named(name),
                    ControllerConfig::default(),
                )
                .await
                .expect("bind"),
            )
        }
    };
    let tracker = bind("tracker", EYES, PriorityClass::Model).await;
    let operator = bind("operator", EYE_ONE, PriorityClass::Operator).await;
    let stop = Arc::new(AtomicBool::new(false));
    let (log_one, log_two): (Log, Log) = (Arc::default(), Arc::default());
    let loops = [
        spin_eye(one.clone(), stop.clone(), log_one.clone()),
        spin_eye(two.clone(), stop.clone(), log_two.clone()),
    ];
    let run = {
        let tracker = tracker.clone();
        std::thread::spawn(move || {
            tracker.run(
                &mut Gaze { target: 0.25 },
                RunConfig::default().duration(Duration::from_secs(60)),
            )
        })
    };
    let started = Instant::now();
    wait_until("both eyes driven", || {
        driven_since(&log_one, 0.25, started) && driven_since(&log_two, 0.25, started)
    })
    .await;

    take_leases(&operator).await;
    let (streaming, streamer) = stream(&operator, "one", 0.75);
    let taken = Instant::now();
    wait_until("the operator driving eye 1", || {
        driven_since(&log_one, 0.75, taken)
    })
    .await;
    wait_until("the other eye given back", || {
        tracker.leases().is_empty() && edge_mode(&log_two) == Some(EdgeMode::Safe)
    })
    .await;

    streaming.store(false, Ordering::Relaxed);
    streamer.join().expect("the operator thread");
    let released = Instant::now();
    operator.hand_back().await.expect("handed back");
    wait_until("the tracker driving both eyes again", || {
        driven_since(&log_one, 0.25, released) && driven_since(&log_two, 0.25, released)
    })
    .await;
    let since: Vec<_> = log_one
        .lock()
        .expect("log")
        .iter()
        .filter(|(at, ..)| *at >= released)
        .cloned()
        .collect();
    let first_action = since
        .iter()
        .position(|(_, mode, value, _)| *mode == EdgeMode::Driving && *value == Some(0.25))
        .expect("the tracker's first action");
    let gap = since[first_action].0 - released;
    assert!(
        since[..first_action]
            .iter()
            .all(
                |(_, mode, value, _)| matches!(mode, EdgeMode::Driving | EdgeMode::Hold)
                    && *value == Some(0.75)
            ),
        "eye 1 between the release and the tracker's first action ({gap:?}): {:?}",
        since[..first_action]
            .iter()
            .map(|(_, mode, value, _)| (*mode, *value))
            .collect::<Vec<_>>()
    );
    let tracker_lease = tracker
        .leases()
        .into_iter()
        .find(|l| world.host.snapshot().part_name(l.channel) == "eye-1:eyes")
        .expect("the tracker holds eye 1");
    assert_eq!(since[first_action].3, Some(tracker_lease.token));

    assert!(tracker.parked().is_empty());
    assert_eq!(tracker.leases().len(), 2);
    let handed: Vec<(String, String)> = tracker
        .drain_events()
        .into_iter()
        .filter_map(|e| match e {
            RunEvent::HandedBack { part, by, .. } => Some((part, by)),
            _ => None,
        })
        .collect();
    assert_eq!(handed, [("eye-1:eyes".into(), "operator".into())]);

    tracker.stop();
    run.join().expect("run thread").expect("a clean stop");
    stop.store(true, Ordering::Relaxed);
    for spin in loops {
        spin.join().expect("eye loop");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_window_input_counts_the_samples_its_link_lost() {
    let world = World::start().await;
    let robot = world.robot().await;
    let model = world
        .join("model", Role::Controller, PriorityClass::Model)
        .await;
    let controller = Controller::bind(
        Arc::new(model),
        &ControllerSpec::parse(WINDOW_CONTROLLER).expect("controller"),
        &RunOptions::named("model").robot("ur10e").expect("robot"),
        ControllerConfig::default(),
    )
    .await
    .expect("bind");
    let ft = |c: &Controller| -> InputStats {
        c.stats()
            .inputs
            .into_iter()
            .find(|i| i.entry == "ft")
            .expect("ft is counted")
    };

    let stream = controller
        .binding()
        .inputs
        .iter()
        .find(|i| i.entry == "ft")
        .and_then(|i| i.part.as_ref())
        .expect("ft bound")
        .stream()
        .expect("stream");
    let owner = robot.participant();
    let key = owner.keys().data(owner.id(), "wrist/ft");
    let raw = Transport::open(&TransportConfig::per_class_tcp(world.base))
        .await
        .expect("raw transport");
    let epoch = world.host.snapshot().epoch;
    let stride = stream.layout.stride().expect("a fixed layout");
    let put = |seq: u64| {
        let now = owner.clock().now_ns();
        let sample = Sample {
            channel: stream.channel,
            epoch,
            seq,
            capture_ns: now,
            publish_ns: now,
            tick: 0,
            payload: vec![0_u8; stride].into(),
            applied: None,
        };
        let frame = owner
            .sealer()
            .seal_sample(&key, &sample, false)
            .expect("seal");
        let session = raw.session(TrafficClass::of(stream.priority)).clone();
        let key = key.clone();
        async move { session.put(&key, frame).await.expect("put") }
    };
    let started = Instant::now();
    while ft(&controller).received == 0 {
        assert!(started.elapsed() < WAIT, "seq 1 never arrived");
        put(1).await;
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    for seq in [2, 5, 9, 10] {
        put(seq).await;
    }
    wait_until("seq 10", || ft(&controller).received == 5).await;
    let stats = controller.stats();
    let entries: Vec<&str> = stats.inputs.iter().map(|i| i.entry.as_str()).collect();
    assert_eq!(
        entries,
        ["q", "ft"],
        "every input bound to a part, in order"
    );
    assert_eq!(
        ft(&controller),
        InputStats {
            entry: "ft".into(),
            part: "ur10e:wrist/ft".into(),
            received: 5,
            lost: 5,
        }
    );
    let q = &stats.inputs[0];
    assert_eq!((q.part.as_str(), q.received, q.lost), ("ur10e:arm", 0, 0));
    let _ = controller.observe();
    raw.close().await.expect("close");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stop_from_before_a_run_ends_it_before_it_asks_for_a_lease() {
    let world = World::start().await;
    let robot = world.robot().await;
    let (stop, log): (_, Log) = (Arc::new(AtomicBool::new(false)), Arc::default());
    let robot_loop = spin(robot, stop.clone(), log);
    let model = world.controller("model", PriorityClass::Model).await;
    let mut granted = world.host.events();
    model.stop();
    let run = run_in_thread(&model, 1.0);
    run.join().expect("run thread").0.expect("a clean stop");
    assert_eq!(model.stats().starts, 0);
    let leased = |event| matches!(event, AuthorityEvent::LeaseGranted { .. });
    assert!(!std::iter::from_fn(|| granted.try_recv().ok()).any(leased));
    let again = run_in_thread(&model, 1.0);
    wait_until("the next run driving", || model.holds()).await;
    model.stop();
    again.join().expect("run thread").0.expect("a clean stop");
    stop.store(true, Ordering::Relaxed);
    robot_loop.join().expect("robot loop");
}

/// A model that drives, an operator that takes its part, and a lease of `whose` that runs out for a
/// moment.
async fn hands_back_though_a_lease_ran_out(whose: PriorityClass) {
    let world = World::start_with(|config| config.rearm_robots = true).await;
    let robot = world.robot().await;
    let model = world.controller("model", PriorityClass::Model).await;
    let operator = world.controller("operator", PriorityClass::Operator).await;
    let (stop, log): (_, Log) = (Arc::new(AtomicBool::new(false)), Arc::default());
    let robot_loop = spin(robot, stop.clone(), log.clone());
    let run = run_in_thread(&model, 1.0);
    wait_until("the model driving", || driven_to(&log, 1.0)).await;
    let free = || world.host.snapshot().leases.is_empty();
    if whose == PriorityClass::Operator {
        take_leases(&operator).await;
        let first = operator.leases()[0].token;
        operator.participant().set_heartbeats_enabled(false);
        wait_until("the operator's lease lapsed", free).await;
        operator.participant().set_heartbeats_enabled(true);
        wait_until("the operator holding it again", || {
            operator.leases().iter().any(|l| l.token > first)
        })
        .await;
    } else {
        model.participant().set_heartbeats_enabled(false);
        wait_until("the model's lease lapsed", free).await;
        take_leases(&operator).await;
        model.participant().set_heartbeats_enabled(true);
    }
    let handed = operator.hand_back().await.expect("handed back");
    // The robot may notice before the host that the lease ran out. It then stopped on its own,
    // and nobody is handed anything.
    let ended = world.host.snapshot().ended;
    let stopped = ended.iter().any(|e| {
        &e.lease.holder == operator.participant().id() && e.reason.code == ReasonCode::VoidedBySafe
    });
    let to_model = [model.participant().id().clone()];
    if whose == PriorityClass::Operator && stopped {
        assert_eq!(
            (&handed.to[..], &handed.not_to[..]),
            (&[][..], &to_model[..])
        );
        assert_eq!(model.parked().len(), 1);
    } else {
        assert_eq!(handed.not_to, []);
        if whose == PriorityClass::Operator {
            assert_eq!(handed.to, to_model);
        }
        wait_until("the model driving again", || driven_to(&log, 1.0)).await;
    }
    model.stop();
    run.join().expect("run thread").0.expect("clean stop");
    stop.store(true, Ordering::Relaxed);
    robot_loop.join().expect("robot loop");
}

#[tokio::test(flavor = "multi_thread")]
async fn an_operator_whose_lease_ran_out_for_a_moment_still_gives_the_part_back() {
    hands_back_though_a_lease_ran_out(PriorityClass::Operator).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_part_taken_while_the_model_s_lease_had_run_out_still_goes_back_to_it() {
    hands_back_though_a_lease_ran_out(PriorityClass::Model).await;
}
