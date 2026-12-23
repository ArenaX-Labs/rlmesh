use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rlmesh_session::edge::{EdgeConfig, EdgeMode, Robot};
use rlmesh_session::spec::apply::{Tensor, Value};
use rlmesh_session::spec::{ControllerSpec, RunOptions};
use rlmesh_session::transport::open_local_listener;
use rlmesh_session::wire::{DType, PriorityClass, ReasonCode, Role, SessionId, TenantId};
use rlmesh_session::{
    AuthorityEvent, Controller, ControllerConfig, HostConfig, Observation, Participant,
    ParticipantConfig, Predictor, Resume, RunConfig, RunError, RunEvent, RunMode, SessionHost,
    SkipReason, Step, SystemMonotonicClock, Transport, TransportConfig,
};

const WAIT: Duration = Duration::from_secs(10);

const UR10E: &str = r#"{
    "arm": {"kind": "joints", "count": 6, "fields": ["pos"], "hz": 500,
            "command": "position", "safe": "stop", "hold_max_ms": 1000, "max_action_age_ms": 1000}
}"#;

const CONTROLLER: &str = r#"{
    "hz": 50,
    "inputs": {"q": {"kind": "joints", "at": "arm", "fields": ["pos"]}},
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
        let tenant = TenantId::new("shadow").expect("tenant");
        let session = SessionId::new();
        let mut config = HostConfig::new(tenant.clone(), session);
        config.clock = SystemMonotonicClock.shared();
        config.lease_grace = Duration::from_millis(300);
        config.health_log = None;
        let host = SessionHost::start(transport, config).await.expect("host");
        Self {
            base,
            tenant,
            session,
            host,
        }
    }

    async fn join(&self, id: &str, role: Role, priority: PriorityClass) -> Participant {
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
        Participant::attach(transport, config)
            .await
            .expect("attach")
    }

    async fn robot(&self, id: &str) -> Arc<Robot> {
        let p = self
            .join(id, Role::Embodiment, PriorityClass::Scripted)
            .await;
        Arc::new(
            Robot::declare(p, UR10E, EdgeConfig::default())
                .await
                .expect("declare"),
        )
    }

    async fn controller(&self, id: &str, priority: PriorityClass) -> Arc<Controller> {
        let p = self.join(id, Role::Controller, priority).await;
        let options = RunOptions::named(id).robot("ur10e").expect("robot");
        Arc::new(
            Controller::bind(
                Arc::new(p),
                &ControllerSpec::parse(CONTROLLER).expect("controller"),
                &options,
                ControllerConfig::default(),
            )
            .await
            .expect("bind"),
        )
    }
}

fn f32s(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

type Log = Arc<Mutex<Vec<f32>>>;

fn spin(robot: Arc<Robot>, stop: Arc<AtomicBool>, log: Log) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let clock = robot.participant().clock().clone();
        while !stop.load(Ordering::Relaxed) {
            robot
                .publish("arm", clock.now_ns(), &[&f32s(&[0.5; 6])])
                .expect("publish arm");
            let due = robot.due("arm").expect("due");
            if let Some(action) = due
                .filter(|d| d.mode == EdgeMode::Driving)
                .and_then(|d| d.action)
            {
                let value = f32::from_le_bytes(action.value[..4].try_into().expect("4 bytes"));
                log.lock().expect("log").push(value);
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    })
}

fn chunks_received(robot: &Robot) -> u64 {
    let stats = robot.edge_stats("arm").expect("edge stats");
    stats.accepted + stats.rejected.iter().map(|(_, n)| n).sum::<u64>()
}

#[derive(Clone, Default)]
struct Counter {
    calls: Arc<AtomicUsize>,
    gate: Arc<AtomicBool>,
    gated: Arc<Mutex<Option<usize>>>,
    steps: Arc<Mutex<Vec<Step>>>,
}

impl Predictor for Counter {
    type Error = String;

    fn predict(
        &mut self,
        observation: Observation,
        _: i64,
    ) -> Result<Vec<(String, Value)>, String> {
        if observation.value("q").is_none() {
            return Err("no q".into());
        }
        let n = self.calls.fetch_add(1, Ordering::Relaxed);
        if self.gate.load(Ordering::Relaxed) {
            *self.gated.lock().expect("gated") = Some(n);
            while self.gate.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        let target = f64::from(u32::try_from(n).expect("calls"));
        Ok(vec![(
            "arm".into(),
            Value::Tensor(Tensor::from_f64(DType::F32, vec![5, 6], &[target; 30])),
        )])
    }

    fn step(&mut self, step: &Step) -> Result<(), String> {
        self.steps.lock().expect("steps").push(step.clone());
        Ok(())
    }
}

fn run_in_thread(
    controller: &Arc<Controller>,
    model: &Counter,
    mode: RunMode,
) -> std::thread::JoinHandle<Result<(), RunError<String>>> {
    run_resuming(controller, model, mode, Resume::default())
}

fn run_resuming(
    controller: &Arc<Controller>,
    model: &Counter,
    mode: RunMode,
    resume: Resume,
) -> std::thread::JoinHandle<Result<(), RunError<String>>> {
    let (controller, mut model) = (controller.clone(), model.clone());
    std::thread::spawn(move || {
        controller.run(
            &mut model,
            RunConfig::default()
                .mode(mode)
                .resume(resume)
                .duration(Duration::from_secs(60)),
        )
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

#[derive(Default)]
struct Events(Vec<RunEvent>);

impl Events {
    fn drain(&mut self, controller: &Controller) -> &[RunEvent] {
        self.0.extend(controller.drain_events());
        &self.0
    }
}

async fn predicts_and_sends_nothing(controller: &Arc<Controller>, model: &Counter, robot: &Robot) {
    let n = model.steps.lock().expect("steps").len() + 25;
    wait_until("predictions in shadow", || {
        controller.stats().shadow_predictions >= n as u64
            && model.steps.lock().expect("steps").len() >= n
    })
    .await;
    assert!(!controller.holds_any());
    let stats = controller.stats();
    assert_eq!(chunks_received(robot), 0, "the robot's edge got a chunk");
    assert_eq!(stats.chunks_sent, 0, "{stats:?}");
    assert_eq!(stats.send_errors, 0, "{stats:?}");
    assert!(stats.shadow_predictions >= n as u64, "{stats:?}");
    assert_eq!(stats.skipped(SkipReason::NoLease), 0, "{stats:?}");
    let steps = model.steps.lock().expect("steps");
    assert!(steps.len() >= n);
    for step in steps.iter() {
        assert!(step.shadow);
        let [action] = step.actions.as_slice() else {
            panic!("one action entry: {step:?}");
        };
        assert_eq!(action.seq, None);
        assert_eq!(action.part.as_deref(), Some("ur10e:arm"));
        let Some(Value::Dict(fields)) = action.actions() else {
            panic!("converted actions: {action:?}");
        };
        let (name, pos) = &fields[0];
        assert_eq!((name.as_str(), pos.shape.as_slice()), ("pos", &[5, 6][..]));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_shadow_run_takes_no_lease_and_sends_nothing_whatever_its_robot_s_state() {
    let world = World::start().await;
    let robot = world.robot("ur10e").await;
    robot.participant().arm().await.expect("arm");
    let (stop, log): (_, Log) = (Arc::new(AtomicBool::new(false)), Arc::default());
    let robot_loop = spin(robot.clone(), stop.clone(), log.clone());
    let model = world.controller("model", PriorityClass::Model).await;
    take_leases(&model).await;
    let counter = Counter::default();
    let run = run_in_thread(&model, &counter, RunMode::Shadow);
    wait_until("the lease given back", || !model.holds_any()).await;

    predicts_and_sends_nothing(&model, &counter, &robot).await;
    assert!(world.host.snapshot().leases.is_empty(), "armed and free");

    let epoch = world.host.snapshot().epoch;
    let it = robot.participant();
    it.report_safe(epoch, ReasonCode::DeviceWatchdog, "its watchdog fired");
    wait_until("the robot held", || !model.held_refusals().is_empty()).await;
    predicts_and_sends_nothing(&model, &counter, &robot).await;
    assert!(!model.held_refusals().is_empty());
    it.rearm(it.id()).await.expect("re-armed");

    robot.participant().disarm().await.expect("disarm");
    predicts_and_sends_nothing(&model, &counter, &robot).await;
    robot.participant().arm().await.expect("arm");
    let operator = world.controller("operator", PriorityClass::Operator).await;
    take_leases(&operator).await;
    predicts_and_sends_nothing(&model, &counter, &robot).await;
    assert!(operator.holds());
    assert!(log.lock().expect("log").is_empty());

    model.stop();
    run.join().expect("run").expect("a clean stop");
    stop.store(true, Ordering::Relaxed);
    robot_loop.join().expect("robot loop");
}

async fn stopped(controller: &Controller, model: &Counter, reason: SkipReason) {
    let skipped = controller.stats().skipped(reason);
    wait_until("a start after the loss", || {
        controller.stats().skipped(reason) > skipped
    })
    .await;
    let before = (controller.stats(), model.calls.load(Ordering::Relaxed));
    wait_until("starts skipped", || {
        controller.stats().skipped(reason) >= before.0.skipped(reason) + 25
    })
    .await;
    assert_eq!(
        model.calls.load(Ordering::Relaxed),
        before.1,
        "predict ran without a lease"
    );
    assert_eq!(controller.stats().chunks_sent, before.0.chunks_sent);
    assert!(!controller.holds_any());
}

async fn operator_hand_back(resume: Resume) {
    let world = World::start().await;
    let robot = world.robot("ur10e").await;
    robot.participant().arm().await.expect("arm");
    let (stop, log): (_, Log) = (Arc::new(AtomicBool::new(false)), Arc::default());
    let robot_loop = spin(robot.clone(), stop.clone(), log.clone());
    let model = world.controller("model", PriorityClass::Model).await;
    let counter = Counter::default();
    let run = run_resuming(&model, &counter, RunMode::Command, resume);
    wait_until("the model driving", || {
        model.holds() && model.stats().chunks_sent > 5
    })
    .await;
    let manual = resume == Resume::Manual;

    let operator = world.controller("operator", PriorityClass::Operator).await;
    take_leases(&operator).await;
    wait_until("the model preempted", || !model.holds()).await;
    stopped(&model, &counter, SkipReason::Parked).await;
    let released = Instant::now();
    operator.release().await.expect("release");
    if manual {
        stopped(&model, &counter, SkipReason::Parked).await;
        assert!(world.host.snapshot().leases.is_empty());
        assert_eq!(model.resume(), vec!["ur10e:arm".to_string()]);
    }
    wait_until("the model back after a release", || model.holds()).await;
    let back_after_release = released.elapsed();
    let sent = model.stats().chunks_sent;
    wait_until("the model sending again", || {
        model.stats().chunks_sent > sent
    })
    .await;

    take_leases(&operator).await;
    wait_until("the model preempted", || !model.holds()).await;
    let mut host_events = world.host.events();
    operator.participant().set_heartbeats_enabled(false);
    drop(operator);
    let died = Instant::now();
    if manual {
        wait_until("the operator's lease lapsed", || {
            world.host.snapshot().leases.is_empty()
        })
        .await;
        stopped(&model, &counter, SkipReason::Parked).await;
        assert_eq!(model.resume(), vec!["ur10e:arm".to_string()]);
    }
    wait_until("the model back after the operator died", || model.holds()).await;
    let back_after_death = died.elapsed();
    let sent = model.stats().chunks_sent;
    wait_until("the model sending again", || {
        model.stats().chunks_sent > sent
    })
    .await;
    let mut told = Vec::new();
    while let Ok(event) = host_events.try_recv() {
        if let AuthorityEvent::RobotHeld { robot, .. } = &event {
            panic!("the operator's loss held {robot}");
        }
        told.push(event.to_string());
    }
    assert!(
        told.iter()
            .any(|e| e.contains("of operator") && e.contains("ended (HEARTBEAT_LAPSE")),
        "{told:#?}"
    );
    assert!(
        told.iter().any(|e| e.contains("granted to model")),
        "{told:#?}"
    );
    if !manual {
        assert!(
            back_after_release < back_after_death,
            "{back_after_release:?}"
        );
        assert!(
            back_after_death >= Duration::from_millis(250),
            "{back_after_death:?}"
        );
    }
    let mut events = Events::default();
    let parked_events: Vec<String> = events
        .drain(&model)
        .iter()
        .filter_map(|e| match e {
            RunEvent::Parked { message, .. } => Some(message.clone()),
            _ => None,
        })
        .collect();
    if manual {
        assert_eq!(parked_events.len(), 2, "{:#?}", events.0);
        assert_eq!(
            parked_events[0],
            "ur10e:arm was taken by operator (operator): this controller commands none of its \
             parts until it is handed back or the controller resumed"
        );
    } else {
        assert!(parked_events.is_empty(), "{parked_events:?}");
    }

    model.stop();
    run.join().expect("run").expect("a clean stop");
    stop.store(true, Ordering::Relaxed);
    robot_loop.join().expect("robot loop");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_commanding_model_stays_stopped_when_an_operator_releases_or_dies_until_resumed() {
    operator_hand_back(Resume::Manual).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_commanding_model_set_to_resume_on_its_own_takes_the_robot_back() {
    operator_hand_back(Resume::Auto).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn an_operator_run_that_hands_back_gives_the_parked_model_its_parts_when_it_ends() {
    let world = World::start().await;
    let robot = world.robot("ur10e").await;
    robot.participant().arm().await.expect("arm");
    let (stop, log): (_, Log) = (Arc::new(AtomicBool::new(false)), Arc::default());
    let robot_loop = spin(robot.clone(), stop.clone(), log.clone());
    let model = world.controller("model", PriorityClass::Model).await;
    let counter = Counter::default();
    let run = run_in_thread(&model, &counter, RunMode::Command);
    wait_until("the model driving", || model.holds()).await;

    let operator = world.controller("operator", PriorityClass::Operator).await;
    let operator_run = {
        let (operator, mut steer) = (operator.clone(), Counter::default());
        std::thread::spawn(move || {
            operator.run(
                &mut steer,
                RunConfig::default()
                    .hand_back(true)
                    .duration(Duration::from_secs(60)),
            )
        })
    };
    wait_until("the operator driving and the model parked", || {
        operator.holds() && !model.holds() && !model.parked().is_empty()
    })
    .await;
    operator.stop();
    operator_run
        .join()
        .expect("operator run")
        .expect("a clean stop");
    wait_until("the model holding its parts again", || model.holds()).await;
    assert!(model.parked().is_empty(), "{:?}", model.parked());
    let handed: Vec<RunEvent> = model
        .drain_events()
        .into_iter()
        .filter(|e| matches!(e, RunEvent::HandedBack { .. }))
        .collect();
    assert_eq!(handed.len(), 1, "{handed:?}");

    model.stop();
    run.join().expect("run").expect("a clean stop");
    stop.store(true, Ordering::Relaxed);
    robot_loop.join().expect("robot loop");
}

/// Drives until told to break, then fails its predict.
#[derive(Clone, Default)]
struct Breaks(Counter, Arc<AtomicBool>, bool);

impl Predictor for Breaks {
    type Error = String;

    fn predict(
        &mut self,
        observation: Observation,
        now: i64,
    ) -> Result<Vec<(String, Value)>, String> {
        if self.1.load(Ordering::Relaxed) {
            return Err("the operator's device went away".into());
        }
        self.0.predict(observation, now)
    }

    fn ended(&self, _: &String) -> bool {
        self.2
    }
}

async fn operator_errs_in_predict(ends: bool) {
    let world = World::start().await;
    let robot = world.robot("ur10e").await;
    robot.participant().arm().await.expect("arm");
    let (stop, log): (_, Log) = (Arc::new(AtomicBool::new(false)), Arc::default());
    let robot_loop = spin(robot.clone(), stop.clone(), log.clone());
    let model = world.controller("model", PriorityClass::Model).await;
    let run = run_in_thread(&model, &Counter::default(), RunMode::Command);
    wait_until("the model driving", || model.holds()).await;

    let operator = world.controller("operator", PriorityClass::Operator).await;
    let breaks = Breaks(Counter::default(), Arc::default(), ends);
    let operator_run = {
        let (operator, mut steer) = (operator.clone(), breaks.clone());
        std::thread::spawn(move || operator.run(&mut steer, RunConfig::default().hand_back(true)))
    };
    wait_until("the operator driving and the model parked", || {
        operator.holds() && !model.parked().is_empty()
    })
    .await;
    breaks.1.store(true, Ordering::Relaxed);
    let ran = operator_run.join().expect("operator run");
    if ends {
        assert!(ran.is_ok(), "{ran:?}");
        wait_until("the model holding its parts again", || model.holds()).await;
        assert!(model.parked().is_empty());
    } else {
        assert!(matches!(ran, Err(RunError::Predict(_))), "{ran:?}");
        wait_until("the operator's lease ended", || {
            world.host.snapshot().leases.is_empty()
        })
        .await;
        assert_eq!(model.parked().len(), 1);
        assert!(!model.holds());
    }

    model.stop();
    run.join().expect("run").expect("a clean stop");
    stop.store(true, Ordering::Relaxed);
    robot_loop.join().expect("robot loop");
}

#[tokio::test(flavor = "multi_thread")]
async fn an_operator_run_that_fails_leaves_the_model_parked() {
    operator_errs_in_predict(false).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn an_operator_run_stopped_inside_its_predict_hands_back() {
    operator_errs_in_predict(true).await;
}
