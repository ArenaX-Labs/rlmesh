use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rlmesh_session::edge::{EdgeConfig, EdgeMode, Robot};
use rlmesh_session::spec::apply::{Tensor, Value};
use rlmesh_session::spec::{ControllerSpec, RunOptions};
use rlmesh_session::transport::open_local_listener;
use rlmesh_session::wire::{DType, PriorityClass, Role, SessionId, TenantId};
use rlmesh_session::{
    AuthorityEvent, Controller, ControllerConfig, HostConfig, Observation, Participant,
    ParticipantConfig, Predictor, Resume, RunConfig, RunError, RunEvent, RunMode, SessionHost,
    SkipReason, Step, SystemMonotonicClock, Transport, TransportConfig,
};

const WAIT: Duration = Duration::from_secs(10);

const UR10E: &str = r#"{
    "arm": {"kind": "joints", "count": 6, "fields": ["pos"], "hz": 500,
            "command": "position", "safe": "stop", "hold_max_ms": 100, "max_action_age_ms": 1000}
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

#[derive(Default)]
struct Events(Vec<RunEvent>);

impl Events {
    fn drain(&mut self, controller: &Controller) -> &[RunEvent] {
        self.0.extend(controller.drain_events());
        &self.0
    }

    fn shadowing(&mut self, controller: &Controller) -> Vec<String> {
        self.drain(controller)
            .iter()
            .filter_map(|e| match e {
                RunEvent::Shadowing { message } => Some(message.clone()),
                _ => None,
            })
            .collect()
    }

    fn commanding(&mut self, controller: &Controller) -> usize {
        self.drain(controller)
            .iter()
            .filter(|e| matches!(e, RunEvent::Commanding { .. }))
            .count()
    }
}

async fn predicts_and_sends_nothing(
    controller: &Arc<Controller>,
    model: &Counter,
    robot: &Robot,
    n: usize,
) {
    wait_until("predictions in shadow", || {
        controller.stats().shadow_predictions >= n as u64
            && model.steps.lock().expect("steps").len() >= n
    })
    .await;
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
async fn a_shadow_run_on_a_disarmed_session_predicts_and_sends_nothing() {
    let world = World::start().await;
    let robot = world.robot("ur10e").await;
    let (stop, log): (_, Log) = (Arc::new(AtomicBool::new(false)), Arc::default());
    let robot_loop = spin(robot.clone(), stop.clone(), log.clone());
    let model = world.controller("model", PriorityClass::Model).await;
    let counter = Counter::default();
    let run = run_in_thread(&model, &counter, RunMode::Shadow);

    predicts_and_sends_nothing(&model, &counter, &robot, 50).await;
    let mut events = Events::default();
    let said = events.shadowing(&model);
    assert_eq!(said.len(), 1, "{said:?}");
    assert!(
        said[0].starts_with("shadowing: the session is DISARMED: this controller commands nothing"),
        "{said:?}"
    );
    assert!(!model.holds_any());
    assert!(log.lock().expect("log").is_empty());

    model.stop();
    run.join().expect("run").expect("a clean stop");
    stop.store(true, Ordering::Relaxed);
    robot_loop.join().expect("robot loop");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_shadow_run_sends_nothing_while_another_holder_has_its_lease() {
    let world = World::start().await;
    let robot = world.robot("ur10e").await;
    robot.participant().arm().await.expect("arm");
    let (stop, log): (_, Log) = (Arc::new(AtomicBool::new(false)), Arc::default());
    let robot_loop = spin(robot.clone(), stop.clone(), log.clone());
    let operator = world.controller("operator", PriorityClass::Operator).await;
    operator.acquire().await.expect("operator lease");
    let model = world.controller("model", PriorityClass::Model).await;
    let counter = Counter::default();
    let run = run_in_thread(&model, &counter, RunMode::Shadow);

    predicts_and_sends_nothing(&model, &counter, &robot, 50).await;
    let said = Events::default().shadowing(&model);
    assert_eq!(said.len(), 1, "{said:?}");
    assert!(
        said[0].contains("no lease (no_lease): ur10e:arm is leased to operator"),
        "{said:?}"
    );
    assert!(operator.holds());

    model.stop();
    run.join().expect("run").expect("a clean stop");
    stop.store(true, Ordering::Relaxed);
    robot_loop.join().expect("robot loop");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_shadow_run_sends_nothing_while_its_robot_is_held() {
    let world = World::start().await;
    let other = world.robot("other").await;
    other.participant().arm().await.expect("arm");
    let robot = world.robot("ur10e").await;
    let (stop, log): (_, Log) = (Arc::new(AtomicBool::new(false)), Arc::default());
    let robot_loop = spin(robot.clone(), stop.clone(), log.clone());
    let model = world.controller("model", PriorityClass::Model).await;
    assert!(!model.held_refusals().is_empty(), "the UR10e is held");
    let counter = Counter::default();
    let run = run_in_thread(&model, &counter, RunMode::Shadow);

    predicts_and_sends_nothing(&model, &counter, &robot, 50).await;
    let said = Events::default().shadowing(&model);
    assert_eq!(said.len(), 1, "{said:?}");
    assert!(said[0].contains(r#"robot.rearm("ur10e")"#), "{said:?}");

    model.stop();
    run.join().expect("run").expect("a clean stop");
    stop.store(true, Ordering::Relaxed);
    robot_loop.join().expect("robot loop");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_shadow_run_commands_from_the_first_start_read_with_its_lease() {
    let world = World::start().await;
    let robot = world.robot("ur10e").await;
    let (stop, log): (_, Log) = (Arc::new(AtomicBool::new(false)), Arc::default());
    let robot_loop = spin(robot.clone(), stop.clone(), log.clone());
    let model = world.controller("model", PriorityClass::Model).await;
    let counter = Counter::default();
    let run = run_in_thread(&model, &counter, RunMode::Shadow);
    wait_until("a few shadow predictions", || {
        counter.calls.load(Ordering::Relaxed) >= 5
    })
    .await;

    counter.gate.store(true, Ordering::Relaxed);
    wait_until("a prediction held", || {
        counter.gated.lock().expect("gated").is_some()
    })
    .await;
    let gated = counter.gated.lock().expect("gated").expect("gated");
    robot.participant().arm().await.expect("arm");
    wait_until("the lease", || model.holds()).await;
    counter.gate.store(false, Ordering::Relaxed);
    wait_until("the robot driven", || log.lock().expect("log").len() >= 20).await;

    let steps = model_steps(&counter);
    let gated_step = &steps[gated];
    assert!(
        gated_step.shadow,
        "the start read before the lease was sent"
    );
    assert_eq!(gated_step.actions[0].seq, None);
    let first = steps
        .iter()
        .position(|s| !s.shadow)
        .expect("a commanded start");
    assert!(first > gated);
    assert!(steps[first..].iter().all(|s| !s.shadow));
    assert!(steps[first].actions[0].seq.is_some());
    let applied = log.lock().expect("log").clone();
    let first_value = f32::from(u16::try_from(first).expect("start"));
    assert!(
        applied.iter().all(|v| *v >= first_value),
        "applied {applied:?}, first commanded start {first}"
    );
    let stats = model.stats();
    assert_eq!(stats.shadow_predictions, first as u64, "{stats:?}");
    assert!(stats.chunks_sent > 0);
    assert_eq!(stats.skipped(SkipReason::NoLease), 0, "{stats:?}");
    let mut events = Events::default();
    assert_eq!(events.shadowing(&model).len(), 1);
    assert_eq!(events.commanding(&model), 1);
    let said = events.drain(&model);
    let commanding = said
        .iter()
        .position(|e| matches!(e, RunEvent::Commanding { .. }))
        .expect("commanding");
    assert!(
        said[..commanding]
            .iter()
            .any(|e| matches!(e, RunEvent::Shadowing { .. }))
    );
    assert!(
        said[commanding].to_string().contains("ur10e:arm"),
        "{said:?}"
    );
    assert!(!run.is_finished(), "the same run commands: no restart");

    model.stop();
    run.join().expect("run").expect("a clean stop");
    stop.store(true, Ordering::Relaxed);
    robot_loop.join().expect("robot loop");
}

fn model_steps(counter: &Counter) -> Vec<Step> {
    counter.steps.lock().expect("steps").clone()
}

async fn stopped(controller: &Controller, model: &Counter, mode: RunMode, reason: SkipReason) {
    let (skipped, shadowed) = {
        let stats = controller.stats();
        (stats.skipped(reason), stats.shadow_predictions)
    };
    wait_until("a start after the loss", || {
        let stats = controller.stats();
        stats.skipped(reason) > skipped || stats.shadow_predictions > shadowed + 1
    })
    .await;
    let before = (controller.stats(), model.calls.load(Ordering::Relaxed));
    match mode {
        RunMode::Command => {
            wait_until("starts skipped", || {
                controller.stats().skipped(reason) >= before.0.skipped(reason) + 25
            })
            .await;
            assert_eq!(
                model.calls.load(Ordering::Relaxed),
                before.1,
                "predict ran without a lease"
            );
        }
        RunMode::Shadow => {
            wait_until("shadow predictions", || {
                controller.stats().shadow_predictions >= before.0.shadow_predictions + 25
            })
            .await;
            assert_eq!(controller.stats().skipped(SkipReason::NoLease), 0);
            assert_eq!(controller.stats().skipped(SkipReason::Parked), 0);
        }
    }
    assert_eq!(controller.stats().chunks_sent, before.0.chunks_sent);
    assert!(!controller.holds_any());
}

async fn operator_hand_back(mode: RunMode, resume: Resume) {
    let world = World::start().await;
    let robot = world.robot("ur10e").await;
    robot.participant().arm().await.expect("arm");
    let (stop, log): (_, Log) = (Arc::new(AtomicBool::new(false)), Arc::default());
    let robot_loop = spin(robot.clone(), stop.clone(), log.clone());
    let model = world.controller("model", PriorityClass::Model).await;
    let counter = Counter::default();
    let run = run_resuming(&model, &counter, mode, resume);
    wait_until("the model driving", || {
        model.holds() && model.stats().chunks_sent > 5
    })
    .await;
    let manual = resume == Resume::Manual;
    let (preempted, parked) = if manual {
        (SkipReason::Parked, SkipReason::Parked)
    } else {
        (SkipReason::NoLease, SkipReason::NoLease)
    };

    let operator = world.controller("operator", PriorityClass::Operator).await;
    operator.acquire().await.expect("operator preempts");
    wait_until("the model preempted", || !model.holds()).await;
    stopped(&model, &counter, mode, preempted).await;
    let released = Instant::now();
    operator.release().await.expect("release");
    if manual {
        stopped(&model, &counter, mode, parked).await;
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

    operator.acquire().await.expect("operator preempts");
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
        stopped(&model, &counter, mode, parked).await;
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
            "ur10e:arm was taken by operator at Operator; this controller stays stopped until \
             controller.resume()"
        );
    } else {
        assert!(parked_events.is_empty(), "{parked_events:?}");
    }
    if mode == RunMode::Shadow {
        let said = events.shadowing(&model);
        assert_eq!(
            said.iter().any(|m| m.contains("leased to operator")),
            !manual,
            "{said:?}"
        );
        if manual {
            assert!(
                said.iter().any(|m| m.starts_with(
                    "shadowing: parked: ur10e:arm was taken by operator at Operator; \
                     this controller stays stopped until controller.resume(); meanwhile predict runs"
                )),
                "{said:#?}"
            );
        }
        assert!(events.commanding(&model) >= 3, "{:#?}", events.0);
    } else {
        assert!(events.shadowing(&model).is_empty());
        assert_eq!(events.commanding(&model), 0);
    }

    model.stop();
    run.join().expect("run").expect("a clean stop");
    stop.store(true, Ordering::Relaxed);
    robot_loop.join().expect("robot loop");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_commanding_model_stays_stopped_when_an_operator_releases_or_dies_until_resumed() {
    operator_hand_back(RunMode::Command, Resume::Manual).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_shadow_model_predicts_while_preempted_and_parked_until_resumed() {
    operator_hand_back(RunMode::Shadow, Resume::Manual).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_commanding_model_set_to_resume_on_its_own_takes_the_robot_back() {
    operator_hand_back(RunMode::Command, Resume::Auto).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_shadow_model_set_to_resume_on_its_own_takes_the_robot_back() {
    operator_hand_back(RunMode::Shadow, Resume::Auto).await;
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
