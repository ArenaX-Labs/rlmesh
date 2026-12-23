//! A scripted robot in an in-process session, and the models that drive it, for the tests of a
//! run on the wall clock. Every wait is on a condition; nothing asserts on how long anything took.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rlmesh::adapters::{ModelSpec, SpecMetadata};
use rlmesh::prelude::*;
use rlmesh::{
    Clock, DType, Flow, Model, ModelOptions, RunHooks, RunOptions, RunResult, StepEvent, Tensor,
};
use rlmesh_session::SessionAddress;
use rlmesh_session::address::Address;
use rlmesh_session::edge::{EdgeMode, Robot};
use rlmesh_session::sdk::EmbeddedHost;

pub const WAIT: Duration = Duration::from_secs(20);

/// How much slower than the machine's the clock of the host, the robot and the runs is, so that a
/// busy machine is still in time for each of their deadlines.
const SLOWER: i64 = 4;

pub const VLA_ROBOT: &str = r#"{
    "scene/cam": {"kind": "camera", "width": 8, "height": 6, "hz": 30},
    "wrist/cam": {"kind": "camera", "width": 8, "height": 6, "hz": 30},
    "tcp": {"kind": "pose", "frame": "robot_base", "child": "tool0", "hz": 100,
            "command": "delta", "safe": "stop", "max_action_age_ms": 5000},
    "gripper": {"kind": "gripper", "hz": 100, "command": "position", "safe": "hold",
                "max_action_age_ms": 5000},
    "task": {"kind": "text"}
}"#;

pub const VLA_SPEC: &str = r#"{
  "input": {
    "primary": {"type": "image", "role": "image/primary", "height": 4, "width": 4,
                "fit": "stretch"},
    "wrist": {"type": "image", "role": "image/wrist", "height": 4, "width": 4,
              "fit": "stretch"},
    "instruction": {"type": "text", "role": "text/instruction"},
    "state": {"type": "state", "components": [
      {"dim": 3, "role": "proprio/eef_pos", "unit": 1, "frame": "robot_base"},
      {"encoding": "axis_angle", "role": "proprio/eef_rot", "unit": 1, "frame": "robot_base"},
      {"dim": 1, "role": "proprio/gripper", "polarity": "open", "range": [0, 1]}]}
  },
  "output": {"components": [
    {"dim": 3, "role": "action/delta_eef_pos", "unit": 1.0, "frame": "robot_base",
     "reference": "current"},
    {"dim": 3, "encoding": "axis_angle", "role": "action/delta_eef_rot", "unit": 1.0,
     "frame": "robot_base", "reference": "current"},
    {"dim": 1, "role": "action/gripper", "polarity": "open", "range": [0, 1]}]}
}"#;

/// A model that returns a chunk of small actions and counts its calls.
#[derive(Clone, Default)]
pub struct Steady {
    pub calls: Arc<AtomicU64>,
}

/// [`Steady`], which always predicts eight actions and says so.
#[derive(Clone, Default)]
pub struct Eight(pub Steady);

impl Policy for Eight {
    const CORNERS: Corners = Corners::PREDICT.union(Corners::PREDICT_CHUNK);
    const NATIVE_CHUNK: Option<u32> = Some(8);

    fn predict(&mut self, observation: Value) -> rlmesh::Result<Value> {
        self.0.predict(observation)
    }

    fn predict_chunk(&mut self, observation: Value, _: u32) -> rlmesh::Result<Value> {
        self.0.predict_chunk(observation, 8)
    }
}

impl Policy for Steady {
    const CORNERS: Corners = Corners::PREDICT.union(Corners::PREDICT_CHUNK);

    fn predict(&mut self, observation: Value) -> rlmesh::Result<Value> {
        self.predict_chunk(observation, 1)
    }

    fn predict_chunk(&mut self, _: Value, horizon: u32) -> rlmesh::Result<Value> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let frames = horizon as usize;
        let values: Vec<f32> = (0..frames * 7).map(|i| (i % 7) as f32 * 0.01).collect();
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let shape: &[usize] = if frames == 1 { &[7] } else { &[frames, 7] };
        Value::Tensor(Tensor::new(&bytes, shape, DType::Float32)?).pipe(Ok)
    }
}

pub trait Pipe: Sized {
    fn pipe<T>(self, f: impl FnOnce(Self) -> T) -> T {
        f(self)
    }
}

impl<T> Pipe for T {}

pub fn model(policy: &(impl Policy + Clone)) -> Model {
    spec_model(policy, VLA_SPEC)
}

pub fn spec_model(policy: &(impl Policy + Clone), spec: &str) -> Model {
    Model::new(
        policy.clone(),
        ModelOptions {
            spec: Some(ModelSpec::from_json(spec).unwrap().into()),
            ..Default::default()
        },
    )
    .unwrap()
}

/// A model that returns this many zeros per action.
#[derive(Clone)]
pub struct Zeros(pub usize);

impl Policy for Zeros {
    const CORNERS: Corners = Corners::PREDICT;

    fn predict(&mut self, _: Value) -> rlmesh::Result<Value> {
        Ok(Value::Tensor(Tensor::new(
            &vec![0; self.0 * 4],
            &[self.0],
            DType::Float32,
        )?))
    }
}

/// Stops the run after `limit` steps, and reports each step's count.
pub struct StopAfter {
    pub limit: i64,
    pub seen: mpsc::Sender<i64>,
    pub gate: Option<Arc<AtomicBool>>,
}

impl RunHooks for StopAfter {
    fn on_step(&mut self, event: &StepEvent) -> rlmesh::Result<Flow> {
        let _ = self.seen.send(event.step);
        let open = self
            .gate
            .as_ref()
            .is_none_or(|gate| gate.load(Ordering::SeqCst));
        if open && event.step + 1 >= self.limit {
            return Ok(Flow::Stop(Some("enough".into())));
        }
        Ok(Flow::Continue)
    }
}

pub fn publish(robot: &Robot, path: &str, now: i64) {
    let f32s = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    match path {
        "scene/cam" | "wrist/cam" => {
            robot.publish(path, now, &[&[7_u8; 8 * 6 * 3]]).unwrap();
        }
        "tcp" | "arm/tcp" => {
            let part = robot.part(path).unwrap();
            let straight: &[f32] = match part.fields[1].shape[0] {
                6 => &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                _ => &[0.0, 0.0, 0.0, 1.0],
            };
            let (pos, rot) = (f32s(&[0.1, 0.2, 0.3]), f32s(straight));
            robot.publish(path, now, &[&pos, &rot]).unwrap();
        }
        "gripper" => {
            robot.publish(path, now, &[&f32s(&[0.5])]).unwrap();
        }
        "task" => {
            robot.publish(path, now, &[b"pick the cube"]).unwrap();
        }
        "arm" => {
            let part = robot.part(path).unwrap();
            let fields: Vec<Vec<u8>> = part
                .fields
                .iter()
                .map(|field| f32s(&vec![0.1; field.shape[0] as usize]))
                .collect();
            let fields: Vec<&[u8]> = fields.iter().map(Vec::as_slice).collect();
            robot.publish(path, now, &fields).unwrap();
        }
        other => panic!("no sample for {other}"),
    }
}

/// What a robot's edges handed it to do, in order: a part and its values.
pub type Dispatched = Arc<Mutex<Vec<(String, Vec<f32>)>>>;

/// A running robot loop: [`World::publishing`].
pub struct Publishing {
    pub dispatched: Dispatched,
    ticks: Arc<AtomicU64>,
    stop: mpsc::Sender<()>,
    old: Arc<Mutex<(Vec<&'static str>, i64)>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Publishing {
    /// Waits until the robot was handed a command `wanted` holds for.
    pub fn until(&self, path: &str, wanted: impl Fn(&[f32]) -> bool) -> Vec<f32> {
        let gives_up = std::time::Instant::now() + WAIT;
        loop {
            let handed = self.of(path);
            if let Some(values) = handed.iter().find(|values| wanted(values)) {
                return values.clone();
            }
            if std::time::Instant::now() > gives_up {
                panic!("{path} was last handed {:?}", handed.last());
            }
            std::thread::yield_now();
        }
    }

    /// Waits until the robot's loop ran `n` more times.
    pub fn tick(&self, n: u64) {
        let until = self.ticks.load(Ordering::SeqCst) + n;
        while self.ticks.load(Ordering::SeqCst) < until {
            std::thread::yield_now();
        }
    }

    /// What the robot was handed for `path` so far.
    pub fn of(&self, path: &str) -> Vec<Vec<f32>> {
        let all = self.dispatched.lock().unwrap();
        let of = all.iter().filter(|(at, _)| at == path);
        of.map(|(_, values)| values.clone()).collect()
    }

    /// From now on the samples of `paths` say they were taken `ago`.
    pub fn age(&self, paths: &[&'static str], ago: Duration) {
        let ago = i64::try_from(ago.as_nanos()).unwrap();
        *self.old.lock().unwrap() = (paths.to_vec(), ago);
    }
}

impl Drop for Publishing {
    fn drop(&mut self) {
        let _ = self.stop.send(());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

pub struct World {
    pub rt: tokio::runtime::Runtime,
    pub host: Option<EmbeddedHost>,
    pub robot: Arc<Robot>,
}

/// `robot_json` with parts that wait seconds for their next action before they stop themselves, so
/// that a machine too busy to run the model in time does not stop the robot.
fn patient(robot_json: &str) -> String {
    let mut parts: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(robot_json).unwrap();
    for part in parts.values_mut().filter(|p| p.get("command").is_some()) {
        part["hold_max_ms"] = 5000.into();
    }
    serde_json::Value::Object(parts).to_string()
}

impl World {
    pub fn start(robot_json: &str) -> Self {
        Self::declared(&patient(robot_json))
    }

    /// A robot that declares `robot_json` as it is.
    pub fn declared(robot_json: &str) -> Self {
        rlmesh_session::clock::slow_down(SLOWER);
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let (host, robot) = rt.block_on(async {
            let host = EmbeddedHost::start(
                &Address::session(":0/wall").unwrap(),
                Duration::from_millis(500),
            )
            .await
            .unwrap();
            let robot = rlmesh_session::sdk::connect_robot(host.address(), "arm", robot_json, WAIT)
                .await
                .unwrap();
            (host, Arc::new(robot))
        });
        let host = Some(host);
        Self { rt, host, robot }
    }

    pub fn session(&self) -> &SessionAddress {
        self.host.as_ref().unwrap().address()
    }

    pub fn address(&self) -> String {
        self.session().participant_invite("arm")
    }

    /// Closes the session's host, as a host process that ends does.
    pub fn close_host(&mut self) {
        let host = self.host.take().unwrap();
        self.rt.block_on(host.close()).unwrap();
    }

    /// Ends the robot's process and starts it again, declaring `robot_json`.
    pub fn restart_robot(&mut self, robot_json: &str) {
        let robot_json = &patient(robot_json);
        let session = self.session().clone();
        let connect = |name: &'static str, json: &str| {
            let joined = rlmesh_session::sdk::connect_robot(&session, name, json, WAIT);
            Arc::new(self.rt.block_on(joined).unwrap())
        };
        let spare = connect("spare", r#"{"x": {"kind": "value", "hz": 1}}"#);
        let old = std::mem::replace(&mut self.robot, spare);
        self.rt
            .block_on(rlmesh_session::sdk::close_robot(old))
            .unwrap();
        let session = self.session().clone();
        let joined = rlmesh_session::sdk::connect_robot(&session, "arm", robot_json, WAIT);
        self.robot = Arc::new(self.rt.block_on(joined).unwrap());
    }

    pub fn arm(&self) {
        self.rt.block_on(self.robot.participant().arm()).unwrap();
    }

    pub fn disarm(&self) {
        self.rt.block_on(self.robot.participant().disarm()).unwrap();
    }

    /// Waits until the session's state satisfies `done`.
    pub fn until(
        &self,
        what: &str,
        done: impl FnMut(&rlmesh_session::wire::AuthoritySnapshot) -> bool,
    ) {
        self.rt
            .block_on(self.robot.participant().wait_for(what, WAIT, done))
            .unwrap_or_else(|e| panic!("{what}: {e}"));
    }

    /// A robot loop that publishes the samples of `paths` until stopped, as a robot keeps
    /// publishing whether or not a model reads it: its period is the robot's, not a wait any
    /// assertion depends on.
    pub fn publishing(&self, paths: &[&'static str]) -> Publishing {
        let (stop, stopped) = mpsc::channel::<()>();
        let old: Arc<Mutex<(Vec<&'static str>, i64)>> = Arc::default();
        let (robot, aged, paths) = (self.robot.clone(), old.clone(), paths.to_vec());
        let dispatched = Dispatched::default();
        let log = dispatched.clone();
        let ticks = Arc::<AtomicU64>::default();
        let ticked = ticks.clone();
        let thread = std::thread::spawn(move || {
            loop {
                let now = robot.participant().clock().now_ns();
                let aged = aged.lock().unwrap().clone();
                for path in &paths {
                    let taken = if aged.0.contains(path) {
                        now - aged.1
                    } else {
                        now
                    };
                    publish(&robot, path, taken);
                    let Ok(Some(due)) = robot.due(path) else {
                        continue;
                    };
                    if due.handover.is_some() {
                        robot.handover_done(path).unwrap();
                    }
                    if let (EdgeMode::Driving, Some(action)) = (due.mode, due.action) {
                        let values = action.value.as_chunks::<4>().0.iter();
                        let values = values.map(|b| f32::from_le_bytes(*b)).collect();
                        log.lock().unwrap().push(((*path).to_string(), values));
                    }
                }
                ticked.fetch_add(1, Ordering::SeqCst);
                match stopped.recv_timeout(Duration::from_millis(20)) {
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    _ => return,
                }
            }
        });
        Publishing {
            dispatched,
            ticks,
            stop,
            old,
            thread: Some(thread),
        }
    }

    /// Each leased part, by path, and who holds it.
    pub fn leased(snapshot: &rlmesh_session::wire::AuthoritySnapshot) -> Vec<(String, String)> {
        let mut leased: Vec<(String, String)> = snapshot
            .leases
            .iter()
            .map(|l| (snapshot.part_name(l.channel), l.holder.to_string()))
            .collect();
        leased.sort();
        leased
    }

    pub fn accepted(&self, path: &str) -> u64 {
        self.robot.edge_stats(path).unwrap().accepted
    }

    /// Waits until the robot's edge accepted a chunk on `path`; the test runner's timeout ends
    /// a wait that never does.
    pub fn until_accepted(&self, path: &str) {
        while self.accepted(path) == 0 {
            std::thread::yield_now();
        }
    }
}

pub const ALL: [&str; 5] = ["scene/cam", "wrist/cam", "tcp", "gripper", "task"];

pub fn run(model: &Model, address: &str, options: RunOptions<'_>) -> rlmesh::Result<RunResult> {
    model.run(address, options)
}

pub const UR10E: &str = include_str!("../../../rlmesh-protocol/tests/fixtures/robots/ur10e.json");

pub const JOINT_SPEC: &str = r#"{
  "input": {"q": {"type": "state", "components": [{"dim": 6, "role": "proprio/joint_pos", "unit": 1, "labels": ["shoulder_pan_joint",
    "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]}]}},
  "output": {"components": [{"dim": 6, "role": "action/joint_pos", "unit": 1, "labels": ["shoulder_pan_joint",
    "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]}]}
}"#;

pub const EEF_SPEC: &str = r#"{
  "input": {"q": {"type": "state", "components": [{"dim": 6, "role": "proprio/joint_pos", "unit": 1, "labels": ["shoulder_pan_joint",
    "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]}]}},
  "output": {"components": [
    {"dim": 3, "role": "action/delta_eef_pos", "unit": 1.0, "frame": "robot_base",
     "reference": "current"},
    {"dim": 3, "encoding": "axis_angle", "role": "action/delta_eef_rot", "unit": 1.0,
     "frame": "robot_base", "reference": "current"}]}
}"#;

pub const GRIPPER_SPEC: &str = r#"{
  "input": {"g": {"type": "state", "components": [
    {"dim": 1, "role": "proprio/gripper", "polarity": "open", "range": [0, 1]}]}},
  "output": {"components": [
    {"dim": 1, "role": "action/gripper", "polarity": "open", "range": [0, 1]}]}
}"#;

/// Runs until the gate opens, then stops at its next step.
pub fn gated(seen: mpsc::Sender<i64>, gate: &Arc<AtomicBool>) -> StopAfter {
    StopAfter {
        limit: 1,
        seen,
        gate: Some(gate.clone()),
    }
}

/// [`Steady`], which from `hold` on says it is inside its predict and waits to be let go.
#[derive(Clone)]
pub struct Held {
    pub steady: Steady,
    pub hold: Arc<AtomicBool>,
    pub inside: mpsc::Sender<()>,
    pub go: Arc<Mutex<mpsc::Receiver<()>>>,
}

impl Policy for Held {
    const CORNERS: Corners = Corners::PREDICT.union(Corners::PREDICT_CHUNK);

    fn predict(&mut self, observation: Value) -> rlmesh::Result<Value> {
        self.predict_chunk(observation, 1)
    }

    fn predict_chunk(&mut self, observation: Value, horizon: u32) -> rlmesh::Result<Value> {
        if self.hold.load(Ordering::SeqCst) {
            self.inside.send(()).unwrap();
            self.go.lock().unwrap().recv_timeout(WAIT).unwrap();
        }
        self.steady.predict_chunk(observation, horizon)
    }
}

pub fn driving(hooks: &mut StopAfter) -> RunOptions<'_> {
    RunOptions {
        clock: Clock::wall().tick_hz(20.0).replan_every(4).into(),
        hooks: Some(hooks),
        ..Default::default()
    }
}

/// Returns the same values for every action, and a chunk of `1` of them when it says none.
#[derive(Clone)]
pub struct Always(pub Vec<f32>);

impl Policy for Always {
    const CORNERS: Corners = Corners::PREDICT;

    fn predict(&mut self, _: Value) -> rlmesh::Result<Value> {
        let bytes: Vec<u8> = self.0.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tensor = Tensor::new(&bytes, &[self.0.len()], DType::Float32)?;
        Ok(Value::Tensor(tensor))
    }
}

/// A run in progress, for what a test does meanwhile.
pub struct Running {
    /// The count of each step as it ends.
    pub steps: mpsc::Receiver<i64>,
    pub cancel: rlmesh::ext::CancelToken,
    /// Why the run failed, once it did.
    failed: Arc<Mutex<Option<String>>>,
}

impl Running {
    /// Waits for `n` more steps.
    pub fn step(&self, n: usize) {
        for _ in 0..n {
            let step = self.steps.recv_timeout(WAIT);
            step.unwrap_or_else(|e| panic!("no step ({e}): {:?}", self.failed.lock().unwrap()));
        }
    }
}

/// Runs `model` at `address` as `options` say while `body` runs, then stops it at its next step.
/// A `body` that leaves the run where it steps no more cancels it.
pub fn during<R>(
    model: &Model,
    address: &str,
    options: RunOptions<'static>,
    body: impl FnOnce(&Running) -> R,
) -> (R, rlmesh::Result<RunResult>) {
    let gate = Arc::new(AtomicBool::new(false));
    let (seen, steps) = mpsc::channel();
    let running = Running {
        steps,
        cancel: rlmesh::ext::CancelToken::new(),
        failed: Arc::default(),
    };
    std::thread::scope(|scope| {
        let mut hooks = gated(seen, &gate);
        let (token, failed) = (running.cancel.clone(), running.failed.clone());
        let (ends, ended) = mpsc::channel::<()>();
        let run = scope.spawn(move || {
            let _ends = ends;
            let options = RunOptions {
                hooks: Some(&mut hooks),
                cancel: Some(token),
                ..options
            };
            let result = run(model, address, options);
            *failed.lock().unwrap() = result.as_ref().err().map(ToString::to_string);
            drop(hooks);
            result
        });
        struct Cancels(Option<rlmesh::ext::CancelToken>);
        impl Drop for Cancels {
            fn drop(&mut self) {
                if let Some(token) = self.0.take() {
                    token.cancel();
                }
            }
        }
        // A body that panics ends the run, so that the scope can end.
        let mut cancels = Cancels(Some(running.cancel.clone()));
        let out = body(&running);
        cancels.0 = None;
        gate.store(true, Ordering::SeqCst);
        // It ends at its next step, and one that steps no more is cancelled, not waited for.
        if ended.recv_timeout(WAIT) == Err(mpsc::RecvTimeoutError::Timeout) {
            running.cancel.cancel();
        }
        (out, run.join().unwrap())
    })
}

/// The clock most of these runs follow.
pub fn wall(tick_hz: f64, replan_every: u32) -> Option<Clock> {
    Clock::wall()
        .tick_hz(tick_hz)
        .replan_every(replan_every)
        .into()
}

/// Who holds the part at `path` of the robot `arm`.
pub fn holder(snapshot: &rlmesh_session::wire::AuthoritySnapshot, path: &str) -> Option<String> {
    let part = format!("arm:{path}");
    let mut leased = World::leased(snapshot).into_iter();
    leased.find(|(at, _)| *at == part).map(|(_, holder)| holder)
}

impl Drop for World {
    /// Says why the robot took no commands, for a test that failed waiting for one.
    #[allow(clippy::print_stderr, reason = "a failing test's own output")]
    fn drop(&mut self) {
        if std::thread::panicking()
            && let Some(view) = self.robot.participant().authority()
        {
            eprintln!("the robot is {:?}, held: {:?}", view.mode, view.held);
        }
    }
}
