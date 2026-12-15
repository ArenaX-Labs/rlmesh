use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use napi::bindgen_prelude::{BigInt, Either, Uint8Array};
use napi::threadsafe_function::{ThreadsafeFunction, ThreadsafeFunctionCallMode};
use napi::{Result, Status, tokio};
use napi_derive::napi;
use rlmesh::realtime::{self, BoundController, LockstepController, LockstepRunError, RunSettings};
use rlmesh_session::sdk::{self, BindControllerError, EmbeddedHost};
use rlmesh_session::spec::apply::Value;
use rlmesh_session::spec::{ControllerSpec, RunOptions};
use rlmesh_session::wire::RobotClock;
use rlmesh_session::{
    Controller, Observation, Predictor, Resume, RunError, RunEvent, RunMode, Sent, Step,
};

use crate::errors::{
    bind_controller_err, binding_refused, error, exception, invalid, lockstep_err, message_of,
    observe_err, realtime_bind_err, send_err, session_err,
};
use crate::health::{SessionHealth, read_health};
use crate::observation::NativeObservation;
use crate::stats::{AnyStats, LockstepStats, RunStats, lockstep_stats, run_stats};
use crate::values::{EntryValue, PartInfo, part_info, value_out, values_in};
use crate::{ns, place, priority, seq, timeout};

#[napi(object)]
pub struct BindOptions {
    pub priority: Option<String>,
    pub under: Option<String>,
    pub at: Option<HashMap<String, String>>,
    pub positional: Option<Vec<String>>,
    pub allow: Option<Vec<String>>,
    pub captures: Option<HashMap<String, String>>,
    pub timeout_s: Option<f64>,
    pub publishes_json: Option<String>,
}

fn run_options(
    name: &str,
    robot: Option<&str>,
    opts: &BindOptions,
) -> std::result::Result<RunOptions, String> {
    let pairs = |map: &Option<HashMap<String, String>>| {
        map.clone().unwrap_or_default().into_iter().collect()
    };
    sdk::BindOptions {
        name,
        robot,
        under: opts.under.as_deref(),
        at: pairs(&opts.at),
        positional: opts.positional.as_deref().unwrap_or_default(),
        allow: opts.allow.as_deref().unwrap_or_default(),
        captures: pairs(&opts.captures),
    }
    .run_options()
}

#[napi(object)]
pub struct ActionInfo {
    pub entry: String,
    pub part: Option<String>,
    pub chunk: u32,
}

#[napi(object)]
pub struct SentChunk {
    pub entry: String,
    pub seq: Option<i64>,
}

#[napi(object)]
pub struct HeldLease {
    pub path: String,
    pub token: BigInt,
}

#[napi(object)]
pub struct RunEventInfo {
    pub kind: String,
    pub message: String,
    pub measured_hz: Option<f64>,
    pub expected_hz: Option<f64>,
    pub cause: Option<String>,
    pub drifting: Option<bool>,
    pub pending_s: Option<f64>,
    pub part: Option<String>,
    pub by: Option<String>,
}

type Reply = std::result::Result<Vec<(String, Value)>, String>;

type PredictFn = ThreadsafeFunction<NativeObservation, (), NativeObservation, Status, false>;

type StepFn = ThreadsafeFunction<NativeStep, (), NativeStep, Status, false>;

#[napi]
pub struct NativeStep {
    shadow: bool,
    time_ns: i64,
    actions: Mutex<Vec<StepEntry>>,
}

#[napi(object)]
pub struct StepEntry {
    pub entry: String,
    pub part: Option<String>,
    pub seq: Option<i64>,
    pub actions: Option<EntryValue>,
}

impl NativeStep {
    fn new(step: &Step) -> Self {
        Self {
            shadow: step.shadow,
            time_ns: step.snapshot_ns,
            actions: Mutex::new(
                step.actions
                    .iter()
                    .map(|a| StepEntry {
                        entry: a.entry.clone(),
                        part: a.part.clone(),
                        seq: a.seq.map(seq),
                        actions: a.actions().map(|v| value_out(a.entry.clone(), v)),
                    })
                    .collect(),
            ),
        }
    }
}

#[napi]
impl NativeStep {
    #[napi(getter)]
    pub fn shadow(&self) -> bool {
        self.shadow
    }

    #[napi(getter)]
    pub fn time_ns(&self) -> BigInt {
        BigInt::from(self.time_ns)
    }

    /// Takes the action entries (the arrays move to JS: a second call
    /// returns none).
    #[napi]
    pub fn take_actions(&self) -> Vec<StepEntry> {
        self.actions
            .lock()
            .map(|mut v| std::mem::take(&mut *v))
            .unwrap_or_default()
    }
}

enum Ran {
    Wall(std::result::Result<RunStats, RunError<String>>),
    Lockstep(std::result::Result<LockstepStats, LockstepRunError<String>>),
}

/// `predict`, called from the run loop's thread: the observation goes to JS
/// and the thread waits for [`NativeController::reply`]. Each completed start
/// goes to `on_step`, without waiting.
struct JsPredictor {
    predict: PredictFn,
    on_step: Option<StepFn>,
    replies: mpsc::Receiver<Reply>,
    closing: Arc<AtomicBool>,
}

impl Predictor for JsPredictor {
    type Error = String;

    fn predict(
        &mut self,
        observation: Observation,
        snapshot_ns: i64,
    ) -> std::result::Result<Vec<(String, Value)>, String> {
        let start = NativeObservation::new(observation, snapshot_ns);
        let status = self
            .predict
            .call(start, ThreadsafeFunctionCallMode::NonBlocking);
        if status != Status::Ok {
            return Err(format!("predict could not be called: {status}"));
        }
        loop {
            match self.replies.recv_timeout(Duration::from_millis(20)) {
                Ok(reply) => return reply,
                Err(RecvTimeoutError::Timeout) if !self.closing.load(Ordering::Relaxed) => {}
                Err(_) => return Err("the controller closed while predict ran".into()),
            }
        }
    }

    fn step(&mut self, step: &Step) -> std::result::Result<(), String> {
        let Some(on_step) = &self.on_step else {
            return Ok(());
        };
        match on_step.call(
            NativeStep::new(step),
            ThreadsafeFunctionCallMode::NonBlocking,
        ) {
            Status::Ok => Ok(()),
            status => Err(format!("onStep could not be called: {status}")),
        }
    }
}

#[derive(Clone)]
enum Driving {
    Wall(Arc<Controller>),
    Lockstep(Arc<LockstepController>),
}

#[napi]
pub struct NativeController {
    name: String,
    controller: Mutex<Option<Driving>>,
    published: Option<Arc<rlmesh_session::edge::Published>>,
    replies: Mutex<Option<SyncSender<Reply>>>,
    closing: Arc<AtomicBool>,
    session: EmbeddedHost,
}

/// Attaches as `name` at `options.priority` to the session `address`
/// names, placed by the hosting rule, waits for `robot`'s parts
/// (`null`: the session's view of every robot, each under its name), binds
/// `spec_json` (the controller spec) with the run-time options, and
/// declares the binding, on the robot's clock as it declared it: a
/// lockstep robot is bound alone, through its exchange.
#[napi]
pub async fn bind_controller(
    address: String,
    name: String,
    spec_json: String,
    robot: Option<String>,
    options: BindOptions,
) -> Result<NativeController> {
    let wait = timeout(options.timeout_s.unwrap_or(10.0))?;
    let class = priority(options.priority.as_deref().unwrap_or("model"))?;
    let run_options = run_options(&name, robot.as_deref(), &options)
        .map_err(|why| binding_refused(format!("binding refused: {why}")))?;
    let session = place(&address).await?;
    let address = session.address().clone();
    let (driving, published) = match options.publishes_json.as_deref() {
        Some(publishes) => {
            let (controller, published) = sdk::bind_controller_publishing(
                &address,
                &name,
                &spec_json,
                publishes,
                &run_options,
                class,
                wait,
            )
            .await
            .map_err(bind_controller_err)?;
            (
                Driving::Wall(Arc::new(controller)),
                Some(Arc::new(published)),
            )
        }
        None => {
            let spec = ControllerSpec::parse(&spec_json).map_err(|why| {
                bind_controller_err(BindControllerError::Spec(format!("{name}: {why}")))
            })?;
            let bound = realtime::bind(&address, &name, &spec, &run_options, class, wait)
                .await
                .map_err(realtime_bind_err)?;
            let driving = match bound {
                BoundController::Wall(controller) => Driving::Wall(Arc::new(controller)),
                BoundController::Lockstep(controller) => Driving::Lockstep(Arc::new(controller)),
            };
            (driving, None)
        }
    };
    Ok(NativeController {
        name,
        controller: Mutex::new(Some(driving)),
        published,
        replies: Mutex::new(None),
        closing: Arc::new(AtomicBool::new(false)),
        session,
    })
}

impl NativeController {
    fn bound(&self) -> Result<Driving> {
        self.controller
            .lock()
            .ok()
            .and_then(|c| c.clone())
            .ok_or_else(|| exception(format!("controller {} is closed", self.name)))
    }

    /// The wall clock's controller: a verb only it has (leases, sends,
    /// health) is refused for a lockstep robot.
    fn controller(&self) -> Result<Arc<Controller>> {
        match self.bound()? {
            Driving::Wall(controller) => Ok(controller),
            Driving::Lockstep(controller) => Err(exception(format!(
                "controller {} drives robot {}, which runs in lockstep: this call is for \
                 wall-clock robots (run() steps a lockstep robot, its lease held for it)",
                self.name,
                controller.robot()
            ))),
        }
    }

    fn binding(&self) -> Result<Arc<rlmesh_session::spec::bind::Binding>> {
        Ok(match self.bound()? {
            Driving::Wall(controller) => controller.binding(),
            Driving::Lockstep(controller) => controller.binding(),
        })
    }
}

#[napi]
impl NativeController {
    #[napi(getter)]
    pub fn name(&self) -> String {
        self.name.clone()
    }

    #[napi(getter)]
    pub fn clock(&self) -> Result<String> {
        Ok(match self.bound()? {
            Driving::Wall(_) => "wall",
            Driving::Lockstep(_) => "lockstep",
        }
        .into())
    }

    #[napi]
    pub fn published_parts(&self) -> Vec<PartInfo> {
        self.published
            .iter()
            .flat_map(|p| p.parts())
            .map(part_info)
            .collect()
    }

    /// Publishes one sample of one of this controller's own parts from its
    /// fields in declaration order (packed bytes; a string for text),
    /// captured at `capture_ns` (now by default). Returns the sample's seq,
    /// or `null` when coalesced.
    #[napi]
    pub fn publish(
        &self,
        path: String,
        fields: Vec<Either<String, Uint8Array>>,
        capture_ns: Option<BigInt>,
    ) -> Result<Option<i64>> {
        let published = self.published.as_ref().ok_or_else(|| {
            invalid(format!(
                "controller {} publishes nothing: pass publishes to Controller",
                self.name
            ))
        })?;
        let owned: Vec<Vec<u8>> = fields
            .into_iter()
            .map(|field| match field {
                Either::A(text) => text.into_bytes(),
                Either::B(bytes) => bytes.to_vec(),
            })
            .collect();
        let capture = match capture_ns {
            Some(at) => ns(&at, "captureNs")?,
            None => self.controller()?.participant().clock().now_ns(),
        };
        let sent = sdk::publish(published, &path, capture, owned).map_err(session_err)?;
        Ok(sent.map(seq))
    }

    #[napi(getter)]
    pub fn table(&self) -> Result<String> {
        Ok(self.binding()?.table())
    }

    #[napi(getter)]
    pub fn table_json(&self) -> Result<String> {
        Ok(self.binding()?.table_text())
    }

    #[napi(getter)]
    pub fn fingerprint(&self) -> Result<String> {
        Ok(self.binding()?.fingerprint.to_string())
    }

    #[napi(getter)]
    pub fn warnings(&self) -> Result<Vec<String>> {
        Ok(self.binding()?.warnings.clone())
    }

    #[napi(getter)]
    pub fn replan_hz(&self) -> Result<f64> {
        Ok(self.binding()?.replan_hz)
    }

    #[napi]
    pub fn actions(&self) -> Result<Vec<ActionInfo>> {
        Ok(self
            .binding()?
            .actions
            .iter()
            .map(|a| ActionInfo {
                entry: a.entry.clone(),
                part: a.part.as_ref().map(|p| p.path.to_string()),
                chunk: a.chunk,
            })
            .collect())
    }

    /// A controller start now. Throws `StartSkipped` when an input is missing,
    /// stale (without `allow: hold`) or has a window gap.
    #[napi]
    pub fn observe(&self) -> Result<NativeObservation> {
        let (observation, at) = self.controller()?.observe().map_err(observe_err)?;
        Ok(NativeObservation::new(observation, at))
    }

    #[napi]
    pub fn send(
        &self,
        values: Vec<EntryValue>,
        observation: &NativeObservation,
    ) -> Result<Vec<SentChunk>> {
        let controller = self.controller()?;
        let values = values_in(&values)?;
        let sent = controller
            .send(&values, &observation.meta.based_on, observation.time_ns)
            .map_err(send_err)?;
        Ok(sent
            .into_iter()
            .map(|(entry, outcome)| SentChunk {
                entry,
                seq: match outcome {
                    Sent::Seq(s) => Some(seq(s)),
                    Sent::NoLease | Sent::Dropped => None,
                },
            })
            .collect())
    }

    #[napi]
    pub async fn acquire(&self) -> Result<Vec<HeldLease>> {
        let controller = self.controller()?;
        let leases = controller.acquire().await.map_err(session_err)?;
        Ok(leases
            .iter()
            .map(|l| HeldLease {
                path: controller
                    .participant()
                    .part_by_id(l.channel)
                    .map_or_else(|_| l.channel.to_string(), |p| p.qualified()),
                token: BigInt::from(l.token.0),
            })
            .collect())
    }

    #[napi]
    pub async fn release(&self) -> Result<()> {
        let controller = self.controller()?;
        controller.release().await.map_err(session_err)
    }

    /// Whether this controller holds every lease its binding commands (a
    /// lockstep robot's, always: it is taken at bind).
    #[napi]
    pub fn holds(&self) -> Result<bool> {
        Ok(match self.bound()? {
            Driving::Wall(controller) => controller.holds(),
            Driving::Lockstep(_) => true,
        })
    }

    /// Runs the controller on a thread of its own, on its robot's clock,
    /// calling `predict(observation)` on the JS thread; each call is
    /// answered with `reply`. `on_step` gets each completed start. If a
    /// reply is an error, the leases are released and the run rejects with
    /// code `Predict`. Resolves to the run's counters, with its `clock`
    /// (taken as it returns, so a `close` racing the resolution cannot lose
    /// them).
    ///
    /// Wall clock: until `stop()`, `duration_s`, or a failure, at the
    /// replan rate with one inference in flight. `mode` is `command`
    /// (default) or `shadow`; `resume` is `manual` (default: a part a
    /// higher class took stays parked until `resume()`) or `auto`.
    ///
    /// Lockstep: `episodes` episodes (default 1), each from a reset seeded
    /// from `seed` as a model run seeds it, one `predict` per chunk, until
    /// each ends or `stop()`. `duration_s`, `mode: shadow` and `resume`
    /// throw `ValueError` here, as `episodes` and `seed` do on the wall
    /// clock.
    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub async fn run(
        &self,
        predict: PredictFn,
        duration_s: Option<f64>,
        mode: Option<String>,
        on_step: Option<StepFn>,
        resume: Option<String>,
        episodes: Option<i64>,
        seed: Option<i64>,
    ) -> Result<AnyStats> {
        let bound = self.bound()?;
        let mode = match mode.as_deref() {
            None => RunMode::Command,
            Some(name) => RunMode::from_name(name)
                .ok_or_else(|| invalid(format!("mode {name:?}: 'command' or 'shadow'")))?,
        };
        let resume = resume
            .as_deref()
            .map(|name| {
                Resume::from_name(name)
                    .ok_or_else(|| invalid(format!("resume {name:?}: 'manual' or 'auto'")))
            })
            .transpose()?;
        let episodes = episodes
            .map(|n| {
                u64::try_from(n)
                    .map_err(|_| invalid(format!("episodes={n}: a count, not negative")))
            })
            .transpose()?;
        let settings = RunSettings {
            duration: duration_s.map(timeout).transpose()?,
            mode,
            resume,
            episodes,
            seed,
        };
        let clock = match &bound {
            Driving::Wall(_) => RobotClock::Wall,
            Driving::Lockstep(_) => RobotClock::Lockstep,
        };
        settings.check(clock).map_err(invalid)?;
        let (tx, rx) = mpsc::sync_channel(1);
        {
            let mut slot = self.replies.lock().map_err(|_| exception("poisoned"))?;
            if slot.is_some() {
                return Err(exception(format!(
                    "controller {} is already running",
                    self.name
                )));
            }
            *slot = Some(tx);
        }
        let mut predictor = JsPredictor {
            predict,
            on_step,
            replies: rx,
            closing: self.closing.clone(),
        };
        let ran = tokio::task::spawn_blocking(move || match bound {
            Driving::Wall(controller) => Ran::Wall(
                controller
                    .run(&mut predictor, settings.wall())
                    .map(|()| run_stats(&controller)),
            ),
            Driving::Lockstep(controller) => Ran::Lockstep(
                controller
                    .run(&mut predictor, &settings)
                    .map(|stats| lockstep_stats(&stats)),
            ),
        })
        .await;
        if let Ok(mut slot) = self.replies.lock() {
            *slot = None;
        }
        match ran.map_err(|join| exception(format!("the run loop failed: {join}")))? {
            Ran::Wall(Ok(stats)) => Ok(Either::A(stats)),
            Ran::Wall(Err(RunError::Predict(message))) => Err(error("Predict", &[], message)),
            Ran::Wall(Err(RunError::Send(err))) => Err(send_err(err)),
            Ran::Wall(Err(RunError::Lost(reason))) => Err(error(
                "SessionLost",
                &[("reason", format!("{:?}", sdk::reason_name(reason.code)))],
                format!("the session was lost: {reason}"),
            )),
            Ran::Wall(Err(RunError::Rebind(why))) => Err(binding_refused(why)),
            Ran::Lockstep(Ok(stats)) => Ok(Either::B(stats)),
            Ran::Lockstep(Err(LockstepRunError::Predict(message))) => {
                Err(error("Predict", &[], message))
            }
            Ran::Lockstep(Err(LockstepRunError::Settings(why))) => Err(invalid(why)),
            Ran::Lockstep(Err(LockstepRunError::Robot(err))) => Err(lockstep_err(err)),
        }
    }

    /// Answers the start `run` handed to `predict`: the actions, or (with
    /// `error`) why `predict` failed.
    #[napi]
    pub fn reply(&self, values: Option<Vec<EntryValue>>, error: Option<String>) -> Result<()> {
        let reply = match (values, error) {
            (_, Some(message)) => Err(message),
            (Some(values), None) => values_in(&values).map_err(|e| message_of(&e)),
            (None, None) => Err("predict returned nothing".into()),
        };
        let sender = self
            .replies
            .lock()
            .ok()
            .and_then(|s| s.clone())
            .ok_or_else(|| exception(format!("controller {} is not running", self.name)))?;
        sender
            .try_send(reply)
            .map_err(|_| exception("a reply with no start waiting for it"))
    }

    #[napi]
    pub fn stop(&self) -> Result<()> {
        match self.bound()? {
            Driving::Wall(controller) => controller.stop(),
            Driving::Lockstep(controller) => controller.stop(),
        }
        Ok(())
    }

    #[napi]
    pub fn resume(&self) -> Result<Vec<String>> {
        Ok(self.controller()?.resume())
    }

    /// The session's live link health as the host last published it (once
    /// a second); with `wait`, the next publication. The first call
    /// subscribes and waits for one.
    #[napi]
    pub async fn health(&self, wait: bool, timeout_s: f64) -> Result<SessionHealth> {
        let controller = self.controller()?;
        read_health(controller.participant(), wait, timeout_s).await
    }

    #[napi]
    pub fn stats(&self) -> Result<AnyStats> {
        Ok(match self.bound()? {
            Driving::Wall(controller) => Either::A(run_stats(&controller)),
            Driving::Lockstep(controller) => Either::B(lockstep_stats(&controller.stats())),
        })
    }

    /// Takes the events reported so far, oldest first (none for a
    /// lockstep robot: its run waits on nothing and nobody takes its
    /// lease).
    #[napi]
    pub fn events(&self) -> Result<Vec<RunEventInfo>> {
        let events = match self.bound()? {
            Driving::Wall(controller) => controller.drain_events(),
            Driving::Lockstep(_) => Vec::new(),
        };
        Ok(events
            .into_iter()
            .map(|event| {
                let mut info = RunEventInfo {
                    kind: String::new(),
                    message: event.to_string(),
                    measured_hz: None,
                    expected_hz: None,
                    cause: None,
                    drifting: None,
                    pending_s: None,
                    part: None,
                    by: None,
                };
                match event {
                    RunEvent::RateDrift {
                        measured_hz,
                        expected_hz,
                        cause,
                        drifting,
                    } => {
                        info.kind = "rate_drift".into();
                        info.measured_hz = Some(measured_hz);
                        info.expected_hz = Some(expected_hz);
                        info.cause = Some(cause.to_string());
                        info.drifting = Some(drifting);
                    }
                    RunEvent::InferencePending { pending } => {
                        info.kind = "inference_pending".into();
                        info.pending_s = Some(pending.as_secs_f64());
                    }
                    RunEvent::RobotHeld { .. } => info.kind = "robot_held".into(),
                    RunEvent::ClockRefused { .. } => info.kind = "clock_refused".into(),
                    RunEvent::WaitingToArm { .. } => info.kind = "waiting_to_arm".into(),
                    RunEvent::Shadowing { .. } => info.kind = "shadowing".into(),
                    RunEvent::Commanding { .. } => info.kind = "commanding".into(),
                    RunEvent::InputLost { .. } => info.kind = "input_lost".into(),
                    RunEvent::Rebound { .. } => info.kind = "rebound".into(),
                    RunEvent::Parked { part, by, .. } => {
                        info.kind = "parked".into();
                        info.part = Some(part);
                        info.by = Some(by);
                    }
                    RunEvent::HandedBack { part, by, .. } => {
                        info.kind = "handed_back".into();
                        info.part = Some(part);
                        info.by = Some(by);
                    }
                }
                info
            })
            .collect())
    }

    #[napi]
    pub async fn close(&self) -> Result<()> {
        let taken = self.controller.lock().map(|mut c| c.take()).unwrap_or(None);
        let mut detached = Ok(());
        if let Some(driving) = taken {
            // A `predict` waiting on JS gives up, so the run can return.
            self.closing.store(true, Ordering::Relaxed);
            match driving {
                Driving::Wall(controller) => {
                    detached = sdk::close_controller(controller).await.map_err(session_err);
                }
                Driving::Lockstep(controller) => {
                    controller.stop();
                    controller.close().await;
                }
            }
        }
        // A session hosted here stops even when detaching failed.
        let stopped = self.session.close().await.map_err(session_err);
        detached.and(stopped)
    }
}
