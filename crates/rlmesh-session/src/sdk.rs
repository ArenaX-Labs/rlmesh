//! What every language binding shares (Python's extension, the Node addon):
//! the embedded host, joining as a robot, binding a controller, recording,
//! closing them, a robot's published fields, a due command's fields, a
//! controller's run-time options, the loop timer, link health and the names
//! errors and statuses carry. A binding only converts values to and from its
//! language.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use bytes::Bytes;

use crate::address::{Address, HostingOptions, Placed, SessionAddress, place_with};
use crate::controller::{Controller, ControllerConfig, ControllerError};
use crate::edge::{Due, EdgeConfig, EdgeError, EdgeMode, Published, Rejection, Robot};
use crate::error::SessionError;
use crate::participant::{LIVE_WAIT, NameRefusals, OwnSeats};
use crate::spec::apply::Tensor;
use crate::spec::bind::Dir;
use crate::spec::controller::Allow;
use crate::spec::{BindError, ControllerSpec, RunOptions};
use crate::wire::{CtlStatus, DType, PriorityClass, ReasonCode, Role};

/// How a binding reports a [`SessionError`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// The host refused a verb: its status (`LEASE_BUSY`).
    Refused(String),
    /// Nothing answered in time.
    Timeout,
    /// The value or the part named is wrong.
    Value,
    /// Anything else.
    Session,
}

impl ErrorKind {
    /// The kind of `err`.
    pub fn of(err: &SessionError) -> Self {
        match err {
            SessionError::Rejected(refusal) | SessionError::Unverified(refusal) => {
                Self::Refused(status_name(refusal.status))
            }
            SessionError::NoReply(_) | SessionError::Pending { .. } | SessionError::Timeout(..) => {
                Self::Timeout
            }
            SessionError::InvalidValue { .. }
            | SessionError::UnknownPart(_)
            | SessionError::WrongChannel { .. } => Self::Value,
            _ => Self::Session,
        }
    }
}

fn snake(camel: &str, upper: bool) -> String {
    let mut out = String::with_capacity(camel.len() + 4);
    for (i, c) in camel.chars().enumerate() {
        if c.is_ascii_uppercase() && i > 0 {
            out.push('_');
        }
        out.push(if upper {
            c.to_ascii_uppercase()
        } else {
            c.to_ascii_lowercase()
        });
    }
    out
}

/// A refusal's status as bindings name it (`LEASE_BUSY`).
pub fn status_name(status: CtlStatus) -> String {
    snake(&format!("{status:?}"), true)
}

/// An edge rejection's reason as bindings name it (`too_old`).
pub fn rejection_name(reason: Rejection) -> String {
    snake(&format!("{reason:?}"), false)
}

/// An edge mode's name (`driving`).
pub fn mode_name(mode: EdgeMode) -> &'static str {
    match mode {
        EdgeMode::Idle => "idle",
        EdgeMode::Driving => "driving",
        EdgeMode::Hold => "hold",
        EdgeMode::Safe => "safe",
        EdgeMode::Estop => "estop",
    }
}

/// A reason code as bindings name it (`robot_lost`).
pub fn reason_name(code: ReasonCode) -> String {
    code.name().to_ascii_lowercase()
}

/// Every edge mode, in ladder order.
pub const EDGE_MODES: [EdgeMode; 5] = [
    EdgeMode::Idle,
    EdgeMode::Driving,
    EdgeMode::Hold,
    EdgeMode::Safe,
    EdgeMode::Estop,
];

/// A priority class by name.
pub fn priority(name: &str) -> Result<PriorityClass, String> {
    match name {
        "safety" => Ok(PriorityClass::Safety),
        "operator" => Ok(PriorityClass::Operator),
        "model" => Ok(PriorityClass::Model),
        "scripted" => Ok(PriorityClass::Scripted),
        other => Err(format!(
            "priority {other:?}: safety, operator, model or scripted"
        )),
    }
}

/// A refusal's problems as `(code, "input" | "action", entry)`.
pub fn bind_problems(err: &BindError) -> Vec<(&'static str, &'static str, String)> {
    match err {
        BindError::Refused(refusal) => refusal
            .problems
            .iter()
            .map(|p| {
                let dir = match p.dir {
                    Dir::In => "input",
                    Dir::Out => "action",
                };
                (p.code.name(), dir, p.entry.clone())
            })
            .collect(),
        BindError::Options(_) => Vec::new(),
    }
}

/// One array from a binding: a numeric dtype by name, a shape and packed
/// native-endian bytes that fill it.
pub fn tensor(entry: &str, dtype: &str, shape: Vec<u32>, data: Vec<u8>) -> Result<Tensor, String> {
    let dtype = DType::from_name(dtype)
        .filter(|d| *d != DType::Utf8)
        .ok_or_else(|| format!("{entry}: dtype {dtype} is not numeric"))?;
    let elements: u64 = shape.iter().map(|d| u64::from(*d)).product();
    if elements.checked_mul(dtype.size()) != u64::try_from(data.len()).ok() {
        return Err(format!(
            "{entry}: {} bytes for {} {shape:?}",
            data.len(),
            dtype.name()
        ));
    }
    Ok(Tensor { dtype, shape, data })
}

/// A controller's run-time options. Maps are applied sorted, so errors
/// come in a stable order.
pub struct BindOptions<'a> {
    /// The controller's participant id.
    pub name: &'a str,
    /// The robot to bind to; `None`: the session's view of every robot
    /// (each under its name; actions name theirs, `gimbal-1:servos`).
    pub robot: Option<&'a str>,
    /// A subtree every `at` is under.
    pub under: Option<&'a str>,
    /// Explicit paths, by entry.
    pub at: Vec<(String, String)>,
    /// Entries matched by position.
    pub positional: &'a [String],
    /// Allowed conversions, by name.
    pub allow: &'a [String],
    /// Selector captures.
    pub captures: Vec<(String, String)>,
}

impl BindOptions<'_> {
    /// The options as the binder takes them.
    pub fn run_options(mut self) -> Result<RunOptions, String> {
        let mut options = RunOptions::named(self.name);
        if let Some(robot) = self.robot {
            options = options.robot(robot)?;
        }
        if let Some(under) = self.under {
            options = options.under(under)?;
        }
        self.at.sort();
        for (entry, path) in &self.at {
            options = options.at(entry, path)?;
        }
        for entry in self.positional {
            options = options.positional(entry);
        }
        for name in self.allow {
            let conversion = Allow::from_name(name)
                .ok_or_else(|| format!("allow: unknown conversion {name:?}"))?;
            options = options.allow(conversion);
        }
        self.captures.sort();
        for (capture, value) in &self.captures {
            options = options.capture(capture, value)?;
        }
        Ok(options)
    }
}

/// A session placed by the hosting rule (`address::place`): hosted in
/// this process, on a local TCP port and this process's
/// `CLOCK_MONOTONIC`, or joined when another process holds it.
pub struct EmbeddedHost {
    address: SessionAddress,
    placed: tokio::sync::Mutex<Option<Placed>>,
}

impl EmbeddedHost {
    /// Places the session `address` names (`":0"`: hosted here on an
    /// OS-assigned port); leases in a session hosted here lapse
    /// `lease_grace` after their holder's last heartbeat.
    pub async fn start(address: &Address, lease_grace: Duration) -> Result<Self, SessionError> {
        Self::start_with(address, lease_grace, &HostingOptions::default()).await
    }

    /// [`Self::start`], a session hosted here run with `options` (its board
    /// data path).
    pub async fn start_with(
        address: &Address,
        lease_grace: Duration,
        options: &HostingOptions,
    ) -> Result<Self, SessionError> {
        let placed = place_with(address, lease_grace, options).await?;
        Ok(Self {
            address: placed.address.clone(),
            placed: tokio::sync::Mutex::new(Some(placed)),
        })
    }

    /// What participants join.
    pub fn address(&self) -> &SessionAddress {
        &self.address
    }

    /// Its participants' link health, when this process hosts the session
    /// (empty otherwise): as of the host's last health interval.
    pub async fn health(&self) -> Vec<crate::ParticipantHealth> {
        match self.placed.lock().await.as_ref() {
            Some(placed) => placed.health().await,
            None => Vec::new(),
        }
    }

    /// Stops the host, if this process runs it (participants see it leave).
    pub async fn close(&self) -> Result<(), SessionError> {
        if let Some(mut placed) = self.placed.lock().await.take() {
            placed.close().await?;
        }
        Ok(())
    }
}

/// Joins as robot `name` and declares `robot_json` (the authored map). Every
/// robot `name` this process joins to one host shares its e-stop latch, so a
/// stop outlives a rejoin until it is cleared locally.
pub async fn connect_robot(
    address: &SessionAddress,
    name: &str,
    robot_json: &str,
    timeout: Duration,
) -> Result<Robot, EdgeError> {
    join_robot(address, name, robot_json, timeout, None).await
}

async fn join_robot(
    address: &SessionAddress,
    name: &str,
    robot_json: &str,
    timeout: Duration,
    own: Option<OwnSeats>,
) -> Result<Robot, EdgeError> {
    let latch = address
        .credential()
        .ok()
        .map(|c| process_latch(*c.host_static(), name));
    let participant = address
        .join_with(
            name,
            vec![Role::Embodiment],
            PriorityClass::Scripted,
            timeout,
            |config| {
                config.latch = latch;
                config.own = own;
            },
        )
        .await?;
    Robot::declare(participant, robot_json, EdgeConfig::default()).await
}

/// The robot a binding drives: read on every call, swapped by
/// [`keep_joined`] when it rejoins, emptied when it closes.
pub type RobotSlot = Arc<std::sync::Mutex<Option<Arc<Robot>>>>;

const REJOIN_ATTACH: Duration = Duration::from_secs(5);
const PRESENCE_CHECK: Duration = Duration::from_millis(250);
/// A host unheard for this long is gone. One that restarted between two checks shows no other
/// sign, since nothing it sends verifies any more.
const HOST_SILENT: Duration = Duration::from_secs(5);

/// How long a host has been silent, counted only while this process ran: one that was frozen
/// heard nothing either, and wakes to look again before it judges.
#[derive(Default)]
struct Silence {
    heard_ns: i64,
    checked_ns: i64,
    silent: Duration,
}

impl Silence {
    /// One check, every [`PRESENCE_CHECK`]: whether the host, last heard at `heard_ns`, is gone.
    fn gone(&mut self, now_ns: i64, heard_ns: i64) -> bool {
        let since = now_ns.saturating_sub(self.checked_ns);
        let since = Duration::from_nanos(u64::try_from(since).unwrap_or(0));
        self.checked_ns = now_ns;
        if self.heard_ns == heard_ns {
            self.silent += since.min(PRESENCE_CHECK * 2);
        } else {
            self.heard_ns = heard_ns;
            self.silent = Duration::ZERO;
        }
        self.silent >= HOST_SILENT
    }
}

fn dropped(robot: &Robot, silence: &mut Silence) -> Option<bool> {
    let participant = robot.participant();
    let now_ns = participant.clock().now_ns();
    let silent = silence.gone(now_ns, participant.host_heard_ns());
    if silent || participant.host_lost().is_some() {
        return Some(true);
    }
    let mine = participant.generation();
    participant.authority_view().with(|view| {
        let Some(view) = view else {
            return Some(false);
        };
        match view.participant(participant.id()) {
            None => Some(true),
            Some(me) if !me.present => Some(true),
            Some(me) if mine.is_some_and(|g| g != me.generation) => None,
            Some(_) => Some(false),
        }
    })
}

/// Keeps the robot in `slot` joined to the session at `address`: when the host
/// drops it or goes away and comes back, it joins again as `name`, declares
/// `robot_json` and is swapped into `slot`, so the binding's next call uses it. A
/// command group the old robot drove answers its first `due` on the new one with
/// its safe behaviour ([`Robot::follow`]). Runs until the slot empties or another
/// process takes the name over, seen in the session or when this one joins again: the
/// robot in the slot then gives up, and its next calls say so ([`Robot::give_up`]).
pub fn keep_joined(
    slot: RobotSlot,
    address: SessionAddress,
    name: String,
    robot_json: String,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(PRESENCE_CHECK);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let mut silence = Silence::default();
        loop {
            tick.tick().await;
            let Some(robot) = current(&slot) else {
                return;
            };
            match dropped(&robot, &mut silence) {
                Some(false) => continue,
                None => return taken_over(&robot, &name),
                Some(true) => {}
            }
            tracing::warn!(robot = %name, "the host dropped this robot: joining again");
            robot.participant().free_name(LIVE_WAIT).await;
            drop(robot);
            if !rejoin(&slot, &address, &name, &robot_json).await {
                return;
            }
        }
    })
}

fn current(slot: &RobotSlot) -> Option<Arc<Robot>> {
    slot.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

fn taken_over(robot: &Robot, name: &str) {
    tracing::warn!(robot = %name, "another process took this robot's name over");
    robot.give_up();
}

/// Joins again until it has, and swaps the new robot into `slot`: `false` when the slot emptied
/// or another process has the name.
async fn rejoin(slot: &RobotSlot, address: &SessionAddress, name: &str, robot_json: &str) -> bool {
    let own = OwnSeats::default();
    if let Some(robot) = current(slot) {
        own.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .extend(robot.participant().seat());
    }
    let mut refusals = NameRefusals::default();
    loop {
        if current(slot).is_none() {
            return false;
        }
        let joined = join_robot(address, name, robot_json, REJOIN_ATTACH, Some(own.clone())).await;
        match joined {
            Ok(robot) => {
                let mut held = slot
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let Some(before) = held.as_ref() else {
                    return false;
                };
                robot.follow(before);
                *held = Some(Arc::new(robot));
                tracing::info!(robot = %name, "joined again");
                return true;
            }
            Err(EdgeError::Session(SessionError::TakenOver(_))) => {
                if let Some(robot) = current(slot) {
                    taken_over(&robot, name);
                }
                return false;
            }
            Err(err) => {
                if matches!(&err, EdgeError::Session(err) if refusals.say(err)) {
                    tracing::warn!(
                        "robot {name} is still refused at {}, as if another robot had its name; \
                         it keeps trying: {err}",
                        address.base
                    );
                } else {
                    tracing::debug!(robot = %name, %err, "rejoin failed; trying again");
                }
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        }
    }
}

fn process_latch(home: [u8; 32], name: &str) -> Arc<crate::participant::LocalLatch> {
    type Latches =
        std::collections::HashMap<([u8; 32], String), Arc<crate::participant::LocalLatch>>;
    static LATCHES: std::sync::OnceLock<std::sync::Mutex<Latches>> = std::sync::OnceLock::new();
    LATCHES
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .entry((home, name.to_string()))
        .or_default()
        .clone()
}

/// Publishes one sample from its fields' bytes, in declaration order: a
/// lone field already packed (a multiple of 8 bytes) is sent without a
/// further copy.
pub fn publish(
    robot: &Published,
    path: &str,
    capture_ns: i64,
    mut fields: Vec<Vec<u8>>,
) -> Result<Option<u64>, SessionError> {
    let packed = robot.part(path).is_some_and(|part| {
        matches!(fields.as_slice(), [only] if part.fields.len() == 1 && only.len().is_multiple_of(8))
    });
    if packed {
        let value = fields.pop().map(Bytes::from).unwrap_or_default();
        robot.publish_packed(path, capture_ns, value)
    } else {
        let refs: Vec<&[u8]> = fields.iter().map(Vec::as_slice).collect();
        robot.publish(path, capture_ns, &refs)
    }
}

/// A due command's fields by name, or `None` without a command.
pub fn due_fields(robot: &Robot, due: &Due) -> Result<Option<Vec<(String, Tensor)>>, String> {
    let (Some(action), Some(command)) = (
        &due.action,
        robot.part(&due.path).and_then(|p| p.command.as_ref()),
    ) else {
        return Ok(None);
    };
    let layout = command.layout()?;
    let mut fields = Vec::with_capacity(command.fields.len());
    for (i, field) in command.fields.iter().enumerate() {
        let range = layout.field(i).ok_or("a text command")?;
        let bytes = action
            .value
            .get(range)
            .ok_or("an action shorter than its stride")?;
        fields.push((
            field.name.clone(),
            Tensor {
                dtype: field.dtype,
                shape: field.shape.clone(),
                data: bytes.to_vec(),
            },
        ));
    }
    Ok(Some(fields))
}

/// The inputs a due command's chunk was computed from: `(path, seq_first,
/// seq_last)`, with the robot's paths.
pub fn due_based_on(robot: &Robot, due: &Due) -> Vec<(String, u64, u64)> {
    due.action
        .iter()
        .flat_map(|a| &a.chunk.based_on)
        .map(|r| {
            let path = robot
                .path_of(r.channel)
                .map_or_else(|| r.channel.to_string(), str::to_string);
            (path, r.seq_first, r.seq_last)
        })
        .collect()
}

/// What a closed robot still owes its control loop: each command group a command drove answers
/// one more `due` with its safe behaviour, and then the robot is closed to it.
#[derive(Debug, Default)]
pub struct Parting(std::sync::Mutex<Vec<(Vec<String>, Due)>>);

impl Parting {
    /// Empties `slot` and keeps what its robot owes: whoever finds the slot empty finds it here.
    pub fn close(&self, slot: &RobotSlot) -> Option<Arc<Robot>> {
        let mut held = slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let robot = held.take()?;
        self.owed().extend(robot.retire());
        Some(robot)
    }

    /// The parts whose safe behaviour is still owed ([`Robot::standing`] of a closed robot).
    pub fn standing(&self) -> Vec<String> {
        let owed = self.owed();
        owed.iter().map(|(_, due)| due.path.clone()).collect()
    }

    /// The safe behaviour `path`'s group still owes, once.
    pub fn due(&self, path: &str) -> Option<Due> {
        let mut owed = self.owed();
        let at = owed
            .iter()
            .position(|(members, _)| members.iter().any(|m| m == path))?;
        Some(owed.swap_remove(at).1)
    }

    fn owed(&self) -> std::sync::MutexGuard<'_, Vec<(Vec<String>, Due)>> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Detaches a robot no other call holds, and its name is free when this returns;
/// one still shared is dropped (its presence withdrawn) when the last call returns.
pub async fn close_robot(robot: Arc<Robot>) -> Result<(), SessionError> {
    match Arc::try_unwrap(robot) {
        Ok(robot) => robot.detach().await,
        Err(_) => Ok(()),
    }
}

/// Why [`bind_controller`] failed.
#[derive(Debug, thiserror::Error)]
pub enum BindControllerError {
    /// The controller spec does not parse.
    #[error("binding refused: {0}")]
    Spec(String),
    /// Joining or binding failed.
    #[error(transparent)]
    Controller(#[from] ControllerError),
}

/// Joins as controller `name` at `priority`, waits for the robot's parts, binds
/// `spec_json` with `options` and declares the binding. A refused
/// controller leaves the session.
pub async fn bind_controller(
    address: &SessionAddress,
    name: &str,
    spec_json: &str,
    options: &RunOptions,
    priority: PriorityClass,
    timeout: Duration,
) -> Result<Controller, BindControllerError> {
    bind_controller_with(address, name, spec_json, None, options, priority, timeout)
        .await
        .map(|(controller, _)| controller)
}

/// [`bind_controller`] for a controller that also publishes annotations: it joins as a
/// controller and an embodiment, declares `publishes_json` (an authored map of
/// parts, none commandable) under its own name, and returns their publishers.
/// Its own parts are never bound to it; other controllers may read them.
pub async fn bind_controller_publishing(
    address: &SessionAddress,
    name: &str,
    spec_json: &str,
    publishes_json: &str,
    options: &RunOptions,
    priority: PriorityClass,
    timeout: Duration,
) -> Result<(Controller, Published), BindControllerError> {
    let (controller, published) = bind_controller_with(
        address,
        name,
        spec_json,
        Some(publishes_json),
        options,
        priority,
        timeout,
    )
    .await?;
    let published =
        published.ok_or_else(|| BindControllerError::Spec(format!("{name}: no parts")))?;
    Ok((controller, published))
}

async fn bind_controller_with(
    address: &SessionAddress,
    name: &str,
    spec_json: &str,
    publishes_json: Option<&str>,
    options: &RunOptions,
    priority: PriorityClass,
    timeout: Duration,
) -> Result<(Controller, Option<Published>), BindControllerError> {
    let spec = ControllerSpec::parse(spec_json)
        .map_err(|why| BindControllerError::Spec(format!("{name}: {why}")))?;
    bind_built_controller(
        address,
        name,
        &spec,
        publishes_json,
        options,
        priority,
        timeout,
    )
    .await
}

/// [`bind_controller`] (with `publishes_json`, [`bind_controller_publishing`]) for
/// a controller already built.
pub async fn bind_built_controller(
    address: &SessionAddress,
    name: &str,
    spec: &ControllerSpec,
    publishes_json: Option<&str>,
    options: &RunOptions,
    priority: PriorityClass,
    timeout: Duration,
) -> Result<(Controller, Option<Published>), BindControllerError> {
    if let Some(json) = publishes_json {
        let commandable = serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(json)
            .map_err(|why| BindControllerError::Spec(format!("{name}: publishes: {why}")))?
            .into_iter()
            .filter(|(_, part)| part.get("command").is_some())
            .map(|(path, _)| path)
            .collect::<Vec<_>>();
        if !commandable.is_empty() {
            return Err(BindControllerError::Spec(format!(
                "{name}: a controller publishes, never takes commands: {} declare `command`",
                commandable.join(", ")
            )));
        }
    }
    let roles = match publishes_json {
        Some(_) => vec![Role::Controller, Role::Embodiment],
        None => vec![Role::Controller],
    };
    let participant = address
        .join(name, roles, priority, timeout)
        .await
        .map_err(ControllerError::from)?;
    let published = match publishes_json {
        Some(json) => match Published::declare(&participant, json).await {
            Ok(published) => Some(published),
            Err(err) => {
                let _ = participant.detach().await;
                return Err(ControllerError::from(err).into());
            }
        },
        None => None,
    };
    if let Some(robot) = lockstep_robot_named(address, &participant).await {
        drop(published);
        let _ = participant.detach().await;
        return Err(ControllerError::from(BindError::Options(robot)).into());
    }
    let config = ControllerConfig {
        bind_timeout: timeout,
        ..ControllerConfig::default()
    };
    let participant = Arc::new(participant);
    match Controller::bind(participant.clone(), spec, options, config).await {
        Ok(controller) => Ok((controller, published)),
        Err(err) => {
            drop(published);
            if let Ok(participant) = Arc::try_unwrap(participant) {
                let _ = participant.detach().await;
            }
            Err(err.into())
        }
    }
}

async fn lockstep_robot_named(
    address: &SessionAddress,
    participant: &crate::participant::Participant,
) -> Option<String> {
    if address.name == crate::address::DEFAULT_SESSION {
        return None;
    }
    let me = participant.id();
    let robots = participant
        .authority()
        .is_some_and(|view| view.parts.iter().any(|p| &p.owner != me));
    if robots {
        return None;
    }
    let robot = crate::wire::ParticipantId::new(&address.name).ok()?;
    let keys = crate::wire::SessionKeys::new(
        &address.tenant,
        crate::address::session_id(crate::address::DEFAULT_SESSION),
    );
    if !crate::controller::serves_lockstep(participant, &keys.lockstep(&robot)).await {
        return None;
    }
    Some(format!(
        "{address} is robot {robot}'s participant address, not a session: session {} \
         holds nothing, and {robot} runs in lockstep in the host's default session; pass \
         session=\"{}\" and bind(\"{robot}\")",
        address.name, address.base,
    ))
}

/// Stops a controller's run, gives its leases back and detaches, once no other
/// call holds it (a `run` returns within one idle slice; after half a
/// second it is left to drop).
pub async fn close_controller(controller: Arc<Controller>) -> Result<(), SessionError> {
    controller.stop();
    let mut controller = controller;
    for _ in 0..50 {
        match Arc::try_unwrap(controller) {
            Ok(owned) => {
                let participant = owned.close().await;
                return match Arc::try_unwrap(participant) {
                    Ok(participant) => participant.detach().await,
                    Err(_) => Ok(()),
                };
            }
            Err(shared) => {
                controller = shared;
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }
    }
    Ok(())
}

/// A fixed-rate loop timer on `CLOCK_MONOTONIC`: [`Self::next`] says until
/// when to sleep. A tick more than a period late skips the missed ones
/// rather than bursting.
pub struct Rate {
    period_ns: i64,
    next_ns: AtomicU64,
    missed: AtomicU64,
}

impl Rate {
    /// A timer at `hz`.
    pub fn new(hz: f64) -> Result<Self, String> {
        if !(hz.is_finite() && hz > 0.0) {
            return Err(format!("rate {hz} Hz is not positive"));
        }
        Ok(Self {
            period_ns: ((1e9 / hz).round() as i64).max(1),
            next_ns: AtomicU64::new(0),
            missed: AtomicU64::new(0),
        })
    }

    /// The start of the next period, at `now_ns`, and how late this call is
    /// for it.
    pub fn next(&self, now_ns: i64) -> (i64, i64) {
        let mut next = i64::try_from(self.next_ns.load(Ordering::Relaxed)).unwrap_or(0);
        if next == 0 {
            next = now_ns;
        }
        if now_ns > next + self.period_ns {
            let behind = (now_ns - next) / self.period_ns;
            self.missed
                .fetch_add(behind.unsigned_abs(), Ordering::Relaxed);
            next += behind * self.period_ns;
        }
        self.next_ns.store(
            u64::try_from(next + self.period_ns).unwrap_or(0),
            Ordering::Relaxed,
        );
        (next, (now_ns - next).max(0))
    }

    /// Periods skipped because a call came more than a period late.
    pub fn missed(&self) -> u64 {
        self.missed.load(Ordering::Relaxed)
    }
}

/// Joins as observer `name` and records the session into a new MCAP file
/// at `path`.
#[cfg(feature = "record")]
pub async fn start_recorder(
    address: &SessionAddress,
    path: &str,
    name: &str,
    timeout: Duration,
) -> Result<crate::record::Recorder, crate::record::RecordError> {
    let participant = address
        .join(name, vec![Role::Observer], PriorityClass::Scripted, timeout)
        .await?;
    crate::record::Recorder::start(Arc::new(participant), path).await
}

/// Finishes a recording and detaches its observer.
#[cfg(feature = "record")]
pub async fn finish_recorder(
    recorder: crate::record::Recorder,
) -> Result<crate::record::RecordStats, crate::record::RecordError> {
    let participant = recorder.participant().clone();
    let stats = recorder.finish().await?;
    if let Ok(participant) = Arc::try_unwrap(participant) {
        participant.detach().await?;
    }
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHECK_NS: i64 = PRESENCE_CHECK.as_nanos() as i64;

    /// Whether the host is given up, and when, over a minute of checks of one last heard at
    /// `heard(now)`.
    fn given_up(silence: &mut Silence, from: i64, heard: impl Fn(i64) -> i64) -> Option<i64> {
        (0..240)
            .map(|i| from + i * CHECK_NS)
            .find(|now| silence.gone(*now, heard(*now)))
    }

    #[test]
    fn an_idle_host_is_never_given_up_and_a_silent_one_is_after_five_seconds() {
        let config = crate::HostConfig::new(
            crate::wire::TenantId::new("t").expect("tenant"),
            crate::wire::SessionId::named("s"),
        );
        let period = i64::try_from(config.republish.as_nanos()).expect("ns");
        assert!(config.republish * 4 < HOST_SILENT);
        let idle = |now: i64| now - now % period;
        assert_eq!(given_up(&mut Silence::default(), CHECK_NS, idle), None);

        let quiet_from = 10_000_000_000;
        let gone = given_up(&mut Silence::default(), CHECK_NS, |now| {
            idle(now.min(quiet_from))
        });
        let after = gone.expect("given up") - quiet_from;
        assert!(
            (5_000_000_000..5_500_000_000).contains(&after),
            "{after} ns"
        );
    }

    #[test]
    fn a_process_frozen_for_an_hour_looks_for_its_host_before_it_judges() {
        let hour = 3_600_000_000_000;
        let (froze, woke) = (10 * CHECK_NS, 10 * CHECK_NS + hour);
        let mut silence = Silence::default();
        assert!(!silence.gone(froze, froze));
        let back = |now: i64| {
            if now < woke + 2 * CHECK_NS {
                froze
            } else {
                now
            }
        };
        assert_eq!(given_up(&mut silence, woke, back), None);

        let mut silence = Silence::default();
        assert!(!silence.gone(froze, froze));
        let gone = given_up(&mut silence, woke, |_| froze).expect("given up");
        assert!((4_000_000_000..5_500_000_000).contains(&(gone - woke)));
        let joined_again = gone + CHECK_NS;
        let heard = |now: i64| now - now % 500_000_000;
        assert_eq!(given_up(&mut silence, joined_again, heard), None, "settled");
    }

    const WAIT: Duration = Duration::from_secs(20);
    const CART: &str = r#"{"wheel": {"kind": "joints", "count": 1, "fields": ["pos"], "hz": 50,
        "command": "velocity", "safe": "brake"}}"#;

    /// A session, and the robot `cart` in it.
    async fn cart() -> (crate::SessionHost, SessionAddress, Arc<Robot>) {
        let (transport, base) =
            crate::transport::open_local_listener("127.0.0.1".parse().expect("ip"))
                .await
                .expect("transport");
        let mut address = SessionAddress::new(base, "cart").expect("address");
        let mut config = crate::HostConfig::new(address.tenant.clone(), address.session);
        config.health_log = None;
        address.key = Some(crate::address::AddressKey::of(&config.identity));
        let host = crate::SessionHost::start(transport, config)
            .await
            .expect("host");
        let robot = connect_robot(&address, "cart", CART, WAIT)
            .await
            .expect("the first cart");
        (host, address, Arc::new(robot))
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_robot_that_joins_again_and_finds_another_under_its_name_is_told() {
        let (_host, address, mine) = cart().await;
        mine.participant().free_name(WAIT).await;
        let _taker = connect_robot(&address, "cart", CART, WAIT)
            .await
            .expect("the name was free");
        let slot: RobotSlot = Arc::new(std::sync::Mutex::new(Some(mine.clone())));
        let again = tokio::time::timeout(WAIT, rejoin(&slot, &address, "cart", CART)).await;
        assert!(!again.expect("it stops trying"));
        let publish = mine.publish("wheel", 0, &[&0.0_f32.to_le_bytes()]);
        for told in [publish.map(|_| ()), mine.due("wheel").map(|_| ())] {
            let err = told.expect_err("the program is told");
            assert!(
                matches!(&err, SessionError::TakenOver(n) if n == "cart"),
                "{err}"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_robot_refused_by_its_own_last_presence_waits_until_it_is_gone() {
        let (_host, address, ghost) = cart().await;
        let own = OwnSeats::default();
        own.lock().expect("own").extend(ghost.participant().seat());
        let join = || join_robot(&address, "cart", CART, WAIT, Some(own.clone()));
        let err = join().await.err().expect("refused").to_string();
        assert!(err.contains("already in this session"), "{err}");
        ghost.participant().free_name(WAIT).await;
        let robot = join().await.expect("the name is free");
        let seat = robot.participant().seat().expect("attached");
        assert_eq!(own.lock().expect("own").last(), Some(&seat));
    }

    #[test]
    fn names_are_the_bindings_spelling() {
        assert_eq!(status_name(CtlStatus::LeaseBusy), "LEASE_BUSY");
        assert_eq!(rejection_name(Rejection::TooOld), "too_old");
        assert_eq!(mode_name(EdgeMode::Driving), "driving");
        assert!(priority("pilot").is_err());
    }

    #[test]
    fn a_late_rate_tick_skips_the_missed_periods() {
        let rate = Rate::new(100.0).expect("rate");
        assert_eq!(rate.next(0), (0, 0));
        assert_eq!(rate.next(5_000_000), (10_000_000, 0));
        let (next, late) = rate.next(55_000_000);
        assert_eq!((next, late, rate.missed()), (50_000_000, 5_000_000, 3));
    }

    #[test]
    fn bind_options_become_run_options_and_an_unknown_conversion_is_refused() {
        let positional = ["q".to_string()];
        let allow = ["resize".to_string()];
        let options = |allow: &[String]| {
            BindOptions {
                name: "c",
                robot: Some("arm"),
                under: Some("left"),
                at: vec![("q".into(), "j/pos".into())],
                positional: &positional,
                allow,
                captures: vec![("side".into(), "left".into())],
            }
            .run_options()
        };
        let expected = RunOptions::named("c")
            .robot("arm")
            .and_then(|o| o.under("left"))
            .and_then(|o| o.at("q", "j/pos"))
            .map(|o| o.positional("q").allow(Allow::Resize))
            .and_then(|o| o.capture("side", "left"));
        assert_eq!(options(&allow), expected);
        assert_eq!(
            options(&["blur".to_string()]),
            Err("allow: unknown conversion \"blur\"".to_string())
        );
    }

    #[test]
    fn a_refusal_lists_each_problem_by_direction_and_entry() {
        let spec = ControllerSpec::parse(
            r#"{"hz": 10, "inputs": {"q": {"kind": "joints", "at": "nowhere"}},
                "actions": {"arm": {"kind": "joints", "at": "nowhere", "chunk": 1}}}"#,
        )
        .expect("spec");
        let parts = crate::spec::normalise(
            &crate::wire::ParticipantId::new("a").expect("id"),
            crate::wire::version::SPEC_VERSION,
            r#"{"arm": {"kind": "joints", "count": 2, "hz": 100, "command": "position", "safe": "stop"}}"#,
        )
        .expect("parts");
        let options = RunOptions::named("c").robot("a").expect("robot");
        let err = crate::spec::bind(&spec, &parts, &options).expect_err("refused");
        let entries: Vec<(&str, String)> = bind_problems(&err)
            .into_iter()
            .map(|(_, dir, entry)| (dir, entry))
            .collect();
        assert_eq!(entries, [("input", "q".into()), ("action", "arm".into())]);
        assert!(bind_problems(&BindError::Options("no".into())).is_empty());
    }
}

/// One participant's link in the host's health
/// ([`Participant::health`](crate::participant::Participant::health)),
/// as bindings show it: durations in ms, parts by name (`robot:path`).
#[derive(Clone, Debug, PartialEq)]
pub struct HealthLink {
    /// Whose link.
    pub participant: String,
    /// Heartbeats the host received from it.
    pub heartbeats: u64,
    /// The latest heartbeat round trip (`None`: none measured yet).
    pub rtt_ms: Option<f64>,
    /// Smoothed round-trip jitter.
    pub jitter_ms: f64,
    /// The largest gap between its heartbeats in the host's window.
    pub heartbeat_gap_max_ms: f64,
    /// Since its last heartbeat, when the host published.
    pub last_heartbeat_age_ms: f64,
    /// Its clock mapping, host minus participant, and the mapping's error
    /// bound (`None`: not mapped yet).
    pub offset_ms: Option<(f64, f64)>,
    /// Its self-reported health: `ok`, `degraded`, `unhealthy` or `unknown`.
    pub health: &'static str,
    /// Edges: the newest chunk seq accepted (0: none).
    pub last_chunk_accepted: u64,
    /// Edges: the newest chunk seq applied (0: none).
    pub last_chunk_applied: u64,
    /// Edges: the actions queued.
    pub queue_depth: u32,
    /// Edges: chunks refused since it attached, by reason (nonzero only).
    pub rejected_by: Vec<(String, u64)>,
    /// Edges: each part whose edge refuses chunks for a clock error.
    pub clock_refused: Vec<HealthClockRefusal>,
    /// Each stream it publishes: the part, samples published and samples
    /// its publication plan coalesced.
    pub published: Vec<(String, u64, u64)>,
    /// A bound controller's run counters, from its latest report.
    pub run: Option<HealthRun>,
    /// The newest seq it received per part it subscribes to.
    pub last_seq_seen: Vec<(String, u64)>,
}

/// A part whose edge refuses chunks for a clock error.
#[derive(Clone, Debug, PartialEq)]
pub struct HealthClockRefusal {
    /// The part, `robot:path`.
    pub part: String,
    /// Whose clock mapping is over the bound.
    pub participant: String,
    /// The mapping's error.
    pub error_ms: f64,
    /// The bound the edge holds it to.
    pub bound_ms: f64,
}

/// A controller's run counters as its latest report gave them.
#[derive(Clone, Debug, PartialEq)]
pub struct HealthRun {
    /// `predict` calls started.
    pub starts: u64,
    /// `predict` calls completed.
    pub completions: u64,
    /// Skipped starts by reason (`busy_skip`, `waiting_for`, `stale_input`,
    /// `window_gap`, `decode`, `no_lease`).
    pub skipped: Vec<(&'static str, u64)>,
    /// Chunks sent.
    pub chunks_sent: u64,
    /// The inference in flight's age (`None`: none).
    pub pending_ms: Option<f64>,
    /// Completion latency, median (`None`: none yet).
    pub latency_p50_ms: Option<f64>,
    /// Completion latency, 99th percentile (`None`: none yet).
    pub latency_p99_ms: Option<f64>,
    /// The completion rate is drifting (`rate_drift`).
    pub drifting: bool,
}

fn ms(ns: u64) -> f64 {
    ns as f64 * 1e-6
}

/// The links of `health`, by participant, with the parts `participant`'s
/// authority view names.
pub fn health_links(
    participant: &crate::participant::Participant,
    health: &crate::wire::HostHealth,
) -> Vec<HealthLink> {
    use crate::wire::Health;
    let name = |channel: crate::wire::ChannelId| {
        participant
            .authority_view()
            .with(|view| view.map_or_else(|| channel.to_string(), |v| v.part_name(channel)))
    };
    let nonzero = |ns: u64| (ns > 0).then(|| ms(ns));
    health
        .links
        .iter()
        .filter_map(|link| {
            let id = link.participant.as_ref()?;
            Some(HealthLink {
                participant: id.to_string(),
                heartbeats: link.heartbeats,
                rtt_ms: nonzero(link.rtt_ns),
                jitter_ms: ms(link.jitter_ns),
                heartbeat_gap_max_ms: ms(link.heartbeat_gap_max_ns),
                last_heartbeat_age_ms: ms(link.last_heartbeat_age_ns),
                offset_ms: link
                    .offset
                    .map(|(offset, error)| (offset as f64 * 1e-6, ms(error))),
                health: match link.health {
                    Health::Unknown => "unknown",
                    Health::Ok => "ok",
                    Health::Degraded => "degraded",
                    Health::Unhealthy => "unhealthy",
                },
                last_chunk_accepted: link.last_chunk_accepted,
                last_chunk_applied: link.last_chunk_applied,
                queue_depth: link.queue_depth,
                rejected_by: link
                    .rejected
                    .iter()
                    .filter(|(_, n)| *n > 0)
                    .map(|(reason, n)| (rejection_name(*reason), *n))
                    .collect(),
                clock_refused: link
                    .clock_refused
                    .iter()
                    .map(|r| HealthClockRefusal {
                        part: name(r.channel),
                        participant: r.participant.to_string(),
                        error_ms: ms(r.error_ns),
                        bound_ms: ms(r.bound_ns),
                    })
                    .collect(),
                published: link
                    .report
                    .iter()
                    .flat_map(|r| &r.streams)
                    .map(|s| (name(s.channel), s.published, s.coalesced))
                    .collect(),
                run: link
                    .report
                    .as_ref()
                    .and_then(|r| r.run)
                    .map(|run| HealthRun {
                        starts: run.starts,
                        completions: run.completions,
                        skipped: vec![
                            ("busy_skip", run.busy_skips),
                            ("waiting_for", run.waiting_for),
                            ("stale_input", run.stale_input),
                            ("window_gap", run.window_gap),
                            ("decode", run.decode),
                            ("no_lease", run.no_lease),
                        ],
                        chunks_sent: run.chunks_sent,
                        pending_ms: nonzero(run.pending_ns),
                        latency_p50_ms: nonzero(run.latency_p50_ns),
                        latency_p99_ms: nonzero(run.latency_p99_ns),
                        drifting: run.drifting,
                    }),
                last_seq_seen: link
                    .last_seq_seen
                    .iter()
                    .map(|(channel, seq)| (name(*channel), *seq))
                    .collect(),
            })
        })
        .collect()
}
