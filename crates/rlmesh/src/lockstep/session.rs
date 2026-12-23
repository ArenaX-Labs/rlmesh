//! A lockstep robot in a session: the host is involved only at attach,
//! declare, arm and one lease grant; every step after that is the
//! lockstep exchange alone.
//!
//! A robot or a driver names the robot by its participant address
//! (`[host/][session/]robot`); the first participant may host the session in
//! its own process. [`LockstepBinding::address`] is the robot's address with
//! the host's real port, what drivers in other processes connect to.
//!
//! The lockstep class is its own Zenoh session per participant, opened only
//! when lockstep is used. A driver and an env in one process skip it: the
//! driver calls the env's handler directly.

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};
use std::time::Duration;

use rlmesh_session::address::{Address, LEASE_GRACE, Placed, SessionAddress, place};
use rlmesh_session::lease::LeaseGroup;
use rlmesh_session::spec::{Kind, RunOptions};
use rlmesh_session::transport::{Endpoints, TransportTuning, zenoh_config};
use rlmesh_session::wire::version::CLOCK_LOCKSTEP;
use rlmesh_session::wire::{
    AuthoritySnapshot, ChannelId, ClockMode, CtlStatus, Epoch, Fingerprint, LeaseToken, Mode,
    PartSpec, ParticipantId, PriorityClass, RobotClock, Role, SessionKeys,
};
use rlmesh_session::{Participant, SessionError, Transport};
use tokio_util::sync::CancellationToken;
use tokio_util::task::AbortOnDropHandle;
use tracing::{info, warn};

use crate::lockstep::client::{Keep, LockstepClient};
use crate::lockstep::error::GymError;
use crate::lockstep::exchange::{
    DirectLink, Gate, Gated, Limited, LockstepHandler, LockstepLink, ZenohLink, serve_zenoh,
};
use crate::lockstep::map::{self, GymEnvInfo, GymMap};
use crate::lockstep::pair::{self, Paired};
use crate::lockstep::record::Tee;
use crate::lockstep::served::{GymEnv, Served};
use crate::lockstep::view::{self, GymView};

/// The notional rate of a Gym robot's parts: lockstep never paces, and
/// `tick_ns` defaults to 1 ms.
pub const GYM_HZ: f64 = 1000.0;

/// A lockstep robot's map with what lockstep lets it leave out filled in: a
/// part without `hz` runs once per step (at the notional [`GYM_HZ`]) unless
/// it is an event part (`text`, `reward`, `success`), which has no rate, and a
/// part without `kind` is a custom part of kind `local/{its last path segment}`,
/// declared by its `fields`.
pub fn lockstep_robot_map(robot_json: &str) -> Result<String, GymError> {
    use serde_json::value::RawValue;
    type Decl = indexmap::IndexMap<String, Box<RawValue>>;
    let bad = |e: serde_json::Error| GymError::Config(format!("robot map: {e}"));
    let parts: indexmap::IndexMap<String, Decl> = serde_json::from_str(robot_json).map_err(bad)?;
    let mut out = indexmap::IndexMap::with_capacity(parts.len());
    for (path, mut decl) in parts {
        if !decl.contains_key("kind") {
            let last = path.rsplit('/').next().unwrap_or(&path);
            let kind = serde_json::to_string(&format!("local/{last}")).map_err(bad)?;
            decl.insert("kind".into(), RawValue::from_string(kind).map_err(bad)?);
        }
        let event = decl
            .get("kind")
            .and_then(|kind| serde_json::from_str::<String>(kind.get()).ok())
            .and_then(|kind| Kind::parse(&kind).ok())
            .is_some_and(Kind::is_event);
        if !event && !decl.contains_key("hz") {
            decl.insert(
                "hz".into(),
                RawValue::from_string(GYM_HZ.to_string()).map_err(bad)?,
            );
        }
        out.insert(path, decl);
    }
    serde_json::to_string(&out).map_err(bad)
}

fn participant_address(text: &str) -> Result<Address, GymError> {
    Address::participant(text).map_err(|e| match e {
        SessionError::Config(why) => GymError::Config(why),
        other => GymError::Config(other.to_string()),
    })
}

/// A robot's participant address, its session placed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LockstepAddress {
    /// The session.
    pub session: SessionAddress,
    /// The robot.
    pub robot: ParticipantId,
}

impl LockstepAddress {
    async fn place(text: &str, driver: bool) -> Result<(Self, Placed), GymError> {
        let address = participant_address(text)?;
        let robot = ParticipantId::new(address.participant.clone().unwrap_or_default())
            .map_err(|e| GymError::Config(e.to_string()))?;
        let placed = if driver && address.key.is_some() {
            Placed::joined(address.joining()?)
        } else {
            place(&address, LEASE_GRACE).await?
        };
        Ok((
            Self {
                session: placed.address.clone(),
                robot,
            },
            placed,
        ))
    }

    fn key(&self) -> String {
        format!(
            "{}/{}/{}/{}",
            self.session.base, self.session.tenant, self.session.session, self.robot
        )
    }
}

impl LockstepAddress {
    /// The address with its session's key: the invite drivers connect by
    /// ([`SessionAddress::invite`]).
    pub fn invite(&self) -> String {
        self.session.participant_invite(self.robot.as_str())
    }
}

impl std::fmt::Display for LockstepAddress {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}", self.session, self.robot)
    }
}

fn local() -> &'static Mutex<HashMap<String, Weak<dyn LockstepHandler>>> {
    static LOCAL: OnceLock<Mutex<HashMap<String, Weak<dyn LockstepHandler>>>> = OnceLock::new();
    LOCAL.get_or_init(Mutex::default)
}

fn local_handler(key: &str) -> Option<Weak<dyn LockstepHandler>> {
    local()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(key)
        .filter(|handler| handler.strong_count() > 0)
        .cloned()
}

/// A fresh session for a run's local env. An env bound under it serves in this process with
/// no listener, and the run's driver calls it directly. With
/// [`IN_PROCESS_WIRE_VAR`](crate::lockstep::pair::IN_PROCESS_WIRE_VAR) set it listens on
/// loopback as a pair server, and with
/// [`ENV_OVER_SESSION_VAR`](crate::lockstep::pair::ENV_OVER_SESSION_VAR), or a recording
/// (`RLMESH_LOCKSTEP_RECORD`), it is a session on this process's shared host.
pub fn local_run_session() -> Result<String, GymError> {
    // Only the session path records (`RLMESH_LOCKSTEP_RECORD`), so a recorded run takes it.
    if crate::lockstep::pair::env_over_session() || crate::env::server::recording() {
        return session_run_host();
    }
    if crate::lockstep::pair::in_process_wire() {
        return Ok(format!("127.0.0.1:0/run-{}", uuid_suffix()));
    }
    Ok(crate::lockstep::pair::reserve_in_process())
}

/// A fresh session on this process's shared in-process session host. The host starts once, on
/// OS-assigned local ports, and lives for the process. Each run's session stops when its last
/// participant leaves, so many runs share one host.
fn session_run_host() -> Result<String, GymError> {
    static HOST: OnceLock<std::result::Result<SocketAddr, String>> = OnceLock::new();
    let base = HOST
        .get_or_init(|| {
            std::thread::spawn(|| {
                let runtime = tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(1)
                    .thread_name("rlmesh-local-host")
                    .enable_all()
                    .build()
                    .map_err(|e| e.to_string())?;
                let placed = runtime
                    .block_on(rlmesh_session::address::host_at(
                        SocketAddr::from(([127, 0, 0, 1], 0)),
                        rlmesh_session::address::DEFAULT_SESSION,
                        LEASE_GRACE,
                        false,
                    ))
                    .map_err(|e| e.to_string())?;
                let base = placed.address.base;
                std::mem::forget(placed);
                std::mem::forget(runtime);
                Ok(base)
            })
            .join()
            .unwrap_or_else(|_| Err("the in-process host panicked".into()))
        })
        .clone()
        .map_err(GymError::Config)?;
    Ok(format!("{base}/run-{}", uuid_suffix()))
}

async fn join(
    session: &SessionAddress,
    id: ParticipantId,
    roles: Vec<Role>,
    priority: PriorityClass,
    timeout: Duration,
) -> Result<Participant, GymError> {
    Ok(session.join(id.as_str(), roles, priority, timeout).await?)
}

fn listen_ip(base: SocketAddr) -> IpAddr {
    if base.ip().is_loopback() {
        base.ip()
    } else {
        IpAddr::from([0, 0, 0, 0])
    }
}

pub(crate) fn owns_links(transport: &Transport) -> bool {
    !(transport.is_shared() || transport.is_in_process())
}

/// Runs an evaluation server's `serve` until `shutdown` fires or, when `host` is the
/// joined session host's presence, until that host is lost: then it stops the serve and
/// fails with [`GymError::Unreachable`], so a supervisor can restart the server.
pub(crate) async fn serve_while_hosted<F>(
    host: Option<(tokio::sync::watch::Receiver<bool>, SocketAddr)>,
    shutdown: &CancellationToken,
    serve: impl FnOnce(CancellationToken) -> F,
) -> Result<(), GymError>
where
    F: std::future::Future<Output = Result<(), GymError>>,
{
    let stop = shutdown.child_token();
    let Some((mut present, at)) = host else {
        return serve(stop).await;
    };
    let serving = serve(stop.clone());
    tokio::pin!(serving);
    tokio::select! {
        served = &mut serving => return served,
        lost = async { present.wait_for(|present| !*present).await.is_ok() } => if !lost {
            return serving.await;
        },
    }
    stop.cancel();
    let served = serving.await;
    if shutdown.is_cancelled() {
        return served;
    }
    warn!(host = %at, "session host lost; stopping the server");
    Err(GymError::Unreachable(format!(
        "lost the session host at {at}; this server stopped because of it"
    )))
}

/// The lockstep class session of a participant of the session at
/// `address`: the transport's own when it opens no links of its own
/// (close it only when it does), else a link of its own to the host. Zenoh
/// closes a session whose last handle drops on the dropping thread, in a nested
/// `block_on`: hold it with [`Transport::from_session`] to have that happen on
/// a thread of its own.
pub async fn lockstep_session(
    transport: &Transport,
    address: &SessionAddress,
) -> Result<zenoh::Session, GymError> {
    if !owns_links(transport) {
        return Ok(transport.control().clone());
    }
    let base = address.base;
    let endpoints = Endpoints {
        listen: vec![format!("tcp/{}", SocketAddr::new(listen_ip(base), 0))],
        connect: vec![format!("tcp/{base}")],
    };
    let tuning = TransportTuning {
        client: transport.is_client(),
        link: transport.link().cloned(),
        ..TransportTuning::default()
    };
    let mut config = zenoh_config(&endpoints, &tuning)?;
    // Return once connected rather than waiting out the scouting delay; drivers probe the queryable before their first request.
    config
        .insert_json5("open/return_conditions/connect_scouted", "false")
        .map_err(|e| GymError::Config(e.to_string()))?;
    rlmesh_session::transport::open_session(config)
        .await
        .map_err(|e| GymError::Closed(e.to_string()))
}

pub(crate) async fn lockstep_transport(
    transport: &Transport,
    address: &SessionAddress,
) -> Result<Transport, GymError> {
    lockstep_session(transport, address)
        .await
        .map(Transport::from_session)
}

/// Env-side options.
#[derive(Clone, Debug, Default)]
pub struct ServeOptions {
    /// The workflow edition the env declares, already resolved (`None`: the oldest
    /// edition this build knows).
    pub workflow_edition: Option<String>,
    /// Values to publish in place of the declared edition's row.
    #[doc(hidden)]
    pub driver_defaults: Option<crate::editions::DriverDefaults>,
    /// Record the session to this MCAP file (the lockstep tee).
    pub record: Option<PathBuf>,
    /// Announce the robot once it answers (`None` for a run's own server). A server that
    /// announces and joined another process's session stops when that session's host is lost.
    pub announce: Option<crate::binding::Announce>,
    /// How long a stopping pair server waits for the env calls in flight to answer before it
    /// stops listening and fails with [`GymError::Timeout`] (`None`: 5 s).
    pub stop_timeout: Option<Duration>,
}

/// Checks that an env with `contract` maps to a robot before
/// anything is served, so a refusal (a Text action, a space with no part
/// layout) reaches the caller at once instead of surfacing later from the
/// serve task.
pub fn check(contract: rlmesh_spaces::EnvContract) -> Result<(), GymError> {
    let info = GymEnvInfo {
        contract,
        workflow_edition: String::new(),
        capabilities: Vec::new(),
        driver_defaults: None,
    };
    GymMap::new(info, GYM_HZ).map(|_| ())
}

pub(crate) fn env_info(
    env: &dyn Served,
    declared: Option<&str>,
    published: Option<&crate::editions::DriverDefaults>,
) -> GymEnvInfo {
    let workflow_edition = declared
        .map(str::trim)
        .filter(|edition| !edition.is_empty())
        .unwrap_or(crate::editions::Edition::undeclared().name())
        .to_string();
    let edition = crate::editions::Edition::parse(&workflow_edition)
        .unwrap_or_else(|_| crate::editions::Edition::undeclared());
    let contract = env.contract();
    let mode = contract.autoreset_mode;
    let mut defaults = published
        .cloned()
        .unwrap_or_else(|| crate::editions::DriverDefaults::of(edition));
    defaults.driver_resets = Some(defaults.driver_resets(mode));
    GymEnvInfo {
        driver_defaults: Some(defaults),
        contract,
        workflow_edition,
        capabilities: if env.subset_step() {
            vec![map::SUBSET_STEP.to_string()]
        } else {
            Vec::new()
        },
    }
}

/// A lockstep address bound for serving: the session joined or hosted,
/// and the robot attached to it under its name, which no other live
/// participant holds.
pub struct LockstepBinding {
    address: LockstepAddress,
    placed: Placed,
    participant: Participant,
}

impl std::fmt::Debug for LockstepBinding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LockstepBinding")
            .field("address", &self.address)
            .field("hosted", &self.placed.hosts())
            .finish()
    }
}

/// Binds a robot's participant address for serving: places its session by
/// the hosting rule and attaches the robot, so a name another participant
/// holds is refused here.
pub async fn bind(address: &str) -> Result<LockstepBinding, GymError> {
    let (address, mut placed) = LockstepAddress::place(address, false).await?;
    let attached = address
        .session
        .join_with(
            address.robot.as_str(),
            vec![Role::Embodiment],
            PriorityClass::Scripted,
            Duration::from_secs(10),
            |config| config.supports.push(CLOCK_LOCKSTEP.to_string()),
        )
        .await
        .map_err(GymError::from);
    match attached {
        Ok(participant) => Ok(LockstepBinding {
            address,
            placed,
            participant,
        }),
        Err(err) => {
            let _ = placed.close().await;
            Err(err)
        }
    }
}

impl LockstepBinding {
    /// The full address drivers connect to: an invite, key included
    /// ([`LockstepAddress::invite`]).
    pub fn address(&self) -> String {
        self.address.invite()
    }

    /// Leaves the session and stops its host, for a binding that never
    /// served (dropping it would leave a host it runs listening).
    pub async fn close(self) {
        let LockstepBinding {
            mut placed,
            participant,
            ..
        } = self;
        participant.close().await;
        let _ = placed.close().await;
    }

    /// Attaches as the robot, declares the env's robot map, arms
    /// and serves the env over the lockstep exchange until `shutdown`
    /// fires. With `options.announce` set in a session another process
    /// hosts, it also stops when that host is lost, with
    /// [`GymError::Unreachable`].
    pub async fn serve(
        self,
        env: Arc<dyn Served>,
        options: ServeOptions,
        shutdown: CancellationToken,
    ) -> Result<(), GymError> {
        let info = env_info(
            env.as_ref(),
            options.workflow_edition.as_deref(),
            options.driver_defaults.as_ref(),
        );
        let map = match GymMap::new(info, GYM_HZ) {
            Ok(map) => map,
            Err(err) => {
                self.close().await;
                return Err(err);
            }
        };
        let robot_json = map.robot_json.clone();
        let host = (options.announce.is_some() && !self.placed.hosts())
            .then(|| (self.participant.host_present(), self.address.session.base));
        serve_while_hosted(host, &shutdown, |stop| {
            let stopped = stop.clone();
            self.serve_map(&robot_json, options, stop, false, move |declared| {
                let mut map = map;
                map.bind_channels(&declared.parts)?;
                let lanes = map.info.contract.num_envs.max(1) as usize;
                let mut served = GymEnv::new(env, map).stopped_by(stopped);
                if let Some(tee) = declared.tee {
                    served = served.with_tee(Tee::new(tee, declared.parts, lanes, TICK_NS));
                }
                Ok(Arc::new(served) as Arc<dyn LockstepHandler>)
            })
        })
        .await
    }

    /// Attaches as the robot, declares `robot_json` (a v2 robot map),
    /// arms, and serves the handler `build` makes from the declared parts
    /// over the lockstep exchange until `shutdown` fires. Every step is checked
    /// against the robot's authority view first, and its commands go through
    /// the edge's validation and limits ([`Limited`]): the handler sees them
    /// clamped.
    pub async fn serve_robot(
        self,
        robot_json: &str,
        options: ServeOptions,
        shutdown: CancellationToken,
        build: impl FnOnce(Declared) -> Result<Arc<dyn LockstepHandler>, GymError>,
    ) -> Result<(), GymError> {
        self.serve_map(robot_json, options, shutdown, true, build)
            .await
    }

    async fn serve_map(
        self,
        robot_json: &str,
        options: ServeOptions,
        shutdown: CancellationToken,
        limited: bool,
        build: impl FnOnce(Declared) -> Result<Arc<dyn LockstepHandler>, GymError>,
    ) -> Result<(), GymError> {
        let LockstepBinding {
            address,
            mut placed,
            participant,
        } = self;
        let result = serve_robot(
            &address,
            participant,
            robot_json,
            options,
            shutdown,
            limited,
            build,
        )
        .await;
        let _ = placed.close().await;
        result
    }
}

async fn serve_robot(
    address: &LockstepAddress,
    participant: Participant,
    robot_json: &str,
    options: ServeOptions,
    shutdown: CancellationToken,
    limited: bool,
    build: impl FnOnce(Declared) -> Result<Arc<dyn LockstepHandler>, GymError>,
) -> Result<(), GymError> {
    let participant = Arc::new(participant);
    let snapshot = participant.declare_parts(robot_json).await?;
    let parts = own_parts(&snapshot, &address.robot);
    let commands: Vec<ChannelId> = parts
        .iter()
        .filter(|p| p.command.is_some())
        .map(|p| p.channel)
        .collect();
    let mut snapshot = match participant.arm().await {
        Ok(snapshot) => snapshot,
        Err(err) => {
            warn!(%err, "lockstep robot: arm refused; serving the current mode");
            participant.fetch_authority().await?
        }
    };
    if snapshot.held.iter().any(|h| h.robot == address.robot) {
        match participant.rearm(&address.robot).await {
            Ok(rearmed) => snapshot = rearmed,
            Err(err) => warn!(%err, "lockstep robot: re-arm refused; serving held"),
        }
    }
    let gate = Gate::closed();
    gate.observe(&snapshot, &address.robot, &commands);
    let watcher = {
        let (gate, participant, robot) = (gate.clone(), participant.clone(), address.robot.clone());
        let commands = commands.clone();
        AbortOnDropHandle::new(tokio::spawn(async move {
            let mut watch = participant.watch();
            let mut rearmed = None;
            while watch.changed().await.is_ok() {
                let snapshot = watch.borrow_and_update().clone();
                let Some(snapshot) = snapshot else { continue };
                gate.observe(&snapshot, &robot, &commands);
                // A run that went SAFE re-arms once so the next driver can attach; an e-stop stays latched.
                let held = snapshot
                    .leases
                    .iter()
                    .any(|l| commands.contains(&l.channel));
                if snapshot.mode == Mode::Safe
                    && !snapshot.estop_latched
                    && !held
                    && rearmed != Some(snapshot.epoch)
                {
                    rearmed = Some(snapshot.epoch);
                    if let Err(err) = participant.arm().await {
                        warn!(%err, "lockstep robot: re-arm after SAFE refused");
                    }
                }
            }
        }))
    };

    let mut recorder = None;
    let local_key = address.key();
    let started = async {
        let mut tee = None;
        if let Some(path) = &options.record {
            let observer = join(
                &address.session,
                ParticipantId::new(format!("{}.recorder", address.robot))
                    .map_err(|e| GymError::Config(e.to_string()))?,
                vec![Role::Observer],
                PriorityClass::Scripted,
                Duration::from_secs(10),
            )
            .await?;
            let started = rlmesh_session::record::Recorder::start(Arc::new(observer), path)
                .await
                .map_err(|e| GymError::Config(e.to_string()))?;
            tee = Some(started.tee());
            recorder = Some(started);
        }
        let checked = limited.then(|| parts.clone());
        let mut handler = build(Declared { parts, tee })?;
        if let Some(parts) = checked {
            handler = Limited::wrap(&parts, handler);
        }
        let handler: Arc<dyn LockstepHandler> = Gated::new(gate, handler);
        local()
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(local_key.clone(), Arc::downgrade(&handler));
        let lockstep = lockstep_transport(participant.transport(), &address.session).await?;
        Ok((handler, lockstep))
    }
    .await;
    let (handler, lockstep) = match started {
        Ok(started) => started,
        Err(err) => {
            local()
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .remove(&local_key);
            watcher.abort();
            let _ = watcher.await;
            if let Some(recorder) = recorder {
                let _ = recorder.finish().await;
            }
            if let Ok(participant) = Arc::try_unwrap(participant) {
                participant.close().await;
            }
            return Err(err);
        }
    };
    let key = participant.keys().lockstep(&address.robot);
    info!(robot = %address.robot, %key, "lockstep robot serving");
    let invite = address.invite();
    let ready = options
        .announce
        .map(|announce| move || announce.ready("env", address.robot.as_str(), &invite));
    let served = serve_zenoh(
        lockstep.control().clone(),
        key,
        handler.clone(),
        shutdown,
        participant.sealer(),
        ready,
    )
    .await;

    local()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .remove(&local_key);
    // Drop the participant clone first so the robot leaves before its binding stops a host it runs.
    watcher.abort();
    let _ = watcher.await;
    if owns_links(participant.transport()) {
        let _ = lockstep.close().await;
    }
    handler.flush().await;
    if let Some(recorder) = recorder
        && let Err(err) = recorder.finish().await
    {
        warn!(%err, "lockstep recording did not finish");
    }
    if let Ok(participant) = Arc::try_unwrap(participant) {
        participant.close().await;
    }
    served
}

/// What a robot's handler is built from: its parts as the host declared
/// them (channel ids assigned) and, when recording, the recorder's tee.
pub struct Declared {
    /// The robot's parts.
    pub parts: Vec<PartSpec>,
    /// The in-process recorder, when recording.
    pub tee: Option<rlmesh_session::record::SampleTee>,
}

/// The notional lockstep tick (1 ms unless the env declares one).
pub const TICK_NS: u64 = 1_000_000;

fn own_parts(snapshot: &AuthoritySnapshot, robot: &ParticipantId) -> Vec<PartSpec> {
    snapshot
        .parts
        .iter()
        .filter(|p| &p.owner == robot)
        .cloned()
        .collect()
}

struct Held {
    participant: Participant,
    lockstep: Option<Transport>,
    placed: Placed,
}

#[async_trait::async_trait]
impl Keep for Held {
    async fn release(self: Box<Self>) {
        let Held {
            participant,
            lockstep,
            mut placed,
        } = *self;
        // On the library's runtime, so a release that is itself cancelled still completes.
        let released = crate::drive::runtime().spawn(async move {
            if let Err(err) = participant.detach().await {
                tracing::debug!(%err, "lockstep driver: detach");
            }
            if let Some(lockstep) = lockstep {
                let _ = lockstep.close().await;
            }
            let _ = placed.close().await;
        });
        if let Err(err) = released.await {
            tracing::debug!(%err, "lockstep driver: release");
        }
    }
}

/// Driver-side options.
#[derive(Clone, Debug)]
pub struct ConnectOptions {
    /// The driver's id (default: a fresh `driver-*` id, so independent drivers never disturb
    /// each other). A pair env's connection under the same id is superseded by this one's: give
    /// a restarted driver the id it had to take its env over from a hung predecessor.
    pub id: Option<String>,
    /// How long the whole connect may take: reaching the server or host, the env describing
    /// itself or the robot declaring its parts, and taking the lease.
    pub timeout: Duration,
    /// Reach an env served in this process without a link: a pair server over its own Zenoh
    /// session, a robot by a direct call. `false` opens a link even then. A run's env in this
    /// process is always a direct call.
    pub direct: bool,
    /// The least protection a pair env server must offer; one offering less is refused, naming
    /// both levels (`None`: as `RLMESH_PAIR_MIN_PROTECTION` names, else integrity).
    pub min_protection: Option<crate::Protection>,
    /// The crypto suites a pair env server's handshake may run (`None`: as
    /// `RLMESH_PAIR_SUITES` names, else classical only); a server sharing none is refused,
    /// naming both lists.
    pub suites: Option<crate::PairSuites>,
    /// Connect even though every allowed suite has a post-quantum key exchange and integrity-only
    /// payloads are accepted, which such a key exchange does not protect.
    pub post_quantum_integrity: bool,
}

impl Default for ConnectOptions {
    fn default() -> Self {
        Self {
            id: None,
            timeout: Duration::from_secs(10),
            direct: true,
            min_protection: None,
            suites: None,
            post_quantum_integrity: false,
        }
    }
}

struct Attached {
    participant: Participant,
    address: LockstepAddress,
    parts: Vec<PartSpec>,
    placed: Placed,
    deadline: tokio::time::Instant,
}

fn left(deadline: tokio::time::Instant) -> Duration {
    deadline.saturating_duration_since(tokio::time::Instant::now())
}

async fn attach_driver(
    address: &str,
    options: &ConnectOptions,
    deadline: tokio::time::Instant,
    ready: impl FnMut(&AuthoritySnapshot) -> bool,
) -> Result<Attached, GymError> {
    let (address, placed) = LockstepAddress::place(address, true).await?;
    let id = match &options.id {
        Some(id) => id.clone(),
        None => format!("driver-{}", uuid_suffix()),
    };
    let participant = join(
        &address.session,
        ParticipantId::new(id).map_err(|e| GymError::Config(e.to_string()))?,
        vec![Role::Controller],
        PriorityClass::Model,
        left(deadline),
    )
    .await
    .map_err(|err| match err {
        GymError::Session(SessionError::Timeout(_, waiting)) => {
            SessionError::Timeout(options.timeout, waiting).into()
        }
        other => other,
    })?;
    let snapshot = match participant
        .wait_for("the lockstep robot's parts", left(deadline), ready)
        .await
    {
        Ok(snapshot) => snapshot,
        Err(SessionError::Timeout(..)) => {
            let mut there: Vec<String> = participant
                .authority()
                .map(|s| s.parts.iter().map(|p| p.owner.to_string()).collect())
                .unwrap_or_default();
            there.sort();
            there.dedup();
            let there = match there.is_empty() {
                true => "none yet".to_string(),
                false => there.join(", "),
            };
            participant.close().await;
            return Err(SessionError::Timeout(
                options.timeout,
                format!(
                    "{:?} to declare its parts in session {} (serving there: {there})",
                    address.robot.as_str(),
                    address.session
                ),
            )
            .into());
        }
        Err(err) => return Err(err.into()),
    };
    let parts = own_parts(&snapshot, &address.robot);
    Ok(Attached {
        participant,
        address,
        parts,
        placed,
        deadline,
    })
}

const LEASE_BUSY_GRACE: Duration = Duration::from_secs(1);

const LOCKSTEP_LEASE_TTL: Duration = Duration::from_secs(10);

impl Attached {
    async fn lease(
        self,
        table: String,
        fingerprint: Option<Fingerprint>,
        channels: Vec<ChannelId>,
        direct: bool,
        timeout: Duration,
    ) -> Result<(Arc<dyn LockstepLink>, Epoch, LeaseToken, Held), GymError> {
        let fingerprint = fingerprint.unwrap_or_else(|| {
            let hash = blake3::hash(table.as_bytes());
            let mut bytes = [0_u8; 8];
            bytes.copy_from_slice(&hash.as_bytes()[..8]);
            Fingerprint(bytes)
        });
        let participant = self.participant;
        let mut group = LeaseGroup::new(participant.id(), &channels, 0);
        // The robot may be re-arming after a stalled run: wait for an armed session and retry a verb that raced the new epoch.
        let deadline = self.deadline;
        let busy_until = tokio::time::Instant::now() + LEASE_BUSY_GRACE.min(left(deadline));
        let leases = loop {
            participant
                .wait_for("an armed lockstep session", left(deadline), |s| {
                    matches!(s.mode, Mode::Armed | Mode::Active)
                })
                .await
                .map_err(|err| match err {
                    SessionError::Timeout(_, waiting) => SessionError::Timeout(timeout, waiting),
                    other => other,
                })?;
            let granted = async {
                participant
                    .declare_binding(fingerprint, &table, channels.clone(), 0.0)
                    .await?;
                let request = group.request(
                    participant.binding_fingerprint(),
                    u64::try_from(LOCKSTEP_LEASE_TTL.as_nanos()).ok(),
                    participant.clock().now_ns(),
                );
                let reply = participant.command(request).await?;
                group.on_reply(
                    &reply,
                    participant.clock_estimate().as_ref(),
                    participant.clock().now_ns(),
                );
                reply.result?;
                Ok::<_, SessionError>(reply.leases)
            }
            .await;
            match granted {
                Ok(leases) => break leases,
                Err(SessionError::Rejected(err))
                    if matches!(
                        err.status,
                        CtlStatus::StaleEpoch | CtlStatus::InvalidTransition
                    ) && tokio::time::Instant::now() < deadline =>
                {
                    participant.fetch_authority().await?;
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
                Err(SessionError::Rejected(err))
                    if matches!(err.status, CtlStatus::LeaseBusy | CtlStatus::NotReady)
                        && tokio::time::Instant::now() < busy_until =>
                {
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
                Err(err) => return Err(err.into()),
            }
        };
        let token = leases.first().map(|l| l.token).unwrap_or_default();
        let epoch = participant.authority().map(|s| s.epoch).unwrap_or_default();
        let local_key = self.address.key();
        let local = direct.then(|| local_handler(&local_key)).flatten();
        let (link, lockstep): (Arc<dyn LockstepLink>, _) = match local {
            Some(handler) => (Arc::new(DirectLink::new(handler)), None),
            None => {
                let session =
                    lockstep_transport(participant.transport(), &self.address.session).await?;
                let keys: &SessionKeys = participant.keys();
                let link = ZenohLink::new(
                    session.control().clone(),
                    keys.lockstep(&self.address.robot),
                    participant.sealer(),
                    self.address.robot.clone(),
                    token,
                );
                link.wait_ready(left(deadline))
                    .await
                    .map_err(|err| match err {
                        GymError::Timeout(_) => GymError::Timeout(timeout),
                        other => other,
                    })?;
                let owned = owns_links(participant.transport()).then_some(session);
                (Arc::new(link), owned)
            }
        };
        Ok((
            link,
            epoch,
            token,
            Held {
                participant,
                lockstep,
                placed: self.placed,
            },
        ))
    }
}

/// What a driver drives: a Gym env's `LockstepClient`, or a v2-native
/// robot's [`GymView`].
pub enum Driven {
    /// A Gym env (its robot declares `gym_env`).
    Gym(LockstepClient),
    /// Any other robot, keyed by part path.
    View(GymView),
}

/// An env or robot a driver reached: a pair server or an in-process env (no session), or a
/// robot session it attached to.
enum Reached {
    Pair(Box<Paired>),
    Session(Box<Attached>),
}

impl Reached {
    fn parts(&self) -> &[PartSpec] {
        match self {
            Self::Pair(paired) => &paired.description.parts,
            Self::Session(attached) => &attached.parts,
        }
    }

    async fn close(self) {
        match self {
            Self::Pair(paired) => {
                if let Some(keep) = paired.keep {
                    keep.release().await;
                }
            }
            Self::Session(attached) => {
                let Attached {
                    participant,
                    mut placed,
                    ..
                } = *attached;
                participant.close().await;
                let _ = placed.close().await;
            }
        }
    }
}

/// Reaches the robot at `address`: the pair first (an in-process env, or a pair server's
/// handshake), and the robot session when a session host answers there instead.
async fn attach_robot(
    address: &str,
    options: &ConnectOptions,
) -> Result<(Reached, ParticipantId), GymError> {
    let robot = ParticipantId::new(
        participant_address(address)?
            .participant
            .unwrap_or_default(),
    )
    .map_err(|e| GymError::Config(e.to_string()))?;
    let deadline = tokio::time::Instant::now() + options.timeout;
    let policy = if pair::served_here(address) {
        Ok(())
    } else {
        pair::pair_policy(Some(options))
    };
    if let Err(refused) = policy {
        // Only a robot session's host answering is reason to go on: a pair server is never
        // dialled under settings that refuse it, and the robot session ignores them.
        return match attach_driver(address, options, deadline, |s| {
            s.parts.iter().any(|p| p.owner == robot)
        })
        .await
        {
            Ok(attached) => Ok((Reached::Session(Box::new(attached)), robot)),
            Err(_) => Err(refused),
        };
    }
    if let Some(paired) = pair::reach(
        address,
        options.id.as_deref(),
        options.timeout,
        options.direct,
        Some(options),
    )
    .await?
    {
        return Ok((Reached::Pair(Box::new(paired)), robot));
    }
    let attached = attach_driver(address, options, deadline, |s| {
        s.parts.iter().any(|p| p.owner == robot)
    })
    .await?;
    Ok((Reached::Session(Box::new(attached)), robot))
}

fn is_gym_env(parts: &[PartSpec]) -> bool {
    parts.iter().any(|p| {
        p.attrs
            .contains_key(rlmesh_session::spec::normalise::attrs::GYM_ENV)
    })
}

/// Connects a driver to the robot at the participant address `address`: a
/// Gym env, rebuilt from its declaration, as a `LockstepClient`, and any other
/// robot as a [`GymView`] keyed by part path.
pub async fn connect_driver(address: &str, options: ConnectOptions) -> Result<Driven, GymError> {
    let address = address.to_string();
    off_caller(async move {
        let (reached, robot) = attach_robot(&address, &options).await?;
        if is_gym_env(reached.parts()) {
            return gym_client(reached, robot, options).await.map(Driven::Gym);
        }
        view_of(reached, &address, robot, None, options)
            .await
            .map(Driven::View)
    })
    .await?
}

/// What a model run drives ([`connect_model`]).
pub enum ModelTarget {
    /// A Gym env.
    Gym(LockstepClient),
    /// A lockstep robot's view, every part by path.
    Robot {
        /// The view.
        view: Box<GymView>,
        /// The robot.
        robot: ParticipantId,
    },
}

/// Connects a model run's driver to the participant at `address`: a Gym
/// env, or any other robot that keeps lockstep time.
///
/// # Errors
/// As [`connect_driver`], and a robot on the wall clock is refused: a
/// controller drives that one.
pub async fn connect_model(
    address: &str,
    options: ConnectOptions,
) -> Result<ModelTarget, GymError> {
    let address = address.to_string();
    off_caller(async move {
        let (reached, robot) = attach_robot(&address, &options).await?;
        if is_gym_env(reached.parts()) {
            return gym_client(reached, robot, options)
                .await
                .map(ModelTarget::Gym);
        }
        let wall = match &reached {
            Reached::Pair(paired) => !paired.description.clocks.contains(&ClockMode::Stepped),
            Reached::Session(attached) => {
                attached.participant.authority().is_some_and(|snapshot| {
                    snapshot
                        .roster
                        .iter()
                        .any(|p| p.id == robot && p.clock() == RobotClock::Wall)
                })
            }
        };
        if wall {
            reached.close().await;
            return Err(GymError::Config(format!(
                "robot {robot} keeps wall-clock time: a model runs a robot that keeps lockstep \
                 time (rlmesh.realtime.Robot(..., clock=rlmesh.realtime.Clock.LOCKSTEP)), and \
                 rlmesh.realtime.Controller drives a wall-clock one"
            )));
        }
        let view = view_of(reached, &address, robot.clone(), None, options).await?;
        Ok(ModelTarget::Robot {
            view: Box::new(view),
            robot,
        })
    })
    .await?
}

/// Connects a driver to the lockstep Gym env at `address`: over the pair channel, or in this
/// process by a direct call when a run serves it here, rebuilding the env's map from its
/// description. An env served over the robot session is attached to, and its commandable parts
/// leased, as a robot's are. `options.direct` lets a driver in the env's process skip the link.
pub async fn connect(address: &str, options: ConnectOptions) -> Result<LockstepClient, GymError> {
    let address = address.to_string();
    off_caller(async move {
        let (reached, robot) = attach_robot(&address, &options).await?;
        gym_client(reached, robot, options).await
    })
    .await?
}

/// Runs `work` on the library's runtime; dropping the returned future stops it.
pub(crate) async fn off_caller<T: Send + 'static>(
    work: impl Future<Output = T> + Send + 'static,
) -> Result<T, GymError> {
    struct Abort(tokio::task::AbortHandle);
    impl Drop for Abort {
        fn drop(&mut self) {
            self.0.abort();
        }
    }
    let task = crate::drive::runtime().spawn(work);
    let _abort = Abort(task.abort_handle());
    match task.await {
        Ok(result) => Ok(result),
        Err(err) if err.is_panic() => std::panic::resume_unwind(err.into_panic()),
        Err(err) => Err(GymError::Closed(err.to_string())),
    }
}

/// Refuses a pair env whose described chunk is not the one its contract declares (absent or 0
/// reads as 1 on both sides).
fn chunk_agrees(
    contract: &rlmesh_spaces::EnvContract,
    described: Option<u32>,
    robot: &ParticipantId,
) -> Result<(), GymError> {
    let Some(described) = described else {
        return Ok(());
    };
    let declared = crate::clock::declared_env_chunk(contract).map_err(GymError::Config)?;
    if declared == described {
        return Ok(());
    }
    Err(GymError::Config(format!(
        "env {robot:?} describes a chunk of {described} ticks and its contract declares {declared} \
         (rlmesh.env.v1.chunk): serve it with one build of this release"
    )))
}

/// Refuses a pair env whose described lane count is not its contract's.
fn lanes_agree(
    contract: &rlmesh_spaces::EnvContract,
    described: Option<u32>,
    robot: &ParticipantId,
) -> Result<(), GymError> {
    match described {
        Some(lanes) if lanes != contract.num_envs.max(1) => Err(GymError::Config(format!(
            "env {robot:?} describes {lanes} lanes and its contract declares {}: serve it with \
             one build of this release",
            contract.num_envs.max(1)
        ))),
        _ => Ok(()),
    }
}

/// Warns of what a later release's tags hold that this driver skipped.
fn warn_of_skipped_tags(
    contract: &rlmesh_spaces::EnvContract,
    robot: &ParticipantId,
) -> Result<(), GymError> {
    let skipped = crate::lockstep::map::contract_tags(contract)?.map_or(Vec::new(), |(_, s)| s);
    if skipped.is_empty() {
        return Ok(());
    }
    let message = format!(
        "the tags of env {:?} at {robot} hold what this rlmesh ({}) does not know and skipped: {}. \
         A newer rlmesh may read it",
        contract.id,
        env!("CARGO_PKG_VERSION"),
        skipped.join(", ")
    );
    crate::warnings::warn(crate::WarningCategory::UserWarning, message)
        .map_err(|err| GymError::Config(err.to_string()))
}

async fn gym_client(
    reached: Reached,
    robot: ParticipantId,
    options: ConnectOptions,
) -> Result<LockstepClient, GymError> {
    let (described_hz, described_chunk, described_lanes) = match &reached {
        Reached::Pair(paired) => (
            paired.description.tick_hz,
            Some(paired.description.chunk_ticks.max(1)),
            Some(paired.description.lanes),
        ),
        Reached::Session(_) => (0.0, None, None),
    };
    let info = reached
        .parts()
        .iter()
        .find_map(|p| p.attrs.get(rlmesh_session::spec::normalise::attrs::GYM_ENV))
        .ok_or_else(|| GymError::Map(format!("robot {robot} is not a Gym env")))
        .and_then(|text| GymEnvInfo::from_attr(text))
        .and_then(|mut info| {
            crate::clock::adopt_tick_hz(&mut info.contract, described_hz);
            chunk_agrees(&info.contract, described_chunk, &robot)?;
            lanes_agree(&info.contract, described_lanes, &robot)?;
            warn_of_skipped_tags(&info.contract, &robot)?;
            Ok(info)
        });
    let map = info.and_then(|info| {
        let mut map = GymMap::new(info, GYM_HZ)?;
        map.bind_channels(reached.parts())?;
        Ok(map)
    });
    let map = match map {
        Ok(map) => map,
        Err(err) => {
            reached.close().await;
            return Err(err);
        }
    };
    let attached = match reached {
        Reached::Pair(paired) => {
            return Ok(LockstepClient::with_keep(
                paired.link,
                map,
                Epoch(0),
                LeaseToken(0),
                paired.keep,
            ));
        }
        Reached::Session(attached) => *attached,
    };
    let channels: Vec<ChannelId> = map.action.parts.iter().map(|p| p.spec.channel).collect();
    let table = format!("{{\"lockstep\":{:?}}}", robot.to_string());
    let (link, epoch, token, held) = attached
        .lease(table, None, channels, options.direct, options.timeout)
        .await?;
    Ok(LockstepClient::with_keep(
        link,
        map,
        epoch,
        token,
        Some(Box::new(held)),
    ))
}

/// Connects a Gym view to the lockstep robot at `address`, through `spec` (a v2 controller
/// spec and its run's name). With `None` the view covers every part by path. A Gym env takes a
/// view only through a controller.
pub async fn connect_view(
    address: &str,
    spec: Option<(&rlmesh_session::spec::ControllerSpec, &str)>,
    options: ConnectOptions,
) -> Result<GymView, GymError> {
    let (reached, robot) = attach_robot(address, &options).await?;
    let spec = spec.map(|(spec, name)| (spec, view::run_options(name, &robot)));
    view_of(reached, address, robot, spec, options).await
}

/// A lockstep robot's view through a controller, and how a run of it resets
/// the robot as a run of its env would ([`connect_controller_view`]).
pub struct ControllerView {
    /// The view.
    pub view: GymView,
    /// The key its episodes' seeds derive from: a Gym env's contract id,
    /// else the robot's name, as a run of the env takes it.
    pub seed_key: String,
    /// The reset option an episode's ordinal travels under, when the
    /// robot is a Gym env that declared it (`trial_index`, under the key its
    /// driver defaults name). `None` sends none.
    pub trial_option: Option<String>,
}

/// [`connect_view`] through `spec` bound with `run` (its robot set to the
/// one at `address`), with what its resets take ([`ControllerView`]).
pub async fn connect_controller_view(
    address: &str,
    spec: &rlmesh_session::spec::ControllerSpec,
    run: RunOptions,
    options: ConnectOptions,
) -> Result<ControllerView, GymError> {
    let (reached, robot) = attach_robot(address, &options).await?;
    let (seed_key, trial_option) = match gym_env_info(reached.parts()) {
        Some(Ok(info)) => {
            let trial_option = trial_option(&info);
            (info.contract.id, trial_option)
        }
        Some(Err(err)) => {
            reached.close().await;
            return Err(err);
        }
        None => (robot.to_string(), None),
    };
    let run = RunOptions {
        robot: Some(robot.clone()),
        lockstep: true,
        ..run
    };
    let view = view_of(reached, address, robot, Some((spec, run)), options).await?;
    Ok(ControllerView {
        view,
        seed_key,
        trial_option,
    })
}

fn trial_option(info: &GymEnvInfo) -> Option<String> {
    let key = info.driver_defaults().trial_index_option_key;
    crate::run::runtime::declares_reset_option(&info.contract, &key).then_some(key)
}

fn gym_env_info(parts: &[PartSpec]) -> Option<Result<GymEnvInfo, GymError>> {
    parts
        .iter()
        .find_map(|p| p.attrs.get(rlmesh_session::spec::normalise::attrs::GYM_ENV))
        .map(|text| GymEnvInfo::from_attr(text))
}

async fn view_of(
    reached: Reached,
    address: &str,
    robot: ParticipantId,
    spec: Option<(&rlmesh_session::spec::ControllerSpec, RunOptions)>,
    options: ConnectOptions,
) -> Result<GymView, GymError> {
    let parts = reached.parts().to_vec();
    let bound = match &spec {
        None if is_gym_env(&parts) => Err(GymError::Config(format!(
            "robot {robot} serves a Gym env: drive it with RemoteEnv(\"{}\"), which keeps its \
             original spaces, or give the view a controller",
            rlmesh_session::address::redact(address)
        ))),
        Some((spec, run)) => rlmesh_session::spec::bind(spec, &parts, run)
            .map_err(|e| GymError::Map(e.to_string()))
            .and_then(|binding| {
                crate::lockstep::view::one_action_rate(&binding)?;
                Ok((
                    binding.table_text(),
                    Some(binding.fingerprint),
                    binding.channels(),
                ))
            }),
        None => Ok((
            format!("{{\"lockstep_view\":{:?}}}", robot.to_string()),
            None,
            parts
                .iter()
                .filter(|p| p.command.is_some())
                .map(|p| p.channel)
                .collect(),
        )),
    };
    let (table, fingerprint, channels) = match bound {
        Ok(bound) => bound,
        Err(err) => {
            reached.close().await;
            return Err(err);
        }
    };
    let attached = match reached {
        Reached::Pair(paired) => {
            return GymView::new(
                paired.link,
                &parts,
                spec,
                Epoch(0),
                LeaseToken(0),
                paired.keep,
            );
        }
        Reached::Session(attached) => *attached,
    };
    let (link, epoch, token, held) = attached
        .lease(
            table,
            fingerprint,
            channels,
            options.direct,
            options.timeout,
        )
        .await?;
    GymView::new(link, &parts, spec, epoch, token, Some(Box::new(held)))
}

pub(crate) fn uuid_suffix() -> String {
    let id = rlmesh_session::wire::SessionId::new().to_string();
    id.chars()
        .filter(char::is_ascii_alphanumeric)
        .rev()
        .take(12)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lockstep::exchange::Request;

    #[test]
    fn a_described_chunk_that_disagrees_with_the_contract_is_refused_naming_both() {
        let robot = ParticipantId::new("env").unwrap();
        let declaring = |chunk: Option<i64>| rlmesh_spaces::EnvContract {
            metadata: chunk.map(|chunk| {
                [(
                    crate::ENV_CHUNK_KEY.to_string(),
                    rlmesh_spaces::meta::MetaValue::Int(chunk),
                )]
                .into_iter()
                .collect()
            }),
            ..Default::default()
        };
        assert!(chunk_agrees(&declaring(None), Some(1), &robot).is_ok());
        assert!(chunk_agrees(&declaring(Some(16)), Some(16), &robot).is_ok());
        assert!(chunk_agrees(&declaring(Some(16)), None, &robot).is_ok());
        let why = chunk_agrees(&declaring(None), Some(16), &robot)
            .unwrap_err()
            .to_string();
        assert!(why.contains("16") && why.contains("declares 1"), "{why}");
        let why = chunk_agrees(&declaring(Some(8)), Some(16), &robot)
            .unwrap_err()
            .to_string();
        assert!(
            why.contains("16 ticks") && why.contains("declares 8"),
            "{why}"
        );
    }
    use crate::lockstep::testing::{LinkedHost, timer_survives};
    use rlmesh_session::wire::LockstepReply;

    const ROBOT: &str = r#"{
        "arm": {"kind": "joints", "count": 6, "fields": ["pos"], "hz": 1000,
                "command": "position", "safe": "stop", "max_action_age_ms": 1000}
    }"#;

    struct Idle;

    #[async_trait::async_trait]
    impl LockstepHandler for Idle {
        async fn handle(&self, _: Request) -> Result<LockstepReply, GymError> {
            Err(GymError::Closed("idle".into()))
        }
    }

    #[tokio::test]
    async fn dropping_work_run_off_the_caller_stops_it() {
        struct Dropped(Option<tokio::sync::oneshot::Sender<()>>);
        impl Drop for Dropped {
            fn drop(&mut self) {
                if let Some(dropped) = self.0.take() {
                    let _ = dropped.send(());
                }
            }
        }
        let (started, running) = tokio::sync::oneshot::channel();
        let (dropped, stopped) = tokio::sync::oneshot::channel();
        let mut work = Box::pin(off_caller(async move {
            let _held = Dropped(Some(dropped));
            let _ = started.send(());
            std::future::pending::<()>().await
        }));
        tokio::select! {
            _ = work.as_mut() => unreachable!("the work never ends"),
            started = running => started.unwrap(),
        }
        drop(work);
        tokio::time::timeout(Duration::from_secs(10), stopped)
            .await
            .expect("the work stops once its caller lets go")
            .unwrap();
    }

    #[test]
    fn dropping_a_serving_robot_takes_no_wakeup_of_another_future() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let (host, serving) = runtime.block_on(async {
            let host = LinkedHost::start().await;
            let participant = host
                .attach("robot", Role::Embodiment, PriorityClass::Scripted)
                .await;
            assert!(owns_links(participant.transport()));
            let robot = ParticipantId::new("robot").unwrap();
            let key = host.keys().lockstep(&robot);
            let binding = LockstepBinding {
                address: LockstepAddress {
                    session: host.address.clone(),
                    robot,
                },
                placed: Placed::joined(host.address.clone()),
                participant,
            };
            let mut serving = Box::pin(binding.serve_robot(
                ROBOT,
                ServeOptions::default(),
                CancellationToken::new(),
                |_| Ok(Arc::new(Idle) as Arc<dyn LockstepHandler>),
            ));
            tokio::select! {
                ended = &mut serving => panic!("the robot stopped serving: {ended:?}"),
                () = host.answered(&key) => {}
            }
            (host, serving)
        });
        let dropped = timer_survives(async move { drop(serving) });
        assert!(
            dropped,
            "a cancelled robot's lockstep session took a pending wakeup"
        );
        drop(host);
    }

    #[test]
    fn a_lockstep_map_gives_no_rate_to_an_event_part() {
        let map = lockstep_robot_map(
            r#"{"q": {"kind": "joints", "count": 2, "fields": ["pos"]},
                "reward": {"kind": "reward"}, "task": {"kind": "text"},
                "done": {"kind": "success"}}"#,
        )
        .unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&map).unwrap();
        assert_eq!(parsed["q"]["hz"], GYM_HZ);
        for event in ["reward", "task", "done"] {
            assert!(parsed[event].get("hz").is_none(), "{event}: {map}");
        }
        let robot = ParticipantId::new("robot").unwrap();
        let parts = rlmesh_session::spec::normalise(
            &robot,
            rlmesh_session::wire::version::SPEC_VERSION,
            &map,
        )
        .unwrap();
        assert_eq!(parts.len(), 4);
    }
}
