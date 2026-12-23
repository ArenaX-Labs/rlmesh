//! Connecting a driver to a served env, and the parts of that a robot's run shares: placing a
//! participant address (`[host/][session/]robot`) and joining its session.

use std::time::Duration;

use rlmesh_session::address::{Address, LEASE_GRACE, Placed, SessionAddress, place};
use rlmesh_session::wire::{PartSpec, ParticipantId, PriorityClass, Role};
use rlmesh_session::{Participant, SessionError};

use crate::lockstep::client::LockstepClient;
use crate::lockstep::error::GymError;
use crate::lockstep::map::{self, GymEnvInfo, GymMap};
use crate::lockstep::pair::{self, Paired};
use crate::lockstep::served::Served;

/// The notional rate of a Gym robot's parts: lockstep never paces, and
/// `tick_ns` defaults to 1 ms.
pub const GYM_HZ: f64 = 1000.0;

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
    pub(crate) async fn place(text: &str) -> Result<(Self, Placed), GymError> {
        let address = participant_address(text)?;
        let robot = ParticipantId::new(address.participant.clone().unwrap_or_default())
            .map_err(|e| GymError::Config(e.to_string()))?;
        let placed = if address.key.is_some() {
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
}

impl std::fmt::Display for LockstepAddress {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}", self.session, self.robot)
    }
}

/// A fresh address for a run's local env. An env bound under it serves in this process with
/// no listener, and the run's driver calls it directly. With
/// [`IN_PROCESS_WIRE_VAR`](crate::lockstep::pair::IN_PROCESS_WIRE_VAR) set it listens on
/// loopback as a pair server.
pub fn local_run_session() -> String {
    if crate::lockstep::pair::in_process_wire() {
        return format!("127.0.0.1:0/run-{}", uuid_suffix());
    }
    crate::lockstep::pair::reserve_in_process()
}

pub(crate) async fn join(
    session: &SessionAddress,
    id: ParticipantId,
    roles: Vec<Role>,
    priority: PriorityClass,
    timeout: Duration,
) -> Result<Participant, GymError> {
    let join = session.join_with(id.as_str(), roles, priority, timeout, |config| {
        #[cfg(test)]
        if let Some(clock) = JOIN_CLOCK.with(|slot| slot.borrow().clone()) {
            config.clock = clock;
        }
        let _ = config;
    });
    Ok(join.await?)
}

#[cfg(test)]
thread_local! {
    /// The clock a participant joined on this thread keeps, for a test that moves it.
    pub(crate) static JOIN_CLOCK: std::cell::RefCell<Option<std::sync::Arc<dyn rlmesh_session::Clock>>> =
        const { std::cell::RefCell::new(None) };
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
    /// Announce the robot once it answers (`None` for a run's own server).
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

/// Driver-side options.
#[derive(Clone, Debug)]
pub struct ConnectOptions {
    /// The driver's id (default: a fresh `driver-*` id, so independent drivers never disturb
    /// each other). A pair env's connection under the same id is superseded by this one's: give
    /// a restarted driver the id it had to take its env over from a hung predecessor.
    pub id: Option<String>,
    /// How long the whole connect may take: reaching the server, the env describing
    /// itself, and its hold on the env.
    pub timeout: Duration,
    /// Reach a pair server in this process over its own Zenoh session. `false` opens a link even
    /// then. A run's env in this process is always a direct call.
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

pub(crate) fn is_gym_env(parts: &[PartSpec]) -> bool {
    parts.iter().any(|p| {
        p.attrs
            .contains_key(rlmesh_session::spec::normalise::attrs::GYM_ENV)
    })
}

/// Connects a driver to the lockstep Gym env at `address`: over the pair channel, or in this
/// process by a direct call when a run serves it here, rebuilding the env's map from its
/// description. `options.direct` lets a driver in the env's process skip the link.
pub async fn connect(address: &str, options: ConnectOptions) -> Result<LockstepClient, GymError> {
    let address = address.to_string();
    off_caller(async move {
        let robot = ParticipantId::new(
            participant_address(&address)?
                .participant
                .unwrap_or_default(),
        )
        .map_err(|e| GymError::Config(e.to_string()))?;
        let paired = pair::reach(
            &address,
            options.id.as_deref(),
            options.timeout,
            options.direct,
            Some(&options),
        )
        .await?;
        gym_client(paired, &robot).await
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
    described: u32,
    robot: &ParticipantId,
) -> Result<(), GymError> {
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
    lanes: u32,
    robot: &ParticipantId,
) -> Result<(), GymError> {
    let declared = contract.num_envs.max(1);
    if lanes == declared {
        return Ok(());
    }
    Err(GymError::Config(format!(
        "env {robot:?} describes {lanes} lanes and its contract declares {declared}: serve it \
         with one build of this release"
    )))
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

async fn gym_client(paired: Paired, robot: &ParticipantId) -> Result<LockstepClient, GymError> {
    let Paired {
        link,
        keep,
        description,
    } = paired;
    let map = description
        .parts
        .iter()
        .find_map(|p| p.attrs.get(rlmesh_session::spec::normalise::attrs::GYM_ENV))
        .ok_or_else(|| GymError::Map(format!("robot {robot} is not a Gym env")))
        .and_then(|text| GymEnvInfo::from_attr(text))
        .and_then(|mut info| {
            crate::clock::adopt_tick_hz(&mut info.contract, description.tick_hz);
            chunk_agrees(&info.contract, description.chunk_ticks.max(1), robot)?;
            lanes_agree(&info.contract, description.lanes, robot)?;
            warn_of_skipped_tags(&info.contract, robot)?;
            let mut map = GymMap::new(info, GYM_HZ)?;
            map.bind_channels(&description.parts)?;
            Ok(map)
        });
    match map {
        Ok(map) => Ok(LockstepClient::with_keep(link, map, keep)),
        Err(err) => {
            if let Some(keep) = keep {
                keep.release().await;
            }
            Err(err)
        }
    }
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
        assert!(chunk_agrees(&declaring(None), 1, &robot).is_ok());
        assert!(chunk_agrees(&declaring(Some(16)), 16, &robot).is_ok());
        let why = chunk_agrees(&declaring(None), 16, &robot)
            .unwrap_err()
            .to_string();
        assert!(why.contains("16") && why.contains("declares 1"), "{why}");
        let why = chunk_agrees(&declaring(Some(8)), 16, &robot)
            .unwrap_err()
            .to_string();
        assert!(
            why.contains("16 ticks") && why.contains("declares 8"),
            "{why}"
        );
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
}
