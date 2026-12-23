use std::time::Duration;

use rlmesh_session::address::{Address, LEASE_GRACE, Placed, SessionAddress, place};
use rlmesh_session::wire::{PartSpec, ParticipantId, PriorityClass, Role};
use rlmesh_session::{Participant, SessionError};

use crate::lockstep::client::LockstepClient;
use crate::lockstep::error::GymError;
use crate::lockstep::map::{self, GymEnvInfo, GymMap};
use crate::lockstep::pair::{self, Paired};
use crate::lockstep::served::Served;

/// Notional: lockstep never paces.
pub const GYM_HZ: f64 = 1000.0;

fn participant_address(text: &str) -> Result<Address, GymError> {
    Address::participant(text).map_err(|e| match e {
        SessionError::Config(why) => GymError::Config(why),
        other => GymError::Config(other.to_string()),
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LockstepAddress {
    pub session: SessionAddress,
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
    pub(crate) static JOIN_CLOCK: std::cell::RefCell<Option<std::sync::Arc<dyn rlmesh_session::Clock>>> =
        const { std::cell::RefCell::new(None) };
}

#[derive(Clone, Debug, Default)]
pub struct ServeOptions {
    /// Already resolved; `None` is the oldest edition this build knows.
    pub workflow_edition: Option<String>,
    #[doc(hidden)]
    pub driver_defaults: Option<crate::editions::DriverDefaults>,
    pub announce: Option<crate::binding::Announce>,
    /// `None`: 5 s.
    pub stop_timeout: Option<Duration>,
}

/// Refuses at once what would otherwise surface later, from the serve task.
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

#[derive(Clone, Debug)]
pub struct ConnectOptions {
    /// A connection under a live one's id supersedes it, so a restarted driver takes its env back
    /// by its old id.
    pub id: Option<String>,
    /// For the whole connect: the dial, the description and the hold.
    pub timeout: Duration,
    /// Over the server's own Zenoh session, when it is in this process.
    pub direct: bool,
    /// `None`: `RLMESH_PAIR_MIN_PROTECTION`, else integrity.
    pub min_protection: Option<crate::Protection>,
    /// `None`: `RLMESH_PAIR_SUITES`, else classical only.
    pub suites: Option<crate::PairSuites>,
    /// A post-quantum key exchange does not protect integrity-only payloads.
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

/// Dropping the returned future stops the work.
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

/// Absent or 0 reads as 1 on both sides.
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
