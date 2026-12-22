//! The link a client drives its env through: the lockstep exchange or a Gym
//! view, and how its failures read.

use std::sync::Arc;
use std::time::Duration;

use rlmesh_spaces::{MetaMap, MetaValue};

use super::episodes::Episodes;
use crate::env::types::StepResult as VectorStepResult;
use crate::{Error, Result, binding::spaces};

pub(super) fn spaces_of(
    contract: &spaces::EnvContract,
) -> Result<(Arc<spaces::SpaceSpec>, Arc<spaces::SpaceSpec>)> {
    match (&contract.observation_space, &contract.action_space) {
        (Some(observation), Some(action)) => {
            Ok((Arc::new(observation.clone()), Arc::new(action.clone())))
        }
        _ => Err(Error::Protocol(
            "remote environment contract is missing its spaces".to_string(),
        )),
    }
}

pub(super) fn wire_lane(index: u64) -> Result<u32> {
    u32::try_from(index).map_err(|_| {
        Error::invalid_argument(format!(
            "env_index {index} is out of range: lane indices are at most {}",
            u32::MAX
        ))
    })
}

pub(super) enum Link {
    Lockstep {
        client: crate::lockstep::LockstepClient,
        address: String,
        episodes: Episodes,
    },
    View {
        view: Arc<std::sync::Mutex<Option<Arc<crate::lockstep::GymView>>>>,
        address: String,
    },
}

fn open_view(
    view: &std::sync::Mutex<Option<Arc<crate::lockstep::GymView>>>,
) -> Result<Arc<crate::lockstep::GymView>> {
    view.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
        .ok_or_else(|| Error::Runtime("the env client is closed".into()))
}

pub(crate) const ENV_HELD: &str = "the env is held by another driver (a binding, a run or a \
     RemoteEnv): close that one first";

pub(crate) fn env_held(error: &crate::lockstep::GymError) -> bool {
    matches!(
        error,
        crate::lockstep::GymError::Session(rlmesh_session::SessionError::Rejected(refusal))
            if refusal.status == rlmesh_session::wire::CtlStatus::LeaseBusy
    )
}

pub(crate) fn lockstep_error(error: crate::lockstep::GymError) -> Error {
    use crate::lockstep::GymError;
    match error {
        error if env_held(&error) => Error::Connection(ENV_HELD.into()),
        GymError::Timeout(timeout) => Error::Timeout(timeout, None),
        GymError::Closed(why) | GymError::Unreachable(why) => Error::Connection(why),
        error @ GymError::Session(_) if !error.is_transient() => Error::Protocol(error.to_string()),
        GymError::Session(error) => Error::Connection(error.to_string()),
        GymError::Map(why) | GymError::Config(why) | GymError::Value(why) => {
            Error::invalid_argument(why)
        }
        other => Error::Environment(other.to_failure()),
    }
}

/// Whether a step that failed so is known: the env answered it, or it was refused before it ran.
fn outcome_known(error: &crate::lockstep::GymError) -> bool {
    use crate::lockstep::GymError;
    matches!(
        error,
        GymError::Env(_)
            | GymError::Refused(_)
            | GymError::Value(_)
            | GymError::Config(_)
            | GymError::Session(rlmesh_session::SessionError::Rejected(_))
    )
}

impl Link {
    /// The steps sent so far, answered or not.
    pub(super) fn steps_sent(&self) -> u64 {
        match self {
            Self::Lockstep { client, .. } => client.steps_sent(),
            Self::View { view, .. } => open_view(view).map_or(0, |view| view.steps_sent()),
        }
    }

    pub(super) fn address(&self) -> &str {
        match self {
            Self::Lockstep { address, .. } | Self::View { address, .. } => address,
        }
    }

    pub(super) async fn reset(
        &mut self,
        lanes: Vec<u32>,
        seeds: Vec<i64>,
        options: Option<MetaMap>,
        episode_ids: Vec<String>,
        timeout: Option<Duration>,
    ) -> Result<(Vec<spaces::SpaceValue>, Option<MetaMap>)> {
        match self {
            Self::Lockstep {
                client, episodes, ..
            } => {
                let reset = client
                    .reset(&lanes, &seeds, options.as_ref(), timeout)
                    .await
                    .map_err(lockstep_error)?;
                episodes.reset(&lanes, &seeds, &episode_ids);
                Ok((reset.observations, reset.info))
            }
            Self::View { view, .. } => {
                if !lanes.is_empty() {
                    return Err(Error::invalid_argument("a Gym view has one lane"));
                }
                let step = open_view(view)?
                    .reset(seeds.first().map(|s| *s as u64), &view_options(options))
                    .await
                    .map_err(lockstep_error)?;
                view_outcome(step).map(|(observation, info)| (vec![observation], Some(info)))
            }
        }
    }

    pub(super) async fn plan(
        &mut self,
        actions: &[spaces::SpaceValue],
        timeout: Option<Duration>,
    ) -> Result<()> {
        match self {
            Self::Lockstep { client, .. } => {
                let space = client
                    .info()
                    .contract
                    .action_space
                    .clone()
                    .unwrap_or_default();
                let leaves = actions
                    .iter()
                    .map(|action| {
                        rlmesh_spaces::leaves::encode_leaf_slab(
                            std::slice::from_ref(action),
                            &space,
                        )
                        .map_err(|err| Error::Protocol(err.to_string()))
                    })
                    .collect::<Result<Vec<_>>>()?;
                client
                    .plan_leaves(&[], &leaves, timeout)
                    .await
                    .map_err(lockstep_error)
            }
            Self::View { .. } => Err(Error::invalid_argument(
                "a robot driven by its parts takes no plan",
            )),
        }
    }

    /// Sets `known` when the step failed with a known outcome.
    pub(super) async fn step(
        &mut self,
        actions: &[spaces::SpaceValue],
        episode_ids: Vec<String>,
        timeout: Option<Duration>,
        known: &mut bool,
    ) -> Result<VectorStepResult> {
        let mut failed = |error| {
            *known = outcome_known(&error);
            lockstep_error(error)
        };
        match self {
            Self::Lockstep {
                client, episodes, ..
            } => {
                let step = client
                    .step(&[], actions, timeout)
                    .await
                    .map_err(&mut failed)?;
                let mut result = VectorStepResult {
                    observations: step.observations,
                    rewards: step.rewards,
                    terminated: step.terminated,
                    truncated: step.truncated,
                    info: step.info,
                    completed_episodes: Vec::new(),
                    episode_ids: Vec::new(),
                };
                let mode = client.info().contract.autoreset_mode;
                result.completed_episodes = episodes.step(&result, &episode_ids, mode);
                Ok(result)
            }
            Self::View { view, .. } => {
                let [action] = actions else {
                    return Err(Error::invalid_argument("a Gym view has one lane"));
                };
                let actions =
                    crate::lockstep::view::action_values(action).map_err(lockstep_error)?;
                let step = open_view(view)?.step(&actions).await.map_err(&mut failed)?;
                let (reward, terminated, truncated) =
                    (step.reward, step.terminated, step.truncated);
                let (observation, info) = view_outcome(step)?;
                Ok(VectorStepResult {
                    observations: vec![observation],
                    rewards: vec![reward],
                    terminated: vec![terminated],
                    truncated: vec![truncated],
                    info: Some(info),
                    completed_episodes: Vec::new(),
                    episode_ids: Vec::new(),
                })
            }
        }
    }

    pub(super) async fn render(
        &mut self,
        lane: u32,
        timeout: Option<Duration>,
    ) -> Result<Option<Vec<u8>>> {
        match self {
            Self::Lockstep { client, .. } => client
                .render(lane, timeout)
                .await
                .map(|frame| frame.map(|frame| frame.to_vec()))
                .map_err(lockstep_error),
            Self::View { view, .. } => open_view(view)?
                .render()
                .await
                .map(|frame| frame.map(|frame| frame.to_vec()))
                .map_err(lockstep_error),
        }
    }
}

/// Reset options as a view's reset takes them (JSON; empty: none).
pub(crate) fn view_options(options: Option<MetaMap>) -> String {
    let Some(options) = options else {
        return String::new();
    };
    let MetaValue::Map(options) = MetaValue::Map(options).lowered() else {
        unreachable!("a map lowers to a map")
    };
    crate::lockstep::meta_json::to_json(&options)
}

/// A view step's observation and `info`.
pub(crate) fn view_outcome(
    step: crate::lockstep::view::ViewStep,
) -> Result<(spaces::SpaceValue, MetaMap)> {
    let info = crate::lockstep::view::info(&step).map_err(lockstep_error)?;
    let observation =
        crate::lockstep::view::observation_value(step.observation).map_err(lockstep_error)?;
    Ok((observation, info))
}
