use std::sync::Arc;
use std::time::Duration;

use rlmesh_spaces::MetaMap;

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

pub(super) struct Link {
    pub(super) client: crate::lockstep::LockstepClient,
    pub(super) address: String,
    pub(super) episodes: Episodes,
}

const ENV_HINT: &str = "is the EnvServer running? Has its start() or serve() been called?";

pub(crate) fn no_env_at(address: &str, error: Error) -> Error {
    match &error {
        Error::Connection(why) if why.starts_with(ENV_HELD) => error,
        _ => crate::error::dial_failure(error, "an env", address, ENV_HINT),
    }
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
    use rlmesh_session::SessionError;
    match error {
        error if env_held(&error) => Error::Connection(ENV_HELD.into()),
        GymError::Timeout(timeout) => Error::Timeout(timeout, None),
        GymError::Session(SessionError::Timeout(waited, waiting)) => {
            Error::Timeout(waited, Some(waiting))
        }
        GymError::Closed(why) => Error::Connection(why),
        GymError::Stopped => Error::Connection(error.to_string()),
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
            | GymError::Stopped
            | GymError::Value(_)
            | GymError::Map(_)
            | GymError::Config(_)
            | GymError::Session(rlmesh_session::SessionError::Rejected(_))
    )
}

impl Link {
    pub(super) async fn reset(
        &mut self,
        lanes: Vec<u32>,
        seeds: Vec<i64>,
        options: Option<MetaMap>,
        episode_ids: Vec<String>,
        timeout: Option<Duration>,
    ) -> Result<(Vec<spaces::SpaceValue>, Option<MetaMap>)> {
        let reset = self
            .client
            .reset(&lanes, &seeds, options.as_ref(), timeout)
            .await
            .map_err(lockstep_error)?;
        self.episodes.reset(&lanes, &seeds, &episode_ids);
        Ok((reset.observations, reset.info))
    }

    pub(super) async fn plan(
        &mut self,
        actions: &[spaces::SpaceValue],
        timeout: Option<Duration>,
    ) -> Result<()> {
        let contract = &self.client.info().contract;
        let space = contract.action_space.clone().unwrap_or_default();
        let leaves = actions
            .iter()
            .map(|action| {
                rlmesh_spaces::leaves::encode_leaf_slab(std::slice::from_ref(action), &space)
                    .map_err(|err| Error::Protocol(err.to_string()))
            })
            .collect::<Result<Vec<_>>>()?;
        self.client
            .plan_leaves(&[], &leaves, timeout)
            .await
            .map_err(lockstep_error)
    }

    pub(super) async fn step(
        &mut self,
        actions: &[spaces::SpaceValue],
        episode_ids: Vec<String>,
        timeout: Option<Duration>,
        known: &mut bool,
    ) -> Result<VectorStepResult> {
        let step = self
            .client
            .step(&[], actions, timeout)
            .await
            .map_err(|error| {
                *known = outcome_known(&error);
                lockstep_error(error)
            })?;
        let mut result = VectorStepResult {
            observations: step.observations,
            rewards: step.rewards,
            terminated: step.terminated,
            truncated: step.truncated,
            info: step.info,
            completed_episodes: Vec::new(),
            episode_ids: Vec::new(),
        };
        let mode = self.client.info().contract.autoreset_mode;
        result.completed_episodes = self.episodes.step(&result, &episode_ids, mode);
        Ok(result)
    }

    pub(super) async fn render(
        &mut self,
        lane: u32,
        timeout: Option<Duration>,
    ) -> Result<Option<Vec<u8>>> {
        self.client
            .render(lane, timeout)
            .await
            .map(|frame| frame.map(|frame| frame.to_vec()))
            .map_err(lockstep_error)
    }
}
