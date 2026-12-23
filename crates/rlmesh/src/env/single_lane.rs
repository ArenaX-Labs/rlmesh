//! A one-lane vector env served as a scalar env.

use super::batch::{batch1, info0, lane_frame, lane0};
use super::sync_wire::{UNKNOWN_ENV_ID, autoreset_mode, observation_misfit};
use super::{Env, VectorEnv, VectorSeed};
use crate::spaces::Space;
use crate::{Error, InfoDict, Metadata, Result, Value};

const AUTORESET_KEY: &str = "autoreset_mode";

pub(crate) struct SingleLaneEnv {
    env: Box<dyn VectorEnv + Send>,
    observation_space: Space,
    action_space: Space,
    metadata: Metadata,
}

impl SingleLaneEnv {
    pub(crate) fn new(env: Box<dyn VectorEnv + Send>) -> Result<SingleLaneEnv> {
        let mut metadata = env.metadata().unwrap_or_default();
        if metadata.get(AUTORESET_KEY) == Some(&Value::Text("SameStep".to_string())) {
            return Err(Error::invalid_argument(
                "a one-lane vector env with SAME_STEP autoreset returns the next episode's \
                 first observation in place of the terminal one; construct it with NEXT_STEP \
                 autoreset",
            ));
        }
        autoreset_mode(Some(&metadata))?;
        metadata.remove(AUTORESET_KEY);
        Ok(SingleLaneEnv {
            observation_space: env.single_observation_space(),
            action_space: env.single_action_space(),
            env,
            metadata,
        })
    }

    fn observation(&self, batch: Value) -> Result<Value> {
        let space = self.observation_space.spec().wire();
        lane0(space, batch).map_err(|err| {
            let id = self.env.id().filter(|id| !id.is_empty());
            observation_misfit(id.as_deref().unwrap_or(UNKNOWN_ENV_ID), space, &err)
        })
    }
}

impl Env for SingleLaneEnv {
    fn observation_space(&self) -> Space {
        self.observation_space.clone()
    }

    fn action_space(&self) -> Space {
        self.action_space.clone()
    }

    fn reset(
        &mut self,
        seed: Option<i64>,
        options: Option<&InfoDict>,
    ) -> Result<(Value, InfoDict)> {
        let (observation, info) = self.env.reset(seed.map(VectorSeed::One), options)?;
        Ok((self.observation(observation)?, info0(&info)))
    }

    fn step(&mut self, action: Option<Value>) -> Result<(Value, f64, bool, bool, InfoDict)> {
        let space = self.action_space.spec().wire();
        let actions = match action {
            Some(action) => {
                batch1(space, action).map_err(|err| Error::environment(err.to_string()))?
            }
            None => match &space.spec {
                Some(rlmesh_spaces::types::SpaceKind::Dict(dict)) if dict.keys.is_empty() => {
                    Value::Dict(Metadata::new())
                }
                Some(
                    rlmesh_spaces::types::SpaceKind::Dict(_)
                    | rlmesh_spaces::types::SpaceKind::Tuple(_),
                ) => {
                    return Err(Error::environment("'NoneType' object is not subscriptable"));
                }
                _ => Value::List(vec![Value::None]),
            },
        };
        let (observation, rewards, terminated, truncated, info) = self.env.step(actions)?;
        let first = |name: &str, len: usize| {
            (len > 0)
                .then_some(())
                .ok_or_else(|| Error::environment(format!("step returned no {name}")))
        };
        first("rewards", rewards.len())?;
        first("terminated values", terminated.len())?;
        first("truncated values", truncated.len())?;
        Ok((
            self.observation(observation)?,
            rewards[0],
            terminated[0],
            truncated[0],
            info0(&info),
        ))
    }

    fn render(&mut self) -> Result<Option<Value>> {
        match self.env.render()? {
            Some(frames) => lane_frame(frames, 0, 1).map(Some),
            None => Ok(None),
        }
    }

    fn close(&mut self) -> Result<()> {
        self.env.close()
    }

    fn render_mode(&self) -> Option<String> {
        self.env.render_mode()
    }

    fn metadata(&self) -> Option<Metadata> {
        Some(self.metadata.clone())
    }

    fn id(&self) -> Option<String> {
        self.env.id()
    }
}
