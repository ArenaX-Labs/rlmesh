//! A model whose code is JavaScript: run against an environment, or served to runs elsewhere.

use std::sync::Arc;
use std::time::Duration;

use napi::tokio::sync::watch;
use napi::{Result, tokio};
use napi_derive::napi;
use rlmesh::binding::model::{AdaptedModelHandler, model_handler};
use rlmesh::binding::resolve_workflow_edition;
use rlmesh::ext::model_spec_from_json;
use rlmesh::lockstep::{GymError, ModelBinding, ModelService};
use rlmesh::spaces::{Space, SpaceSpec};
use rlmesh::types::BatchPredictContext;
use rlmesh::{Corners, Error, Model, ModelOptions, NO_ADAPTER, Policy, Value};
use tokio_util::sync::CancellationToken;

use crate::call::{Callback, ask};
use crate::env::space;
use crate::errors::{core_err, error, failed, invalid};
use crate::value::{Js, difference, shaped};

/// One observation, and whose it is.
#[napi(object, object_from_js = false)]
pub struct Observation {
    pub observation: Js,
    pub episode: String,
    pub seed: Option<i64>,
    /// How many times the model was asked in this episode before.
    pub asked: i64,
}

/// A model as the package describes it: with a spec, or with the spaces it was written for (JSON).
#[napi(object, object_to_js = false)]
pub struct NativeModel {
    pub spec: Option<String>,
    pub observation_space: Option<String>,
    pub action_space: Option<String>,
    /// How many actions each answer holds, when it is a list.
    pub chunk: Option<u32>,
    pub predict: Callback<Vec<Observation>, Vec<Js>>,
    pub episode_end: Option<Callback<String, ()>>,
}

/// The program's `predict`, as the library asks it.
struct JsModel {
    predict: Callback<Vec<Observation>, Vec<Js>>,
    episode_end: Option<Callback<String, ()>>,
    /// The observation space and the action space it was written for.
    spaces: Option<(Space, Space)>,
    stop: CancellationToken,
}

impl JsModel {
    fn check(&self, context: &BatchPredictContext<'_>) -> rlmesh::Result<()> {
        let (Some((observation, action)), Some(row)) = (&self.spaces, context.first()) else {
            return Ok(());
        };
        let differs = |name, written: &Space, actual: Option<&_>| {
            actual.and_then(|actual| difference(name, written.spec(), actual))
        };
        let found = differs("observationSpace", observation, row.observation_space)
            .or_else(|| differs("actionSpace", action, row.action_space));
        found.map_or(Ok(()), |message| Err(Error::invalid_argument(message)))
    }

    /// Every row is asked for at once, and the package answers when all have.
    fn predict(
        &self,
        observations: Vec<Value>,
        context: &BatchPredictContext<'_>,
        shape: fn(&SpaceSpec, Value) -> Value,
    ) -> rlmesh::Result<Vec<Value>> {
        if context.iter().any(|row| row.predict_index == 0) {
            self.check(context)?;
        }
        let rows = observations.into_iter().zip(context);
        let rows = rows.map(|(observation, row)| Observation {
            observation: Js(observation),
            episode: row.episode_id.to_string(),
            seed: row.episode_seed,
            asked: i64::try_from(row.predict_index).unwrap_or(i64::MAX),
        });
        let actions = ask(&self.predict, rows.collect(), &self.stop, Duration::ZERO)?
            .map_err(|thrown| thrown.in_model())?;
        Ok(actions
            .into_iter()
            .map(|Js(answer)| match &self.spaces {
                Some((_, action)) => shape(action.spec(), answer),
                None => answer,
            })
            .collect())
    }

    fn episode_end(&self, episode: &str) -> rlmesh::Result<()> {
        let Some(episode_end) = &self.episode_end else {
            return Ok(());
        };
        ask(episode_end, episode.to_string(), &self.stop, Duration::ZERO)?
            .map_err(|thrown| thrown.in_model())
    }
}

fn chunk_shaped(action: &SpaceSpec, answer: Value) -> Value {
    match answer {
        Value::List(chunk) => {
            Value::List(chunk.into_iter().map(|one| shaped(action, one)).collect())
        }
        other => other,
    }
}

/// A model that answers one action, and one that answers a list of this many. The library knows which
/// from the type.
struct ActionPolicy(JsModel);
struct ChunkPolicy(JsModel, u32);

impl Policy for ActionPolicy {
    const CORNERS: Corners = Corners::PREDICT_BATCH;
    const CONTEXT: Corners = Corners::PREDICT_BATCH;

    fn predict_batch_with_context(
        &mut self,
        observations: Vec<Value>,
        context: &mut BatchPredictContext<'_>,
    ) -> rlmesh::Result<Vec<Value>> {
        self.0.predict(observations, context, shaped)
    }

    fn on_episode_end(&mut self, episode: &str) -> rlmesh::Result<()> {
        self.0.episode_end(episode)
    }
}

impl Policy for ChunkPolicy {
    const CORNERS: Corners = Corners::PREDICT_CHUNK_BATCH;
    const CONTEXT: Corners = Corners::PREDICT_CHUNK_BATCH;

    fn native_chunk(&self) -> Option<u32> {
        Some(self.1)
    }

    fn predict_chunk_batch_with_context(
        &mut self,
        observations: Vec<Value>,
        _: u32,
        context: &mut BatchPredictContext<'_>,
    ) -> rlmesh::Result<Vec<Value>> {
        self.0.predict(observations, context, chunk_shaped)
    }

    fn on_episode_end(&mut self, episode: &str) -> rlmesh::Result<()> {
        self.0.episode_end(episode)
    }
}

impl NativeModel {
    pub fn into_model(self, stop: &CancellationToken) -> Result<Model> {
        let spaces = match (&self.observation_space, &self.action_space) {
            (Some(observation), Some(action)) => Some((space(observation)?, space(action)?)),
            _ => None,
        };
        let spec = self.spec.as_deref().map(model_spec_from_json).transpose();
        let options = ModelOptions {
            spec: Some(
                spec.map_err(|err| core_err(&err))?
                    .map_or(NO_ADAPTER, Into::into),
            ),
            ..ModelOptions::default()
        };
        let model = JsModel {
            predict: self.predict,
            episode_end: self.episode_end,
            spaces,
            stop: stop.clone(),
        };
        let model = match self.chunk {
            Some(chunk) => Model::new(ChunkPolicy(model, chunk), options),
            None => Model::new(ActionPolicy(model), options),
        };
        model.map_err(|err| core_err(&err))
    }
}

/// How long the requests in flight may take once a served model closes.
const CLOSE_TIMEOUT: Duration = Duration::from_secs(30);
/// How long the runs that use it have to leave before that.
const LEAVE_TIME: Duration = Duration::from_millis(50);

/// A served model.
#[napi]
pub struct NativeModelServer {
    address: String,
    stop: CancellationToken,
    stopped: watch::Receiver<Option<std::result::Result<(), String>>>,
}

/// Serves `model` at `address`, from the library's own threads.
#[napi]
pub async fn serve_model(model: NativeModel, address: String) -> Result<NativeModelServer> {
    let stop = CancellationToken::new();
    let model = model.into_model(&stop)?;
    let service = service(&model).map_err(|err| core_err(&err))?;
    let server = ModelBinding::bind(&address)
        .await
        .map_err(|err| match err {
            GymError::Config(why) => invalid(why),
            err => error("UNREACHABLE", err),
        })?;
    let address = server.address();
    let (ended, stopped) = watch::channel(None);
    let (stopping, stopped_calls) = (CancellationToken::new(), stop.clone());
    let closing = stopping.clone();
    tokio::spawn(async move {
        stopped_calls.cancelled().await;
        // A run that hears of it takes its leave, and waits 5 s for a server that is gone by then.
        tokio::time::sleep(LEAVE_TIME).await;
        closing.cancel();
    });
    tokio::spawn(async move {
        let result = server.serve(service, CLOSE_TIMEOUT, stopping).await;
        // The model closes when the last handle to it goes.
        drop(model);
        ended.send_replace(Some(result.map_err(|err| err.to_string())));
    });
    Ok(NativeModelServer {
        address,
        stop,
        stopped,
    })
}

fn service(model: &Model) -> rlmesh::Result<Arc<ModelService<AdaptedModelHandler>>> {
    let describe = rlmesh::describe_json(model, rlmesh::DescribeJsonOptions::default())?;
    let edition = resolve_workflow_edition(None)?;
    let service = ModelService::new(model_handler(model), describe);
    service.declaring(Some(&edition)).map(Arc::new)
}

#[napi]
impl NativeModelServer {
    #[napi(getter)]
    pub fn address(&self) -> String {
        self.address.clone()
    }

    /// Resolves once the server has stopped, or rejects with why it failed.
    #[napi]
    pub async fn wait(&self) -> Result<()> {
        let mut stopped = self.stopped.clone();
        match stopped.wait_for(Option::is_some).await.as_deref() {
            Ok(Some(Err(why))) => Err(failed(why)),
            _ => Ok(()),
        }
    }

    #[napi]
    pub async fn close(&self) -> Result<()> {
        self.stop.cancel();
        self.wait().await
    }
}
