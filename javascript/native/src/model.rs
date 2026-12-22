//! A model whose code is JavaScript: run against an environment, or served to runs elsewhere.

use std::sync::Arc;
use std::time::Duration;

use napi::tokio::sync::{mpsc, watch};
use napi::{Result, tokio};
use napi_derive::napi;
use rlmesh::binding::{Ready, set_ready_hook};
use rlmesh::ext::model_spec_from_json;
use rlmesh::spaces::Space;
use rlmesh::types::BatchPredictContext;
use rlmesh::{Corners, Error, Model, ModelOptions, ModelServeOptions, NO_ADAPTER, Policy, Value};
use tokio_util::sync::CancellationToken;

use crate::call::{Callback, ask};
use crate::env::space;
use crate::errors::core_err;
use crate::run::NativeStop;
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
            .map(|Js(answer)| self.shaped(answer))
            .collect())
    }

    fn shaped(&self, answer: Value) -> Value {
        match (&self.spaces, answer) {
            (Some(_), Value::List(chunk)) => Value::List(
                chunk
                    .into_iter()
                    .map(|action| self.shaped(action))
                    .collect(),
            ),
            (Some((_, action)), answer) => shaped(action.spec(), answer),
            (None, answer) => answer,
        }
    }

    fn episode_end(&self, episode: &str) -> rlmesh::Result<()> {
        let Some(episode_end) = &self.episode_end else {
            return Ok(());
        };
        ask(episode_end, episode.to_string(), &self.stop, Duration::ZERO)?
            .map_err(|thrown| thrown.in_model())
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
        self.0.predict(observations, context)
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
        self.0.predict(observations, context)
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

/// A served model.
#[napi]
pub struct NativeModelServer {
    address: String,
    stop: NativeStop,
    stopped: watch::Receiver<Option<rlmesh::Result<()>>>,
}

/// Serves `model` at `address`, from the library's own threads.
#[napi]
pub async fn serve_model(model: NativeModel, address: String) -> Result<NativeModelServer> {
    /// The library announces an address to one hook, so one model starts at a time.
    static STARTING: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
    let _starting = STARTING.lock().await;
    let (announce, mut announced) = mpsc::unbounded_channel();
    set_ready_hook(Some(Arc::new(move |ready: &Ready| {
        // It names the key as `#…`. This machine's programs find the key by themselves.
        let _ = announce.send(ready.address.replace("#…", ""));
    })));

    let stop = NativeStop::new();
    let options = ModelServeOptions {
        cancel: Some(stop.library.clone()),
        ..ModelServeOptions::default()
    };
    let model = model.into_model(&stop.calls)?;
    let (ended, mut stopped) = watch::channel(None);
    tokio::spawn(async move {
        // The model closes when the last handle to it goes, so this one stays until the end.
        let result = match model.serve_async(&address, options).await {
            Err(Error::Cancelled) => Ok(()),
            result => result,
        };
        ended.send_replace(Some(result));
    });
    let address = tokio::select! {
        address = announced.recv() => address,
        _ = stopped.wait_for(Option::is_some) => None,
    };
    set_ready_hook(None);
    let server = NativeModelServer {
        address: address.unwrap_or_default(),
        stop,
        stopped,
    };
    if server.address.is_empty() {
        server.wait().await?;
    }
    Ok(server)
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
            Ok(Some(Err(err))) => Err(core_err(err)),
            _ => Ok(()),
        }
    }

    #[napi]
    pub async fn close(&self) -> Result<()> {
        self.stop.stop();
        self.wait().await
    }
}
