use std::sync::Arc;
use std::time::Duration;

use napi::bindgen_prelude::PromiseRaw;
use napi::{Env, Result};
use napi_derive::napi;
use rlmesh::adapters::TagOptions;
use rlmesh::binding::space_spec_from_wire;
use rlmesh::ext::env_tags_from_json;
use rlmesh::spaces::Space;
use rlmesh::{ENV_TICK_HZ_KEY, EnvServer, EnvServerOptions, InfoDict, Metadata, Value};
use rlmesh_adapters::v1::space_spec_from_json;
use tokio_util::sync::CancellationToken;

use crate::call::{Callback, Thrown, ask, blocking};
use crate::errors::{core_err, invalid};
use crate::value::{Js, shaped};

/// How long a call in progress may go on once its server or its run stops.
pub(crate) const CALL_GRACE: Duration = Duration::from_secs(1);

#[napi(object, object_from_js = false)]
pub struct ResetCall {
    pub copy: u32,
    pub seed: Option<i64>,
    pub options: Js,
    /// Whether the call names this copy alone, so that a server told to stop meanwhile refuses it.
    pub alone: bool,
}

#[napi(object, object_from_js = false)]
pub struct StepCall {
    pub copy: u32,
    pub action: Js,
    pub alone: bool,
}

/// A reset has only the first two.
#[napi(object, object_to_js = false)]
pub struct Transition {
    pub observation: Js,
    pub info: Js,
    pub reward: Option<f64>,
    pub terminated: Option<bool>,
    pub truncated: Option<bool>,
    /// The server was told to stop before the call reached the environment.
    pub late: Option<bool>,
}

/// Spaces and tags are JSON. Each function serves every copy, and takes the copy's number.
#[napi(object, object_to_js = false)]
pub struct NativeEnv {
    pub copies: u32,
    pub observation_space: String,
    pub action_space: String,
    pub tags: Option<String>,
    pub tick_hz: Option<f64>,
    pub reset: Callback<ResetCall, Transition>,
    pub step: Callback<StepCall, Transition>,
    pub close: Callback<u32, ()>,
}

pub fn space(json: &str) -> Result<Space> {
    let json = serde_json::from_str(json).map_err(invalid)?;
    let spec = space_spec_from_json(&json).map_err(invalid)?;
    Ok(Space::new(space_spec_from_wire(spec)))
}

/// Called from a thread of the library.
struct JsEnv {
    env: Arc<NativeEnv>,
    copy: u32,
    observation_space: Space,
    action_space: Space,
    stop: CancellationToken,
}

impl NativeEnv {
    pub fn into_copies(self, stop: &CancellationToken) -> Result<Vec<Box<dyn rlmesh::Env + Send>>> {
        let (observation_space, action_space) =
            (space(&self.observation_space)?, space(&self.action_space)?);
        let tags = self.tags.as_deref().map(env_tags_from_json).transpose();
        let tags = tags.map_err(|err| core_err(&err))?;
        let env = Arc::new(self);
        let copy = |copy| -> Result<Box<dyn rlmesh::Env + Send>> {
            let copy = JsEnv {
                env: env.clone(),
                copy,
                observation_space: observation_space.clone(),
                action_space: action_space.clone(),
                stop: stop.clone(),
            };
            let Some(tags) = &tags else {
                return Ok(Box::new(copy));
            };
            match rlmesh::adapters::tag(copy, tags, TagOptions::default()) {
                Ok(tagged) => Ok(Box::new(tagged)),
                Err(err) => Err(core_err(err.error())),
            }
        };
        (0..env.copies).map(copy).collect()
    }
}

impl JsEnv {
    fn answered(answer: std::result::Result<Transition, Thrown>) -> rlmesh::Result<Transition> {
        match answer.map_err(|thrown| thrown.in_environment())? {
            Transition {
                late: Some(true), ..
            } => Err(rlmesh::Error::environment(
                rlmesh::lockstep::STOPPED_SERVING,
            )),
            next => Ok(next),
        }
    }

    fn observed(&self, next: Transition) -> (Value, InfoDict) {
        let observation = shaped(self.observation_space.spec(), next.observation.0);
        let info = match next.info.0 {
            Value::Dict(info) => info,
            _ => InfoDict::new(),
        };
        (observation, info)
    }
}

impl rlmesh::Env for JsEnv {
    fn observation_space(&self) -> Space {
        self.observation_space.clone()
    }

    fn action_space(&self) -> Space {
        self.action_space.clone()
    }

    fn metadata(&self) -> Option<Metadata> {
        let mut metadata = Metadata::new();
        if let Some(hz) = self.env.tick_hz {
            metadata.insert(ENV_TICK_HZ_KEY, hz);
        }
        Some(metadata)
    }

    fn reset(
        &mut self,
        seed: Option<i64>,
        options: Option<&InfoDict>,
    ) -> rlmesh::Result<(Value, InfoDict)> {
        let call = ResetCall {
            copy: self.copy,
            seed,
            options: Js(Value::Dict(options.cloned().unwrap_or_default())),
            alone: rlmesh::binding::env::call_stop().is_some(),
        };
        let next = ask(&self.env.reset, call, &self.stop, CALL_GRACE)?;
        Ok(self.observed(Self::answered(next)?))
    }

    fn step(
        &mut self,
        action: Option<Value>,
    ) -> rlmesh::Result<(Value, f64, bool, bool, InfoDict)> {
        let call = StepCall {
            copy: self.copy,
            action: Js(action.unwrap_or(Value::None)),
            alone: rlmesh::binding::env::call_stop().is_some(),
        };
        let next = Self::answered(ask(&self.env.step, call, &self.stop, CALL_GRACE)?)?;
        let (reward, terminated, truncated) = (
            next.reward.unwrap_or(0.0),
            next.terminated.unwrap_or(false),
            next.truncated.unwrap_or(false),
        );
        let (observation, info) = self.observed(next);
        Ok((observation, reward, terminated, truncated, info))
    }

    fn close(&mut self) -> rlmesh::Result<()> {
        // The package answers in time, whatever the environment does.
        ask(
            &self.env.close,
            self.copy,
            &CancellationToken::new(),
            Duration::ZERO,
        )?
        .map_err(|thrown| thrown.in_environment())
    }
}

#[napi]
pub struct NativeEnvServer {
    server: Arc<EnvServer>,
    stop: CancellationToken,
}

#[napi]
pub async fn serve_env(env: NativeEnv, address: Option<String>) -> Result<NativeEnvServer> {
    let stop = CancellationToken::new();
    let options = EnvServerOptions {
        address,
        ..EnvServerOptions::default()
    };
    let copies = env.into_copies(&stop)?;
    let started = blocking(move || {
        let server = EnvServer::lanes(copies, options)?;
        server.start().map(|()| server)
    });
    Ok(NativeEnvServer {
        server: Arc::new(started.await?),
        stop,
    })
}

#[napi]
impl NativeEnvServer {
    #[napi(getter)]
    pub fn address(&self) -> String {
        self.server.address().to_string()
    }

    #[napi]
    pub async fn wait(&self) -> Result<()> {
        let stopped = self.server.wait_async(None).await;
        stopped.map(drop).map_err(|err| core_err(&err))
    }

    /// The server knows of the stop before this returns, so a step that asks for it is the last.
    #[napi]
    pub fn close<'env>(&self, env: &'env Env) -> Result<PromiseRaw<'env, ()>> {
        rlmesh::binding::env_server_ask_to_stop(&self.server);
        self.stop.cancel();
        let server = Arc::clone(&self.server);
        env.spawn_future(async move {
            let stopped = server.shutdown_async().await;
            stopped.map_err(|err| core_err(&err))
        })
    }
}
