//! A served model as a [`ModelHandler`] ([`ServedModel`]): drives a model at
//! a participant address over the pair channel, connecting on first use.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use rlmesh_session::wire::{EndpointTiming, ModelGroup, ModelReply, ModelRequest, ModelResolve};
use rlmesh_spaces::{EnvContract, SpaceSpec};

use super::link::ModelConnection;
use super::{error_of, link_error};
use crate::Error;
use crate::lockstep::error::GymError;
use crate::model::handler::{
    ModelHandler, ModelResetOptions, ModelRouteSetup, PredictFrames, ResolveOptions,
};
use crate::model::types::{EpisodeInfo, ModelObservation};

/// A served model as a [`ModelHandler`]: drives the model at a participant
/// address over this process's one pair connection to it, dialled on first use
/// and shared by every route and driver here. Runs and bindings drive a
/// `Model(address)` through it.
pub struct ServedModel {
    remote: Arc<Remote>,
}

struct Remote {
    address: String,
    timeout: Duration,
    suites: std::sync::Mutex<Option<rlmesh_session::crypto::Suites>>,
    post_quantum_integrity: std::sync::atomic::AtomicBool,
    policy: std::sync::Mutex<Option<super::link::PairPolicy>>,
    deadline: std::sync::Mutex<Duration>,
    connection: std::sync::Mutex<Option<Arc<ModelConnection>>>,
    spaces: std::sync::Mutex<HashMap<String, SpaceSpec>>,
    resolved: std::sync::Mutex<HashMap<String, u64>>,
    last: std::sync::Mutex<EndpointTiming>,
    reset_options: std::sync::atomic::AtomicBool,
}

fn locked<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The routes a request acts on, each of which must have been resolved on the connection it
/// goes over: the server keeps a route's state, which a lost connection may have lost.
fn routes_of(request: &ModelRequest) -> Vec<&str> {
    match request {
        ModelRequest::Predict(groups) => groups.iter().map(|g| g.route.as_str()).collect(),
        ModelRequest::Reset { route, .. }
        | ModelRequest::Release { route }
        | ModelRequest::ResetOptions { route, .. } => vec![route.as_str()],
        ModelRequest::Resolve(_) | ModelRequest::Describe => Vec::new(),
    }
}

impl Remote {
    async fn connection(&self) -> Result<Arc<ModelConnection>, Error> {
        rlmesh_session::transport::refuse_forked_child()
            .map_err(|err| Error::Runtime(err.to_string()))?;
        if let Some(open) = locked(&self.connection)
            .as_ref()
            .filter(|c| c.link.is_open())
        {
            return Ok(Arc::clone(open));
        }
        let policy = self.policy()?;
        let shared = super::link::shared(&self.address, self.timeout, &policy).await?;
        let mut held = locked(&self.connection);
        if held.as_ref().is_none_or(|c| !c.link.is_open()) {
            *held = Some(Arc::clone(&shared));
        }
        Ok(shared)
    }

    /// The pair policy its connection is dialled under, resolved on first use and kept, so a
    /// later change to the environment never moves this driver to another connection.
    fn policy(&self) -> Result<super::link::PairPolicy, Error> {
        let mut held = locked(&self.policy);
        if let Some(policy) = held.as_ref() {
            return Ok(policy.clone());
        }
        let policy = super::link::PairPolicy::resolve(
            locked(&self.suites).as_ref(),
            self.post_quantum_integrity
                .load(std::sync::atomic::Ordering::Relaxed),
        )
        .map_err(link_error)?;
        *held = Some(policy.clone());
        Ok(policy)
    }

    fn lost(&self, connection: &Arc<ModelConnection>) {
        if let Some(policy) = locked(&self.policy).clone() {
            super::link::forget(&self.address, &policy, connection);
        } else {
            connection.link.invalidate();
        }
        let mut held = locked(&self.connection);
        if held.as_ref().is_some_and(|c| Arc::ptr_eq(c, connection)) {
            held.take();
        }
    }

    async fn workflow_edition(&self) -> Result<Option<String>, Error> {
        let ModelReply::Described(envelope) = self.call(ModelRequest::Describe).await? else {
            return Err(Error::Protocol("a describe answered otherwise".into()));
        };
        envelope_workflow_edition(&envelope)
    }

    /// Sends `request`. A describe, which holds no state on the server, is sent once more on a
    /// fresh connection when the one it went over is lost; nothing else is.
    async fn call(&self, request: ModelRequest) -> Result<ModelReply, Error> {
        match self.call_once(request).await {
            Err(Lost::Describe(_)) => self
                .call_once(ModelRequest::Describe)
                .await
                .map_err(Lost::into_error),
            called => called.map_err(Lost::into_error),
        }
    }

    async fn call_once(&self, request: ModelRequest) -> Result<ModelReply, Lost> {
        let describe = matches!(request, ModelRequest::Describe);
        let predict = matches!(request, ModelRequest::Predict(_));
        let deadline = *locked(&self.deadline);
        let connection = self.connection().await?;
        let on = connection.link.id();
        if let ModelRequest::Release { route } = &request
            && locked(&self.resolved)
                .get(route)
                .is_some_and(|at| *at != on)
        {
            locked(&self.resolved).remove(route);
            return Ok(ModelReply::Done);
        }
        let stale = routes_of(&request)
            .into_iter()
            .find(|route| {
                locked(&self.resolved)
                    .get(*route)
                    .is_some_and(|at| *at != on)
            })
            .map(str::to_owned);
        if let Some(route) = stale {
            return Err(Lost::Other(Error::Connection(format!(
                "route {route:?} was resolved on a connection to the served model at {} that was \
                 lost, and the model may have lost its state: resolve the route again",
                rlmesh_session::address::redact(&self.address)
            ))));
        }
        let resolving = match &request {
            ModelRequest::Resolve(resolve) => Some(resolve.route.clone()),
            ModelRequest::Release { route } => {
                locked(&self.resolved).remove(route);
                None
            }
            _ => None,
        };
        let called = connection.link.call(request, Some(deadline)).await;
        let (reply, timing) = match called {
            Err(err @ GymError::Closed(_)) => {
                self.lost(&connection);
                let err = link_error(err);
                return Err(if describe {
                    Lost::Describe(err)
                } else {
                    Lost::Other(err)
                });
            }
            called => called.map_err(link_error)?,
        };
        if predict {
            *locked(&self.last) = timing.unwrap_or_default();
        }
        match reply {
            ModelReply::Fault(fault) => Err(Lost::Other(error_of(fault))),
            reply => {
                if let Some(route) = resolving {
                    locked(&self.resolved).insert(route, on);
                }
                Ok(reply)
            }
        }
    }

    async fn close(&self) {
        let connection = locked(&self.connection).take();
        if let Some(last) = connection.and_then(|c| Arc::try_unwrap(c).ok()) {
            last.close().await;
        }
    }
}

/// A failed call, and whether it was a describe on a connection found lost.
enum Lost {
    Describe(Error),
    Other(Error),
}

impl Lost {
    fn into_error(self) -> Error {
        match self {
            Self::Describe(err) | Self::Other(err) => err,
        }
    }
}

impl From<Error> for Lost {
    fn from(err: Error) -> Self {
        Self::Other(err)
    }
}

impl ServedModel {
    /// The model at the participant address `address`; connecting (dialling
    /// it and waiting for it to answer) waits up to `timeout` for it. Each request after that waits up to
    /// [`DEFAULT_TIMEOUT`](super::DEFAULT_TIMEOUT) for its answer, unless
    /// [`with_request_timeout`](Self::with_request_timeout) sets another bound.
    pub fn new(address: impl Into<String>, timeout: Duration) -> Self {
        Self {
            remote: Arc::new(Remote {
                address: address.into(),
                timeout,
                suites: std::sync::Mutex::default(),
                post_quantum_integrity: std::sync::atomic::AtomicBool::new(false),
                policy: std::sync::Mutex::default(),
                deadline: std::sync::Mutex::new(super::DEFAULT_TIMEOUT),
                connection: std::sync::Mutex::default(),
                spaces: std::sync::Mutex::default(),
                resolved: std::sync::Mutex::default(),
                last: std::sync::Mutex::default(),
                reset_options: std::sync::atomic::AtomicBool::new(false),
            }),
        }
    }

    /// Dials only under these crypto suites (`None`: as `RLMESH_PAIR_SUITES` names, else
    /// classical), and with `post_quantum_integrity`, even when every one has a post-quantum
    /// key exchange and payloads may be integrity-only. A connection this process already holds
    /// to the model is shared only by drivers with the same suites, least protection and
    /// override.
    #[must_use]
    pub fn with_suites(
        self,
        suites: Option<rlmesh_session::crypto::Suites>,
        post_quantum_integrity: bool,
    ) -> Self {
        *locked(&self.remote.suites) = suites;
        self.remote
            .post_quantum_integrity
            .store(post_quantum_integrity, std::sync::atomic::Ordering::Relaxed);
        self
    }

    /// Bounds each request to the model once connected (a predict, a route's
    /// resolve, reset or release, a describe) by `deadline`, apart from the
    /// connect's timeout: a model that has not answered by then fails the request
    /// with [`Error::Timeout`], which a retry may get past. A model or link that
    /// goes away fails it at once, with [`Error::Connection`].
    #[must_use]
    pub fn with_request_timeout(self, deadline: Duration) -> Self {
        *self
            .remote
            .deadline
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = deadline;
        self
    }

    /// The model's describe envelope (JSON; empty when it has none).
    pub async fn describe(&self) -> Result<String, Error> {
        match self.remote.call(ModelRequest::Describe).await? {
            ModelReply::Described(json) => Ok(json),
            other => Err(unexpected(&other)),
        }
    }

    /// The execution horizon the model at `address` runs at when a run names
    /// none, read once from its describe envelope over a connection of its
    /// own: the horizon its `load()` chose, else its spec's
    /// `timing.execution`, or `None` when it declares neither.
    pub async fn default_execution_horizon(
        address: &str,
        timeout: Duration,
    ) -> Result<Option<u32>, Error> {
        let probe = Self::new(address, timeout);
        let horizon = probe.execution_horizon().await;
        probe.remote.close().await;
        horizon
    }

    /// The execution horizon this model runs at when a run names none, read from its describe
    /// envelope ([`default_execution_horizon`](Self::default_execution_horizon)), over the
    /// connection its later requests share.
    pub async fn execution_horizon(&self) -> Result<Option<u32>, Error> {
        envelope_execution_horizon(&self.describe().await?)
    }

    /// Whether the model computes chunks of actions, from the corners its describe envelope
    /// lists; `None` when it lists none.
    pub(crate) async fn chunks(&self) -> Result<Option<bool>, Error> {
        envelope_chunks(&self.describe().await?)
    }
}

/// Whether a describe envelope's model computes chunks of actions (a `predict_chunk` or
/// `predict_chunk_batch` corner); `None` when it lists no corners, or an empty list: it has not
/// said.
pub(crate) fn envelope_chunks(envelope: &str) -> Result<Option<bool>, Error> {
    if envelope.trim().is_empty() {
        return Ok(None);
    }
    let envelope: serde_json::Value = serde_json::from_str(envelope)
        .map_err(|why| Error::Protocol(format!("model describe envelope: {why}")))?;
    Ok(envelope
        .get("corners")
        .and_then(serde_json::Value::as_array)
        .filter(|corners| !corners.is_empty())
        .map(|corners| {
            corners
                .iter()
                .filter_map(serde_json::Value::as_str)
                .any(|corner| corner == "predict_chunk" || corner == "predict_chunk_batch")
        }))
}

/// The workflow edition a describe envelope's runtime declares (`None`: it declares none).
pub(crate) fn envelope_workflow_edition(envelope: &str) -> Result<Option<String>, Error> {
    if envelope.trim().is_empty() {
        return Ok(None);
    }
    let envelope: serde_json::Value = serde_json::from_str(envelope)
        .map_err(|why| Error::Protocol(format!("model describe envelope: {why}")))?;
    Ok(envelope
        .pointer("/runtime/workflow_edition")
        .and_then(serde_json::Value::as_str)
        .filter(|edition| !edition.is_empty())
        .map(str::to_owned))
}

pub(crate) fn envelope_execution_horizon(envelope: &str) -> Result<Option<u32>, Error> {
    if envelope.trim().is_empty() {
        return Ok(None);
    }
    let envelope: serde_json::Value = serde_json::from_str(envelope)
        .map_err(|why| Error::Protocol(format!("model describe envelope: {why}")))?;
    let value = envelope
        .get("execution_horizon")
        .filter(|v| !v.is_null())
        .or_else(|| {
            envelope
                .pointer("/model_spec/timing/execution")
                .filter(|v| !v.is_null())
        });
    let Some(value) = value else {
        return Ok(None);
    };
    let horizon = value
        .as_u64()
        .and_then(|h| u32::try_from(h).ok())
        .ok_or_else(|| {
            Error::invalid_argument(format!("invalid model execution_horizon: {value}"))
        })?;
    super::super::super::run::resolve_execution_horizon(Some(horizon.into()), None, None, None)
        .map(Some)
}

fn unexpected(reply: &ModelReply) -> Error {
    Error::Protocol(format!("unexpected model reply: {reply:?}"))
}

fn group_of(observation: ModelObservation) -> ModelGroup {
    let episodes = |rows: Vec<EpisodeInfo>| -> Vec<rlmesh_session::wire::ModelEpisode> {
        rows.into_iter()
            .map(|e| rlmesh_session::wire::ModelEpisode {
                id: e.episode_id,
                seed: e.seed,
            })
            .collect()
    };
    ModelGroup {
        route: observation.route.env_id,
        episodes: episodes(observation.route.episodes),
        observation: observation.observation.unwrap_or_default(),
        history: observation
            .history
            .into_iter()
            .map(|frame| rlmesh_session::wire::ModelHistoryRow {
                observation: frame.observation.unwrap_or_default(),
                episodes: episodes(frame.episodes),
                step: frame.step,
            })
            .collect(),
        step: observation.step,
        starts: observation
            .starts
            .into_iter()
            .map(|(row, step)| rlmesh_session::wire::ModelChunkStart { row, step })
            .collect(),
    }
}

#[async_trait::async_trait]
impl ModelHandler for ServedModel {
    async fn predict(
        &mut self,
        observation: ModelObservation,
    ) -> crate::Result<Vec<rlmesh_spaces::SpaceValue>> {
        Ok(self.predict_chunked(observation).await?.actions)
    }

    async fn predict_chunked(
        &mut self,
        observation: ModelObservation,
    ) -> crate::Result<PredictFrames> {
        self.predict_grouped(vec![observation])
            .await
            .pop()
            .unwrap_or_else(|| Err(Error::model("no outcome for the predict")))
    }

    async fn predict_grouped(
        &mut self,
        observations: Vec<ModelObservation>,
    ) -> Vec<crate::Result<PredictFrames>> {
        let rows: Vec<(String, usize)> = observations
            .iter()
            .map(|o| (o.route.env_id.clone(), o.num_envs))
            .collect();
        let groups = observations.into_iter().map(group_of).collect();
        let outcomes = match self.remote.call(ModelRequest::Predict(groups)).await {
            Ok(ModelReply::Predicted(outcomes)) if outcomes.len() == rows.len() => outcomes,
            Ok(other) => {
                let error = unexpected(&other);
                return rows
                    .iter()
                    .map(|_| Err(Error::Protocol(error.to_string())))
                    .collect();
            }
            Err(error) => {
                return rows.iter().map(|_| Err(error.clone())).collect();
            }
        };
        let spaces = self
            .remote
            .spaces
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        outcomes
            .into_iter()
            .zip(rows)
            .map(|(outcome, (route, rows))| {
                let frames = outcome.map_err(error_of)?;
                let space = spaces
                    .get(&route)
                    .ok_or_else(|| Error::model(format!("route {route:?} was not resolved")))?;
                let mut frames = frames.into_iter().map(|leaves| {
                    rlmesh_spaces::leaves::decode_leaf_slab(&leaves, space, rows)
                        .map_err(|e| Error::model(e.to_string()))
                });
                let actions = frames
                    .next()
                    .ok_or_else(|| Error::model("the model returned no frames"))??;
                Ok(PredictFrames {
                    actions,
                    replay: frames.collect::<crate::Result<_>>()?,
                })
            })
            .collect()
    }

    fn held_state(&self) -> Option<crate::model::handler::HeldState> {
        let last = *self
            .remote
            .last
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some(crate::model::handler::HeldState {
            episodes: u64::from(last.held_episodes?),
            bytes: last.held_state_bytes.unwrap_or(0),
        })
    }

    fn take_adapter_ns(&mut self) -> u64 {
        self.remote
            .last
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .adapter_ns
            .take()
            .unwrap_or(0)
    }

    fn take_endpoint_timing(&mut self) -> Option<(Option<u64>, crate::timing::EndpointPhases)> {
        let timing = std::mem::take(
            &mut *self
                .remote
                .last
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        Some((
            timing.total_ns,
            crate::timing::EndpointPhases {
                decode_ns: timing.decode_ns.unwrap_or(0),
                user_ns: timing.user_ns.unwrap_or(0),
                encode_ns: timing.encode_ns.unwrap_or(0),
                queue_ns: timing.queue_ns.unwrap_or(0),
                in_flight: timing.in_flight.unwrap_or(0),
                preprocess_ns: timing.preprocess_ns.unwrap_or(0),
                lock_wait_ns: timing.lock_wait_ns.unwrap_or(0),
                forward_ns: timing.forward_ns.unwrap_or(0),
                rows: timing.rows.map_or(0, u64::from),
                ..crate::timing::EndpointPhases::default()
            },
        ))
    }

    fn route_setup(&self) -> Option<Arc<dyn ModelRouteSetup>> {
        Some(Arc::new(ServedRoutes(self.remote.clone())))
    }

    async fn on_close(&mut self) -> crate::Result<()> {
        self.remote.close().await;
        Ok(())
    }

    async fn workflow_edition(&mut self) -> crate::Result<Option<String>> {
        self.remote.workflow_edition().await
    }

    async fn reported_execution_horizon(&mut self) -> crate::Result<Option<u32>> {
        Ok(ServedModel::execution_horizon(self).await?)
    }

    async fn reported_chunks(&mut self) -> crate::Result<Option<bool>> {
        Ok(ServedModel::chunks(self).await?)
    }

    async fn takes_chunk_starts(&mut self) -> crate::Result<bool> {
        let connection = self.remote.connection().await?;
        Ok(connection
            .link
            .supports(rlmesh_session::wire::version::PAIR_MODEL_CHUNK_STARTS))
    }

    fn reset_options(&self) -> Option<Arc<dyn ModelResetOptions>> {
        self.remote
            .reset_options
            .load(std::sync::atomic::Ordering::Relaxed)
            .then(|| Arc::new(ServedRoutes(self.remote.clone())) as _)
    }
}

#[async_trait::async_trait]
impl ModelResetOptions for ServedRoutes {
    async fn reset_options(
        &self,
        episode: &EpisodeInfo,
        trial_index: Option<u64>,
    ) -> crate::Result<Option<rlmesh_spaces::MetaMap>> {
        let reply = self
            .0
            .call(ModelRequest::ResetOptions {
                route: episode.env_id.clone(),
                episode: rlmesh_session::wire::ModelEpisode {
                    id: episode.episode_id.clone(),
                    seed: episode.seed,
                },
                trial_index,
            })
            .await?;
        let ModelReply::Options(json) = reply else {
            return Err(unexpected(&reply));
        };
        crate::lockstep::meta_json::optional_from_json(&json).map_err(Error::Protocol)
    }
}

struct ServedRoutes(Arc<Remote>);

#[async_trait::async_trait]
impl ModelRouteSetup for ServedRoutes {
    async fn resolve_adapter(
        &self,
        env_id: &str,
        env_contract: &EnvContract,
        options: ResolveOptions,
    ) -> crate::Result<crate::model::handler::RouteNeeds> {
        // Read before the route is allocated, so a failed describe leaves nothing to release.
        let chunking = crate::clock::declared_env_chunk(env_contract).is_ok_and(|chunk| chunk > 1);
        let described = if chunking {
            match self.0.call(ModelRequest::Describe).await? {
                ModelReply::Described(json) => envelope_chunks(&json)?,
                other => return Err(unexpected(&other)),
            }
        } else {
            None
        };
        let reply = self
            .0
            .call(ModelRequest::Resolve(ModelResolve {
                route: env_id.to_string(),
                contract_json: crate::lockstep::map::contract_to_json(env_contract).to_string(),
                replan_every: options.execution_horizon,
                delivers_history: options.delivers_history,
                reads_advisories: true,
            }))
            .await?;
        let ModelReply::Resolved(resolved) = reply else {
            return Err(unexpected(&reply));
        };
        if resolved.reset_options {
            self.0
                .reset_options
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(space) = &env_contract.action_space {
            self.0
                .spaces
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(env_id.to_string(), space.clone());
        }
        let chunks = match resolved.native_chunk {
            Some(_) => Some(true),
            None => described,
        };
        Ok(crate::model::handler::RouteNeeds {
            chunks,
            native_chunk: resolved.native_chunk,
            history: resolved
                .history
                .map(|(keys, prunable)| crate::model::handler::HistoryNeeds { keys, prunable }),
            advisories: resolved
                .advisories
                .into_iter()
                .map(|(severity, message)| rlmesh_adapters::v1::Advisory {
                    severity: if severity == "info" {
                        rlmesh_adapters::v1::AdvisorySeverity::Info
                    } else {
                        rlmesh_adapters::v1::AdvisorySeverity::Caution
                    },
                    message,
                })
                .collect(),
        })
    }

    async fn reset_adapter(&self, env_id: &str, episode_ids: &[String]) -> crate::Result<()> {
        self.0
            .call(ModelRequest::Reset {
                route: env_id.to_string(),
                episode_ids: episode_ids.to_vec(),
            })
            .await
            .map(|_| ())
    }

    async fn release_adapter(&self, env_id: &str) -> crate::Result<()> {
        self.0
            .spaces
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(env_id);
        self.0
            .call(ModelRequest::Release {
                route: env_id.to_string(),
            })
            .await
            .map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::envelope_execution_horizon as read;

    #[test]
    fn served_timing_is_validated_and_loaded_timing_wins() {
        assert_eq!(read("").unwrap(), None);
        assert_eq!(read("{}").unwrap(), None);
        assert_eq!(
            read(r#"{"model_spec":{"timing":{"execution":2}}}"#).unwrap(),
            Some(2)
        );
        assert_eq!(
            read(r#"{"execution_horizon":3,"model_spec":{"timing":{"execution":2}}}"#).unwrap(),
            Some(3)
        );
        assert_eq!(
            read(r#"{"execution_horizon":null,"model_spec":{"timing":{"execution":2}}}"#).unwrap(),
            Some(2)
        );
        for bad in ["-1", "0", "1025", "4294967296", "1.5", r#""3""#] {
            assert!(read(&format!(r#"{{"execution_horizon":{bad}}}"#)).is_err());
        }
        assert!(read("broken").is_err());
    }

    #[test]
    fn a_describe_says_it_chunks_only_by_listing_its_corners() {
        use super::envelope_chunks as chunks;
        assert_eq!(chunks("").unwrap(), None, "blank: unknown");
        assert_eq!(chunks("{}").unwrap(), None, "no corners: unknown");
        assert_eq!(
            chunks(r#"{"corners":[]}"#).unwrap(),
            None,
            "empty corners: unknown"
        );
        assert_eq!(chunks(r#"{"corners":["predict"]}"#).unwrap(), Some(false));
        assert_eq!(
            chunks(r#"{"corners":["predict","predict_chunk"]}"#).unwrap(),
            Some(true)
        );
        assert_eq!(
            chunks(r#"{"corners":["predict_chunk_batch"]}"#).unwrap(),
            Some(true)
        );
    }
}
