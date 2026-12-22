//! The any-arity client core both clients wrap: connect, reset, step, render
//! and close over a [`Link`], and its teardown.

use std::sync::Arc;
use std::time::Duration;

use rlmesh_spaces::{MetaMap, MetaValue};
use tokio_util::sync::CancellationToken;

use super::episodes::Episodes;
use super::link::{Link, lockstep_error, spaces_of, wire_lane};
use super::{
    CLOSE_GRACE, RUNTIME_INFO_KEYS, RemoteEnvOptions, bounded, normalize_connect_address,
    normalize_timeout,
};
#[cfg(doc)]
use super::{RemoteEnv, RemoteVectorEnv};
use crate::drive::{CancelWatch, block_on_library, in_async_context, runtime};
use crate::env::types::{
    ResetRequest as VectorResetRequest, ResetResult as VectorResetResult,
    StepRequest as VectorStepRequest, StepResult as VectorStepResult,
};
use crate::env::wire::{validate_action_count, validate_count};
use crate::value::{meta_codec, space_codec};
use crate::{ConnectAddress, EnvironmentError, Error, InfoDict, Result, Value, binding::spaces};

/// How [`EnvClientCore::connect_with`] dials.
#[derive(Clone, Debug, Default)]
pub struct CoreConnect {
    /// Bound on the dial and handshake.
    pub connect_timeout: Option<Duration>,
    /// Default bound on each request; also `close`'s bound.
    pub request_timeout: Option<Duration>,
    /// The crypto suites the dial's handshake may run (`None`: as `RLMESH_PAIR_SUITES` names,
    /// else classical only).
    pub suites: Option<crate::PairSuites>,
    /// Dial even though every allowed suite has a post-quantum key exchange and integrity-only
    /// payloads are accepted, which such a key exchange does not protect.
    pub post_quantum_integrity: bool,
}

fn may_have_run(error: Error) -> Error {
    match error {
        Error::Timeout(after, None) => Error::Timeout(
            after,
            Some(
                "the env's answer. The step may have run, so reset the env before the next step"
                    .into(),
            ),
        ),
        Error::Connection(why) => Error::Connection(format!(
            "{why}. The step may have run, so reset the env before the next step, on a new \
             connection if this one is lost"
        )),
        other => other,
    }
}

fn join_error(error: crate::lockstep::GymError) -> Error {
    match error {
        crate::lockstep::GymError::Session(rlmesh_session::SessionError::Timeout(
            waited,
            waiting,
        )) => Error::Timeout(waited, Some(waiting)),
        other => lockstep_error(other),
    }
}

fn join_bound(connect_timeout: Duration) -> Duration {
    connect_timeout.saturating_sub((connect_timeout / 10).min(Duration::from_millis(250)))
}

/// The any-arity remote env client both [`RemoteEnv`] and
/// [`RemoteVectorEnv`] wrap, and the Python extension drives directly. It is
/// binding plumbing, exempt from semver.
pub struct EnvClientCore {
    inner: Link,
    env_contract: spaces::EnvContract,
    observation_space: Arc<spaces::SpaceSpec>,
    action_space: Arc<spaces::SpaceSpec>,
    num_envs: usize,
    env_id: String,
    episode_ids: Vec<String>,
    workflow_edition: String,
    request_timeout: Option<Duration>,
    closed: bool,
    /// The lanes that may be somewhere this client does not know: until a reset of theirs
    /// succeeds, unless the env is a robot no reset was tried on, and from each step until that
    /// step's outcome is known.
    unsettled: Vec<bool>,
    warned_shadowed_info_key: bool,
    runtime_info: bool,
    name: &'static str,
}

impl std::fmt::Debug for EnvClientCore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EnvClientCore")
            .field("address", &self.shown_address())
            .field("num_envs", &self.num_envs)
            .field("closed", &self.closed)
            .finish_non_exhaustive()
    }
}

impl EnvClientCore {
    /// Dial `address` and handshake, with no token, declaration or bounds.
    pub async fn connect(address: &str) -> Result<Self> {
        Self::connect_with(address, CoreConnect::default()).await
    }

    /// Dial `address` and handshake. A dial failure is the ConnectionError
    /// class and a refused handshake the ProtocolException class. A connect
    /// that runs out of time is the TimeoutError class, naming the address,
    /// `connect_timeout` and what it was waiting for: the session host at the
    /// address, the env or robot to declare its parts, or the session to arm
    /// for its lease. It never takes longer than `connect_timeout`.
    pub async fn connect_with(address: &str, options: CoreConnect) -> Result<Self> {
        rlmesh_session::transport::refuse_forked_child()
            .map_err(|err| Error::Runtime(err.to_string()))?;
        let parsed = ConnectAddress::env(address)?;
        let address = parsed.as_str();
        let address = address.as_str();
        let connect_timeout = normalize_timeout(options.connect_timeout);
        let dial = Self::dial(
            parsed,
            connect_timeout.map(join_bound),
            options.suites.clone(),
            options.post_quantum_integrity,
        );
        let mut core = match connect_timeout {
            Some(timeout) => match tokio::time::timeout(timeout, dial).await {
                Ok(Err(Error::Timeout(_, waited))) => Err(Error::Timeout(timeout, waited)),
                Ok(dialed) => dialed,
                Err(_) => Err(Error::Timeout(timeout, None)),
            },
            None => dial.await,
        }
        .map_err(|err| {
            crate::error::dial_failure(err, "an env", address, "is the EnvServer running?")
        })?;
        core.request_timeout = normalize_timeout(options.request_timeout);
        Ok(core)
    }

    async fn dial(
        address: ConnectAddress,
        join_within: Option<Duration>,
        suites: Option<crate::PairSuites>,
        post_quantum_integrity: bool,
    ) -> Result<Self> {
        let (inner, env_contract, spaces, num_envs, workflow_edition) = match address {
            ConnectAddress::Lockstep(address) => {
                let mut options = crate::lockstep::ConnectOptions {
                    suites,
                    post_quantum_integrity,
                    ..crate::lockstep::ConnectOptions::default()
                };
                if let Some(within) = join_within {
                    options.timeout = within;
                }
                let client = match crate::lockstep::connect_driver(&address, options)
                    .await
                    .map_err(join_error)?
                {
                    crate::lockstep::Driven::Gym(client) => client,
                    crate::lockstep::Driven::View(view) => {
                        return Ok(Self::of_view(view, address));
                    }
                };
                let info = client.info();
                let workflow_edition = info.workflow_edition.clone();
                let env_contract = info.contract.clone();
                let spaces = spaces_of(&env_contract)?;
                let num_envs = (env_contract.num_envs as usize).max(1);
                let link = Link::Lockstep {
                    client,
                    address,
                    episodes: Episodes::new(num_envs),
                };
                (link, env_contract, spaces, num_envs, workflow_edition)
            }
        };
        Ok(Self {
            inner,
            unsettled: vec![true; num_envs],
            env_contract,
            observation_space: spaces.0,
            action_space: spaces.1,
            num_envs,
            env_id: crate::mint_id(),
            episode_ids: vec![String::new(); num_envs],
            workflow_edition,
            request_timeout: None,
            closed: false,
            warned_shadowed_info_key: false,
            runtime_info: true,
            name: "the env client",
        })
    }

    fn of_view(view: crate::lockstep::GymView, address: String) -> Self {
        let (observation_space, action_space) = view.spaces();
        let robot = address.rsplit('/').next().unwrap_or_default().to_string();
        Self {
            // A reset may move a robot, so attaching to a running one does not ask for it.
            unsettled: vec![false],
            inner: Link::View {
                view: Arc::new(std::sync::Mutex::new(Some(Arc::new(view)))),
                address,
            },
            env_contract: spaces::EnvContract {
                id: robot,
                observation_space: Some(observation_space.clone()),
                action_space: Some(action_space.clone()),
                num_envs: 1,
                ..Default::default()
            },
            observation_space: Arc::new(observation_space),
            action_space: Arc::new(action_space),
            num_envs: 1,
            env_id: crate::mint_id(),
            episode_ids: vec![String::new()],
            workflow_edition: crate::editions::Edition::undeclared().name().to_string(),
            request_timeout: None,
            closed: false,
            warned_shadowed_info_key: false,
            runtime_info: true,
            name: "the env client",
        }
    }

    /// Refuse an endpoint with more than one env (`RemoteEnv`'s arity).
    pub fn require_single(&self) -> Result<()> {
        if self.num_envs != 1 {
            return Err(Error::invalid_argument(format!(
                "Endpoint {:?} serves {} environments. Use RemoteVectorEnv instead.",
                self.shown_address(),
                self.num_envs
            )));
        }
        Ok(())
    }

    /// Refuse an endpoint with fewer than two envs (`RemoteVectorEnv`'s
    /// arity).
    pub fn require_vector(&self) -> Result<()> {
        if self.num_envs < 2 {
            return Err(Error::invalid_argument(
                "RemoteVectorEnv requires an endpoint with num_envs >= 2",
            ));
        }
        Ok(())
    }

    /// The canonical connect string of the dialed endpoint.
    pub fn address(&self) -> &str {
        self.inner.address()
    }

    fn shown_address(&self) -> String {
        rlmesh_session::address::redact(self.address())
    }

    /// Whether the endpoint is a v2-native robot driven through its Gym
    /// view (not a served Gym env).
    pub fn drives_view(&self) -> bool {
        if let Link::View { .. } = self.inner {
            return true;
        }
        false
    }

    /// This connection's container id (UUIDv7).
    pub fn env_id(&self) -> &str {
        &self.env_id
    }

    /// The handshake's wire contract.
    pub fn env_contract(&self) -> &spaces::EnvContract {
        &self.env_contract
    }

    /// The wire observation space.
    pub fn observation_space(&self) -> &spaces::SpaceSpec {
        &self.observation_space
    }

    /// The wire action space.
    pub fn action_space(&self) -> &spaces::SpaceSpec {
        &self.action_space
    }

    /// Lanes the endpoint steps in lockstep.
    pub fn num_envs(&self) -> usize {
        self.num_envs
    }

    /// The request bound every call uses unless given its own.
    pub fn request_timeout(&self) -> Option<Duration> {
        self.request_timeout
    }

    /// Whether `close` ran.
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// The workflow edition the env declares (a robot view declares none: the
    /// oldest edition this build knows).
    pub fn workflow_edition(&self) -> &str {
        &self.workflow_edition
    }

    /// Leave `info` exactly as the env produced it, without the
    /// runtime-reserved keys (a Gymnasium face's `info`).
    pub fn without_runtime_info(&mut self) {
        self.runtime_info = false;
    }

    /// Name the client class closed-handle errors report.
    pub fn set_name(&mut self, name: &'static str) {
        self.name = name;
    }

    pub(super) fn check_open(&self) -> Result<()> {
        if self.closed {
            return Err(Error::Runtime(format!("{} is closed", self.name)));
        }
        rlmesh_session::transport::refuse_forked_child().map_err(|err| {
            let name = self.name;
            Error::Runtime(format!(
                "this {name} belongs to the process it was opened in. {err}"
            ))
        })
    }

    /// The last step's answer did not reach the caller, so the next step needs a reset first.
    pub fn lose_answer(&mut self) {
        self.unsettled.fill(true);
    }

    fn insert_runtime_info(&mut self, info: &mut MetaMap, key: &'static str, value: MetaValue) {
        if !self.runtime_info {
            return;
        }
        if !info.contains_key(key) {
            info.insert(key.to_string(), value);
            return;
        }
        if !self.warned_shadowed_info_key {
            self.warned_shadowed_info_key = true;
            tracing::warn!(
                address = %self.shown_address(),
                "env info key {key:?} shadows the runtime-reserved info key of the same \
                 name; keeping the env's value (reserved keys: {RUNTIME_INFO_KEYS:?}). \
                 Rename the env's key to read the runtime's value. Logged once per client."
            );
        }
    }

    fn episode_ids_value(&self) -> MetaValue {
        MetaValue::List(
            self.episode_ids
                .iter()
                .cloned()
                .map(MetaValue::String)
                .collect(),
        )
    }

    fn call_timeout(&self, timeout_ms: i64) -> Option<Duration> {
        match u64::try_from(timeout_ms) {
            Ok(ms) if ms > 0 => Some(Duration::from_millis(ms)),
            _ => self.request_timeout,
        }
    }

    /// Reset lanes (`env_indices` empty: all of them) and return the wire
    /// result: the observations of the lanes reset, in the order named; `info`
    /// carries every lane's `episode_ids`. A nonzero `timeout_ms` bounds
    /// this call instead of the client's request timeout.
    pub async fn reset(&mut self, req: VectorResetRequest) -> Result<VectorResetResult> {
        self.check_open()?;
        let timeout = self.call_timeout(req.timeout_ms);
        let env_indices = req
            .env_indices
            .into_iter()
            .map(|index| {
                u64::try_from(index)
                    .map_err(|_| {
                        Error::invalid_argument(format!(
                            "partial reset: env_index {index} must be a non-negative lane offset"
                        ))
                    })
                    .and_then(wire_lane)
            })
            .collect::<Result<Vec<u32>>>()?;
        self.reset_lanes(req.seeds, req.options, env_indices, timeout)
            .await
    }

    async fn reset_lanes(
        &mut self,
        seeds: Vec<i64>,
        options: Option<MetaMap>,
        env_indices: Vec<u32>,
        timeout: Option<Duration>,
    ) -> Result<VectorResetResult> {
        let lanes: Vec<usize> = if env_indices.is_empty() {
            (0..self.num_envs).collect()
        } else {
            env_indices.iter().map(|lane| *lane as usize).collect()
        };
        if let Some(lane) = lanes.iter().find(|lane| **lane >= self.num_envs) {
            return Err(Error::invalid_argument(format!(
                "partial reset: there is no lane {lane}, only 0 to {}",
                self.num_envs - 1
            )));
        }
        if !env_indices.is_empty() && !seeds.is_empty() && seeds.len() != lanes.len() {
            return Err(Error::invalid_argument(format!(
                "partial reset: {} lanes need one seed each, or none, not {}",
                lanes.len(),
                seeds.len()
            )));
        }
        let ids: Vec<String> = lanes.iter().map(|_| crate::mint_id()).collect();
        // Some of the lanes may restart even when the call fails.
        lanes.iter().for_each(|lane| self.unsettled[*lane] = true);
        let inner = &mut self.inner;
        let (observations, info) = bounded(
            timeout,
            inner.reset(env_indices, seeds, options, ids.clone(), timeout),
        )
        .await?;
        validate_count(&observations, lanes.len(), "observations")
            .map_err(|error| Error::Environment(EnvironmentError::from_wire(error)))?;
        for (lane, id) in lanes.into_iter().zip(ids) {
            self.episode_ids[lane] = id;
            self.unsettled[lane] = false;
        }
        let mut info = info.unwrap_or_default();
        let ids = self.episode_ids_value();
        self.insert_runtime_info(&mut info, "episode_ids", ids);
        Ok(VectorResetResult {
            observations,
            info: Some(info),
            episode_ids: self.episode_ids.clone(),
        })
    }

    /// Hands a one-lane env the next actions of its chunk before the first is stepped.
    pub async fn plan(&mut self, actions: Vec<spaces::SpaceValue>) -> Result<()> {
        self.check_open()?;
        let timeout = self.call_timeout(0);
        let inner = &mut self.inner;
        bounded(timeout, inner.plan(&actions, timeout)).await
    }

    /// Apply one action per lane and return the wire transition; `info`
    /// carries `episode_ids` and `completed_episodes`.
    ///
    /// Before this client's first reset of every lane (a robot needs none), after a reset that
    /// failed, and after a step whose outcome is unknown (it timed out, was cancelled, or its
    /// connection was lost), it fails with [`Error::Runtime`] until every lane concerned was reset.
    pub async fn step(&mut self, req: VectorStepRequest) -> Result<VectorStepResult> {
        self.check_open()?;
        let timeout = self.call_timeout(req.timeout_ms);
        validate_action_count(&req.actions, self.num_envs)
            .map_err(|error| Error::Environment(EnvironmentError::from_wire(error)))?;
        if self.unsettled.contains(&true) {
            return Err(Error::Runtime(format!(
                "{} needs a reset before it can step: it has not reset the env on this \
                 connection, its last reset did not succeed, or its last step may have run without \
                 its answer arriving",
                self.name
            )));
        }
        let pushed_ids = self.episode_ids.clone();
        let inner = &mut self.inner;
        let mut known = false;
        self.unsettled.fill(true);
        let stepped = bounded(
            timeout,
            inner.step(&req.actions, pushed_ids, timeout, &mut known),
        )
        .await;
        self.unsettled.fill(!known && stepped.is_err());
        let VectorStepResult {
            observations,
            rewards,
            terminated,
            truncated,
            info,
            completed_episodes,
            ..
        } = stepped.map_err(|err| {
            if self.unsettled.contains(&true) {
                may_have_run(err)
            } else {
                err
            }
        })?;

        let env_count = self.num_envs;
        for check in [
            validate_count(&observations, env_count, "observations"),
            validate_count(&terminated, env_count, "terminated values"),
            validate_count(&truncated, env_count, "truncated values"),
            validate_count(&rewards, env_count, "rewards values"),
        ] {
            check.map_err(|error| Error::Environment(EnvironmentError::from_wire(error)))?;
        }

        let mut info = info.unwrap_or_default();
        let ids = self.episode_ids_value();
        self.insert_runtime_info(&mut info, "episode_ids", ids);
        let completed = if self.drives_view() {
            usize::from(terminated[0] || truncated[0])
        } else if self.num_envs == 1 {
            // An episode a reset cut off carries the id that reset replaced.
            completed_episodes
                .iter()
                .filter(|ended| ended.episode_id == self.episode_ids[0])
                .count()
        } else {
            completed_episodes.len()
        };
        self.insert_runtime_info(
            &mut info,
            "completed_episodes",
            MetaValue::Int(i64::try_from(completed).unwrap_or(i64::MAX)),
        );

        let result = VectorStepResult {
            observations,
            rewards,
            terminated,
            truncated,
            info: Some(info),
            episode_ids: self.episode_ids.clone(),
            completed_episodes,
        };
        if self.env_contract.autoreset_mode != spaces::types::AutoresetMode::Disabled {
            for completed in &result.completed_episodes {
                if let Some(slot) = self.episode_ids.get_mut(completed.env_index as usize) {
                    *slot = crate::mint_id();
                }
            }
        }
        Ok(result)
    }

    /// Request a render frame of lane `env_index`: the PNG bytes, or `None`
    /// when the env has no frame.
    pub async fn render(&mut self, env_index: u64) -> Result<Option<Vec<u8>>> {
        self.check_open()?;
        let lane = wire_lane(env_index)?;
        let timeout = self.request_timeout;
        let inner = &mut self.inner;
        bounded(timeout, inner.render(lane, timeout)).await
    }

    /// Close this client's session (idempotent). Bounded by the request
    /// timeout, else a 5 s grace; on expiry or a lost connection it detaches
    /// locally. It always returns `Ok`.
    pub async fn close(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        // The connection is the parent's, and nothing here could wait for its end.
        if rlmesh_session::transport::refuse_forked_child().is_err() {
            return Ok(());
        }
        let bound = self.request_timeout.unwrap_or(CLOSE_GRACE);
        match &self.inner {
            Link::Lockstep { client, .. } => {
                if tokio::time::timeout(bound, client.close()).await.is_err() {
                    tracing::debug!("lockstep detach did not complete within {bound:?}");
                }
            }
            Link::View { view, .. } => {
                view.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take();
            }
        }
        Ok(())
    }

    pub(crate) async fn reset_values(
        &mut self,
        seeds: Vec<i64>,
        options: Option<&InfoDict>,
        env_indices: Vec<u32>,
    ) -> Result<(Vec<Value>, InfoDict)> {
        self.check_open()?;
        let options = options.map(meta_codec::metadata_to_wire).transpose()?;
        let timeout = self.request_timeout;
        let result = self
            .reset_lanes(seeds, options, env_indices, timeout)
            .await?;
        let lanes = result
            .observations
            .into_iter()
            .map(|lane| space_codec::value_from_space(&self.observation_space, lane))
            .collect::<Result<Vec<_>>>()?;
        Ok((
            lanes,
            meta_codec::metadata_from_wire(result.info.unwrap_or_default()),
        ))
    }

    #[allow(clippy::type_complexity)]
    pub(crate) async fn step_values(
        &mut self,
        actions: Vec<Value>,
    ) -> Result<(Vec<Value>, Vec<f64>, Vec<bool>, Vec<bool>, InfoDict)> {
        let actions = actions
            .iter()
            .map(|action| space_codec::value_to_space(&self.action_space, action))
            .collect::<Result<Vec<_>>>()?;
        let result = self
            .step(VectorStepRequest {
                actions,
                timeout_ms: 0,
            })
            .await?;
        let lanes = result
            .observations
            .into_iter()
            .map(|lane| space_codec::value_from_space(&self.observation_space, lane))
            .collect::<Result<Vec<_>>>()?;
        Ok((
            lanes,
            result.rewards,
            result.terminated,
            result.truncated,
            meta_codec::metadata_from_wire(result.info.unwrap_or_default()),
        ))
    }

    pub(crate) async fn render_value(&mut self, env_index: u64) -> Result<Option<Value>> {
        match self.render(env_index).await? {
            Some(png) => decode_render_png(&png).map(Some),
            None => Ok(None),
        }
    }
}

pub(crate) fn decode_render_frame(png: &[u8]) -> Result<(Vec<usize>, Vec<u8>)> {
    use image::{DynamicImage, ImageFormat};

    let image = image::load_from_memory_with_format(png, ImageFormat::Png)
        .map_err(|err| Error::Protocol(format!("render frame does not decode: {err}")))?;
    let (width, height) = (image.width() as usize, image.height() as usize);
    let (channels, raw) = match image {
        DynamicImage::ImageLuma8(buf) => (1usize, buf.into_raw()),
        DynamicImage::ImageRgb8(buf) => (3, buf.into_raw()),
        DynamicImage::ImageRgba8(buf) => (4, buf.into_raw()),
        other => (4, other.to_rgba8().into_raw()),
    };
    let shape = if channels == 1 {
        vec![height, width]
    } else {
        vec![height, width, channels]
    };
    Ok((shape, raw))
}

pub(crate) fn decode_render_png(png: &[u8]) -> Result<Value> {
    use crate::ext::TensorExt;
    let (shape, raw) = decode_render_frame(png)?;
    Ok(Value::Tensor(crate::Tensor::from_vec(
        raw,
        &shape,
        crate::DType::Uint8,
    )?))
}

pub(super) async fn connect_core(options: RemoteEnvOptions) -> Result<EnvClientCore> {
    let address = normalize_connect_address(options.address.as_deref())?;
    EnvClientCore::connect_with(
        &address,
        CoreConnect {
            connect_timeout: options.connect_timeout,
            request_timeout: options.request_timeout,
            suites: options.suites,
            post_quantum_integrity: options.post_quantum_integrity,
        },
    )
    .await
}

pub(super) async fn cancellable<T>(
    subscriptions: Vec<crate::ext::CancelSubscription>,
    future: impl std::future::Future<Output = Result<T>>,
) -> Result<T> {
    let driver = CancellationToken::new();
    let _watch = CancelWatch::from_subscriptions(subscriptions, driver.clone())?;
    let result = tokio::select! {
        biased;
        () = driver.cancelled() => Err(Error::Cancelled),
        out = future => out,
    };
    _watch.finish(result)
}

pub(super) fn teardown(mut core: Box<EnvClientCore>) {
    if core.is_closed() {
        return;
    }
    if in_async_context() {
        runtime().spawn(async move {
            if let Err(err) = core.close().await {
                tracing::warn!("closing a dropped remote env client failed: {err}");
            }
        });
    } else if let Err(err) = block_on_library(core.close()) {
        tracing::warn!("closing a dropped remote env client failed: {err}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::client::{RemoteEnv, RemoteVectorEnv, timeout_from_secs};

    #[test]
    fn remote_watch_keeps_a_firing_between_admission_and_first_poll() {
        let token = crate::ext::CancelToken::new();
        let subscriptions = vec![token.subscribe()];
        token.cancel();
        let result = block_on_library(cancellable(subscriptions, async {
            panic!("a fired admission must refuse before any I/O");
            #[allow(unreachable_code)]
            Ok(())
        }));
        assert_eq!(result, Err(Error::Cancelled));
        token.cancel();
        assert!(token.take());
    }

    #[test]
    fn timeouts_read_zero_as_none() {
        assert_eq!(normalize_timeout(Some(Duration::ZERO)), None);
        assert_eq!(timeout_from_secs(Some(0.0), "t").unwrap(), None);
        assert!(timeout_from_secs(Some(-1.0), "t").is_err());
        assert!(timeout_from_secs(Some(f64::NAN), "t").is_err());
    }

    #[test]
    fn lane_indices_above_u32_are_value_errors() {
        assert_eq!(wire_lane(7).unwrap(), 7);
        let err = wire_lane(u64::from(u32::MAX) + 1).unwrap_err();
        assert!(matches!(err, Error::InvalidArgument(_)), "{err:?}");
    }

    #[test]
    fn render_frames_decode_by_channel_count() {
        use image::{ColorType, ImageEncoder, codecs::png::PngEncoder};
        let png = |raw: &[u8], w, h, color: ColorType| {
            let mut out = Vec::new();
            PngEncoder::new(&mut out)
                .write_image(raw, w, h, color.into())
                .unwrap();
            out
        };
        let (shape, raw) =
            decode_render_frame(&png(&[1, 2, 3, 4, 5, 6], 2, 1, ColorType::Rgb8)).unwrap();
        assert_eq!((shape, raw), (vec![1, 2, 3], vec![1, 2, 3, 4, 5, 6]));
        let (shape, _) =
            decode_render_frame(&png(&[1, 2, 3, 4, 5, 6, 7, 8], 2, 1, ColorType::Rgba8)).unwrap();
        assert_eq!(shape, vec![1, 2, 4]);
        let (shape, _) = decode_render_frame(&png(&[1, 2, 3, 4], 2, 2, ColorType::L8)).unwrap();
        assert_eq!(shape, vec![2, 2]);
        let err = decode_render_frame(b"not a png").unwrap_err();
        assert!(matches!(err, Error::Protocol(_)), "{err:?}");
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn clients_are_send_and_sync() {
        assert_send_sync::<RemoteEnv>();
        assert_send_sync::<RemoteVectorEnv>();
        assert_send_sync::<EnvClientCore>();
    }
}
