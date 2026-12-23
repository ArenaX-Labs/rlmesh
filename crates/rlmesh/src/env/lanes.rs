//! [`LaneEnv`]: N independent scalar [`Env`]s, one actor thread each.
//!
//! The instances are the lanes of one `num_envs = N` endpoint. Each lane's thread owns its env
//! and runs its jobs in order, so a lane's reset and step always run on the same OS thread
//! (as OSMesa and Vulkan contexts expect), and lanes run concurrently with no shared lock.
//! `N = 1` is the ordinary scalar server.

use std::collections::BTreeMap;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use tokio::sync::oneshot;

use super::traits::Env;
use crate::binding::spaces::{self, CloseRequest, MetaMap, MetaValue, RenderRequest, RenderResult};
use crate::timing::{EndpointPhases, elapsed_ns};

pub(super) type LaneReply<T> = Result<(T, EndpointPhases), spaces::EnvRuntimeError>;

enum Job {
    Reset(
        spaces::request::ResetRequest,
        oneshot::Sender<LaneReply<spaces::request::ResetResult>>,
    ),
    Step(
        spaces::request::StepRequest,
        oneshot::Sender<LaneReply<spaces::request::StepResult>>,
    ),
    Render(RenderRequest, oneshot::Sender<LaneReply<RenderResult>>),
    Plan(Vec<spaces::SpaceValue>, oneshot::Sender<LaneReply<()>>),
    Close(
        CloseRequest,
        oneshot::Sender<LaneReply<spaces::request::CloseResult>>,
    ),
}

struct Envelope {
    job: Job,
    /// Whether its call names no other lane. One that does is a single step of all of them.
    alone: bool,
    enqueued: Instant,
}

type Stop = std::sync::Arc<std::sync::OnceLock<tokio_util::sync::CancellationToken>>;

const LANE_JOIN_GRACE: Duration = Duration::from_secs(5);

const LANE_JOIN_POLL: Duration = Duration::from_millis(1);

pub(super) type JoinThreads = std::sync::Arc<std::sync::Mutex<Vec<std::thread::JoinHandle<()>>>>;

struct LaneActor {
    tx: mpsc::Sender<Envelope>,
    thread: std::thread::JoinHandle<()>,
}

/// N scalar environments served as the lanes of one vector endpoint.
pub struct LaneEnv {
    lanes: Vec<LaneActor>,
    abandoned: Option<JoinThreads>,
    join_grace: Duration,
    observation_space: spaces::SpaceSpec,
    action_space: spaces::SpaceSpec,
    env_contract: spaces::EnvContract,
    stop: Stop,
}

impl LaneEnv {
    /// Host `envs` as lanes `0..envs.len()`, each on its own thread. Spaces
    /// and the contract are served from lane 0, so every lane must carry the
    /// same contract (spaces, metadata, tags).
    ///
    /// # Errors
    /// [`EnvRuntimeError::Runtime`](spaces::EnvRuntimeError::Runtime) when a lane's
    /// contract differs from lane 0's.
    ///
    /// # Panics
    /// Panics on an empty `envs`.
    pub fn new<E: Env + 'static>(envs: Vec<E>) -> Result<Self, spaces::EnvRuntimeError> {
        let first = envs.first().expect("LaneEnv needs at least one lane");
        let observation_space = first.observation_space().clone();
        let action_space = first.action_space().clone();
        let mut env_contract = first.env_contract().clone();
        for (index, env) in envs.iter().enumerate().skip(1) {
            if env.env_contract() != &env_contract {
                return Err(spaces::EnvRuntimeError::Runtime(format!(
                    "lane {index} disagrees with lane 0 on the env contract (spaces, metadata, \
                     tags): every lane of one endpoint must be the same make()"
                )));
            }
        }
        env_contract.autoreset_mode = spaces::types::AutoresetMode::Disabled;
        let stop = Stop::default();
        let lanes = envs
            .into_iter()
            .enumerate()
            .map(|(index, env)| LaneActor::spawn(index, env, Stop::clone(&stop)))
            .collect();
        Ok(Self {
            lanes,
            abandoned: None,
            join_grace: LANE_JOIN_GRACE,
            observation_space,
            action_space,
            env_contract,
            stop,
        })
    }

    pub(super) fn stopped_by(&self, stop: tokio_util::sync::CancellationToken) {
        let _ = self.stop.set(stop);
    }

    pub(crate) fn track_abandoned(&mut self, threads: JoinThreads) {
        self.abandoned = Some(threads);
    }

    #[cfg(test)]
    fn with_join_grace(mut self, grace: Duration) -> Self {
        self.join_grace = grace;
        self
    }

    /// The lane count (the endpoint's vector width).
    pub fn num_envs(&self) -> usize {
        self.lanes.len()
    }

    /// One lane's observation space.
    pub fn observation_space(&self) -> &spaces::SpaceSpec {
        &self.observation_space
    }

    /// One lane's action space.
    pub fn action_space(&self) -> &spaces::SpaceSpec {
        &self.action_space
    }

    /// One lane's contract (spaces, id, render mode, metadata).
    pub fn env_contract(&self) -> &spaces::EnvContract {
        &self.env_contract
    }

    fn lane(&self, index: usize) -> Result<&LaneActor, spaces::EnvRuntimeError> {
        self.lanes.get(index).ok_or_else(|| {
            spaces::EnvRuntimeError::Runtime(format!(
                "lane {index} out of range for {} lanes",
                self.lanes.len()
            ))
        })
    }

    /// Reset one lane.
    pub async fn reset(
        &self,
        lane: usize,
        req: spaces::request::ResetRequest,
        alone: bool,
    ) -> LaneReply<spaces::request::ResetResult> {
        let (tx, rx) = oneshot::channel();
        self.lane(lane)?.send(Job::Reset(req, tx), lane, alone)?;
        await_reply(rx, lane).await
    }

    /// Step one lane.
    pub async fn step(
        &self,
        lane: usize,
        req: spaces::request::StepRequest,
        alone: bool,
    ) -> LaneReply<spaces::request::StepResult> {
        let (tx, rx) = oneshot::channel();
        self.lane(lane)?.send(Job::Step(req, tx), lane, alone)?;
        await_reply(rx, lane).await
    }

    /// Hand one lane the next actions of its chunk.
    pub async fn plan(
        &self,
        lane: usize,
        actions: Vec<spaces::SpaceValue>,
        alone: bool,
    ) -> LaneReply<()> {
        let (tx, rx) = oneshot::channel();
        self.lane(lane)?.send(Job::Plan(actions, tx), lane, alone)?;
        await_reply(rx, lane).await
    }

    /// Render one lane.
    pub async fn render(&self, lane: usize, req: RenderRequest) -> LaneReply<RenderResult> {
        let (tx, rx) = oneshot::channel();
        self.lane(lane)?.send(Job::Render(req, tx), lane, false)?;
        await_reply(rx, lane).await
    }

    /// Close every lane, side by side: the first failure in lane order, once all have closed.
    pub async fn close(&self, req: CloseRequest) -> Result<(), spaces::EnvRuntimeError> {
        let closing = self.lanes.iter().enumerate().map(|(lane, actor)| {
            let (tx, rx) = oneshot::channel();
            let sent = actor.send(Job::Close(req.clone(), tx), lane, false);
            async move {
                sent?;
                await_reply(rx, lane).await.map(drop)
            }
        });
        let mut first = Ok(());
        for closed in futures::future::join_all(closing).await {
            if let (Err(_), Err(also)) = (&first, &closed) {
                tracing::warn!("another copy failed to close: {also}");
            }
            first = first.and(closed);
        }
        first
    }
}

impl Drop for LaneEnv {
    fn drop(&mut self) {
        let (senders, threads): (Vec<_>, Vec<_>) = self
            .lanes
            .drain(..)
            .map(|LaneActor { tx, thread }| (tx, thread))
            .unzip();
        // Close every mailbox first so lanes wind down concurrently; the bounded join ensures each env is dropped
        // before this returns (an unjoined lane dropping a Python env after interpreter finalization is a crash).
        drop(senders);
        let deadline = Instant::now() + self.join_grace;
        for thread in threads {
            if thread.thread().id() == std::thread::current().id() {
                continue;
            }
            while !thread.is_finished() && Instant::now() < deadline {
                std::thread::sleep(LANE_JOIN_POLL);
            }
            if thread.is_finished() {
                let _ = thread.join();
            } else if let Some(abandoned) = &self.abandoned {
                abandoned
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(thread);
            }
        }
    }
}

impl LaneActor {
    fn spawn<E: Env + 'static>(index: usize, mut env: E, stop: Stop) -> Self {
        let (tx, rx) = mpsc::channel::<Envelope>();
        let thread = std::thread::Builder::new()
            .name(format!("rlmesh-lane-{index}"))
            .spawn(move || {
                let runtime = tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(1)
                    .enable_all()
                    .build()
                    .expect("lane runtime");
                // The env's calls run outside any `block_on`: a callback may block, start another runtime or
                // block in place (Zenoh dropping a session), none of which a runtime context allows.
                let _handle = runtime.enter();
                for Envelope {
                    job,
                    alone,
                    enqueued,
                } in rx
                {
                    let stopped = alone && stop.get().is_some_and(|stop| stop.is_cancelled());
                    let queue_ns = elapsed_ns(enqueued);
                    let stamp = |env: &mut E| {
                        let mut phases = env.take_last_phases();
                        phases.queue_ns = queue_ns;
                        phases
                    };
                    match job {
                        Job::Reset(_, reply) if stopped => {
                            let _ = reply.send(Err(stopped_serving()));
                        }
                        Job::Reset(req, reply) => {
                            let result = futures::executor::block_on(env.reset(req));
                            let phases = stamp(&mut env);
                            let _ = reply.send(result.map(|ok| (ok, phases)));
                        }
                        Job::Step(_, reply) if stopped => {
                            let _ = reply.send(Err(stopped_serving()));
                        }
                        Job::Step(req, reply) => {
                            let result = futures::executor::block_on(env.step(req));
                            let phases = stamp(&mut env);
                            let _ = reply.send(result.map(|ok| (ok, phases)));
                        }
                        Job::Render(req, reply) => {
                            let result = futures::executor::block_on(env.render(req));
                            let phases = stamp(&mut env);
                            let _ = reply.send(result.map(|ok| (ok, phases)));
                        }
                        Job::Plan(_, reply) if stopped => {
                            let _ = reply.send(Err(stopped_serving()));
                        }
                        Job::Plan(actions, reply) => {
                            let result = futures::executor::block_on(env.plan(actions));
                            let phases = stamp(&mut env);
                            let _ = reply.send(result.map(|ok| (ok, phases)));
                        }
                        Job::Close(req, reply) => {
                            let result = futures::executor::block_on(env.close(req));
                            let phases = stamp(&mut env);
                            let _ = reply.send(result.map(|ok| (ok, phases)));
                        }
                    }
                }
            })
            .expect("spawn lane thread");
        Self { tx, thread }
    }

    fn send(&self, job: Job, lane: usize, alone: bool) -> Result<(), spaces::EnvRuntimeError> {
        self.tx
            .send(Envelope {
                job,
                alone,
                enqueued: Instant::now(),
            })
            .map_err(|_| {
                spaces::EnvRuntimeError::Runtime(format!("lane {lane} is no longer running"))
            })
    }
}

fn stopped_serving() -> spaces::EnvRuntimeError {
    spaces::EnvRuntimeError::Runtime(crate::lockstep::GymError::Stopped.to_string())
}

async fn await_reply<T>(rx: oneshot::Receiver<LaneReply<T>>, lane: usize) -> LaneReply<T> {
    rx.await.unwrap_or_else(|_| {
        Err(spaces::EnvRuntimeError::Runtime(format!(
            "lane {lane} stopped before answering (its thread panicked?)"
        )))
    })
}

pub(super) fn batch_infos(infos: Vec<Option<MetaMap>>, done: Option<&[bool]>) -> Option<MetaMap> {
    if infos.len() == 1 {
        return infos.into_iter().next().flatten();
    }
    if infos.iter().all(Option::is_none) {
        return None;
    }
    let mask = done.map_or_else(|| vec![true; infos.len()], <[bool]>::to_vec);
    let mut batched = BTreeMap::new();
    batched.insert(
        "final_info".to_string(),
        MetaValue::List(
            infos
                .into_iter()
                .map(|info| MetaValue::Map(info.unwrap_or_default()))
                .collect(),
        ),
    );
    batched.insert(
        "_final_info".to_string(),
        MetaValue::List(mask.into_iter().map(MetaValue::Bool).collect()),
    );
    Some(batched)
}

pub(super) fn fold_phases(lane_phases: Vec<EndpointPhases>) -> EndpointPhases {
    if lane_phases.len() == 1 {
        return lane_phases.into_iter().next().unwrap_or_default();
    }
    let mut folded = EndpointPhases::default();
    let mut min_user = u64::MAX;
    let mut max_user = 0;
    for phases in &lane_phases {
        folded.decode_ns += phases.decode_ns;
        folded.user_ns += phases.user_ns;
        folded.encode_ns += phases.encode_ns;
        folded.queue_ns = folded.queue_ns.max(phases.queue_ns);
        min_user = min_user.min(phases.user_ns);
        max_user = max_user.max(phases.user_ns);
    }
    if !lane_phases.is_empty() && max_user > 0 {
        folded.lane_skew_ns = Some(max_user.saturating_sub(min_user));
    }
    folded
}

#[cfg(test)]
mod tests;
