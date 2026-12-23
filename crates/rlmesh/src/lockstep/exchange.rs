//! The lockstep exchange: one request, one reply, per step.
//!
//! ```text
//! driver ──LockstepStep{epoch, step, lanes, commands}──▶ env
//! driver ◀──LockstepReply{step, observations, reward, terminated, truncated, episode_ids}── env
//! ```
//!
//! The env side is a [`LockstepHandler`]. The driver reaches it through a [`LockstepLink`]: a
//! [`DirectLink`] (a function call) in the same process, otherwise a
//! [`PairLink`](crate::lockstep::PairLink) (a sealed request on the pair channel).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use rlmesh_session::wire::timing::ns;
use rlmesh_session::wire::{
    LockstepPlan, LockstepPlay, LockstepReply, LockstepReset, LockstepStep, LockstepTicks,
};
use tokio_util::sync::CancellationToken;

use crate::ErrorCode;
use crate::lockstep::error::{GymError, failure_from_json};

/// One lockstep request.
#[derive(Clone, Debug, PartialEq)]
pub enum Request {
    /// Reset lanes.
    Reset(LockstepReset),
    /// Step lanes: exactly one wrapped step.
    Step(LockstepStep),
}

impl Request {
    /// The lanes it names; empty is every lane.
    pub fn lanes(&self) -> &[u32] {
        match self {
            Self::Reset(reset) => &reset.lanes,
            Self::Step(step) => &step.lanes,
        }
    }
}

/// Where a play's ticks go as they are played: each call carries one or more consecutive ticks.
pub trait TickOut: Send {
    /// Sends `ticks` on.
    ///
    /// # Errors
    /// [`GymError::Closed`] once nobody reads them: the play stops before its next tick.
    fn send(&mut self, ticks: LockstepTicks) -> Result<(), GymError>;
}

pub(crate) fn no_play(what: &str) -> GymError {
    GymError::env(
        ErrorCode::Unsupported,
        format!("this env does not {what}"),
        false,
    )
}

/// The env side of the exchange.
#[async_trait]
pub trait LockstepHandler: Send + Sync + 'static {
    /// Answers one request.
    async fn handle(&self, request: Request) -> Result<LockstepReply, GymError>;

    /// Renders lane `lane`'s frame as PNG bytes; by default there is none.
    async fn render(&self, _lane: u32) -> Result<Option<Bytes>, GymError> {
        Ok(None)
    }

    /// Whether several lane-scoped requests may run at once (a lane
    /// endpoint, v1's `subset_step`).
    fn concurrent(&self) -> bool {
        false
    }

    /// Whether it plays chunks of ticks ([`Self::play`]).
    fn plays(&self) -> bool {
        false
    }

    /// Whether it hands an env that chunks itself its plans ([`Self::plan`]); the default is
    /// [`Self::plays`].
    fn plans(&self) -> bool {
        self.plays()
    }

    /// Plays `play`, sending its ticks to `out` as they are ready, and returns the last of them,
    /// whose `end` says how the play stopped. It checks `cancel` before each tick and never
    /// stops inside one. On a failure the ticks played before it have been sent.
    async fn play(
        &self,
        _play: LockstepPlay,
        _out: &mut (dyn TickOut + '_),
        _cancel: &CancellationToken,
    ) -> Result<LockstepTicks, GymError> {
        Err(no_play("play chunks"))
    }

    /// Hands the env the next actions of its chunk, before the first of them is stepped.
    async fn plan(&self, _plan: LockstepPlan) -> Result<(), GymError> {
        Err(no_play("take plans"))
    }
}

/// The driver side's way to the env.
#[async_trait]
pub trait LockstepLink: Send + Sync + 'static {
    /// Sends one request and waits for its reply.
    async fn call(
        &self,
        request: Request,
        timeout: Option<Duration>,
    ) -> Result<LockstepReply, GymError>;

    /// Asks the env for lane `lane`'s frame (PNG bytes).
    async fn render(&self, lane: u32, timeout: Option<Duration>)
    -> Result<Option<Bytes>, GymError>;

    /// Whether the env plays chunks of ticks.
    fn plays(&self) -> bool {
        false
    }

    /// Whether the env takes plans.
    fn plans(&self) -> bool {
        false
    }

    /// The most bytes one request may carry.
    fn request_limit(&self) -> u64 {
        rlmesh_session::channel::core::DEFAULT_MAX_MESSAGE_BYTES.into()
    }

    /// Sends `play`, hands each reply but the last to `out` as it arrives, and returns the last.
    /// Dropping the future cancels the play on the env, which stops before its next tick; the
    /// env runs nothing sent later until the play has stopped.
    async fn play(
        &self,
        _play: LockstepPlay,
        _out: &mut (dyn TickOut + '_),
    ) -> Result<LockstepTicks, GymError> {
        Err(no_play("play chunks"))
    }

    /// Hands the env the next actions of its chunk, up to `timeout`.
    async fn plan(&self, _plan: LockstepPlan, _timeout: Option<Duration>) -> Result<(), GymError> {
        Err(no_play("take plans"))
    }
}

pub(crate) async fn within<T>(
    timeout: Option<Duration>,
    future: impl std::future::Future<Output = Result<T, GymError>>,
) -> Result<T, GymError> {
    match timeout {
        Some(t) => tokio::time::timeout(t, future)
            .await
            .map_err(|_| GymError::Timeout(t))?,
        None => future.await,
    }
}

/// The same-process link: a function call, no serialisation. It holds
/// the handler weakly, so a client outliving the env's server fails as a
/// remote one would instead of stepping an env that stopped serving.
pub struct DirectLink {
    handler: Weak<dyn LockstepHandler>,
    /// The hold it calls under, when it has one: checked after any wait, before the handler.
    open: Option<Arc<AtomicBool>>,
}

/// How a direct call's handler work ended: `Err` when it panicked or was cancelled, which leaves
/// its lanes in an unknown state.
type Finished = futures::future::Shared<futures::future::BoxFuture<'static, Result<(), String>>>;

/// The lanes of one direct call's handler work (empty: every lane) on one handler, registered
/// before the work starts and kept until it ends: a later call on any of those lanes, through
/// any link to the handler, waits for it.
struct Barrier {
    id: u64,
    handler: Weak<dyn LockstepHandler>,
    lanes: Vec<u32>,
    finished: Finished,
}

static BARRIERS: std::sync::Mutex<Vec<Barrier>> = std::sync::Mutex::new(Vec::new());
static BARRIER_IDS: AtomicU64 = AtomicU64::new(0);

fn barriers() -> std::sync::MutexGuard<'static, Vec<Barrier>> {
    BARRIERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn overlap(a: &[u32], b: &[u32]) -> bool {
    a.is_empty() || b.is_empty() || a.iter().any(|lane| b.contains(lane))
}

fn panicked(why: String) -> GymError {
    GymError::Closed(format!(
        "an earlier call on these lanes panicked or was cancelled before it ended ({why}), so \
         their state is unknown: serve the env again"
    ))
}

fn panic_text(panic: &(dyn std::any::Any + Send)) -> String {
    let text = panic
        .downcast_ref::<&str>()
        .map(|text| (*text).to_string())
        .or_else(|| panic.downcast_ref::<String>().cloned())
        .unwrap_or_default();
    format!("it panicked: {text}")
}

/// Ends a barrier: `Ok` removes it; a panic, or work dropped unfinished, leaves it failing every
/// later call on its lanes.
struct Done {
    id: u64,
    tx: Option<tokio::sync::oneshot::Sender<Result<(), String>>>,
}

impl Done {
    fn finish(mut self, result: Result<(), String>) {
        if result.is_ok() {
            let id = self.id;
            barriers().retain(|barrier| barrier.id != id);
        }
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(result);
        }
    }
}

impl Drop for Done {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(Err("it was cancelled".into()));
        }
    }
}

/// Handler work admitted on its lanes, its barrier registered, not started.
struct Admitted<T> {
    work: futures::future::BoxFuture<'static, Result<T, GymError>>,
    done: Done,
}

impl<T: Send + 'static> Admitted<T> {
    /// Runs the work on the caller's task. A caller that leaves before it ends hands it to a
    /// task of its own, which runs it to its end before the barrier ends, so no later call on
    /// its lanes overtakes it.
    async fn inline(self) -> Result<T, GymError> {
        Inline(Some(self)).await
    }

    /// Runs the work on a task of its own, for work that outlives its caller's interest.
    fn spawned(self) -> tokio::sync::oneshot::Receiver<Result<T, GymError>> {
        let (tx, rx) = tokio::sync::oneshot::channel();
        tokio::spawn(async move {
            let result = self.alone().await;
            let _ = tx.send(result);
        });
        rx
    }

    async fn alone(self) -> Result<T, GymError> {
        let Self { work, done } = self;
        match futures::FutureExt::catch_unwind(std::panic::AssertUnwindSafe(work)).await {
            Ok(result) => {
                done.finish(Ok(()));
                result
            }
            Err(panic) => {
                let why = panic_text(panic.as_ref());
                done.finish(Err(why.clone()));
                Err(panicked(why))
            }
        }
    }
}

struct Inline<T: Send + 'static>(Option<Admitted<T>>);

impl<T: Send + 'static> std::future::Future for Inline<T> {
    type Output = Result<T, GymError>;

    fn poll(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        let admitted = self.0.as_mut().expect("polled after it ended");
        let polled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            admitted.work.as_mut().poll(cx)
        }));
        let result = match polled {
            Ok(std::task::Poll::Pending) => return std::task::Poll::Pending,
            Ok(std::task::Poll::Ready(result)) => Ok(result),
            Err(panic) => Err(panic_text(panic.as_ref())),
        };
        let Admitted { done, .. } = self.0.take().expect("polled after it ended");
        std::task::Poll::Ready(match result {
            Ok(result) => {
                done.finish(Ok(()));
                result
            }
            Err(why) => {
                done.finish(Err(why.clone()));
                Err(panicked(why))
            }
        })
    }
}

impl<T: Send + 'static> Drop for Inline<T> {
    fn drop(&mut self) {
        if let Some(admitted) = self.0.take()
            && let Ok(runtime) = tokio::runtime::Handle::try_current()
        {
            runtime.spawn(async move { drop(admitted.alone().await) });
        }
    }
}

impl DirectLink {
    /// A link to `handler`.
    pub fn new(handler: Weak<dyn LockstepHandler>) -> Self {
        Self {
            handler,
            open: None,
        }
    }

    /// A link to `handler` under a hold that ends when `open` goes false.
    pub fn held(handler: Weak<dyn LockstepHandler>, open: Arc<AtomicBool>) -> Self {
        Self {
            handler,
            open: Some(open),
        }
    }

    fn handler(&self) -> Result<Arc<dyn LockstepHandler>, GymError> {
        self.handler.upgrade().ok_or_else(|| GymError::Stopped)
    }

    /// Admits `work` on the handler once no earlier call on a lane of `lanes` is running,
    /// registering its barrier on those lanes in the same step as the check.
    async fn admit<T, W>(&self, lanes: &[u32], work: W) -> Result<Admitted<T>, GymError>
    where
        T: Send + 'static,
        W: FnOnce(
            Arc<dyn LockstepHandler>,
        ) -> futures::future::BoxFuture<'static, Result<T, GymError>>,
    {
        let mut work = Some(work);
        loop {
            let waits: Vec<Finished> = {
                let mut all = barriers();
                all.retain(|barrier| {
                    barrier.handler.strong_count() > 0
                        && !matches!(barrier.finished.peek(), Some(Ok(())))
                });
                let waits: Vec<Finished> = all
                    .iter()
                    .filter(|barrier| {
                        Weak::ptr_eq(&barrier.handler, &self.handler)
                            && overlap(&barrier.lanes, lanes)
                    })
                    .map(|barrier| barrier.finished.clone())
                    .collect();
                if waits.is_empty() {
                    if self
                        .open
                        .as_ref()
                        .is_some_and(|open| !open.load(Ordering::Acquire))
                    {
                        return Err(GymError::Closed(
                            "this driver's hold on the env ended".into(),
                        ));
                    }
                    let handler = self.handler()?;
                    let (tx, rx) = tokio::sync::oneshot::channel();
                    let finished: futures::future::BoxFuture<'static, Result<(), String>> =
                        Box::pin(async move {
                            rx.await
                                .unwrap_or_else(|_| Err("it ended without a word".into()))
                        });
                    let id = BARRIER_IDS.fetch_add(1, Ordering::Relaxed);
                    all.push(Barrier {
                        id,
                        handler: self.handler.clone(),
                        lanes: lanes.to_vec(),
                        finished: futures::FutureExt::shared(finished),
                    });
                    return Ok(Admitted {
                        work: (work.take().expect("work runs once"))(handler),
                        done: Done { id, tx: Some(tx) },
                    });
                }
                waits
            };
            for finished in waits {
                finished.await.map_err(panicked)?;
            }
        }
    }

    /// The result of spawned work.
    async fn result<T>(
        rx: tokio::sync::oneshot::Receiver<Result<T, GymError>>,
    ) -> Result<T, GymError> {
        rx.await
            .map_err(|_| panicked("the call's task ended without an answer".into()))?
    }
}

struct ChannelOut(tokio::sync::mpsc::UnboundedSender<LockstepTicks>);

impl TickOut for ChannelOut {
    fn send(&mut self, ticks: LockstepTicks) -> Result<(), GymError> {
        self.0
            .send(ticks)
            .map_err(|_| GymError::Closed("nobody reads the play".into()))
    }
}

#[async_trait]
impl LockstepLink for DirectLink {
    async fn call(
        &self,
        request: Request,
        timeout: Option<Duration>,
    ) -> Result<LockstepReply, GymError> {
        let lanes = request.lanes().to_vec();
        within(timeout, async {
            self.admit(&lanes, move |handler| {
                Box::pin(async move { handler.handle(request).await })
            })
            .await?
            .inline()
            .await
        })
        .await
    }

    async fn render(
        &self,
        lane: u32,
        timeout: Option<Duration>,
    ) -> Result<Option<Bytes>, GymError> {
        within(timeout, async {
            self.admit(&[lane], move |handler| {
                Box::pin(async move { handler.render(lane).await })
            })
            .await?
            .inline()
            .await
        })
        .await
    }

    fn plays(&self) -> bool {
        self.handler
            .upgrade()
            .is_some_and(|handler| handler.plays())
    }

    fn plans(&self) -> bool {
        self.handler
            .upgrade()
            .is_some_and(|handler| handler.plans())
    }

    async fn play(
        &self,
        play: LockstepPlay,
        out: &mut (dyn TickOut + '_),
    ) -> Result<LockstepTicks, GymError> {
        let cancel = CancellationToken::new();
        let _cancel_on_drop = cancel.clone().drop_guard();
        let (tx, mut ticks) = tokio::sync::mpsc::unbounded_channel();
        let lanes = play.lanes.clone();
        let stop = cancel.clone();
        let rx = self
            .admit(&lanes, move |handler| {
                Box::pin(async move { handler.play(play, &mut ChannelOut(tx), &stop).await })
            })
            .await?
            .spawned();
        while let Some(batch) = ticks.recv().await {
            out.send(batch)?;
        }
        Self::result(rx).await
    }

    async fn plan(&self, plan: LockstepPlan, timeout: Option<Duration>) -> Result<(), GymError> {
        let lanes = plan.lanes.clone();
        within(timeout, async {
            self.admit(&lanes, move |handler| {
                Box::pin(async move { handler.plan(plan).await })
            })
            .await?
            .inline()
            .await
        })
        .await
    }
}

/// How long a lockstep query waits when the request sets no deadline.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(600);

pub(crate) fn failure(json: &[u8], robot: &ParticipantId) -> Option<GymError> {
    let failure = failure_from_json(json).filter(|f| !f.message.is_empty())?;
    let stopped = GymError::Stopped.to_failure();
    let stopped = (failure.code, &failure.message) == (stopped.code, &stopped.message);
    Some(match stopped {
        true => GymError::Closed(format!(
            "the served env '{robot}' went away before it answered: its server was told to stop"
        )),
        false => GymError::Env(failure),
    })
}

pub(crate) async fn timed(
    handled: impl std::future::Future<Output = Result<LockstepReply, GymError>>,
    arrived: std::time::Instant,
) -> Result<LockstepReply, GymError> {
    let called = std::time::Instant::now();
    let mut reply = handled.await?;
    let call = called.elapsed();
    let timing = reply.timing.get_or_insert_default();
    if timing.user_ns.is_none() {
        timing.user_ns = ns(call);
    }
    timing.total_ns = ns(arrived.elapsed());
    Ok(reply)
}

#[cfg(test)]
mod tests;
