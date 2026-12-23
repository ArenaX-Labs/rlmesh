use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use rlmesh_session::wire::timing::ns;
use rlmesh_session::wire::{
    LockstepPlan, LockstepPlay, LockstepReply, LockstepReset, LockstepStep, LockstepTicks,
    ParticipantId,
};
use tokio_util::sync::CancellationToken;

use crate::ErrorCode;
use crate::lockstep::error::{GymError, WENT_AWAY, failure_from_json};

#[derive(Clone, Debug, PartialEq)]
pub enum Request {
    Reset(LockstepReset),
    Step(LockstepStep),
}

impl Request {
    /// Empty is every lane.
    pub fn lanes(&self) -> &[u32] {
        match self {
            Self::Reset(reset) => &reset.lanes,
            Self::Step(step) => &step.lanes,
        }
    }
}

pub trait TickOut: Send {
    /// An error once nobody reads the ticks: the play stops before its next one.
    fn send(&mut self, ticks: LockstepTicks) -> Result<(), GymError>;
}

pub(crate) fn no_play(what: &str) -> GymError {
    GymError::env(
        ErrorCode::Unsupported,
        format!("this env does not {what}"),
        false,
    )
}

#[async_trait]
pub trait LockstepHandler: Send + Sync + 'static {
    async fn handle(&self, request: Request) -> Result<LockstepReply, GymError>;

    async fn render(&self, _lane: u32) -> Result<Option<Bytes>, GymError> {
        Ok(None)
    }

    fn concurrent(&self) -> bool {
        false
    }

    fn plays(&self) -> bool {
        false
    }

    fn plans(&self) -> bool {
        self.plays()
    }

    /// Checks `cancel` before each tick, never inside one. On a failure the ticks before it were
    /// sent.
    async fn play(
        &self,
        _play: LockstepPlay,
        _out: &mut (dyn TickOut + '_),
        _cancel: &CancellationToken,
    ) -> Result<LockstepTicks, GymError> {
        Err(no_play("play chunks"))
    }

    async fn plan(&self, _plan: LockstepPlan) -> Result<(), GymError> {
        Err(no_play("take plans"))
    }
}

#[async_trait]
pub trait LockstepLink: Send + Sync + 'static {
    async fn call(
        &self,
        request: Request,
        timeout: Option<Duration>,
    ) -> Result<LockstepReply, GymError>;

    async fn render(&self, lane: u32, timeout: Option<Duration>)
    -> Result<Option<Bytes>, GymError>;

    fn plays(&self) -> bool {
        false
    }

    fn plans(&self) -> bool {
        false
    }

    fn request_limit(&self) -> u64 {
        rlmesh_session::channel::core::DEFAULT_MAX_MESSAGE_BYTES.into()
    }

    /// Dropping the future cancels the play; the env runs nothing sent later until it has stopped.
    async fn play(
        &self,
        _play: LockstepPlay,
        _out: &mut (dyn TickOut + '_),
    ) -> Result<LockstepTicks, GymError> {
        Err(no_play("play chunks"))
    }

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

/// Weak, so a client that outlives the env's server fails as a remote one would.
pub struct DirectLink {
    handler: Weak<dyn LockstepHandler>,
    /// Checked after any wait, before the handler.
    open: Option<Arc<AtomicBool>>,
}

/// `Err` leaves the lanes in an unknown state.
type Finished = futures::future::Shared<futures::future::BoxFuture<'static, Result<(), String>>>;

/// Registered before the work starts and kept until it ends: a later call on one of its lanes
/// (empty: every lane), through any link, waits for it.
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

pub(crate) fn panic_text(panic: &(dyn std::any::Any + Send)) -> String {
    panic
        .downcast_ref::<&str>()
        .map(|text| (*text).to_string())
        .or_else(|| panic.downcast_ref::<String>().cloned())
        .unwrap_or_default()
}

/// Work that panicked or was dropped leaves the barrier, which fails every later call on its lanes.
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

struct Admitted<T> {
    work: futures::future::BoxFuture<'static, Result<T, GymError>>,
    done: Done,
}

impl<T: Send + 'static> Admitted<T> {
    /// A caller that leaves hands the work to a task of its own, so no later call on its lanes
    /// overtakes it.
    async fn inline(self) -> Result<T, GymError> {
        Inline(Some(self)).await
    }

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
                let why = format!("it panicked: {}", panic_text(panic.as_ref()));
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
            Err(panic) => Err(format!("it panicked: {}", panic_text(panic.as_ref()))),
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
    pub fn new(handler: Weak<dyn LockstepHandler>) -> Self {
        Self {
            handler,
            open: None,
        }
    }

    pub fn held(handler: Weak<dyn LockstepHandler>, open: Arc<AtomicBool>) -> Self {
        Self {
            handler,
            open: Some(open),
        }
    }

    fn handler(&self) -> Result<Arc<dyn LockstepHandler>, GymError> {
        self.handler.upgrade().ok_or_else(|| GymError::Stopped)
    }

    /// The check and the barrier are one step, under one lock.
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

pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(600);

pub(crate) fn failure(json: &[u8], robot: &ParticipantId) -> Option<GymError> {
    let failure = failure_from_json(json).filter(|f| !f.message.is_empty())?;
    let stopped = GymError::Stopped.to_failure();
    let stopped = (failure.code, &failure.message) == (stopped.code, &stopped.message);
    Some(match stopped {
        true => GymError::Closed(format!(
            "the served env '{robot}' {WENT_AWAY}: its server was told to stop"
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
