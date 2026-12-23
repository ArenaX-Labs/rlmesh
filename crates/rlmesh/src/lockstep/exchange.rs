//! The lockstep exchange: one request, one reply, per step.
//!
//! ```text
//! driver ──LockstepStep{epoch, step, lanes, commands}──▶ env
//! driver ◀──LockstepReply{step, observations, reward, terminated, truncated, episode_ids}── env
//! ```
//!
//! The env side is a [`LockstepHandler`] behind a [`Gate`]: before every step it
//! checks the step's epoch and lease token against its own authority view and the
//! e-stop latch, with no host round trip. A v2 robot's handler is also behind
//! [`Limited`]. The driver reaches it through a [`LockstepLink`]: a [`DirectLink`]
//! (a function call) in the same process, otherwise a [`ZenohLink`] (a query on
//! `l/{robot}`, answered by [`serve_zenoh`]).
//!
//! Over Zenoh every request is sealed under the lease's `k_cmd` and every response
//! under its `k_obs`; a failure travels as JSON (`{code, message, recoverable}`). A
//! request that doesn't open under a lease key the env holds gets a plain error
//! reply, which the driver takes only as a hint. Both ends check the request's lease
//! token against the key's.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use rlmesh_session::Sealer;
use rlmesh_session::edge::command::CommandCheck;
use rlmesh_session::transport::{Transport, payload_bytes, segmented_payload};
use rlmesh_session::wire::timing::ns;
use rlmesh_session::wire::{
    AuthoritySnapshot, ChannelId, LeaseToken, LockstepOp, LockstepPlan, LockstepPlay,
    LockstepReply, LockstepRequest, LockstepReset, LockstepResponse, LockstepResult, LockstepStep,
    LockstepTicks, Mode, PartSpec, ParticipantId,
};
use tokio_util::sync::CancellationToken;
use tracing::debug;
use zenoh::qos::{CongestionControl, Priority};
use zenoh::query::ConsolidationMode;

use crate::ErrorCode;
use crate::lockstep::error::{GymError, failure_from_json, failure_to_json};

/// One lockstep request.
#[derive(Clone, Debug, PartialEq)]
pub enum Request {
    /// Reset lanes.
    Reset(LockstepReset),
    /// Step lanes: exactly one wrapped step.
    Step(LockstepStep),
}

impl Request {
    /// The epoch it was issued in.
    pub fn epoch(&self) -> rlmesh_session::wire::Epoch {
        match self {
            Self::Reset(reset) => reset.epoch,
            Self::Step(step) => step.epoch,
        }
    }

    /// The driver's lease token: a reset needs the lease, like a step.
    pub fn lease_token(&self) -> LeaseToken {
        match self {
            Self::Reset(reset) => reset.lease_token,
            Self::Step(step) => step.lease_token,
        }
    }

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

    /// Waits until everything answered so far is recorded; by default
    /// nothing is.
    async fn flush(&self) {}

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

/// The env's local authority view, read per step.
#[derive(Debug)]
pub struct Gate {
    enforce: bool,
    epoch: AtomicU64,
    token: AtomicU64,
    estop: AtomicBool,
    changed: tokio::sync::Notify,
}

const VIEW_CATCH_UP: Duration = Duration::from_secs(1);

impl Gate {
    /// A gate that checks nothing (no session: tests, in-process pairs).
    pub fn open() -> Arc<Self> {
        Arc::new(Self {
            enforce: false,
            epoch: AtomicU64::new(0),
            token: AtomicU64::new(0),
            estop: AtomicBool::new(false),
            changed: tokio::sync::Notify::new(),
        })
    }

    /// A gate that refuses everything until [`Self::observe`] sees a lease.
    pub fn closed() -> Arc<Self> {
        Arc::new(Self {
            enforce: true,
            epoch: AtomicU64::new(0),
            token: AtomicU64::new(0),
            estop: AtomicBool::new(false),
            changed: tokio::sync::Notify::new(),
        })
    }

    /// Takes the epoch, the lease on the robot's commandable parts and the
    /// e-stop latch from an authority snapshot.
    pub fn observe(
        &self,
        snapshot: &AuthoritySnapshot,
        robot: &ParticipantId,
        commands: &[ChannelId],
    ) {
        let token = commands
            .first()
            .and_then(|c| snapshot.leases.iter().find(|l| l.channel == *c))
            .filter(|lease| {
                commands.iter().all(|c| {
                    snapshot
                        .leases
                        .iter()
                        .any(|l| l.channel == *c && l.token == lease.token)
                })
            })
            .map_or(0, |lease| lease.token.0);
        let estop = snapshot.estop_latched || snapshot.mode == Mode::Estop;
        self.token.store(token, Ordering::Release);
        self.estop.store(estop, Ordering::Release);
        self.epoch.store(snapshot.epoch.0, Ordering::Release);
        self.changed.notify_waiters();
        debug!(%robot, epoch = snapshot.epoch.0, token, estop, "lockstep gate");
    }

    /// Checks a request against the view: the e-stop between steps, the
    /// epoch, and a step's lease token.
    pub fn check(&self, request: &Request) -> Result<(), GymError> {
        if !self.enforce {
            return Ok(());
        }
        if self.estop.load(Ordering::Acquire) {
            return Err(GymError::Refused("the session is e-stopped".into()));
        }
        let epoch = self.epoch.load(Ordering::Acquire);
        let (asked, token) = (request.epoch().0, request.lease_token().0);
        if asked < epoch {
            return Err(GymError::Refused(format!(
                "epoch {asked} is stale; the session is in epoch {epoch}: this driver's lease \
                 ended (the host stopped hearing from it) and the env re-armed, so reconnect to \
                 drive it again"
            )));
        }
        if asked != epoch {
            return Err(GymError::Refused(format!(
                "epoch {asked} is ahead of the env's view, epoch {epoch}"
            )));
        }
        let held = self.token.load(Ordering::Acquire);
        if held == 0 || token != held {
            return Err(GymError::Refused(format!(
                "lease token {token} does not hold the robot's commandable parts: this \
                 driver's lease ended (the host stopped hearing from it) or moved to another, \
                 so reconnect to drive it again"
            )));
        }
        Ok(())
    }
}

/// A handler behind its gate.
pub struct Gated {
    gate: Arc<Gate>,
    inner: Arc<dyn LockstepHandler>,
}

impl Gated {
    /// `inner` behind `gate`.
    pub fn new(gate: Arc<Gate>, inner: Arc<dyn LockstepHandler>) -> Arc<Self> {
        Arc::new(Self { gate, inner })
    }
}

#[async_trait]
impl LockstepHandler for Gated {
    async fn handle(&self, request: Request) -> Result<LockstepReply, GymError> {
        let arrived = std::time::Instant::now();
        let waited = self.gate.check(&request).is_err();
        if waited {
            // The driver may hold a lease or epoch the view has not seen yet: wait for the view, then decide.
            let deadline = tokio::time::Instant::now() + VIEW_CATCH_UP;
            loop {
                let changed = self.gate.changed.notified();
                match self.gate.check(&request) {
                    Ok(()) => break,
                    Err(refused) if tokio::time::Instant::now() >= deadline => {
                        return Err(refused);
                    }
                    Err(_) => {}
                }
                let _ = tokio::time::timeout_at(deadline, changed).await;
            }
        }
        let queue_ns = waited.then(|| ns(arrived.elapsed())).flatten();
        let mut reply = self.inner.handle(request).await?;
        if queue_ns.is_some() {
            reply.timing.get_or_insert_default().queue_ns = queue_ns;
        }
        Ok(reply)
    }

    async fn render(&self, lane: u32) -> Result<Option<Bytes>, GymError> {
        self.inner.render(lane).await
    }

    fn concurrent(&self) -> bool {
        self.inner.concurrent()
    }

    async fn flush(&self) {
        self.inner.flush().await;
    }
}

/// A robot's command validation on the lockstep path: every step's
/// commands pass the checks a wall-clock edge runs ([`CommandCheck`]:
/// finite values, valid rotations, the declared limits, norm bounds and the
/// binary snap) before the robot sees them, whoever drives it. A step with an
/// invalid action is refused whole.
pub struct Limited {
    checks: BTreeMap<ChannelId, (String, CommandCheck)>,
    inner: Arc<dyn LockstepHandler>,
}

impl Limited {
    /// `inner` behind the checks of `parts`' commands (`inner` itself when
    /// no part is commandable).
    pub fn wrap(parts: &[PartSpec], inner: Arc<dyn LockstepHandler>) -> Arc<dyn LockstepHandler> {
        let checks: BTreeMap<_, _> = parts
            .iter()
            .filter_map(|p| {
                let check = CommandCheck::new(p.command.as_ref()?)?;
                Some((p.channel, (p.path.to_string(), check)))
            })
            .collect();
        if checks.is_empty() {
            return inner;
        }
        Arc::new(Self { checks, inner })
    }
}

#[async_trait]
impl LockstepHandler for Limited {
    async fn handle(&self, request: Request) -> Result<LockstepReply, GymError> {
        let request = match request {
            Request::Step(mut step) => {
                for values in &mut step.commands {
                    let Some((path, check)) = self.checks.get(&values.channel) else {
                        continue;
                    };
                    let count = values.payload.len() / check.stride().max(1);
                    let checked = check.check(&values.payload, count).map_err(|err| {
                        GymError::env(ErrorCode::InvalidAction, format!("{path}: {err}"), true)
                    })?;
                    values.payload = checked.actions;
                }
                Request::Step(step)
            }
            reset @ Request::Reset(_) => reset,
        };
        self.inner.handle(request).await
    }

    async fn render(&self, lane: u32) -> Result<Option<Bytes>, GymError> {
        self.inner.render(lane).await
    }

    fn concurrent(&self) -> bool {
        self.inner.concurrent()
    }

    async fn flush(&self) {
        self.inner.flush().await;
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

/// A query on `l/{robot}` over the lockstep class session, sealed under
/// the lease's keys.
pub struct ZenohLink {
    session: Transport,
    key: String,
    sealer: Sealer,
    robot: ParticipantId,
    token: LeaseToken,
    last_request: AtomicU64,
}

impl ZenohLink {
    /// A link to `robot`'s queryable on `key`, under the lease `token`
    /// whose keys `sealer` holds.
    pub fn new(
        session: zenoh::Session,
        key: String,
        sealer: Sealer,
        robot: ParticipantId,
        token: LeaseToken,
    ) -> Self {
        Self {
            session: Transport::from_session(session),
            key,
            sealer,
            robot,
            token,
            last_request: AtomicU64::new(0),
        }
    }

    /// Waits until the env's queryable answers a probe (its declaration
    /// has reached this session), probing every 20 ms for up to `timeout`.
    pub async fn wait_ready(&self, timeout: Duration) -> Result<(), GymError> {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            match self
                .exchange(LockstepOp::Probe, Some(Duration::from_millis(500)))
                .await
            {
                Ok(_) => return Ok(()),
                Err(_) if tokio::time::Instant::now() < deadline => {
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
                Err(_) => return Err(GymError::Timeout(timeout)),
            }
        }
    }

    async fn exchange(
        &self,
        op: LockstepOp,
        timeout: Option<Duration>,
    ) -> Result<LockstepResult, GymError> {
        let timeout = timeout.unwrap_or(DEFAULT_TIMEOUT);
        let started = tokio::time::Instant::now();
        let request_id = self.last_request.fetch_add(1, Ordering::Relaxed) + 1;
        let sealed = self.sealer.seal_lockstep_request(
            &self.key,
            &self.robot,
            self.token,
            &LockstepRequest { request_id, op },
        )?;
        let replies = self
            .session
            .control()
            .get(&self.key)
            .payload(sealed)
            .consolidation(ConsolidationMode::None)
            .priority(Priority::RealTime)
            .congestion_control(CongestionControl::Block)
            .express(true)
            .timeout(timeout)
            .await
            .map_err(|e| GymError::Closed(e.to_string()))?;
        // An unsealed error reply is only a hint (anyone can answer `l/{robot}`), used only when no
        // sealed reply came.
        let mut hint = None;
        while let Ok(reply) = replies.recv_async().await {
            match reply.result() {
                Ok(sample) => {
                    let msg: Vec<&[u8]> = sample.payload().slices().collect();
                    match self.sealer.open_lockstep_response(
                        &self.key,
                        &msg,
                        &self.robot,
                        self.token,
                    ) {
                        Ok(response) if response.request_id == request_id => {
                            return match response.result {
                                LockstepResult::Failure(json) => {
                                    Err(failure(json.as_bytes(), &self.robot)
                                        .unwrap_or(GymError::Timeout(timeout)))
                                }
                                result => Ok(result),
                            };
                        }
                        Ok(_) => {}
                        Err(err) => debug!(%err, "lockstep reply dropped"),
                    }
                }
                Err(err) => hint = failure(&payload_bytes(err.payload()), &self.robot),
            }
        }
        Err(hint.unwrap_or_else(|| unanswered(&self.robot, started, timeout)))
    }
}

pub(crate) fn unanswered(
    robot: &ParticipantId,
    started: tokio::time::Instant,
    timeout: Duration,
) -> GymError {
    if started.elapsed() + ENDED_EARLY < timeout {
        GymError::Closed(format!(
            "the served env '{robot}' went away before it answered: its server exited, left the \
             session, or the link to it was lost"
        ))
    } else {
        GymError::Timeout(timeout)
    }
}

pub(crate) const ENDED_EARLY: Duration = Duration::from_millis(100);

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

#[async_trait]
impl LockstepLink for ZenohLink {
    async fn call(
        &self,
        request: Request,
        timeout: Option<Duration>,
    ) -> Result<LockstepReply, GymError> {
        let op = match request {
            Request::Reset(reset) => LockstepOp::Reset(reset),
            Request::Step(step) => LockstepOp::Step(step),
        };
        match self.exchange(op, timeout).await? {
            LockstepResult::Obs(reply) => Ok(*reply),
            other => Err(GymError::Malformed(format!("{other:?} answers a step"))),
        }
    }

    async fn render(
        &self,
        lane: u32,
        timeout: Option<Duration>,
    ) -> Result<Option<Bytes>, GymError> {
        match self.exchange(LockstepOp::Render(lane), timeout).await? {
            LockstepResult::Frame(frame) => Ok((!frame.is_empty()).then_some(frame)),
            other => Err(GymError::Malformed(format!("{other:?} answers a render"))),
        }
    }
}

async fn answer(
    query: &zenoh::query::Query,
    key: &str,
    sealer: &Sealer,
    token: LeaseToken,
    request_id: u64,
    result: Result<LockstepResult, GymError>,
) {
    let result = result.unwrap_or_else(|err| {
        LockstepResult::Failure(
            String::from_utf8_lossy(&failure_to_json(&err.to_failure())).into_owned(),
        )
    });
    let sealed =
        sealer.seal_lockstep_response(key, token, &LockstepResponse { request_id, result });
    let sent = match sealed {
        Ok(sealed) => {
            query
                .reply(key, segmented_payload(sealed))
                .express(true)
                .await
        }
        Err(err) => {
            debug!(%err, "lockstep reply not sealed");
            return;
        }
    };
    if let Err(err) = sent {
        debug!(%err, "lockstep reply not sent");
    }
}

pub(crate) async fn timed(
    handled: impl std::future::Future<Output = Result<LockstepReply, GymError>>,
    arrived: std::time::Instant,
    decode: std::time::Duration,
) -> Result<LockstepReply, GymError> {
    let called = std::time::Instant::now();
    let mut reply = handled.await?;
    let call = called.elapsed();
    let timing = reply.timing.get_or_insert_default();
    if let Some(wire) = ns(decode) {
        timing.decode_ns = Some(wire.saturating_add(timing.decode_ns.unwrap_or(0)));
    }
    if timing.user_ns.is_none() {
        timing.user_ns = ns(call);
    }
    timing.total_ns = ns(arrived.elapsed());
    Ok(reply)
}

/// Serves `handler` on `key` until `cancel` fires, opening requests and
/// sealing replies under the lease keys `sealer` holds. `ready` runs once
/// requests can arrive, and what it returns lives as long as the serve.
pub async fn serve_zenoh<R>(
    session: zenoh::Session,
    key: String,
    handler: Arc<dyn LockstepHandler>,
    cancel: CancellationToken,
    sealer: Sealer,
    ready: Option<impl FnOnce() -> R>,
) -> Result<(), GymError> {
    let session = Transport::from_session(session);
    let queryable = session
        .control()
        .declare_queryable(&key)
        .complete(true)
        .await
        .map_err(|e| GymError::Closed(e.to_string()))?;
    let _ready = ready.map(|ready| ready());
    let concurrent = handler.concurrent();
    loop {
        let query = tokio::select! {
            () = cancel.cancelled() => break,
            query = queryable.recv_async() => match query {
                Ok(query) => query,
                Err(_) => break,
            },
        };
        let arrived = std::time::Instant::now();
        let msg = query
            .payload()
            .map(|p| p.to_bytes().into_owned())
            .unwrap_or_default();
        let (request, token) = match sealer.open_lockstep_request(&key, msg) {
            Ok(opened) => opened,
            Err(err) => {
                let refused = GymError::Refused(err.to_string());
                if let Err(err) = query
                    .reply_err(failure_to_json(&refused.to_failure()))
                    .await
                {
                    debug!(%err, "lockstep refusal not sent");
                }
                continue;
            }
        };
        let request_id = request.request_id;
        let request = match request.op {
            LockstepOp::Probe => {
                answer(
                    &query,
                    &key,
                    &sealer,
                    token,
                    request_id,
                    Ok(LockstepResult::Probe),
                )
                .await;
                continue;
            }
            LockstepOp::Render(lane) => {
                let frame = handler
                    .render(lane)
                    .await
                    .map(|frame| LockstepResult::Frame(frame.unwrap_or_default()));
                answer(&query, &key, &sealer, token, request_id, frame).await;
                continue;
            }
            LockstepOp::Play(_) | LockstepOp::Plan(_) => {
                let unsupported = GymError::env(
                    ErrorCode::Unsupported,
                    "a play or a plan runs on a pair env only, not over the robot session",
                    false,
                );
                answer(&query, &key, &sealer, token, request_id, Err(unsupported)).await;
                continue;
            }
            LockstepOp::Reset(reset) => Request::Reset(reset),
            LockstepOp::Step(step) => Request::Step(step),
        };
        if request.lease_token() != token {
            let refused = GymError::Refused(format!(
                "lease token {} under the key of {token}",
                request.lease_token()
            ));
            answer(&query, &key, &sealer, token, request_id, Err(refused)).await;
            continue;
        }
        let decode_ns = arrived.elapsed();
        // Lane-scoped requests run side by side; everything else is served in order, inline.
        let lane_scoped = match &request {
            Request::Reset(reset) => !reset.lanes.is_empty(),
            Request::Step(step) => !step.lanes.is_empty(),
        };
        if concurrent && lane_scoped {
            let (handler, key, sealer) = (handler.clone(), key.clone(), sealer.clone());
            tokio::spawn(async move {
                let result = timed(handler.handle(request), arrived, decode_ns).await;
                answer(
                    &query,
                    &key,
                    &sealer,
                    token,
                    request_id,
                    result.map(|reply| LockstepResult::Obs(Box::new(reply))),
                )
                .await;
            });
        } else {
            let result = timed(handler.handle(request), arrived, decode_ns).await;
            answer(
                &query,
                &key,
                &sealer,
                token,
                request_id,
                result.map(|reply| LockstepResult::Obs(Box::new(reply))),
            )
            .await;
        }
    }
    drop(queryable);
    Ok(())
}

#[cfg(test)]
mod tests;
