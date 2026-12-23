use std::sync::Arc;

use super::{EpisodeResult, RunResult, StepEvent};
use super::{FrameSources, ReadItem, RenderFn};
use crate::lock::Mutex;
use crate::{EnvContract, Error, Result, Value};

/// The observer may draw it; episode accounting stays in the driver.
#[allow(missing_docs)]
pub struct RunFrame<'a> {
    pub observation: &'a Value,
    pub episode: i64,
    pub seed: Option<i64>,
    pub steps: i64,
    pub reward: f64,
    /// `"success"`, `"failure"`, `"timeout"` or `"done"`, and `""` while the episode runs.
    pub outcome: &'a str,
    pub predict_ms: f64,
    pub step_ms: f64,
    pub elapsed_s: f64,
}

/// What a hook asks of the run after [`RunHooks::on_episode_start`] or [`RunHooks::on_step`].
///
/// An episode ended this way counts as truncated, its reason in [`EpisodeResult::end_reason`]; on a
/// vector env only the event's lane ends. A stopped run returns its finished episodes and no error,
/// its reason in [`RunResult::stop_reason`]. An env that resets its own lanes (autoreset) cannot end
/// one episode: the run fails instead.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Flow {
    /// Carry on.
    #[default]
    Continue,
    /// End this episode, with an optional reason.
    EndEpisode(Option<String>),
    /// End every running episode and the run, with an optional reason.
    Stop(Option<String>),
}

impl Flow {
    pub(crate) fn hook_reason(self) -> Option<String> {
        match self {
            Flow::Continue => None,
            Flow::EndEpisode(reason) => {
                Some(reason.unwrap_or_else(|| "ended by a run hook".into()))
            }
            Flow::Stop(reason) => Some(reason.unwrap_or_else(|| "stopped by a run hook".into())),
        }
    }

    /// The reason an `EndEpisode` or `Stop` carries, if any.
    pub fn reason(&self) -> Option<&str> {
        match self {
            Flow::EndEpisode(reason) | Flow::Stop(reason) => reason.as_deref(),
            Flow::Continue => None,
        }
    }

    /// [`Flow::EndEpisode`] with `reason`.
    pub fn end_episode(reason: impl Into<String>) -> Flow {
        Flow::EndEpisode(Some(reason.into()))
    }

    /// [`Flow::Stop`] with `reason`.
    pub fn stop(reason: impl Into<String>) -> Flow {
        Flow::Stop(Some(reason.into()))
    }
}

/// Observer callbacks for a run. Every default is a no-op.
///
/// A sync run calls hooks on its calling thread, so a hook may make sync rlmesh calls; under an
/// `_async` twin they run inside its future, where a blocking rlmesh call fails with the
/// `RuntimeError` class. A hook error aborts the run, and the run's own error wins over it.
pub trait RunHooks: Send {
    /// Once per run, before the first episode, with the run's context.
    fn on_run_start(&mut self, context: Arc<dyn RunContext>) -> Result<()> {
        let _ = context;
        Ok(())
    }

    /// After each episode's reset returns (`episode` is 0-based). A [`Flow`] other than
    /// `Continue` ends the episode before its first step.
    fn on_episode_start(&mut self, episode: i64, seed: Option<i64>) -> Result<Flow> {
        let _ = (episode, seed);
        Ok(Flow::Continue)
    }

    /// After each env step. A [`Flow`] other than `Continue` ends the episode at this step.
    fn on_step(&mut self, event: &StepEvent) -> Result<Flow> {
        let _ = event;
        Ok(Flow::Continue)
    }

    /// With each completed episode's result.
    fn on_episode_end(&mut self, result: &EpisodeResult) -> Result<()> {
        let _ = result;
        Ok(())
    }

    /// Exactly once when the run ends, also on an error or a cancel, with
    /// the (possibly partial) result.
    fn on_run_end(&mut self, result: &RunResult) -> Result<()> {
        let _ = result;
        Ok(())
    }

    #[doc(hidden)]
    fn transform_observation(
        &mut self,
        episode: i64,
        step: i64,
        observation: &Value,
    ) -> Result<Option<Value>> {
        let _ = (episode, step, observation);
        Ok(None)
    }

    #[doc(hidden)]
    fn transform_action(
        &mut self,
        episode: i64,
        step: i64,
        action: &Value,
    ) -> Result<Option<Value>> {
        let _ = (episode, step, action);
        Ok(None)
    }

    /// Asked since the last call, from a callback that returns no [`Flow`].
    #[doc(hidden)]
    fn take_flow(&mut self) -> Flow {
        Flow::Continue
    }

    #[doc(hidden)]
    fn artifacts(&mut self) -> Option<crate::recorder::artifacts::ArtifactTap> {
        None
    }

    /// The name of the hook that transforms actions, when one does.
    #[doc(hidden)]
    fn transforms_actions(&self) -> Option<String> {
        None
    }

    /// No for a binding's hook object that wraps no hook and no viewer.
    #[doc(hidden)]
    fn observes(&self) -> bool {
        true
    }
}

/// What a run exposes to its hooks.
pub trait RunContext: Send + Sync {
    /// The connected env's contract; `None` before the env is connected.
    fn contract(&self) -> Result<Option<EnvContract>>;

    /// Lanes the connected env runs (1 before connect).
    fn num_envs(&self) -> Result<u64>;
    /// Read a semantic role or input leaf through a read-only adapter.
    fn read(&self, observation: &Value, item: &ReadItem) -> Result<Value>;
    /// Discover the currently reachable image and render sources.
    fn frame_sources(&self) -> Result<FrameSources<'_>>;

    #[doc(hidden)]
    fn on_wall_clock(&self) -> bool {
        false
    }
}

pub(crate) struct LibraryContext {
    contract: Mutex<Option<EnvContract>>,
    closed: std::sync::atomic::AtomicBool,
    pub(crate) id: u64,
    wall: std::sync::atomic::AtomicBool,
    readers: Mutex<Vec<(ReadItem, super::Reader)>>,
    advisories: Mutex<Vec<crate::adapters::Advisory>>,
    presentation: Mutex<Option<Box<dyn crate::binding::model::Presentation>>>,
}

impl LibraryContext {
    pub(crate) fn new() -> Arc<LibraryContext> {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        Arc::new(LibraryContext {
            id: NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            wall: std::sync::atomic::AtomicBool::new(false),
            readers: Mutex::new(Vec::new()),
            presentation: Mutex::new(None),
            advisories: Mutex::new(Vec::new()),
            contract: Mutex::new(None),
            closed: std::sync::atomic::AtomicBool::new(false),
        })
    }

    pub(crate) fn set_wall_clock(&self) {
        self.wall.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn set_presentation(
        &self,
        observer: Option<Box<dyn crate::binding::model::Presentation>>,
    ) {
        *self.presentation.lock().unwrap_or_else(|e| e.into_inner()) = observer;
    }
    /// Calls the observer with the lock released: it may run a user's code.
    fn present<R: Default>(
        &self,
        call: impl FnOnce(&mut dyn crate::binding::model::Presentation) -> Result<R>,
    ) -> Result<R> {
        crate::lock::lend(&self.presentation, |observer| call(&mut **observer))
            .unwrap_or_else(|| Ok(R::default()))
    }
    pub(crate) fn frame(&self, frame: &RunFrame<'_>) -> Result<()> {
        self.present(|observer| observer.on_frame(frame))
    }
    /// Whether the language's interrupt was raised inside one of the run's callbacks.
    pub(crate) fn interrupted(&self) -> bool {
        let presentation = self.presentation.lock().unwrap_or_else(|e| e.into_inner());
        presentation.as_ref().is_some_and(|p| p.interrupted())
    }
    pub(crate) fn directive(&self) -> Result<Flow> {
        self.present(|observer| observer.directive())
    }

    pub(crate) fn connect(&self, contract: EnvContract) {
        *self.contract.lock().unwrap_or_else(|err| err.into_inner()) = Some(contract);
    }

    pub(crate) fn close(&self) {
        self.closed.store(true, std::sync::atomic::Ordering::SeqCst);
    }

    pub(crate) fn advisories(&self) -> Vec<crate::adapters::Advisory> {
        self.advisories
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
    pub(crate) fn set_advisories(&self, notes: Vec<crate::adapters::Advisory>) {
        *self.advisories.lock().unwrap_or_else(|e| e.into_inner()) = notes;
    }
    pub(crate) fn render(&self) -> Result<Value> {
        self.open()?;
        super::read::local_render(self.id)
    }
    fn open(&self) -> Result<()> {
        if self.closed.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(Error::Runtime("the binding is closed".to_string()));
        }
        Ok(())
    }
}

impl RunContext for LibraryContext {
    fn on_wall_clock(&self) -> bool {
        self.wall.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn contract(&self) -> Result<Option<EnvContract>> {
        self.open()?;
        Ok(self
            .contract
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .clone())
    }

    fn num_envs(&self) -> Result<u64> {
        Ok(self
            .contract()?
            .map_or(1, |contract| contract.num_envs().max(1)))
    }
    fn read(&self, observation: &Value, item: &ReadItem) -> Result<Value> {
        self.open()?;
        let contract = self
            .contract()?
            .ok_or_else(|| Error::adapter_resolution("reading by role needs an env contract"))?;
        let mut cache = self.readers.lock().unwrap_or_else(|e| e.into_inner());
        let reader = if let Some((_, reader)) = cache.iter().find(|(key, _)| key == item) {
            reader.clone()
        } else {
            let reader = super::read::reader(&contract, std::slice::from_ref(item))?;
            cache.push((item.clone(), reader.clone()));
            reader
        };
        drop(cache);
        Ok(reader
            .call(observation)?
            .get(&reader.roles()[0])
            .cloned()
            .unwrap_or(Value::None))
    }
    fn frame_sources(&self) -> Result<FrameSources<'_>> {
        let contract = self.contract()?;
        let roles = super::read::image_roles(contract.as_ref())?;
        let label = if super::read::has_local_render(self.id) {
            contract
                .as_ref()
                .and_then(|c| super::read::render_label(c, &roles))
        } else {
            None
        };
        let render = label.as_ref().map(|_| RenderFn::new(|| self.render()));
        Ok(FrameSources {
            roles,
            render_label: label,
            render,
        })
    }
}
