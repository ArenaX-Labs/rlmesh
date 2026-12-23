use std::sync::Arc;

pub use crate::lockstep::robot_env::Drives;
pub use crate::model::bind::{Binding, BoundStep};
pub use crate::model::engine::{AdaptedModelHandler, chunk_length_text, short_chunk_text};
pub use crate::model::handler::{
    HeldState, HistoryNeeds, ModelHandler, ModelPreprocess, ModelResetOptions, ModelRouteSetup,
    PredictFrames, PreprocessedBatch, ResolveOptions, RouteNeeds,
};
pub use crate::model::local::{ConnectedEnv, LockstepEnv};
pub use crate::model::predict_fn::{
    Corner, PredictFn, Preprocessed, RouteConfig, RouteResolver, SpecLessGroup,
};
pub use crate::model::random::RandomSampleHandler;
pub use crate::model::stages::StageTimes;
pub use crate::model::types::{EpisodeInfo, HistoryFrame, ModelObservation, ModelRouteContext};
pub use crate::model::worker::{ModelWorker, RunLocalOptions};
pub use crate::model::{DynPolicy, PolicyDecl};

use crate::{Corners, Error, Kwargs, Model, ModelOptions, Result};

pub fn model_handler(model: &Model) -> AdaptedModelHandler {
    crate::model::bridge::engine_handler(Arc::clone(model.shared()))
}

pub fn corners_from_bits(bits: u32) -> Result<Corners> {
    if bits & !0b1111 != 0 {
        return Err(Error::Type(format!(
            "corner bits {bits:#x} hold bits outside the four RLMESH_CORNER_* values"
        )));
    }
    Ok(Corners::from_bits(bits))
}

pub fn new_model(
    policy: Box<dyn DynPolicy>,
    decl: PolicyDecl,
    options: ModelOptions,
    config: Option<Kwargs>,
) -> Result<Model> {
    crate::model::construct(policy, decl, options, config)
}

pub fn served_model(address: &str) -> Result<crate::RemoteModel> {
    // The address may carry a key: errors show it without.
    let shown = crate::address::redact(address);
    if !crate::address::is_v2(address) {
        return Err(Error::invalid_argument(format!(
            "Model({shown:?}): a served model is reached by its participant address (e.g. \
             'lab:7447/openpi'); 0.2 no longer dials a v1 model endpoint"
        )));
    }
    let parsed = rlmesh_session::address::Address::participant(address)
        .map_err(|err| Error::invalid_argument(err.to_string()))?;
    if parsed.participant.is_none() {
        return Err(Error::invalid_argument(format!(
            "Model({shown:?}) names no model: end the address with the model's name, e.g. \
             'lab:7447/openpi'"
        )));
    }
    crate::RemoteModel::new(crate::RemoteModelOptions::default().address(address))
}

/// Runs closures on the thread that called a sync run.
#[derive(Clone)]
pub struct CallerJobs(crate::drive::CallerPort);

impl CallerJobs {
    pub async fn run<R: Send + 'static>(
        &self,
        f: impl FnOnce() -> R + Send + 'static,
    ) -> Result<R> {
        self.0.call(move |_side| Ok(f())).await
    }
}

/// The run borrows the model and never closes it.
pub async fn run_model_local_async(
    model: &Model,
    options: RunLocalOptions,
    cancellation: tokio_util::sync::CancellationToken,
    hooks: Arc<dyn crate::run::runtime::RuntimeHooks>,
) -> Result<crate::run::runtime::RuntimeReport> {
    crate::model::run_local(model, options, cancellation, hooks).await
}

pub fn run_model_local(
    model: &Model,
    options: RunLocalOptions,
) -> Result<crate::run::runtime::RuntimeReport> {
    if crate::env::server::in_async_context() {
        return Err(Error::Runtime(
            "run_model_local() blocks; call run_model_local_async() from async code".to_string(),
        ));
    }
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|err| Error::Internal(format!("failed to create tokio runtime: {err}")))?;
    runtime.block_on(run_model_local_async(
        model,
        options,
        tokio_util::sync::CancellationToken::new(),
        Arc::new(crate::run::runtime::NoopRuntimeHooks),
    ))
}

pub fn serve_model(
    model: &Model,
    address: &str,
    options: crate::ModelServeOptions,
    foreground: bool,
) -> Result<()> {
    model.serve_host(address, options, foreground)
}

pub struct PreparedModel {
    pub handler: Box<dyn ModelHandler>,
    pub presentation: Option<Box<dyn Presentation>>,
    pub run_gate: Arc<std::sync::atomic::AtomicBool>,
    pub run_lease: Option<Arc<RunLease>>,
    pub cadence: crate::run::CadenceDecl,
    pub workflow_edition: Option<String>,
    pub has_chunk: Option<bool>,
}

pub fn run_prepared(
    model: PreparedModel,
    env: crate::EnvTarget<'_>,
    options: crate::RunOptions<'_>,
) -> Result<crate::RunResult> {
    crate::run::run_prepared(model, env, options)
}

pub fn bind_prepared<'a>(
    model: PreparedModel,
    env: crate::EnvTarget<'a>,
    options: crate::BindOptions<'a>,
) -> Result<crate::Binding<'a>> {
    crate::run::bind_prepared(model, env, options)
}

/// For targets the facade cannot build itself, such as a Python env server.
pub trait EnvAdapter: Send {
    fn open(&mut self, caller: CallerJobs) -> Result<AdaptedEnv>;
    fn release(&mut self, close_env: bool) -> Result<()>;
    fn owns_env(&self) -> bool;
    /// `None` for an object to serve: a wall-clock run only dials.
    fn address(&self) -> Option<String> {
        None
    }
}

pub struct AdaptedEnv {
    pub address: String,
    pub close_over_wire: bool,
    /// An object in the caller's process: hooks and viewers reach it other than through the run's
    /// events.
    pub local: bool,
}

/// The core opens and releases it, also with no budget and after a failed connection.
pub fn adapted_env(adapter: Box<dyn EnvAdapter>) -> crate::EnvTarget<'static> {
    crate::run::adapted_env(adapter)
}

pub(crate) struct OwnedTarget {
    adapter: Box<dyn EnvAdapter>,
    close: bool,
    released: bool,
}
impl OwnedTarget {
    pub(crate) fn new(adapter: Box<dyn EnvAdapter>, close: bool) -> Self {
        let close = close || adapter.owns_env();
        Self {
            adapter,
            close,
            released: false,
        }
    }
    pub(crate) fn open(&mut self, caller: CallerJobs) -> Result<AdaptedEnv> {
        let mut target = self.adapter.open(caller)?;
        target.address = crate::address::env_address(&target.address);
        Ok(target)
    }
    pub(crate) fn release(&mut self) -> Result<()> {
        if std::mem::replace(&mut self.released, true) {
            return Ok(());
        }
        self.adapter.release(self.close)
    }
}
impl Drop for OwnedTarget {
    fn drop(&mut self) {
        let _ = self.release();
    }
}

pub fn with_caller_poll<R>(poll: Arc<dyn Fn() + Send + Sync>, call: impl FnOnce() -> R) -> R {
    crate::drive::with_caller_poll(poll, call)
}

pub use crate::run::RunFrame;

pub fn adapter_value(value: &crate::Value) -> Result<rlmesh_adapters::v1::Value> {
    crate::model::bridge::to_adapter(value)
}

pub fn facade_value(value: rlmesh_adapters::v1::Value) -> Result<crate::Value> {
    crate::model::bridge::from_adapter(value)
}

pub use crate::model::facade::RunSlot as RunLease;

pub fn claim_run(gate: Arc<std::sync::atomic::AtomicBool>) -> Result<Arc<RunLease>> {
    RunLease::claim(gate).map(Arc::new)
}

pub(crate) fn caller_port(port: crate::drive::CallerPort) -> CallerJobs {
    CallerJobs(port)
}

pub fn observe_binding(
    binding: &mut crate::Binding<'_>,
    hooks: Box<dyn crate::RunHooks>,
    presentation: Box<dyn Presentation>,
) -> Result<()> {
    binding.observe(hooks, presentation)
}

/// [`Binding::reset`](crate::Binding::reset), with the info as the env sent it.
pub fn binding_reset(
    binding: &mut crate::Binding<'_>,
    seed: Option<i64>,
    options: Option<&crate::InfoDict>,
) -> crate::Result<(crate::Value, rlmesh_spaces::MetaMap)> {
    binding.reset_wire(seed, options)
}

/// [`Binding::step`](crate::Binding::step), with the info as the env sent it.
pub fn binding_step(
    binding: &mut crate::Binding<'_>,
    action: Option<crate::Value>,
) -> crate::Result<(crate::Value, f64, bool, bool, rlmesh_spaces::MetaMap)> {
    binding.step_wire(action)
}

pub fn binding_cancellation(
    binding: &mut crate::Binding<'_>,
) -> tokio_util::sync::CancellationToken {
    binding.cancellation()
}

pub fn binding_done_flag(binding: &crate::Binding<'_>) -> Arc<std::sync::atomic::AtomicBool> {
    binding.done_flag()
}

pub fn binding_renderer(
    binding: &crate::Binding<'_>,
) -> Result<Arc<dyn Fn() -> Result<crate::Value> + Send + Sync>> {
    binding.renderer()
}

pub trait Presentation: Send {
    fn on_frame(&mut self, frame: &RunFrame<'_>) -> Result<()>;
    fn directive(&mut self) -> Result<crate::Flow>;
    /// Ends a wall-clock run rather than failing it.
    fn interrupted(&self) -> bool {
        false
    }
    /// A wall-clock run refuses a live viewer.
    fn views(&self) -> bool {
        false
    }
}
