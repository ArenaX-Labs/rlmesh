//! Plumbing for the in-repo bindings (the Python extension and the C ABI).

/// DLPack's legacy (pre-1.0, unversioned) capsule. Python's `__dlpack__` protocol still requires it
/// for a consumer that passes no `max_version`; the native tensor API is the versioned form.
pub mod dlpack {
    pub use crate::dlpack::{DLManagedTensor, export_legacy, import_legacy};
}

pub mod env;
pub mod model;
pub mod spaces;

/// Shared action pacing selection and validation for language bindings.
pub use crate::run::{
    CadenceDecl, EnvChunk, Replan, max_episode_from_secs, replan_cadence, resolve_execution_horizon,
};

/// The async-trait macro the binding seams (`ModelHandler`, the wire-level env
/// traits) are written with.
pub use async_trait::async_trait;

/// The build's wire identity and the host-supplied handshake `PeerInfo`
/// override, for a non-Rust host (the C ABI) that describes itself.
pub use crate::editions::{
    CURRENT_WORKFLOW_EDITION, Edition, EditionDefaults, UnknownEdition,
    defaults as edition_defaults, renamed_edition_hint,
};
pub use crate::editions::{
    described_driver_defaults, resolve_workflow_edition, validate_workflow_edition,
};
pub use crate::peer_info::{PeerInfoOverride, peer_info_override, set_peer_info_override};
pub use rlmesh_session::wire::version::PROTOCOL_GENERATION;

/// The readiness signal: the serving hook a binding prints its line from,
/// and the `RLMESH_READY_FILE` a launcher waits on.
pub use crate::ready::{Announce, READY_FILE_ENV, Ready, ready_file_from_env, set_ready_hook};

use crate::{Error, Metadata, Result, Tensor, Value};

/// Takes the message of an advisory.
pub type AdvisoryHook = Box<dyn Fn(&str) + Send + Sync>;
/// Called with each advisory as a model in this process is fitted to an env, for a run or a serve: a
/// binding sets it, once, to show them before the first step.
pub static ADVISORY_HOOK: std::sync::OnceLock<AdvisoryHook> = std::sync::OnceLock::new();

/// The shared [`crate::spaces::SpaceSpec`] for a wire spec.
pub fn space_spec_from_wire(spec: rlmesh_spaces::SpaceSpec) -> crate::spaces::SpaceSpec {
    crate::spaces::SpaceSpec::from_wire(spec)
}

/// The wire spec behind a shared [`crate::spaces::SpaceSpec`].
pub fn space_spec_wire(spec: &crate::spaces::SpaceSpec) -> &rlmesh_spaces::SpaceSpec {
    spec.wire()
}

/// The shared [`Tensor`] for a core tensor; refuses an unspecified dtype.
pub fn tensor_from_core(tensor: rlmesh_spaces::Tensor) -> Result<Tensor> {
    if tensor.dtype() == rlmesh_spaces::DType::Unspecified {
        return Err(Error::invalid_argument("tensor dtype must be specified"));
    }
    Ok(Tensor::wrap(tensor))
}

/// The core tensor behind a shared [`Tensor`].
pub fn tensor_core(tensor: &Tensor) -> &rlmesh_spaces::Tensor {
    tensor.core()
}

/// A per-element Box (the C and C++ `ext` builders; SPC-22): `low` and `high`
/// hold one bound per element of `shape`.
pub fn box_elementwise(
    low: &[crate::spaces::Bound],
    high: &[crate::spaces::Bound],
    shape: Vec<i64>,
    options: crate::spaces::BoxOptions,
) -> Result<crate::spaces::Box> {
    let spec = crate::spaces::box_space::box_elementwise_spec(low, high, shape, options.dtype)?;
    crate::spaces::Box::from_spec(spec)
}

/// A uniform Box from a host whose integers can be wider than 64 bits (the
/// Python binding): `Err(value)` is an integer that fits neither `i64` nor
/// `u64`, given as its nearest float, and is never an exact integer bound.
pub fn box_uniform(
    low: std::result::Result<crate::spaces::Bound, f64>,
    high: std::result::Result<crate::spaces::Bound, f64>,
    shape: Vec<i64>,
    options: crate::spaces::BoxOptions,
) -> Result<crate::spaces::Box> {
    let spec = crate::spaces::box_space::box_spec(low, high, shape, options.dtype)?;
    crate::spaces::Box::from_spec(spec)
}

/// The shared [`Value`] for a wire value of the space `spec` (SPC-10).
pub fn value_from_space(
    spec: &rlmesh_spaces::SpaceSpec,
    value: rlmesh_spaces::SpaceValue,
) -> Result<Value> {
    crate::value::space_codec::value_from_space(spec, value)
}

/// The wire value of the space `spec` for `value` (SPC-5), structurally checked.
pub fn value_to_space(
    spec: &rlmesh_spaces::SpaceSpec,
    value: &Value,
) -> Result<rlmesh_spaces::SpaceValue> {
    crate::value::space_codec::value_to_space(spec, value)
}

/// A [`Metadata`] encoded for the wire.
pub fn metadata_to_wire(map: &Metadata) -> Result<rlmesh_spaces::MetaMap> {
    crate::value::meta_codec::metadata_to_wire(map)
}

/// A wire map decoded as [`Metadata`], in the wire's sorted order.
pub fn metadata_from_wire(map: rlmesh_spaces::MetaMap) -> Metadata {
    crate::value::meta_codec::metadata_from_wire(map)
}

/// A JSON document as a [`Value`].
pub fn json_to_value(json: serde_json::Value) -> Value {
    crate::specs::json_to_value(json)
}

/// The reserved reset-option key a reset's `trial_index` travels under, and
/// the per-episode reset seed derived from a base seed.
pub use crate::run::runtime::{TRIAL_INDEX_OPTION, episode_seed};

/// The runtime driver's observer seam, its report and telemetry, and the
/// driver's cancellation token: the bindings' native-loop plumbing.
pub use crate::run::runtime::{
    ActionReceivedEvent, EpisodeCompletedEvent, EpisodeStartedEvent, HookError, NoopRuntimeHooks,
    ObservationEmittedEvent, RuntimeHooks, RuntimeReport, SessionStartedEvent, StepCompletedEvent,
    telemetry,
};
pub use tokio_util::sync::CancellationToken;

/// Evaluation results over saved bundles: per-task, per-suite and overall
/// success with Wilson intervals and merged telemetry. Drives the CLI's
/// `eval report` and Python's `EvalReport`.
pub mod report {
    pub use crate::run::report::*;
}

/// Many routes against one model in one process: a start barrier, env
/// connect retry, and a verdict per route. Drives Python's
/// `Model.run_routes` and `RunResult.merge`.
pub mod routes {
    pub use crate::run::routes::{Route, in_route, merge_results, run_routes, run_routes_prepared};
}

/// The per-episode artifact tree (`episodes/epNNNNNN/`, the managed
/// evaluation-artifacts layout), its records, invariants and the
/// hardware stamp: [`crate::Recorder`]'s `record` capture and the managed
/// runner write through it.
pub mod artifacts {
    pub use crate::recorder::artifacts::*;
}

pub use crate::drive::{block_on_library, runtime as library_runtime};

/// The runtime driver itself, for tests and custom runners.
#[doc(hidden)]
pub use crate::run::runtime;

/// The shared contract for a wire contract (refuses one without spaces).
pub fn env_contract_from_wire(wire: &rlmesh_spaces::EnvContract) -> Result<crate::EnvContract> {
    crate::EnvContract::from_wire(wire)
}

/// The wire contract behind a shared one.
pub fn env_contract_to_wire(contract: &crate::EnvContract) -> Result<rlmesh_spaces::EnvContract> {
    contract.to_wire()
}

/// ENV-11's scoped signal installation for the Python binding's foreground
/// serve: SIGTERM stops the server through `trigger` and the previous
/// disposition is restored when the scope drops; SIGINT stays Python's.
pub fn foreground_sigterm_scope(
    trigger: crate::lifecycle::ShutdownTrigger,
) -> crate::env::signals::SignalScope {
    crate::env::signals::enter_with(trigger, false)
}

/// Leaves the signals to the program while its robot loop runs: a foreground serve takes them
/// again when it is over.
pub fn hold_signals(held: bool) {
    crate::env::signals::hold(held);
}

/// Stops the foreground serves as `signal` (`sigint`, `sigterm`) would: how a robot loop passes
/// on the one it held.
pub fn stop_serves(signal: &str) {
    crate::env::signals::stop_serves(signal);
}

/// The signal a robot loop has to end the program for, once: one that came while the loop holds
/// the signals and that the program does not handle.
pub fn taken_signal() -> Option<i32> {
    crate::env::signals::taken()
}

/// Lets a robot loop that holds the signals take SIGINT, SIGTERM or SIGHUP from any handler.
pub fn take_signal(signal: i32) {
    crate::env::signals::take_for_loops(signal);
}

/// Has the next signal that a robot loop holds end the process by its default action.
pub fn end_at_next_signal() {
    crate::env::signals::end_at_next();
}

/// Waits until every run on a robot that something stopped has given it back, for `limit` at most.
/// It stops first those that began before a time as long ago as `stops`.
pub fn wait_for_the_robots(limit: std::time::Duration, stops: Option<std::time::Duration>) {
    crate::env::signals::wait_for_the_robots(limit, stops);
}

pub use crate::env::signals::Noted;
/// Has [`note_interrupts`] note them while the result lives, for a run on a robot.
pub fn note_for_a_run() -> Noted {
    crate::env::signals::note_for_a_run()
}

/// Whether SIGINT stopped the last run on a robot in this thread, whatever its outcome says.
pub fn run_was_interrupted() -> bool {
    crate::run::run_was_interrupted()
}

/// Notes every SIGINT while a robot loop holds the signals or a [`Noted`] lives, beside the handler
/// that gets it, and says how long ago the last one came since this was asked before.
pub fn note_interrupts() -> Option<std::time::Duration> {
    crate::env::signals::note_interrupts()
}

/// Gives `signal` its default action, whatever handles it.
pub fn default_signal(signal: i32) {
    crate::env::signals::to_default(signal);
}

/// Ends the process by the default action of `signal`.
pub fn end_by_signal(signal: i32) {
    crate::env::signals::end_by(signal);
}

/// Interrupts the system call that the living thread `ident` (a `pthread_t`) waits in.
pub fn wake_thread(ident: u64) {
    crate::env::signals::wake(ident);
}

/// [`wake_thread`] twice more, a moment later.
pub fn wake_thread_later(ident: u64) {
    crate::drive::runtime().spawn(async move {
        for wait in [20, 200] {
            tokio::time::sleep(std::time::Duration::from_millis(wait)).await;
            crate::env::signals::wake(ident);
        }
    });
}

/// Ends the process as an unhandled SIGINT does: the Python binding's
/// foreground model serve on a second Ctrl-C while its stop waits on a
/// call that will not return.
pub fn end_by_interrupt() -> ! {
    crate::env::signals::end_by_interrupt()
}

/// Shared canonical adapter JSON formatter for language bindings.
pub fn adapter_json_format(value: &serde_json::Value) -> Result<String> {
    crate::adapters::format_json(value)
}

/// An error carrying an in-process binding payload across worker threads.
#[derive(Clone)]
pub struct AttachedError {
    pub(crate) error: Box<Error>,
    payload: std::sync::Arc<dyn std::any::Any + Send + Sync>,
    message: Option<String>,
}

impl std::fmt::Debug for AttachedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.error.fmt(f)
    }
}

impl AttachedError {
    /// Attach a host exception without changing its native classification.
    pub fn attach(error: Error, payload: impl std::any::Any + Send + Sync) -> Error {
        let (error, message) = match error {
            Error::Attached(attached) => (attached.error, attached.message),
            error => (Box::new(error), None),
        };
        Error::Attached(Self {
            error,
            payload: std::sync::Arc::new(payload),
            message,
        })
    }

    /// Preserve an authored binding error's text when its native variant
    /// carries structured data instead (for example a timeout duration).
    pub fn with_message(error: Error, message: String) -> Error {
        let error = match error {
            Error::Attached(mut attached) => {
                attached.message = Some(message);
                return Error::Attached(attached);
            }
            error => error,
        };
        let mut attached = match Self::attach(error, ()) {
            Error::Attached(attached) => attached,
            _ => unreachable!(),
        };
        attached.message = Some(message);
        Error::Attached(attached)
    }

    pub(crate) fn authored_message(&self) -> Option<&str> {
        self.message.as_deref()
    }

    pub(crate) fn display(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.message {
            Some(message) => f.write_str(message),
            None => std::fmt::Display::fmt(&self.error, f),
        }
    }

    /// Read the host's payload at its outer boundary.
    pub fn payload<T: std::any::Any>(&self) -> Option<&T> {
        self.payload.downcast_ref()
    }

    /// The error without its host payload.
    pub fn error(&self) -> &Error {
        &self.error
    }
}

/// Refuse an authored callback whose awaiting operation was dropped.
pub fn check_model_call() -> Result<()> {
    crate::warnings::check_cancelled()
}

impl PartialEq for AttachedError {
    fn eq(&self, other: &Self) -> bool {
        self.error == other.error && std::sync::Arc::ptr_eq(&self.payload, &other.payload)
    }
}
impl Eq for AttachedError {}

/// Emit a native warning through the caller-thread warning machinery.
pub fn emit_warning(category: crate::WarningCategory, message: String) -> Result<()> {
    crate::warnings::warn(category, message)
}

/// Apply a C/C++ host declaration to an unstarted server's published describe.
pub fn env_server_binding_host(
    server: &crate::EnvServer,
    component: &'static str,
    language: &'static str,
    extra: serde_json::Map<String, serde_json::Value>,
) -> Result<()> {
    server.binding_host(component, language, extra)
}

/// Whether this thread is inside one of `server`'s callbacks, where nothing may wait for it.
pub fn env_server_in_callback(server: &crate::EnvServer) -> bool {
    server.in_own_callback()
}

/// Unless the program handles SIGINT itself. A second Ctrl-C ends the process, and so does one that
/// `run` does not tell of: `cancelled` says whether its error does.
pub fn interruptible<T, E>(
    token: &crate::ext::CancelToken,
    cancelled: impl FnOnce(&E) -> bool,
    run: impl FnOnce() -> std::result::Result<T, E>,
) -> std::result::Result<T, E> {
    let signals = crate::env::signals::enter_run(token.clone());
    let ran = run();
    if let Some(signals) = signals {
        signals.end(ran.as_ref().is_err_and(cancelled));
    }
    ran
}

/// C free joins threads abandoned by bounded Rust shutdown, after finish().
pub fn env_server_join_abandoned(server: &crate::EnvServer) {
    server.join_abandoned();
}

/// Validate a binding's factory attributes through the shared branch checker.
pub fn env_factory_check<F: crate::EnvFactory>() -> Result<()> {
    crate::env::factory::check_branch_table::<F>()
}

/// Describe a C/C++ binding's instance with the shared facade and native identity.
pub fn describe_native<'a>(
    obj: impl Into<crate::Describable<'a>>,
    options: crate::DescribeOptions,
) -> Result<crate::Metadata> {
    crate::describe::metadata(
        obj.into(),
        options,
        &crate::describe::Host {
            component: "rlmesh-capi",
            language: "c",
            extra: Default::default(),
        },
    )
}
/// The JSON form of [`describe_native`].
pub fn describe_native_json<'a>(
    obj: impl Into<crate::Describable<'a>>,
    options: crate::DescribeJsonOptions<'a>,
) -> Result<String> {
    crate::describe::envelope(
        obj.into(),
        options,
        &crate::describe::Host {
            component: "rlmesh-capi",
            language: "c",
            extra: Default::default(),
        },
    )
}
/// A binding's model type form: declaration validation without constructing a policy.
pub fn model_declaration_describable(
    decl: crate::binding::model::PolicyDecl,
) -> Result<crate::Describable<'static>> {
    crate::describe::Describable::from_declaration(decl)
}
/// The cached description of a served env, for the C and C++ bindings.
pub fn env_server_native_describe_json(server: &crate::EnvServer) -> Result<String> {
    server.binding_description()
}

/// Factory serving with the same C/C++ Describe identity as [`describe_native`].
pub fn env_factory_native_serve<F: crate::EnvFactory>(
    factory: &mut F,
    address: &str,
    options: crate::EnvFactoryServeOptions,
    host_runtime: serde_json::Map<String, serde_json::Value>,
) -> Result<()> {
    crate::env::factory::serve_host(
        factory,
        address,
        options,
        &crate::describe::Host {
            component: "rlmesh-capi",
            language: "c",
            extra: host_runtime,
        },
    )
}

/// Build and start a binding's factory server without installing signal handlers.
pub fn env_factory_native_start<F: crate::EnvFactory>(
    factory: &mut F,
    address: &str,
    mut options: crate::EnvFactoryServeOptions,
    host_runtime: serde_json::Map<String, serde_json::Value>,
) -> Result<crate::EnvServer> {
    // Validate inputs before subscribing: a refused call must not consume a pre-fired token.
    crate::ext::ConnectAddress::env(address)?;
    crate::env::factory::bind_discriminants::<F>(&options.make_kwargs)?;
    // Subscribe once before any hooks; other operations may share the token, so don't poll its idle flag.
    let subscription = options.cancel.take().map(|token| token.subscribe());
    if subscription
        .as_ref()
        .is_some_and(crate::ext::CancelSubscription::fired)
    {
        return Err(crate::Error::Cancelled);
    }
    let server = crate::env::factory::prepare_serve(
        factory,
        address,
        &options,
        &crate::describe::Host {
            component: "rlmesh-capi",
            language: "c",
            extra: host_runtime,
        },
    )?;
    if subscription
        .as_ref()
        .is_some_and(crate::ext::CancelSubscription::fired)
    {
        // Cancellation wins over cleanup errors.
        let _ = server.shutdown();
        return Err(crate::Error::Cancelled);
    }
    server.start_subscribed(subscription)?;
    Ok(server)
}

/// Explicit per-call cancellation for native bindings.
pub mod calls;

/// Shared shutdown primitives for native bindings.
pub mod lifecycle {
    pub use crate::lifecycle::*;
}
