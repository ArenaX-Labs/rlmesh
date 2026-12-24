//! Plumbing for the in-repo bindings (the Python extension and the C ABI).

/// Python's `__dlpack__` still asks for the legacy capsule when a consumer gives no `max_version`.
pub mod dlpack {
    pub use crate::dlpack::{DLManagedTensor, export_legacy, import_legacy};
}

pub mod env;
pub mod settings {
    pub use crate::settings::{episode_capacity, mistyped, validation_policy};
}
pub mod lock {
    pub use crate::lock::{Mutex, MutexGuard, holds_one, lend};
}
pub mod model;

pub use crate::run::{CadenceDecl, Replan, max_episode_from_secs, resolve_execution_horizon};

pub use async_trait::async_trait;

pub use crate::editions::{
    CURRENT_WORKFLOW_EDITION, Edition, EditionDefaults, defaults as edition_defaults,
    renamed_edition_hint,
};
pub use crate::editions::{
    described_driver_defaults, resolve_workflow_edition, validate_workflow_edition,
};
pub use crate::per_process::PerProcess;
pub use rlmesh_session::wire::version::PROTOCOL_GENERATION;

pub use crate::ready::{Announce, Ready, set_ready_hook};

use crate::{Error, Result, Tensor, Value};

pub type AdvisoryHook = Box<dyn Fn(&str) + Send + Sync>;
pub static ADVISORY_HOOK: std::sync::OnceLock<AdvisoryHook> = std::sync::OnceLock::new();

pub fn space_spec_from_wire(spec: rlmesh_spaces::SpaceSpec) -> crate::spaces::SpaceSpec {
    crate::spaces::SpaceSpec::from_wire(spec)
}

pub fn space_spec_wire(spec: &crate::spaces::SpaceSpec) -> &rlmesh_spaces::SpaceSpec {
    spec.wire()
}

pub fn tuple_spaces(spec: &crate::spaces::SpaceSpec) -> Vec<crate::spaces::SpaceSpec> {
    match &spec.wire().spec {
        Some(rlmesh_spaces::spaces::SpaceKind::Tuple(tuple)) => tuple
            .spaces
            .iter()
            .cloned()
            .map(crate::spaces::SpaceSpec::from_wire)
            .collect(),
        _ => Vec::new(),
    }
}

pub fn tensor_from_core(tensor: rlmesh_spaces::Tensor) -> Result<Tensor> {
    if tensor.dtype() == rlmesh_spaces::DType::Unspecified {
        return Err(Error::invalid_argument("tensor dtype must be specified"));
    }
    Ok(Tensor::wrap(tensor))
}

pub fn tensor_core(tensor: &Tensor) -> &rlmesh_spaces::Tensor {
    tensor.core()
}

pub fn box_elementwise(
    low: &[crate::spaces::Bound],
    high: &[crate::spaces::Bound],
    shape: Vec<i64>,
    options: crate::spaces::BoxOptions,
) -> Result<crate::spaces::Box> {
    let spec = crate::spaces::box_space::box_elementwise_spec(low, high, shape, options.dtype)?;
    crate::spaces::Box::from_spec(spec)
}

/// `Err` is an integer beyond 64 bits, as its nearest float.
pub fn box_uniform(
    low: std::result::Result<crate::spaces::Bound, f64>,
    high: std::result::Result<crate::spaces::Bound, f64>,
    shape: Vec<i64>,
    options: crate::spaces::BoxOptions,
) -> Result<crate::spaces::Box> {
    let spec = crate::spaces::box_space::box_spec(low, high, shape, options.dtype)?;
    crate::spaces::Box::from_spec(spec)
}

pub use crate::value::space_codec::{value_from_space, value_to_space};

pub use crate::value::place::{Edge, Fit, Place, range};

pub use crate::value::meta_codec::{metadata_from_wire, metadata_to_wire};

pub fn json_to_value(json: serde_json::Value) -> Value {
    crate::specs::json_to_value(json)
}

pub use crate::address::refusal as address_refusal;

pub use crate::run::runtime::{TRIAL_INDEX_OPTION, episode_seed};

pub use crate::run::runtime::{
    ActionReceivedEvent, EpisodeCompletedEvent, EpisodeStartedEvent, HookError, NoopRuntimeHooks,
    ObservationEmittedEvent, RuntimeHooks, RuntimeReport, SessionStartedEvent, StepCompletedEvent,
    telemetry,
};
pub use tokio_util::sync::CancellationToken;

pub mod report {
    pub use crate::run::report::*;
}

pub mod routes {
    pub use crate::run::routes::{Route, in_route, merge_results, run_routes, run_routes_prepared};
}

pub mod artifacts {
    pub use crate::recorder::artifacts::*;
}

pub use crate::drive::{block_on_library, runtime as library_runtime};

#[doc(hidden)]
pub use crate::run::runtime;

pub fn env_contract_from_wire(wire: &rlmesh_spaces::EnvContract) -> Result<crate::EnvContract> {
    crate::EnvContract::from_wire(wire)
}

pub fn env_contract_to_wire(contract: &crate::EnvContract) -> Result<rlmesh_spaces::EnvContract> {
    contract.to_wire()
}

/// SIGINT stays Python's, unless it would end the process, and the env would not be closed.
pub fn foreground_sigterm_scope(
    trigger: crate::lifecycle::ShutdownTrigger,
) -> crate::env::signals::SignalScope {
    let sigint = crate::env::signals::interrupts_by_default();
    crate::env::signals::enter_with(trigger, sigint)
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

/// Runs `set`, by which the program's language sets another handler of its own for SIGINT, and keeps
/// the native ones that lie over it: a library's, and what [`note_interrupts`] needs.
pub fn keep_the_native<R>(set: impl FnOnce() -> R) -> R {
    crate::env::signals::keep_the_native(set)
}

/// The result is ready once a Ctrl-C came after this call, whoever handles it.
#[cfg(unix)]
pub fn interrupted() -> impl Future<Output = ()> + Send + 'static {
    crate::env::signals::interrupted()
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

pub fn default_signal(signal: i32) {
    crate::env::signals::to_default(signal);
}

pub fn end_by_signal(signal: i32) {
    crate::env::signals::end_by(signal);
}

/// `ident` is a `pthread_t`.
pub fn wake_thread(ident: u64) {
    crate::env::signals::wake(ident);
}

/// [`wake_thread`] twice more, a moment later.
pub fn wake_thread_later(ident: u64) {
    // Without a thread to be had, the first one has to do.
    let _ = std::thread::Builder::new()
        .name("rlmesh-wake".to_string())
        .spawn(move || {
            for wait in [20, 200] {
                std::thread::sleep(std::time::Duration::from_millis(wait));
                crate::env::signals::wake(ident);
            }
        });
}

/// For a second Ctrl-C while a stop waits on a call that will not return.
pub fn end_by_interrupt() -> ! {
    crate::env::signals::end_by_interrupt()
}

pub fn adapter_json_format(value: &serde_json::Value) -> Result<String> {
    crate::adapters::format_json(value)
}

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

    /// Keeps the author's text where the variant carries none, such as a timeout.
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

    pub fn payload<T: std::any::Any>(&self) -> Option<&T> {
        self.payload.downcast_ref()
    }

    pub fn error(&self) -> &Error {
        &self.error
    }
}

pub use crate::warnings::check_cancelled as check_model_call;

impl PartialEq for AttachedError {
    fn eq(&self, other: &Self) -> bool {
        self.error == other.error && std::sync::Arc::ptr_eq(&self.payload, &other.payload)
    }
}
impl Eq for AttachedError {}

pub fn emit_warning(category: crate::WarningCategory, message: String) -> Result<()> {
    crate::warnings::warn(category, message)
}

pub fn env_server_binding_host(
    server: &crate::EnvServer,
    component: &'static str,
    language: &'static str,
    extra: serde_json::Map<String, serde_json::Value>,
) -> Result<()> {
    server.binding_host(component, language, extra)
}

/// Nothing may wait for `server` there.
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

pub fn env_server_ask_to_stop(server: &crate::EnvServer) {
    server.shutdown_handle().trigger("local shutdown");
}

/// Joins the threads a bounded shutdown abandoned, after `finish()`.
pub fn env_server_join_abandoned(server: &crate::EnvServer) {
    server.join_abandoned();
}

pub use crate::env::factory::check_branch_table as env_factory_check;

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
pub fn model_declaration_describable(
    decl: crate::binding::model::PolicyDecl,
) -> Result<crate::Describable<'static>> {
    crate::describe::Describable::from_declaration(decl)
}
pub fn env_server_native_describe_json(server: &crate::EnvServer) -> Result<String> {
    server.binding_description()
}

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

/// Installs no signal handlers.
pub fn env_factory_native_start<F: crate::EnvFactory>(
    factory: &mut F,
    address: &str,
    mut options: crate::EnvFactoryServeOptions,
    host_runtime: serde_json::Map<String, serde_json::Value>,
) -> Result<crate::EnvServer> {
    // Validate inputs before subscribing: a refused call must not consume a pre-fired token.
    crate::ext::ConnectAddress::env(address)?;
    crate::env::factory::bind_discriminants::<F>(&options.make_kwargs)?;
    // Before any hook: another call may share the token, so its idle flag says nothing.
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
    );
    let server = crate::ext::or_cancelled(server, subscription.as_slice())?;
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

pub mod calls;

pub mod lifecycle {
    pub use crate::lifecycle::*;
}
