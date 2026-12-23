//! Serving a model on a session, and running it locally against an env.

use std::sync::Arc;
use std::time::Duration;

use crate::lifecycle::ShutdownTrigger;

use super::queue::Shared;
use super::{CancelWatcher, Model, ModelServeOptions};
use crate::{Error, Result};

pub(in crate::model) fn serve_blocking(
    shared: &Arc<Shared>,
    address: &str,
    options: ModelServeOptions,
    foreground: bool,
    cancels: Vec<crate::ext::CancelSubscription>,
) -> Result<()> {
    let started = crate::ext::or_cancelled(start(shared, address, options), &cancels);
    let (binding, service, join) = started?;
    tracing::info!(address = %crate::address::redact(&binding.address()), "model serving");
    let trigger = ShutdownTrigger::new();
    let stopped = trigger.clone();
    let serve = async move {
        let cancel = tokio_util::sync::CancellationToken::new();
        let stop = cancel.clone();
        let relay = tokio::spawn(async move {
            stopped.cancelled_owned().await;
            stop.cancel();
        });
        let result = binding.serve(service, join, cancel).await;
        relay.abort();
        result.map_err(crate::env::client::lockstep_error)
    };
    serve_until_stopped(shared, trigger, foreground, cancels, join, serve)
}

const SESSION_JOIN: Duration = Duration::from_secs(30);

type Started = (
    crate::lockstep::ModelBinding,
    Arc<crate::lockstep::ModelService<super::super::engine::AdaptedModelHandler>>,
    Duration,
);

fn start(shared: &Arc<Shared>, address: &str, options: ModelServeOptions) -> Result<Started> {
    let ModelServeOptions {
        name,
        options,
        cancel: _,
        ext: _,
        batching,
    } = options;
    let participant = match name.as_deref() {
        Some("") => return Err(Error::invalid_argument("name must not be empty")),
        Some(name) => format!("{}/{name}", address.trim_end_matches('/')),
        None => address.to_string(),
    };
    let address = participant.as_str();
    if !crate::address::is_v2(address) {
        let address = crate::address::redact(address);
        return Err(Error::invalid_argument(format!(
            "serve: {address:?} is a v1 model endpoint, which rlmesh 0.2 no longer serves; \
             serve on a participant address (e.g. 'lab:7447/policy')"
        )));
    }
    shared.admit()?;
    let serve = options.unwrap_or_default();
    serve.validate()?;
    let edition =
        crate::editions::resolve_workflow_edition(shared.decl.workflow_edition.as_deref())?;
    let handler = super::super::bridge::engine_handler(Arc::clone(shared));
    let describe = crate::describe::describe_json(
        crate::describe::Describable::built(shared),
        crate::describe::DescribeJsonOptions {
            ..Default::default()
        },
    )?;
    let service = Arc::new(
        crate::lockstep::ModelService::new(handler, describe)
            .declaring(Some(&edition))?
            .batching(batching.unwrap_or_default())?,
    );
    let binding =
        crate::drive::block_on_library(crate::lockstep::ModelBinding::bind_with(address, &serve))
            .map_err(crate::env::client::lockstep_error)?;
    Ok((
        binding,
        service,
        serve.close_timeout.unwrap_or(SESSION_JOIN),
    ))
}

fn serve_until_stopped(
    shared: &Arc<Shared>,
    trigger: ShutdownTrigger,
    foreground: bool,
    cancels: Vec<crate::ext::CancelSubscription>,
    close_timeout: Duration,
    serve: impl std::future::Future<Output = Result<()>>,
) -> Result<()> {
    let serve_id = crate::ext::or_cancelled(shared.register_serve(trigger.clone()), &cancels)?;
    let signals = foreground.then(|| crate::env::signals::enter(trigger.clone()));
    let watcher = CancelWatcher::start(cancels, trigger);
    let result = crate::drive::block_on_library(serve);
    shared.deregister_serve(serve_id);
    let cancelled = watcher.stop();
    let interrupted = signals.as_ref().is_some_and(|scope| scope.interrupted());
    drop(signals);
    let close = shared.close(Some(close_timeout));
    match (result, close) {
        (Err(err), _) => Err(err),
        (Ok(()), Err(err)) => Err(err),
        (Ok(()), Ok(())) if cancelled || interrupted => Err(Error::Cancelled),
        (Ok(()), Ok(())) => Ok(()),
    }
}

pub(crate) async fn run_local(
    model: &Model,
    options: super::super::worker::RunLocalOptions,
    cancellation: tokio_util::sync::CancellationToken,
    hooks: Arc<dyn crate::run::runtime::RuntimeHooks>,
) -> Result<crate::run::runtime::RuntimeReport> {
    let shared = model.shared();
    shared.check_not_reentrant("run")?;
    shared.admit()?;
    let _slot = shared.claim_run()?;
    let declared = super::super::local::Declared {
        model_chunk: shared.decl.native_chunk,
        has_chunk: Some(shared.decl.has_chunk()),
    };
    let mut handler = super::super::bridge::engine_handler(Arc::clone(shared));
    super::super::local::run_local_declared(&mut handler, options, declared, cancellation, hooks)
        .await
}
