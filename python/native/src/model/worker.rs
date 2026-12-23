use pyo3::prelude::*;
use rlmesh::binding::model::{AdaptedModelHandler, ModelHandler, RouteResolver};
use std::sync::Arc;
use std::time::Duration;

use super::route::{PyRouteResolver, RouteEnvs};
use super::{LastPyError, ParsedRunOptions, PyModel, PyPredict, model_runtime};
use crate::types::to_py_err;

fn named<T>(
    options: &Bound<'_, pyo3::types::PyDict>,
    key: &str,
    of: impl FnOnce(&str) -> Option<T>,
    names: &str,
) -> PyResult<Option<T>> {
    let Some(value) = options.get_item(key)?.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    let name = value.extract::<String>()?;
    of(&name)
        .map(Some)
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err(format!("{key} {name:?}: {names}")))
}

impl PyModel {
    fn build_handler(&self, last_error: &LastPyError) -> Box<dyn ModelHandler> {
        if self.random {
            return Box::<rlmesh::binding::model::RandomSampleHandler>::default();
        }
        if let Some((address, timeout)) = &self.served {
            return Box::new(rlmesh::lockstep::ServedModel::new(
                address.clone(),
                *timeout,
            ));
        }
        let nested = crate::gate::attach(|py| {
            let held = self.inners.lock().expect("inner models lock poisoned");
            let inners: Vec<_> = held.iter().map(|(k, m)| (*k, m.clone_ref(py))).collect();
            drop(held);
            (!inners.is_empty()).then(|| {
                crate::nested::Nested::new(
                    inners
                        .iter()
                        .map(|(key, inner)| {
                            (
                                *key,
                                inner.borrow(py).build_handler(&LastPyError::default()),
                            )
                        })
                        .collect(),
                )
            })
        });
        let envs = RouteEnvs::default();
        let predict = crate::gate::attach(|py| PyPredict {
            predict_fn: self.predict_fn.clone_ref(py),
            predict_chunk_fn: self.predict_chunk_fn.as_ref().map(|cb| cb.clone_ref(py)),
            predict_batch_fn: self.predict_batch_fn.as_ref().map(|cb| cb.clone_ref(py)),
            predict_chunk_batch_fn: self
                .predict_chunk_batch_fn
                .as_ref()
                .map(|cb| cb.clone_ref(py)),
            preprocess_fns: self.preprocess_fns.clone_ref(py),
            allow_fusion: self.allow_fusion,
            stacks_batches: self.stacks_batches,
            native_chunk: self.native_chunk,
            on_episode_end: self.on_episode_end.as_ref().map(|cb| cb.clone_ref(py)),
            on_close: self.on_close.as_ref().map(|cb| cb.clone_ref(py)),
            on_route_drop: self.on_route_drop.as_ref().map(|cb| cb.clone_ref(py)),
            short_warned: Default::default(),
            edge: rlmesh::binding::Edge::of_model(),
            last_error: last_error.clone(),
            reset_options_fn: self.reset_options_fn.as_ref().map(|cb| cb.clone_ref(py)),
            nested: nested.clone(),
            envs: envs.clone(),
            name: self.name.clone(),
        });
        let resolver: Option<Arc<dyn RouteResolver>> =
            self.configure_fn.as_ref().map(|configure| {
                let configure_fn = crate::gate::attach(|py| configure.clone_ref(py));
                Arc::new(PyRouteResolver {
                    configure_fn,
                    envs,
                    spec_fn: crate::gate::attach(|py| {
                        self.spec_fn.as_ref().map(|f| f.clone_ref(py))
                    }),
                }) as Arc<dyn RouteResolver>
            });
        let handler = Box::new(AdaptedModelHandler::new(Arc::new(predict), resolver));
        match nested {
            Some(nested) => Box::new(crate::nested::NestedHandler {
                outer: handler,
                nested,
            }),
            None => handler,
        }
    }

    pub(super) fn run_options(
        &self,
        options: &Bound<'_, pyo3::types::PyDict>,
    ) -> PyResult<ParsedRunOptions> {
        macro_rules! option {
            ($key:literal, $ty:ty) => {
                options
                    .get_item($key)?
                    .filter(|v| !v.is_none())
                    .map(|v| v.extract::<$ty>())
                    .transpose()?
            };
        }
        for (old, new) in REMOVED_RUN_SETTINGS {
            if options.contains(old)? {
                return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                    "{old} is gone in rlmesh 0.2: {new}"
                )));
            }
        }
        let nonnegative = |name: &str, v: i128| -> PyResult<u64> {
            u64::try_from(v).map_err(|_| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "{name} must be >= 0 and <= {}, got {v}",
                    u64::MAX
                ))
            })
        };
        let episodes = option!("episodes", i128)
            .map(|v| nonnegative("episodes", v))
            .transpose()?;
        let seeds = option!("seeds", Vec<i64>);
        let max_episode_steps = option!("max_episode_steps", i128)
            .map(|v| nonnegative("max_episode_steps", v))
            .transpose()?;
        let max_episode = option!("max_episode_seconds", f64)
            .map(|v| rlmesh::binding::max_episode_from_secs(v).map_err(to_py_err))
            .transpose()?;
        let clock = match options.get_item("clock")?.filter(|v| !v.is_none()) {
            Some(clock) => Some(
                clock
                    .cast::<crate::clock::PyClock>()
                    .map_err(|_| {
                        pyo3::exceptions::PyTypeError::new_err(format!(
                            "clock must be a rlmesh.Clock (Clock.stepped() or Clock.wall()), got {}",
                            clock.get_type().name().map_or_else(|_| "?".into(), |n| n.to_string())
                        ))
                    })?
                    .get()
                    .clock,
            ),
            None => None,
        };
        let duration = options
            .get_item("duration")?
            .filter(|v| !v.is_none())
            .map(|v| crate::clock::duration("duration", &v))
            .transpose()?;
        let mode = named(
            options,
            "mode",
            rlmesh::RunMode::from_name,
            "command or shadow",
        )?;
        let resume = named(
            options,
            "resume",
            rlmesh::Resume::from_name,
            "manual or auto",
        )?;
        let classes = "scripted, model or operator";
        let priority = named(options, "priority", rlmesh::Priority::from_name, classes)?;
        let trial_index_base = nonnegative(
            "trial_index_base",
            option!("trial_index_base", i128).unwrap_or(0),
        )?;
        Ok(ParsedRunOptions {
            options: rlmesh::RunOptions {
                episodes,
                seeds,
                max_episode_steps,
                max_episode,
                clock,
                trial_index_base,
                close_env: option!("close_env", bool).unwrap_or(false),
                duration,
                mode,
                priority,
                resume,
                ..Default::default()
            },
            base_seed: option!("base_seed", i64),
            seed_key: option!("seed_key", String),
        })
    }

    pub(super) fn prepared(
        &self,
        exclusive: bool,
        last_error: &LastPyError,
    ) -> rlmesh::binding::model::PreparedModel {
        rlmesh::binding::model::PreparedModel {
            handler: self.build_handler(last_error),
            presentation: None,
            run_gate: if exclusive {
                self.run_gate.clone()
            } else {
                Arc::default()
            },
            run_lease: None,
            cadence: self.cadence,
            workflow_edition: None,
            has_chunk: if self.random {
                Some(false)
            } else {
                self.served
                    .is_none()
                    .then_some(self.predict_chunk_fn.is_some())
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn serve_on_session(
        &self,
        py: Python<'_>,
        address: &str,
        name: &str,
        workflow_edition: Option<&str>,
        batching: rlmesh::BatchOptions,
        close: Duration,
        envelope: Option<&str>,
        serve: rlmesh::ServeOptions,
    ) -> PyResult<()> {
        let participant = if address.trim().is_empty() {
            name.to_string()
        } else {
            format!("{}/{name}", address.trim().trim_end_matches('/'))
        };
        let describe = envelope.map(str::to_owned).unwrap_or_else(|| {
            rlmesh::binding::peer_info_override()
                .and_then(|info| info.extra.get(rlmesh::DESCRIBE_METADATA_KEY).cloned())
                .unwrap_or_default()
        });
        let service = Arc::new(
            rlmesh::lockstep::ModelService::new(
                self.build_handler(&LastPyError::default()),
                describe,
            )
            .declaring(workflow_edition)
            .and_then(|service| service.batching(batching))
            .map_err(to_py_err)?,
        );
        let serving = Arc::clone(&self.serving);
        let shutdown = rlmesh::binding::lifecycle::ShutdownTrigger::new();
        let _sigterm = rlmesh::binding::foreground_sigterm_scope(shutdown.clone());
        crate::gate::detach(py, || {
            model_runtime().block_on(async move {
                let binding = rlmesh::lockstep::ModelBinding::bind_with(&participant, &serve)
                    .await
                    .map_err(crate::session::gym_err)?;
                {
                    let mut serving = serving.lock().expect("serving lock poisoned");
                    if serving.stopped {
                        shutdown.trigger("model closed");
                    }
                    serving.triggers.push(shutdown.clone());
                }
                crate::server::py_env_server::spawn_signal_shutdown(shutdown.clone());
                let cancel = tokio_util::sync::CancellationToken::new();
                let stop = {
                    let (shutdown, cancel) = (shutdown.clone(), cancel.clone());
                    tokio::spawn(async move {
                        shutdown.cancelled_owned().await;
                        cancel.cancel();
                    })
                };
                tracing::info!(address = %binding, "model serving");
                let mut serve = std::pin::pin!(binding.serve(service, close, cancel.clone()));
                let mut poll = crate::client::signal_poll();
                let mut interrupted = None;
                let result = loop {
                    tokio::select! {
                        // The serve can drain before the poll sees Ctrl-C, which must still raise.
                        result = &mut serve => break interrupted
                            .map_or_else(crate::client::check_signals, Err)
                            .and_then(|()| result.map_err(crate::session::gym_err)),
                        _ = poll.tick() => {
                            if let Err(err) = crate::client::check_signals() {
                                if interrupted.is_some() {
                                    rlmesh::binding::end_by_interrupt();
                                }
                                cancel.cancel();
                                interrupted = Some(err);
                            }
                        }
                    }
                };
                stop.abort();
                result
            })
        })
    }
}

const REMOVED_RUN_SETTINGS: [(&str, &str); 3] = [
    (
        "execution_horizon",
        "clock=rlmesh.Clock.stepped(replan_every=...), the ticks run from each chunk",
    ),
    (
        "inference_delay",
        "clock=rlmesh.Clock.stepped(latency=...), the simulated latency in ticks",
    ),
    (
        "prefetch_lead",
        "clock=rlmesh.Clock.stepped(latency=...), the simulated latency in ticks: \
         prefetch_lead=n is latency=n + 1",
    ),
];
