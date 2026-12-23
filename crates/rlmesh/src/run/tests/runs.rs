use super::*;

#[test]
fn a_float_time_limit_is_unlimited_at_infinity_and_refuses_nan_and_below_zero() {
    let read = crate::binding::max_episode_from_secs;
    assert_eq!(read(1.5).unwrap(), Duration::from_millis(1500));
    assert_eq!(read(0.0).unwrap(), Duration::ZERO);
    for unlimited in [f64::INFINITY, f64::MAX] {
        assert_eq!(read(unlimited).unwrap(), Duration::MAX);
    }
    for (seconds, shown) in [
        (f64::NAN, "nan"),
        (-1.0, "-1.0"),
        (f64::NEG_INFINITY, "-inf"),
    ] {
        assert_eq!(
            read(seconds).unwrap_err().to_string(),
            format!("max_episode_seconds must be > 0, got {shown}")
        );
    }
}

#[test]
fn model_run_drives_a_borrowed_local_env_and_calls_hooks_on_this_thread() {
    let model = ones();
    let mut env = Steps::new();
    let closes = Arc::clone(&env.closes);
    let mut log = Log::default();
    let result = model
        .run(
            &mut env,
            RunOptions {
                seeds: Some(vec![10, 11]),
                hooks: Some(&mut log),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(result.num_episodes(), 2);
    assert_eq!(result.total_steps(), 6);
    assert_eq!(result.mean_reward(), 3.0);
    assert_eq!(result.success_rate(), Some(1.0));
    let first = &result.episodes[0];
    assert_eq!(
        (first.index, first.seed, first.trial),
        (0, Some(10), Some(0))
    );
    assert!(first.terminated && !first.truncated);
    assert!(!result.telemetry.is_empty());
    assert_eq!(log.calls, expected_two_episodes());
    assert!(
        log.async_context.iter().all(|inside| !inside),
        "sync hooks run outside any async context"
    );
    let context = log.context.take().unwrap();
    assert_eq!(
        context.num_envs().unwrap(),
        1,
        "a native context outlives its run"
    );
    assert!(context.contract().unwrap().is_some());
    assert_eq!(closes.load(Ordering::SeqCst), 0, "the env is borrowed");
    model.run(&mut env, RunOptions::default()).unwrap();
    model
        .run(
            &mut env,
            RunOptions {
                close_env: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(closes.load(Ordering::SeqCst), 1, "close_env closes it");
    model.close().unwrap();
}

#[test]
fn model_run_async_runs_under_any_executor_with_hooks_inside_the_future() {
    let model = ones();
    let mut env = Steps::new();
    let mut log = Log::default();
    let future = model.run_async(
        &mut env,
        RunOptions {
            seeds: Some(vec![10, 11]),
            hooks: Some(&mut log),
            ..Default::default()
        },
    );
    fn assert_send<T: Send>(_: &T) {}
    assert_send(&future);
    let result = futures::executor::block_on(future).unwrap();
    assert_eq!(result.num_episodes(), 2);
    assert_eq!(log.calls, expected_two_episodes());
    assert!(log.async_context.iter().all(|inside| *inside));
}

#[test]
fn a_run_dials_an_address_or_an_env_server() {
    let model = ones();
    let server = EnvServer::new(Steps::new(), quick()).unwrap();
    server.start().unwrap();
    let by_address = model.run(server.address(), RunOptions::default()).unwrap();
    assert_eq!(by_address.num_episodes(), 1);
    let by_server = run(
        &model,
        &server,
        RunOptions {
            episodes: Some(2),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(by_server.num_episodes(), 2);
    server.shutdown().unwrap();
    let bare = EnvServer::new(
        Steps::new(),
        EnvServerOptions {
            address: Some(":0".into()),
            ..quick()
        },
    )
    .unwrap();
    bare.start().unwrap();
    let (host, name) = bare.address().rsplit_once('/').unwrap();
    assert_eq!(name, "env");
    let by_host = model.run(host, RunOptions::default()).unwrap();
    assert_eq!((by_host.num_episodes(), by_host.total_steps()), (1, 3));
    bare.shutdown().unwrap();
}

#[test]
fn a_run_refuses_an_address_that_is_none_and_names_the_right_one() {
    let model = ones();
    for (address, text) in [
        (
            "5555",
            "Model.run: \"5555\" is a bare port, which names no host: write \":5555\" for this \
             machine's port 5555 (or \"host:5555\")",
        ),
        (
            "https://127.0.0.1:1",
            "Model.run: \"https://127.0.0.1:1\" has a scheme, as addresses of RLMesh 0.1 had: \
             write \"host:port/env\", with 0.2 on both sides",
        ),
        (
            "127.0.0.1",
            "Model.run: \"127.0.0.1\" has no port: write \"127.0.0.1:7447/env\", with the server's \
             port",
        ),
    ] {
        let error = model.run(address, RunOptions::default()).unwrap_err();
        assert_eq!(error.class(), ErrorClass::ValueError, "{address}");
        assert_eq!(error.to_string(), text);
    }
}

#[test]
fn a_failed_route_leaves_its_siblings_running_against_a_shared_served_model() {
    use crate::binding::routes::{Route, merge_results, run_routes};
    use crate::lockstep::{ModelBinding, ModelService};

    let runtime = drive::runtime();
    let binding = runtime.block_on(ModelBinding::bind(":0/random")).unwrap();
    let address = binding.address();
    let stop = tokio_util::sync::CancellationToken::new();
    let service = ModelService::new(
        crate::model::random::RandomSampleHandler::default(),
        String::new(),
    );
    let served =
        runtime.spawn(binding.serve(Arc::new(service), Duration::from_secs(5), stop.clone()));
    let model =
        crate::RemoteModel::new(crate::RemoteModelOptions::default().address(address)).unwrap();
    let servers: Vec<EnvServer> = (0..4)
        .map(|route| {
            let mut env = Steps::new();
            env.fail_at = (route == 2).then_some(2);
            let server = EnvServer::new(env, quick()).unwrap();
            server.start().unwrap();
            server
        })
        .collect();
    let routes = |base_seed| {
        servers
            .iter()
            .enumerate()
            .map(|(route, server)| Route {
                base_seed,
                ..Route::new(
                    server,
                    RunOptions {
                        episodes: Some(3),
                        trial_index_base: 3 * route as u64,
                        ..Default::default()
                    },
                )
            })
            .collect::<Vec<_>>()
    };

    let results = run_routes(&model, routes(Some(7))).unwrap();

    let verdicts: Vec<bool> = results.iter().map(Result::is_ok).collect();
    assert_eq!(verdicts, [true, true, false, true]);
    let failure = results[2].as_ref().unwrap_err().to_string();
    assert!(
        failure.contains("env.step failed at runtime step 2: ") && failure.contains("env gone"),
        "{failure}"
    );
    let merged = merge_results(results.iter().flatten());
    let trials: Vec<Option<i64>> = merged.episodes.iter().map(|e| e.trial).collect();
    assert_eq!(trials, [0, 1, 2, 3, 4, 5, 9, 10, 11].map(Some));
    let indices: Vec<i64> = merged.episodes.iter().map(|e| e.index).collect();
    assert_eq!(indices, (0..9).collect::<Vec<_>>());
    let contract_id = servers[0].env_contract().id().to_string();
    for episode in &merged.episodes {
        let slot = episode.trial.unwrap() as u64;
        assert_eq!(
            episode.seed,
            Some(crate::run::runtime::episode_seed(7, &contract_id, slot))
        );
    }

    let error = run_routes(&ones(), routes(None)).unwrap_err();
    assert_eq!(error.class(), ErrorClass::ValueError, "{error}");

    for server in servers {
        server.shutdown().unwrap();
    }
    stop.cancel();
    runtime.block_on(served).unwrap().unwrap();
}

#[test]
fn zero_episodes_never_touch_the_env_but_fire_the_run_hooks() {
    let model = ones();
    let mut env = Steps::new();
    let resets = Arc::clone(&env.resets);
    let mut log = Log::default();
    let result = model
        .run(
            &mut env,
            RunOptions {
                episodes: Some(0),
                hooks: Some(&mut log),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(result, RunResult::default());
    assert!(resets.lock().unwrap().is_empty());
    assert_eq!(
        log.calls,
        vec!["run_start contract=false num_envs=1", "run_end episodes=0"]
    );
    let result = model
        .run(
            "tcp://127.0.0.1:1",
            RunOptions {
                seeds: Some(Vec::new()),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(result.num_episodes(), 0, "seeds=[] is zero episodes");
}

#[test]
fn a_hook_error_aborts_the_run_and_on_run_end_still_fires() {
    let model = ones();
    let mut env = Steps::new();
    let mut log = Log {
        fail_on_step: Some(1),
        ..Default::default()
    };
    let error = model
        .run(
            &mut env,
            RunOptions {
                episodes: Some(2),
                hooks: Some(&mut log),
                ..Default::default()
            },
        )
        .unwrap_err();
    assert_eq!(error.to_string(), "hook failed");
    assert_eq!(error.class(), ErrorClass::ValueError);
    assert_eq!(log.calls.last().unwrap(), "run_end episodes=0");
    model.run(&mut env, RunOptions::default()).unwrap();
}

#[test]
fn options_are_checked_before_anything_dials() {
    let model = ones();
    let refused = |options: RunOptions<'_>| {
        let error = model.run("tcp://127.0.0.1:1", options).unwrap_err();
        assert_eq!(error.class(), ErrorClass::ValueError, "{error}");
        error.to_string()
    };
    assert_eq!(
        refused(RunOptions {
            episodes: Some(2),
            seeds: Some(vec![1]),
            ..Default::default()
        }),
        "episodes=2 does not match len(seeds)=1: pass one seed per episode, or only one of \
         the two"
    );
    assert_eq!(
        refused(RunOptions {
            clock: Clock::stepped().replan_every(0).into(),
            ..Default::default()
        }),
        "replan_every must be at least 1 tick, got 0"
    );
    assert_eq!(
        refused(RunOptions {
            clock: Clock::stepped().replan_every(1025).into(),
            ..Default::default()
        }),
        "replan_every=1025 ticks is above the most a run replans after, 1024"
    );
    assert_eq!(
        refused(RunOptions {
            max_episode_steps: Some(0),
            ..Default::default()
        }),
        "max_episode_steps must be >= 1, got 0"
    );
    assert!(
        refused(RunOptions {
            max_episode_steps: Some(u64::MAX),
            ..Default::default()
        })
        .starts_with("max_episode_steps must be <= 9223372036854775807")
    );
    assert_eq!(
        refused(RunOptions {
            max_episode: Some(Duration::ZERO),
            ..Default::default()
        }),
        "max_episode_seconds must be > 0, got 0.0"
    );
    assert!(
        refused(RunOptions {
            clock: Clock::stepped().latency(u32::MAX).into(),
            ..Default::default()
        })
        .starts_with("latency=4294967295 ticks exceeds replan_every=1 ticks")
    );
    assert!(
        refused(RunOptions {
            clock: Clock::stepped().replan_every(3).latency(4).into(),
            ..Default::default()
        })
        .starts_with("latency=4 ticks exceeds replan_every=3 ticks")
    );
    assert!(
        refused(RunOptions {
            clock: Clock::wall().into(),
            ..Default::default()
        })
        .starts_with("tcp://127.0.0.1:1 is not a robot's address")
    );
    assert_eq!(
        refused(RunOptions {
            duration: Some(Duration::from_secs(1)),
            mode: Some(crate::RunMode::Shadow),
            ..Default::default()
        }),
        "duration, mode are refused: they belong to the wall clock, and this run is on the \
         stepped clock, which runs episodes against an env"
    );
    assert_eq!(
        refused(RunOptions {
            clock: Clock::wall().into(),
            episodes: Some(3),
            ..Default::default()
        }),
        "episodes is refused: it belongs to the stepped clock, and this run is on the wall \
         clock, which drives a robot for its duration or until it is stopped, with no episodes"
    );
}

#[test]
fn a_model_runs_one_run_at_a_time() {
    struct Reenter<'m>(&'m Model, Option<Error>);
    impl RunHooks for Reenter<'_> {
        fn on_episode_start(&mut self, _episode: i64, _seed: Option<i64>) -> Result<crate::Flow> {
            let mut env = Steps::new();
            self.1 = self.0.run(&mut env, RunOptions::default()).err();
            Ok(crate::Flow::Continue)
        }
    }
    let model = ones();
    let mut env = Steps::new();
    let mut hooks = Reenter(&model, None);
    model
        .run(
            &mut env,
            RunOptions {
                hooks: Some(&mut hooks),
                ..Default::default()
            },
        )
        .unwrap();
    let error = hooks.1.unwrap();
    assert_eq!(error.class(), ErrorClass::RuntimeError, "{error}");
    assert!(error.to_string().contains("already in progress"), "{error}");
}

#[test]
fn a_fired_cancel_token_fails_the_call() {
    let model = ones();
    let mut env = Steps::new();
    let cancel = crate::ext::CancelToken::new();
    cancel.cancel();
    let error = model
        .run(
            &mut env,
            RunOptions {
                cancel: Some(cancel.clone()),
                ..Default::default()
            },
        )
        .unwrap_err();
    assert_eq!(error.class(), ErrorClass::KeyboardInterrupt);
    model
        .run(
            &mut env,
            RunOptions {
                cancel: Some(cancel),
                ..Default::default()
            },
        )
        .unwrap();
}

#[test]
fn sync_calls_refuse_async_code_naming_the_twin() {
    fn call() -> Result<RunResult> {
        ones().run(&mut Steps::new(), RunOptions::default())
    }
    struct Nested;
    impl RunHooks for Nested {
        fn on_step(&mut self, _: &StepEvent) -> Result<crate::Flow> {
            call().map(|_| crate::Flow::Continue)
        }
    }
    let nested = |asynchronous: bool| {
        let model = ones();
        let mut env = Steps::new();
        let options = RunOptions {
            hooks: Some(&mut Nested),
            ..Default::default()
        };
        if asynchronous {
            futures::executor::block_on(model.run_async(&mut env, options))
        } else {
            model.run(&mut env, options)
        }
    };
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let handle = runtime.handle().clone();
    let results = [
        (
            "task",
            runtime.block_on(async { tokio::spawn(async { call() }).await.unwrap() }),
        ),
        (
            "block_in_place",
            runtime.block_on(async {
                tokio::spawn(async { tokio::task::block_in_place(call) })
                    .await
                    .unwrap()
            }),
        ),
        (
            "spawn_blocking",
            runtime.block_on(async { tokio::task::spawn_blocking(call).await.unwrap() }),
        ),
        (
            "entered_thread",
            std::thread::spawn(move || {
                let _guard = handle.enter();
                call()
            })
            .join()
            .unwrap(),
        ),
        ("root", runtime.block_on(async { call() })),
        ("sync_hook", nested(false)),
        ("async_hook", nested(true)),
    ];
    let refused = "RuntimeError: Model::run() blocks; call Model::run_async() from async code";
    let observed: Vec<_> = results
        .into_iter()
        .map(|(context, result)| {
            let outcome = match result {
                Ok(result) => format!("episodes={}", result.num_episodes()),
                Err(error) => format!("{}: {error}", error.class().name()),
            };
            (context, outcome)
        })
        .collect();
    assert_eq!(
        observed,
        [
            ("task", refused.to_string()),
            ("block_in_place", refused.to_string()),
            ("spawn_blocking", refused.to_string()),
            ("entered_thread", "episodes=1".to_string()),
            ("root", "episodes=1".to_string()),
            ("sync_hook", "episodes=1".to_string()),
            ("async_hook", refused.to_string()),
        ]
    );
}

#[test]
fn a_token_fired_inside_a_step_cancels_the_run_and_ends_its_episode() {
    struct CancelInStep(Steps, Option<crate::ext::CancelToken>, bool);
    impl Env for CancelInStep {
        fn observation_space(&self) -> Space {
            self.0.observation_space()
        }
        fn action_space(&self) -> Space {
            self.0.action_space()
        }
        fn reset(
            &mut self,
            seed: Option<i64>,
            options: Option<&InfoDict>,
        ) -> Result<(Value, InfoDict)> {
            self.2 = false;
            self.0.reset(seed, options)
        }
        fn step(&mut self, action: Option<Value>) -> Result<(Value, f64, bool, bool, InfoDict)> {
            if let Some(token) = self.1.take() {
                token.cancel();
                self.2 = true;
            }
            let (observation, reward, terminated, truncated, info) = self.0.step(action)?;
            Ok((observation, reward, terminated && !self.2, truncated, info))
        }
    }
    let (model, ends, _) = counting();
    let token = crate::ext::CancelToken::new();
    let mut env = CancelInStep(Steps::new(), Some(token.clone()), false);
    let mut log = Log::default();
    let error = model
        .run(
            &mut env,
            RunOptions {
                cancel: Some(token),
                hooks: Some(&mut log),
                ..Default::default()
            },
        )
        .unwrap_err();
    assert_eq!(error.class(), ErrorClass::KeyboardInterrupt);
    assert_eq!(ends.load(Ordering::SeqCst), 1);
    let run_ends: Vec<_> = log
        .calls
        .iter()
        .filter(|call| call.starts_with("run_end"))
        .collect();
    assert_eq!(run_ends, ["run_end episodes=0"]);
    assert_eq!(
        model
            .run(&mut env, RunOptions::default())
            .unwrap()
            .num_episodes(),
        1
    );
}

#[test]
fn a_factory_target_builds_one_env_when_needed_and_closes_it() {
    let model = ones();
    let mut factory = Factory {
        closes: Arc::default(),
        made: 0,
    };
    model
        .run(
            EnvTarget::factory(&mut factory),
            RunOptions {
                episodes: Some(0),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(factory.made, 0, "zero episodes builds none");
    let result = model
        .run(EnvTarget::factory(&mut factory), RunOptions::default())
        .unwrap();
    assert_eq!(result.num_episodes(), 1);
    assert_eq!(factory.made, 1);
    assert_eq!(factory.closes.load(Ordering::SeqCst), 1);
}

#[test]
fn random_sample_runs_on_the_native_loop() {
    let mut env = Steps::new();
    let result = run(
        RANDOM_SAMPLE,
        &mut env,
        RunOptions {
            episodes: Some(2),
            max_episode_steps: Some(2),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(result.num_episodes(), 2);
    assert!(
        result
            .episodes
            .iter()
            .all(|episode| episode.steps == 2 && episode.truncated)
    );
    assert_eq!(RANDOM_SAMPLE.to_string(), "RANDOM_SAMPLE");
}

#[test]
fn results_print_as_python_does() {
    let episode = EpisodeResult {
        index: 0,
        seed: Some(3),
        steps: 2,
        reward: 1.5,
        terminated: true,
        truncated: false,
        success: None,
        duration_s: 0.25,
        predict_ms: Some(1.0),
        step_ms: None,
        trial: Some(0),
        end_reason: None,
    };
    assert_eq!(
        episode.to_string(),
        "EpisodeResult(index=0, seed=3, steps=2, reward=1.5, terminated=True, truncated=False, \
         success=None, duration_s=0.25, predict_ms=1.0, step_ms=None, trial=0, end_reason=None)"
    );
    let result = RunResult {
        advisories: Vec::new(),
        clock: None,
        wall: None,
        episodes: vec![episode],
        telemetry: vec![TelemetryRow {
            op: "env.step".into(),
            component: "env".into(),
            metric: "rpc.total".into(),
            unit: "ms".into(),
            count: 3,
            avg: 1.0,
            p50: 1.0,
            p95: 2.5,
            p99: 2.5,
        }],
        stop_reason: None,
    };
    assert_eq!(
        result.to_string(),
        "RunResult(episodes=1, mean_reward=1.500, total_steps=2)"
    );
    assert_eq!(result.success_rate(), None);
    assert_eq!(crate::run::success_rate_of([Some(true), None]), Some(0.5));
    assert_eq!(crate::run::success_rate_of([]), None);
    assert_eq!(
        result.format_telemetry(),
        "op        metric     unit  count   avg   p50   p95   p99\n\
         env.step  rpc.total  ms        3  1.00  1.00  2.50  2.50"
    );
    assert_eq!(
        RunResult::default().format_telemetry(),
        "(no telemetry recorded)"
    );
    assert_eq!(
        result.telemetry[0].to_string(),
        "TelemetryRow(op='env.step', component='env', metric='rpc.total', unit='ms', count=3, \
         avg=1.0, p50=1.0, p95=2.5, p99=2.5)"
    );
}

#[test]
fn an_undeclared_model_runs_and_binds_without_an_edition_warning() {
    let _lock = crate::warnings::tests::HANDLER_LOCK.lock().unwrap();
    let warnings = Arc::new(AtomicUsize::new(0));
    let count = warnings.clone();
    crate::set_warning_handler(Some(Box::new(move |warning| {
        if warning.category == crate::WarningCategory::WorkflowEditionWarning {
            count.fetch_add(1, Ordering::SeqCst);
        }
        Ok(())
    })));
    let closure = ones();
    let mut env = Steps::new();
    drop(closure.bind(&mut env, BindOptions::default()).unwrap());
    closure.run(&mut env, RunOptions::default()).unwrap();
    struct Authored;
    impl crate::Policy for Authored {
        fn predict(&mut self, _: Value) -> Result<Value> {
            Ok(Value::Int(0))
        }
    }
    let authored = Model::new(Authored, ModelOptions::default()).unwrap();
    drop(authored.bind(&mut env, BindOptions::default()).unwrap());
    authored.run(&mut env, RunOptions::default()).unwrap();
    crate::set_warning_handler(None);
    assert_eq!(warnings.load(Ordering::SeqCst), 0);
}

#[test]
fn run_warnings_reach_the_calling_thread_and_a_failing_handler_fails_the_run() {
    struct Chunk;
    impl crate::Policy for Chunk {
        const CORNERS: crate::Corners =
            crate::Corners::PREDICT.union(crate::Corners::PREDICT_CHUNK);
        fn predict(&mut self, _: Value) -> Result<Value> {
            Ok(Value::Int(0))
        }
        fn predict_chunk(&mut self, _: Value, _: u32) -> Result<Value> {
            Ok(Value::List(vec![Value::Int(0)]))
        }
    }
    fn chunked() -> Model {
        Model::new(Chunk, ModelOptions::default()).unwrap()
    }
    let _lock = crate::warnings::tests::HANDLER_LOCK.lock().unwrap();
    for (model, category) in [
        (ones as fn() -> Model, "UserWarning"),
        (chunked, "RuntimeWarning"),
    ] {
        for fail in [false, true] {
            let caller = std::thread::current().id();
            let seen = Arc::new(Mutex::new(Vec::new()));
            let sink = Arc::clone(&seen);
            crate::set_warning_handler(Some(Box::new(move |warning| {
                sink.lock().unwrap().push((
                    warning.category.name(),
                    std::thread::current().id() == caller,
                ));
                if fail {
                    Err(Error::Type("warning abort".into()))
                } else {
                    Ok(())
                }
            })));
            let result = model().run(
                &mut Steps::new(),
                RunOptions {
                    clock: Clock::stepped().replan_every(2).into(),
                    ..Default::default()
                },
            );
            crate::set_warning_handler(None);
            assert_eq!(*seen.lock().unwrap(), [(category, true)], "{category}");
            if fail {
                let error = result.unwrap_err();
                assert_eq!(error.class(), ErrorClass::TypeError, "{category}");
                assert_eq!(error.to_string(), "warning abort");
            } else {
                result.unwrap();
            }
        }
    }
}

#[test]
fn a_dropped_run_future_starts_no_step_and_fires_no_run_end() {
    struct Counted(Steps, Arc<AtomicUsize>);
    impl Env for Counted {
        fn observation_space(&self) -> Space {
            self.0.observation_space()
        }
        fn action_space(&self) -> Space {
            self.0.action_space()
        }
        fn reset(
            &mut self,
            seed: Option<i64>,
            options: Option<&InfoDict>,
        ) -> Result<(Value, InfoDict)> {
            self.0.reset(seed, options)
        }
        fn step(&mut self, action: Option<Value>) -> Result<(Value, f64, bool, bool, InfoDict)> {
            self.1.fetch_add(1, Ordering::SeqCst);
            self.0.step(action)
        }
    }
    let (entered, mut predicting) = futures::channel::mpsc::unbounded();
    let (release, gate) = std::sync::mpsc::channel::<()>();
    let ends = Arc::new(AtomicUsize::new(0));
    let ended = Arc::clone(&ends);
    let mut first = true;
    let model = Model::new(
        move |_: Value| {
            if std::mem::take(&mut first) {
                let _ = entered.unbounded_send(());
                let _ = gate.recv_timeout(Duration::from_secs(10));
            }
            Ok(Value::Int(1))
        },
        ModelOptions {
            on_episode_end: Some(Box::new(move |_| {
                ended.fetch_add(1, Ordering::SeqCst);
                Ok(())
            })),
            ..Default::default()
        },
    )
    .unwrap();
    let steps = Arc::new(AtomicUsize::new(0));
    let mut env = Counted(Steps::new(), Arc::clone(&steps));
    let mut log = Log::default();
    futures::executor::block_on(async {
        let run = model.run_async(
            &mut env,
            RunOptions {
                hooks: Some(&mut log),
                ..Default::default()
            },
        );
        futures::pin_mut!(run);
        tokio::select! {
            ended = &mut run => panic!("the run ended before its predict: {ended:?}"),
            _ = futures::StreamExt::next(&mut predicting) => {}
        }
    });
    release.send(()).unwrap();
    assert_eq!(steps.load(Ordering::SeqCst), 0);
    assert_eq!(ends.load(Ordering::SeqCst), 0);
    assert_eq!(
        log.calls,
        [
            "run_start contract=false num_envs=1",
            "episode_start 0 None"
        ]
    );
    assert_eq!(
        model
            .run(&mut env, RunOptions::default())
            .unwrap()
            .num_episodes(),
        1
    );
    assert_eq!(ends.load(Ordering::SeqCst), 1);
}

#[test]
fn dropped_native_run_closes_its_factory_env() {
    let (entered, mut predicting) = futures::channel::mpsc::unbounded();
    let (release, gate) = std::sync::mpsc::channel::<()>();
    let model = Model::new(
        move |_: Value| {
            let _ = entered.unbounded_send(());
            let _ = gate.recv();
            Ok(Value::Int(0))
        },
        ModelOptions::default(),
    )
    .unwrap();
    let mut factory = Factory {
        closes: Arc::default(),
        made: 0,
    };
    let closes = factory.closes.clone();
    crate::drive::block_on_library(async {
        {
            let run = model.run_async(EnvTarget::factory(&mut factory), RunOptions::default());
            futures::pin_mut!(run);
            tokio::select! {
                ended = &mut run => panic!("the run ended before its predict: {ended:?}"),
                _ = futures::StreamExt::next(&mut predicting) => {}
            }
        }
        drop(release);
        for _ in 0..3000 {
            if closes.load(Ordering::SeqCst) > 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    });
    assert_eq!(closes.load(Ordering::SeqCst), 1);
}

#[test]
fn run_completion_observes_a_token_fired_by_the_final_hook() {
    struct Fire(crate::ext::CancelToken);
    impl RunHooks for Fire {
        fn on_run_end(&mut self, _: &RunResult) -> Result<()> {
            self.0.cancel();
            Ok(())
        }
    }
    let model = ones();
    let token = crate::ext::CancelToken::new();
    let mut hook = Fire(token.clone());
    let mut env = Steps::new();
    assert_eq!(
        model
            .run(
                &mut env,
                RunOptions {
                    cancel: Some(token.clone()),
                    hooks: Some(&mut hook),
                    ..Default::default()
                }
            )
            .unwrap_err(),
        crate::Error::Cancelled
    );
}

/// An env whose close fires the token, and then fails when it is told to.
struct Closing(Steps, crate::ext::CancelToken, bool);

impl Env for Closing {
    fn observation_space(&self) -> Space {
        self.0.observation_space()
    }
    fn action_space(&self) -> Space {
        self.0.action_space()
    }
    fn reset(&mut self, seed: Option<i64>, opts: Option<&InfoDict>) -> Result<(Value, InfoDict)> {
        self.0.reset(seed, opts)
    }
    fn step(&mut self, action: Option<Value>) -> Result<(Value, f64, bool, bool, InfoDict)> {
        self.0.step(action)
    }
    fn close(&mut self) -> Result<()> {
        self.1.cancel();
        if self.2 {
            return Err(Error::Runtime("the close was cut short".into()));
        }
        self.0.close()
    }
}

#[derive(Default)]
struct Ends(Vec<RunResult>);

impl RunHooks for Ends {
    fn on_run_end(&mut self, result: &RunResult) -> Result<()> {
        self.0.push(result.clone());
        Ok(())
    }
}

#[test]
fn a_run_cancelled_while_its_env_closes_is_whole_for_its_hooks_and_a_route_keeps_it() {
    use crate::binding::routes::{Route, run_routes};

    for (cut_short, route) in [(false, false), (true, false), (false, true), (true, true)] {
        let token = crate::ext::CancelToken::new();
        let mut env = Closing(Steps::new(), token.clone(), cut_short);
        let mut hooks = Ends::default();
        let options = RunOptions {
            episodes: Some(2),
            close_env: true,
            cancel: Some(token),
            hooks: Some(&mut hooks),
            ..Default::default()
        };
        let model = ones();
        let outcome = if route {
            let routes = vec![Route::new(&mut env, options)];
            run_routes(&model, routes).unwrap().remove(0)
        } else {
            model.run(&mut env, options)
        };
        let told = hooks.0.pop().expect("on_run_end");
        assert_eq!(told.num_episodes(), 2);
        assert!(told.clock.is_some() && !told.telemetry.is_empty());
        let expected = if route {
            Ok(told)
        } else {
            Err(Error::Cancelled)
        };
        assert_eq!(
            outcome, expected,
            "cut short: {cut_short}, a route: {route}"
        );
    }
}

#[test]
fn a_close_that_fails_warns_and_leaves_the_whole_result() {
    struct Stuck(Steps);
    impl Env for Stuck {
        fn observation_space(&self) -> Space {
            self.0.observation_space()
        }
        fn action_space(&self) -> Space {
            self.0.action_space()
        }
        fn reset(
            &mut self,
            seed: Option<i64>,
            opts: Option<&InfoDict>,
        ) -> Result<(Value, InfoDict)> {
            self.0.reset(seed, opts)
        }
        fn step(&mut self, action: Option<Value>) -> Result<(Value, f64, bool, bool, InfoDict)> {
            self.0.step(action)
        }
        fn close(&mut self) -> Result<()> {
            Err(Error::Runtime("stuck".into()))
        }
    }
    let mut hooks = Ends::default();
    let options = RunOptions {
        close_env: true,
        hooks: Some(&mut hooks),
        ..Default::default()
    };
    let said = Arc::new(Mutex::new(Vec::new()));
    let heard = Arc::clone(&said);
    crate::set_warning_handler(Some(Box::new(move |warning| {
        heard.lock().unwrap().push(warning.message.clone());
        Err(Error::Runtime("a warning is an error here".into()))
    })));
    let result = ones().run(&mut Stuck(Steps::new()), options).unwrap();
    assert_eq!((result.num_episodes(), &result), (1, &hooks.0[0]));
    let said = said.lock().unwrap();
    assert!(
        matches!(&said[..], [only] if only.contains("stuck")),
        "{said:?}"
    );
}

#[test]
fn an_error_of_on_run_end_is_the_runs_though_the_close_fails_too() {
    use crate::binding::routes::{Route, run_routes};

    struct Fails;
    impl RunHooks for Fails {
        fn on_run_end(&mut self, _: &RunResult) -> Result<()> {
            Err(Error::Runtime("the summary was not written".into()))
        }
    }
    for route in [false, true] {
        let mut env = Closing(Steps::new(), crate::ext::CancelToken::new(), true);
        let mut hooks = Fails;
        let options = RunOptions {
            close_env: true,
            hooks: Some(&mut hooks),
            ..Default::default()
        };
        let model = ones();
        let outcome = if route {
            let routes = vec![Route::new(&mut env, options)];
            run_routes(&model, routes).unwrap().remove(0)
        } else {
            model.run(&mut env, options)
        };
        let error = outcome.unwrap_err().to_string();
        assert!(
            error.contains("the summary was not written"),
            "{route}: {error}"
        );
    }
}

#[test]
fn an_error_of_on_run_end_after_a_failed_run_is_logged() {
    use std::io::{Read, Seek};

    struct Fails;
    impl RunHooks for Fails {
        fn on_step(&mut self, _: &StepEvent) -> Result<Flow> {
            Err(Error::Runtime("the step was not kept".into()))
        }
        fn on_run_end(&mut self, _: &RunResult) -> Result<()> {
            Err(Error::Runtime("the summary was not written".into()))
        }
    }
    let mut log = tempfile::tempfile().unwrap();
    let writer = log.try_clone().unwrap();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_max_level(tracing::Level::WARN)
        .with_writer(move || writer.try_clone().unwrap())
        .finish();
    let mut hooks = Fails;
    let options = RunOptions {
        hooks: Some(&mut hooks),
        ..Default::default()
    };
    let error = tracing::subscriber::with_default(subscriber, || {
        ones().run(&mut Steps::new(), options).unwrap_err()
    });
    assert!(
        error.to_string().contains("the step was not kept"),
        "{error}"
    );
    let mut logged = String::new();
    log.rewind().unwrap();
    log.read_to_string(&mut logged).unwrap();
    assert!(logged.contains("the summary was not written"), "{logged}");
}

#[test]
fn run_hook_error_wins_over_cancellation_from_on_run_end() {
    struct FailThenFire(crate::ext::CancelToken);
    impl RunHooks for FailThenFire {
        fn on_episode_end(&mut self, _: &EpisodeResult) -> Result<()> {
            Err(Error::invalid_argument("first hook error"))
        }
        fn on_run_end(&mut self, _: &RunResult) -> Result<()> {
            self.0.cancel();
            Ok(())
        }
    }
    let model = ones();
    let mut env = Steps::new();
    let token = crate::ext::CancelToken::new();
    let mut hooks = FailThenFire(token.clone());
    let result = model.run(
        &mut env,
        RunOptions {
            cancel: Some(token),
            hooks: Some(&mut hooks),
            ..Default::default()
        },
    );
    assert_eq!(
        result.unwrap_err(),
        Error::invalid_argument("first hook error")
    );
}

struct Declaring<const RETIRED: bool>(Factory);

impl<const RETIRED: bool> Declaring<RETIRED> {
    fn new() -> Self {
        Declaring(Factory {
            closes: Arc::default(),
            made: 0,
        })
    }
}

impl<const RETIRED: bool> EnvFactory for Declaring<RETIRED> {
    fn edition() -> Option<String> {
        Some(if RETIRED {
            "2026.06".to_string()
        } else {
            crate::current_workflow_edition().to_string()
        })
    }

    fn make(&mut self, kwargs: &Kwargs) -> Result<MadeEnv> {
        self.0.make(kwargs)
    }
}

fn assert_retired_refusal(error: &Error) {
    assert_eq!(error.class(), ErrorClass::ValueError, "{error}");
    assert!(
        error
            .to_string()
            .starts_with("workflow edition \"2026.06\" is unknown to this rlmesh build"),
        "{error}"
    );
}

#[test]
fn a_local_run_refuses_a_factory_declaring_an_edition_this_build_does_not_know() {
    let model = ones();
    let mut factory = Declaring::<true>::new();
    let error = model
        .run(EnvTarget::factory(&mut factory), RunOptions::default())
        .unwrap_err();
    assert_retired_refusal(&error);
    let error = run(
        RANDOM_SAMPLE,
        EnvTarget::factory(&mut factory),
        RunOptions::default(),
    )
    .unwrap_err();
    assert_retired_refusal(&error);
    let error = model
        .bind(EnvTarget::factory(&mut factory), BindOptions::default())
        .unwrap_err();
    assert_retired_refusal(&error);
    let results = crate::binding::routes::run_routes(
        &ones(),
        vec![crate::binding::routes::Route::new(
            EnvTarget::factory(&mut factory),
            RunOptions::default(),
        )],
    )
    .unwrap();
    assert_retired_refusal(results[0].as_ref().unwrap_err());
    assert_eq!(factory.0.made, 0);
}

#[test]
fn a_local_run_drives_a_factory_declaring_this_builds_edition() {
    let model = ones();
    let mut factory = Declaring::<false>::new();
    let result = model
        .run(EnvTarget::factory(&mut factory), RunOptions::default())
        .unwrap();
    assert_eq!(result.num_episodes(), 1);
    let mut binding = model
        .bind(EnvTarget::factory(&mut factory), BindOptions::default())
        .unwrap();
    binding.reset(None, None).unwrap();
    binding.close().unwrap();
    drop(binding);
    assert_eq!(factory.0.made, 2);
}
