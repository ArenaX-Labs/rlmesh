use super::*;

#[test]
fn a_binding_steps_a_local_env_on_this_thread_with_the_model_or_a_given_action() {
    struct OnThread(Steps, std::thread::ThreadId);
    impl Env for OnThread {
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
            assert_eq!(std::thread::current().id(), self.1);
            self.0.reset(seed, options)
        }
        fn step(&mut self, action: Option<Value>) -> Result<(Value, f64, bool, bool, InfoDict)> {
            assert_eq!(std::thread::current().id(), self.1);
            self.0.step(action)
        }
        fn close(&mut self) -> Result<()> {
            self.0.close()
        }
    }
    let model = ones();
    let mut env = OnThread(Steps::new(), std::thread::current().id());
    let resets = Arc::clone(&env.0.resets);
    let closes = Arc::clone(&env.0.closes);
    let mut binding = model.bind(&mut env, BindOptions::default()).unwrap();
    assert!(binding.done());
    assert_eq!(binding.num_envs(), 1);
    let mut options = InfoDict::new();
    options.insert("level", Value::Int(3));
    let (observation, _) = binding.reset(Some(4), Some(&options)).unwrap();
    assert_eq!(observation, Value::Int(0));
    assert!(!binding.done());
    assert_eq!(binding.step(None).unwrap().1, 1.0);
    assert_eq!(binding.step(Some(Value::Int(0))).unwrap().1, 0.0);
    let (observation, _, terminated, _, info) = binding.step(None).unwrap();
    assert_eq!(observation, Value::Int(3));
    assert!(terminated && binding.done());
    assert_eq!(info.get("is_success"), Some(&Value::Bool(true)));
    let error = binding.step(None).unwrap_err();
    assert_eq!(error.class(), ErrorClass::RuntimeError);
    binding.close().unwrap();
    binding.close().unwrap();
    assert_eq!(
        binding.reset(None, None).unwrap_err().class(),
        ErrorClass::RuntimeError
    );
    drop(binding);
    assert_eq!(*resets.lock().unwrap(), vec![(Some(4), Some(options))]);
    assert_eq!(closes.load(Ordering::SeqCst), 0);
    model.run(&mut env, RunOptions::default()).unwrap();
}

#[test]
fn a_policy_that_writes_reset_options_adds_them_to_each_reset_it_starts() {
    struct Levelled;
    impl crate::Policy for Levelled {
        const RESET_OPTIONS: bool = true;
        fn predict(&mut self, _observation: Value) -> Result<Value> {
            Ok(Value::Int(1))
        }
        fn reset_options(&mut self, episode: &Metadata) -> Result<Option<Metadata>> {
            let mut options = Metadata::new();
            options.insert("level", episode.get("seed").cloned().unwrap_or(Value::None));
            assert!(matches!(episode.get("episode_id"), Some(Value::Text(_))));
            Ok(Some(options))
        }
    }
    let model = Model::new(Levelled, ModelOptions::default()).unwrap();
    let mut env = Steps::new();
    let resets = Arc::clone(&env.resets);
    model
        .run(
            &mut env,
            RunOptions {
                seeds: Some(vec![5, 6]),
                ..Default::default()
            },
        )
        .unwrap();
    let levels: Vec<_> = resets
        .lock()
        .unwrap()
        .iter()
        .map(|(_, options)| options.as_ref().and_then(|o| o.get("level").cloned()))
        .collect();
    assert_eq!(levels, vec![Some(Value::Int(5)), Some(Value::Int(6))]);
}

#[test]
fn a_bindings_hooks_see_its_episodes_a_reset_over_one_as_truncated_and_the_run_end_at_close() {
    let model = ones();
    let mut env = Steps::new();
    let mut log = Log::default();
    {
        let mut binding = model
            .bind(
                &mut env,
                BindOptions {
                    hooks: Some(&mut log),
                    ..Default::default()
                },
            )
            .unwrap();
        binding.reset(Some(10), None).unwrap();
        for _ in 0..3 {
            binding.step(None).unwrap();
        }
        binding.reset(Some(11), None).unwrap();
        binding.step(Some(Value::Int(0))).unwrap();
        binding.reset(None, None).unwrap();
        binding.close().unwrap();
    }
    let context = log.context.take().unwrap();
    assert_eq!(
        context.num_envs().unwrap_err().class(),
        ErrorClass::RuntimeError,
        "the binding's context fails once it closes"
    );
    assert_eq!(
        log.calls,
        vec![
            "run_start contract=true num_envs=1",
            "episode_start 0 Some(10)",
            "step 0 0 obs=0 action=1 reward=1",
            "step 0 1 obs=1 action=1 reward=1",
            "step 0 2 obs=2 action=1 reward=1",
            "episode_end 0 steps=3 reward=3",
            "episode_start 1 Some(11)",
            "step 1 0 obs=0 action=0 reward=0",
            "episode_end 1 steps=1 reward=0",
            "episode_start 2 None",
            "episode_end 2 steps=0 reward=0",
            "run_end episodes=3",
        ]
    );
}

#[test]
fn a_binding_closes_a_factory_built_env_and_a_local_env_only_under_close_env() {
    let model = ones();
    let mut factory = Factory {
        closes: Arc::default(),
        made: 0,
    };
    let closes = Arc::clone(&factory.closes);
    let mut binding = model
        .bind(EnvTarget::factory(&mut factory), BindOptions::default())
        .unwrap();
    binding.reset(None, None).unwrap();
    binding.close().unwrap();
    assert_eq!(closes.load(Ordering::SeqCst), 1);
    for reset in [false, true] {
        let (model, ends, _) = counting();
        let mut env = Steps::new();
        let closes = Arc::clone(&env.closes);
        let options = BindOptions {
            close_env: true,
            ..Default::default()
        };
        let mut binding = model.bind(&mut env, options).unwrap();
        if reset {
            binding.reset(Some(0), None).unwrap();
        }
        drop(binding);
        assert_eq!(closes.load(Ordering::SeqCst), 1, "reset={reset}");
        assert_eq!(
            ends.load(Ordering::SeqCst),
            usize::from(reset),
            "reset={reset}"
        );
    }
}

#[test]
fn closing_a_binding_ends_its_live_episode_and_leaves_the_model_and_env_open() {
    let (model, ends, model_closes) = counting();
    let mut env = Steps::new();
    let env_closes = Arc::clone(&env.closes);
    let mut binding = model.bind(&mut env, BindOptions::default()).unwrap();
    binding.reset(Some(0), None).unwrap();
    binding.close().unwrap();
    drop(binding);
    assert_eq!(ends.load(Ordering::SeqCst), 1);
    assert_eq!(env_closes.load(Ordering::SeqCst), 0);
    assert_eq!(model_closes.load(Ordering::SeqCst), 0);
    model.run(&mut env, RunOptions::default()).unwrap();
}

#[test]
fn a_policy_error_of_each_class_comes_back_from_step_unchanged() {
    use crate::ErrorClass as C;
    let text = "scripted failure";
    let timeout = crate::binding::AttachedError::with_message(
        Error::Timeout(Duration::from_secs(5), None),
        "authored timeout: checkpoint shard violet".into(),
    );
    let none = [false; 5];
    let rlmesh = [true, false, false, true, false];
    let environment = [true, false, false, true, true];
    let value = [false, false, true, false, false];
    let os = [false, true, false, false, false];
    let rows = [
        (
            Error::Internal(text.into()),
            "RLMeshException",
            text,
            "",
            false,
            rlmesh,
        ),
        (
            Error::Protocol(text.into()),
            "ProtocolException",
            text,
            "",
            false,
            rlmesh,
        ),
        (
            Error::environment(text),
            "EnvironmentException",
            "[INTERNAL] scripted failure",
            "INTERNAL",
            false,
            environment,
        ),
        (
            Error::environment_recoverable(text),
            "RecoverableEnvironmentException",
            "[INTERNAL] scripted failure",
            "INTERNAL",
            true,
            environment,
        ),
        (
            Error::model(text),
            "ModelException",
            "[INTERNAL] scripted failure",
            "INTERNAL",
            false,
            rlmesh,
        ),
        (
            Error::model_recoverable(text),
            "ModelException",
            "[INTERNAL] scripted failure",
            "INTERNAL",
            true,
            rlmesh,
        ),
        (
            Error::invalid_argument(text),
            "ValueError",
            text,
            "",
            false,
            value,
        ),
        (
            Error::adapter_resolution(text),
            "AdapterResolutionError",
            text,
            "",
            false,
            value,
        ),
        (Error::Type(text.into()), "TypeError", text, "", false, none),
        (
            Error::Runtime(text.into()),
            "RuntimeError",
            text,
            "",
            false,
            [true, false, false, false, false],
        ),
        (Error::Os(text.into()), "OSError", text, "", false, os),
        (
            Error::Connection(text.into()),
            "ConnectionError",
            text,
            "",
            false,
            os,
        ),
        (
            timeout,
            "TimeoutError",
            "authored timeout: checkpoint shard violet",
            "",
            false,
            os,
        ),
        (
            Error::Cancelled,
            "KeyboardInterrupt",
            "cancelled",
            "",
            false,
            none,
        ),
    ];
    for (failure, class, message, code, recoverable, bases) in rows {
        let model = Model::new(
            move |_: Value| Err(failure.clone()),
            ModelOptions::default(),
        )
        .unwrap();
        let mut env = Steps::new();
        let mut binding = model.bind(&mut env, BindOptions::default()).unwrap();
        binding.reset(Some(0), None).unwrap();
        let error = binding.step(None).unwrap_err();
        let observed_code = match &error {
            Error::Environment(error) => error.code.as_str(),
            Error::Model(error) => error.code.as_str(),
            _ => "",
        };
        let observed_bases = [
            C::RuntimeError,
            C::OSError,
            C::ValueError,
            C::RLMeshException,
            C::EnvironmentException,
        ]
        .map(|base| error.class().is_subclass_of(base));
        assert_eq!(
            (
                error.class().name(),
                error.to_string().as_str(),
                observed_code,
                error.is_recoverable(),
                observed_bases,
            ),
            (class, message, code, recoverable, bases),
        );
    }
}

#[test]
fn a_binding_reaches_a_served_env_and_refuses_what_it_cannot_drive() {
    let model = ones();
    let server = steps_server();
    let mut binding = model.bind(&server, BindOptions::default()).unwrap();
    binding.reset(Some(1), None).unwrap();
    assert_eq!(binding.step(None).unwrap().0, Value::Int(1));
    binding.close().unwrap();
    let error = model
        .bind("tcp://127.0.0.1:1", BindOptions::default())
        .unwrap_err();
    assert_eq!(error.class(), ErrorClass::ValueError);
    let error =
        crate::RemoteModel::new(crate::RemoteModelOptions::default().address("127.0.0.1:1"))
            .unwrap_err();
    assert_eq!(error.class(), ErrorClass::ValueError);
    server.shutdown().unwrap();
}

#[test]
fn a_second_driver_of_a_held_served_env_is_refused_and_the_first_keeps_stepping() {
    let model = ones();
    let server = steps_server();
    let mut first = model.bind(&server, BindOptions::default()).unwrap();
    first.reset(Some(0), None).unwrap();
    let error = match model.bind(&server, BindOptions::default()) {
        Err(error) => error,
        Ok(mut second) => second.reset(Some(0), None).unwrap_err(),
    };
    assert_eq!(error.class(), ErrorClass::ConnectionError);
    assert_eq!(
        error.to_string(),
        "the env is held by another driver (a binding, a run or a RemoteEnv): close that one \
         first"
    );
    first.step(None).unwrap();
    first.close().unwrap();
    drop(first);
    server.shutdown().unwrap();
}

#[derive(Default)]
struct Shifted(Arc<Mutex<Vec<i64>>>, i64, u32);

impl Env for Shifted {
    fn observation_space(&self) -> Space {
        Discrete::new(10, DiscreteOptions::default())
            .unwrap()
            .into()
    }
    fn action_space(&self) -> Space {
        Discrete::new(2, DiscreteOptions::default()).unwrap().into()
    }
    fn reset(&mut self, seed: Option<i64>, _: Option<&InfoDict>) -> Result<(Value, InfoDict)> {
        (self.1, self.2) = (seed.unwrap_or_default() % 3, 0);
        Ok((Value::Int(self.1), InfoDict::new()))
    }
    fn step(&mut self, action: Option<Value>) -> Result<(Value, f64, bool, bool, InfoDict)> {
        let Some(Value::Int(action)) = action else {
            return Err(Error::invalid_argument("no action"));
        };
        self.0.lock().unwrap().push(action);
        self.1 += 1 + action;
        self.2 += 1;
        let ended = self.2 >= 3;
        Ok((
            Value::Int(self.1),
            action as f64,
            ended,
            false,
            InfoDict::new(),
        ))
    }
}

struct Chunked(Arc<Mutex<Vec<i64>>>);

impl crate::Policy for Chunked {
    const CORNERS: crate::Corners = crate::Corners::PREDICT.union(crate::Corners::PREDICT_CHUNK);
    fn predict(&mut self, _: Value) -> Result<Value> {
        Err(Error::Internal("a chunked run predicts chunks".into()))
    }
    fn predict_chunk(&mut self, observation: Value, _: u32) -> Result<Value> {
        let Value::Int(observation) = observation else {
            return Err(Error::invalid_argument("not an int"));
        };
        self.0.lock().unwrap().push(observation);
        Ok(Value::List(vec![
            Value::Int(observation % 2),
            Value::Int((observation + 1) % 2),
        ]))
    }
}

#[derive(Default)]
struct Transforms(Vec<String>);

impl RunHooks for Transforms {
    fn on_episode_start(&mut self, episode: i64, seed: Option<i64>) -> Result<crate::Flow> {
        self.0.push(format!("episode_start {episode} {seed:?}"));
        Ok(crate::Flow::Continue)
    }
    fn on_step(&mut self, event: &StepEvent) -> Result<crate::Flow> {
        self.0.push(format!(
            "step {} {} obs={} action={} reward={} terminated={} final={:?}",
            event.episode,
            event.step,
            crate::value::repr::py_repr(&event.observation),
            crate::value::repr::py_repr(&event.action),
            event.reward,
            event.terminated,
            event.final_observation,
        ));
        Ok(crate::Flow::Continue)
    }
    fn on_episode_end(&mut self, result: &EpisodeResult) -> Result<()> {
        self.0.push(format!(
            "episode_end {} steps={} reward={}",
            result.index, result.steps, result.reward
        ));
        Ok(())
    }
    fn on_run_end(&mut self, result: &RunResult) -> Result<()> {
        for row in &result.telemetry {
            if row.op.starts_with("runner.transform") {
                self.0
                    .push(format!("telemetry {} count={}", row.op, row.count));
            }
        }
        Ok(())
    }
    fn transform_observation(
        &mut self,
        episode: i64,
        step: i64,
        observation: &Value,
    ) -> Result<Option<Value>> {
        self.0.push(format!(
            "transform_observation {episode} {step} {observation:?}"
        ));
        let Value::Int(observation) = observation else {
            return Ok(None);
        };
        Ok(Some(Value::Int(observation + 1)))
    }
    fn transforms_actions(&self) -> Option<String> {
        Some("the test's transform".into())
    }
    fn transform_action(
        &mut self,
        episode: i64,
        step: i64,
        action: &Value,
    ) -> Result<Option<Value>> {
        self.0
            .push(format!("transform_action {episode} {step} {action:?}"));
        let Value::Int(action) = action else {
            return Ok(None);
        };
        Ok(Some(Value::Int(1 - action)))
    }
}

#[test]
fn hook_transforms_give_a_stepped_binding_the_episodes_of_a_run() {
    let seeds = vec![4, 5];
    let episodes = |bind: bool| {
        let (seen, sent) = (Arc::default(), Arc::default());
        let model = Model::new(Chunked(Arc::clone(&seen)), ModelOptions::default()).unwrap();
        let mut env = Shifted(Arc::clone(&sent), 0, 0);
        let mut hooks = Transforms::default();
        if bind {
            let options = BindOptions {
                hooks: Some(&mut hooks),
                replan_every: Some(2),
                ..Default::default()
            };
            let mut binding = model.bind(&mut env, options).unwrap();
            for &seed in &seeds {
                binding.reset(Some(seed), None).unwrap();
                while !binding.done() {
                    binding.step(None).unwrap();
                }
            }
            binding.close().unwrap();
        } else {
            let options = RunOptions {
                seeds: Some(seeds.clone()),
                hooks: Some(&mut hooks),
                clock: Clock::stepped().replan_every(2).into(),
                ..Default::default()
            };
            model.run(&mut env, options).unwrap();
        }
        let seen = seen.lock().unwrap().clone();
        let sent = sent.lock().unwrap().clone();
        (seen, sent, hooks.0)
    };
    let run = episodes(false);
    let bind = episodes(true);
    assert_eq!(
        run.0,
        vec![2, 5, 3, 6],
        "the model sees each transformed observation"
    );
    assert_eq!(
        run.1,
        vec![1, 0, 0, 0, 1, 1],
        "the env receives each transformed action"
    );
    assert_eq!(bind, run);
    assert!(
        bind.2.ends_with(&[
            "telemetry runner.transform_action count=6".to_string(),
            "telemetry runner.transform_observation count=6".to_string(),
        ]),
        "{:#?}",
        bind.2
    );
}

struct LongChunk(Arc<AtomicUsize>);

#[async_trait::async_trait]
impl crate::model::handler::ModelHandler for LongChunk {
    async fn predict(
        &mut self,
        _: crate::model::types::ModelObservation,
    ) -> Result<Vec<rlmesh_spaces::SpaceValue>> {
        Ok(vec![rlmesh_spaces::SpaceValue::Discrete(1)])
    }

    async fn predict_chunked(
        &mut self,
        _: crate::model::types::ModelObservation,
    ) -> Result<crate::model::handler::PredictFrames> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(crate::model::handler::PredictFrames {
            actions: vec![rlmesh_spaces::SpaceValue::Discrete(1)],
            replay: vec![vec![rlmesh_spaces::SpaceValue::Discrete(0)]; 3],
        })
    }
}

#[test]
fn a_binding_runs_only_the_cadence_of_a_longer_chunk() {
    let predicts = Arc::new(AtomicUsize::new(0));
    let model = crate::binding::model::PreparedModel {
        handler: Box::new(LongChunk(Arc::clone(&predicts))),
        presentation: None,
        run_gate: Arc::default(),
        run_lease: None,
        cadence: Default::default(),
        workflow_edition: None,
        has_chunk: Some(true),
    };
    let sent = Arc::default();
    let mut env = Shifted(Arc::clone(&sent), 0, 0);
    let mut binding = crate::binding::model::bind_prepared(
        model,
        (&mut env).into(),
        BindOptions {
            replan_every: Some(2),
            ..Default::default()
        },
    )
    .unwrap();
    binding.reset(Some(0), None).unwrap();
    while !binding.done() {
        binding.step(None).unwrap();
    }
    binding.close().unwrap();
    assert_eq!(*sent.lock().unwrap(), vec![1, 0, 1]);
    assert_eq!(predicts.load(Ordering::SeqCst), 2);
}

#[derive(Default)]
struct DeclaresFour {
    releases: Arc<AtomicUsize>,
}

#[async_trait::async_trait]
impl crate::model::handler::ModelRouteSetup for DeclaresFour {
    async fn resolve_adapter(
        &self,
        _: &str,
        _: &rlmesh_spaces::EnvContract,
        _: crate::model::handler::ResolveOptions,
    ) -> Result<crate::model::handler::RouteNeeds> {
        Ok(crate::model::handler::RouteNeeds {
            native_chunk: Some(4),
            ..Default::default()
        })
    }

    async fn release_adapter(&self, _: &str) -> Result<()> {
        self.releases.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

struct RouteDeclared(Arc<DeclaresFour>);

#[async_trait::async_trait]
impl crate::model::handler::ModelHandler for RouteDeclared {
    async fn predict(
        &mut self,
        _: crate::model::types::ModelObservation,
    ) -> Result<Vec<rlmesh_spaces::SpaceValue>> {
        Ok(vec![rlmesh_spaces::SpaceValue::Discrete(1)])
    }

    async fn predict_chunked(
        &mut self,
        _: crate::model::types::ModelObservation,
    ) -> Result<crate::model::handler::PredictFrames> {
        Ok(crate::model::handler::PredictFrames {
            actions: vec![rlmesh_spaces::SpaceValue::Discrete(1)],
            replay: vec![vec![rlmesh_spaces::SpaceValue::Discrete(0)]; 3],
        })
    }

    fn route_setup(&self) -> Option<Arc<dyn crate::model::handler::ModelRouteSetup>> {
        Some(Arc::clone(&self.0) as _)
    }
}

fn route_declared(setup: &Arc<DeclaresFour>) -> crate::binding::model::PreparedModel {
    crate::binding::model::PreparedModel {
        handler: Box::new(RouteDeclared(Arc::clone(setup))),
        presentation: None,
        run_gate: Arc::default(),
        run_lease: None,
        cadence: Default::default(),
        workflow_edition: None,
        has_chunk: None,
    }
}

#[test]
fn a_chunk_the_route_declares_is_checked_and_reported_by_a_run_and_a_binding() {
    let setup = Arc::new(DeclaresFour::default());
    let mut env = Shifted::default();
    let result = crate::binding::model::run_prepared(
        route_declared(&setup),
        (&mut env).into(),
        RunOptions {
            clock: Clock::stepped().replan_every(2).into(),
            ..Default::default()
        },
    )
    .unwrap();
    let clock = result.clock.expect("a run reports its clock");
    assert_eq!(clock.model_chunk, Some(4));
    assert!(clock.to_string().contains("model chunk 4;"), "{clock}");

    let releases = Arc::clone(&setup.releases);
    let before = releases.load(Ordering::SeqCst);
    let refused = crate::binding::model::run_prepared(
        route_declared(&setup),
        (&mut env).into(),
        RunOptions {
            clock: Clock::stepped().replan_every(8).into(),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(
        refused
            .to_string()
            .starts_with("replan_every=8 ticks exceeds the model's chunk of 4 actions"),
        "{refused}"
    );
    assert_eq!(releases.load(Ordering::SeqCst), before + 1);

    let before = releases.load(Ordering::SeqCst);
    let refused = crate::binding::model::bind_prepared(
        route_declared(&setup),
        (&mut env).into(),
        BindOptions {
            replan_every: Some(8),
            ..Default::default()
        },
    )
    .map(drop)
    .unwrap_err();
    assert!(
        refused
            .to_string()
            .starts_with("replan_every=8 ticks exceeds the model's chunk of 4 actions"),
        "{refused}"
    );
    assert_eq!(releases.load(Ordering::SeqCst), before + 1);
}
