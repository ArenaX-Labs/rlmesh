use super::*;

#[derive(Default)]
struct Factory {
    made: Vec<Kwargs>,
}

impl EnvFactory for Factory {
    fn tag_params() -> Vec<TagParam> {
        vec![TagParam {
            name: "mode".into(),
            default_: Value::Text("a".into()),
            choices: vec![Value::Text("a".into()), Value::Text("b".into())],
        }]
    }
    fn reset_options() -> Vec<String> {
        vec!["trial_index".into()]
    }
    fn make(&mut self, kwargs: &Kwargs) -> Result<MadeEnv> {
        self.made.push(kwargs.clone());
        Ok(MadeEnv::env(Counter::new(&Arc::new(Counters::default()))))
    }
}

#[test]
fn make_env_binds_discriminants_and_stamps() {
    let mut factory = Factory::default();
    let MadeEnv::Env(env) = factory.make_env(&Kwargs::new()).unwrap() else {
        panic!("a scalar env")
    };
    assert_eq!(factory.made[0].get("mode"), Some(&Value::Text("a".into())));
    let metadata = env.metadata().unwrap();
    let mut branch = Kwargs::new();
    branch.insert("mode", "a");
    assert_eq!(
        metadata.get(rlmesh_adapters::v1::ENV_BRANCH_METADATA_KEY),
        Some(&Value::Dict(branch))
    );
    assert_eq!(
        metadata.get(crate::ENV_RESET_OPTIONS_KEY),
        Some(&Value::List(vec![Value::Text("trial_index".into())]))
    );

    let mut kwargs = Kwargs::new();
    kwargs.insert("mode", "c");
    let err = factory.make_env(&kwargs).unwrap_err();
    assert_eq!(err.class(), ErrorClass::ValueError);
    assert_eq!(
        err.to_string(),
        "Factory.make() got mode='c', which is not one of the contract discriminant's choices \
         ['a', 'b']"
    );
    assert_eq!(
        factory.made.len(),
        1,
        "make must not run for a refused binding"
    );
}

#[derive(Default)]
struct Unbounded;

impl EnvFactory for Unbounded {
    fn tag_params() -> Vec<TagParam> {
        let choices: Vec<Value> = (0..3).map(Value::Int).collect();
        ["x", "y"]
            .into_iter()
            .map(|name| TagParam {
                name: name.into(),
                default_: Value::Int(0),
                choices: choices.clone(),
            })
            .collect()
    }
    fn make(&mut self, _: &Kwargs) -> Result<MadeEnv> {
        Ok(MadeEnv::env(Counter::new(&Arc::new(Counters::default()))))
    }
}

#[test]
fn the_branch_table_is_checked() {
    let err = Unbounded.make_env(&Kwargs::new()).unwrap_err();
    assert_eq!(err.class(), ErrorClass::TypeError);
    assert!(err.to_string().contains("9 contract branches"), "{err}");
    let branches = super::factory::branches::<Factory>();
    assert_eq!(branches.len(), 2);
    assert_eq!(branches[0].get("mode"), Some(&Value::Text("a".into())));
}

#[test]
fn an_already_fired_cancel_runs_no_prepare() {
    #[derive(Default)]
    struct Prepared(usize, Arc<Counters>);
    impl EnvFactory for Prepared {
        fn prepare(&mut self) -> Result<()> {
            self.0 += 1;
            Ok(())
        }
        fn make(&mut self, _: &Kwargs) -> Result<MadeEnv> {
            Ok(MadeEnv::env(Counter::new(&self.1)))
        }
    }
    let cancel = crate::ext::CancelToken::new();
    cancel.cancel();
    let mut factory = Prepared::default();
    let err = factory
        .serve(
            ":0/env",
            EnvFactoryServeOptions {
                cancel: Some(cancel.clone()),
                ..Default::default()
            },
        )
        .unwrap_err();
    assert_eq!(err.class(), ErrorClass::KeyboardInterrupt);
    assert_eq!(factory.0, 0);
    assert_eq!(factory.1.closes.load(Ordering::SeqCst), 0);

    let canceller = cancel.clone();
    let thread = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(200));
        canceller.cancel();
    });
    let err = factory
        .serve(
            ":0/env",
            EnvFactoryServeOptions {
                cancel: Some(cancel),
                ..Default::default()
            },
        )
        .unwrap_err();
    thread.join().unwrap();
    assert_eq!(err.class(), ErrorClass::KeyboardInterrupt);
    assert_eq!(factory.0, 1);
    assert_eq!(factory.1.closes.load(Ordering::SeqCst), 1);
}

#[test]
fn a_cancel_stops_the_serve_while_another_call_shares_its_token() {
    struct Cancelling(Option<crate::ext::CancelToken>);
    impl EnvFactory for Cancelling {
        fn prepare(&mut self) -> Result<()> {
            if let Some(cancel) = &self.0 {
                cancel.cancel();
            }
            Ok(())
        }
        fn make(&mut self, _: &Kwargs) -> Result<MadeEnv> {
            Ok(MadeEnv::env(Counter::new(&Arc::new(Counters::default()))))
        }
    }
    let options = |cancel: &crate::ext::CancelToken| EnvFactoryServeOptions {
        cancel: Some(cancel.clone()),
        ..Default::default()
    };
    let limit = Duration::from_secs(10);
    let missed = "the serve never heard the cancel";

    let cancel = crate::ext::CancelToken::new();
    let _other_call = cancel.subscribe();
    let (done, served) = std::sync::mpsc::channel();
    let (mut factory, blocking) = (Cancelling(Some(cancel.clone())), options(&cancel));
    std::thread::spawn(move || done.send(factory.serve(":0/env", blocking)));
    let result = served.recv_timeout(limit).expect(missed);
    assert_eq!(result.unwrap_err(), crate::Error::Cancelled);

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    for in_prepare in [true, false] {
        let cancel = crate::ext::CancelToken::new();
        let _other_call = cancel.subscribe();
        let mut factory = Cancelling(in_prepare.then(|| cancel.clone()));
        let result = runtime.block_on(async {
            let mut serving = Box::pin(factory.serve_async(":0/env", options(&cancel)));
            assert!(futures::poll!(serving.as_mut()).is_pending());
            if !in_prepare {
                cancel.cancel();
            }
            tokio::time::timeout(limit, serving).await
        });
        assert_eq!(result.expect(missed).unwrap_err(), crate::Error::Cancelled);
    }
}

#[test]
fn a_start_that_fails_after_a_cancel_reports_the_cancel() {
    struct Failing(Option<crate::ext::CancelToken>);
    impl EnvFactory for Failing {
        fn make(&mut self, _: &Kwargs) -> Result<MadeEnv> {
            if let Some(cancel) = &self.0 {
                cancel.cancel();
            }
            Err(crate::Error::Runtime("no env".into()))
        }
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    for (cancelled, expected) in [
        (true, ErrorClass::KeyboardInterrupt),
        (false, ErrorClass::RuntimeError),
    ] {
        let cancel = crate::ext::CancelToken::new();
        let options = || EnvFactoryServeOptions {
            cancel: Some(cancel.clone()),
            ..Default::default()
        };
        let mut factory = Failing(cancelled.then(|| cancel.clone()));
        let blocking = factory.serve(":0/env", options());
        let polled = runtime.block_on(factory.serve_async(":0/env", options()));
        let native = crate::binding::env_factory_native_start(
            &mut factory,
            ":0/env",
            options(),
            Default::default(),
        );
        for result in [blocking, polled, native.map(|_| ())] {
            assert_eq!(result.unwrap_err().class(), expected);
        }
        assert!(!cancel.take(), "the serve it was meant for used it up");
    }
}

#[test]
fn a_dropped_serve_async_closes_the_env_it_made() {
    struct Closing(Counter, std::sync::mpsc::Sender<()>);
    impl Env for Closing {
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
            self.0.step(action)
        }
        fn close(&mut self) -> Result<()> {
            let _ = self.1.send(());
            self.0.close()
        }
    }
    struct Prepared(std::sync::mpsc::Sender<()>, usize);
    impl EnvFactory for Prepared {
        fn prepare(&mut self) -> Result<()> {
            self.1 += 1;
            Ok(())
        }
        fn make(&mut self, _: &Kwargs) -> Result<MadeEnv> {
            let counter = Counter::new(&Arc::new(Counters::default()));
            Ok(MadeEnv::env(Closing(counter, self.0.clone())))
        }
    }
    let (closing, closed) = std::sync::mpsc::channel();
    let mut factory = Prepared(closing, 0);
    let cancel = crate::ext::CancelToken::new();
    futures::executor::block_on(async {
        let options = EnvFactoryServeOptions {
            cancel: Some(cancel.clone()),
            ..Default::default()
        };
        let mut serving = Box::pin(factory.serve_async(":0/env", options));
        assert!(futures::poll!(serving.as_mut()).is_pending());
    });
    closed
        .recv_timeout(Duration::from_secs(10))
        .expect("dropping serve_async closes the env it made");
    assert_eq!(factory.1, 1);
    assert_eq!(closed.try_iter().count(), 0);
    cancel.cancel();
    assert!(
        cancel.take(),
        "a dropped serve must leave the next cancel to the next call"
    );
}

#[test]
fn variants_print_python_s_repr() {
    let mut params = Kwargs::new();
    params.insert("task", 1);
    let mut metadata = Kwargs::new();
    metadata.insert("name", "Pick it's");
    let variant = Variant::new("a/b", params, VariantOptions { metadata });
    assert_eq!(
        variant.to_string(),
        "Variant(id='a/b', params={'task': 1}, metadata={'name': \"Pick it's\"})"
    );
    assert_eq!(variant.clone(), variant);
}
