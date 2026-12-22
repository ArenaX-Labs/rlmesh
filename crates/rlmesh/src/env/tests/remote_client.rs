use super::*;

#[test]
fn blocking_calls_refuse_an_async_context() {
    let counters = Arc::new(Counters::default());
    let server = EnvServer::new(Counter::new(&counters), quick()).unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let err = runtime
        .block_on(async { tokio::spawn(async move { server.serve() }).await })
        .unwrap()
        .unwrap_err();
    assert_eq!(err.class(), ErrorClass::RuntimeError);
    assert_eq!(
        err.to_string(),
        "EnvServer::serve() blocks; call serve_async() from async code"
    );
}

#[test]
fn async_twins_run_on_any_executor() {
    let counters = Arc::new(Counters::default());
    let server = EnvServer::new(Counter::new(&counters), quick()).unwrap();
    server.start().unwrap();
    let address = server.address().to_string();
    futures::executor::block_on(async {
        let mut remote = RemoteEnv::new_async(RemoteEnvOptions::default().address(&address))
            .await
            .unwrap();
        let (observation, _) = remote.reset_async(Some(1), None).await.unwrap();
        assert_eq!(observation, Value::Int(1));
        let (_, reward, _, _, _) = remote.step_async(Value::Int(1)).await.unwrap();
        assert_eq!(reward, 1.0);
        assert_eq!(remote.render_async(None).await.unwrap(), None);
        remote.close_async().await.unwrap();
    });
    let inside = address.clone();
    let err =
        client(async { tokio::spawn(async move { dial(&inside) }).await.unwrap() }).unwrap_err();
    assert_eq!(err.class(), ErrorClass::RuntimeError);
    assert!(err.to_string().contains("RemoteEnv::new_async()"), "{err}");
    server.shutdown().unwrap();
}

#[test]
fn a_request_past_its_timeout_is_a_timeout_error() {
    let counters = Arc::new(Counters::default());
    let mut env = Counter::new(&counters);
    let (release, gate) = std::sync::mpsc::channel();
    env.gate = Some(gate);
    let server = EnvServer::new(env, quick()).unwrap();
    server.start().unwrap();
    let mut remote = RemoteEnv::new(
        RemoteEnvOptions::default()
            .address(server.address())
            .request_timeout(Duration::from_millis(250)),
    )
    .unwrap();
    reset(&mut remote, None);
    let err = step(&mut remote, 1).unwrap_err();
    release.send(()).unwrap();
    assert_eq!(err.class(), ErrorClass::TimeoutError);
    drop(remote);
    server.shutdown().unwrap();
}

#[test]
fn a_fired_cancel_handle_fails_one_call() {
    let counters = Arc::new(Counters::default());
    let server = EnvServer::new(Counter::new(&counters), quick()).unwrap();
    server.start().unwrap();
    let mut remote = dial(server.address()).unwrap();
    remote.cancel_handle().cancel();
    let err = remote.reset(None, None).unwrap_err();
    assert_eq!(err.class(), ErrorClass::KeyboardInterrupt);
    reset(&mut remote, None);
    drop(remote);
    server.shutdown().unwrap();
}

#[test]
fn construction_errors_follow_rmt_12() {
    let err = RemoteEnv::new(RemoteEnvOptions::default()).unwrap_err();
    assert_eq!(err.class(), ErrorClass::ValueError);
    let err = dial("tcp://127.0.0.1:1").unwrap_err();
    assert_eq!(err.class(), ErrorClass::ValueError);
    assert!(
        err.to_string().contains(crate::address::V1_REFUSAL),
        "{err}"
    );
}

#[test]
fn closed_client_refusal_keeps_its_idle_firing_pending() {
    let counters = Arc::new(Counters::default());
    let server = EnvServer::new(Counter::new(&counters), quick()).unwrap();
    server.start().unwrap();
    let mut remote = dial(server.address()).unwrap();
    let token = remote.cancel_handle();
    remote.close().unwrap();
    token.cancel();
    assert_eq!(
        remote.reset(None, None).unwrap_err().class(),
        ErrorClass::RuntimeError
    );
    assert_eq!(
        remote.step(Value::Int(0)).unwrap_err().class(),
        ErrorClass::RuntimeError
    );
    assert_eq!(
        remote.render(None).unwrap_err().class(),
        ErrorClass::RuntimeError
    );
    assert!(token.take());
    assert!(!token.take());
    server.shutdown().unwrap();
}

#[test]
fn immediate_remote_completion_observes_handle_cancellation() {
    struct Fire {
        token: Arc<Mutex<Option<crate::ext::CancelToken>>>,
    }
    impl crate::Env for Fire {
        fn observation_space(&self) -> crate::spaces::Space {
            Discrete::new(4, DiscreteOptions::default()).unwrap().into()
        }
        fn action_space(&self) -> crate::spaces::Space {
            self.observation_space()
        }
        fn reset(
            &mut self,
            _: Option<i64>,
            _: Option<&crate::InfoDict>,
        ) -> crate::Result<(crate::Value, crate::InfoDict)> {
            Ok((crate::Value::Int(0), crate::InfoDict::new()))
        }
        fn step(
            &mut self,
            _: Option<crate::Value>,
        ) -> crate::Result<(crate::Value, f64, bool, bool, crate::InfoDict)> {
            if let Some(token) = self.token.lock().unwrap().take() {
                token.cancel();
            }
            Ok((
                crate::Value::Int(1),
                1.,
                false,
                false,
                crate::InfoDict::new(),
            ))
        }
    }
    let token = Arc::new(Mutex::new(None));
    let server = EnvServer::new(
        Fire {
            token: token.clone(),
        },
        quick(),
    )
    .unwrap();
    server.start().unwrap();
    let mut remote = dial(server.address()).unwrap();
    remote.reset(None, None).unwrap();
    *token.lock().unwrap() = Some(remote.cancel_handle());
    assert_eq!(
        remote.step(crate::Value::Int(0)).unwrap_err(),
        crate::Error::Cancelled
    );
    let refused = remote.step(crate::Value::Int(0)).unwrap_err();
    assert_eq!(refused.class(), ErrorClass::RuntimeError, "{refused}");
    remote.reset(None, None).unwrap();
    remote.step(crate::Value::Int(0)).unwrap();
    remote.close().unwrap();
    server.shutdown().unwrap();
}

#[test]
fn a_server_that_never_answers_is_a_timeout_error_naming_the_env_server() {
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let base = listener.local_addr().unwrap().port();
    let (_, key) = rlmesh_session::address::launch_identity().unwrap();
    let timeout = Duration::from_millis(500);
    let started = std::time::Instant::now();
    let Err(err) = RemoteEnv::new(
        RemoteEnvOptions::default()
            .address(format!("127.0.0.1:{base}#{key}/env"))
            .connect_timeout(timeout),
    ) else {
        panic!("joined a host that never answers");
    };
    let waited = started.elapsed();
    assert_eq!(err.class(), ErrorClass::TimeoutError, "{err}");
    assert_eq!(
        err.to_string(),
        format!(
            "operation timed out after 500ms waiting for the env server at 127.0.0.1:{base}; could \
             not connect to an env at '127.0.0.1:{base}#…/env'; is the EnvServer running?"
        )
    );
    assert!(waited < Duration::from_secs(10), "{waited:?}");
    drop(listener);
}

#[test]
fn a_host_where_the_env_never_appears_is_a_timeout_error_naming_the_env() {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let mut host = runtime
        .block_on(rlmesh_session::address::host_at(
            "127.0.0.1:0".parse().unwrap(),
            "empty",
            Duration::from_secs(1),
            false,
        ))
        .unwrap();
    let address = host.address.participant_invite("env");
    let shown = rlmesh_session::address::redact(&address);
    let Err(err) = RemoteEnv::new(
        RemoteEnvOptions::default()
            .address(address)
            .connect_timeout(Duration::from_secs(1)),
    ) else {
        panic!("joined an env that never appeared");
    };
    let text = err.to_string();
    assert_eq!(err.class(), ErrorClass::TimeoutError, "{text}");
    assert!(
        text.starts_with(
            "operation timed out after 1s waiting for \"env\" to declare its parts in session "
        ) && text.ends_with(&format!(
            "(serving there: none yet); could not connect to an env at '{shown}'; is the \
             EnvServer running?"
        )),
        "{text}"
    );
    runtime.block_on(host.close()).unwrap();
}

#[test]
fn a_bare_host_and_port_is_the_env_there() {
    let counters = Arc::new(Counters::default());
    let server = EnvServer::new(
        Counter::new(&counters),
        EnvServerOptions {
            address: Some("127.0.0.1:0".into()),
            ..quick()
        },
    )
    .unwrap();
    server.start().unwrap();
    let bare = server
        .address()
        .strip_suffix("/env")
        .unwrap_or_else(|| panic!("{}", server.address()))
        .to_string();
    for address in [bare.clone(), format!("{bare}/env")] {
        let mut remote = dial(&address).unwrap();
        assert_eq!(remote.address(), format!("{bare}/env"));
        let (observation, _) = remote.reset(Some(1), None).unwrap();
        assert_eq!(observation, Value::Int(1));
        remote.close().unwrap();
    }
    server.shutdown().unwrap();
}

#[test]
fn a_bare_port_is_refused_naming_the_host_form() {
    for err in [
        dial("5555").err().unwrap(),
        EnvServer::new(
            Counter::new(&Arc::new(Counters::default())),
            EnvServerOptions {
                address: Some("5555".into()),
                ..quick()
            },
        )
        .err()
        .unwrap(),
    ] {
        assert_eq!(err.class(), ErrorClass::ValueError);
        assert!(err.to_string().contains("\":5555\""), "{err}");
    }
}

fn foreign_server(reply: &'static [u8], first: bool) -> u16 {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for conn in listener.incoming() {
            let Ok(mut conn) = conn else { return };
            std::thread::spawn(move || {
                let mut buf = [0u8; 256];
                if !first && !matches!(conn.read(&mut buf), Ok(n) if n > 0) {
                    return;
                }
                let _ = conn.write_all(reply);
                let _ = conn.read(&mut buf);
            });
        }
    });
    port
}

const H2_SETTINGS: &[u8] = &[0, 0, 0, 4, 0, 0, 0, 0, 0];

#[test]
fn a_01_grpc_server_is_named_not_timed_out() {
    for (reply, first, http2) in [
        (H2_SETTINGS, true, true),
        (H2_SETTINGS, false, true),
        (&b"HTTP/1.1 400 Bad Request\r\n\r\n"[..], true, false),
        (&b"HTTP/1.1 400 Bad Request\r\n\r\n"[..], false, false),
    ] {
        let port = foreign_server(reply, first);
        let started = std::time::Instant::now();
        let err = RemoteEnv::new(
            RemoteEnvOptions::default()
                .address(format!("127.0.0.1:{port}"))
                .connect_timeout(Duration::from_secs(20)),
        )
        .err()
        .unwrap();
        let text = err.to_string();
        assert_eq!(err.class(), ErrorClass::ProtocolException, "{text}");
        assert!(
            text.contains(&format!(
                "the server at 127.0.0.1:{port} doesn't speak the RLMesh session protocol"
            )) && text.contains("RLMesh 0.2 can't connect to 0.1"),
            "{text}"
        );
        assert_eq!(text.contains("HTTP/2"), http2, "{text}");
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "{:?}",
            started.elapsed()
        );
    }
}

#[test]
fn a_vector_clients_metadata_says_how_the_server_restarts_a_lane() {
    struct Declared(Pair, &'static str);
    impl VectorEnv for Declared {
        fn num_envs(&self) -> u64 {
            self.0.num_envs()
        }
        fn single_observation_space(&self) -> Space {
            self.0.single_observation_space()
        }
        fn single_action_space(&self) -> Space {
            self.0.single_action_space()
        }
        fn metadata(&self) -> Option<Metadata> {
            let mut metadata = Metadata::new();
            metadata.insert("rlmesh.gym.spec", "{}");
            metadata.insert("mine", 1);
            if !self.1.is_empty() {
                metadata.insert("autoreset_mode", self.1);
            }
            Some(metadata)
        }
        fn reset(
            &mut self,
            seed: Option<VectorSeed>,
            options: Option<&InfoDict>,
        ) -> Result<(Value, InfoDict)> {
            self.0.reset(seed, options)
        }
        fn step(
            &mut self,
            actions: Value,
        ) -> Result<(Value, Vec<f64>, Vec<bool>, Vec<bool>, InfoDict)> {
            self.0.step(actions)
        }
    }
    for (declared, reported) in [("", "Disabled"), ("NextStep", "NextStep")] {
        let pair = Pair {
            num_envs: 2,
            seen: Arc::default(),
        };
        let server = EnvServer::vector(Declared(pair, declared), quick()).unwrap();
        server.start().unwrap();
        let remote =
            RemoteVectorEnv::new(RemoteEnvOptions::default().address(server.address())).unwrap();
        let mut expected = Metadata::new();
        expected.insert("mine", 1);
        expected.insert("autoreset_mode", reported);
        assert_eq!(remote.metadata(), &expected);
    }
}

#[test]
fn a_reset_of_one_lane_answers_for_it_and_leaves_the_others_where_they_were() {
    let counters = Arc::new(Counters::default());
    let lanes = vec![Counter::new(&counters), Counter::new(&counters)];
    let server = EnvServer::lanes(lanes, quick()).unwrap();
    server.start().unwrap();
    let mut remote = dial_vector(server.address());
    let ids = |info: &InfoDict| match info.get("episode_ids") {
        Some(Value::List(ids)) => ids.clone(),
        other => panic!("{other:?}"),
    };
    let lane_values = |value: &Value| {
        let bytes = value.as_tensor().unwrap().buffer();
        let ints = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_ne_bytes(*b));
        ints.collect::<Vec<_>>()
    };
    let act = || Value::List(vec![Value::Int(1), Value::Int(1)]);
    let one = Some(VectorSeed::One(0));
    crate::ext::reset_lanes(&mut remote, &[1], one.clone(), None).unwrap();
    let err = remote.step(act()).unwrap_err();
    crate::ext::reset_lanes(&mut remote, &[0], one.clone(), None).unwrap();
    remote.step(act()).unwrap();
    assert_eq!(
        err.class(),
        ErrorClass::RuntimeError,
        "one lane is not all: {err}"
    );

    let seeds = Some(VectorSeed::Each(vec![0, 1]));
    let before = ids(&remote.reset(seeds, None).unwrap().1);
    let (observation, ..) = remote.step(act()).unwrap();
    assert_eq!(lane_values(&observation), [1, 2]);

    for (lanes, seeds, why) in [
        (
            &[7][..],
            None,
            "partial reset: there is no lane 7, only 0 to 1",
        ),
        (
            &[0, 1],
            one.clone(),
            "partial reset: 2 lanes need one seed each, or none, not 1",
        ),
    ] {
        let refused = crate::ext::reset_lanes(&mut remote, lanes, seeds, None).unwrap_err();
        assert_eq!(refused.class(), ErrorClass::ValueError);
        assert_eq!(refused.to_string(), why);
    }
    let (observation, info) = crate::ext::reset_lanes(&mut remote, &[1], one, None).unwrap();
    assert_eq!(lane_values(&observation), [0]);
    let after = ids(&info);
    assert!(after[0] == before[0] && after[1] != before[1]);

    let (observation, _, terminated, _, info) = remote.step(act()).unwrap();
    assert_eq!(lane_values(&observation), [2, 1]);
    assert_eq!(terminated, [false, false]);
    assert_eq!(ids(&info), after);
    drop(remote);
    server.shutdown().unwrap();
}

/// A counter whose resets fail while it is told so.
struct Balks(Counter, Arc<std::sync::atomic::AtomicBool>);

impl Env for Balks {
    fn observation_space(&self) -> Space {
        self.0.observation_space()
    }
    fn action_space(&self) -> Space {
        self.0.action_space()
    }
    fn reset(&mut self, seed: Option<i64>, opts: Option<&InfoDict>) -> Result<(Value, InfoDict)> {
        if self.1.load(Ordering::SeqCst) {
            return Err(Error::Runtime("not now".into()));
        }
        self.0.reset(seed, opts)
    }
    fn step(&mut self, action: Option<Value>) -> Result<(Value, f64, bool, bool, InfoDict)> {
        self.0.step(action)
    }
}

#[test]
fn a_reset_that_fails_halfway_is_not_followed_by_a_step() {
    let counters = Arc::new(Counters::default());
    let balks = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let lanes = [Arc::default(), Arc::clone(&balks)].map(|b| Balks(Counter::new(&counters), b));
    let server = EnvServer::lanes(lanes.into(), quick()).unwrap();
    server.start().unwrap();
    let mut remote = dial_vector(server.address());
    let act = || Value::List(vec![Value::Int(1), Value::Int(1)]);
    remote.reset(None, None).unwrap();
    for named in [&[][..], &[0, 1], &[1]] {
        remote.step(act()).unwrap();
        balks.store(true, Ordering::SeqCst);
        crate::ext::reset_lanes(&mut remote, named, None, None).unwrap_err();
        let err = remote.step(act()).unwrap_err();
        assert!(
            err.to_string().contains("its last reset did not succeed"),
            "{err}"
        );
        balks.store(false, Ordering::SeqCst);
        crate::ext::reset_lanes(&mut remote, named, None, None).unwrap();
    }
    remote.step(act()).unwrap();
    drop(remote);
    server.shutdown().unwrap();
}
