use super::*;

#[test]
fn a_started_server_serves_the_gymnasium_shape_and_closes_the_env() {
    let counters = Arc::new(Counters::default());
    let server = EnvServer::new(Counter::new(&counters), quick()).unwrap();
    assert!(
        crate::address::is_v2(server.address()),
        "{}",
        server.address()
    );
    assert_eq!(server.env_contract().id(), "Counter-v0");
    assert_eq!(server.env_contract().num_envs(), 1);
    assert_eq!(
        server.to_string(),
        format!(
            "EnvServer(address='{}')",
            rlmesh_session::address::redact(server.address())
        )
    );
    let err = server.wait(Some(Duration::ZERO)).unwrap_err();
    assert_eq!(err.class(), ErrorClass::RuntimeError);
    assert_eq!(err.to_string(), "wait() called before start()");

    server.start().unwrap();
    let err = server.start().unwrap_err();
    assert_eq!(err.class(), ErrorClass::RuntimeError);
    let mut remote = dial(server.address()).unwrap();
    let (observation, info) = reset(&mut remote, Some(1));
    assert_eq!(observation, Value::Int(1));
    let episode = info.get("episode_ids").cloned();
    assert!(matches!(&episode, Some(Value::List(ids)) if ids.len() == 1));
    let (observation, reward, _, _, info) = step(&mut remote, 1).unwrap();
    assert_eq!(observation, Value::Int(2));
    assert_eq!(reward, 1.0);
    assert_eq!(info.get("completed_episodes"), Some(&Value::Int(0)));
    assert_eq!(info.get("episode_ids"), episode.as_ref());
    let (_, _, terminated, _, info) = step(&mut remote, 1).unwrap();
    assert!(terminated);
    assert_eq!(info.get("completed_episodes"), Some(&Value::Int(1)));
    assert_eq!(info.get("episode_ids"), episode.as_ref());
    let (_, _, terminated, _, info) = step(&mut remote, 1).unwrap();
    assert!(terminated);
    assert_eq!(info.get("completed_episodes"), Some(&Value::Int(0)));
    assert_eq!(info.get("episode_ids"), episode.as_ref());
    let (_, info) = reset(&mut remote, Some(1));
    let next = info.get("episode_ids").cloned();
    assert!(matches!(&next, Some(Value::List(ids)) if ids.len() == 1));
    assert_ne!(next, episode);
    remote.close().unwrap();
    remote.close().unwrap();
    let err = remote.reset(None, None).unwrap_err();
    assert_eq!(err.class(), ErrorClass::RuntimeError);
    assert_eq!(err.to_string(), "RemoteEnv is closed");
    assert_eq!(remote.env_contract().id(), "Counter-v0");
    drop(remote);

    assert!(!server.wait(Some(Duration::from_millis(20))).unwrap());
    server.shutdown().unwrap();
    assert!(server.wait(None).unwrap());
    assert_eq!(counters.closes.load(Ordering::SeqCst), 1);
    let threads = counters.threads.lock().unwrap();
    assert!(
        threads.windows(2).all(|pair| pair[0] == pair[1]),
        "{threads:?}"
    );
    assert_ne!(threads[0], std::thread::current().id());
    let err = server.serve().unwrap_err();
    assert_eq!(
        err.to_string(),
        "serve() called after the server has been stopped"
    );
}

struct InfoKeys;

impl Env for InfoKeys {
    fn observation_space(&self) -> Space {
        Discrete::new(5, DiscreteOptions::default()).unwrap().into()
    }
    fn action_space(&self) -> Space {
        Discrete::new(2, DiscreteOptions::default()).unwrap().into()
    }
    fn reset(&mut self, _: Option<i64>, _: Option<&InfoDict>) -> Result<(Value, InfoDict)> {
        let mut info = InfoDict::new();
        info.insert("episode_ids", supplied_ids());
        Ok((Value::Int(0), info))
    }
    fn step(&mut self, _: Option<Value>) -> Result<(Value, f64, bool, bool, InfoDict)> {
        let mut info = InfoDict::new();
        info.insert("episode_ids", supplied_ids());
        info.insert("completed_episodes", Value::Text("env-value".into()));
        Ok((Value::Int(1), 1.0, true, false, info))
    }
}

fn supplied_ids() -> Value {
    Value::List(vec![Value::Text("env-supplied".into())])
}

#[derive(Clone, Default)]
struct Logged(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for Logged {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn the_client_keeps_env_info_under_reserved_names_and_logs_the_shadow_once() {
    let server = EnvServer::new(InfoKeys, quick()).unwrap();
    server.start().unwrap();
    let logged = Logged::default();
    let writer = logged.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_writer(move || writer.clone())
        .with_ansi(false)
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        let mut remote = dial(server.address()).unwrap();
        for _ in 0..2 {
            let (_, info) = reset(&mut remote, None);
            assert_eq!(info.get("episode_ids"), Some(&supplied_ids()));
            let (_, _, _, _, info) = step(&mut remote, 0).unwrap();
            assert_eq!(info.get("episode_ids"), Some(&supplied_ids()));
            assert_eq!(
                info.get("completed_episodes"),
                Some(&Value::Text("env-value".into()))
            );
        }
        remote.close().unwrap();
    });
    server.shutdown().unwrap();
    let logged = String::from_utf8(logged.0.lock().unwrap().clone()).unwrap();
    assert_eq!(
        logged
            .matches("shadows the runtime-reserved info key")
            .count(),
        1,
        "{logged}"
    );
}

#[test]
fn close_env_on_shutdown_false_leaves_the_env_open() {
    let counters = Arc::new(Counters::default());
    let server = EnvServer::new(
        Counter::new(&counters),
        EnvServerOptions {
            close_env_on_shutdown: false,
            ..Default::default()
        },
    )
    .unwrap();
    server.start().unwrap();
    server.shutdown().unwrap();
    assert_eq!(counters.closes.load(Ordering::SeqCst), 0);

    let server = EnvServer::new(Counter::new(&counters), quick()).unwrap();
    drop(server);
    assert_eq!(counters.closes.load(Ordering::SeqCst), 1);
}

#[test]
fn authored_step_failures_keep_their_wire_class_and_raw_text() {
    for (row, attached, error, class, text) in [
        (
            "recoverable",
            false,
            Error::environment_recoverable("try again"),
            ErrorClass::RecoverableEnvironmentException,
            "[INTERNAL] step failed: try again",
        ),
        (
            "invalid argument",
            false,
            Error::invalid_argument("boom"),
            ErrorClass::EnvironmentException,
            "[INTERNAL] step failed: boom",
        ),
        (
            "attached recoverable",
            true,
            Error::environment_recoverable("try again"),
            ErrorClass::RecoverableEnvironmentException,
            "[INTERNAL] step failed: try again",
        ),
        (
            "attached environment",
            true,
            Error::environment("failed"),
            ErrorClass::EnvironmentException,
            "[INTERNAL] step failed: failed",
        ),
        (
            "attached invalid argument",
            true,
            Error::invalid_argument("bad value"),
            ErrorClass::EnvironmentException,
            "[INTERNAL] step failed: bad value",
        ),
    ] {
        let counters = Arc::new(Counters::default());
        let mut env = Counter::new(&counters);
        env.fail_step = Some(if attached {
            crate::binding::AttachedError::attach(error, ())
        } else {
            error
        });
        let server = EnvServer::new(env, quick()).unwrap();
        server.start().unwrap();
        let mut remote = dial(server.address()).unwrap();
        reset(&mut remote, None);
        let err = step(&mut remote, 0).unwrap_err();
        assert_eq!(err.class(), class, "{row}");
        assert_eq!(err.to_string(), text, "{row}");
        drop(remote);
        server.shutdown().unwrap();
    }
}

#[test]
fn lanes_serve_one_endpoint_and_must_agree() {
    let counters = Arc::new(Counters::default());
    let server = EnvServer::lanes(
        vec![Counter::new(&counters), Counter::new(&counters)],
        quick(),
    )
    .unwrap();
    assert_eq!(server.env_contract().num_envs(), 2);
    server.shutdown().unwrap();
    assert_eq!(counters.closes.load(Ordering::SeqCst), 2);

    let mut odd = Counter::new(&counters);
    let mut metadata = Metadata::new();
    metadata.insert("render_fps", 30);
    odd.metadata = Some(metadata);
    let err = EnvServer::lanes(vec![Counter::new(&counters), odd], quick()).unwrap_err();
    assert_eq!(err.class(), ErrorClass::ValueError);
    assert!(err.to_string().contains("lane 1 disagrees"), "{err}");

    let err = EnvServer::lanes(Vec::<Counter>::new(), quick()).unwrap_err();
    assert_eq!(err.to_string(), "EnvServer needs at least one environment");
}

#[test]
fn a_single_env_client_counts_only_the_step_that_ends_the_open_episode() {
    let counters = Arc::new(Counters::default());
    let server = EnvServer::new(Counter::new(&counters), quick()).unwrap();
    server.start().unwrap();
    let mut remote = dial(server.address()).unwrap();
    let mut counted = Vec::new();
    let mut count = |remote: &mut RemoteEnv| {
        let (_, _, terminated, _, info) = step(remote, 1).unwrap();
        counted.push((terminated, info.get("completed_episodes").cloned()));
    };
    reset(&mut remote, Some(1));
    count(&mut remote);
    count(&mut remote);
    count(&mut remote);
    reset(&mut remote, Some(1));
    count(&mut remote);
    reset(&mut remote, Some(1));
    count(&mut remote);
    reset(&mut remote, Some(2));
    count(&mut remote);
    assert_eq!(
        counted,
        [
            (false, Some(Value::Int(0))),
            (true, Some(Value::Int(1))),
            (true, Some(Value::Int(0))),
            (false, Some(Value::Int(0))),
            (false, Some(Value::Int(0))),
            (true, Some(Value::Int(1))),
        ]
    );
    drop(remote);
    server.shutdown().unwrap();
}

#[test]
fn a_vector_client_counts_each_lane_episode_once() {
    let counters = Arc::new(Counters::default());
    let server = EnvServer::lanes(
        vec![Counter::new(&counters), Counter::new(&counters)],
        quick(),
    )
    .unwrap();
    server.start().unwrap();
    let mut remote =
        RemoteVectorEnv::new(RemoteEnvOptions::default().address(server.address())).unwrap();
    remote
        .reset(Some(VectorSeed::Each(vec![1, 2])), None)
        .unwrap();
    let mut counted = Vec::new();
    for _ in 0..3 {
        let (_, _, terminated, _, info) = remote
            .step(Value::List(vec![Value::Int(1), Value::Int(1)]))
            .unwrap();
        counted.push((terminated, info.get("completed_episodes").cloned()));
    }
    assert_eq!(
        counted,
        [
            (vec![false, true], Some(Value::Int(1))),
            (vec![true, true], Some(Value::Int(1))),
            (vec![true, true], Some(Value::Int(0))),
        ]
    );
    drop(remote);
    server.shutdown().unwrap();
}

#[test]
fn a_lane_that_fails_for_good_answers_while_another_still_steps() {
    let counters = Arc::new(Counters::default());
    let (release, gate) = std::sync::mpsc::channel();
    let mut slow = Counter::new(&counters);
    slow.gate = Some(gate);
    let mut dead = Counter::new(&counters);
    dead.fail_step = Some(Error::environment("its process was killed"));
    let server = EnvServer::lanes(vec![slow, dead], quick()).unwrap();
    server.start().unwrap();
    let mut remote = dial_vector(server.address());
    remote.reset(None, None).unwrap();
    let err = remote
        .step(Value::List(vec![Value::Int(1), Value::Int(1)]))
        .unwrap_err();
    assert_eq!(
        err.to_string(),
        "[INTERNAL] step failed: its process was killed"
    );
    release.send(()).unwrap();
    drop(remote);
    server.shutdown().unwrap();
    assert_eq!(counters.closes.load(Ordering::SeqCst), 2);
}

#[test]
fn v1_bind_addresses_are_refused() {
    let counters = Arc::new(Counters::default());
    for address in [
        "tcp://127.0.0.1:0",
        "unix:///tmp/env.sock",
        "https://127.0.0.1:5555",
    ] {
        let err = EnvServer::new(
            Counter::new(&counters),
            EnvServerOptions {
                address: Some(address.into()),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(
            err.to_string().contains(crate::address::V1_REFUSAL),
            "{err}"
        );
    }
}

#[test]
fn a_zero_timeout_is_refused_at_construction() {
    let counters = Arc::new(Counters::default());
    let err = EnvServer::new(
        Counter::new(&counters),
        EnvServerOptions {
            options: Some(crate::ServeOptions {
                close_timeout: Some(Duration::ZERO),
                ..Default::default()
            }),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert_eq!(err.to_string(), "close_timeout_seconds must be positive");
}

#[test]
fn a_foreground_serve_runs_lane_0_on_the_caller() {
    let counters = Arc::new(Counters::default());
    let server = Arc::new(EnvServer::new(Counter::new(&counters), quick()).unwrap());
    let address = server.address().to_string();
    let serving = {
        let server = Arc::clone(&server);
        std::thread::spawn(move || (std::thread::current().id(), server.serve()))
    };
    let mut remote = loop {
        if let Ok(remote) = dial(&address) {
            break remote;
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    reset(&mut remote, None);
    drop(remote);
    let err = server.wait(None).unwrap_err();
    assert!(err.to_string().contains("foreground"), "{err}");
    server.shutdown().unwrap();
    let (thread, result) = serving.join().unwrap();
    result.unwrap();
    assert!(server.wait(None).unwrap());
    let threads = counters.threads.lock().unwrap();
    assert!(threads.iter().all(|id| *id == thread), "{threads:?}");
    assert_eq!(counters.closes.load(Ordering::SeqCst), 1);
}

#[test]
fn serve_async_drops_stop_the_server() {
    let counters = Arc::new(Counters::default());
    let server = EnvServer::new(Counter::new(&counters), quick()).unwrap();
    client(async {
        let serving = server.serve_async();
        futures::pin_mut!(serving);
        assert!(futures::poll!(serving.as_mut()).is_pending());
    });
    assert!(server.wait(Some(Duration::from_secs(5))).unwrap());
    drop(server);
    assert_eq!(counters.closes.load(Ordering::SeqCst), 1);
}

#[test]
fn a_vector_env_sees_the_batched_layout() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let server = EnvServer::vector(
        Pair {
            num_envs: 2,
            seen: Arc::clone(&seen),
        },
        quick(),
    )
    .unwrap();
    assert_eq!(server.env_contract().num_envs(), 2);
    server.start().unwrap();
    let mut remote =
        RemoteVectorEnv::new(RemoteEnvOptions::default().address(server.address())).unwrap();
    assert_eq!(remote.num_envs(), 2);
    assert!(std::ptr::eq(
        remote.observation_space(),
        remote.single_observation_space()
    ));
    let (observation, info) = remote.reset(Some(VectorSeed::One(7)), None).unwrap();
    assert_eq!(observation.as_tensor().unwrap().shape(), &[2, 2]);
    assert!(matches!(info.get("episode_ids"), Some(Value::List(ids)) if ids.len() == 2));
    let (_, rewards, terminated, _, info) = remote
        .step(Value::List(vec![Value::Int(1), Value::Int(2)]))
        .unwrap();
    assert_eq!(rewards, vec![0.5, 0.5]);
    assert_eq!(terminated, vec![false, false]);
    assert_eq!(info.get("completed_episodes"), Some(&Value::Int(0)));
    let err =
        crate::ext::reset_lanes(&mut remote, &[u64::from(u32::MAX) + 1], None, None).unwrap_err();
    assert_eq!(err.class(), ErrorClass::ValueError);
    drop(remote);
    let err = dial(server.address()).unwrap_err();
    assert_eq!(err.class(), ErrorClass::ValueError);
    assert!(
        err.to_string().contains("Use RemoteVectorEnv instead"),
        "{err}"
    );
    server.shutdown().unwrap();
    let seen = seen.lock().unwrap();
    assert_eq!(seen[0], Value::Text("Some(One(7))".into()));
    let actions = seen[1].as_tensor().unwrap();
    assert_eq!(actions.shape(), &[2]);
    assert_eq!(actions.dtype(), DType::Int64);
}

#[test]
fn a_one_lane_vector_env_serves_as_a_scalar_lane() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let server = EnvServer::vector(
        Pair {
            num_envs: 1,
            seen: Arc::clone(&seen),
        },
        quick(),
    )
    .unwrap();
    assert_eq!(server.env_contract().num_envs(), 1);
    server.start().unwrap();
    let mut remote = dial(server.address()).unwrap();
    reset(&mut remote, Some(3));
    let (_, reward, _, _, _) = step(&mut remote, 2).unwrap();
    assert_eq!(reward, 0.5);
    drop(remote);
    let err =
        RemoteVectorEnv::new(RemoteEnvOptions::default().address(server.address())).unwrap_err();
    assert_eq!(err.class(), ErrorClass::ValueError);
    server.shutdown().unwrap();
    let seen = seen.lock().unwrap();
    assert_eq!(seen[0], Value::Text("Some(One(3))".into()));
    assert_eq!(seen[1], Value::List(vec![Value::Int(2)]));

    let err = EnvServer::vector(
        Pair {
            num_envs: 0,
            seen: Arc::new(Mutex::new(Vec::new())),
        },
        quick(),
    )
    .unwrap_err();
    assert_eq!(err.class(), ErrorClass::ValueError);
}

#[test]
fn autoreset_mode_follows_env_27() {
    let counters = Arc::new(Counters::default());
    for (mode, ok) in [
        (Value::Text("NextStep".into()), true),
        (Value::Text("Disabled".into()), true),
        (Value::Text("SameStep".into()), true),
        (Value::Text("Bogus".into()), false),
        (Value::None, false),
        (Value::Int(1), false),
    ] {
        let mut env = Counter::new(&counters);
        let mut metadata = Metadata::new();
        metadata.insert("autoreset_mode", mode.clone());
        env.metadata = Some(metadata);
        let result = EnvServer::new(env, quick());
        assert_eq!(result.is_ok(), ok, "{mode:?}");
        if let Err(err) = result {
            assert_eq!(err.class(), ErrorClass::ValueError);
        }
    }
}

/// Two floats where its space declares three, alone or once per sub-environment.
struct Misfit(u64);

fn floats(shape: &[i64]) -> Value {
    let bytes = vec![0; 4 * shape.iter().product::<i64>() as usize];
    let shape: Vec<usize> = shape.iter().map(|&dim| dim as usize).collect();
    Value::Tensor(Tensor::from_vec(bytes, &shape, DType::Float32).unwrap())
}

fn three_floats() -> Space {
    crate::spaces::Box::new(-1.0, 1.0, [3], BoxOptions::default())
        .unwrap()
        .into()
}

impl Env for Misfit {
    fn observation_space(&self) -> Space {
        three_floats()
    }
    fn action_space(&self) -> Space {
        Discrete::new(2, DiscreteOptions::default()).unwrap().into()
    }
    fn reset(&mut self, _: Option<i64>, _: Option<&InfoDict>) -> Result<(Value, InfoDict)> {
        Ok((floats(&[2]), InfoDict::new()))
    }
    fn step(&mut self, _: Option<Value>) -> Result<(Value, f64, bool, bool, InfoDict)> {
        Ok((floats(&[2]), 0.0, false, false, InfoDict::new()))
    }
    fn id(&self) -> Option<String> {
        Some("Misfit-v0".into())
    }
}

impl VectorEnv for Misfit {
    fn num_envs(&self) -> u64 {
        self.0
    }
    fn single_observation_space(&self) -> Space {
        three_floats()
    }
    fn single_action_space(&self) -> Space {
        Discrete::new(2, DiscreteOptions::default()).unwrap().into()
    }
    fn reset(&mut self, _: Option<VectorSeed>, _: Option<&InfoDict>) -> Result<(Value, InfoDict)> {
        Ok((floats(&[self.0 as i64, 2]), InfoDict::new()))
    }
    fn step(&mut self, _: Value) -> Result<(Value, Vec<f64>, Vec<bool>, Vec<bool>, InfoDict)> {
        let flags = vec![false; self.0 as usize];
        Ok((
            floats(&[self.0 as i64, 2]),
            vec![0.0; self.0 as usize],
            flags.clone(),
            flags,
            InfoDict::new(),
        ))
    }
    fn id(&self) -> Option<String> {
        Some("Misfit-v0".into())
    }
}

#[test]
fn an_observation_that_does_not_fit_is_a_value_error_naming_the_env_and_its_space() {
    let misfit = |err: Error| {
        assert_eq!(raised(&err), Some("ValueError"), "{err}");
        let text = err.to_string();
        assert!(
            text.contains(
                "reset failed: env \"Misfit-v0\" returned an observation that doesn't fit its declared \
                 observation space Box(-1.0, 1.0, (3,), float32): "
            ),
            "{text}"
        );
    };
    let server = EnvServer::new(Misfit(1), quick()).unwrap();
    server.start().unwrap();
    let mut remote = dial(server.address()).unwrap();
    misfit(remote.reset(None, None).unwrap_err());
    remote.close().unwrap();
    server.shutdown().unwrap();

    let server = EnvServer::vector(Misfit(1), quick()).unwrap();
    server.start().unwrap();
    let mut remote = dial(server.address()).unwrap();
    misfit(remote.reset(None, None).unwrap_err());
    remote.close().unwrap();
    server.shutdown().unwrap();

    let server = EnvServer::vector(Misfit(2), quick()).unwrap();
    server.start().unwrap();
    let mut remote = dial_vector(server.address());
    misfit(remote.reset(None, None).unwrap_err());
    remote.close().unwrap();
    server.shutdown().unwrap();
}

/// Renders what it is given; its observations are [`Pair`]'s.
struct Renders(Pair, Option<Value>);

impl VectorEnv for Renders {
    fn num_envs(&self) -> u64 {
        self.0.num_envs()
    }
    fn single_observation_space(&self) -> Space {
        self.0.single_observation_space()
    }
    fn single_action_space(&self) -> Space {
        self.0.single_action_space()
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
    fn render(&mut self) -> Result<Option<Value>> {
        Ok(self.1.clone())
    }
}

type Shown = Option<(Vec<usize>, u8)>;

/// Each lane's frame of a vector env of `lanes` that renders `frames`: its shape and first byte.
fn rendered(lanes: u64, frames: Option<Value>) -> Vec<Result<Shown>> {
    let pair = Pair {
        num_envs: lanes,
        seen: Arc::default(),
    };
    let server = EnvServer::vector(Renders(pair, frames), quick()).unwrap();
    server.start().unwrap();
    let mut remote = dial_vector(server.address());
    let shown = (0..lanes)
        .map(|lane| {
            Ok(remote.render(Some(lane))?.map(|frame| match frame {
                Value::Tensor(frame) => (frame.shape().to_vec(), frame.tobytes()[0]),
                other => panic!("{other:?}"),
            }))
        })
        .collect();
    remote.close().unwrap();
    server.shutdown().unwrap();
    shown
}

fn image(shape: &[usize], lanes: usize) -> Value {
    let each = shape.iter().product::<usize>() / lanes;
    let bytes = (0..lanes).flat_map(|lane| vec![lane as u8 + 5; each]);
    Value::Tensor(Tensor::from_vec(bytes.collect(), shape, DType::Uint8).unwrap())
}

#[test]
fn a_vector_env_renders_each_lanes_own_frame() {
    let own = |shape: &[usize]| -> Vec<_> {
        (5..8)
            .map(|value| Ok(Some((shape.to_vec(), value))))
            .collect()
    };
    let listed = |lanes: usize| {
        let frames = (0..lanes).map(|lane| {
            let bytes = vec![lane as u8 + 5; 4 * 6 * 3];
            Value::Tensor(Tensor::from_vec(bytes, &[4, 6, 3], DType::Uint8).unwrap())
        });
        Value::List(frames.collect())
    };
    assert_eq!(rendered(3, Some(listed(3))), own(&[4, 6, 3]));
    assert_eq!(rendered(3, Some(image(&[3, 4, 6, 3], 3))), own(&[4, 6, 3]));
    assert_eq!(rendered(3, Some(image(&[3, 4, 6], 3))), own(&[4, 6]));
    assert_eq!(rendered(3, None), vec![Ok(None); 3]);
    assert_eq!(
        rendered(3, Some(Value::List(vec![Value::None; 3]))),
        vec![Ok(None); 3]
    );

    let short = rendered(3, Some(listed(2)));
    let err = short[2].as_ref().unwrap_err();
    assert_eq!(raised(err), Some("ValueError"), "{err}");
    assert!(
        err.to_string()
            .contains("render failed: no frame for lane 2: the env rendered 2"),
        "{err}"
    );
}

#[test]
fn one_frame_of_a_whole_vector_env_is_lane_0s_and_no_image_is_an_error() {
    let tiled = rendered(3, Some(image(&[4, 18, 3], 1)));
    assert_eq!(tiled[0], Ok(Some((vec![4, 18, 3], 5))));
    for shown in &tiled[1..] {
        let err = shown.as_ref().unwrap_err();
        assert_eq!(raised(err), Some("ValueError"), "{err}");
        assert!(
            err.to_string()
                .contains("have its render() return one frame per lane"),
            "{err}"
        );
    }
    let alone = Pair {
        num_envs: 1,
        seen: Arc::default(),
    };
    let whole = image(&[4, 18, 3], 1);
    let server = EnvServer::vector(Renders(alone, Some(whole.clone())), quick()).unwrap();
    server.start().unwrap();
    let mut remote = dial(server.address()).unwrap();
    assert_eq!(remote.render(None).unwrap(), Some(whole));
    remote.close().unwrap();
    server.shutdown().unwrap();

    let empty = Renders(
        Pair {
            num_envs: 1,
            seen: Arc::default(),
        },
        Some(Value::List(Vec::new())),
    );
    let server = EnvServer::vector(empty, quick()).unwrap();
    server.start().unwrap();
    let mut remote = dial(server.address()).unwrap();
    let err = remote.render(None).unwrap_err();
    assert_eq!(raised(&err), Some("ValueError"), "{err}");
    remote.close().unwrap();
    server.shutdown().unwrap();

    for frames in [image(&[3, 5, 6, 7], 3), Value::Text("ansi".into())] {
        let shown = rendered(3, Some(frames));
        let err = shown[0].as_ref().unwrap_err();
        assert_eq!(raised(err), Some("TypeError"), "{err}");
        assert!(
            err.to_string()
                .contains("render failed: render() returned a ")
                && err.to_string().contains("which is no image"),
            "{err}"
        );
    }
}

/// Its `close` returns only once every other copy is closing too.
struct ClosesTogether(Counter, Arc<std::sync::Barrier>);

impl Env for ClosesTogether {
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
        self.1.wait();
        self.0.close()
    }
}

#[test]
fn copies_close_side_by_side_whether_or_not_they_were_served() {
    for started in [true, false] {
        let counters = Arc::new(Counters::default());
        let all = Arc::new(std::sync::Barrier::new(4));
        let copy = || ClosesTogether(Counter::new(&counters), Arc::clone(&all));
        let server = EnvServer::lanes((0..4).map(|_| copy()).collect(), quick()).unwrap();
        if started {
            server.start().unwrap();
        }
        server.shutdown().unwrap();
        assert_eq!(
            counters.closes.load(Ordering::SeqCst),
            4,
            "started: {started}"
        );
    }
}

#[test]
fn a_second_server_on_a_port_hears_what_is_served_there() {
    let counters = Arc::new(Counters::default());
    let first = EnvServer::new(Counter::new(&counters), quick()).unwrap();
    first.start().unwrap();
    let (at, _) = first.address().split_once('#').unwrap();
    let options = EnvServerOptions {
        address: Some(format!("{at}/arm")),
        ..quick()
    };
    let second = EnvServer::new(Counter::new(&counters), options);
    let err = second.and_then(|second| second.start()).unwrap_err();
    assert_eq!(
        err.to_string(),
        format!(
            "{at} is taken: env (an env) is served here, and no robot, controller or other server \
             can join it. To serve something else, use another port (\":0\" picks a free one)"
        )
    );
    first.shutdown().unwrap();
}
