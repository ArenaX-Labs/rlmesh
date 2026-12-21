//! The same seeded evaluation over every env path: in one process by a direct call, over the
//! pair channel, and over the robot session kept behind `RLMESH_ENV_OVER_SESSION`. These tests
//! set process environment variables, so they take one lock.

#![allow(clippy::unwrap_used, clippy::expect_used, unsafe_code)]

mod common;

use std::sync::Mutex;

use common::toy::{Steps, Toy, model, sockets};
use rlmesh::lockstep::pair::{
    ENV_OVER_SESSION_VAR, EnvPathCounts, IN_PROCESS_WIRE_VAR, env_over_session, env_path_counts,
    in_process_wire,
};
use rlmesh::{EnvServer, EnvServerOptions, RunOptions};

static ENV: Mutex<()> = Mutex::new(());

const SEEDS: [i64; 4] = [3, 11, 4, 8];

fn set(var: &str, on: bool) {
    // SAFETY: every test in this binary holds `ENV` while it reads or writes the environment.
    unsafe {
        if on {
            std::env::set_var(var, "1");
        } else {
            std::env::remove_var(var);
        }
    }
}

struct Ran {
    rows: Vec<String>,
    episodes: Vec<String>,
    sockets: Vec<usize>,
}

fn run(target: impl FnOnce(&rlmesh::Model, RunOptions<'_>) -> rlmesh::RunResult) -> Ran {
    let model = model();
    let mut steps = Steps::default();
    let result = target(
        &model,
        RunOptions {
            seeds: Some(SEEDS.to_vec()),
            hooks: Some(&mut steps),
            ..Default::default()
        },
    );
    Ran {
        rows: steps.rows,
        episodes: result
            .episodes
            .iter()
            .map(|e| {
                format!(
                    "{} {:?} {} {} {} {} {:?} {:?}",
                    e.index,
                    e.seed,
                    e.steps,
                    e.reward,
                    e.terminated,
                    e.truncated,
                    e.success,
                    e.trial
                )
            })
            .collect(),
        sockets: steps.sockets,
    }
}

/// `ran`'s result, and what it did on the env path.
fn counted(ran: impl FnOnce() -> Ran) -> (Ran, EnvPathCounts) {
    let before = env_path_counts();
    let result = ran();
    let after = env_path_counts();
    let took = EnvPathCounts {
        listens: after.listens - before.listens,
        dials: after.dials - before.dials,
        direct: after.direct - before.direct,
    };
    (result, took)
}

fn in_process() -> Ran {
    run(|model, options| model.run(&mut Toy::new(), options).unwrap())
}

fn served() -> Ran {
    let server = EnvServer::new(
        Toy::new(),
        EnvServerOptions {
            address: Some("127.0.0.1:0/toy".into()),
            ..Default::default()
        },
    )
    .unwrap();
    server.start().unwrap();
    let ran = run(|model, options| model.run(server.address(), options).unwrap());
    server.shutdown().unwrap();
    ran
}

#[test]
fn one_seeded_evaluation_is_the_same_over_the_pair_the_session_and_a_direct_call() {
    let _env = ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    set(ENV_OVER_SESSION_VAR, false);
    set(IN_PROCESS_WIRE_VAR, false);
    assert!(!env_over_session() && !in_process_wire());
    let (direct, took) = counted(in_process);
    assert_eq!((took.direct, took.listens), (1, 0), "a direct call");
    let (pair, took) = counted(served);
    assert_eq!((took.direct, took.listens), (0, 1), "a pair server");
    set(IN_PROCESS_WIRE_VAR, true);
    assert!(in_process_wire());
    let (wired, took) = counted(in_process);
    assert_eq!(
        (took.direct, took.listens),
        (0, 1),
        "a pair server in this process"
    );
    set(IN_PROCESS_WIRE_VAR, false);
    set(ENV_OVER_SESSION_VAR, true);
    assert!(env_over_session());
    let (session, took) = counted(served);
    assert_eq!((took.direct, took.listens), (0, 0), "the session");
    let (session_in_process, took) = counted(in_process);
    assert_eq!(
        (took.direct, took.listens),
        (0, 0),
        "the session in this process"
    );
    set(ENV_OVER_SESSION_VAR, false);

    assert_eq!(direct.episodes.len(), SEEDS.len());
    assert!(direct.rows.len() > SEEDS.len() * 3, "{:?}", direct.rows);
    for (name, other) in [
        ("the pair", &pair),
        ("the pair in one process", &wired),
        ("the session", &session),
        ("the session in one process", &session_in_process),
    ] {
        assert_eq!(direct.episodes, other.episodes, "episodes over {name}");
        assert_eq!(direct.rows, other.rows, "steps over {name}");
    }
}

#[cfg(target_os = "linux")]
#[test]
fn a_run_of_an_env_in_this_process_opens_no_socket_listener_or_link() {
    let _env = ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    set(ENV_OVER_SESSION_VAR, false);
    set(IN_PROCESS_WIRE_VAR, false);
    let before = env_path_counts();
    let open = sockets();
    let ran = in_process();
    let after = env_path_counts();
    assert_eq!(ran.episodes.len(), SEEDS.len());
    assert_eq!(after.listens, before.listens, "no pair server listened");
    assert_eq!(after.dials, before.dials, "no pair dial");
    assert_eq!(after.direct, before.direct + 1, "one direct call path");
    assert!(
        ran.sockets.iter().all(|during| *during == open),
        "sockets during the run {:?}, {open} before it",
        ran.sockets
    );
    assert_eq!(sockets(), open);
}

/// Pair suite settings never touch the robot session: settings no pair dial could use still
/// attach to an env served over the session, and a pair server is refused under them, naming
/// the variable.
#[test]
fn pair_suite_settings_neither_reach_nor_block_the_robot_session() {
    let _env = ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    set(IN_PROCESS_WIRE_VAR, false);
    let quantum = |on: bool| {
        // SAFETY: every test in this binary holds `ENV` while it reads or writes the environment.
        unsafe {
            if on {
                std::env::set_var("RLMESH_PAIR_SUITES", "quantum");
            } else {
                std::env::remove_var("RLMESH_PAIR_SUITES");
            }
        }
    };
    for over_session in [true, false] {
        set(ENV_OVER_SESSION_VAR, over_session);
        let server = EnvServer::new(
            Toy::new(),
            EnvServerOptions {
                address: Some("127.0.0.1:0/toy".into()),
                ..Default::default()
            },
        )
        .unwrap();
        server.start().unwrap();
        quantum(true);
        let ran = model().run(
            server.address(),
            RunOptions {
                seeds: Some(vec![3]),
                ..Default::default()
            },
        );
        quantum(false);
        set(ENV_OVER_SESSION_VAR, false);
        server.shutdown().unwrap();
        match (over_session, ran) {
            (true, Ok(result)) => assert_eq!(result.episodes.len(), 1),
            (false, Err(err)) => {
                let text = err.to_string();
                assert!(
                    text.contains("RLMESH_PAIR_SUITES") && text.contains("quantum"),
                    "{text}"
                );
            }
            (over_session, other) => panic!("over the session: {over_session}: {other:?}"),
        }
    }
}

#[test]
fn a_run_of_an_env_in_this_process_reads_no_pair_suite_setting() {
    let _env = ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    set(ENV_OVER_SESSION_VAR, false);
    set(IN_PROCESS_WIRE_VAR, false);
    // SAFETY: every test in this binary holds `ENV` while it reads or writes the environment.
    unsafe { std::env::set_var("RLMESH_PAIR_SUITES", "quantum") };
    let ran = in_process();
    // SAFETY: as above.
    unsafe { std::env::remove_var("RLMESH_PAIR_SUITES") };
    assert_eq!(ran.episodes.len(), SEEDS.len());
}

/// The toy, declaring a chunk of 16 ticks at 20 ticks a second.
struct Declaring(Toy);

impl rlmesh::Env for Declaring {
    fn observation_space(&self) -> rlmesh::spaces::Space {
        self.0.observation_space()
    }

    fn action_space(&self) -> rlmesh::spaces::Space {
        self.0.action_space()
    }

    fn metadata(&self) -> Option<rlmesh::Metadata> {
        let mut metadata = rlmesh::Metadata::new();
        metadata.insert(rlmesh::ENV_CHUNK_KEY, rlmesh::Value::Int(16));
        metadata.insert(rlmesh::ENV_TICK_HZ_KEY, rlmesh::Value::Float(20.0));
        Some(metadata)
    }

    fn reset(
        &mut self,
        seed: Option<i64>,
        options: Option<&rlmesh::InfoDict>,
    ) -> rlmesh::Result<(rlmesh::Value, rlmesh::InfoDict)> {
        self.0.reset(seed, options)
    }

    fn step(
        &mut self,
        action: Option<rlmesh::Value>,
    ) -> rlmesh::Result<(rlmesh::Value, f64, bool, bool, rlmesh::InfoDict)> {
        self.0.step(action)
    }

    fn plan(&mut self, _actions: &[rlmesh::Value]) -> rlmesh::Result<()> {
        Ok(())
    }
}

/// The chunk and tick rate a custom driver reads off the env info of `env`, served in this
/// process and reached through `lockstep::connect`.
fn declared(env: impl rlmesh::Env + Send + 'static) -> (u32, Option<f64>) {
    let server = EnvServer::new(
        env,
        EnvServerOptions {
            address: Some("127.0.0.1:0/declaring".into()),
            ..Default::default()
        },
    )
    .unwrap();
    server.start().unwrap();
    let address = server.address().to_string();
    let read = rlmesh::binding::block_on_library(async move {
        let client = rlmesh::lockstep::connect(&address, Default::default())
            .await
            .unwrap();
        let info: &rlmesh::binding::runtime::GymEnvInfo = client.info();
        let read = (info.env_chunk().unwrap(), info.tick_hz().unwrap());
        client.close().await;
        read
    });
    server.shutdown().unwrap();
    read
}

#[test]
fn a_custom_driver_reads_the_env_s_declared_chunk_and_tick_rate_off_its_info_on_both_paths() {
    let _env = ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    set(IN_PROCESS_WIRE_VAR, false);
    for over_session in [false, true] {
        set(ENV_OVER_SESSION_VAR, over_session);
        let before = env_path_counts();
        let chunked = declared(Declaring(Toy::new()));
        let plain = declared(Toy::new());
        let listens = env_path_counts().listens - before.listens;
        set(ENV_OVER_SESSION_VAR, false);
        assert_eq!(listens, if over_session { 0 } else { 2 }, "pair servers");
        assert_eq!(
            chunked,
            (16, Some(20.0)),
            "over the session: {over_session}"
        );
        assert_eq!(plain, (1, None), "over the session: {over_session}");
    }
}
