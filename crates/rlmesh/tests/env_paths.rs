//! The same seeded evaluation over both env paths: in one process by a direct call, and over the
//! pair channel. These tests set process environment variables, so they take one lock.

#![allow(clippy::unwrap_used, clippy::expect_used, unsafe_code)]

mod common;

use std::sync::Mutex;

use common::toy::{Steps, Toy, model, sockets};
use rlmesh::lockstep::pair::{
    EnvPathCounts, IN_PROCESS_WIRE_VAR, env_path_counts, in_process_wire,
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
fn one_seeded_evaluation_is_the_same_over_the_pair_and_a_direct_call() {
    let _env = ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    set(IN_PROCESS_WIRE_VAR, false);
    assert!(!in_process_wire());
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

    assert_eq!(direct.episodes.len(), SEEDS.len());
    assert!(direct.rows.len() > SEEDS.len() * 3, "{:?}", direct.rows);
    for (name, other) in [("the pair", &pair), ("the pair in one process", &wired)] {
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

/// A pair server whose suites the driver's settings do not allow is refused, naming the variable.
#[test]
fn a_run_under_suites_its_server_does_not_offer_names_the_setting() {
    let _env = ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    set(IN_PROCESS_WIRE_VAR, false);
    let server = EnvServer::new(
        Toy::new(),
        EnvServerOptions {
            address: Some("127.0.0.1:0/toy".into()),
            ..Default::default()
        },
    )
    .unwrap();
    server.start().unwrap();
    // SAFETY: every test in this binary holds `ENV` while it reads or writes the environment.
    unsafe { std::env::set_var("RLMESH_PAIR_SUITES", "quantum") };
    let ran = model().run(server.address(), RunOptions::default());
    // SAFETY: as above.
    unsafe { std::env::remove_var("RLMESH_PAIR_SUITES") };
    server.shutdown().unwrap();
    let text = ran.unwrap_err().to_string();
    assert!(
        text.contains("RLMESH_PAIR_SUITES") && text.contains("quantum"),
        "{text}"
    );
}

#[test]
fn a_run_of_an_env_in_this_process_reads_no_pair_suite_setting() {
    let _env = ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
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
fn a_custom_driver_reads_the_env_s_declared_chunk_and_tick_rate_off_its_info() {
    let _env = ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    set(IN_PROCESS_WIRE_VAR, false);
    assert_eq!(declared(Declaring(Toy::new())), (16, Some(20.0)));
    assert_eq!(declared(Toy::new()), (1, None));
}

#[test]
fn a_run_whose_env_fails_its_setup_gives_back_its_reserved_address() {
    let _env = ENV
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    set(IN_PROCESS_WIRE_VAR, false);
    use std::ffi::OsStr;
    #[cfg(unix)]
    let not_unicode = std::os::unix::ffi::OsStrExt::from_bytes(b"\"pick\xff\"");
    #[cfg(not(unix))]
    let not_unicode = OsStr::new("neither");
    let reserved = rlmesh::lockstep::pair::reserved_in_process();
    for branch in [OsStr::new("not json"), not_unicode, OsStr::new("[")] {
        // SAFETY: every test in this binary holds `ENV` while it reads or writes the environment.
        unsafe { std::env::set_var("RLMESH_EXPECTED_ENV_BRANCH", branch) };
        let failed = model().run(&mut Toy::new(), RunOptions::default());
        assert!(failed.is_err(), "the env's setup fails");
    }
    // SAFETY: as above.
    unsafe { std::env::remove_var("RLMESH_EXPECTED_ENV_BRANCH") };
    assert_eq!(rlmesh::lockstep::pair::reserved_in_process(), reserved);
}
