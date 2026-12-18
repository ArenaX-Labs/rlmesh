//! The same seeded evaluation over every env path: in one process by a direct call, over the
//! pair channel, and over the robot session kept behind `RLMESH_ENV_OVER_SESSION`. These tests
//! set process environment variables, so they take one lock.

#![allow(clippy::unwrap_used, clippy::expect_used, unsafe_code)]

mod common;

use std::sync::Mutex;

use common::toy::{Steps, Toy, model, sockets};
use rlmesh::lockstep::pair::{ENV_OVER_SESSION_VAR, IN_PROCESS_WIRE_VAR, env_path_counts};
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
    let direct = in_process();
    let pair = served();
    set(IN_PROCESS_WIRE_VAR, true);
    let wired = in_process();
    set(IN_PROCESS_WIRE_VAR, false);
    set(ENV_OVER_SESSION_VAR, true);
    let session = served();
    let session_in_process = in_process();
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
