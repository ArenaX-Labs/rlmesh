//! A run that asks for a recording of its env (`RLMESH_LOCKSTEP_RECORD`) gets one, the env in the
//! run's own process included.

#![allow(clippy::unwrap_used, clippy::expect_used, unsafe_code)]

mod common;

use common::toy::{Toy, model};
use rlmesh::RunOptions;
use rlmesh_session::record::{Recorded, read};

#[test]
fn a_recorded_run_of_an_env_in_this_process_writes_its_resets_and_steps() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run.mcap");
    // SAFETY: nextest runs each test in a process of its own, and nothing else here reads it.
    unsafe { std::env::set_var("RLMESH_LOCKSTEP_RECORD", &path) };
    let result = model()
        .run(
            &mut Toy::new(),
            RunOptions {
                seeds: Some(vec![3, 11]),
                ..Default::default()
            },
        )
        .unwrap();
    let steps: i64 = result.episodes.iter().map(|e| e.steps).sum();
    assert_eq!(result.episodes.len(), 2);

    let recorded = read(&path).expect("the run wrote its recording");
    let samples = recorded
        .iter()
        .filter(|m| matches!(m.message, Recorded::Sample(_)))
        .count();
    assert!(
        samples as i64 >= steps,
        "{samples} samples for {steps} steps and two resets"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_recorded_bind_of_a_runs_reserved_address_serves_over_the_session() {
    let reserved = format!("{}/env", rlmesh::lockstep::local_run_session().unwrap());
    let binding = rlmesh::lockstep::bind_env(&reserved, true).await.unwrap();
    assert!(
        binding.is_session(),
        "a recording is served over the session"
    );
    binding.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_pair_binding_refuses_to_serve_a_recording_it_cannot_make() {
    let binding = rlmesh::lockstep::bind_env("127.0.0.1:0/unrecorded", false)
        .await
        .unwrap();
    assert!(!binding.is_session());
    let options = rlmesh::lockstep::ServeOptions {
        record: Some("never.mcap".into()),
        ..Default::default()
    };
    let refused = binding
        .serve(
            std::sync::Arc::new(common::CatalogEnv::new(
                1,
                rlmesh_spaces::AutoresetMode::Disabled,
                false,
            )),
            options,
            tokio_util::sync::CancellationToken::new(),
        )
        .await;
    assert!(
        matches!(&refused, Err(rlmesh::lockstep::GymError::Config(why)) if why.contains("record")),
        "{refused:?}"
    );
}

#[test]
fn a_run_whose_env_fails_its_setup_gives_back_its_reserved_address() {
    use std::ffi::OsStr;
    #[cfg(unix)]
    let not_unicode = std::os::unix::ffi::OsStrExt::from_bytes(b"\"pick\xff\"");
    #[cfg(not(unix))]
    let not_unicode = OsStr::new("neither");
    let reserved = rlmesh::lockstep::pair::reserved_in_process();
    for branch in [OsStr::new("not json"), not_unicode, OsStr::new("[")] {
        // SAFETY: nextest runs each test in a process of its own, and nothing else here reads it.
        unsafe { std::env::set_var("RLMESH_EXPECTED_ENV_BRANCH", branch) };
        let failed = model().run(&mut Toy::new(), RunOptions::default());
        assert!(failed.is_err(), "the env's setup fails");
    }
    assert_eq!(rlmesh::lockstep::pair::reserved_in_process(), reserved);
}
