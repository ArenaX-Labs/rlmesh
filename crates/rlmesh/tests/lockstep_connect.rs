#![allow(clippy::unwrap_used)]

mod common;

use std::io::BufRead;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use common::CatalogEnv;
use rlmesh::lockstep::ConnectOptions;
use rlmesh_spaces::AutoresetMode;

const CHILD: &str = "RLMESH_TEST_CONNECT_CHILD";

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn connect_child() {
    if std::env::var_os(CHILD).is_none() {
        return;
    }
    let binding = rlmesh::lockstep::bind_env("127.0.0.1:0/env").await.unwrap();
    let address = rlmesh_session::address::Address::participant(&binding.address()).unwrap();
    let port = address.host.and_then(|host| host.port).unwrap();
    println!("PORT {port}");
    binding
        .serve(
            Arc::new(CatalogEnv::new(1, AutoresetMode::Disabled, false)),
            rlmesh::lockstep::ServeOptions::default(),
            tokio_util::sync::CancellationToken::new(),
        )
        .await
        .unwrap();
}

struct Child(std::process::Child);

impl Drop for Child {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn options(timeout: Duration) -> ConnectOptions {
    ConnectOptions {
        timeout,
        ..Default::default()
    }
}

/// Below the range the kernel hands to `:0` binds, so no other test is given it.
fn unbound_port() -> u16 {
    let first = 20_000 + u16::try_from(std::process::id() % 10_000).unwrap_or(0);
    (first..30_000)
        .chain(20_000..first)
        .find(|port| std::net::TcpListener::bind(("127.0.0.1", *port)).is_ok())
        .expect("a free port below the kernel's range")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_connect_failure_says_whether_retrying_can_succeed() {
    let (identity, key) = rlmesh_session::address::launch_identity().unwrap();
    let (_, wrong) = rlmesh_session::address::launch_identity().unwrap();
    let mut child = Child(
        std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "connect_child", "--nocapture"])
            .env(CHILD, "1")
            .env(
                rlmesh_session::address::HOST_IDENTITY_VAR,
                identity.as_str(),
            )
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut lines = std::io::BufReader::new(child.0.stdout.take().unwrap()).lines();
    let port = loop {
        let line = lines.next().expect("the child serves").unwrap();
        if let Some(port) = line.strip_prefix("PORT ") {
            break port.to_string();
        }
    };

    let env = rlmesh::lockstep::connect(
        &format!("127.0.0.1:{port}#{key}/env"),
        options(Duration::from_secs(20)),
    )
    .await
    .expect("the right key connects");
    drop(env);

    let started = Instant::now();
    let refused = rlmesh::lockstep::connect(
        &format!("127.0.0.1:{port}#{wrong}/env"),
        options(Duration::from_secs(30)),
    )
    .await
    .err()
    .expect("a wrong key is refused");
    assert!(!refused.is_transient(), "{refused}");
    assert!(started.elapsed() < Duration::from_secs(15), "{refused}");
    assert!(refused.to_string().contains("refused"), "{refused}");
    assert!(!refused.to_string().contains(&wrong.to_string()));

    let missing = rlmesh::lockstep::connect(
        &format!("127.0.0.1:{port}#{key}/envv"),
        options(Duration::from_secs(2)),
    )
    .await
    .err()
    .expect("no such env");
    assert!(!missing.is_transient(), "{missing}");
    assert!(
        missing.to_string().contains("names another server"),
        "{missing}"
    );

    drop(child);
    let free_port = unbound_port();
    let keyed = format!("127.0.0.1:{free_port}#{key}/env");
    let dialing = tokio::spawn(async move {
        rlmesh::lockstep::connect(&keyed, options(Duration::from_secs(3))).await
    });
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert!(std::net::TcpListener::bind(("127.0.0.1", free_port)).is_ok());
    let absent = dialing.await.unwrap().err().expect("nobody listens");
    assert!(absent.is_transient(), "{absent}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_driver_whose_env_never_answers_ends_as_a_timeout() {
    let (_, key) = rlmesh_session::address::launch_identity().unwrap();
    let address = format!("127.0.0.1:{}#{key}/env", unbound_port());
    let options = options(Duration::from_millis(200));
    let err = rlmesh::binding::model::LockstepEnv::connect(&address, options)
        .await
        .err()
        .expect("nobody listens");
    assert_eq!(err.class(), rlmesh::ErrorClass::TimeoutError, "{err}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_env_declaring_an_edition_this_build_does_not_know_is_driven_by_what_it_publishes() {
    let binding = rlmesh::lockstep::bind_env(":0/catalog").await.unwrap();
    let address = binding.address();
    let mut published = rlmesh::binding::runtime::DriverDefaults::unpublished();
    published.default_max_episode_steps = 7;
    published.trial_index_option_key = "slot".into();
    published.success_info_keys = vec!["won".into()];
    let cancel = tokio_util::sync::CancellationToken::new();
    let served = tokio::spawn(binding.serve(
        Arc::new(CatalogEnv::new(1, AutoresetMode::Disabled, false)),
        rlmesh::lockstep::ServeOptions {
            workflow_edition: Some("2099.01".into()),
            driver_defaults: Some(published.clone()),
            ..Default::default()
        },
        cancel.clone(),
    ));
    let mut sent = published.clone();
    sent.driver_resets = Some(true);
    let wire = rlmesh::lockstep::connect(&address, ConnectOptions::default())
        .await
        .unwrap();
    assert_eq!(wire.info().workflow_edition, "2099.01");
    assert_eq!(wire.info().driver_defaults.as_ref(), Some(&sent));
    drop(wire);
    let connected =
        rlmesh::binding::model::LockstepEnv::connect(&address, ConnectOptions::default())
            .await
            .unwrap();
    assert_eq!(connected.driver_defaults(), &sent);
    drop(connected);
    let remote =
        rlmesh::RemoteEnv::new_async(rlmesh::RemoteEnvOptions::default().address(&address)).await;
    assert!(remote.is_ok(), "{:?}", remote.err());
    drop(remote);
    cancel.cancel();
    served.await.unwrap().unwrap();
}

#[test]
fn a_route_asks_again_for_an_env_that_is_not_ready() {
    use rlmesh::binding::routes::{Route, run_routes};
    use rlmesh_session::channel::{self, Call, ListenOptions, handler_fn};
    use rlmesh_session::wire::{CtlError, CtlStatus, ServerKind, version};

    let runtime = tokio::runtime::Runtime::new().unwrap();
    let cancel = rlmesh::ext::CancelToken::new();
    let asked = Arc::new(AtomicUsize::new(0));
    let not_ready = {
        let (cancel, asked) = (cancel.clone(), Arc::clone(&asked));
        handler_fn(move |_: Call| {
            if asked.fetch_add(1, Ordering::SeqCst) == 1 {
                cancel.cancel();
            }
            async { Err(CtlError::new(CtlStatus::NotReady, "not up yet")) }
        })
    };
    let listening = ListenOptions {
        supports: version::pair_server_features(ServerKind::Env),
        ..ListenOptions::default()
    };
    let serving = runtime
        .block_on(channel::listen(
            "127.0.0.1:0/late",
            ServerKind::Env,
            not_ready,
            listening,
        ))
        .unwrap();
    let options = rlmesh::RunOptions {
        episodes: Some(1),
        cancel: Some(cancel),
        ..Default::default()
    };
    let route = Route::new(serving.invite().unwrap(), options);
    let results = run_routes(rlmesh::RANDOM_SAMPLE, vec![route]).unwrap();
    assert!(results[0].is_err(), "{:?}", results[0]);
    assert_eq!(asked.load(Ordering::SeqCst), 2, "{:?}", results[0]);
    runtime.block_on(serving.close());
}
