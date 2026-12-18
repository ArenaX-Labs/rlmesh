//! A served env on the pair channel: what a driver sends to reach it, what either side sends at
//! rest, and how a killed or restarted driver hands the env on.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::print_stdout)]

mod common;

use std::io::BufRead;
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::CatalogEnv;
use common::toy::links_to;
use rlmesh::lockstep::pair::{PairProbe, env_path_counts};
use rlmesh::lockstep::{ConnectOptions, ServeOptions};
use rlmesh_spaces::{AutoresetMode, DType, SpaceValue, Tensor};
use tokio_util::sync::CancellationToken;

const CHILD: &str = "RLMESH_TEST_PAIR_DRIVER";

fn actions(seq: u8) -> Vec<SpaceValue> {
    vec![SpaceValue::Box(
        Tensor::from_vec(vec![seq; 28], vec![7], DType::Float32).unwrap(),
    )]
}

async fn serve(name: &str) -> (String, PairProbe, CancellationToken) {
    let binding = rlmesh::lockstep::bind_env(&format!("127.0.0.1:0/{name}"), false)
        .await
        .unwrap();
    assert!(!binding.is_session());
    let probe = binding.pair_probe().expect("a pair server");
    let address = binding.address();
    let cancel = CancellationToken::new();
    tokio::spawn(binding.serve(
        Arc::new(CatalogEnv::new(1, AutoresetMode::Disabled, false)),
        ServeOptions::default(),
        cancel.clone(),
    ));
    (address, probe, cancel)
}

fn over_the_wire() -> ConnectOptions {
    ConnectOptions {
        direct: false,
        ..ConnectOptions::default()
    }
}

#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cold_driver_reaches_its_first_reset_with_one_link_one_handshake_one_hello_and_one_describe()
 {
    let (address, probe, cancel) = serve("count").await;
    let port = probe.port().unwrap();
    assert_eq!(probe.stats().unwrap(), Default::default());
    assert_eq!(links_to(port), 0);
    let dials = env_path_counts().dials;

    let env = rlmesh::lockstep::connect(&address, over_the_wire())
        .await
        .unwrap();
    let stats = probe.stats().unwrap();
    assert_eq!(env_path_counts().dials, dials + 1, "one dial");
    assert_eq!(links_to(port), 1, "one link");
    assert_eq!(stats.handshakes, 1, "one handshake exchange");
    assert_eq!(stats.requests, 2, "the hello and the describe: {stats:?}");
    assert_eq!(probe.describes(), 1, "one describe");
    assert_eq!(probe.live().len(), 1);

    env.reset(&[], &[3], None, None).await.unwrap();
    let stats = probe.stats().unwrap();
    assert_eq!(stats.handshakes, 1);
    assert_eq!(stats.requests, 3, "then the reset: {stats:?}");
    assert_eq!(links_to(port), 1);
    env.close().await;
    cancel.cancel();
}

#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_served_env_and_a_driver_between_steps_send_nothing_but_the_keep_alive() {
    let (address, probe, cancel) = serve("quiet").await;
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(
        probe.stats().unwrap(),
        Default::default(),
        "an env with no driver hears and sends nothing"
    );

    let env = rlmesh::lockstep::connect(&address, over_the_wire())
        .await
        .unwrap();
    env.reset(&[], &[1], None, None).await.unwrap();
    env.step(&[], &actions(1), None).await.unwrap();
    let stepped = probe.stats().unwrap();
    let started = Instant::now();
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(
        probe.stats().unwrap(),
        stepped,
        "nothing either way between steps, before the keep-alive is due"
    );
    // The keep-alive goes out a quarter of the idle timeout (30 s) after the last request.
    tokio::time::sleep(Duration::from_millis(8_500).saturating_sub(started.elapsed())).await;
    let idle = probe.stats().unwrap();
    assert_eq!(idle.handshakes, stepped.handshakes);
    assert_eq!(
        idle.requests,
        stepped.requests + 1,
        "one keep-alive: {idle:?}"
    );
    assert_eq!(probe.live().len(), 1);
    env.step(&[], &actions(2), None).await.unwrap();
    env.close().await;
    cancel.cancel();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pair_driver_child() {
    let Ok(address) = std::env::var(CHILD) else {
        return;
    };
    let env = rlmesh::lockstep::connect(&address, over_the_wire())
        .await
        .unwrap();
    env.reset(&[], &[1], None, None).await.unwrap();
    println!("CONNECTED");
    tokio::time::sleep(Duration::from_secs(600)).await;
    drop(env);
}

struct Child(std::process::Child);

impl Child {
    fn drive(address: &str) -> Self {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "pair_driver_child", "--nocapture"])
            .env(CHILD, address)
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let mut lines = std::io::BufReader::new(child.stdout.take().unwrap()).lines();
        loop {
            let line = lines.next().expect("the child connects").unwrap();
            if line == "CONNECTED" {
                break;
            }
        }
        Self(child)
    }

    fn signal(&self, signal: &str) {
        let pid = self.0.id().to_string();
        let sent = std::process::Command::new("kill")
            .args([signal, &pid])
            .status()
            .unwrap();
        assert!(sent.success());
    }
}

impl Drop for Child {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

async fn freed_within(probe: &PairProbe, bound: Duration) -> Duration {
    let started = Instant::now();
    while !probe.live().is_empty() {
        assert!(started.elapsed() < bound, "the env is still held");
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    started.elapsed()
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_killed_driver_frees_the_env_and_a_restarted_one_takes_over_a_hung_ones_connection() {
    let (address, probe, cancel) = serve("handover").await;

    let killed = Child::drive(&address);
    let held = probe.live();
    assert_eq!(held.len(), 1);
    let name = probe.client(held[0]).unwrap();
    killed.signal("-KILL");
    let freed = freed_within(&probe, Duration::from_secs(2)).await;
    println!("freed {freed:?} after the kill");
    drop(killed);
    let env = rlmesh::lockstep::connect(&address, over_the_wire())
        .await
        .unwrap();
    env.reset(&[], &[2], None, None).await.unwrap();
    env.close().await;
    freed_within(&probe, Duration::from_secs(2)).await;

    let hung = Child::drive(&address);
    hung.signal("-STOP");
    let started = Instant::now();
    let restarted = rlmesh::lockstep::connect(&address, over_the_wire())
        .await
        .expect("a restarted driver with the same name takes over");
    let took = started.elapsed();
    println!("took over in {took:?}");
    assert!(took < Duration::from_secs(1), "{took:?}");
    let live = probe.live();
    assert_eq!(live.len(), 1, "the hung driver's connection is gone");
    assert_eq!(probe.client(live[0]).unwrap(), name, "under the same name");
    restarted.reset(&[], &[3], None, None).await.unwrap();
    restarted
        .step(&[], &actions(1), None)
        .await
        .expect("the restarted driver steps");
    hung.signal("-CONT");
    restarted.close().await;
    cancel.cancel();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_second_driver_in_one_process_is_told_the_env_is_held() {
    let (address, probe, cancel) = serve("held").await;
    let first = rlmesh::lockstep::connect(&address, ConnectOptions::default())
        .await
        .unwrap();
    let started = Instant::now();
    let second = rlmesh::lockstep::connect(&address, over_the_wire()).await;
    let err = second.err().expect("the env serves the first driver");
    assert!(err.is_transient(), "{err}");
    assert!(err.to_string().contains("serves another client"), "{err}");
    assert!(started.elapsed() < Duration::from_secs(3));
    first.reset(&[], &[1], None, None).await.unwrap();
    first.close().await;
    freed_within(&probe, Duration::from_secs(2)).await;
    let second = rlmesh::lockstep::connect(&address, over_the_wire())
        .await
        .expect("the env is free once the first driver closes");
    second.close().await;
    cancel.cancel();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_recorded_env_and_an_env_in_a_running_session_serve_over_the_session() {
    let recorded = rlmesh::lockstep::bind_env("127.0.0.1:0/rec", true)
        .await
        .unwrap();
    assert!(recorded.is_session());
    let joined = rlmesh::lockstep::bind_env(&recorded.address().replace("/rec", "/beside"), false)
        .await
        .unwrap();
    assert!(
        joined.is_session(),
        "an address of a running session joins it"
    );
    joined.close().await;
    recorded.close().await;
}
