//! A served env on the pair channel: what a driver sends to reach it, what either side sends at
//! rest, and how a killed or restarted driver hands the env on.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::print_stdout)]

mod common;

use std::io::BufRead;
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::CatalogEnv;
use common::toy::links_to;
use rlmesh::lockstep::client::PlayAsks;
use rlmesh::lockstep::pair::{PairProbe, env_path_counts};
use rlmesh::lockstep::{ConnectOptions, GymError, ServeOptions};
use rlmesh_spaces::{AutoresetMode, DType, SpaceValue, Tensor};
use tokio_util::sync::CancellationToken;

const CHILD: &str = "RLMESH_TEST_PAIR_DRIVER";
const CHILD_ID: &str = "RLMESH_TEST_PAIR_DRIVER_ID";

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

fn named(id: &str) -> ConnectOptions {
    ConnectOptions {
        id: Some(id.to_string()),
        ..over_the_wire()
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
    assert!(
        probe.settled(Duration::from_secs(10)).await,
        "the step's reply is delivered"
    );
    let stepped = probe.stats().unwrap();
    assert_eq!(stepped.delivered, stepped.replies, "{stepped:?}");
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(
        probe.stats().unwrap(),
        stepped,
        "nothing either way between steps, before the keep-alive is due"
    );
    // The keep-alive goes out a quarter of the idle timeout (30 s) after the last request.
    until(Duration::from_secs(25), || {
        probe.stats().unwrap().requests > stepped.requests
    })
    .await;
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
    let options = match std::env::var(CHILD_ID) {
        Ok(id) => named(&id),
        Err(_) => over_the_wire(),
    };
    let env = rlmesh::lockstep::connect(&address, options).await.unwrap();
    env.reset(&[], &[1], None, None).await.unwrap();
    println!("CONNECTED");
    let mut lines = std::io::stdin().lines();
    while let Some(Ok(line)) = lines.next() {
        let outcome = env.step(&[], &actions(1), None).await;
        println!("STEPPED {}", if outcome.is_ok() { "ok" } else { "failed" });
        if line == "quit" {
            break;
        }
    }
    drop(env);
}

struct Child {
    process: std::process::Child,
    lines: std::io::Lines<std::io::BufReader<std::process::ChildStdout>>,
}

impl Child {
    fn drive(address: &str, id: Option<&str>) -> Self {
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        command
            .args(["--exact", "pair_driver_child", "--nocapture"])
            .env(CHILD, address)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped());
        if let Some(id) = id {
            command.env(CHILD_ID, id);
        }
        let mut process = command.spawn().unwrap();
        let mut lines = std::io::BufReader::new(process.stdout.take().unwrap()).lines();
        Self::until(&mut lines, "CONNECTED");
        Self { process, lines }
    }

    fn until(
        lines: &mut std::io::Lines<std::io::BufReader<std::process::ChildStdout>>,
        prefix: &str,
    ) -> String {
        loop {
            let line = lines.next().expect("the child answers").unwrap();
            if line.starts_with(prefix) {
                return line;
            }
        }
    }

    fn step(&mut self) -> String {
        use std::io::Write;
        let stdin = self.process.stdin.as_mut().unwrap();
        writeln!(stdin, "step").unwrap();
        stdin.flush().unwrap();
        Self::until(&mut self.lines, "STEPPED")
    }

    fn signal(&self, signal: &str) {
        let pid = self.process.id().to_string();
        let sent = std::process::Command::new("kill")
            .args([signal, &pid])
            .status()
            .unwrap();
        assert!(sent.success());
    }
}

impl Drop for Child {
    fn drop(&mut self) {
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}

async fn until(bound: Duration, mut done: impl FnMut() -> bool) -> Duration {
    let started = Instant::now();
    while !done() {
        assert!(started.elapsed() < bound, "not within {bound:?}");
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    started.elapsed()
}

async fn freed_within(probe: &PairProbe, bound: Duration) -> Duration {
    until(bound, || probe.live().is_empty()).await
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_killed_driver_frees_the_env_and_a_restarted_one_takes_over_a_hung_ones_connection() {
    let (address, probe, cancel) = serve("handover").await;

    let killed = Child::drive(&address, None);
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

    let hung = Child::drive(&address, Some("evaluator-7"));
    hung.signal("-STOP");
    let started = Instant::now();
    let restarted = rlmesh::lockstep::connect(&address, named("evaluator-7"))
        .await
        .expect("a restarted driver with the same id takes over");
    let took = started.elapsed();
    println!("took over in {took:?}");
    assert!(took < Duration::from_secs(1), "{took:?}");
    let live = probe.live();
    assert_eq!(live.len(), 1, "the hung driver's connection is gone");
    assert_eq!(probe.client(live[0]).unwrap().as_str(), "evaluator-7");
    assert_ne!(probe.client(live[0]).unwrap(), name);
    restarted.reset(&[], &[3], None, None).await.unwrap();
    restarted
        .step(&[], &actions(1), None)
        .await
        .expect("the restarted driver steps");
    hung.signal("-CONT");
    restarted.close().await;
    cancel.cancel();
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_live_drivers_without_ids_in_two_processes_leave_each_other_alone() {
    let (address, probe, cancel) = serve("apart").await;
    let mut first = Child::drive(&address, None);
    let held = probe.live();
    assert_eq!(held.len(), 1);
    let owner = probe.client(held[0]).unwrap();

    let second = rlmesh::lockstep::connect(&address, over_the_wire()).await;
    let err = second.err().expect("the env serves the first driver");
    assert!(err.is_transient(), "{err}");
    assert!(err.to_string().contains("serves another client"), "{err}");
    assert_eq!(
        probe.live(),
        held,
        "the first driver's connection is untouched"
    );
    assert_eq!(probe.client(held[0]).unwrap(), owner);
    assert_eq!(first.step(), "STEPPED ok", "the first driver still steps");
    drop(first);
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
async fn a_recorded_env_serves_over_the_session_and_no_other_env_joins_one_running() {
    let recorded = rlmesh::lockstep::bind_env("127.0.0.1:0/rec", true)
        .await
        .unwrap();
    assert!(recorded.is_session());
    let invite = recorded.address();
    let (host, _) = invite.split_once('#').unwrap();
    for beside in [invite.replace("/rec", "/beside"), format!("{host}/beside")] {
        let refused = rlmesh::lockstep::bind_env(&beside, false).await;
        let refused = refused.unwrap_err().to_string();
        assert!(refused.contains("a port of its own"), "{refused}");
    }
    recorded.close().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_env_runs_only_lanes_its_connection_has_reset() {
    let binding = rlmesh::lockstep::bind_env("127.0.0.1:0/lanes", false)
        .await
        .unwrap();
    let address = binding.address();
    let env = CatalogEnv::new(2, AutoresetMode::Disabled, true);
    let trace = env.trace.clone();
    let cancel = CancellationToken::new();
    tokio::spawn(binding.serve(Arc::new(env), ServeOptions::default(), cancel.clone()));
    let one = actions(1);
    let both = [actions(1), actions(1)].concat();
    let ran = || trace.lock().unwrap().values().map(Vec::len).sum::<usize>();
    let refused = |lane: u32, result: Result<(), GymError>| {
        let err = result.expect_err("refused").to_string();
        let why =
            format!("needs a reset before it can step: this connection has not reset lane {lane}");
        assert!(err.contains(&why), "{err}");
    };

    let first = rlmesh::lockstep::connect(&address, over_the_wire())
        .await
        .unwrap();
    refused(0, first.step(&[], &both, None).await.map(drop));
    first.render(0, None).await.unwrap();
    first.reset(&[1], &[3], None, None).await.unwrap();
    first.step(&[1], &one, None).await.unwrap();
    let before = ran();
    refused(0, first.step(&[0], &one, None).await.map(drop));
    refused(0, first.step(&[], &both, None).await.map(drop));
    let leaves = [vec![bytes::Bytes::from(vec![1; 28])]];
    refused(0, first.plan_leaves(&[0], &leaves, None).await);
    let played = first
        .play_leaves(&[0], 0, &leaves, PlayAsks::default(), &mut |_| Ok(()))
        .await;
    refused(0, played.map(drop));
    assert_eq!(ran(), before, "a refused call never reaches the env");
    first.reset(&[], &[3, 4], None, None).await.unwrap();
    first.step(&[], &both, None).await.unwrap();
    first.close().await;

    let again = rlmesh::lockstep::connect(&address, over_the_wire())
        .await
        .unwrap();
    refused(1, again.step(&[1], &one, None).await.map(drop));
    again.reset(&[1], &[5], None, None).await.unwrap();
    again.step(&[1], &one, None).await.unwrap();
    again.close().await;
    cancel.cancel();
}
