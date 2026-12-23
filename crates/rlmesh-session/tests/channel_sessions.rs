//! A pair client asks its calls through one Zenoh session after another on its one link: what
//! that leaves behind, and that nothing about the connection shows it.
//!
//! The tests count what the whole process holds, so they run one at a time.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::ops::Deref;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use rlmesh_session::channel::{
    Answers, Call, Connection, DialOptions, Error, Handler, ListenOptions, Serving, connect, listen,
};
use rlmesh_session::crypto::{Security, StaticKeypair};
use rlmesh_session::host::OsRng;
use rlmesh_session::wire::{
    Answer, LockstepOp, LockstepRequest, LockstepResponse, LockstepResult, LockstepStep, Operation,
    ServerKind,
};
use tokio::sync::Semaphore;
use zenoh::internal::runtime::ZRuntime;

/// The calls a client asks through one Zenoh session.
const PER_SESSION: usize = 1000;
/// Tasks and files that come and go with the library itself, not with calls.
const SLACK: usize = 50;

static ONE_AT_A_TIME: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Tasks alive on every Zenoh runtime, where a query's sleeping task lives.
fn tasks() -> usize {
    [
        ZRuntime::Application,
        ZRuntime::Acceptor,
        ZRuntime::TX,
        ZRuntime::RX,
        ZRuntime::Net,
    ]
    .iter()
    .map(|runtime| runtime.deref().metrics().num_alive_tasks())
    .sum()
}

/// The process's open files, and its threads that close Zenoh sessions; 0 where `/proc` is
/// missing.
fn files_and_closers() -> (usize, usize) {
    let count = |dir: &str, keep: &dyn Fn(&std::path::Path) -> bool| {
        std::fs::read_dir(dir).map_or(0, |entries| {
            entries.flatten().filter(|e| keep(&e.path())).count()
        })
    };
    let closing = |path: &std::path::Path| {
        std::fs::read_to_string(path.join("comm")).is_ok_and(|name| name.trim() == "rlmesh-close")
    };
    (
        count("/proc/self/fd", &|_| true),
        count("/proc/self/task", &closing),
    )
}

/// Waits until the process holds no more tasks, files or closing threads than `before`.
async fn settles_to(before: (usize, usize)) {
    let settled = async {
        loop {
            let (files, closers) = files_and_closers();
            if tasks() <= before.0 && files <= before.1 && closers == 0 {
                return;
            }
            tokio::task::yield_now().await;
        }
    };
    if tokio::time::timeout(Duration::from_secs(60), settled)
        .await
        .is_err()
    {
        let (files, closers) = files_and_closers();
        panic!(
            "{} tasks, {files} files and {closers} closing threads are left of {before:?}",
            tasks()
        );
    }
}

/// Waits until fewer than `most` tasks are alive: a replaced session closes on its own time.
async fn falls_below(most: usize, what: &str) {
    let fallen = async {
        while tasks() >= most {
            tokio::task::yield_now().await;
        }
    };
    let fallen = tokio::time::timeout(Duration::from_secs(60), fallen).await;
    assert!(fallen.is_ok(), "{what}: {} tasks, not {most}", tasks());
}

/// An env that keeps the steps it ran in order; a render waits until the test lets it answer.
#[derive(Clone)]
struct Env {
    ran: Arc<Mutex<Vec<u64>>>,
    renders: Arc<AtomicUsize>,
    release: Arc<Semaphore>,
    side_by_side: bool,
}

impl Env {
    fn new(side_by_side: bool) -> Self {
        Self {
            ran: Arc::default(),
            renders: Arc::default(),
            release: Arc::new(Semaphore::new(0)),
            side_by_side,
        }
    }

    fn steps(&self) -> Vec<u64> {
        self.ran.lock().unwrap().clone()
    }
}

impl Handler for Env {
    async fn handle(&self, call: Call, answers: Answers) {
        let Operation::Env(LockstepRequest { op, .. }) = call.operation else {
            return;
        };
        let result = match op {
            LockstepOp::Step(step) => {
                self.ran.lock().unwrap().push(step.step);
                LockstepResult::Frame(Bytes::from(step.step.to_le_bytes().to_vec()))
            }
            LockstepOp::Render(lane) => {
                self.renders.fetch_add(1, Ordering::SeqCst);
                self.release.acquire().await.unwrap().forget();
                LockstepResult::Frame(Bytes::from(lane.to_le_bytes().to_vec()))
            }
            _ => LockstepResult::Probe,
        };
        answers.finish(Ok(Answer::Env(LockstepResponse {
            request_id: 0,
            result,
        })));
    }

    fn concurrent(&self) -> bool {
        self.side_by_side
    }
}

fn operation(op: LockstepOp) -> Operation {
    Operation::Env(LockstepRequest { request_id: 0, op })
}

fn step(n: u64) -> Operation {
    operation(LockstepOp::Step(LockstepStep {
        step: n,
        ..LockstepStep::default()
    }))
}

fn frame(answer: Answer) -> Bytes {
    match answer {
        Answer::Env(LockstepResponse {
            result: LockstepResult::Frame(frame),
            ..
        }) => frame,
        other => panic!("not a frame: {other:?}"),
    }
}

async fn serve(env: &Env, security: Security) -> Serving {
    let options = ListenOptions {
        security: Some(security),
        ..ListenOptions::default()
    };
    listen(
        "127.0.0.1:0/eval/env",
        ServerKind::Env,
        env.clone(),
        options,
    )
    .await
    .unwrap()
}

fn dial() -> DialOptions {
    DialOptions {
        ride: false,
        ..DialOptions::default()
    }
}

async fn client(serving: &Serving) -> Connection {
    connect(&serving.invite().unwrap(), ServerKind::Env, dial())
        .await
        .unwrap()
}

/// Steps `from..to`, 64 in flight at a time, each with a deadline of ten minutes.
async fn steps(client: &Connection, from: u64, to: u64) {
    let mut waiting = std::collections::VecDeque::new();
    for n in from..to {
        let within = Duration::from_secs(600);
        waiting.push_back((n, client.request_within(step(n), within).await.unwrap()));
        if waiting.len() == 64 || n + 1 == to {
            for (n, mut replies) in waiting.drain(..) {
                let answer = replies.next().await.unwrap().unwrap();
                assert_eq!(frame(answer)[..], n.to_le_bytes());
                assert!(replies.next().await.is_none(), "step {n} answered twice");
            }
        }
    }
}

/// What the process holds once the library's own runtimes, threads and files exist.
async fn warm() -> (usize, usize) {
    let env = Env::new(false);
    let serving = serve(&env, Security::Mac).await;
    let first = client(&serving).await;
    steps(&first, 0, 10).await;
    first.close().await;
    serving.close().await;
    while files_and_closers().1 > 0 {
        tokio::task::yield_now().await;
    }
    (tasks() + SLACK, files_and_closers().0 + SLACK)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn answered_calls_leave_no_task_behind_and_one_client_makes_them_all_in_order() {
    let _alone = ONE_AT_A_TIME.lock().await;
    let before = warm().await;
    for security in [Security::Mac, Security::Seal] {
        let env = Env::new(false);
        let serving = serve(&env, security).await;
        let driver = client(&serving).await;
        assert_eq!(driver.security(), Some(security));
        let live = serving.live();
        let total = 5 * PER_SESSION as u64;
        for from in (0..total).step_by(PER_SESSION) {
            steps(&driver, from, from + PER_SESSION as u64).await;
            assert_eq!(serving.live(), live, "the server still sees one client");
        }
        falls_below(before.0 + 3 * PER_SESSION, "after 5,000 answered calls").await;
        assert_eq!(env.steps(), (0..total).collect::<Vec<_>>());
        let other = DialOptions {
            identity: Some(StaticKeypair::generate(&mut OsRng).unwrap()),
            ..dial()
        };
        let second = connect(&serving.invite().unwrap(), ServerKind::Env, dial()).await;
        assert!(matches!(second, Err(Error::Busy(_))), "{second:?}");
        assert!(
            connect(&serving.invite().unwrap(), ServerKind::Env, other)
                .await
                .is_err()
        );
        assert_eq!(serving.stats().links_lost, 0);
        driver.close().await;
        serving.close().await;
    }
    settles_to(before).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn calls_that_take_long_are_answered_once_through_sessions_long_replaced() {
    let _alone = ONE_AT_A_TIME.lock().await;
    let before = warm().await;
    let env = Env::new(true);
    let serving = serve(&env, Security::Mac).await;
    let driver = client(&serving).await;
    let mut long = Vec::new();
    for lane in 0..4_u32 {
        let render = operation(LockstepOp::Render(lane));
        long.push((lane, driver.request(render).await.unwrap()));
        let from = u64::from(lane) * PER_SESSION as u64;
        steps(&driver, from, from + PER_SESSION as u64).await;
    }
    let holding = before.0 + 6 * PER_SESSION;
    falls_below(holding, "a held session keeps its own calls' tasks").await;
    env.release.add_permits(long.len());
    for (lane, mut replies) in long {
        assert_eq!(
            frame(replies.next().await.unwrap().unwrap())[..],
            lane.to_le_bytes()
        );
        assert!(replies.next().await.is_none());
    }
    assert_eq!(env.renders.load(Ordering::SeqCst), 4, "each ran once");
    steps(&driver, 0, 10).await;
    falls_below(before.0 + 3 * PER_SESSION, "once the long calls ended").await;
    driver.close().await;
    serving.close().await;
    settles_to(before).await;
}

/// How a connection ends while calls hold sessions already replaced and another is replaced.
#[derive(Clone, Copy, Debug)]
enum End {
    Close,
    Drop,
    DropOffTheRuntime,
    ServerGone,
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_connection_that_ends_while_a_session_is_replaced_leaves_nothing() {
    let _alone = ONE_AT_A_TIME.lock().await;
    let before = warm().await;
    for round in 0..5 {
        for end in [
            End::Close,
            End::Drop,
            End::DropOffTheRuntime,
            End::ServerGone,
        ] {
            let env = Env::new(true);
            let serving = serve(&env, Security::Mac).await;
            let driver = client(&serving).await;
            let held = driver.request(operation(LockstepOp::Render(0))).await;
            steps(&driver, 0, PER_SESSION as u64).await;
            let again = driver.request(operation(LockstepOp::Render(1))).await;
            // The next replacement starts a few calls after the end does.
            let calls = 2 * PER_SESSION as u64 - 6 - 2 * round;
            steps(&driver, PER_SESSION as u64, calls).await;
            let mut last = Vec::new();
            for n in 0..32 {
                last.extend(driver.request(step(n)).await.ok());
            }
            match end {
                End::Close => driver.close().await,
                End::Drop => drop(driver),
                End::DropOffTheRuntime => std::thread::spawn(move || drop(driver)).join().unwrap(),
                End::ServerGone => {
                    serving.close().await;
                    drop(driver);
                }
            }
            let calls = [held, again].into_iter().flatten().chain(last);
            for mut replies in calls {
                let ended = async { while replies.next().await.is_some() {} };
                let ended = tokio::time::timeout(Duration::from_secs(30), ended).await;
                assert!(ended.is_ok(), "a call never ended after {end:?}");
            }
        }
    }
    settles_to(before).await;
}
