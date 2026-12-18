//! The pair channel over real Zenoh on loopback: a server listening at its own address and
//! clients dialling it.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use bytes::Bytes;
use rlmesh_session::address::{Address, LEASE_GRACE, host_at};
use rlmesh_session::channel::core::DEFAULT_LIMITS;
use rlmesh_session::channel::{
    Answers, Call, DialOptions, Error, Handler, ListenOptions, Serving, connect, handler_fn, listen,
};
use rlmesh_session::crypto::{Security, StaticKeypair};
use rlmesh_session::error::SessionError;
use rlmesh_session::host::OsRng;
use rlmesh_session::transport::{Transport, TransportConfig, TransportTuning};
use rlmesh_session::wire::{
    Answer, ChannelId, ChannelLimits, CtlError, CtlStatus, LockstepOp, LockstepReply,
    LockstepRequest, LockstepResponse, LockstepResult, LockstepStep, ModelReply, ModelRequest,
    Operation, PartValues, PriorityClass, Role, ServerKind,
};

const IDLE: Duration = Duration::from_secs(5);

fn limits() -> ChannelLimits {
    ChannelLimits {
        idle_timeout_ms: 5_000,
        ..DEFAULT_LIMITS
    }
}

fn options() -> ListenOptions {
    ListenOptions {
        limits: Some(limits()),
        ..ListenOptions::default()
    }
}

fn dial() -> DialOptions {
    DialOptions {
        ride: false,
        timeout: Duration::from_secs(10),
        ..DialOptions::default()
    }
}

fn keypair() -> StaticKeypair {
    StaticKeypair::generate(&mut OsRng).unwrap()
}

fn step(n: u64, payload: Bytes) -> Operation {
    Operation::Env(LockstepRequest {
        request_id: 0,
        op: LockstepOp::Step(LockstepStep {
            step: n,
            commands: vec![PartValues {
                channel: ChannelId(1),
                payload,
            }],
            ..LockstepStep::default()
        }),
    })
}

fn render(lane: u32) -> Operation {
    Operation::Env(LockstepRequest {
        request_id: 0,
        op: LockstepOp::Render(lane),
    })
}

fn obs(answer: &Answer) -> &LockstepReply {
    match answer {
        Answer::Env(LockstepResponse {
            result: LockstepResult::Obs(reply),
            ..
        }) => reply,
        other => panic!("not an observation: {other:?}"),
    }
}

fn frame(answer: &Answer) -> &Bytes {
    match answer {
        Answer::Env(LockstepResponse {
            result: LockstepResult::Frame(frame),
            ..
        }) => frame,
        other => panic!("not a frame: {other:?}"),
    }
}

fn echo(step: &LockstepStep) -> Answer {
    Answer::Env(LockstepResponse {
        request_id: 0,
        result: LockstepResult::Obs(Box::new(LockstepReply {
            step: step.step,
            observations: step.commands.clone(),
            ..LockstepReply::default()
        })),
    })
}

fn framed(bytes: Bytes) -> Answer {
    Answer::Env(LockstepResponse {
        request_id: 0,
        result: LockstepResult::Frame(bytes),
    })
}

/// An env: a step echoes its commands; a render of lane `n` answers `n` one-byte frames, the
/// last one final; lane 99 waits to be cancelled; lane 7 takes 7 s.
#[derive(Default)]
struct Env {
    ran: AtomicUsize,
    started: tokio::sync::Notify,
    stopped: AtomicBool,
}

#[derive(Clone, Default)]
struct EnvHandler(Arc<Env>);

impl Handler for EnvHandler {
    async fn handle(&self, call: Call, mut answers: Answers) {
        self.0.ran.fetch_add(1, Ordering::SeqCst);
        let Operation::Env(request) = call.operation else {
            return answers.finish(Err(CtlError::new(CtlStatus::Unsupported, "not an env")));
        };
        match request.op {
            LockstepOp::Step(step) => answers.finish(Ok(echo(&step))),
            LockstepOp::Render(99) => {
                self.0.started.notify_one();
                answers.cancelled().await;
                self.0.stopped.store(true, Ordering::SeqCst);
            }
            LockstepOp::Render(7) => {
                tokio::time::sleep(Duration::from_secs(7)).await;
                answers.finish(Ok(framed(Bytes::from_static(b"slow"))));
            }
            LockstepOp::Render(n) => {
                for i in 1..n {
                    answers
                        .send(framed(Bytes::from(vec![u8::try_from(i).unwrap()])))
                        .unwrap();
                }
                answers.finish(Ok(framed(Bytes::from(vec![u8::try_from(n).unwrap()]))));
            }
            _ => answers.finish(Ok(framed(Bytes::new()))),
        }
    }
}

async fn env_server(options: ListenOptions) -> (Serving, Arc<Env>) {
    let env = EnvHandler::default();
    let state = env.0.clone();
    let serving = listen("127.0.0.1:0/eval/cartpole", ServerKind::Env, env, options)
        .await
        .unwrap();
    (serving, state)
}

async fn until(within: Duration, mut done: impl FnMut() -> bool) -> Option<Duration> {
    let started = Instant::now();
    while started.elapsed() < within {
        if done() {
            return Some(started.elapsed());
        }
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    None
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_env_and_a_model_answer_under_mac_and_seal() {
    for security in [Security::Mac, Security::Seal] {
        let (serving, env) = env_server(ListenOptions {
            security: Some(security),
            ..options()
        })
        .await;
        let invite = serving.invite().unwrap();
        let client = connect(&invite, ServerKind::Env, dial()).await.unwrap();
        assert_eq!(client.security(), Some(security));
        assert_eq!(serving.live(), vec![client.generation()]);
        let payload = Bytes::from_static(b"forty-two");
        let answer = client.call(step(3, payload.clone())).await.unwrap();
        assert_eq!(obs(&answer).step, 3);
        assert_eq!(obs(&answer).observations[0].payload, payload);
        assert_eq!(env.ran.load(Ordering::SeqCst), 1);
        let wrong = client
            .request(Operation::Model(ModelRequest::Describe))
            .await;
        assert!(matches!(wrong, Err(Error::Channel(_))), "{wrong:?}");
        client.close().await;

        let model = handler_fn(|call: Call| async move {
            match call.operation {
                Operation::Model(ModelRequest::Describe) => Ok(Answer::Model(
                    Box::new(ModelReply::Described(format!("echo for {}", call.client))),
                    None,
                )),
                _ => Ok(Answer::Model(Box::new(ModelReply::Done), None)),
            }
        })
        .side_by_side(true);
        let models = listen(
            "127.0.0.1:0/eval/policy",
            ServerKind::Model,
            model,
            ListenOptions {
                security: Some(security),
                ..options()
            },
        )
        .await
        .unwrap();
        let invite = models.invite().unwrap();
        let named = DialOptions {
            name: Some("runner".parse().unwrap()),
            ..dial()
        };
        let first = connect(&invite, ServerKind::Model, named.clone())
            .await
            .unwrap();
        let second = connect(&invite, ServerKind::Model, named).await.unwrap();
        for client in [&first, &second] {
            let answer = client
                .call(Operation::Model(ModelRequest::Describe))
                .await
                .unwrap();
            assert_eq!(
                answer,
                Answer::Model(
                    Box::new(ModelReply::Described("echo for runner".into())),
                    None
                )
            );
        }
        assert_eq!(models.live().len(), 2, "a model serves several clients");
        let refused = connect(&invite, ServerKind::Env, dial()).await;
        assert!(
            matches!(&refused, Err(Error::Channel(err)) if err.to_string().contains("serves a model")),
            "{refused:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_idle_channel_sends_one_keep_alive_a_quarter_idle_and_nothing_else() {
    let (serving, _) = env_server(options()).await;
    let invite = serving.invite().unwrap();
    let address = serving.address().unwrap().clone();
    let observer = Transport::open(
        &TransportConfig::shared(&[], &[&format!("tcp/{}", address.base)]).with_tuning(
            TransportTuning {
                client: true,
                link: address.link_auth(),
                ..TransportTuning::default()
            },
        ),
    )
    .await
    .unwrap();
    let published = Arc::new(AtomicUsize::new(0));
    let counted = published.clone();
    let _samples = observer
        .control()
        .declare_subscriber("**")
        .callback(move |_| {
            counted.fetch_add(1, Ordering::SeqCst);
        })
        .await
        .unwrap();
    let tokens = Arc::new(AtomicUsize::new(0));
    let counted = tokens.clone();
    let _tokens = observer
        .control()
        .liveliness()
        .declare_subscriber("**")
        .history(true)
        .callback(move |_| {
            counted.fetch_add(1, Ordering::SeqCst);
        })
        .await
        .unwrap();

    let client = connect(&invite, ServerKind::Env, dial()).await.unwrap();
    client.call(step(1, Bytes::new())).await.unwrap();
    let before = serving.stats();
    assert_eq!((before.handshakes, before.requests), (1, 2), "{before:?}");
    let watched = IDLE / 4 + IDLE / 8;
    tokio::time::sleep(watched).await;
    let after = serving.stats();
    assert_eq!(
        after.requests - before.requests,
        1,
        "one keep-alive in {watched:?}: {after:?}"
    );
    assert_eq!(after.handshakes, 1);
    assert_eq!(published.load(Ordering::SeqCst), 0, "nothing published");
    assert_eq!(tokens.load(Ordering::SeqCst), 0, "no liveliness token");

    observer
        .control()
        .put("rlmesh/v2/local/probe", "seen")
        .await
        .unwrap();
    until(Duration::from_secs(2), || {
        published.load(Ordering::SeqCst) == 1
    })
    .await
    .expect("the observer sees what is published");
    drop(client);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_dropped_or_closed_client_frees_an_exclusive_server_at_once() {
    let (first, second) = (keypair(), keypair());
    let (serving, _) = env_server(ListenOptions {
        admit: vec![*first.public(), *second.public()],
        ..options()
    })
    .await;
    let invite = serving.invite().unwrap();
    let as_identity = |identity: &StaticKeypair| DialOptions {
        identity: Some(identity.clone()),
        ..dial()
    };
    let client = connect(&invite, ServerKind::Env, as_identity(&first))
        .await
        .unwrap();
    drop(client);
    let freed = until(Duration::from_secs(2), || serving.live().is_empty())
        .await
        .expect("a dropped client frees the server");
    eprintln!("dropped client: server free after {freed:?}");
    let client = connect(&invite, ServerKind::Env, as_identity(&second))
        .await
        .unwrap();
    let closed = Instant::now();
    client.close().await;
    until(Duration::from_secs(2), || serving.live().is_empty())
        .await
        .expect("a closed client frees the server");
    eprintln!("closed client: server free after {:?}", closed.elapsed());
    connect(&invite, ServerKind::Env, as_identity(&first))
        .await
        .unwrap();
}

const CHILD: &str = "RLMESH_TEST_CHANNEL_CHILD";

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn child_holding_a_connection() {
    let Ok(invite) = std::env::var(CHILD) else {
        return;
    };
    let client = connect(&invite, ServerKind::Env, dial()).await.unwrap();
    client.call(step(1, Bytes::new())).await.unwrap();
    println!("CONNECTED");
    tokio::time::sleep(Duration::from_secs(60)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_killed_client_frees_an_exclusive_server_for_another_identity() {
    use std::io::BufRead;
    let other = keypair();
    let (serving, _) = env_server(ListenOptions {
        admit: vec![*other.public()],
        ..options()
    })
    .await;
    let invite = serving.invite().unwrap();
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["child_holding_a_connection", "--exact", "--nocapture"])
        .env(CHILD, &invite)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let mut lines = std::io::BufReader::new(child.stdout.take().unwrap()).lines();
    let connected = tokio::task::spawn_blocking(move || {
        lines.any(|line| line.is_ok_and(|line| line.contains("CONNECTED")))
    })
    .await
    .unwrap();
    assert!(connected, "the child connected");
    assert_eq!(serving.live().len(), 1);
    let as_other = DialOptions {
        identity: Some(other),
        ..dial()
    };
    let busy = connect(&invite, ServerKind::Env, as_other.clone()).await;
    assert!(matches!(busy, Err(Error::Busy(_))), "{busy:?}");
    let killed = Instant::now();
    child.kill().unwrap();
    child.wait().unwrap();
    until(Duration::from_secs(4), || serving.live().is_empty())
        .await
        .expect("a killed client's link closing frees the server");
    let freed = killed.elapsed();
    eprintln!("killed client: server free {freed:?} after the kill");
    assert!(freed < IDLE, "freed by the link, not the idle timeout");
    assert_eq!(serving.stats().links_lost, 1);
    let next = connect(&invite, ServerKind::Env, as_other).await.unwrap();
    next.call(step(2, Bytes::new())).await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_second_identity_is_busy_and_the_same_identity_supersedes() {
    let (first, second) = (keypair(), keypair());
    let (serving, _) = env_server(ListenOptions {
        admit: vec![*first.public(), *second.public()],
        ..options()
    })
    .await;
    let invite = serving.invite().unwrap();
    let as_identity = |identity: &StaticKeypair| DialOptions {
        identity: Some(identity.clone()),
        ..dial()
    };
    let old = connect(&invite, ServerKind::Env, as_identity(&first))
        .await
        .unwrap();
    let busy = connect(&invite, ServerKind::Env, as_identity(&second)).await;
    match busy {
        Err(Error::Busy(refusal)) => assert!(refusal.message.contains("another client")),
        other => panic!("not busy: {other:?}"),
    }
    let new = connect(&invite, ServerKind::Env, as_identity(&first)).await;
    assert!(
        matches!(&new, Err(Error::Busy(refusal)) if refusal.message.contains("another client")),
        "the same key under another name is another client: {new:?}"
    );
    let named = |identity: &StaticKeypair| DialOptions {
        name: Some("runner".parse().unwrap()),
        ..as_identity(identity)
    };
    drop(old);
    until(Duration::from_secs(2), || serving.live().is_empty())
        .await
        .unwrap();
    let old = connect(&invite, ServerKind::Env, named(&first))
        .await
        .unwrap();
    let new = connect(&invite, ServerKind::Env, named(&first))
        .await
        .unwrap();
    assert_eq!(serving.live(), vec![new.generation()]);
    assert!(new.generation() > old.generation());
    new.call(step(1, Bytes::new())).await.unwrap();
    let superseded = old.call(step(1, Bytes::new())).await;
    assert!(
        matches!(superseded, Err(Error::Gone { attempts: 3, .. })),
        "{superseded:?}"
    );
    let unknown = connect(
        &invite,
        ServerKind::Env,
        DialOptions {
            identity: Some(keypair()),
            ..dial()
        },
    )
    .await;
    assert!(
        matches!(&unknown, Err(Error::Channel(err)) if err.to_string().contains("not accepted")),
        "{unknown:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_request_streams_several_answers_and_a_cancelled_one_stops_its_handler() {
    let (serving, env) = env_server(options()).await;
    let client = connect(&serving.invite().unwrap(), ServerKind::Env, dial())
        .await
        .unwrap();
    let mut replies = client.request(render(4)).await.unwrap();
    let mut got = Vec::new();
    while let Some(answer) = replies.next().await {
        got.push(frame(&answer.unwrap())[0]);
    }
    assert_eq!(got, vec![1, 2, 3, 4]);

    let mut waiting = client.request(render(99)).await.unwrap();
    tokio::time::timeout(Duration::from_secs(2), env.started.notified())
        .await
        .unwrap();
    client.cancel(waiting.request_id()).await.unwrap();
    let cancelled = waiting.next().await;
    assert!(
        matches!(cancelled, Some(Err(Error::Cancelled(_)))),
        "{cancelled:?}"
    );
    until(Duration::from_secs(2), || {
        env.stopped.load(Ordering::SeqCst)
    })
    .await
    .expect("the handler saw the cancel");
    let answer = client.call(step(5, Bytes::new())).await.unwrap();
    assert_eq!(obs(&answer).step, 5, "the env serves the next call");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_call_slower_than_the_idle_timeout_is_held_by_working_notices() {
    let (serving, _) = env_server(options()).await;
    let client = connect(&serving.invite().unwrap(), ServerKind::Env, dial())
        .await
        .unwrap();
    let started = Instant::now();
    let answer = client.call(render(7)).await.unwrap();
    assert!(started.elapsed() > IDLE, "{:?}", started.elapsed());
    assert_eq!(frame(&answer).as_ref(), b"slow");
    assert_eq!(serving.live(), vec![client.generation()]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn thirty_two_mebibytes_each_way_and_the_connection_stays_live() {
    let (serving, _) = env_server(options()).await;
    let client = connect(&serving.invite().unwrap(), ServerKind::Env, dial())
        .await
        .unwrap();
    let big = Bytes::from((0..32_u32 << 20).map(|i| i as u8).collect::<Vec<u8>>());
    let started = Instant::now();
    let answer = client.call(step(1, big.clone())).await.unwrap();
    eprintln!("32 MiB request and answer: {:?}", started.elapsed());
    assert_eq!(obs(&answer).observations[0].payload, big);

    let requests = serving.stats().requests;
    let streaming = Instant::now();
    let mut calls = 0;
    while streaming.elapsed() < IDLE + IDLE / 2 {
        let answer = client.call(step(2, big.clone())).await.unwrap();
        assert_eq!(obs(&answer).observations[0].payload.len(), big.len());
        calls += 1;
    }
    eprintln!(
        "{calls} round trips of 32 MiB in {:?}; {} requests reached the server",
        streaming.elapsed(),
        serving.stats().requests - requests
    );
    assert_eq!(serving.live(), vec![client.generation()]);
    client.call(step(3, Bytes::new())).await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_session_participant_and_a_pair_client_each_read_why_the_other_refuses() {
    let (serving, _) = env_server(options()).await;
    let address = serving.address().unwrap().clone();
    let joined = address
        .join(
            "robot",
            vec![Role::Embodiment],
            PriorityClass::Model,
            Duration::from_secs(8),
        )
        .await;
    match joined {
        Err(SessionError::NotSession(why)) => {
            assert!(why.contains("pair channel"), "{why}");
            assert!(why.contains("is a pair server"), "{why}");
        }
        Err(other) => panic!("not a readable refusal: {other:?}"),
        Ok(_) => panic!("a session participant attached to a pair server"),
    }

    let mut placed = host_at("127.0.0.1:0".parse().unwrap(), "eval", LEASE_GRACE, false)
        .await
        .unwrap();
    let invite = placed.address.participant_invite("cartpole");
    let dialled = connect(&invite, ServerKind::Env, dial()).await;
    match dialled {
        Err(Error::NotChannel(why)) => assert!(why.contains("robot session's host"), "{why}"),
        other => panic!("not a readable refusal: {other:?}"),
    }
    placed.close().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_client_in_the_servers_process_rides_its_session() {
    let (serving, _) = env_server(options()).await;
    let base = serving.address().unwrap().base;
    let keyless = format!("{base}/eval/cartpole");
    assert!(Address::participant(&keyless).unwrap().key.is_none());
    let client = connect(
        &keyless,
        ServerKind::Env,
        DialOptions {
            ride: true,
            ..dial()
        },
    )
    .await
    .unwrap();
    let answer = client
        .call(step(9, Bytes::from_static(b"x")))
        .await
        .unwrap();
    assert_eq!(obs(&answer).step, 9);
    drop(client);
    until(Duration::from_secs(2), || serving.live().is_empty())
        .await
        .expect("a dropped riding client closes");
}

#[test]
fn dropping_a_connection_takes_no_wakeup_of_another_future() {
    use std::future::Future;
    use std::task::Poll;

    let runtime = tokio::runtime::Runtime::new().unwrap();
    let (serving, client) = runtime.block_on(async {
        let (serving, _) = env_server(options()).await;
        let client = connect(&serving.invite().unwrap(), ServerKind::Env, dial())
            .await
            .unwrap();
        (serving, client)
    });
    let sibling = async move { drop(client) };
    let other = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let (done, finished) = std::sync::mpsc::channel();
    let handle = other.handle().clone();
    std::thread::spawn(move || {
        handle.block_on(async move {
            let mut timer = Box::pin(tokio::time::sleep(Duration::from_millis(5)));
            let mut sibling = Some(Box::pin(sibling));
            std::future::poll_fn(|cx| {
                if timer.as_mut().poll(cx).is_ready() {
                    return Poll::Ready(());
                }
                if let Some(mut polled) = sibling.take() {
                    std::thread::sleep(Duration::from_millis(50));
                    let _ = polled.as_mut().poll(cx);
                    std::mem::forget(polled);
                }
                Poll::Pending
            })
            .await;
        });
        let _ = done.send(());
    });
    let survived = finished.recv_timeout(Duration::from_secs(10)).is_ok();
    std::mem::forget(other);
    assert!(survived, "a dropped connection took a pending wakeup");
    runtime.block_on(async {
        until(Duration::from_secs(3), || serving.live().is_empty())
            .await
            .expect("the dropped connection closed");
    });
    drop(serving);
}

/// A model whose describe answers 8 MiB, telling the test once it has handed that answer
/// over, and whose predict answers at once.
struct Large {
    handed: Arc<tokio::sync::Notify>,
}

impl Handler for Large {
    async fn handle(&self, call: Call, answers: Answers) {
        match call.operation {
            Operation::Model(ModelRequest::Describe) => {
                let text = "x".repeat(8 << 20);
                answers.finish(Ok(Answer::Model(
                    Box::new(ModelReply::Described(text)),
                    None,
                )));
                self.handed.notify_one();
            }
            _ => answers.finish(Ok(Answer::Model(Box::new(ModelReply::Done), None))),
        }
    }

    fn concurrent(&self) -> bool {
        true
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn another_connections_call_is_answered_while_a_large_answer_is_sealed() {
    let handed = Arc::new(tokio::sync::Notify::new());
    let serving = listen(
        "127.0.0.1:0/eval/policy",
        ServerKind::Model,
        Large {
            handed: handed.clone(),
        },
        ListenOptions {
            security: Some(Security::Seal),
            ..options()
        },
    )
    .await
    .unwrap();
    let invite = serving.invite().unwrap();
    let large = connect(&invite, ServerKind::Model, dial()).await.unwrap();
    let small = connect(&invite, ServerKind::Model, dial()).await.unwrap();
    let mut big = large
        .request(Operation::Model(ModelRequest::Describe))
        .await
        .unwrap();
    handed.notified().await;
    let routed = serving.stats().replies;
    let answer = small
        .call(Operation::Model(ModelRequest::Predict(Vec::new())))
        .await
        .unwrap();
    assert_eq!(answer, Answer::Model(Box::new(ModelReply::Done), None));
    let stats = serving.stats();
    assert_eq!(stats.replies, routed + 1);
    assert_eq!(
        stats.sealed,
        stats.replies - 1,
        "the small answer was sealed and sent; the large one, handed over first, still seals"
    );
    let got = big.next().await;
    let Some(Ok(Answer::Model(reply, _))) = got else {
        panic!("no large answer: {:?}", got.map(|r| r.map(|_| ())));
    };
    assert!(matches!(*reply, ModelReply::Described(text) if text.len() == 8 << 20));
    assert_eq!(serving.stats().sealed, serving.stats().replies);
}
