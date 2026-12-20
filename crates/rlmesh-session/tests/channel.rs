//! The pair channel over real Zenoh on loopback: a server listening at its own address and
//! clients dialling it.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bytes::Bytes;
use rlmesh_session::address::{Address, LEASE_GRACE, host_at, session_id};
use rlmesh_session::channel::core::{Address as ChannelAddress, ChannelError, DEFAULT_LIMITS};
use rlmesh_session::channel::{
    Answers, Call, Connection, DialOptions, Error, Handler, ListenOptions, Serving, connect,
    handler_fn, listen,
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
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpSocket, TcpStream};
use tokio_util::sync::CancellationToken;
use zenoh::sample::Locality;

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
/// last one final; lane 99 waits to be cancelled; lane 7 waits for the test to let it answer.
#[derive(Default)]
struct Env {
    ran: AtomicUsize,
    started: tokio::sync::Notify,
    stopped: AtomicBool,
    release: tokio::sync::Notify,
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
                self.0.release.notified().await;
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
async fn an_idle_channel_sends_keep_alives_and_nothing_else() {
    let (serving, _) = env_server(options()).await;
    let invite = serving.invite().unwrap();
    let address = serving.address().unwrap().clone();
    let config = TransportConfig::shared(&[], &[&format!("tcp/{}", address.base)]).with_tuning(
        TransportTuning {
            client: true,
            link: address.link_auth(),
            ..TransportTuning::default()
        },
    );
    let link = || Transport::open(&config);
    let observer = link().await.unwrap();
    let published = Arc::new(AtomicUsize::new(0));
    let counted = published.clone();
    let _samples = observer
        .control()
        .declare_subscriber("**")
        .allowed_origin(Locality::Remote)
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
    until(IDLE * 2, || serving.stats().requests >= before.requests + 2)
        .await
        .expect("an idle client sends keep-alives");
    assert_eq!(serving.stats().handshakes, 1);
    assert!(
        client.is_open(),
        "acknowledged keep-alives hold the connection"
    );
    assert_eq!(published.load(Ordering::SeqCst), 0, "nothing published");
    assert_eq!(tokens.load(Ordering::SeqCst), 0, "no liveliness token");

    let other = link().await.unwrap();
    other
        .control()
        .put("rlmesh/v2/local/probe", "seen")
        .await
        .unwrap();
    until(Duration::from_secs(2), || {
        published.load(Ordering::SeqCst) == 1
    })
    .await
    .expect("the observer sees what another session publishes through the server");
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
    std::future::pending::<()>().await;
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
    child.kill().unwrap();
    child.wait().unwrap();
    until(Duration::from_secs(4), || serving.live().is_empty())
        .await
        .expect("a killed client's link closing frees the server");
    assert_eq!(
        serving.stats().links_lost,
        1,
        "freed by its link closing, not by the idle timeout"
    );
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
async fn a_call_longer_than_the_idle_timeout_is_answered_and_the_connection_stays_live() {
    let (serving, env) = env_server(options()).await;
    let client = connect(&serving.invite().unwrap(), ServerKind::Env, dial())
        .await
        .unwrap();
    let before = serving.stats().replies;
    let (answer, ()) = tokio::join!(client.call(render(7)), async {
        until(IDLE * 3, || serving.stats().replies >= before + 10)
            .await
            .expect("working notices and keep-alive acknowledgements");
        env.release.notify_one();
    });
    assert_eq!(frame(&answer.unwrap()).as_ref(), b"slow");
    assert_eq!(serving.live(), vec![client.generation()]);
}

/// A TCP proxy to a server that carries at most `rate` bytes a second each way on each
/// connection, can hold what the server sends, and can cut every connection it carries.
struct Throttle {
    address: SocketAddr,
    cut: Arc<Mutex<CancellationToken>>,
    held: tokio::sync::watch::Sender<bool>,
}

impl Throttle {
    async fn start(target: SocketAddr, rate: usize) -> Self {
        Self::start_with(target, rate, None, None).await
    }

    /// As [`Throttle::start`], each client's connection receiving into at most `inbound`
    /// bytes, whatever the kernel's defaults: what a client sends waits on its own socket.
    async fn narrow(target: SocketAddr, rate: usize, inbound: u32) -> Self {
        Self::start_with(target, rate, None, Some(inbound)).await
    }

    /// As [`Throttle::start`], each connection to the server receiving into at most
    /// `buffer` bytes, whatever the kernel's defaults: about what the server's link can
    /// hand on while the throttle holds.
    async fn buffered(target: SocketAddr, rate: usize, buffer: u32) -> Self {
        Self::start_with(target, rate, Some(buffer), None).await
    }

    async fn start_with(
        target: SocketAddr,
        rate: usize,
        buffer: Option<u32>,
        inbound: Option<u32>,
    ) -> Self {
        let socket = TcpSocket::new_v4().unwrap();
        if let Some(inbound) = inbound {
            socket.set_recv_buffer_size(inbound).unwrap();
        }
        socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let listener = socket.listen(64).unwrap();
        let address = listener.local_addr().unwrap();
        let cut = Arc::new(Mutex::new(CancellationToken::new()));
        let cuts = cut.clone();
        let (held, holding) = tokio::sync::watch::channel(false);
        tokio::spawn(async move {
            while let Ok((inbound, _)) = listener.accept().await {
                let outbound = match buffer {
                    Some(buffer) => {
                        let socket = TcpSocket::new_v4().unwrap();
                        socket.set_recv_buffer_size(buffer).unwrap();
                        socket.connect(target).await
                    }
                    None => TcpStream::connect(target).await,
                };
                let Ok(outbound) = outbound else {
                    continue;
                };
                let token = cuts.lock().unwrap().clone();
                let (from_client, to_client) = inbound.into_split();
                let (from_server, to_server) = outbound.into_split();
                tokio::spawn(pump(from_client, to_server, rate, token.clone(), None));
                tokio::spawn(pump(
                    from_server,
                    to_client,
                    rate,
                    token,
                    Some(holding.clone()),
                ));
            }
        });
        Self { address, cut, held }
    }

    /// Stops, or resumes, carrying what the server sends.
    fn hold(&self, held: bool) {
        self.held.send_replace(held);
    }

    /// Closes every connection it carries now; later ones go through.
    fn cut(&self) {
        let mut cut = self.cut.lock().unwrap();
        cut.cancel();
        *cut = CancellationToken::new();
    }

    fn invite(&self, serving: &Serving) -> String {
        let base = serving.address().unwrap().base.to_string();
        serving
            .invite()
            .unwrap()
            .replace(&base, &self.address.to_string())
    }
}

async fn pump(
    mut from: tokio::net::tcp::OwnedReadHalf,
    mut to: tokio::net::tcp::OwnedWriteHalf,
    rate: usize,
    cut: CancellationToken,
    mut held: Option<tokio::sync::watch::Receiver<bool>>,
) {
    const TICKS_PER_SECOND: usize = 100;
    let mut ticks = tokio::time::interval(Duration::from_secs(1) / TICKS_PER_SECOND as u32);
    ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut buf = vec![0_u8; (rate / TICKS_PER_SECOND).max(1)];
    loop {
        tokio::select! {
            () = cut.cancelled() => return,
            _ = ticks.tick() => {}
        }
        if let Some(held) = held.as_mut() {
            tokio::select! {
                () = cut.cancelled() => return,
                _ = held.wait_for(|held| !*held) => {}
            }
        }
        let read = tokio::select! {
            () = cut.cancelled() => return,
            read = from.read(&mut buf) => read,
        };
        let n = match read {
            Ok(0) | Err(_) => return,
            Ok(n) => n,
        };
        if to.write_all(&buf[..n]).await.is_err() {
            return;
        }
    }
}

/// An env whose step echoes, telling the test when the step arrives and answering once the
/// test lets it.
fn gated_echo(
    arrived: Arc<tokio::sync::Notify>,
    release: Arc<tokio::sync::Notify>,
) -> impl Handler {
    handler_fn(move |call: Call| {
        let (arrived, release) = (arrived.clone(), release.clone());
        async move {
            let Operation::Env(LockstepRequest {
                op: LockstepOp::Step(step),
                ..
            }) = call.operation
            else {
                return Err(CtlError::new(CtlStatus::Unsupported, "a step"));
            };
            arrived.notify_one();
            release.notified().await;
            Ok(echo(&step))
        }
    })
}

/// 32 MiB each way through a link of 8 MiB/s: the round trip takes longer than the idle timeout,
/// and keep-alives and their acknowledgements cross while the request uploads and while the
/// answer downloads. One worker runs client and server, so a send that held its worker for a
/// transfer would stop them.
#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn thirty_two_mebibytes_each_way_on_a_slow_link_and_keep_alives_cross_both_legs() {
    let (arrived, release) = (
        Arc::new(tokio::sync::Notify::new()),
        Arc::new(tokio::sync::Notify::new()),
    );
    let serving = listen(
        "127.0.0.1:0/eval/cartpole",
        ServerKind::Env,
        gated_echo(arrived.clone(), release.clone()),
        options(),
    )
    .await
    .unwrap();
    let proxy = Throttle::start(serving.address().unwrap().base, 8 << 20).await;
    let client = connect(&proxy.invite(&serving), ServerKind::Env, dial())
        .await
        .unwrap();
    let big = Bytes::from((0..32_u32 << 20).map(|i| i as u8).collect::<Vec<u8>>());
    let before = serving.stats().requests;
    let mut uploading = 0;
    let (answer, ()) = tokio::join!(client.call(step(1, big.clone())), async {
        arrived.notified().await;
        uploading = serving.stats().requests - before - 1;
        release.notify_one();
    });
    let downloading = serving.stats().requests - before - 1 - uploading;
    assert_eq!(obs(&answer.unwrap()).observations[0].payload, big);
    assert!(
        uploading >= 2,
        "{uploading} keep-alives reached the server while 32 MiB uploaded"
    );
    assert!(
        downloading >= 2,
        "{downloading} keep-alives reached the server while 32 MiB downloaded"
    );
    assert_eq!(serving.live(), vec![client.generation()]);
    assert!(client.is_open());
}

/// One 24 MiB request through a link of 2 MiB/s that takes almost nothing ahead of what it
/// carries: pushing it takes Zenoh well over its default 5 s for one blocking message, which a
/// pair's link allows.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_large_request_on_a_slow_link_keeps_the_link() {
    let serving = listen(
        "127.0.0.1:0/eval/cartpole",
        ServerKind::Env,
        handler_fn(|_call: Call| async { Ok(framed(Bytes::from_static(b"ok"))) }),
        options(),
    )
    .await
    .unwrap();
    let proxy = Throttle::narrow(serving.address().unwrap().base, 2 << 20, 16 << 10).await;
    let client = connect(&proxy.invite(&serving), ServerKind::Env, dial())
        .await
        .unwrap();
    let big = Bytes::from(vec![7_u8; 24 << 20]);
    let answer = client.call(step(1, big)).await.unwrap();
    assert_eq!(frame(&answer).as_ref(), b"ok");
    assert_eq!(serving.live(), vec![client.generation()]);
    assert!(client.is_open());
}

/// This process's TCP socket connected to `peer`.
#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
fn socket_to(peer: SocketAddr) -> Option<std::os::fd::RawFd> {
    std::fs::read_dir("/proc/self/fd")
        .ok()?
        .flatten()
        .filter_map(|entry| entry.file_name().to_str()?.parse().ok())
        .find(|fd| {
            // SAFETY: borrowed for one call; a descriptor closed meanwhile fails it.
            let fd = unsafe { std::os::fd::BorrowedFd::borrow_raw(*fd) };
            let socket = socket2::SockRef::from(&fd);
            socket.peer_addr().ok().and_then(|a| a.as_socket()) == Some(peer)
        })
}

/// The bytes waiting on socket `fd`: sent and unacknowledged, or not sent yet.
#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
fn waiting(fd: std::os::fd::RawFd) -> usize {
    let mut waiting: libc::c_int = 0;
    // SAFETY: TIOCOUTQ writes one int.
    unsafe { libc::ioctl(fd, libc::TIOCOUTQ, &raw mut waiting) };
    usize::try_from(waiting).unwrap_or(0)
}

/// A request through a link of 80 KiB/s, with up to 400 KiB of it waiting on the client's own
/// socket: a keep-alive sent a quarter of the idle timeout after the last reply waits behind
/// more than the link carries in the rest of it, so no message reaches either side within the
/// idle timeout. Both still hold the connection, each seeing its link move.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_request_waiting_on_its_socket_longer_than_the_idle_timeout_keeps_the_connection() {
    const RATE: usize = 80 << 10;
    let serving = listen(
        "127.0.0.1:0/eval/cartpole",
        ServerKind::Env,
        handler_fn(|_call: Call| async { Ok(framed(Bytes::from_static(b"ok"))) }),
        options(),
    )
    .await
    .unwrap();
    let proxy = Throttle::narrow(serving.address().unwrap().base, RATE, 16 << 10).await;
    let client = connect(&proxy.invite(&serving), ServerKind::Env, dial())
        .await
        .unwrap();
    let socket = narrow_send(proxy.address, 200 << 10);
    let behind = usize::try_from(IDLE.as_millis()).unwrap() * RATE * 3 / 4 / 1000;
    let (answer, queued) = tokio::join!(
        client.call(step(1, Bytes::from(vec![7_u8; 1 << 20]))),
        until(IDLE, || waiting(socket) > behind)
    );
    queued.expect("more than three quarters of the idle timeout's link waited on the socket");
    assert_eq!(frame(&answer.unwrap()).as_ref(), b"ok");
    assert_eq!(serving.live(), vec![client.generation()]);
    assert!(client.is_open());
}

/// A client whose own send buffer is `bytes`, whatever the kernel's defaults, on its socket to
/// `peer`.
#[cfg(target_os = "linux")]
fn narrow_send(peer: SocketAddr, bytes: usize) -> std::os::fd::RawFd {
    let socket = socket_to(peer).expect("the client's socket to the link");
    // SAFETY: borrowed for one call while the connection holds the socket.
    #[allow(unsafe_code)]
    let fd = unsafe { std::os::fd::BorrowedFd::borrow_raw(socket) };
    socket2::SockRef::from(&fd)
        .set_send_buffer_size(bytes)
        .unwrap();
    socket
}

/// As above, the throttle taking 64 KiB more, but the caller gives up on the request long
/// before it crosses: its bytes still hold back every keep-alive and the cancel for longer than
/// the idle timeout, and the client, waiting on no answer, still holds the connection while its
/// link moves. Once they cross the connection answers again.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_request_given_up_on_while_it_waits_on_its_socket_keeps_the_connection() {
    const RATE: usize = 80 << 10;
    let serving = listen(
        "127.0.0.1:0/eval/cartpole",
        ServerKind::Env,
        handler_fn(|_call: Call| async { Ok(framed(Bytes::from_static(b"ok"))) }),
        options(),
    )
    .await
    .unwrap();
    let proxy = Throttle::narrow(serving.address().unwrap().base, RATE, 64 << 10).await;
    let client = connect(&proxy.invite(&serving), ServerKind::Env, dial())
        .await
        .unwrap();
    let socket = narrow_send(proxy.address, 200 << 10);
    let behind = usize::try_from(IDLE.as_millis()).unwrap() * RATE * 3 / 4 / 1000;
    let (answer, queued) = tokio::join!(
        client.call_within(
            step(1, Bytes::from(vec![7_u8; 1 << 20])),
            Duration::from_millis(500)
        ),
        until(IDLE, || waiting(socket) > behind)
    );
    assert!(
        matches!(answer, Err(Error::Channel(ChannelError::TimedOut { .. }))),
        "{answer:?}"
    );
    queued.expect("more than three quarters of the idle timeout's link waited on the socket");
    let crossed = until(IDLE * 4, || waiting(socket) == 0).await;
    assert!(client.is_open(), "the client held the connection");
    crossed.expect("the request crosses");
    assert_eq!(serving.live(), vec![client.generation()]);
    let answer = client.call(step(2, Bytes::new())).await.unwrap();
    assert_eq!(frame(&answer).as_ref(), b"ok");
}

/// A client whose own tasks stop while its Zenoh keeps the link up: its link carries only
/// Zenoh's keep-alives, which do not count as the client heard from, and the server's idle
/// timeout ends the connection.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_client_that_stops_with_its_link_up_is_ended_by_the_idle_timeout() {
    let (serving, _) = env_server(options()).await;
    let invite = serving.invite().unwrap();
    let (joined, generation) = tokio::sync::oneshot::channel();
    let (release, released) = std::sync::mpsc::channel::<()>();
    let stopped = std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let client = runtime
            .block_on(connect(&invite, ServerKind::Env, dial()))
            .unwrap();
        // Holds the runtime's one worker: none of the client's tasks runs until released.
        let held = runtime.spawn(async move {
            let _ = released.recv();
        });
        joined.send(client.generation()).unwrap();
        runtime.block_on(held).unwrap();
        drop(client);
    });
    let generation = generation.await.unwrap();
    assert_eq!(serving.live(), vec![generation]);
    until(IDLE * 3, || serving.live().is_empty())
        .await
        .expect("the idle timeout ends the connection");
    assert_eq!(
        serving.stats().links_lost,
        0,
        "ended by the idle timeout, its link still up"
    );
    release.send(()).unwrap();
    stopped.join().unwrap();
}

/// A server whose own tasks stop while its Zenoh keeps reading: a call with no deadline waits
/// while other calls on the connection keep its link moving, and still fails silent once that
/// motion stops counting, a 1 MiB limit's hold plus the idle timeout after the last reply.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_call_to_a_server_that_stops_with_its_link_up_fails_though_other_calls_move_its_link() {
    const LIMIT: u32 = 1 << 20;
    let (invited, invite) = tokio::sync::oneshot::channel();
    let (hold, holding) = std::sync::mpsc::channel::<()>();
    let (held, server_held) = tokio::sync::oneshot::channel();
    let (release, released) = std::sync::mpsc::channel::<()>();
    let stopped = std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let options = ListenOptions {
            limits: Some(ChannelLimits {
                max_message_bytes: LIMIT,
                ..limits()
            }),
            ..ListenOptions::default()
        };
        let serving = runtime
            .block_on(listen(
                "127.0.0.1:0/eval/cartpole",
                ServerKind::Env,
                handler_fn(|_call: Call| async { Ok(framed(Bytes::from_static(b"ok"))) }),
                options,
            ))
            .unwrap();
        invited.send(serving.invite().unwrap()).unwrap();
        holding.recv().unwrap();
        // Holds the runtime's one worker: none of the server's tasks runs until released.
        let stuck = runtime.spawn(async move {
            held.send(()).unwrap();
            let _ = released.recv();
        });
        runtime.block_on(stuck).unwrap();
        runtime.block_on(serving.close());
    });
    let client = connect(&invite.await.unwrap(), ServerKind::Env, dial())
        .await
        .unwrap();
    hold.send(()).unwrap();
    server_held.await.unwrap();
    let moving = async {
        for n in 2_u64.. {
            if !client.is_open() {
                break;
            }
            let payload = Bytes::from(vec![7_u8; 64 << 10]);
            let _ = client
                .call_within(step(n, payload), Duration::from_millis(100))
                .await;
        }
    };
    let ended = tokio::time::timeout(IDLE * 6, async {
        tokio::join!(client.call(step(1, Bytes::new())), moving).0
    })
    .await;
    release.send(()).unwrap();
    stopped.join().unwrap();
    let waited = ended.expect("the hold ends the call while the link still moves");
    assert!(
        matches!(waited, Err(Error::Silent { idle, .. }) if idle == IDLE),
        "{waited:?}"
    );
    assert!(!client.is_open());
}

/// A request over the server's limit is dropped by Zenoh as its fragments arrive: the server's
/// queryable never sees it, and the next request on the link arrives as usual.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn zenoh_drops_a_request_over_the_limit_before_the_server_sees_it() {
    let serving = listen(
        "127.0.0.1:0/eval/cartpole",
        ServerKind::Env,
        handler_fn(|_call: Call| async { Ok(framed(Bytes::from_static(b"ok"))) }),
        ListenOptions {
            limits: Some(ChannelLimits {
                max_message_bytes: 1 << 20,
                ..limits()
            }),
            ..ListenOptions::default()
        },
    )
    .await
    .unwrap();
    let address = serving.address().unwrap();
    let transport = Transport::open(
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
    let session = transport.control();
    let before = serving.stats();
    let _large = session
        .get(serving.request_key())
        .payload(vec![0_u8; 3 << 20])
        .timeout(Duration::from_secs(1))
        .await
        .unwrap();
    let _small = session
        .get(serving.request_key())
        .payload(vec![0_u8; 8])
        .timeout(Duration::from_secs(1))
        .await
        .unwrap();
    assert!(
        until(IDLE, || serving.stats().requests > before.requests)
            .await
            .is_some()
    );
    let after = serving.stats();
    assert_eq!(after.oversized, before.oversized, "{after:?}");
    assert_eq!(after.requests, before.requests + 1, "{after:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_listening_server_states_its_features_and_a_client_lacking_one_it_requires_refuses_it() {
    let serving = listen(
        "127.0.0.1:0/eval/policy",
        ServerKind::Model,
        handler_fn(|_call: Call| async { Ok(framed(Bytes::from_static(b"ok"))) }),
        ListenOptions {
            supports: vec!["edition:3".into()],
            requires: vec!["chunks".into()],
            ..options()
        },
    )
    .await
    .unwrap();
    let invite = serving.invite().unwrap();
    let client = connect(
        &invite,
        ServerKind::Model,
        DialOptions {
            supports: vec!["chunks".into()],
            ..dial()
        },
    )
    .await
    .unwrap();
    assert_eq!(client.accept().supports, vec!["edition:3".to_string()]);
    assert_eq!(client.accept().requires, vec!["chunks".to_string()]);
    let lacking = connect(&invite, ServerKind::Model, dial())
        .await
        .unwrap_err();
    assert!(
        matches!(&lacking, Error::Channel(ChannelError::Incompatible(why)) if why.contains("chunks")),
        "{lacking:?}"
    );
}

/// Twelve clients dial a model holding two unconfirmed handshakes at once: a client whose
/// handshake is dropped for a newer one is told so and dials again, so every client joins
/// within its deadline instead of waiting it out.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn more_clients_dialling_at_once_than_pending_handshakes_all_join_by_dialling_again() {
    const CLIENTS: usize = 12;
    let serving = listen(
        "127.0.0.1:0/eval/policy",
        ServerKind::Model,
        handler_fn(|_call: Call| async { Ok(Answer::Model(Box::new(ModelReply::Done), None)) }),
        ListenOptions {
            pending_handshakes: Some(2),
            ..options()
        },
    )
    .await
    .unwrap();
    let invite = serving.invite().unwrap();
    let mut dials = tokio::task::JoinSet::new();
    for _ in 0..CLIENTS {
        let invite = invite.clone();
        dials.spawn(async move { connect(&invite, ServerKind::Model, dial()).await });
    }
    let mut clients = Vec::new();
    while let Some(dialled) = dials.join_next().await {
        clients.push(dialled.unwrap().unwrap());
    }
    let counters = serving.counters();
    assert!(counters.candidates_evicted > 0, "{counters:?}");
    assert!(counters.retry_hints > 0, "{counters:?}");
    assert_eq!(serving.live().len(), CLIENTS);
    for client in &clients {
        client
            .call(Operation::Model(ModelRequest::Describe))
            .await
            .unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_client_that_reconnects_under_its_zenoh_id_keeps_its_new_connection() {
    let (serving, _) = env_server(options()).await;
    let address = serving.address().unwrap().clone();
    let proxy = Throttle::start(address.base, 1 << 30).await;
    let transport = Transport::open(
        &TransportConfig::shared(&[], &[&format!("tcp/{}", proxy.address)]).with_tuning(
            TransportTuning {
                client: true,
                link: address.link_auth(),
                ..TransportTuning::default()
            },
        ),
    )
    .await
    .unwrap();
    let credential = address.credential().unwrap();
    let open = || {
        Connection::open(
            transport.clone(),
            false,
            ChannelAddress {
                tenant: address.tenant.clone(),
                session: session_id("eval"),
                server: "cartpole".parse().unwrap(),
                kind: ServerKind::Env,
            },
            &credential,
            "cartpole",
            tokio::time::Instant::now() + Duration::from_secs(20),
            DialOptions {
                name: Some("runner".parse().unwrap()),
                ..dial()
            },
        )
    };
    let first = open().await.unwrap();
    first.call(step(1, Bytes::new())).await.unwrap();
    proxy.cut();
    until(Duration::from_secs(4), || serving.stats().links_lost == 1)
        .await
        .expect("the server saw the link close");
    let second = open().await.unwrap();
    second.call(step(2, Bytes::new())).await.unwrap();
    assert_eq!(serving.live(), vec![second.generation()]);
    assert_eq!(serving.stats().links_lost, 1);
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

/// A model whose describe answers 8 MiB and whose predict answers at once, side by side.
fn large_and_small() -> impl Handler {
    handler_fn(|call: Call| async move {
        let reply = match call.operation {
            Operation::Model(ModelRequest::Describe) => ModelReply::Described("x".repeat(8 << 20)),
            _ => ModelReply::Done,
        };
        Ok(Answer::Model(Box::new(reply), None))
    })
    .side_by_side(true)
}

/// More calls in flight on one connection than the 64-wide replay window, the first answer
/// large and sealed (and opened) on a blocking thread while the small ones are answered: every
/// answer is admitted, none is refused as old.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn more_calls_in_flight_than_the_replay_window_all_arrive_around_a_large_answer() {
    let serving = listen(
        "127.0.0.1:0/eval/policy",
        ServerKind::Model,
        large_and_small(),
        ListenOptions {
            security: Some(Security::Seal),
            ..options()
        },
    )
    .await
    .unwrap();
    let client = connect(&serving.invite().unwrap(), ServerKind::Model, dial())
        .await
        .unwrap();
    let mut large = client
        .request(Operation::Model(ModelRequest::Describe))
        .await
        .unwrap();
    let mut small = Vec::new();
    for _ in 0..200 {
        small.push(
            client
                .request(Operation::Model(ModelRequest::Predict(Vec::new())))
                .await
                .unwrap(),
        );
    }
    for replies in &mut small {
        let answer = replies.next().await.unwrap().unwrap();
        assert_eq!(answer, Answer::Model(Box::new(ModelReply::Done), None));
    }
    let Some(Ok(Answer::Model(reply, _))) = large.next().await else {
        panic!("no large answer");
    };
    assert!(matches!(*reply, ModelReply::Described(text) if text.len() == 8 << 20));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_client_requiring_a_feature_the_server_lacks_is_refused_by_name_and_unknown_ones_are_ignored()
 {
    use rlmesh_session::wire::version::{
        PAIR_ENV_DESCRIBE, pair_client_features, pair_server_features,
    };
    let mut supports = pair_server_features(ServerKind::Env);
    supports.push("later.server-feature".into());
    let (serving, _) = env_server(ListenOptions {
        supports,
        ..options()
    })
    .await;
    let invite = serving.invite().unwrap();
    let mut client_supports = pair_client_features();
    client_supports.push("later.client-feature".into());
    let client = connect(
        &invite,
        ServerKind::Env,
        DialOptions {
            supports: client_supports.clone(),
            requires: vec![PAIR_ENV_DESCRIBE.into()],
            ..dial()
        },
    )
    .await
    .unwrap();
    assert!(
        client
            .accept()
            .supports
            .contains(&PAIR_ENV_DESCRIBE.to_string())
    );
    client.call(step(1, Bytes::new())).await.unwrap();
    client.close().await;

    let refused = connect(
        &invite,
        ServerKind::Env,
        DialOptions {
            supports: client_supports,
            requires: vec![PAIR_ENV_DESCRIBE.into(), "stream.exchange".into()],
            ..dial()
        },
    )
    .await
    .unwrap_err();
    assert!(
        matches!(&refused, Error::Channel(ChannelError::Incompatible(why)) if why.contains("stream.exchange")),
        "{refused:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_client_refuses_a_server_offering_less_than_its_minimum_naming_both_levels() {
    let (serving, _) = env_server(ListenOptions {
        security: Some(Security::Mac),
        ..options()
    })
    .await;
    let invite = serving.invite().unwrap();
    let refused = connect(
        &invite,
        ServerKind::Env,
        DialOptions {
            min_security: Security::Seal,
            ..dial()
        },
    )
    .await
    .unwrap_err();
    assert!(
        matches!(&refused, Error::Channel(ChannelError::Incompatible(why))
            if why.contains("integrity") && why.contains("encrypted")),
        "{refused:?}"
    );
    assert!(serving.live().is_empty());
}

struct AnswersThenSignals(Arc<tokio::sync::Notify>);

impl Handler for AnswersThenSignals {
    async fn handle(&self, _call: Call, answers: Answers) {
        answers.finish(Ok(framed(Bytes::from(vec![7_u8; 4 << 20]))));
        self.0.notify_one();
    }
}

/// A server that stops right after its handler hands over a large final answer still delivers
/// it when it flushes first.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_server_that_flushes_before_it_stops_delivers_its_last_answer() {
    let answered = Arc::new(tokio::sync::Notify::new());
    let serving = listen(
        "127.0.0.1:0/eval/cartpole",
        ServerKind::Env,
        AnswersThenSignals(answered.clone()),
        ListenOptions {
            security: Some(Security::Seal),
            ..options()
        },
    )
    .await
    .unwrap();
    let client = connect(&serving.invite().unwrap(), ServerKind::Env, dial())
        .await
        .unwrap();
    let call = tokio::spawn(async move { client.call(render(1)).await });
    answered.notified().await;
    let flushed = serving
        .flush(tokio::time::Instant::now() + Duration::from_secs(20))
        .await;
    let stats = serving.stats();
    serving.close().await;
    assert!(flushed, "{stats:?}");
    assert_eq!(stats.delivered, stats.replies, "{stats:?}");
    let answer = call.await.unwrap().unwrap();
    assert_eq!(frame(&answer).len(), 4 << 20);
}

/// A flush waits until the client's link has taken the last answer: a close resets a link its
/// client sent to after the server stopped reading, and the reset discards what the link had
/// not sent.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_flush_waits_until_the_clients_link_takes_the_last_answer() {
    let answered = Arc::new(tokio::sync::Notify::new());
    let serving = listen(
        "127.0.0.1:0/eval/cartpole",
        ServerKind::Env,
        AnswersThenSignals(answered.clone()),
        ListenOptions {
            security: Some(Security::Seal),
            ..options()
        },
    )
    .await
    .unwrap();
    let proxy = Throttle::buffered(serving.address().unwrap().base, 8 << 20, 64 << 10).await;
    let client = connect(&proxy.invite(&serving), ServerKind::Env, dial())
        .await
        .unwrap();
    proxy.hold(true);
    let call = tokio::spawn(async move { client.call(render(1)).await });
    answered.notified().await;
    let held = serving
        .flush(tokio::time::Instant::now() + Duration::from_millis(300))
        .await;
    assert!(
        !held,
        "flushed while the link held most of a 4 MiB answer: {:?}",
        serving.stats()
    );

    proxy.hold(false);
    let flushed = serving
        .flush(tokio::time::Instant::now() + Duration::from_secs(20))
        .await;
    assert!(flushed, "{:?}", serving.stats());
    serving.close().await;
    let answer = call.await.unwrap().unwrap();
    assert_eq!(frame(&answer).len(), 4 << 20);
}

#[test]
fn a_servers_failure_can_be_awaited_from_a_spawned_task() {
    fn spawnable<F: std::future::Future + Send + 'static>(_: &F) {}
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        let (serving, _) = env_server(options()).await;
        let failed = serving.failed();
        spawnable(&failed);
        let waiting = tokio::spawn(failed);
        tokio::task::yield_now().await;
        assert!(!waiting.is_finished());
        waiting.abort();
        serving.close().await;
    });
}
