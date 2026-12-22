//! The pair channel over real Zenoh on loopback: a server listening at its own address and
//! clients dialling it.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bytes::Bytes;
use rlmesh_session::address::{Address, LEASE_GRACE, host_at, session_id};
use rlmesh_session::channel::core::{
    Address as ChannelAddress, ChannelError, DEFAULT_LIMITS, PART_BYTES, Policy,
};
use rlmesh_session::channel::{
    Answers, Call, Connection, DialOptions, Error, Handler, ListenOptions, Serving, connect,
    handler_fn, listen,
};
use rlmesh_session::crypto::{Security, StaticKeypair};
use rlmesh_session::error::SessionError;
use rlmesh_session::host::OsRng;
use rlmesh_session::transport::{Transport, TransportConfig, TransportTuning};
use rlmesh_session::wire::version::PAIR_PARTS;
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
/// connection, each client's connection receiving into at most `inbound` bytes whatever the
/// kernel's defaults: what a client sends waits on its own socket.
struct Throttle {
    address: SocketAddr,
}

impl Throttle {
    async fn narrow(target: SocketAddr, rate: usize, inbound: u32) -> Self {
        let socket = TcpSocket::new_v4().unwrap();
        socket.set_recv_buffer_size(inbound).unwrap();
        socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let listener = socket.listen(64).unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            while let Ok((inbound, _)) = listener.accept().await {
                let Ok(outbound) = TcpStream::connect(target).await else {
                    continue;
                };
                let (from_client, to_client) = inbound.into_split();
                let (from_server, to_server) = outbound.into_split();
                tokio::spawn(pump(from_client, to_server, rate));
                tokio::spawn(pump(from_server, to_client, rate));
            }
        });
        Self { address }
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
) {
    const TICKS_PER_SECOND: usize = 100;
    let mut ticks = tokio::time::interval(Duration::from_secs(1) / TICKS_PER_SECOND as u32);
    ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut buf = vec![0_u8; (rate / TICKS_PER_SECOND).max(1)];
    loop {
        ticks.tick().await;
        let n = match from.read(&mut buf).await {
            Ok(0) | Err(_) => return,
            Ok(n) => n,
        };
        if to.write_all(&buf[..n]).await.is_err() {
            return;
        }
    }
}

/// One way through a [`Gate`]: what the client sends, or what the server sends back.
#[derive(Clone, Copy)]
enum Way {
    Up = 0,
    Down = 1,
}

/// What one way of a [`Gate`] does with the bytes written into it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Flow {
    /// Takes nothing more: what the sender writes waits on its own socket.
    Stopped,
    /// Takes `take` bytes more and hands on nothing; the rest waits on the sender's socket.
    Holding { take: usize },
    /// Takes everything at once and hands on `chunk` bytes every `every`.
    Paced { chunk: usize, every: Duration },
    /// Takes and hands on everything at once.
    Open,
}

/// The receive buffer of each socket a [`Gate`] reads, whatever the kernel's defaults: what a
/// sender writes into a stopped way waits on its own socket.
const GATE_BUFFER: u32 = 16 << 10;

/// A TCP proxy to a server that moves each way's bytes only as the test sets: none, a chunk
/// at a time, or all. What it took and has not handed on waits in its own queue.
struct Gate {
    address: SocketAddr,
    flows: [tokio::sync::watch::Sender<Flow>; 2],
    moved: [Arc<AtomicUsize>; 2],
    taken: [Arc<AtomicUsize>; 2],
    cut: Arc<Mutex<CancellationToken>>,
}

/// The bytes one way of one connection took and has not handed on.
#[derive(Default)]
struct Held {
    bytes: Mutex<std::collections::VecDeque<u8>>,
    arrived: tokio::sync::Notify,
    ended: AtomicBool,
}

impl Gate {
    async fn start(target: SocketAddr) -> Self {
        let socket = TcpSocket::new_v4().unwrap();
        socket.set_recv_buffer_size(GATE_BUFFER).unwrap();
        socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let listener = socket.listen(64).unwrap();
        let address = listener.local_addr().unwrap();
        let flows = [Flow::Open, Flow::Open].map(|flow| tokio::sync::watch::channel(flow).0);
        let moved: [Arc<AtomicUsize>; 2] = [Arc::default(), Arc::default()];
        let taken: [Arc<AtomicUsize>; 2] = [Arc::default(), Arc::default()];
        let cut = Arc::new(Mutex::new(CancellationToken::new()));
        let (watches, counts, takes, cuts) = (
            flows.each_ref().map(tokio::sync::watch::Sender::subscribe),
            moved.clone(),
            taken.clone(),
            cut.clone(),
        );
        tokio::spawn(async move {
            while let Ok((inbound, _)) = listener.accept().await {
                let socket = TcpSocket::new_v4().unwrap();
                socket.set_recv_buffer_size(GATE_BUFFER).unwrap();
                let Ok(outbound) = socket.connect(target).await else {
                    continue;
                };
                let token = cuts.lock().unwrap().clone();
                let (from_client, to_client) = inbound.into_split();
                let (from_server, to_server) = outbound.into_split();
                for (from, to, way) in [
                    (from_client, to_server, Way::Up),
                    (from_server, to_client, Way::Down),
                ] {
                    let held = Arc::new(Held::default());
                    let (flow, count) = (&watches[way as usize], &counts[way as usize]);
                    tokio::spawn(take(
                        from,
                        held.clone(),
                        flow.clone(),
                        takes[way as usize].clone(),
                        token.clone(),
                    ));
                    tokio::spawn(hand_on(
                        to,
                        held,
                        flow.clone(),
                        count.clone(),
                        token.clone(),
                    ));
                }
            }
        });
        Self {
            address,
            flows,
            moved,
            taken,
            cut,
        }
    }

    fn set(&self, way: Way, flow: Flow) {
        self.flows[way as usize].send_replace(flow);
    }

    /// The bytes it has handed on `way`.
    fn moved(&self, way: Way) -> usize {
        self.moved[way as usize].load(Ordering::SeqCst)
    }

    /// The bytes it has taken from `way`'s sender.
    fn taken(&self, way: Way) -> usize {
        self.taken[way as usize].load(Ordering::SeqCst)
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

/// Reads one way into `held` as far as its flow lets it take.
async fn take(
    mut from: tokio::net::tcp::OwnedReadHalf,
    held: Arc<Held>,
    mut flow: tokio::sync::watch::Receiver<Flow>,
    taken: Arc<AtomicUsize>,
    cut: CancellationToken,
) {
    let mut buf = vec![0_u8; 64 << 10];
    let mut holding_from = None;
    loop {
        let current = *flow.borrow_and_update();
        let room = match current {
            Flow::Stopped => 0,
            Flow::Holding { take } => {
                let from = *holding_from.get_or_insert(taken.load(Ordering::SeqCst));
                (from + take).saturating_sub(taken.load(Ordering::SeqCst))
            }
            Flow::Paced { .. } | Flow::Open => buf.len(),
        };
        if !matches!(current, Flow::Holding { .. }) {
            holding_from = None;
        }
        let room = room.min(buf.len());
        let read = tokio::select! {
            () = cut.cancelled() => return,
            changed = flow.changed() => match changed {
                Ok(()) => continue,
                Err(_) => return,
            },
            read = from.read(&mut buf[..room]), if room > 0 => read,
        };
        let Ok(n @ 1..) = read else {
            held.ended.store(true, Ordering::SeqCst);
            held.arrived.notify_one();
            return;
        };
        held.bytes.lock().unwrap().extend(&buf[..n]);
        taken.fetch_add(n, Ordering::SeqCst);
        held.arrived.notify_one();
    }
}

/// Hands on what `held` took as its flow allows, and closes the way once its sender did; what
/// the far side no longer takes is dropped, so the sender's socket still drains.
async fn hand_on(
    mut to: tokio::net::tcp::OwnedWriteHalf,
    held: Arc<Held>,
    mut flow: tokio::sync::watch::Receiver<Flow>,
    moved: Arc<AtomicUsize>,
    cut: CancellationToken,
) {
    let mut ticks: Option<tokio::time::Interval> = None;
    let mut open = true;
    loop {
        let current = *flow.borrow_and_update();
        let chunk = match current {
            Flow::Stopped | Flow::Holding { .. } => {
                ticks = None;
                0
            }
            Flow::Open => {
                ticks = None;
                usize::MAX
            }
            Flow::Paced { chunk, every } => {
                let ticks = ticks.get_or_insert_with(|| {
                    let mut ticks = tokio::time::interval(every);
                    ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                    ticks
                });
                tokio::select! {
                    () = cut.cancelled() => return,
                    changed = flow.changed() => match changed {
                        Ok(()) => continue,
                        Err(_) => return,
                    },
                    _ = ticks.tick() => chunk,
                }
            }
        };
        let bytes: Vec<u8> = {
            let mut queue = held.bytes.lock().unwrap();
            let n = chunk.min(queue.len());
            queue.drain(..n).collect()
        };
        if bytes.is_empty() {
            if chunk > 0 && held.ended.load(Ordering::SeqCst) {
                let _ = to.shutdown().await;
                return;
            }
            if ticks.is_none() {
                tokio::select! {
                    () = cut.cancelled() => return,
                    changed = flow.changed() => if changed.is_err() {
                        return;
                    },
                    () = held.arrived.notified() => {}
                }
            }
            continue;
        }
        if open {
            tokio::select! {
                () = cut.cancelled() => return,
                written = to.write_all(&bytes) => open = written.is_ok(),
            }
        }
        moved.fetch_add(bytes.len(), Ordering::SeqCst);
    }
}

/// A client's own connection through `gate`, on a transport that keeps its link through up to
/// 30 s of the gate stopping its way to the server, and lets one message take a minute to push.
async fn dial_through(gate: &Gate, serving: &Serving) -> Connection {
    let address = serving.address().unwrap().clone();
    let transport = Transport::open(
        &TransportConfig::shared(&[], &[&format!("tcp/{}", gate.address)]).with_tuning(
            TransportTuning {
                client: true,
                link: address.link_auth(),
                lease: Duration::from_secs(30),
                block_wait: Some(Duration::from_secs(60)),
                ..TransportTuning::default()
            },
        ),
    )
    .await
    .unwrap();
    Connection::open(
        transport,
        true,
        ChannelAddress {
            tenant: address.tenant.clone(),
            session: session_id("eval"),
            server: "cartpole".parse().unwrap(),
            kind: ServerKind::Env,
        },
        &address.credential().unwrap(),
        "cartpole",
        tokio::time::Instant::now() + Duration::from_secs(20),
        dial(),
    )
    .await
    .unwrap()
}

/// A cancel overtakes the rest of a large request queued behind a link that took nothing: it
/// reaches the server while most of the request still waits behind it, so the request never
/// runs. One worker runs client and server, so a push waiting on the link holds no worker.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn a_cancel_overtakes_the_rest_of_a_large_request_queued_behind_a_stopped_link() {
    let (serving, env) = env_server(options()).await;
    let gate = Gate::start(serving.address().unwrap().base).await;
    let client = dial_through(&gate, &serving).await;
    let mut first = client.request(step(0, Bytes::new())).await.unwrap();
    let large_id = first.request_id() + 1;
    while let Some(answer) = first.next().await {
        answer.unwrap();
    }
    narrow_send(gate.address, 64 << 10);
    const LARGE: usize = 4 << 20;
    const FIRST: usize = 64 << 10;
    let (before, taken) = (serving.stats().requests, gate.taken(Way::Up));
    gate.set(Way::Up, Flow::Holding { take: FIRST });
    let big = Bytes::from(vec![7_u8; LARGE]);
    let (large, (queued, crossed)) = tokio::join!(client.request(step(1, big)), async {
        until(Duration::from_secs(30), || {
            gate.taken(Way::Up) >= taken + FIRST
        })
        .await
        .expect("the request's push began");
        client.cancel(large_id).await.unwrap();
        let queued = client
            .call_within(step(2, Bytes::new()), Duration::from_millis(400))
            .await;
        gate.set(Way::Up, paced());
        until(Duration::from_secs(60), || {
            serving.stats().requests > before
        })
        .await
        .expect("the cancel or the request arrived");
        let crossed = gate.moved(Way::Up);
        gate.set(Way::Up, Flow::Open);
        (queued, crossed)
    });
    assert!(
        crossed < LARGE / 2,
        "the cancel arrived once {crossed} bytes of the request had crossed"
    );
    assert!(
        matches!(
            queued,
            Err(Error::Channel(ChannelError::TimedOut { request_id: 0, .. }))
        ),
        "the second call waits behind the first one's push: {queued:?}"
    );
    let mut large = large.unwrap();
    assert_eq!(large.request_id(), large_id);
    let cancelled = large.next().await;
    assert!(
        matches!(cancelled, Some(Err(Error::Cancelled(id))) if id == large_id),
        "{cancelled:?}"
    );
    let answer = client.call(step(3, Bytes::new())).await.unwrap();
    assert_eq!(obs(&answer).step, 3);
    assert_eq!(
        env.ran.load(Ordering::SeqCst),
        2,
        "the cancel reached the server before the request it names"
    );
}

/// A client whose link stops taking its bytes once a large request fills it, while the cancels
/// of several timed-out calls fill its queue of control messages: no send holds the task that
/// keeps its deadlines and silence, and the connection falls silent by the idle timeout.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_client_whose_control_messages_back_up_on_a_stopped_link_still_falls_silent() {
    let (serving, _) = env_server(options()).await;
    let gate = Gate::start(serving.address().unwrap().base).await;
    let client = dial_through(&gate, &serving).await;
    narrow_send(gate.address, 64 << 10);
    gate.set(Way::Up, Flow::Stopped);
    let mut large = client
        .request(step(1, Bytes::from(vec![7_u8; 512 << 10])))
        .await
        .unwrap();
    let within = |n| client.call_within(step(n, Bytes::new()), Duration::from_millis(50));
    let timed_out = tokio::join!(
        within(2),
        within(3),
        within(4),
        within(5),
        within(6),
        within(7)
    );
    for answer in [
        timed_out.0,
        timed_out.1,
        timed_out.2,
        timed_out.3,
        timed_out.4,
        timed_out.5,
    ] {
        assert!(
            matches!(answer, Err(Error::Channel(ChannelError::TimedOut { .. }))),
            "{answer:?}"
        );
    }
    let silent = until(IDLE * 4, || !client.is_open()).await;
    gate.set(Way::Up, Flow::Open);
    silent.expect("the client fell silent");
    let ended = large.next().await;
    assert!(
        matches!(ended, Some(Err(Error::Silent { .. }))),
        "{ended:?}"
    );
}

/// What a paced way of a [`Gate`] hands on: 64 KiB every 100 ms, ten times what Zenoh's lease
/// needs to see a whole batch each second, and far more than a link must carry to count as
/// moving.
fn paced() -> Flow {
    Flow::Paced {
        chunk: 64 << 10,
        every: Duration::from_millis(100),
    }
}

/// An env whose step 1 answers a frame of `size` bytes, counting up, and any other one byte.
fn answers_large_first(size: usize) -> impl Handler {
    handler_fn(move |call: Call| async move {
        let Operation::Env(LockstepRequest {
            op: LockstepOp::Step(step),
            ..
        }) = call.operation
        else {
            return Err(CtlError::new(CtlStatus::Unsupported, "a step"));
        };
        let size = if step.step == 1 { size } else { 1 };
        let bytes: Vec<u8> = (0..size).map(|i| (i % 251) as u8).collect();
        Ok(framed(Bytes::from(bytes)))
    })
}

/// The replies handed over and not yet given to Zenoh.
fn unsent(serving: &Serving) -> u64 {
    let stats = serving.stats();
    stats.replies - stats.delivered
}

/// An env whose step answers a frame of `size` bytes.
fn answers_with(size: usize) -> impl Handler {
    handler_fn(move |_call: Call| async move { Ok(framed(Bytes::from(vec![7_u8; size]))) })
}

/// An answer of almost one part down a link that hands it on a chunk at a time, for longer than
/// the idle timeout, to a caller that gave up on it: the acknowledgements of the client's keep-alives
/// wait behind it, so no reply reaches the client, which holds the connection while what it
/// receives moves. Its keep-alives reach the server all along. One worker runs client and
/// server, so the server's large send holds no worker.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn a_large_answer_given_up_on_holds_the_connection_while_it_crosses() {
    const ANSWER: usize = PART_BYTES - 1024;
    let serving = listen(
        "127.0.0.1:0/eval/cartpole",
        ServerKind::Env,
        answers_with(ANSWER),
        options(),
    )
    .await
    .unwrap();
    let gate = Gate::start(serving.address().unwrap().base).await;
    let client = connect(&gate.invite(&serving), ServerKind::Env, dial())
        .await
        .unwrap();
    let slowly = Flow::Paced {
        chunk: 16 << 10,
        every: Duration::from_millis(100),
    };
    gate.set(Way::Down, slowly);
    let before = serving.stats().requests;
    let given_up = client
        .call_within(step(1, Bytes::new()), Duration::from_millis(500))
        .await;
    assert!(
        matches!(given_up, Err(Error::Channel(ChannelError::TimedOut { .. }))),
        "{given_up:?}"
    );
    until(Duration::from_secs(60), || gate.moved(Way::Down) >= ANSWER)
        .await
        .expect("the answer crossed");
    let arrived = serving.stats().requests - before;
    assert!(client.is_open(), "the client held the connection");
    gate.set(Way::Down, Flow::Open);
    let answer = client.call(step(2, Bytes::new())).await.unwrap();
    assert_eq!(frame(&answer).len(), ANSWER);
    assert_eq!(serving.live(), vec![client.generation()]);
    assert!(
        arrived >= 4,
        "the step, its cancel and keep-alives reached the server while the answer crossed: \
         {arrived}"
    );
}

/// Two clients of one server, the first behind a link that takes nothing: while a part of its
/// answer waits there, the second one's calls are answered. Once its link moves, it gets its
/// answer on the same connection.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_client_is_answered_while_a_part_of_another_clients_answer_waits() {
    const ANSWER: usize = 40 << 20;
    let serving = listen(
        "127.0.0.1:0/eval/cartpole",
        ServerKind::Env,
        answers_large_first(ANSWER),
        ListenOptions {
            policy: Some(Policy::Shared { max: 2 }),
            ..options()
        },
    )
    .await
    .unwrap();
    let gate = Gate::start(serving.address().unwrap().base).await;
    let behind = connect(&gate.invite(&serving), ServerKind::Env, dial())
        .await
        .unwrap();
    let other = connect(&serving.invite().unwrap(), ServerKind::Env, dial())
        .await
        .unwrap();
    gate.set(Way::Down, Flow::Stopped);
    let large = behind.call(step(1, Bytes::new()));
    let (large, ()) = tokio::join!(large, async {
        until(Duration::from_secs(30), || unsent(&serving) > 1)
            .await
            .expect("the parts were handed over");
        for n in 2..5 {
            let answer = other.call(step(n, Bytes::new())).await.unwrap();
            assert_eq!(frame(&answer).len(), 1);
        }
        assert!(unsent(&serving) > 1, "the parts still waited");
        gate.set(Way::Down, Flow::Open);
    });
    let large = large.unwrap();
    let expected: Vec<u8> = (0..ANSWER).map(|i| (i % 251) as u8).collect();
    assert!(*frame(&large) == expected, "the whole answer, in order");
    assert_eq!(
        serving.live(),
        vec![behind.generation(), other.generation()]
    );
}

/// A caller that gives up on an answer in parts, most of which its link has not taken yet: the
/// server sends no more of them, and the next call is answered on the same connection.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_parts_of_an_answer_given_up_on_are_not_sent() {
    const ANSWER: usize = 40 << 20;
    let serving = listen(
        "127.0.0.1:0/eval/cartpole",
        ServerKind::Env,
        answers_large_first(ANSWER),
        options(),
    )
    .await
    .unwrap();
    let gate = Gate::start(serving.address().unwrap().base).await;
    let client = connect(&gate.invite(&serving), ServerKind::Env, dial())
        .await
        .unwrap();
    gate.set(Way::Down, Flow::Stopped);
    let large = client.request(step(1, Bytes::new())).await.unwrap();
    until(Duration::from_secs(30), || unsent(&serving) > 1)
        .await
        .expect("the parts were handed over");
    let before = serving.stats().requests;
    drop(large);
    until(Duration::from_secs(30), || {
        serving.stats().requests > before
    })
    .await
    .expect("the cancel arrived");
    gate.set(Way::Down, Flow::Open);
    let answer = client.call(step(2, Bytes::new())).await.unwrap();
    assert_eq!(frame(&answer).len(), 1);
    let crossed = gate.moved(Way::Down);
    assert!(crossed < ANSWER / 2, "{crossed} bytes crossed");
}

/// A client whose own tasks stop once it has sent a 5 MiB request, which a link takes at once
/// and hands on a chunk at a time for longer than the idle timeout: nothing from the client
/// completes at the server, which holds the connection while what its client sends moves, and
/// runs the request when it arrives.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_server_holds_a_connection_while_a_large_request_crosses() {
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
    let gate = Gate::start(serving.address().unwrap().base).await;
    gate.set(Way::Up, paced());
    let invite = gate.invite(&serving);
    let (sent, generation) = tokio::sync::oneshot::channel();
    let (resume, resumed) = std::sync::mpsc::channel::<()>();
    let stopped = std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let client = runtime
            .block_on(connect(&invite, ServerKind::Env, dial()))
            .unwrap();
        let big = Bytes::from(vec![7_u8; 5 << 20]);
        let replies = runtime.block_on(client.request(step(1, big))).unwrap();
        // Holds the runtime's one worker: none of the client's tasks runs until resumed.
        let held = runtime.spawn(async move {
            let _ = resumed.recv();
        });
        sent.send(client.generation()).unwrap();
        runtime.block_on(held).unwrap();
        drop((replies, client));
    });
    let generation = generation.await.unwrap();
    let ran = tokio::time::timeout(Duration::from_secs(60), arrived.notified()).await;
    let held = (serving.live(), serving.stats().links_lost);
    release.notify_one();
    resume.send(()).unwrap();
    stopped.join().unwrap();
    ran.expect("the request ran");
    assert_eq!(held, (vec![generation], 0));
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

/// One 24 MiB request through a link of 2 MiB/s, with every buffer on its way set: pushing it
/// takes Zenoh well over its default 5 s for one blocking message, which a pair's link allows.
/// The one test here on a link whose rate the kernel shapes; it asserts only that the answer
/// arrives and the connection lives.
#[cfg(target_os = "linux")]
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
    narrow_send(proxy.address, 200 << 10);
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
    assert_eq!(
        client.accept().requires,
        vec![PAIR_PARTS.to_string(), "chunks".to_string()],
        "its own besides what every pair server requires"
    );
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
    let gate = Gate::start(address.base).await;
    let transport = Transport::open(
        &TransportConfig::shared(&[], &[&format!("tcp/{}", gate.address)]).with_tuning(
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
    gate.cut();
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
            assert!(
                why.starts_with(&format!("{} is taken: ", address.base)),
                "{why}"
            );
            assert!(why.contains("is served here"), "{why}");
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

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn what_is_dropped_outside_a_runtime_still_tells_the_server() {
    let (serving, env) = env_server(options()).await;
    let base = serving.address().unwrap().base;
    let riding = DialOptions {
        ride: true,
        ..dial()
    };
    let client = connect(&format!("{base}/eval/cartpole"), ServerKind::Env, riding)
        .await
        .unwrap();
    let waiting = client.request(render(99)).await.unwrap();
    env.started.notified().await;
    std::thread::spawn(move || drop(waiting)).join().unwrap();
    until(Duration::from_secs(2), || {
        env.stopped.load(Ordering::SeqCst)
    })
    .await
    .expect("the handler saw the cancel");
    std::thread::spawn(move || drop(client)).join().unwrap();
    until(Duration::from_secs(2), || serving.live().is_empty())
        .await
        .expect("the server is free");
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
    let gate = Gate::start(serving.address().unwrap().base).await;
    let client = connect(&gate.invite(&serving), ServerKind::Env, dial())
        .await
        .unwrap();
    gate.set(Way::Down, Flow::Stopped);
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

    gate.set(Way::Down, Flow::Open);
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

#[tokio::test(flavor = "multi_thread")]
async fn a_second_server_of_either_kind_on_a_port_hears_what_is_served_there() {
    let (serving, _) = env_server(options()).await;
    let base = serving.address().unwrap().base;
    let silent = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let other = silent.local_addr().unwrap();
    for (at, whom) in [
        (base, "cartpole (an env) is served here"),
        (other, "another program listens there"),
    ] {
        for kind in [ServerKind::Model, ServerKind::Env] {
            let name = format!("{at}/eval/second");
            let second = listen(&name, kind, EnvHandler::default(), options()).await;
            let Err(why) = second else {
                panic!("the port is taken");
            };
            let why = why.to_string();
            assert!(why.starts_with(&format!("{at} is taken: {whom}")), "{why}");
            assert!(why.ends_with("(\":0\" picks a free one)"), "{why}");
        }
    }
}
