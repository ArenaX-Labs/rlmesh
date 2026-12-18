//! The pair client against a server that loses an answer or never answers: a core driven by
//! hand behind two Zenoh queryables, over loopback.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use tokio::sync::Notify;

use bytes::Bytes;
use rlmesh_session::auth::Credential;
use rlmesh_session::channel::core::{
    Address, ChannelError, ChannelServer, Clients, DEFAULT_LIMITS, QueryId, ServerConfig,
    ServerEvent,
};
use rlmesh_session::channel::{Call, Connection, DialOptions, Error, Serving, handler_fn};
use rlmesh_session::crypto::StaticKeypair;
use rlmesh_session::host::OsRng;
use rlmesh_session::transport::{
    Transport, TransportConfig, TransportTuning, free_local_tcp_endpoints,
};
use rlmesh_session::wire::codec;
use rlmesh_session::wire::{
    Answer, ChannelLimits, CtlError, CtlStatus, LockstepOp, LockstepRequest, LockstepResponse,
    LockstepResult, LockstepStep, Operation, ParticipantId, ServerKind, SessionId, TenantId,
};
use zenoh::bytes::ZBytes;
use zenoh::query::Query;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fault {
    /// The first answer of the first call is lost: its query ends without it.
    LoseFirstAnswer,
    /// Calls run and are never answered, and no working notice is sent; control messages are
    /// acknowledged.
    NeverAnswer,
    /// After the hello, nothing is answered: the server is stuck.
    Mute,
}

const IDLE: Duration = Duration::from_secs(5);

struct Raw {
    endpoint: String,
    server: [u8; 32],
    address: Address,
    runs: Arc<AtomicUsize>,
    deliveries: Arc<AtomicUsize>,
    cancelled: Arc<Notify>,
    _transport: Transport,
}

fn address() -> Address {
    Address {
        tenant: TenantId::new("local").unwrap(),
        session: SessionId::named("faults"),
        server: ParticipantId::new("cartpole").unwrap(),
        kind: ServerKind::Env,
    }
}

fn answer(step: u64) -> Answer {
    Answer::Env(LockstepResponse {
        request_id: 0,
        result: LockstepResult::Frame(Bytes::from(step.to_le_bytes().to_vec())),
    })
}

async fn raw_server(fault: Fault, client: [u8; 32]) -> Raw {
    let endpoint = free_local_tcp_endpoints(1).unwrap().remove(0);
    let transport = Transport::open(&TransportConfig::shared(&[&endpoint], &[]))
        .await
        .unwrap();
    let identity = StaticKeypair::generate(&mut OsRng).unwrap();
    let server = *identity.public();
    let mut config = ServerConfig::new(address(), Clients::Only(vec![client]));
    config.limits = ChannelLimits {
        idle_timeout_ms: 5_000,
        ..DEFAULT_LIMITS
    };
    let mut core = ChannelServer::new(identity, config);
    let session = transport.control().clone();
    let handshakes = session
        .declare_queryable(address().handshake_key())
        .await
        .unwrap();
    let request_key = core.request_key().to_string();
    let requests = session.declare_queryable(&request_key).await.unwrap();
    let runs = Arc::new(AtomicUsize::new(0));
    let deliveries = Arc::new(AtomicUsize::new(0));
    let cancelled = Arc::new(Notify::new());
    let (ran, delivered, cancels) = (runs.clone(), deliveries.clone(), cancelled.clone());
    tokio::spawn(async move {
        let started = Instant::now();
        let now = || u64::try_from(started.elapsed().as_nanos()).unwrap();
        let mut held: HashMap<QueryId, Query> = HashMap::new();
        let mut next = 0;
        let mut lost = false;
        loop {
            let mut events = tokio::select! {
                Ok(query) = handshakes.recv_async() => {
                    let request = query.payload().unwrap().to_bytes().into_owned();
                    let answer = core.handshake(&mut OsRng, &request, now());
                    query
                        .reply(address().handshake_key(), ZBytes::from(answer.reply))
                        .await
                        .unwrap();
                    continue;
                }
                Ok(query) = requests.recv_async() => {
                    next += 1;
                    delivered.store(next, Ordering::SeqCst);
                    let id = QueryId(next as u64);
                    let msg = query.payload().unwrap().to_bytes().into_owned();
                    held.insert(id, query);
                    if fault == Fault::Mute && next > 1 {
                        continue;
                    }
                    core.receive(id, msg, now())
                }
                else => return,
            };
            while !events.is_empty() {
                let mut more = Vec::new();
                for event in events {
                    match event {
                        ServerEvent::Send {
                            query,
                            message,
                            last,
                        } => {
                            let message = message.seal().unwrap();
                            let answer = rlmesh_session::crypto::sealed::Header::parse(&message)
                                .unwrap()
                                .kind
                                == rlmesh_session::crypto::Kind::ChannelReply;
                            if fault == Fault::LoseFirstAnswer && answer && !lost {
                                lost = true;
                                held.remove(&query);
                                continue;
                            }
                            if let Some(held) = held.get(&query) {
                                held.reply(&request_key, ZBytes::from(message))
                                    .await
                                    .unwrap();
                            }
                            if last {
                                held.remove(&query);
                            }
                        }
                        ServerEvent::Finish { query } | ServerEvent::Hint { query, .. } => {
                            held.remove(&query);
                        }
                        ServerEvent::Run {
                            generation,
                            request_id,
                            operation,
                        } => {
                            ran.fetch_add(1, Ordering::SeqCst);
                            if fault == Fault::NeverAnswer {
                                continue;
                            }
                            let Operation::Env(LockstepRequest {
                                op: LockstepOp::Step(step),
                                ..
                            }) = operation
                            else {
                                panic!("a step");
                            };
                            more.extend(core.reply(
                                generation,
                                request_id,
                                Ok(answer(step.step)),
                                true,
                                now(),
                            ));
                        }
                        ServerEvent::Cancel { .. } => cancels.notify_one(),
                        ServerEvent::Opened { .. } | ServerEvent::Ended { .. } => {}
                    }
                }
                events = more;
            }
        }
    });
    Raw {
        endpoint,
        server,
        address: address(),
        runs,
        deliveries,
        cancelled,
        _transport: transport,
    }
}

async fn dial(raw: &Raw, identity: StaticKeypair) -> Connection {
    let transport = Transport::open(&TransportConfig::shared(&[], &[&raw.endpoint]).with_tuning(
        TransportTuning {
            client: true,
            ..TransportTuning::default()
        },
    ))
    .await
    .unwrap();
    Connection::open(
        transport,
        true,
        raw.address.clone(),
        &Credential::new(identity, raw.server),
        &raw.endpoint,
        tokio::time::Instant::now() + Duration::from_secs(10),
        DialOptions::default(),
    )
    .await
    .unwrap()
}

fn step(n: u64) -> Operation {
    Operation::Env(LockstepRequest {
        request_id: 0,
        op: LockstepOp::Step(LockstepStep {
            step: n,
            ..LockstepStep::default()
        }),
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lost_answer_is_fetched_again_under_the_same_id_and_never_rerun() {
    let identity = StaticKeypair::generate(&mut OsRng).unwrap();
    let raw = raw_server(Fault::LoseFirstAnswer, *identity.public()).await;
    let client = dial(&raw, identity).await;
    let got = client.call(step(41)).await.unwrap();
    assert_eq!(got, answer(41), "the first run's answer");
    assert_eq!(raw.runs.load(Ordering::SeqCst), 1, "the step ran once");
    assert_eq!(
        raw.deliveries.load(Ordering::SeqCst),
        3,
        "the hello, the step and its retry under the same id"
    );
    assert_eq!(client.call(step(42)).await.unwrap(), answer(42));
    assert_eq!(raw.runs.load(Ordering::SeqCst), 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_server_that_falls_silent_fails_every_call_and_the_connection_closes() {
    let identity = StaticKeypair::generate(&mut OsRng).unwrap();
    let raw = raw_server(Fault::Mute, *identity.public()).await;
    let client = dial(&raw, identity).await;
    let (first, second) = tokio::time::timeout(IDLE * 4, async {
        tokio::join!(client.call(step(1)), client.call(step(2)))
    })
    .await
    .expect("silence ends the calls");
    for silent in [first, second] {
        assert!(
            matches!(silent, Err(Error::Silent { idle, .. }) if idle == IDLE),
            "{silent:?}"
        );
    }
    assert!(!client.is_open(), "a silent connection is closed");
    assert!(matches!(client.call(step(3)).await, Err(Error::Closed)));
    assert_eq!(raw.runs.load(Ordering::SeqCst), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_call_a_live_server_never_answers_ends_at_its_deadline_and_is_cancelled() {
    let identity = StaticKeypair::generate(&mut OsRng).unwrap();
    let raw = raw_server(Fault::NeverAnswer, *identity.public()).await;
    let client = dial(&raw, identity).await;
    let within = Duration::from_millis(500);
    for n in 1..=2 {
        let timed = tokio::time::timeout(IDLE * 2, client.call_within(step(n), within))
            .await
            .expect("the deadline ends the call");
        assert!(
            matches!(
                timed,
                Err(Error::Channel(ChannelError::TimedOut { after, .. })) if after == within
            ),
            "{timed:?}"
        );
        tokio::time::timeout(IDLE, raw.cancelled.notified())
            .await
            .expect("the server got the cancel");
    }
    assert_eq!(raw.runs.load(Ordering::SeqCst), 2);
    assert!(
        client.is_open(),
        "the server is alive: its connection stays open"
    );
}

/// Another answerer on the server's link refuses the handshake in the clear, before the server
/// answers: the server's authentic answer still joins.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_clear_refusal_from_another_answerer_does_not_discard_the_servers_handshake() {
    let endpoint = free_local_tcp_endpoints(1).unwrap().remove(0);
    let transport = Transport::open(&TransportConfig::shared(&[&endpoint], &[]))
        .await
        .unwrap();
    let identity = StaticKeypair::generate(&mut OsRng).unwrap();
    let server = *identity.public();
    let client = StaticKeypair::generate(&mut OsRng).unwrap();
    let config = ServerConfig::new(address(), Clients::Only(vec![*client.public()]));
    let _serving = Serving::start(
        &transport,
        identity,
        config,
        handler_fn(|_call: Call| async { Ok(answer(1)) }),
    )
    .await
    .unwrap();
    let refusal = codec::encode_handshake_reply(&Err(CtlError::new(
        CtlStatus::Unauthenticated,
        "not this server",
    )));
    let _competing = transport
        .control()
        .declare_queryable(address().handshake_key())
        .complete(true)
        .callback(move |query| {
            let reply = query.reply(query.key_expr().clone(), ZBytes::from(refusal.clone()));
            let _ = zenoh::Wait::wait(reply);
        })
        .await
        .unwrap();
    let raw_transport = Transport::open(&TransportConfig::shared(&[], &[&endpoint]).with_tuning(
        TransportTuning {
            client: true,
            ..TransportTuning::default()
        },
    ))
    .await
    .unwrap();
    let connection = Connection::open(
        raw_transport,
        true,
        address(),
        &Credential::new(client, server),
        &endpoint,
        tokio::time::Instant::now() + Duration::from_secs(10),
        DialOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(connection.call(step(1)).await.unwrap(), answer(1));
}

/// An env and a model in one session namespace share `hs`: each dial reaches the server it
/// names, whichever is dialled first and whichever answer arrives first; the other refuses at
/// once, naming the mismatch, and a dial to a name nobody serves reads that refusal.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_servers_in_one_namespace_each_accept_only_their_own_handshake() {
    use rlmesh_session::channel::core::{ClientConfig, ClientHandshake};
    use rlmesh_session::wire::{ModelReply, ModelRequest};
    use zenoh::query::{ConsolidationMode, QueryTarget};

    let endpoint = free_local_tcp_endpoints(1).unwrap().remove(0);
    let transport = Transport::open(&TransportConfig::shared(&[&endpoint], &[]))
        .await
        .unwrap();
    let identity = StaticKeypair::generate(&mut OsRng).unwrap();
    let server = *identity.public();
    let client = StaticKeypair::generate(&mut OsRng).unwrap();
    let model_address = Address {
        server: ParticipantId::new("policy").unwrap(),
        kind: ServerKind::Model,
        ..address()
    };
    let env = Serving::start(
        &transport,
        identity.clone(),
        ServerConfig::new(address(), Clients::Only(vec![*client.public()])),
        handler_fn(|_call: Call| async { Ok(answer(7)) }),
    )
    .await
    .unwrap();
    let model = Serving::start(
        &transport,
        identity,
        ServerConfig::new(model_address.clone(), Clients::Only(vec![*client.public()])),
        handler_fn(|_call: Call| async { Ok(Answer::Model(Box::new(ModelReply::Done), None)) }),
    )
    .await
    .unwrap();
    let dialler = Transport::open(&TransportConfig::shared(&[], &[&endpoint]).with_tuning(
        TransportTuning {
            client: true,
            ..TransportTuning::default()
        },
    ))
    .await
    .unwrap();
    let credential = Credential::new(client.clone(), server);
    for order in [[&address(), &model_address], [&model_address, &address()]] {
        for target in order {
            let (named, other) = match target.kind {
                ServerKind::Env => (&env, &model),
                ServerKind::Model => (&model, &env),
            };
            let before = (named.counters(), other.counters());
            let (_, msg1) = ClientHandshake::start(
                &mut OsRng,
                &client,
                &server,
                ClientConfig::new(target.clone(), ParticipantId::new("prober").unwrap()),
            )
            .unwrap();
            let replies = dialler
                .control()
                .get(target.handshake_key())
                .payload(ZBytes::from(msg1))
                .target(QueryTarget::All)
                .consolidation(ConsolidationMode::None)
                .timeout(Duration::from_secs(2))
                .await
                .unwrap();
            let (mut accepted, mut refused) = (0, Vec::new());
            while let Ok(reply) = replies.recv_async().await {
                let bytes = reply.result().unwrap().payload().to_bytes().into_owned();
                match codec::decode_handshake_reply(&bytes).unwrap() {
                    Ok(_) => accepted += 1,
                    Err(refusal) => refused.push(refusal),
                }
            }
            assert_eq!(accepted, 1, "only {} accepts its handshake", target.server);
            assert_eq!(refused.len(), 1, "{refused:?}");
            assert_eq!(refused[0].status, CtlStatus::Unauthenticated);
            assert!(
                refused[0].message.contains("names another server"),
                "{refused:?}"
            );
            let after = (named.counters(), other.counters());
            assert_eq!(after.1.elsewhere, before.1.elsewhere + 1);
            assert_eq!(after.1.refused_handshakes, before.1.refused_handshakes);
            assert_eq!(after.0.refused_handshakes, before.0.refused_handshakes);

            let connection = Connection::open(
                dialler.clone(),
                false,
                target.clone(),
                &credential,
                &endpoint,
                tokio::time::Instant::now() + Duration::from_secs(10),
                DialOptions::default(),
            )
            .await
            .unwrap();
            assert_eq!(connection.accept().server_kind, Some(target.kind));
            let operation = match target.kind {
                ServerKind::Env => step(1),
                ServerKind::Model => Operation::Model(ModelRequest::Describe),
            };
            connection.call(operation).await.unwrap();
            connection.close().await;
        }
    }
    let nobody = Address {
        server: ParticipantId::new("nobody").unwrap(),
        ..address()
    };
    let started = Instant::now();
    let refused = Connection::open(
        dialler,
        true,
        nobody,
        &credential,
        &endpoint,
        tokio::time::Instant::now() + Duration::from_secs(10),
        DialOptions::default(),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(&refused, Error::Channel(ChannelError::Refused(why)) if why.message.contains("names another server")),
        "{refused:?}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "{:?}",
        started.elapsed()
    );
}

/// The guard on post-quantum suites with integrity-only payloads holds at the lowest public
/// entry points, `Serving::start` and `Connection::open`, against a peer allowing both suites.
#[cfg(feature = "x25519-mlkem768-experimental")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_hybrid_only_side_started_directly_refuses_integrity_payloads_without_the_override() {
    use rlmesh_session::crypto::Security;
    use rlmesh_session::crypto::suite::{Suite, Suites};
    let hybrid = Suites::new([Suite::HybridMlKem768Experimental]).unwrap();
    let both = Suites::new([Suite::Classical, Suite::HybridMlKem768Experimental]).unwrap();
    let endpoint = free_local_tcp_endpoints(1).unwrap().remove(0);
    let transport = Transport::open(&TransportConfig::shared(&[&endpoint], &[]))
        .await
        .unwrap();
    let identity = StaticKeypair::generate(&mut OsRng).unwrap();
    let client = StaticKeypair::generate(&mut OsRng).unwrap();
    let handler = || handler_fn(|_call: Call| async { Ok(answer(1)) });
    let mut config = ServerConfig::new(address(), Clients::Only(vec![*client.public()]));
    config.security = Security::Mac;
    config.suites = hybrid.clone();
    let refused = Serving::start(&transport, identity.clone(), config.clone(), handler()).await;
    let Err(err) = refused else {
        panic!("a hybrid-only integrity server started")
    };
    assert!(
        err.to_string().contains("RLMESH_PAIR_ALLOW_PQ_INTEGRITY"),
        "{err}"
    );
    config.suites = both;
    let _serving = Serving::start(&transport, identity.clone(), config, handler())
        .await
        .unwrap();

    let raw = Transport::open(&TransportConfig::shared(&[], &[&endpoint]).with_tuning(
        TransportTuning {
            client: true,
            ..TransportTuning::default()
        },
    ))
    .await
    .unwrap();
    let dial = |suites: Suites, post_quantum_integrity: bool| DialOptions {
        suites: Some(suites),
        post_quantum_integrity,
        ..DialOptions::default()
    };
    let credential = Credential::new(client.clone(), *identity.public());
    let deadline = || tokio::time::Instant::now() + Duration::from_secs(10);
    let refused = Connection::open(
        raw.clone(),
        false,
        address(),
        &credential,
        &endpoint,
        deadline(),
        dial(hybrid.clone(), false),
    )
    .await;
    let Err(err) = refused else {
        panic!("a hybrid-only client accepting integrity dialled")
    };
    assert!(
        err.to_string().contains("RLMESH_PAIR_ALLOW_PQ_INTEGRITY"),
        "{err}"
    );
    let joined = Connection::open(
        raw,
        false,
        address(),
        &credential,
        &endpoint,
        deadline(),
        dial(hybrid, true),
    )
    .await
    .unwrap();
    assert_eq!(joined.suite(), Suite::HybridMlKem768Experimental);
}

/// An env allowing classical only shares `hs` with a model. A client offering both suites and
/// guessing hybrid hears the model's "not this server" beside the env's refusal over suites, in
/// whichever order: the env's refusal decides, and the client redials onto classical. With
/// lists that share nothing, the env's refusal, naming both lists, is the error.
#[cfg(feature = "x25519-mlkem768-experimental")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_sibling_servers_refusal_hides_neither_the_suite_redial_nor_the_hybrid_refusal() {
    use rlmesh_session::channel::core::ChannelError;
    use rlmesh_session::crypto::Security;
    use rlmesh_session::crypto::suite::{Suite, Suites};
    use rlmesh_session::wire::ModelReply;
    let endpoint = free_local_tcp_endpoints(1).unwrap().remove(0);
    let transport = Transport::open(&TransportConfig::shared(&[&endpoint], &[]))
        .await
        .unwrap();
    let identity = StaticKeypair::generate(&mut OsRng).unwrap();
    let client = StaticKeypair::generate(&mut OsRng).unwrap();
    let model_address = Address {
        server: ParticipantId::new("policy").unwrap(),
        kind: ServerKind::Model,
        ..address()
    };
    let mut env_config = ServerConfig::new(address(), Clients::Only(vec![*client.public()]));
    env_config.security = Security::Seal;
    let _env = Serving::start(
        &transport,
        identity.clone(),
        env_config,
        handler_fn(|_call: Call| async { Ok(answer(7)) }),
    )
    .await
    .unwrap();
    let _model = Serving::start(
        &transport,
        identity.clone(),
        ServerConfig::new(model_address, Clients::Only(vec![*client.public()])),
        handler_fn(|_call: Call| async { Ok(Answer::Model(Box::new(ModelReply::Done), None)) }),
    )
    .await
    .unwrap();
    let dialler = Transport::open(&TransportConfig::shared(&[], &[&endpoint]).with_tuning(
        TransportTuning {
            client: true,
            ..TransportTuning::default()
        },
    ))
    .await
    .unwrap();
    let credential = Credential::new(client, *identity.public());
    let both = Suites::new([Suite::Classical, Suite::HybridMlKem768Experimental]).unwrap();
    for _ in 0..4 {
        let joined = Connection::open(
            dialler.clone(),
            false,
            address(),
            &credential,
            &endpoint,
            tokio::time::Instant::now() + Duration::from_secs(10),
            DialOptions {
                suites: Some(both.clone()),
                suite: Some(Suite::HybridMlKem768Experimental),
                min_security: Security::Seal,
                ..DialOptions::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(joined.suite(), Suite::Classical);
        joined.close().await;
    }
    let refused = Connection::open(
        dialler,
        false,
        address(),
        &credential,
        &endpoint,
        tokio::time::Instant::now() + Duration::from_secs(10),
        DialOptions {
            suites: Some(Suites::new([Suite::HybridMlKem768Experimental]).unwrap()),
            min_security: Security::Seal,
            ..DialOptions::default()
        },
    )
    .await;
    let Err(Error::Channel(ChannelError::Refused(refusal))) = refused else {
        panic!(
            "the env's refusal over suites: {:?}",
            refused.map(|c| c.suite())
        )
    };
    assert_eq!(refusal.status, CtlStatus::Incompatible, "{refusal:?}");
    assert!(refusal.message.contains("share none"), "{refusal:?}");
}

/// A busy classical-only env: a client offering both suites and guessing hybrid redials onto
/// classical once, and a caller dialling again with the same budget keeps that suite instead of
/// starting over with two handshakes.
#[cfg(feature = "x25519-mlkem768-experimental")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_busy_hybrid_dial_keeps_its_suite_redial_across_attempts_of_one_budget() {
    use rlmesh_session::channel::DialBudget;
    use rlmesh_session::crypto::Security;
    use rlmesh_session::crypto::suite::{Suite, Suites};
    let endpoint = free_local_tcp_endpoints(1).unwrap().remove(0);
    let transport = Transport::open(&TransportConfig::shared(&[&endpoint], &[]))
        .await
        .unwrap();
    let identity = StaticKeypair::generate(&mut OsRng).unwrap();
    let (holder, waiter) = (
        StaticKeypair::generate(&mut OsRng).unwrap(),
        StaticKeypair::generate(&mut OsRng).unwrap(),
    );
    let mut config = ServerConfig::new(
        address(),
        Clients::Only(vec![*holder.public(), *waiter.public()]),
    );
    config.security = Security::Seal;
    let serving = Serving::start(
        &transport,
        identity.clone(),
        config,
        handler_fn(|_call: Call| async { Ok(answer(1)) }),
    )
    .await
    .unwrap();
    let dialler = Transport::open(&TransportConfig::shared(&[], &[&endpoint]).with_tuning(
        TransportTuning {
            client: true,
            ..TransportTuning::default()
        },
    ))
    .await
    .unwrap();
    let holder_credential = Credential::new(holder.clone(), *identity.public());
    let waiter_credential = Credential::new(waiter.clone(), *identity.public());
    let open = |credential: &Credential, options: DialOptions| {
        let (dialler, endpoint, credential) =
            (dialler.clone(), endpoint.clone(), credential.clone());
        async move {
            Connection::open(
                dialler,
                false,
                address(),
                &credential,
                &endpoint,
                tokio::time::Instant::now() + Duration::from_secs(10),
                DialOptions {
                    min_security: Security::Seal,
                    ..options
                },
            )
            .await
        }
    };
    let _held = open(&holder_credential, DialOptions::default())
        .await
        .unwrap();
    let budget = DialBudget::new();
    let both = DialOptions {
        suites: Some(Suites::new([Suite::Classical, Suite::HybridMlKem768Experimental]).unwrap()),
        suite: Some(Suite::HybridMlKem768Experimental),
        budget: Some(budget.clone()),
        ..DialOptions::default()
    };
    let before = serving.stats().handshakes;
    for attempt in 0..3 {
        let refused = open(&waiter_credential, both.clone()).await;
        assert!(
            matches!(refused, Err(Error::Busy(_))),
            "attempt {attempt}: busy"
        );
    }
    assert_eq!(
        serving.stats().handshakes - before,
        4,
        "hybrid, then classical, then classical twice more: the suite redial is not replenished"
    );
    assert_eq!(budget.spent(), 1);
}
