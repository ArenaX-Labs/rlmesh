//! The protection benchmark: what MAC and SEAL cost per pair message, through the cores alone
//! and over loopback Zenoh. Ignored; run it optimised:
//!
//! ```text
//! cargo test --release -p rlmesh-session --test channel_bench -- --ignored --nocapture --test-threads 1
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::time::{Duration, Instant};

use bytes::Bytes;
use rlmesh_session::channel::core::{
    Address, ChannelClient, ChannelServer, ClientConfig, ClientHandshake, Clients, Incoming,
    Policy, QueryId, ServerConfig, ServerEvent,
};
use rlmesh_session::channel::{
    Answers, Call, DialOptions, Handler, ListenOptions, connect, listen,
};
use rlmesh_session::crypto::{Security, StaticKeypair};
use rlmesh_session::host::OsRng;
use rlmesh_session::wire::{
    Answer, ChannelId, LockstepOp, LockstepRequest, LockstepResponse, LockstepResult, LockstepStep,
    Operation, PartValues, ParticipantId, ServerKind, SessionId, TenantId,
};

const SIZES: [(usize, &str, u32); 4] = [
    (1 << 10, "1 KiB", 4000),
    (100 << 10, "100 KiB", 1000),
    (1 << 20, "1 MiB", 200),
    (8 << 20, "8 MiB", 30),
];

fn upload(payload: Bytes) -> Operation {
    Operation::Env(LockstepRequest {
        request_id: 0,
        op: LockstepOp::Step(LockstepStep {
            step: 1,
            commands: vec![PartValues {
                channel: ChannelId(1),
                payload,
            }],
            ..LockstepStep::default()
        }),
    })
}

fn download(size: usize) -> Operation {
    Operation::Env(LockstepRequest {
        request_id: 0,
        op: LockstepOp::Render(u32::try_from(size).unwrap()),
    })
}

fn frame(bytes: Bytes) -> Answer {
    Answer::Env(LockstepResponse {
        request_id: 0,
        result: LockstepResult::Frame(bytes),
    })
}

fn address() -> Address {
    Address {
        tenant: TenantId::new("local").unwrap(),
        session: SessionId::named("bench"),
        server: ParticipantId::new("env").unwrap(),
        kind: ServerKind::Env,
    }
}

struct Cores {
    server: ChannelServer,
    client: ChannelClient,
    now: u64,
    next: u64,
    /// Time inside the server core's `inbound`, `receive_inbound` and `reply`: what the transport holds its lock
    /// for.
    locked: Duration,
}

impl Cores {
    fn new(security: Security) -> Self {
        let server_key = StaticKeypair::generate(&mut OsRng).unwrap();
        let client_key = StaticKeypair::generate(&mut OsRng).unwrap();
        let mut config = ServerConfig::new(address(), Clients::Only(vec![*client_key.public()]));
        config.security = security;
        let public = *server_key.public();
        let mut server = ChannelServer::new(server_key, config);
        let (handshake, msg1) = ClientHandshake::start(
            &mut OsRng,
            &client_key,
            &public,
            ClientConfig::new(address(), ParticipantId::new("driver").unwrap()),
        )
        .unwrap();
        let answer = server.handshake(&mut OsRng, &msg1, 1);
        let mut client = handshake.finish(&answer.reply, 1).unwrap();
        let hello = client.hello(1).unwrap();
        let mut cores = Self {
            server,
            client,
            now: 1,
            next: 0,
            locked: Duration::ZERO,
        };
        for message in cores.deliver(hello.message) {
            assert!(matches!(
                cores.client.open(message, 1).unwrap(),
                Incoming::Welcome { .. }
            ));
        }
        cores
    }

    fn deliver(&mut self, message: Vec<u8>) -> Vec<Vec<u8>> {
        self.next += 1;
        self.now += 1;
        let mut out = Vec::new();
        let started = Instant::now();
        let inbound = self.server.inbound(message);
        self.locked += started.elapsed();
        let inbound = inbound.open();
        let started = Instant::now();
        let mut events = self
            .server
            .receive_inbound(QueryId(self.next), inbound, self.now);
        self.locked += started.elapsed();
        while !events.is_empty() {
            let mut more = Vec::new();
            for event in events {
                match event {
                    ServerEvent::Send { message, .. } => out.push(message.seal().unwrap()),
                    ServerEvent::Run {
                        generation,
                        request_id,
                        operation,
                    } => {
                        let answer = match operation {
                            Operation::Env(LockstepRequest {
                                op: LockstepOp::Render(size),
                                ..
                            }) => frame(Bytes::from(vec![7; size as usize])),
                            _ => frame(Bytes::new()),
                        };
                        let started = Instant::now();
                        more.extend(self.server.reply(
                            generation,
                            request_id,
                            Ok(answer),
                            true,
                            self.now,
                        ));
                        self.locked += started.elapsed();
                    }
                    _ => {}
                }
            }
            events = more;
        }
        out
    }

    fn round_trip(&mut self, operation: Operation) {
        let request = self.client.request(operation, self.now).unwrap();
        for message in self.deliver(request.message) {
            assert!(matches!(
                self.client.open(message, self.now).unwrap(),
                Incoming::Reply { last: true, .. }
            ));
        }
    }
}

fn per_message(elapsed: Duration, n: u32) -> f64 {
    elapsed.as_secs_f64() * 1e6 / f64::from(n)
}

#[test]
#[ignore = "a benchmark: run it with --release --ignored"]
fn protection_cost_through_the_cores() {
    println!(
        "cores, no network: microseconds per round trip, one way carrying the payload \
         (in brackets: of which inside the server core, under the transport's lock)"
    );
    println!("| payload | MAC up | SEAL up | MAC down | SEAL down |");
    println!("|---|---|---|---|---|");
    for (size, name, n) in SIZES {
        let payload = Bytes::from(vec![3_u8; size]);
        let mut row = Vec::new();
        for up in [true, false] {
            for security in [Security::Mac, Security::Seal] {
                let mut cores = Cores::new(security);
                let operation = || {
                    if up {
                        upload(payload.clone())
                    } else {
                        download(size)
                    }
                };
                for _ in 0..n.min(20) {
                    cores.round_trip(operation());
                }
                cores.locked = Duration::ZERO;
                let started = Instant::now();
                for _ in 0..n {
                    cores.round_trip(operation());
                }
                row.push(format!(
                    "{:.1} ({:.1})",
                    per_message(started.elapsed(), n),
                    per_message(cores.locked, n)
                ));
            }
        }
        println!("| {name} | {} |", row.join(" | "));
    }
}

#[derive(Clone)]
struct Bench;

impl Handler for Bench {
    async fn handle(&self, call: Call, answers: Answers) {
        let answer = match call.operation {
            Operation::Env(LockstepRequest {
                op: LockstepOp::Render(size),
                ..
            }) => frame(Bytes::from(vec![7; size as usize])),
            _ => frame(Bytes::new()),
        };
        answers.finish(Ok(answer));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "a benchmark: run it with --release --ignored"]
async fn protection_cost_over_loopback() {
    println!("loopback Zenoh, one link: microseconds per round trip, one way carrying the payload");
    println!("| payload | MAC up | SEAL up | MAC down | SEAL down |");
    println!("|---|---|---|---|---|");
    let mut servers = Vec::new();
    let mut clients = Vec::new();
    for security in [Security::Mac, Security::Seal] {
        let serving = listen(
            "127.0.0.1:0/bench/env",
            ServerKind::Env,
            Bench,
            ListenOptions {
                security: Some(security),
                ..ListenOptions::default()
            },
        )
        .await
        .unwrap();
        let client = connect(
            &serving.invite().unwrap(),
            ServerKind::Env,
            DialOptions {
                ride: false,
                min_security: security,
                ..DialOptions::default()
            },
        )
        .await
        .unwrap();
        servers.push(serving);
        clients.push(client);
    }
    for (size, name, n) in SIZES {
        let payload = Bytes::from(vec![3_u8; size]);
        let mut row = Vec::new();
        for up in [true, false] {
            for client in &clients {
                let operation = || {
                    if up {
                        upload(payload.clone())
                    } else {
                        download(size)
                    }
                };
                for _ in 0..n.min(20) {
                    client.call(operation()).await.unwrap();
                }
                let started = Instant::now();
                for _ in 0..n {
                    client.call(operation()).await.unwrap();
                }
                row.push(format!("{:.1}", per_message(started.elapsed(), n)));
            }
        }
        println!("| {name} | {} |", row.join(" | "));
    }
}

/// A model server's core holding `n` live connections, each its own client.
fn shared_server(n: u32) -> ChannelServer {
    let address = Address {
        kind: ServerKind::Model,
        ..address()
    };
    let server_key = StaticKeypair::generate(&mut OsRng).unwrap();
    let public = *server_key.public();
    let mut config = ServerConfig::new(address.clone(), Clients::Any);
    config.policy = Policy::Shared { max: n as usize };
    let mut server = ChannelServer::new(server_key, config);
    for i in 0..n {
        let client_key = StaticKeypair::generate(&mut OsRng).unwrap();
        let name = ParticipantId::new(format!("driver{i}")).unwrap();
        let (handshake, msg1) = ClientHandshake::start(
            &mut OsRng,
            &client_key,
            &public,
            ClientConfig::new(address.clone(), name),
        )
        .unwrap();
        let answer = server.handshake(&mut OsRng, &msg1, 1);
        let mut client = handshake.finish(&answer.reply, 1).unwrap();
        let hello = client.hello(1).unwrap();
        let events = server.receive(QueryId(u64::from(i)), hello.message, 1);
        assert!(
            events
                .iter()
                .any(|e| matches!(e, ServerEvent::Opened { .. }))
        );
    }
    assert_eq!(server.live().len(), n as usize);
    server
}

/// What a pair server's look at its connections' link motion costs inside its core, under the
/// transport's lock, by how many connections it holds: one lookup per connection, the check
/// that none is due to fall idle, and every connection's motion in one call.
#[test]
#[ignore = "a benchmark: run it with --release --ignored"]
fn link_motion_through_the_server_core_by_connections() {
    const HOLD: u64 = 60_000_000_000;
    println!("server core, microseconds per server tick");
    println!("| connections | one call per connection | none due | all in one call |");
    println!("|---|---|---|---|");
    for n in [1_u32, 32, 256] {
        let mut server = shared_server(n);
        let seen: Vec<(u32, u64)> = server.live().into_iter().map(|g| (g, 2)).collect();
        let ticks = 200_000 / n;
        let started = Instant::now();
        for _ in 0..ticks {
            for one in &seen {
                std::hint::black_box(server.peer_active(std::slice::from_ref(one), HOLD));
            }
        }
        let each = per_message(started.elapsed(), ticks);
        let started = Instant::now();
        for _ in 0..ticks {
            std::hint::black_box(server.peer_active(&[], HOLD));
        }
        let none = per_message(started.elapsed(), ticks);
        let started = Instant::now();
        for _ in 0..ticks {
            std::hint::black_box(server.peer_active(&seen, HOLD));
        }
        let all = per_message(started.elapsed(), ticks);
        println!("| {n} | {each:.2} | {none:.2} | {all:.2} |");
    }
}
