//! The handshake benchmark: what the hybrid suite costs a pair's join against the classical
//! one, through the cores alone and over loopback Zenoh. Ignored; run it optimised:
//!
//! ```text
//! cargo test --release -p rlmesh-session --features x25519-mlkem768-experimental \
//!   --test handshake_bench -- --ignored --nocapture --test-threads 1
//! ```

#![cfg(feature = "x25519-mlkem768-experimental")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::time::{Duration, Instant};

use bytes::Bytes;
use rlmesh_session::channel::core::{
    Address, ChannelServer, ClientConfig, ClientHandshake, Clients, ServerConfig,
};
use rlmesh_session::channel::{Call, DialOptions, ListenOptions, connect, handler_fn, listen};
use rlmesh_session::crypto::StaticKeypair;
use rlmesh_session::crypto::suite::{Suite, Suites};
use rlmesh_session::host::OsRng;
use rlmesh_session::wire::{
    Answer, LockstepResponse, LockstepResult, ParticipantId, ServerKind, SessionId, TenantId, codec,
};

const SUITES: [Suite; 2] = [Suite::Classical, Suite::HybridMlKem768Experimental];

fn address() -> Address {
    Address {
        tenant: TenantId::new("local").unwrap(),
        session: SessionId::named("bench"),
        server: ParticipantId::new("env").unwrap(),
        kind: ServerKind::Env,
    }
}

fn micros(elapsed: Duration, n: u32) -> f64 {
    elapsed.as_secs_f64() * 1e6 / f64::from(n)
}

#[test]
#[ignore = "a benchmark: run it with --release --ignored"]
fn hybrid_handshake_cost_through_the_cores() {
    const N: u32 = 500;
    println!("cores, no network: one join's handshake, microseconds, and its sizes in bytes");
    println!(
        "| suite | client start | server answer | client finish | total | msg 1 | request | msg 2 | reply |"
    );
    println!("|---|---|---|---|---|---|---|---|---|");
    for suite in SUITES {
        let allowed = Suites::new([suite]).unwrap();
        let client_key = StaticKeypair::generate(&mut OsRng).unwrap();
        let server_key = StaticKeypair::generate(&mut OsRng).unwrap();
        let public = *server_key.public();
        let mut config = ServerConfig::new(address(), Clients::Any);
        config.suites = allowed.clone();
        config.post_quantum_integrity = true;
        config.candidates = 1;
        let mut server = ChannelServer::new(server_key, config);
        let mut client_config = ClientConfig::new(address(), ParticipantId::new("driver").unwrap());
        client_config.suites = allowed;
        client_config.post_quantum_integrity = true;
        let (mut start, mut answer, mut finish) = (Duration::ZERO, Duration::ZERO, Duration::ZERO);
        let mut sizes = (0, 0, 0, 0);
        for round in 0..(N + 20) {
            let t = Instant::now();
            let (handshake, request) =
                ClientHandshake::start(&mut OsRng, &client_key, &public, client_config.clone())
                    .unwrap();
            let t1 = Instant::now();
            let reply = server.handshake(&mut OsRng, &request, u64::from(round) + 1);
            let t2 = Instant::now();
            let joined = handshake.finish(&reply.reply, 1).unwrap();
            let t3 = Instant::now();
            assert_eq!(joined.suite(), suite);
            if round >= 20 {
                start += t1 - t;
                answer += t2 - t1;
                finish += t3 - t2;
            }
            let msg1 = codec::decode_channel_handshake(&request)
                .unwrap()
                .noise
                .len();
            let msg2 = codec::decode_handshake_reply(&reply.reply)
                .unwrap()
                .unwrap()
                .len();
            sizes = (msg1, request.len(), msg2, reply.reply.len());
        }
        println!(
            "| {} | {:.1} | {:.1} | {:.1} | {:.1} | {} | {} | {} | {} |",
            suite.name(),
            micros(start, N),
            micros(answer, N),
            micros(finish, N),
            micros(start + answer + finish, N),
            sizes.0,
            sizes.1,
            sizes.2,
            sizes.3
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "a benchmark: run it with --release --ignored"]
async fn hybrid_handshake_cost_over_loopback() {
    const N: u32 = 100;
    println!(
        "loopback Zenoh: one whole dial (a new link, the handshake and the hello), \
         microseconds, mean and median"
    );
    println!("| suite | mean | median |");
    println!("|---|---|---|");
    for suite in SUITES {
        let allowed = Suites::new([suite]).unwrap();
        let serving = listen(
            "127.0.0.1:0/bench/env",
            ServerKind::Env,
            handler_fn(|_call: Call| async {
                Ok(Answer::Env(LockstepResponse {
                    request_id: 0,
                    result: LockstepResult::Frame(Bytes::new()),
                }))
            }),
            ListenOptions {
                suites: Some(allowed.clone()),
                post_quantum_integrity: true,
                ..ListenOptions::default()
            },
        )
        .await
        .unwrap();
        let invite = serving.invite().unwrap();
        let mut times = Vec::new();
        for round in 0..(N + 10) {
            let started = Instant::now();
            let client = connect(
                &invite,
                ServerKind::Env,
                DialOptions {
                    ride: false,
                    suites: Some(allowed.clone()),
                    post_quantum_integrity: true,
                    ..DialOptions::default()
                },
            )
            .await
            .unwrap();
            let took = started.elapsed();
            assert_eq!(client.suite(), suite);
            client.close().await;
            if round >= 10 {
                times.push(took);
            }
        }
        times.sort();
        let mean: Duration = times.iter().sum::<Duration>() / N;
        println!(
            "| {} | {:.1} | {:.1} |",
            suite.name(),
            mean.as_secs_f64() * 1e6,
            times[times.len() / 2].as_secs_f64() * 1e6
        );
    }
}
