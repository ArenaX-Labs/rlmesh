#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    clippy::unwrap_used,
    clippy::expect_used,
    unsafe_code
)]

//! The env step between two processes, for `mise run bench`. Each role prints one JSON line.
//!
//! ```text
//! env_step list
//! env_step serve <workload> [--warmup N --steps N]        prints the address, serves until stdin closes
//! env_step drive <workload> <address> [--warmup N --steps N]
//! env_step phases <workload> <address> [--warmup N --steps N]
//! env_step floor-serve <bytes>                            prints the address
//! env_step floor-drive <address> <bytes> [--warmup N --steps N]
//! ```

mod workloads;

use std::io::{Read, Write};
use std::time::Instant;

#[global_allocator]
static ALLOCATOR: workloads::Counting = workloads::Counting;

fn arg(args: &[String], key: &str, default: u64) -> u64 {
    args.windows(2)
        .find(|w| w[0] == key)
        .map(|w| w[1].parse().expect("a number"))
        .unwrap_or(default)
}

fn median(sorted: &[u64]) -> u64 {
    percentile(sorted, 0.5)
}

fn percentile(sorted: &[u64], q: f64) -> u64 {
    sorted[((q * sorted.len() as f64).ceil() as usize).clamp(1, sorted.len()) - 1]
}

fn drive(name: &str, address: &str, warmup: u64, steps: u64) {
    let mut driven = workloads::drive(name, address, warmup, steps);
    driven.times_ns.sort_unstable();
    let t = &driven.times_ns;
    let (c, s, n) = (driven.client, driven.server, steps);
    println!(
        "{{\"layer\":\"rust\",\"workload\":\"{name}\",\"payload\":{},\"steps\":{n},\"p50_ns\":{},\"p95_ns\":{},\"p99_ns\":{},\"min_ns\":{},\"client_bytes\":{},\"client_blocks\":{},\"client_cpu_ns\":{},\"server_bytes\":{},\"server_blocks\":{},\"server_cpu_ns\":{}}}",
        driven.payload,
        median(t),
        percentile(t, 0.95),
        percentile(t, 0.99),
        t[0],
        c.bytes,
        c.blocks,
        c.cpu_ns,
        s.bytes,
        s.blocks,
        s.cpu_ns,
    );
}

/// The split the server stamps on each reply, read per step through the session client.
fn phases(name: &str, address: &str, warmup: u64, steps: u64) {
    let workload = workloads::named(name);
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let options = rlmesh::lockstep::ConnectOptions::default();
        let client = rlmesh::lockstep::connect(address, options)
            .await
            .expect("connect");
        let spec = client.info().contract.action_space.clone().expect("action space");
        let lane = rlmesh::binding::value_to_space(&spec, &workload.lane_action).expect("action");
        let actions = vec![lane; workload.lanes];
        client.reset(&[], &[], None, None).await.expect("reset");
        let mut columns: [Vec<u64>; 5] = Default::default();
        for i in 0..warmup + steps {
            let started = Instant::now();
            client.step(&[], &actions, None).await.expect("step");
            let wall = started.elapsed().as_nanos() as u64;
            if i < warmup {
                continue;
            }
            let t = client.last_timing().unwrap_or_default();
            let decode = t.decode_ns.unwrap_or(0);
            let user = t.user_ns.unwrap_or(0);
            let encode = t.encode_ns.unwrap_or(0);
            let total = t.total_ns.unwrap_or(decode + user + encode);
            let row = [wall, decode, user, encode, wall.saturating_sub(total)];
            for (column, value) in columns.iter_mut().zip(row) {
                column.push(value);
            }
        }
        for column in &mut columns {
            column.sort_unstable();
        }
        let m = |i: usize| median(&columns[i]);
        println!(
            "{{\"layer\":\"rust\",\"workload\":\"{name}\",\"steps\":{steps},\"wall_ns\":{},\"decode_ns\":{},\"user_ns\":{},\"encode_ns\":{},\"unattributed_ns\":{}}}",
            m(0),
            m(1),
            m(2),
            m(3),
            m(4)
        );
    });
}

fn floor_serve(payload: usize) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    println!("{}", listener.local_addr().unwrap());
    std::io::stdout().flush().unwrap();
    let (mut peer, _) = listener.accept().unwrap();
    peer.set_nodelay(true).unwrap();
    let reply = vec![7u8; payload];
    let mut one = [0u8; 1];
    while peer.read_exact(&mut one).is_ok() {
        peer.write_all(&reply).unwrap();
    }
}

fn floor_drive(address: &str, payload: usize, warmup: u64, steps: u64) {
    let mut peer = std::net::TcpStream::connect(address).unwrap();
    peer.set_nodelay(true).unwrap();
    let mut reply = vec![0u8; payload];
    let mut times = Vec::with_capacity(steps as usize);
    for i in 0..warmup + steps {
        let started = Instant::now();
        peer.write_all(b"x").unwrap();
        peer.read_exact(&mut reply).unwrap();
        if i >= warmup {
            times.push(started.elapsed().as_nanos() as u64);
        }
    }
    times.sort_unstable();
    println!(
        "{{\"layer\":\"floor\",\"payload\":{payload},\"steps\":{steps},\"p50_ns\":{},\"p95_ns\":{},\"min_ns\":{}}}",
        median(&times),
        percentile(&times, 0.95),
        times[0]
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let warmup = arg(&args, "--warmup", 30);
    let steps = arg(&args, "--steps", 400);
    let at = |i: usize| args.get(i).map(String::as_str).unwrap_or_default();
    match at(0) {
        "list" => {
            for w in workloads::all() {
                println!("{} {}", w.name, w.payload);
            }
        }
        "serve" => workloads::serve(at(1), warmup, steps, |address| {
            println!("{address}");
            std::io::stdout().flush().unwrap();
        }),
        "drive" => drive(at(1), at(2), warmup, steps),
        "phases" => phases(at(1), at(2), warmup, steps),
        "floor-serve" => floor_serve(at(1).parse().unwrap()),
        "floor-drive" => floor_drive(at(1), at(2).parse().unwrap(), warmup, steps),
        _ => {
            eprintln!("usage: env_step list|serve|drive|phases|floor-serve|floor-drive ...");
            std::process::exit(2);
        }
    }
}
