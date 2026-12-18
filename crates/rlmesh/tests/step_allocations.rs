#![allow(
    clippy::print_stdout,
    clippy::unwrap_used,
    clippy::expect_used,
    unsafe_code
)]

#[path = "../examples/env_step/workloads.rs"]
#[allow(dead_code)]
mod workloads;

use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

#[global_allocator]
static ALLOCATOR: workloads::Counting = workloads::Counting;

const SERVE: &str = "RLMESH_STEP_ALLOCATIONS_SERVE";
const WARMUP: u64 = 10;
const STEPS: u64 = 40;

/// Bytes a step may allocate in each process: (workload, server, client). A ratchet: lower a
/// budget when a change saves bytes; raising one is a decision.
const BUDGETS: [(&str, u64, u64); 4] = [
    ("small", 41984, 78848),
    ("image_640x480", 1267712, 2392064),
    ("cameras_2x256x256", 580608, 1093632),
    ("vector_16x64", 92160, 137216),
];

#[test]
fn a_step_allocates_within_its_budget_on_each_side() {
    if let Ok(name) = std::env::var(SERVE) {
        workloads::serve(&name, WARMUP, STEPS, |address| {
            println!("address={address}");
            std::io::stdout().flush().unwrap();
        });
        return;
    }
    let mut over = Vec::new();
    for (name, server_budget, client_budget) in BUDGETS {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "a_step_allocates_within_its_budget_on_each_side",
                "--nocapture",
            ])
            .env(SERVE, name)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
        let address = lines
            .by_ref()
            .map_while(Result::ok)
            .find_map(|line| line.strip_prefix("address=").map(str::to_string))
            .expect("the server child announces its address");
        let driven = workloads::drive(name, &address, WARMUP, STEPS);
        drop(child.stdin.take());
        lines.for_each(drop);
        assert!(
            child.wait().unwrap().success(),
            "{name}: the server child failed"
        );
        let (server, client) = (driven.server.bytes, driven.client.bytes);
        println!(
            "{name}: server {server} B/step (budget {server_budget}), client {client} B/step (budget {client_budget})"
        );
        if server > server_budget {
            over.push(format!(
                "{name}: the server allocated {server} B a step, over its {server_budget} B budget"
            ));
        }
        if client > client_budget {
            over.push(format!(
                "{name}: the client allocated {client} B a step, over its {client_budget} B budget"
            ));
        }
    }
    assert!(over.is_empty(), "{}", over.join("\n"));
}
