# rlmesh

RLMesh connects models to environments and robots, on one machine or over the network. This crate is its Rust API. You write environments and policies as Rust types, serve them, and run them against anything else that speaks RLMesh.

This crate is **Preview**. It may still change in a `0.x` minor release, and every breaking change comes with a migration note in the [changelog](https://github.com/ArenaX-Labs/rlmesh/blob/main/CHANGELOG.md). `rlmesh::binding` is hidden plumbing with no compatibility promise. The other `rlmesh-*` crates are internal.

## Install

The 0.2 pre-releases do not publish this crate to crates.io. Depend on this repository at a tag from the [releases page](https://github.com/ArenaX-Labs/rlmesh/releases):

```toml
[dependencies]
rlmesh = { git = "https://github.com/ArenaX-Labs/rlmesh", tag = "<release tag>" }
```

The build generates protobuf messages, so it needs `protoc` on `PATH` (`apt install protobuf-compiler` or `brew install protobuf`).

## Example

A model that runs three episodes against an env at an address, from [`examples/run_model.rs`](https://github.com/ArenaX-Labs/rlmesh/blob/main/crates/rlmesh/examples/run_model.rs):

```rust,no_run
use rlmesh::prelude::*;
use rlmesh::{Model, ModelOptions, RunOptions};

struct ConstantPolicy;

impl Policy for ConstantPolicy {
    fn predict(&mut self, _observation: Value) -> rlmesh::Result<Value> {
        Ok(Value::Int(0))
    }
}

fn main() -> rlmesh::Result<()> {
    let address = std::env::args()
        .nth(1)
        .unwrap_or_else(|| ":5555".to_string());

    let model = Model::new(ConstantPolicy, ModelOptions::default())?;

    println!("driving model against {address} for 3 episodes");
    let result = model.run(
        address.as_str(),
        RunOptions {
            episodes: Some(3),
            ..Default::default()
        },
    )?;
    model.close()?;
    println!(
        "done: {} episodes, {} steps",
        result.num_episodes(),
        result.total_steps()
    );
    Ok(())
}
```

From a checkout, serve the matching env from [`examples/serve_env.rs`](https://github.com/ArenaX-Labs/rlmesh/blob/main/crates/rlmesh/examples/serve_env.rs) in one terminal and run the model in another:

```bash
cargo run -p rlmesh --example serve_env
cargo run -p rlmesh --example run_model
```

## Links

- Rust guide: https://rlmesh.dev/docs/languages/rust/
- API reference: https://rlmesh.dev/api/rust/
- Documentation: https://rlmesh.dev/docs/
- Repository: https://github.com/ArenaX-Labs/rlmesh

## License

Licensed under either of Apache License, Version 2.0 or the MIT license, at your option. See [LICENSE-APACHE](https://github.com/ArenaX-Labs/rlmesh/blob/main/LICENSE-APACHE) and [LICENSE-MIT](https://github.com/ArenaX-Labs/rlmesh/blob/main/LICENSE-MIT).
