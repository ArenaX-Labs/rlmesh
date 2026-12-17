# rlmesh

**The Rust API of RLMesh, a rollout runtime for any model and any environment.**

RLMesh runs any model against any environment, across processes, languages and machines. Use it inside one stack, or to evaluate against an external model, another team's environment or an older version of your own simulator, each on its own stack.

From Rust you can:

- Serve a simulator or robot stack written in Rust, or wrapping C and C++, as an environment that Python models drive.
- Run a Rust model against environments served from Python, C++ or Unreal.
- Do both in one process, with the same nouns the Python package uses: `Env`, `EnvServer`, `RemoteEnv`, `Model`, `run` and `bind`.

This crate is **Preview**. It may still change in a `0.x` minor release, and every breaking change comes with a migration note in the [changelog](https://github.com/ArenaX-Labs/rlmesh/blob/main/CHANGELOG.md). For anything long-lived, build on the Python package.

## Install

The 0.2 pre-releases do not publish this crate to crates.io. Depend on this repository at a tag from the [releases page](https://github.com/ArenaX-Labs/rlmesh/releases):

```toml
[dependencies]
rlmesh = { git = "https://github.com/ArenaX-Labs/rlmesh", tag = "<release tag>" }
```

The build generates protobuf messages, so it needs `protoc` on `PATH` (`apt install protobuf-compiler` or `brew install protobuf`). The minimum Rust version is 1.99.

## Serve an environment

An environment implements `Env` in Gymnasium's shape: spaces, `reset` and `step`. This one counts to three, from [`examples/serve_env.rs`](https://github.com/ArenaX-Labs/rlmesh/blob/main/crates/rlmesh/examples/serve_env.rs):

```rust,no_run
use rlmesh::prelude::*;
use rlmesh::spaces::{Discrete, DiscreteOptions};
use rlmesh::{EnvServer, EnvServerOptions};

struct CounterEnv {
    step: i64,
}

impl Env for CounterEnv {
    fn observation_space(&self) -> Space {
        Discrete::new(5, DiscreteOptions::default()).unwrap().into()
    }

    fn action_space(&self) -> Space {
        Discrete::new(2, DiscreteOptions::default()).unwrap().into()
    }

    fn reset(
        &mut self,
        _seed: Option<i64>,
        _options: Option<&InfoDict>,
    ) -> rlmesh::Result<(Value, InfoDict)> {
        self.step = 0;
        Ok((Value::Int(0), InfoDict::new()))
    }

    fn step(&mut self, _action: Option<Value>) -> rlmesh::Result<(Value, f64, bool, bool, InfoDict)> {
        self.step += 1;
        Ok((Value::Int(self.step % 5), 1.0, self.step >= 3, false, InfoDict::new()))
    }
}

fn main() -> rlmesh::Result<()> {
    let server = EnvServer::new(
        CounterEnv { step: 0 },
        EnvServerOptions {
            address: Some("127.0.0.1:5555/counter".to_string()),
            ..Default::default()
        },
    )?;
    println!("serving on {}", server.address());
    server.serve()
}
```

## Drive it from Python

The Python package drives a Rust environment as it drives any other, with no Rust on its side:

```python
from rlmesh.numpy import RemoteEnv

env = RemoteEnv("127.0.0.1:5555/counter")
obs, info = env.reset(seed=0)

done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    done = terminated or truncated

env.close()
```

From another machine or a container, use the full address that `server.address()` prints.

## Run a model

A model implements `Policy` and runs episodes against an environment at an address, from [`examples/run_model.rs`](https://github.com/ArenaX-Labs/rlmesh/blob/main/crates/rlmesh/examples/run_model.rs):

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
    let model = Model::new(ConstantPolicy, ModelOptions::default())?;
    let result = model.run(
        "127.0.0.1:5555/counter",
        RunOptions {
            episodes: Some(3),
            ..Default::default()
        },
    )?;
    model.close()?;
    println!("{} episodes, {} steps", result.num_episodes(), result.total_steps());
    Ok(())
}
```

From a checkout, run both examples, each in its own terminal:

```bash
cargo run -p rlmesh --example serve_env
cargo run -p rlmesh --example run_model
```

## What is in the crate

| Item                                          | What it does                                                                 |
| --------------------------------------------- | ---------------------------------------------------------------------------- |
| `Env`, `VectorEnv`, `EnvFactory`, `EnvServer` | Write an environment and serve it at an address                              |
| `RemoteEnv`, `RemoteVectorEnv`                | Step an environment that another process serves                              |
| `Policy`, `Model`, `run`, `bind`              | Write a model, and run it over whole episodes or step it yourself            |
| `spaces`, `Value`, `Tensor`                   | The spaces and values that cross the wire                                    |
| `adapters`                                    | Map an environment's fields onto a model's inputs and outputs                |
| `recorder`                                    | Record runs as portable evaluation bundles                                   |
| `realtime`                                    | Real-time controllers and robots on either clock. **Experimental**           |
| `View`                                        | A live viewer for a running environment, behind the default `viewer` feature |

`rlmesh::binding` and `rlmesh::lockstep` are hidden plumbing with no compatibility promise. The other `rlmesh-*` crates are internal.

## Links

- Rust guide: https://rlmesh.dev/docs/languages/rust/
- API reference: https://rlmesh.dev/api/rust/
- Documentation: https://rlmesh.dev/docs/
- Examples: https://github.com/ArenaX-Labs/rlmesh-examples
- Repository: https://github.com/ArenaX-Labs/rlmesh

## License

Licensed under either of Apache License, Version 2.0 or the MIT license, at your option. See [LICENSE-APACHE](https://github.com/ArenaX-Labs/rlmesh/blob/main/LICENSE-APACHE) and [LICENSE-MIT](https://github.com/ArenaX-Labs/rlmesh/blob/main/LICENSE-MIT).
