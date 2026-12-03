<div align="center">

<img src="docs/assets/brand-mark.svg" alt="RLMesh" width="96" height="96">

# RLMesh

**Plug any model into any Gymnasium environment, locally or over the network.**

[![CI](https://github.com/ArenaX-Labs/rlmesh/actions/workflows/ci.yml/badge.svg)](https://github.com/ArenaX-Labs/rlmesh/actions/workflows/ci.yml) [![PyPI](https://img.shields.io/pypi/v/rlmesh.svg)](https://pypi.org/project/rlmesh/) [![crates.io](https://img.shields.io/crates/v/rlmesh.svg)](https://crates.io/crates/rlmesh) [![Docs](https://img.shields.io/badge/docs-rlmesh.dev-blue.svg)](https://rlmesh.dev/docs/)

</div>

RLMesh connects models to environments and robots, on one machine or over the network. You serve an environment in one process and drive it from another with the same `reset` and `step` calls Gymnasium uses.

> **0.2 is a pre-release.** Install it with `pip install --pre`. A plain `pip install rlmesh` gives 0.1, which cannot talk to 0.2. 0.1 is maintained on the [`release/0.1`](https://github.com/ArenaX-Labs/rlmesh/tree/release/0.1) branch. To move a 0.1 project, see [Upgrading from 0.1](https://rlmesh.dev/docs/start/upgrading/).

## Install

```bash
pip install --pre "rlmesh[gymnasium,numpy]"
```

The 0.2 pre-releases publish only the Python package. Rust, C and C++ build from this repository. To build the Python package from `main`, see [installing from source](docs/local-dev.md#install-from-source).

## Quickstart

Serve an env at an address:

```python
import gymnasium as gym
import rlmesh

rlmesh.EnvServer(gym.make("CartPole-v1"), "127.0.0.1:5555/cartpole").serve()
```

Use it from another process:

```python
from rlmesh.numpy import RemoteEnv

env = RemoteEnv("127.0.0.1:5555/cartpole")
obs, info = env.reset(seed=0)

done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    done = terminated or truncated

env.close()
```

On one machine the address is all you need. From another machine or a container, use the full address that `EnvServer.address` reports. It carries a key after `#` that the server makes when it starts.

More in [`examples/python`](examples/python).

## Docs

- [Documentation](https://rlmesh.dev/docs/)
- [Robots and real-time sessions](https://rlmesh.dev/docs/robots/realtime/) (Experimental)
- [Rust](https://rlmesh.dev/docs/languages/rust/), [C](https://rlmesh.dev/docs/languages/c/) and [C++](https://rlmesh.dev/docs/languages/cpp/)
- [Examples](https://rlmesh.dev/docs/examples/)
- [Compatibility](https://rlmesh.dev/docs/releases/compatibility/)

## Integrations

- [Unreal Engine](integrations/unreal/RLMesh): serve actors as RLMesh environments.
- [Unity](integrations/unity): Experimental `com.rlmesh.unity` package with main-thread callbacks and reload preflight. Unity support is not yet verified on IL2CPP.
- [ESP32](integrations/esp32): `RLMesh`, an ESP32 on Wi-Fi as an RLMesh robot: one Arduino library, provisioned over USB, joining your host on its own. Built from source for now.
- [Arduino](integrations/arduino): `RLMeshTether`, the board side of a USB tether for boards without a network (Nano, Uno, Mega, UNO R4). Unreleased: the computer side is not in this release.

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md), [local development](docs/local-dev.md) and [testing](docs/testing.md).

## License

MIT or Apache-2.0, your pick. JPEG encoding is based in part on the work of the Independent JPEG Group.
