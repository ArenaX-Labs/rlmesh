<div align="center">

<img src="docs/assets/brand-mark.svg" alt="RLMesh" width="96" height="96">

<h3>RLMesh</h3>

A rollout runtime for any model and any environment.

[Documentation](https://rlmesh.dev/docs/) · [Examples](#examples) · [Install](#install) · [Contributing](CONTRIBUTING.md)

</div>

## About

RLMesh is a rollout runtime that runs any model against any environment, across processes, languages and machines. Use it inside one stack, or to evaluate against an external model, another team's environment or an older version of your own simulator, each on its own stack.

RLMesh is built for physical AI first and works with any Gymnasium environment. A remote environment is a `gymnasium.Env`, so Gymnasium wrappers and Stable-Baselines3 work on it.

> **0.2 is a pre-release.** Install it with `pip install --pre`. A plain `pip install rlmesh` gives 0.1, which cannot talk to 0.2. 0.1 is maintained on the [`release/0.1`](https://github.com/ArenaX-Labs/rlmesh/tree/release/0.1) branch. To move a 0.1 project, see [Upgrading from 0.1](https://rlmesh.dev/docs/start/upgrading/).

## Install

```bash
pip install --pre "rlmesh[gymnasium,numpy]"
```

Python is the stable, published package. [Rust](https://rlmesh.dev/docs/languages/rust/) is in Preview, and [C](https://rlmesh.dev/docs/languages/c/) and [C++](https://rlmesh.dev/docs/languages/cpp/) are Experimental. All three build from this repository. [Real-time robot sessions](https://rlmesh.dev/docs/robots/realtime/) and the [Unreal](integrations/unreal/RLMesh), [Unity](integrations/unity) and [ESP32](integrations/esp32) integrations are in progress and not yet validated.

## Quickstart

Serve an environment at an address:

```python
import gymnasium as gym
import rlmesh

rlmesh.EnvServer(gym.make("CartPole-v1"), "127.0.0.1:5555/cartpole").serve()
```

Run against it from another process:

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

## Features

| Feature                                                                        | What it does                                                                                                                                                                                 |
| ------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [Adapters](https://rlmesh.dev/docs/guides/adapters/)                           | A model declares one spec, and an environment tags its fields by role, such as cameras, instructions and joint actions. RLMesh maps one onto the other, with no adapter written per pairing. |
| [Evaluation](https://rlmesh.dev/docs/guides/evaluation/)                       | `model.run()` scores a model over whole episodes, seeded so runs repeat.                                                                                                                     |
| [Batched models](https://rlmesh.dev/docs/guides/models/#batch-across-sessions) | A served model batches inference across every environment it answers, so one GPU serves many.                                                                                                |
| [Sandboxes](https://rlmesh.dev/docs/guides/sandboxed-environments/)            | Run an environment from a container image, its dependencies kept out of your process. Experimental.                                                                                          |
| [Real-time robots](https://rlmesh.dev/docs/robots/realtime/)                   | Controllers and robots on one clock, recorded to MCAP and exported as LeRobot datasets. Experimental.                                                                                        |
| [Managed RLMesh](https://rlmesh.dev/docs/managed/)                             | Run models against environments on managed clusters and compare the results.                                                                                                                 |

## Examples

| Example                                                                                                | What it shows                                                              |
| ------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------- |
| [Stack conflict](https://github.com/ArenaX-Labs/rlmesh-examples/tree/main/python/stack-conflict)       | A model and an environment on Python stacks that cannot be merged          |
| [VLA adapters](https://github.com/ArenaX-Labs/rlmesh-examples/tree/main/python/vla-adapters)           | Four VLAs against three environments, no hand-written adapters             |
| [LIBERO](https://github.com/ArenaX-Labs/rlmesh-examples/tree/main/python/libero)                       | A manipulation benchmark that is not Gymnasium                             |
| [Isaac Sim](https://github.com/ArenaX-Labs/rlmesh-examples/tree/main/python/isaacsim/ur10e-pick-place) | Pick and place with a model that uses other conventions than the simulator |
| [Project Chrono](https://github.com/ArenaX-Labs/rlmesh-examples/tree/main/cpp/chrono)                  | A C++ simulator driven by a Python model                                   |
| [LLM agent](https://github.com/ArenaX-Labs/rlmesh-examples/tree/main/python/llm-agent)                 | An LLM playing Wordle and other text environments                          |

More in [rlmesh-examples](https://github.com/ArenaX-Labs/rlmesh-examples).

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md).

## License

MIT or Apache-2.0, your pick. JPEG encoding is based in part on the work of the Independent JPEG Group.
