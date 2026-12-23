# RLMesh

RLMesh is a rollout runtime that runs any model against any environment, across processes, languages and machines. Use it inside one stack, or to evaluate against an external model, another team's environment or an older version of your own simulator, each on its own stack.

RLMesh is built for physical AI first and works with any Gymnasium environment. A remote environment is a `gymnasium.Env`, so Gymnasium wrappers and Stable-Baselines3 work on it.

> **0.2 is a pre-release.** Install it with `pip install --pre rlmesh`, or pin `rlmesh==0.2.0a8`. A plain `pip install rlmesh` gives 0.1, which cannot talk to 0.2. To move a 0.1 project, see [Upgrading from 0.1](https://rlmesh.dev/docs/start/upgrading/).

## Quickstart

```bash
pip install --pre "rlmesh[gymnasium,numpy]"
```

Serve an environment in one process:

```python
import gymnasium as gym
import rlmesh

rlmesh.EnvServer(gym.make("CartPole-v1"), "127.0.0.1:5555/cartpole").serve()
```

Drive it from another process on the same machine:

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

From another machine or a container, use the full address that `EnvServer.address` reports. It carries a key after `#` that the server makes when it starts. The [install page](https://rlmesh.dev/docs/start/install/) lists the other extras.

## Links

- Documentation: https://rlmesh.dev/docs/
- Robots and real-time sessions: https://rlmesh.dev/docs/robots/realtime/
- Examples: https://github.com/ArenaX-Labs/rlmesh-examples
- Repository: https://github.com/ArenaX-Labs/rlmesh
- Issues: https://github.com/ArenaX-Labs/rlmesh/issues
- Default contact: research@competesai.com

## License

Licensed under either of Apache License, Version 2.0 or the MIT license, at your option. See [LICENSE-APACHE](https://github.com/ArenaX-Labs/rlmesh/blob/main/python/LICENSE-APACHE) and [LICENSE-MIT](https://github.com/ArenaX-Labs/rlmesh/blob/main/python/LICENSE-MIT).

Python wheels also include third-party notices in [THIRD_PARTY_NOTICES.md](https://github.com/ArenaX-Labs/rlmesh/blob/main/python/THIRD_PARTY_NOTICES.md).
