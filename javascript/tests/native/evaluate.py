"""The Python side of the evaluation tests: a mode, then an address. See `_main`."""

import json
import sys
from typing import ClassVar

import numpy as np
import rlmesh
from rlmesh import adapters, spaces
from rlmesh.numpy import Model, RemoteEnv

SEEDS = [3, 5, 8]


class _Drift:
    """A point that a push moves, from a start its seed decides."""

    observation_space = spaces.Dict(
        {
            "at": spaces.Box(-100, 100, (2,)),
            "view": spaces.Box(0, 255, (2, 3, 3), "uint8"),
        }
    )
    action_space = spaces.Box(-1, 1, (2,))
    metadata: ClassVar = {}

    def observe(self):
        view = np.arange(18, dtype=np.uint8).reshape(2, 3, 3) + int(self.steps)
        return {"at": self.at.copy(), "view": view}

    def reset(self, *, seed=None, options=None):
        self.at = np.array([seed, -seed], np.float32)
        self.steps = 0
        return self.observe(), {}

    def step(self, action):
        self.at += np.asarray(action, np.float32) * 0.7
        self.steps += 1
        near = float(np.abs(self.at).sum())
        return self.observe(), -near, near < 1, self.steps == 12, {"success": near < 1}

    def close(self):
        pass


class _Choose:
    """Choices of other dtypes than the usual int64: repeat the one you see."""

    observation_space = spaces.Dict({"which": spaces.Discrete(5, dtype="int32")})
    action_space = spaces.Discrete(5, dtype="uint8")
    metadata: ClassVar = {}

    def reset(self, *, seed=None, options=None):
        self.which = seed % 5
        return {"which": self.which}, {}

    def step(self, action):
        right = action == self.which
        self.which = (self.which + 1) % 5
        return {"which": self.which}, float(right), False, not right, {"success": right}

    def close(self):
        pass


TAGS = adapters.EnvTags(
    observation={
        "at": adapters.StateTag("proprio/joint_pos"),
        "view": adapters.ImageTag("image/primary"),
    },
    action=adapters.Action(adapters.Actuator("action/joint_vel", dim=2)),
)


def _push(observation):
    return np.clip(-observation["at"] / 2, -1, 1).astype(np.float32)


def _report(result):
    print(
        json.dumps([[e.seed, e.steps, e.reward, e.success] for e in result.episodes]),
        flush=True,
    )


def _main(what, address):
    if what == "serve":
        server = rlmesh.EnvServer(_Drift(), address, tags=TAGS)
        print(server.address, flush=True)
        server.serve()
    elif what == "choose":
        server = rlmesh.EnvServer(_Choose(), address)
        print(server.address, flush=True)
        server.serve()
    elif what == "run":
        _report(Model(_push, spec=rlmesh.NO_ADAPTER).run(address, seeds=SEEDS))
    elif what == "ask":
        _report(Model(address).run(adapters.tag(_Drift(), TAGS), seeds=SEEDS))
    elif what == "step":
        env = RemoteEnv(address)
        first, _ = env.reset(seed=4)
        ones = np.ones(env.action_space.shape, env.action_space.dtype)
        second, reward, terminated, truncated, info = env.step(ones)
        try:
            env.step(-ones)
        except Exception as error:
            failure = [type(error).__name__, str(error)]
        print(
            json.dumps(
                [first, second, reward, terminated, truncated, dict(info), failure],
                default=_plain,
            )
        )


def _plain(value):
    if isinstance(value, np.ndarray):
        return [str(value.dtype), list(value.shape), value.tolist()]
    return value.item()


_main(*sys.argv[1:])
