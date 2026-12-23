"""The env step between two Python processes, for `mise run bench`. Each role prints one JSON line.

    env_step.py list
    env_step.py serve <workload> [--warmup N --steps N]     prints the address, serves until stdin closes
    env_step.py drive <workload> <address> [--warmup N --steps N]

Allocations are counted only with `count_allocations.c` preloaded, otherwise they read -1, and they
include Python's own small objects only with PYTHONMALLOC=malloc.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from typing import Any

import gymnasium as gym
import numpy as np
import rlmesh
import rlmesh.numpy

IMAGE_SIZES = [
    (8, 8),
    (64, 64),
    (128, 128),
    (224, 224),
    (256, 256),
    (480, 640),
    (720, 1280),
    (1080, 1920),
]
LANES = 16
RUN = 10


def _counter(name: str) -> Any:
    try:
        count = getattr(ctypes.CDLL(None), name)
    except AttributeError:
        return lambda: -1
    count.restype = ctypes.c_uint64
    return count


_bytes = _counter("rlmesh_allocated_bytes")
_blocks = _counter("rlmesh_allocated_blocks")


COUNTING = _bytes() >= 0


def spent() -> tuple[int, int, int]:
    """Bytes and blocks this process has allocated, and its CPU time in ns, every thread included."""
    return _bytes(), _blocks(), time.process_time_ns()


def typical(steps: list[tuple[int, int, int]]) -> tuple[int, int, int]:
    """The window cut into disjoint runs of RUN steps: the lower median run's spend, per step.

    A cost every N steps shows in full at N = 1, at its average rate up to N = RUN, by phase below
    2 * RUN, and not at all from there up, since then no more than half the runs hold it.
    """
    runs = [steps[i : i + RUN] for i in range(0, len(steps) - RUN + 1, RUN)]
    b, n, cpu = (
        sorted(sum(step[k] for step in run) // RUN for run in runs)[
            (len(runs) - 1) // 2
        ]
        for k in range(3)
    )
    return (b, n, cpu) if COUNTING else (-1, -1, cpu)


def _since(
    now: tuple[int, int, int], then: tuple[int, int, int]
) -> tuple[int, int, int]:
    return now[0] - then[0], now[1] - then[1], now[2] - then[2]


def _image_space(shape: tuple[int, ...]) -> gym.spaces.Box:
    return gym.spaces.Box(0, 255, shape, np.uint8)


def _frame(shape: tuple[int, ...], seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def _arm() -> tuple[gym.spaces.Box, np.ndarray]:
    return gym.spaces.Box(-1, 1, (7,), np.float32), np.zeros(7, np.float32)


def workloads() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {
        "small": {
            "observation_space": gym.spaces.Box(-np.inf, np.inf, (4,), np.float32),
            "action_space": gym.spaces.Discrete(2),
            "observation": np.array([0.1, -0.2, 0.3, -0.4], np.float32),
            "action": 0,
        }
    }
    for h, w in IMAGE_SIZES:
        out[f"image_{w}x{h}"] = {
            "observation_space": _image_space((h, w, 3)),
            "action_space": gym.spaces.Discrete(2),
            "observation": _frame((h, w, 3), 0),
            "action": 0,
        }
    for count, h, w in [(2, 256, 256), (4, 480, 512)]:
        keys = [f"camera_{i}" for i in range(count)]
        space, action = _arm()
        out[f"cameras_{count}x{w}x{h}"] = {
            "observation_space": gym.spaces.Dict(
                {k: _image_space((h, w, 3)) for k in keys}
            ),
            "action_space": space,
            "observation": {k: _frame((h, w, 3), i) for i, k in enumerate(keys)},
            "action": action,
        }
    space, _ = _arm()
    out[f"vector_{LANES}x64"] = {
        "observation_space": gym.spaces.Box(-np.inf, np.inf, (64,), np.float32),
        "action_space": space,
        "observation": (np.arange(LANES * 64, dtype=np.float32) * 0.01).reshape(
            LANES, 64
        ),
        "action": np.zeros((LANES, 7), np.float32),
        "lanes": LANES,
    }
    for spec in out.values():
        spec.setdefault("lanes", 1)
        obs = spec["observation"]
        spec["payload"] = (
            sum(v.nbytes for v in obs.values()) if isinstance(obs, dict) else obs.nbytes
        )
    return out


class Window:
    """Measures each of the server's steps `start..stop`; step `stop` returns them in its info."""

    def __init__(self, start: int, steps: int) -> None:
        self.start, self.stop, self.seen = start, start + steps, 0
        self.last = spent()
        self.steps: list[tuple[int, int, int]] = []

    def tick(self) -> dict[str, Any]:
        self.seen += 1
        if self.start <= self.seen <= self.stop:
            now = spent()
            if self.seen > self.start:
                self.steps.append(_since(now, self.last))
            self.last = now
        if self.seen == self.stop:
            b, n, cpu = typical(self.steps)
            return {"server_bytes": b, "server_blocks": n, "server_cpu_ns": cpu}
        return {}


class Single(gym.Env):  # type: ignore[misc]
    def __init__(self, spec: dict[str, Any], window: Window) -> None:
        self.observation_space = spec["observation_space"]
        self.action_space = spec["action_space"]
        self.observation = spec["observation"]
        self.window = window

    def reset(self, *, seed: Any = None, options: Any = None) -> Any:
        return self.observation, {}

    def step(self, action: Any) -> Any:
        return self.observation, 0.0, False, False, self.window.tick()


class Lanes(gym.vector.VectorEnv):  # type: ignore[misc]
    metadata = {"autoreset_mode": gym.vector.AutoresetMode.NEXT_STEP}

    def __init__(self, spec: dict[str, Any], window: Window) -> None:
        self.num_envs = spec["lanes"]
        self.single_observation_space = spec["observation_space"]
        self.single_action_space = spec["action_space"]
        self.observation_space = gym.vector.utils.batch_space(
            self.single_observation_space, self.num_envs
        )
        self.action_space = gym.vector.utils.batch_space(
            self.single_action_space, self.num_envs
        )
        self.observation = spec["observation"]
        self.window = window
        self.rewards = np.zeros(self.num_envs)
        self.done = np.zeros(self.num_envs, bool)

    def reset(self, *, seed: Any = None, options: Any = None) -> Any:
        return self.observation, {}

    def step(self, actions: Any) -> Any:
        return self.observation, self.rewards, self.done, self.done, self.window.tick()


def serve(args: argparse.Namespace) -> None:
    spec = workloads()[args.workload]
    window = Window(args.warmup + 1, args.steps)
    env = Lanes(spec, window) if spec["lanes"] > 1 else Single(spec, window)
    server = rlmesh.EnvServer(env, ":0/bench")
    server.start()
    print(server.address, flush=True)
    sys.stdin.read(1)
    server.shutdown()


def drive(args: argparse.Namespace) -> None:
    spec = workloads()[args.workload]
    cls = rlmesh.numpy.RemoteVectorEnv if spec["lanes"] > 1 else rlmesh.numpy.RemoteEnv
    env = cls(args.address)
    env.reset(seed=0)
    action = spec["action"]
    for _ in range(args.warmup):
        env.step(action)
    times, steps = [], []
    for _ in range(args.steps):
        before = spent()
        started = time.perf_counter_ns()
        env.step(action)
        times.append(time.perf_counter_ns() - started)
        steps.append(_since(spent(), before))
    info = env.step(action)[4]
    env.close()
    client = typical(steps)
    a = np.sort(np.array(times))
    print(
        json.dumps(
            {
                "layer": "python",
                "workload": args.workload,
                "payload": spec["payload"],
                "steps": args.steps,
                "p50_ns": int(np.percentile(a, 50)),
                "p95_ns": int(np.percentile(a, 95)),
                "p99_ns": int(np.percentile(a, 99)),
                "min_ns": int(a[0]),
                "client_bytes": client[0],
                "client_blocks": client[1],
                "client_cpu_ns": client[2],
                "server_bytes": int(info["server_bytes"]),
                "server_blocks": int(info["server_blocks"]),
                "server_cpu_ns": int(info["server_cpu_ns"]),
            }
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=["list", "serve", "drive"])
    parser.add_argument("workload", nargs="?")
    parser.add_argument("address", nargs="?")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--steps", type=int, default=400)
    args = parser.parse_args()
    if args.role == "list":
        for name, spec in workloads().items():
            print(name, spec["payload"])
    elif args.role == "serve":
        serve(args)
    else:
        drive(args)


if __name__ == "__main__":
    main()
