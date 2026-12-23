"""An evaluation loop and its env, written without rlmesh, to compare rlmesh with.

What the env observes, pays and says is a digest of its seed and of every action so far, and an
action is a digest of the observation that it answers. One value that is lost, moved, stale or
changed therefore changes the rest of its episode.
"""

from __future__ import annotations

import copy
import hashlib
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import gymnasium
import numpy as np
from gymnasium import spaces


def digest(*parts: object) -> int:
    text = repr(parts).encode()
    return int.from_bytes(hashlib.blake2b(text, digest_size=6).digest(), "little")


def draw(space: Any, *parts: object) -> Any:
    """The value of ``space`` that the parts decide."""
    space.seed(digest(*parts) % 2**31)
    return space.sample()


def fingerprint(space: Any, value: Any) -> Any:
    """``value`` as something to compare and to print; one that is not of ``space`` raises."""
    if isinstance(space, spaces.Dict):
        assert set(value) == set(space.spaces)
        return tuple(
            (key, fingerprint(child, value[key])) for key, child in space.items()
        )
    if isinstance(space, spaces.Tuple):
        assert len(value) == len(space.spaces)
        return tuple(map(fingerprint, space.spaces, value))
    if isinstance(space, spaces.Text):
        assert isinstance(value, str)
        return value
    array = np.asarray(value)
    assert array.shape == space.shape, (array.shape, space)
    if isinstance(space, spaces.Discrete):
        assert array.dtype.kind in "iu", (array.dtype, space)
        return int(array)
    assert array.dtype == space.dtype, (array.dtype, space)
    return array.tobytes()


def random_space(r: random.Random, *, action: bool, depth: int = 0) -> Any:
    roll = r.random()
    if depth < 2 and roll < 0.4:
        size = r.randint(1, 3)
        children = [
            random_space(r, action=action, depth=depth + 1) for _ in range(size)
        ]
        if roll < 0.25:
            return spaces.Tuple(children)
        names = r.sample(["b", "a", "z.y", "k 1"], size)
        return spaces.Dict(dict(zip(names, children, strict=True)))
    shape = r.choice([(), (1,), (2,), (3,), (2, 3), (1, 4)])
    leaves: list[Any] = [
        spaces.Box(-1.0, 1.0, shape, np.float32),
        spaces.Box(-np.inf, np.inf, shape, np.float64),
        spaces.Box(-7, 9, shape, np.int32),
        spaces.Box(0, 255, (4, 5, 3), np.uint8),
        spaces.Box(-(2**62), 2**62, shape, np.int64),
        spaces.Discrete(r.randint(2, 9), start=r.choice([0, -3, 5])),
        spaces.Discrete(2**60),
        spaces.MultiDiscrete([3, 5, 2]),
        spaces.MultiBinary(3),
    ]
    if not action:
        leaves.append(spaces.Text(8, min_length=0, charset="abé漢 {}\n"))
    return r.choice(leaves)


@dataclass(frozen=True)
class Step:
    observation: Any
    action: Any
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any]
    after: Any = None


@dataclass
class Episode:
    seed: int | None
    steps: list[Step] = field(default_factory=list[Step])
    reason: str | None = None

    @property
    def summary(self) -> tuple[Any, ...]:
        last = self.steps[-1] if self.steps else None
        total = 0.0
        for step in self.steps:  # sum() rounds in another way from Python 3.12 on
            total += step.reward
        success = last.info.get("is_success") if last else None
        return (
            self.seed,
            len(self.steps),
            total,
            last is not None and last.terminated,
            self.reason is not None or (last is not None and last.truncated),
            None if success is None else bool(success),
            self.reason,
        )


class DigestEnv(gymnasium.Env[Any, Any]):
    """Keeps every episode it was asked to play in ``episodes``."""

    def __init__(
        self,
        observation_space: Any,
        action_space: Any,
        *,
        salt: object = 0,
        longest: int = 9,
        reuses: bool = False,
        videos: Path | None = None,
    ) -> None:
        self.observation_space = copy.deepcopy(observation_space)
        self.action_space = copy.deepcopy(action_space)
        self.salt, self.longest, self.reuses = salt, longest, reuses
        self.videos = videos
        self.episodes: list[Episode] = []
        self.buffer: Any = None

    def reset(self, *, seed: int | None = None, options: Any = None) -> tuple[Any, Any]:
        key = f"unseeded {len(self.episodes)}" if seed is None else seed
        self.state = digest("reset", self.salt, key)
        self.length = 1 + self.state % self.longest
        self.episodes.append(Episode(seed))
        return self.observe(), {}

    def observe(self) -> Any:
        value = draw(self.observation_space, "observe", self.state)
        self.seen = fingerprint(self.observation_space, value)
        if self.reuses:
            value = self.buffer = _overwritten(self.buffer, value)
        return value

    def step(self, action: Any) -> tuple[Any, Any, bool, bool, Any]:
        episode, before = self.episodes[-1], self.seen
        taken = fingerprint(self.action_space, action)
        self.state = digest("step", self.state, taken)
        tick = len(episode.steps) + 1
        done = tick >= self.length
        terminated = done and self.state % 3 != 0
        truncated = done and self.state % 3 != 1
        number = [float, np.float32, np.float64, int][tick % 4]
        reward = number((self.state % 2001 - 1000) / 7)
        info: dict[str, Any] = {
            "tick": tick,
            "near": np.bool_(self.state % 2),
            "speed": np.arange(3) * (self.state % 7),
        }
        if done and self.state % 5:
            said = [bool, np.bool_, int, float][self.state % 4]
            info["is_success"] = said(self.state // 4 % 2)
        elif not done and self.state % 4 == 0:
            info["is_success"] = True  # only the last step's counts
        if self.videos is not None and tick == 1:
            video = self.videos / f"{episode.seed}.mp4"
            video.write_text(str(episode.seed))
            info["video_url"] = str(video)
        observation = self.observe()
        episode.steps.append(
            Step(
                before,
                taken,
                float(reward),
                terminated,
                truncated,
                plain_info(info),
                self.seen if done else None,
            )
        )
        return observation, reward, terminated, truncated, info


def _overwritten(buffer: Any, value: Any) -> Any:
    """``value`` in the arrays of ``buffer``, as an env returns it that reuses its memory."""
    if isinstance(value, dict):
        return {
            key: _overwritten(buffer and buffer[key], item)
            for key, item in value.items()
        }
    if isinstance(value, tuple):
        return tuple(map(_overwritten, buffer or [None] * len(value), value))
    if isinstance(value, np.ndarray) and buffer is not None:
        buffer[...] = value
        return buffer
    return value


def plain_info(info: dict[str, Any]) -> dict[str, Any]:
    numpy = (np.ndarray, np.generic)
    return {
        key: value.tolist() if isinstance(value, numpy) else value
        for key, value in info.items()
    }


def answers(action_space: Any, observation: Any, length: int) -> list[Any]:
    """What the model answers to the fingerprint of an observation: ``length`` actions."""
    return [draw(action_space, "act", observation, k) for k in range(length)]


#: The actions for the last of the observations, given all of them and all actions before it.
Policy = Callable[[Sequence[Any], Sequence[Any]], list[Any]]


def plain_episode(
    env: DigestEnv,
    seed: int | None,
    policy: Policy,
    *,
    cap: int | None = None,
    replan_every: int = 1,
    latency: int = 0,
    ends: Callable[[int | None, int], str | None] = lambda seed, tick: None,
) -> Episode:
    """One episode. ``ends`` may name a reason to end it, before the first tick and after each.

    A chunk is computed from the observation ``latency`` ticks before it starts, but never from one
    that the chunk before it has not started on yet, and skips the actions meant for those ticks.
    """
    observation, _ = env.reset(seed=seed)
    observations, actions = [copy.deepcopy(observation)], list[Any]()
    chunk, started = list[Any](), 0
    episode = env.episodes[-1]
    episode.reason = ends(seed, 0)
    while episode.reason is None:
        tick = len(actions)
        if not chunk:
            seen = max(tick - latency, started)
            offered = policy(observations[: seen + 1], actions[:seen])
            late = tick - seen if len(offered) > 1 else 0
            chunk, started = offered[late : late + replan_every], tick
        actions.append(chunk.pop(0))
        observation, _, terminated, truncated, _ = env.step(actions[-1])
        observations.append(copy.deepcopy(observation))
        if terminated or truncated:
            break
        if len(actions) == cap:
            episode.steps[-1] = replace(
                episode.steps[-1], truncated=True, after=env.seen
            )
            break
        episode.reason = ends(seed, len(actions))
    return episode


def plain_vector(
    envs: Sequence[DigestEnv], policy: Policy, episodes: int
) -> list[Episode]:
    """The first ``episodes`` of lanes that each restart on the tick after an end."""
    played: list[tuple[int, int, Episode]] = []
    for lane, env in enumerate(envs):
        start = 0
        for _ in range(episodes):
            episode = plain_episode(env, None, policy)
            played.append((start, lane, episode))
            start += len(episode.steps) + 1
    played.sort(key=lambda one: one[:2])
    return [episode for _, _, episode in played[:episodes]]
