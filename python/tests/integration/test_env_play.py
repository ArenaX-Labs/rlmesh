"""A run plays a served env's ticks in chunks only where no hook can tell the difference."""

from __future__ import annotations

from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
import pytest
import rlmesh
from rlmesh.numpy import Model

EPISODE = 40
SEEDS = [5, 9, 2]


class Counter(gym.Env[np.ndarray, np.ndarray]):
    """Its render is its step count, so a frame shows which tick the env is on."""

    metadata: ClassVar[dict[str, Any]] = {"render_modes": ["rgb_array"]}
    render_mode = "rgb_array"

    def __init__(self) -> None:
        self.observation_space = gym.spaces.Box(-1e9, 1e9, (2,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
        self.steps = 0
        self.seed = 0
        self.resets = 0
        self.total = 0.0

    def reset(self, *, seed: int | None = None, options: Any = None) -> Any:
        super().reset(seed=seed)
        bonus = float((options or {}).get("bonus", 0.0))
        self.steps, self.seed, self.total = 0, seed or 0, bonus
        self.resets += 1
        return self._obs(), {}

    def step(self, action: Any) -> Any:
        self.steps += 1
        self.total += float(np.asarray(action).sum())
        reward = self.total * self.steps
        return self._obs(), reward, False, self.steps >= EPISODE + self.seed, {}

    def render(self) -> Any:
        return np.full((4, 4, 3), self.steps % 256, np.uint8)

    def _obs(self) -> np.ndarray:
        return np.array([self.steps, self.total], np.float32)


class Steering(Model):
    native_chunk = 16

    def reset_options(self, episode: Any) -> Any:
        return {"bonus": float(episode["seed"] or 0) / 10.0}

    def predict_chunk(self, observation: Any) -> Any:
        seen = float(np.asarray(observation)[0])
        return np.array([[((seen + k) % 5) / 10.0] for k in range(16)], np.float32)


class Reads(rlmesh.RunHooks):
    """Logs every tick in order; with `env`, reads the live env and its render at each one; with
    `end`, ends the episode of that index at that step."""

    def __init__(self, env: Counter | None = None, end: tuple[int, int] | None = None):
        self.env, self.end = env, end
        self.shifts = False
        self.log: list[tuple[Any, ...]] = []
        self.ahead: list[tuple[int, int, int]] = []

    def on_episode_start(self, *, episode: int, seed: int | None) -> None:
        self.log.append(("reset", episode, seed))

    def transform_observation(
        self, observation: Any, *, episode: int, step: int
    ) -> Any | None:
        if not self.shifts:
            return None
        self.log.append(("shown", episode, step, np.asarray(observation).tolist()))
        return np.asarray(observation) + np.float32(0.25)

    def on_step(self, event: Any) -> None:
        self.log.append(
            (
                event.episode,
                event.seed,
                event.step,
                event.observation.tolist(),
                event.action.tolist(),
                event.reward,
                event.truncated,
            )
        )
        if self.env is not None:
            frame = int(self.env.render()[0, 0, 0])
            if self.env.steps != event.step + 1 or frame != event.step + 1:
                self.ahead.append((event.step, self.env.steps, frame))
        if self.end == (event.episode, event.step):
            raise rlmesh.EndEpisode("seen enough")


def _transport(result: Any) -> tuple[bool, Any]:
    played = any(
        row.op == "env.play" and row.metric == "rpc.total" for row in result.telemetry
    )
    return played, result.clock.transport


def _run(env: Any, hooks: Any, monkeypatch: pytest.MonkeyPatch, plays: bool) -> Any:
    monkeypatch.setenv("RLMESH_ENV_PLAY", "1" if plays else "0")
    return Steering().run(
        env, seeds=SEEDS, clock=rlmesh.Clock.stepped(replan_every=16), hooks=hooks
    )


def test_a_local_env_with_a_hook_never_plays_ahead_of_the_tick_the_hook_is_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = Counter()
    hooks = Reads(env)
    result = _run(env, hooks, monkeypatch, plays=True)
    assert result.num_episodes == len(SEEDS)
    assert hooks.ahead == [], "the env was on a later tick than the hook"
    played, transport = _transport(result)
    assert not played
    assert (transport.kind, transport.reason) == ("per_tick", "reaches_env")
    assert (transport.plays, transport.stepped_ticks) == (0, result.total_steps)


@pytest.mark.filterwarnings("ignore:replan_every=4 was requested")
def test_a_model_with_no_predict_chunk_reports_a_run_stepped_tick_by_tick() -> None:
    model = Model(lambda observation: np.zeros(1, np.float32))
    result = model.run(
        Counter(), seeds=SEEDS, clock=rlmesh.Clock.stepped(replan_every=4)
    )
    assert result.clock.replan_every == 1, result.clock.note
    transport = result.clock.transport
    assert (transport.kind, transport.reason) == ("per_tick", "replans_every_tick")
    assert (transport.plays, transport.stepped_ticks) == (0, result.total_steps)


def test_a_local_env_with_nothing_watching_may_play(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _run(Counter(), None, monkeypatch, plays=True)
    played, transport = _transport(result)
    assert played and transport.kind == "plays", transport
    assert transport.plays > 0
    assert transport.played_ticks + transport.stepped_ticks == result.total_steps


def test_a_hook_sees_the_same_run_both_ways_over_a_served_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ran = []
    for plays in (False, True):
        env = Counter()
        server = rlmesh.EnvServer(env, ":0/counter")
        server.start()
        try:
            hooks = Reads(end=(1, 7))
            hooks.shifts = True
            result = _run(server.address, hooks, monkeypatch, plays)
        finally:
            server.shutdown()
        played, transport = _transport(result)
        assert played == plays, transport
        assert env.resets == len(SEEDS)
        episodes = [
            (e.index, e.seed, e.steps, e.reward, e.truncated, e.end_reason)
            for e in result.episodes
        ]
        ran.append((episodes, hooks.log))
    assert ran[1][0] == ran[0][0], "the same episodes"
    assert ran[1][1] == ran[0][1], "the hook saw the same ticks in the same order"
    assert ran[0][0][1][2] == 8 and ran[0][0][1][5] == "seen enough"
    assert any(entry[0] == "shown" for entry in ran[0][1]), "the transform ran"
    first = next(entry for entry in ran[0][1] if entry[0] == "shown")
    assert first[3][1] == SEEDS[0] / 10.0, "the model's reset options reached the env"
