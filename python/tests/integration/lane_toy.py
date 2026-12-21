"""An environment whose step holds the interpreter lock, served by the lane tests."""

from __future__ import annotations

import os
import time
from typing import Any

import numpy as np
import rlmesh


class JammedError(Exception):
    pass


class Busy:
    def __init__(self, work: int) -> None:
        from rlmesh import spaces

        self.observation_space = spaces.Box(0.0, 1.0, shape=(2,), dtype="float32")
        self.action_space = spaces.Discrete(5)
        self.metadata = {"render_fps": 4}
        self.render_mode = "rgb_array"
        self.work = work
        self.steps = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[Any, dict[str, object]]:
        self.steps = 0
        return np.zeros(2, dtype=np.float32), {
            "seed": seed,
            "options": dict(options or {}),
            "pid": os.getpid(),
        }

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, object]]:
        if int(action) == 2:
            raise ValueError("action 2 is refused")
        if int(action) == 3:
            raise JammedError("the gripper is jammed")
        if int(action) == 4:
            raise rlmesh.RecoverableEnvironmentException("solver hiccup")
        started = time.monotonic()
        sum(range(self.work))
        self.steps += 1
        info = {
            "pid": os.getpid(),
            "started": started,
            "ended": time.monotonic(),
            "pair": (1, 2),
        }
        return np.zeros(2, dtype=np.float32), 1.0, False, self.steps >= 3, info

    def render(self) -> Any:
        return np.full((2, 2, 3), 7, dtype=np.uint8)

    def close(self) -> None:
        return None


class Factory(rlmesh.EnvFactory):
    reset_options = ("trial_index",)

    def prepare(self) -> None:
        log = os.environ.get("LANE_TOY_PREPARE_LOG")
        if log:
            started = time.monotonic()
            time.sleep(0.2)
            with open(log, "a", encoding="utf-8") as out:
                out.write(f"{os.getpid()} {started} {time.monotonic()}\n")

    def make(self, work: int = 3_000_000, fail: bool = False) -> Busy:
        if fail:
            raise RuntimeError("make was told to fail")
        return Busy(work)


class Filmed(Busy):
    """Its frame is its seed, its step and its last action."""

    def __init__(self) -> None:
        super().__init__(0)
        self.shown = (0, 0, 0)

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[Any, dict[str, object]]:
        self.shown = (seed or 0, 0, 0)
        return super().reset(seed=seed, options=options)

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, object]]:
        stepped = super().step(action)
        self.shown = (self.shown[0], self.steps, int(action))
        return stepped

    def render(self) -> Any:
        return np.full((2, 2, 3), self.shown, dtype=np.uint8)


class FilmedFactory(rlmesh.EnvFactory):
    def make(self) -> Filmed:
        return Filmed()


class DeclaresProvisionalName(Factory):
    workflow_edition = "2026.10"


instance = Factory()
