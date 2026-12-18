"""Scripts and journeys the scenarios share."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .. import reference as ref
from ..scenario import Served, Trial

ACTION_SALT = 0xA5A5A5A5
SEED_LIMIT = 1 << 31

BOX3: dict[str, Any] = {"box": {"dtype": "float32", "shape": [3], "low": -1, "high": 1}}
DISCRETE: dict[str, Any] = {"discrete": {"n": 4, "start": 0}}


def reward(t: Trial) -> Any:
    """Return a scripted reward that is exact in every binding."""
    return ref.encode(float(np.float64(t.number() % 2001 - 1000) / 8.0))


def script(
    t: Trial,
    observation: Mapping[str, Any],
    action: Mapping[str, Any] | None = None,
    *,
    steps: int = 3,
    **extra: Any,
) -> dict[str, Any]:
    """Return an env script of `steps` steps whose last step terminates."""
    entries = [
        {"reward": reward(t), "terminated": i == steps, "truncated": False, "info": {}}
        for i in range(1, steps + 1)
    ]
    return {
        "seed": t.number(),
        "observation_space": dict(observation),
        "action_space": dict(action or observation),
        "steps": entries,
        "reset_info": {},
        "observations": None,
        "fail": None,
        "render": None,
        "metadata": None,
        "id": None,
        **extra,
    }


def reset_seed(t: Trial) -> int:
    """Return a reset seed the driver picks."""
    return t.number() % SEED_LIMIT


def observation(env_script: Mapping[str, Any], word: int, lane: int = 0) -> Any:
    """Return the observation the script names for a step word, as the Python client delivers it."""
    explicit = env_script.get("observations")
    if explicit is not None and word < len(explicit) and explicit[word] is not None:
        return ref.decode(explicit[word])
    space = env_script["observation_space"]
    return ref.as_client(
        space, ref.generate(space, int(env_script["seed"]) + lane, word)
    )


def action(t: Trial, env_script: Mapping[str, Any], word: int, lane: int = 0) -> Any:
    """Return the action the driver sends at a step word."""
    return ref.generate(
        env_script["action_space"], t.seed ^ ACTION_SALT, word, f"$lane{lane}"
    )


def episode(
    t: Trial, env_script: Mapping[str, Any], served: Served, *, check_info: bool = True
) -> None:
    """Drive one scripted episode and check every value both ways."""
    sent: list[str] = []
    with t.client(served.address) as env:
        t.step("reset")
        with t.driving("reset"):
            obs, info = env.reset(seed=reset_seed(t))
        t.check("observation", obs, observation(env_script, 0))
        if check_info:
            t.check("info", info, ref.decode(env_script["reset_info"]))
        for i, entry in enumerate(env_script["steps"], 1):
            t.step(f"step {i}")
            act = action(t, env_script, i)
            sent.append(ref.digest(env_script["action_space"], act))
            with t.driving("step"):
                obs, rew, terminated, truncated, info = env.step(act)
            t.check("observation", obs, observation(env_script, i))
            t.check("reward", float(rew), float(ref.decode(entry["reward"])))
            t.check("terminated", bool(terminated), bool(entry["terminated"]))
            t.check("truncated", bool(truncated), bool(entry["truncated"]))
            if check_info:
                t.check("info", info, ref.decode(entry["info"]))
    t.step("report")
    report = t.report(served)
    t.check("action digests", report["lanes"][0]["actions"], sent)
