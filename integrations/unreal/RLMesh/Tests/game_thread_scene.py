"""Run a Python model with a ModelSpec against the env the game-thread scene serves."""

from __future__ import annotations

import subprocess
import sys
from typing import Any

import numpy as np
import rlmesh
import rlmesh.adapters as adapt
from rlmesh.numpy import Model, RemoteEnv

MODEL_SPEC = adapt.ModelSpec(
    input={
        "image": adapt.Image(adapt.IMAGE_PRIMARY, size=224),
        "proprio": adapt.Concat(adapt.EEF_POS),
        "goal": adapt.Concat("x/target_pos"),
    },
    output=adapt.Action(adapt.Actuator(adapt.ACTION_DELTA_POS, dim=3)),
)
SEEDS = [3, 4, 5]
STEP = 0.1


def check_contract(address: str) -> None:
    with RemoteEnv(address) as env:
        contract = env.env_contract
        assert contract.id == "GameThreadReach-v0", contract.id
        assert contract.render_mode == "rgb_array", contract.render_mode
        assert contract.metadata[rlmesh.ENV_RESET_OPTIONS_KEY] == ["trial_index"]
        assert adapt.EnvTags.from_metadata(contract.metadata) is not None
        assert adapt.resolve_from_contract(contract, MODEL_SPEC).explain()
        env.reset(seed=0)
        env.step(env.action_space.sample())
        frame = env.render()
        assert frame.shape == (32, 32, 3) and frame.dtype == np.uint8, frame.shape
        assert (frame == 1).all(), "render returned a frame from another step"


def run_model(address: str) -> None:
    frames: list[int] = []

    def predict(payload: dict[str, Any]) -> np.ndarray:
        image = payload["image"]
        assert image.shape == (224, 224, 3) and image.dtype == np.uint8, image.shape
        assert (image == image.flat[0]).all()
        frames.append(int(image.flat[0]))
        gap = np.asarray(payload["goal"]) - np.asarray(payload["proprio"])
        return np.clip(gap / STEP, -1.0, 1.0).astype(np.float32)

    result = Model(predict, spec=MODEL_SPEC).run(address, seeds=SEEDS)
    assert result.num_episodes == len(SEEDS), result
    assert result.success_rate == 1.0, result
    steps = [episode.steps for episode in result.episodes]
    assert all(0 < count < 50 for count in steps), steps
    assert frames == [step for count in steps for step in range(count)], frames


def main(binary: str) -> None:
    child = subprocess.Popen(
        [binary, ":0/env"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    try:
        assert child.stdout is not None
        line = child.stdout.readline().strip()
        assert line.startswith("listening on "), line
        address = line.removeprefix("listening on ")
        check_contract(address)
        run_model(address)
        out, _ = child.communicate(timeout=30)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
    assert child.returncode == 0, out
    assert "calls off the game thread: 0\n" in out, out
    for trial, seed in enumerate(SEEDS):
        assert f"reset seed={seed} trial={trial}\n" in out, out
    print("game thread scene: a model with a spec ran through a resolved adapter OK")


if __name__ == "__main__":
    main(sys.argv[1])
