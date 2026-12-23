"""Run a model on a robot, in shadow first.

The robot is a two-joint arm with no physics: a commanded joint is a measured
one. It keeps its own time, so the model runs on the wall clock. In shadow the
model reads the robot and answers, and nothing is sent. Read each action beside
the measured pose, then let the model drive.

    uv run python examples/python/robots/shadow_first.py
    uv run python examples/python/robots/shadow_first.py --drive

docs/guides/drive-a-robot.md has the steps to take on a real robot.
"""

from __future__ import annotations

import argparse
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import rlmesh
import rlmesh.numpy
from rlmesh import parts
from rlmesh.adapters import (
    ACTION_JOINT_POS,
    JOINT_POS,
    Action,
    Actuator,
    ModelSpec,
    State,
    Timing,
)

JOINTS = ["shoulder", "elbow"]


class Reach(rlmesh.numpy.Model):
    """Moves both joints toward 0.3 rad, 0.01 rad an action."""

    # Say what the model was trained on: radians, in this order, 10 actions a second.
    spec = ModelSpec(
        input={"q": State(JOINT_POS, dim=2, labels=JOINTS, unit=1)},
        output=Action(Actuator(ACTION_JOINT_POS, dim=2, labels=JOINTS, unit=1)),
        timing=Timing(tick_hz=10),
    )
    native_chunk = 5

    def predict_chunk(self, observation: Any, horizon: int) -> Any:
        steps = 0.01 * np.arange(1, 6)[:, None]
        away = 0.3 - observation["q"]
        return (observation["q"] + np.clip(away, -steps, steps)).astype(np.float32)


class Compare(rlmesh.RunHooks):
    """Prints each chunk's first action beside the pose it was predicted from."""

    def on_step(self, event: rlmesh.StepEvent) -> None:
        measured = np.round(event.observation["arm"], 3)
        print(f"measured {measured}  model says {np.round(event.action, 3)}")


class Motors:
    """Stands in for the arm's own driver.

    `hold` may be called while another thread is inside `move`, as a safe
    function must be.
    """

    def __init__(self) -> None:
        self.q = np.zeros(2)

    def move(self, target: Any) -> None:
        self.q = np.asarray(target, np.float64)

    def hold(self) -> None:
        """A real driver sends the hold here, and does not wait for it."""


def play(
    robot: rlmesh.numpy.Robot, arm: parts.Part[Any], done: threading.Event
) -> None:
    """The robot's own program: its loop runs in the main thread, where Ctrl-C reaches it."""
    motors = Motors()
    with robot.control({"arm": motors.hold}) as ticks:
        for commands in ticks:
            if "arm" in commands:
                motors.move(commands["arm"])
            arm.publish(motors.q)
            if done.is_set():
                break


def run(robot: rlmesh.numpy.Robot, duration: str, drive: bool) -> None:
    """The model's program, which runs on another computer as well."""
    clock = rlmesh.Clock.wall(replan_every=4)
    model = Reach()
    shadow = model.run(
        robot.address, clock=clock, mode="shadow", duration=duration, hooks=Compare()
    )
    print(shadow.clock)
    for advisory in shadow.advisories:
        print(f"{advisory.severity}: {advisory.message}")
    if drive:
        robot.arm()
        drove = model.run(robot.address, clock=clock, duration=duration)
        print(drove)
        robot.disarm()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", action="store_true", help="drive after the shadow")
    parser.add_argument("--duration", default="2s", help="of each run")
    args = parser.parse_args()

    done = threading.Event()
    with rlmesh.Host() as host, rlmesh.numpy.Robot("arm", session=host) as robot:
        arm = robot.add(
            "arm",
            parts.Joints(
                names=JOINTS,
                hz=100,
                command=parts.Command.POSITION,
                safe=parts.Safe.HOLD,
                limits={"shoulder": (-1.0, 1.0), "elbow": (-1.0, 1.0)},
                # A chunk of the model's lasts 500 ms, and is played that long.
                max_action_age_ms=500,
            ),
        )
        robot.connect()
        with ThreadPoolExecutor(1) as pool:
            ran = pool.submit(run, robot, args.duration, args.drive)
            ran.add_done_callback(lambda _: done.set())
            play(robot, arm, done)
            ran.result()


if __name__ == "__main__":
    main()
