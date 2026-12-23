from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import rlmesh
import rlmesh.adapters as adapt
import rlmesh.numpy
from rlmesh.numpy import realtime as v2
from rlmesh.numpy.realtime import Command, Safe, actions, inputs, parts

NAMES = ["shoulder", "elbow", "wrist"]
LIMITS = {"shoulder": (-1.0, 1.0), "elbow": (-2.0, 2.0), "wrist": (-3.0, 3.0)}


class Sim:
    def __init__(self, host: v2.Host, length: int = 3) -> None:
        self.robot = v2.Robot("sim", session=host, clock=v2.Clock.LOCKSTEP)
        self.arm = self.robot.add(
            "servos",
            parts.Joints(
                names=NAMES,
                hz=50,
                command=Command.POSITION,
                safe=Safe.HOLD,
                limits=LIMITS,
            ),
        )
        self.gripper = self.robot.add(
            "gripper", parts.Gripper(hz=50, command=Command.POSITION, safe=Safe.HOLD)
        )
        self.cam = self.robot.add("scene/cam", parts.Camera(hz=50, width=4, height=4))
        self.robot.connect()
        self.length = length
        self.t = 0
        self.seeds: list[int | None] = []
        self.arms: list[list[float]] = []
        self.grips: list[list[float]] = []

    def publish(self) -> None:
        self.arm.publish(pos=np.full(3, self.t, np.float32))
        self.gripper.publish(pos=np.zeros(1, np.float32))
        self.cam.publish(image=np.full((4, 4, 3), self.t, np.uint8))

    def reset(self, seed: int | None, options: Any) -> None:
        self.seeds.append(seed)
        self.t = 0
        self.publish()

    def step(self) -> Any:
        self.arms.append(np.asarray(self.arm.due()).tolist())
        self.grips.append(np.asarray(self.gripper.due()).tolist())
        self.t += 1
        self.publish()
        return 1.0, False, self.t >= self.length

    def __enter__(self) -> Sim:
        self.robot.serve(self.step, self.reset, background=True)
        return self

    def __exit__(self, *_: object) -> None:
        self.robot.close()


def spec() -> adapt.ModelSpec:
    return adapt.ModelSpec(
        input={
            "image": adapt.Image(role=adapt.IMAGE_PRIMARY, height=4, width=4),
            "q": adapt.State(adapt.JOINT_POS),
        },
        output=adapt.Action(
            adapt.Actuator(
                adapt.ACTION_JOINT_POS, dim=3, labels=["wrist", "shoulder", "elbow"]
            ),
            adapt.Actuator(adapt.ACTION_GRIPPER, dim=1),
        ),
    )


def test_a_model_with_a_spec_runs_a_lockstep_robot_matching_its_parts_by_kind() -> None:
    seen: list[list[str]] = []

    def predict(payload: dict[str, Any]) -> Any:
        seen.append(sorted(payload))
        return np.array([0.3, 0.1, 0.2, 0.7], np.float32)

    with v2.Host() as host, Sim(host) as sim:
        model = rlmesh.numpy.Model(predict, spec=spec())
        try:
            result = model.run(f"{host.address}/sim", episodes=2)
        finally:
            model.close()
    assert result.num_episodes == 2
    assert [e.steps for e in result.episodes] == [3, 3]
    assert seen and all(keys == ["image", "q"] for keys in seen)
    assert sim.arms == [pytest.approx([0.1, 0.2, 0.3])] * 6
    assert sim.grips == [pytest.approx([0.7])] * 6


def test_a_model_run_resets_a_robot_with_the_seeds_a_controller_run_does() -> None:
    with v2.Host() as host, Sim(host) as sim:
        with v2.Controller(
            hz=50,
            inputs={"q": inputs.joints("servos", fields=["pos"])},
            actions={
                "arm": actions.joints("servos", command=Command.POSITION, hz=50),
                "grip": actions.gripper("gripper", command=Command.POSITION, hz=50),
            },
            session=host,
            name="reach",
        ) as controller:
            controller.bind("sim").run(
                lambda obs: {
                    "arm": np.zeros((1, 3), np.float32),
                    "grip": np.zeros((1, 1), np.float32),
                },
                episodes=3,
                seed=5,
            )
        by_controller, sim.seeds = sim.seeds, []
        model = rlmesh.numpy.Model(lambda payload: np.zeros(4, np.float32), spec=spec())
        try:
            [result] = model.run_routes(
                [f"{host.address}/sim"], episodes=3, base_seed=5
            )
        finally:
            model.close()
    assert not isinstance(result, Exception), result
    assert sim.seeds == by_controller
    assert len(set(by_controller)) == 3


def test_a_model_without_a_spec_runs_a_robot_on_its_raw_spaces() -> None:
    keys: list[list[str]] = []

    def predict(obs: dict[str, Any]) -> Any:
        keys.append(sorted(obs))
        return np.array([0.5, -0.5, 1.5, 0.25], np.float32)

    with v2.Host() as host, Sim(host) as sim:
        model = rlmesh.numpy.Model(predict, spec=rlmesh.NO_ADAPTER)
        try:
            result = model.run(f"{host.address}/sim")
        finally:
            model.close()
    assert result.num_episodes == 1
    assert keys and all(k == ["gripper", "scene.cam", "servos"] for k in keys)
    assert sim.arms == [pytest.approx([0.5, -0.5, 1.5])] * 3
    assert sim.grips == [pytest.approx([0.25])] * 3


def test_a_model_run_refuses_a_wall_clock_robot() -> None:
    with v2.Host() as host:
        robot = v2.Robot("ur10e", session=host)
        robot.add(
            "arm",
            parts.Joints(names=NAMES, hz=50, command=Command.POSITION, safe=Safe.STOP),
        )
        robot.connect()
        model = rlmesh.numpy.Model(lambda obs: np.zeros(3, np.float32))
        try:
            with pytest.raises(
                ValueError, match=r"wall-clock time.*realtime\.Controller"
            ) as refused:
                model.run(f"{host.address}/ur10e")
            assert "clock=rlmesh.realtime.Clock.LOCKSTEP" in str(refused.value)
        finally:
            model.close()
            robot.close()
