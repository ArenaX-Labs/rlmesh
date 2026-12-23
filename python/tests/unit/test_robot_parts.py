from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import rlmesh
from rlmesh import parts
from rlmesh._robots._values import _json  # pyright: ignore[reportPrivateUsage]
from rlmesh.parts import Command, Safe

FIXTURES = (
    Path(__file__).resolve().parents[3]
    / "crates"
    / "rlmesh-protocol"
    / "tests"
    / "fixtures"
    / "robots"
)
ARM = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"]
LEGS = [
    f"{leg}_{joint}_joint"
    for leg in ("FR", "FL", "RR", "RL")
    for joint in ("hip", "thigh", "calf")
]
ALL = ["pos", "vel", "effort"]


def fixture(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((FIXTURES / f"{name}.json").read_text())
    return data


def declared(robot: rlmesh.Robot) -> dict[str, Any]:
    return json.loads(_json(robot._map))  # pyright: ignore[reportPrivateUsage]


def declared_part(part: object) -> dict[str, Any]:
    robot = rlmesh.Robot("r")
    robot.add("part", part)
    return declared(robot)["part"]


def eye() -> dict[str, Any]:
    return {
        "gaze": parts.Joints(
            names=["pan", "tilt"],
            hz=50,
            command=Command.POSITION,
            safe=Safe.STOP,
            max_action_age_ms=100,
        )
    }


def skull() -> dict[str, Any]:
    return {
        "jaw": parts.Joints(
            names=["jaw"],
            hz=50,
            command=Command.POSITION,
            safe=Safe.STOP,
            max_action_age_ms=100,
        )
    }


def fixed_cam() -> dict[str, Any]:
    return {"cam": parts.Camera(hz=30, width=640, height=480, frame="cam_optical")}


def aloha2(cam_low: bool = True) -> dict[str, Any]:
    def side(name: str) -> dict[str, Any]:
        held = {"safe": Safe.HOLD, "max_action_age_ms": 1000}
        return {
            f"{name}/arm": parts.Joints(
                names=ARM, hz=50, command=Command.POSITION, fields=ALL, **held
            ),
            f"{name}/gripper": parts.Gripper(hz=50, command=Command.POSITION, **held),
            f"{name}/wrist/cam": camera(f"{name}_wrist_cam_optical"),
        }

    def camera(frame: str) -> parts.Camera:
        return parts.Camera(
            hz=30,
            width=640,
            height=480,
            frame=frame,
            encoding="jpeg",
            send="latest(max_mbps=16)",
        )

    robot = {**side("left"), **side("right"), "scene/cam": camera("cam_high_optical")}
    if cam_low:
        robot["scene/cam_low"] = camera("cam_low_optical")
    return {**robot, "task": parts.Text(), "success": parts.Success()}


def go2() -> dict[str, Any]:
    locomotion = {"safe": Safe.custom("damp"), "hold_max_ms": 50, "group": "locomotion"}
    return {
        "legs": parts.Joints(
            names=LEGS,
            hz=500,
            command=Command.POSITION,
            fields=ALL,
            gains={"kp": 20.0, "kd": 0.5},
            **locomotion,
        ),
        "base/imu": parts.Imu(
            hz=500,
            frame="base",
            fields=["orientation", "ang_vel", "lin_acc"],
            rotation="quat_wxyz",
        ),
        "base/twist": parts.Velocity(
            hz=50,
            frame="base",
            command=Command.VELOCITY,
            limits={"linear": [(-1.5, 1.5), (-0.8, 0.8)], "angular": (-2.0, 2.0)},
            **locomotion,
        ),
        "feet/force": parts.Custom(
            kind="unitree/foot_force",
            hz=500,
            fields={"force": parts.array("int16", 4)},
            units={"force": "raw"},
        ),
        "goal/cmd_vel": parts.Velocity(hz=50, frame="base"),
        "front/cam": parts.Camera(
            hz=15,
            width=1280,
            height=720,
            frame="front_cam_optical",
            encoding="jpeg",
            send="latest(max_mbps=8)",
        ),
    }


def lamp() -> dict[str, Any]:
    return {
        "relay": parts.Switch(hz=10, command=Command.SET, safe=Safe.STOP),
        "button": parts.Switch(hz=50),
        "dimmer": parts.Value(
            hz=20,
            command=Command.SET,
            safe=Safe.HOLD,
            limits={"value": (0, 100)},
            unit="percent",
            range=(0, 100),
        ),
        "temp": parts.Value(hz=1, unit="degC", range=(-40, 125)),
    }


def libero(commanded_tcp: bool = True) -> dict[str, Any]:
    def camera(frame: str) -> parts.Camera:
        return parts.Camera(
            hz=20, width=256, height=256, mount="upside_down", frame=frame
        )

    tcp = (
        parts.Pose(
            hz=20,
            frame="robot_base",
            child="gripper_tcp",
            command=Command.DELTA,
            safe=Safe.STOP,
            reference="current",
            max_action_age_ms=1000,
        )
        if commanded_tcp
        else parts.Pose(hz=20, frame="robot_base", child="gripper_tcp")
    )
    return {
        "scene/cam": camera("agentview_optical"),
        "wrist/cam": camera("eye_in_hand_optical"),
        "arm/tcp": tcp,
        "gripper/fingers": parts.Joints(count=2, hz=20, prismatic=True),
        "gripper": parts.Gripper(
            hz=20,
            command=Command.POSITION,
            safe=Safe.STOP,
            binary=True,
            max_action_age_ms=1000,
        ),
        "task": parts.Text(),
        "success": parts.Success(),
    }


ROBOTS: dict[str, Callable[[], dict[str, Any]]] = {
    "eye": eye,
    "skull": skull,
    "fixed_cam": fixed_cam,
    "aloha2": aloha2,
    "aloha2_no_cam_low": lambda: aloha2(cam_low=False),
    "go2": go2,
    "lamp": lamp,
    "libero": libero,
    "libero_joint_only": lambda: libero(commanded_tcp=False),
}


@pytest.mark.parametrize("name", ROBOTS)
def test_typed_parts_are_the_robots_fixture(name: str) -> None:
    robot = rlmesh.Robot(name)
    for path, part in ROBOTS[name]().items():
        robot.add(path, part)
    assert declared(robot) == fixture(name)


@pytest.mark.parametrize(
    ("command", "field"),
    [
        pytest.param(Command.POSITION, "pos", id="position"),
        pytest.param(Command.VELOCITY, "vel", id="velocity"),
        pytest.param(Command.TORQUE, "effort", id="torque"),
    ],
)
def test_joint_limits_are_by_name_in_the_commands_quantity(
    command: Command, field: str
) -> None:
    servos = parts.Joints(
        names=["pan", "tilt"],
        hz=50,
        command=command,
        safe=Safe.HOLD,
        limits={"tilt": (-0.4, 0.4), "pan": (-0.6, 0.6)},
    )
    assert declared_part(servos)["limits"] == {field: [[-0.6, 0.6], [-0.4, 0.4]]}


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (
            lambda: parts.Joints(
                names=["pan", "tilt"],
                hz=50,
                command=Command.POSITION,
                limits={"pan": (-1, 1)},
            ),
            "no range for joint 'tilt'",
        ),
        (
            lambda: parts.Joints(
                names=["pan"],
                hz=50,
                command=Command.POSITION,
                limits={"pan": (-1, 1), "roll": (-1, 1)},
            ),
            r"no joint 'roll' \(the joints: pan\)",
        ),
        (
            lambda: parts.Hand(
                names=["thumb"],
                hz=50,
                command=Command.POSITION,
                limits={"thumb": (1, -1)},
            ),
            r"limits\['thumb'\]=\(1, -1\): finite, and lo no higher than hi",
        ),
        (
            lambda: parts.Joints(
                names=["pan"],
                hz=50,
                command=Command.POSITION,
                limits={"pan": (-math.inf, 1)},
            ),
            r"limits\['pan'\]=\(-inf, 1\): finite",
        ),
        (
            lambda: parts.Joints(names=["pan"], hz=50, limits={"pan": (-1, 1)}),
            "limits are for a commanded set",
        ),
        (
            lambda: parts.Joints(
                count=2, hz=50, command=Command.POSITION, limits={"a": (-1, 1)}
            ),
            "a set given by count takes none",
        ),
    ],
)
def test_joint_limits_name_the_joint_they_refuse(
    build: Callable[[], object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        build()


def test_a_joint_set_publishes_position_unless_told_otherwise() -> None:
    assert declared_part(parts.Joints(names=["pan"], hz=50))["fields"] == ["pos"]
    hand = parts.Hand(names=["f"], hz=50, fields=["pos", "vel"])
    assert declared_part(hand)["fields"] == ["pos", "vel"]


@pytest.mark.parametrize(
    ("build", "error", "message"),
    [
        (
            lambda: parts.Gripper(hz=50, command=Command.SET),
            ValueError,
            "Gripper takes command Command.POSITION, not Command.SET",
        ),
        (
            lambda: parts.Pose(frame="b", child="t", hz=50, command=Command.POSITION),
            ValueError,
            "Pose takes command Command.ABSOLUTE or Command.DELTA",
        ),
        (
            lambda: parts.Joints(names=["a"], hz=50, command=cast("Any", "position")),
            TypeError,
            "command must be a Command",
        ),
        (
            lambda: parts.Joints(
                names=["a"], hz=50, command=Command.POSITION, safe=cast("Any", "stop")
            ),
            TypeError,
            r"Safe\.STOP",
        ),
    ],
)
def test_a_part_takes_only_its_own_command_modes(
    build: Callable[[], object], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        build()


def test_point_is_an_identifier_and_depth_range_is_by_field() -> None:
    ft = parts.Wrench(hz=500, frame="tool0", point="flange")
    assert declared_part(ft)["point"] == "flange"
    depth = parts.Depth(hz=30, width=64, height=48, range={"depth": (0.1, 4.0)})
    assert declared_part(depth)["range"] == {"depth": [0.1, 4.0]}


def test_a_part_shows_only_what_it_was_given() -> None:
    assert repr(parts.Joints(names=["pan"], hz=50, command=Command.POSITION)) == (
        "Joints(names=['pan'], hz=50, command=Command.POSITION)"
    )


@pytest.mark.parametrize(
    ("safe", "name", "shown"),
    [
        (Safe.STOP, "stop", "Safe.STOP"),
        (Safe.HOLD, "hold", "Safe.HOLD"),
        (Safe.custom("park"), "park", "Safe.custom('park')"),
    ],
)
def test_a_safe_lowers_to_its_name(safe: Safe, name: str, shown: str) -> None:
    part = parts.Joints(names=["pan"], hz=50, command=Command.POSITION, safe=safe)
    assert part._map()["safe"] == name  # pyright: ignore[reportPrivateUsage]
    assert repr(safe) == shown


@pytest.mark.parametrize("name", ["", "Park", "a b", "1x", "x" * 65])
def test_a_custom_safe_is_an_identifier(name: str) -> None:
    with pytest.raises(ValueError, match="safe behaviour"):
        Safe.custom(name)


@pytest.mark.parametrize("name", ["stop", "hold"])
def test_a_custom_safe_is_not_a_built_in_one(name: str) -> None:
    with pytest.raises(ValueError, match="built in"):
        Safe.custom(name)


def test_a_safe_is_compared_by_name() -> None:
    assert Safe.custom("park") == Safe.custom("park")
    assert Safe.STOP != Safe.HOLD
    assert len({Safe.custom("park"), Safe.custom("park")}) == 1


def test_a_safe_and_a_command_are_accepted_in_a_plain_map() -> None:
    plain = {
        "kind": "joints",
        "count": 1,
        "command": Command.POSITION,
        "safe": Safe.HOLD,
    }
    robot = rlmesh.Robot("r")
    robot.add("arm", plain)
    assert declared(robot)["arm"] == {
        "kind": "joints",
        "count": 1,
        "command": "position",
        "safe": "hold",
    }


def test_a_commanded_part_names_its_safe_behaviour() -> None:
    servos = parts.Joints(names=["pan"], hz=50, command=Command.POSITION)
    with pytest.raises(ValueError, match=r"servos takes commands: name its safe"):
        rlmesh.Robot("r").add("servos", servos)


@pytest.mark.parametrize(
    "build",
    [
        lambda **k: parts.Joints(names=["pan"], hz=50, command=Command.POSITION, **k),
        lambda **k: parts.Hand(names=["f"], hz=50, command=Command.POSITION, **k),
        lambda **k: parts.Pose(
            frame="b", child="t", hz=50, command=Command.ABSOLUTE, **k
        ),
        lambda **k: parts.Gripper(hz=50, command=Command.POSITION, **k),
        lambda **k: parts.Switch(hz=50, command=Command.SET, **k),
        lambda **k: parts.Value(hz=50, command=Command.SET, **k),
    ],
)
def test_latch_is_given_only_when_set(build: Any) -> None:
    assert "latch" not in build()._map()
    assert build(latch=True)._map()["latch"] is True
    assert build(latch=False)._map()["latch"] is False


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (
            lambda: parts.Joints(
                names=["a"], hz=50, command=Command.VELOCITY, latch=True
            ),
            "Joints with command Command.VELOCITY cannot latch: "
            "only Command.POSITION holds its target",
        ),
        (
            lambda: parts.Hand(names=["f"], hz=50, command=Command.TORQUE, latch=True),
            "Hand with command Command.TORQUE cannot latch",
        ),
        (
            lambda: parts.Pose(
                frame="b", child="t", hz=50, command=Command.DELTA, latch=True
            ),
            "Pose with command Command.DELTA cannot latch: "
            "only Command.ABSOLUTE holds its target",
        ),
    ],
)
def test_a_command_that_does_not_hold_its_target_cannot_latch(
    build: Callable[[], object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        build()


def test_a_custom_part_takes_a_command_or_a_mode_of_its_own() -> None:
    fields = {"v": parts.array("float32", 1)}
    built = parts.Custom(kind="x/a", hz=10, fields=fields, command=Command.SET)
    own = parts.Custom(kind="x/a", hz=10, fields=fields, command="go")
    assert built._map()["command"] == "set"  # pyright: ignore[reportPrivateUsage]
    assert own._map()["command"] == "go"  # pyright: ignore[reportPrivateUsage]


def test_a_robot_adds_before_it_connects_and_hands_back_the_part() -> None:
    robot = rlmesh.Robot("gimbal-1")
    servos = robot.add(
        "servos",
        parts.Joints(names=["pan"], hz=50, command=Command.POSITION, safe=Safe.HOLD),
    )
    camera = robot.add("camera", parts.Camera(hz=30, width=64, height=48))
    assert (servos.path, servos.kind, servos.commanded) == ("servos", "joints", True)
    assert (camera.kind, camera.commanded) == ("camera", False)
    assert robot.parts == {"servos": "joints", "camera": "camera"}
    with pytest.raises(ValueError, match="already has a part 'servos'"):
        robot.add("servos", parts.Text())
    with pytest.raises(TypeError, match=r"a part from rlmesh\.parts"):
        robot.add("x", cast("Any", 3))
    with pytest.raises(rlmesh.SessionException, match="call connect"):
        servos.due()
    with pytest.raises(rlmesh.SessionException, match="call connect"):
        camera.publish(b"")


def test_a_tensor_in_a_map_or_info_serialises_as_its_numbers() -> None:
    from rlmesh import Tensor

    half = Tensor(bytes.fromhex("003c00c0"), [2], "float16")
    grid = Tensor(bytes(range(6)), [2, 3], "uint8")

    assert json.loads(_json({"half": half, "grid": grid})) == {
        "half": [1.0, -2.0],
        "grid": [[0, 1, 2], [3, 4, 5]],
    }


@pytest.mark.parametrize(
    ("dtype", "shape", "expected"),
    [
        (np.float32, (17, 3), ["float32", [17, 3]]),
        (np.dtype("uint8"), [2], ["uint8", [2]]),
        (float, 4, ["float64", [4]]),
        (bool, (), ["bool", []]),
        ("int16", np.int64(3), ["int16", [3]]),
        ("utf8", (), ["utf8", []]),
    ],
)
def test_an_array_is_a_dtype_name_and_a_shape(
    dtype: Any, shape: Any, expected: list[Any]
) -> None:
    assert parts.array(dtype, shape) == expected


@pytest.mark.parametrize(
    ("dtype", "shape", "error", "message"),
    [
        ("float", (), ValueError, "dtype='float'"),
        (np.complex128, (), ValueError, "complex128"),
        (object(), (), TypeError, "is not a dtype"),
        ("float32", (2.5,), ValueError, "each dimension"),
        ("float32", "2", TypeError, "shape must be a tuple"),
    ],
)
def test_an_array_refuses_what_a_field_cannot_be(
    dtype: Any, shape: Any, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        parts.array(dtype, shape)


def test_an_array_takes_dtype_names_and_python_types_without_numpy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins

    real = builtins.__import__

    def no_numpy(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "numpy" or name.startswith("numpy."):
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_numpy)
    assert parts.array("float32", 2) == ["float32", [2]]
    assert parts.array(float, 2) == ["float64", [2]]
    with pytest.raises(TypeError, match="install NumPy"):
        parts.array(cast("Any", complex))
