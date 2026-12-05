from __future__ import annotations

import _thread
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest
from rlmesh import realtime
from rlmesh.realtime import Command, Safe, actions, inputs, parts, results
from robots import connect
from typed_results import check

WAIT = 10.0

BOXES = parts.Custom(
    kind="x/boxes",
    hz=10,
    fields={"xy": parts.array(np.float32, 2)},
    command="place",
    command_fields={"xy": parts.array(np.float32, 2)},
    safe=Safe.HOLD,
)

BENCH = {
    "cam": parts.Camera(hz=10, width=64, height=48, frame="cam_optical"),
    "depth": parts.Depth(hz=10, width=64, height=48, frame="cam_optical"),
    "arm": parts.Joints(
        names=["a", "b"], hz=50, command=Command.POSITION, safe=Safe.HOLD
    ),
    "hand": parts.Hand(
        names=["f1", "f2"], hz=50, command=Command.POSITION, safe=Safe.HOLD
    ),
    "ft": parts.Wrench(hz=50, frame="tool0", command=Command.WRENCH, safe=Safe.STOP),
    "imu": parts.Imu(hz=50, frame="base", fields=["orientation", "ang_vel"]),
    "tcp": parts.Pose(
        hz=50, frame="base", child="tool0", command=Command.ABSOLUTE, safe=Safe.HOLD
    ),
    "gripper": parts.Gripper(hz=50, command=Command.POSITION, safe=Safe.HOLD),
    "relay": parts.Switch(hz=10, command=Command.SET, safe=Safe.STOP),
    "dimmer": parts.Value(
        hz=10, command=Command.SET, safe=Safe.HOLD, unit="percent", range=(0, 100)
    ),
    "base": parts.Velocity(
        hz=50, frame="base", command=Command.VELOCITY, safe=Safe.STOP
    ),
    "skin": parts.Tactile(hz=10, shape=[4, 4]),
    "task": parts.Text(),
    "reward": parts.Reward(),
    "success": parts.Success(),
    "boxes": BOXES,
}


def wait_until(what: str, done: Callable[[], bool]) -> None:
    deadline = time.monotonic() + WAIT
    while not done():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.01)


@pytest.fixture(scope="module")
def bench() -> Iterator[tuple[realtime.Host, realtime.Robot]]:
    with realtime.Host() as host:
        robot, _ = connect("bench", BENCH, session=host)
        with robot:
            yield host, robot


def binds(host: realtime.Host, name: str, **controller: Any) -> realtime.BindingTable:
    with realtime.Controller(**controller, session=host, name=name) as bound:
        return bound.bind("bench").binding


def test_a_controller_is_named_controller_by_default_and_in_its_binding_table(
    bench: tuple[realtime.Host, realtime.Robot],
) -> None:
    host, _ = bench
    with realtime.Controller(
        hz=10, inputs={"cam": inputs.camera("bench:cam")}, session=host
    ) as controller:
        table = controller.bind("bench").binding
        assert controller.name == "controller"
        assert table.json["controller"] == "controller"
        assert repr(table).startswith("BindingTable('controller' on 'bench', ")


def test_a_robot_logs_no_demand_warning_as_readers_come_and_go(
    capfd: pytest.CaptureFixture[str],
) -> None:
    with realtime.Host() as host, connect("bench", BENCH, session=host)[0]:
        time.sleep(1.0)
        assert "demand" not in capfd.readouterr().err
        for i in range(5):
            binds(
                host,
                f"reader-{i}",
                hz=10,
                inputs={
                    "cam": inputs.camera("bench:cam"),
                    "imu": inputs.imu("bench:imu"),
                    "tcp": inputs.pose("bench:tcp"),
                    "relay": inputs.switch("bench:relay"),
                },
            )
        time.sleep(1.0)
    err = capfd.readouterr().err
    assert "demand ack failed" not in err, err


def test_every_builder_with_its_defaults_binds(
    bench: tuple[realtime.Host, realtime.Robot],
) -> None:
    host, _ = bench
    table = binds(
        host,
        "defaults",
        hz=10,
        inputs={
            "cam": inputs.camera("bench:cam"),
            "depth": inputs.depth("bench:depth"),
            "arm": inputs.joints("bench:arm"),
            "hand": inputs.hand("bench:hand"),
            "ft": inputs.wrench("bench:ft"),
            "imu": inputs.imu("bench:imu"),
            "tcp": inputs.pose("bench:tcp"),
            "gripper": inputs.gripper("bench:gripper"),
            "relay": inputs.switch("bench:relay"),
            "dimmer": inputs.value("bench:dimmer"),
            "base": inputs.velocity("bench:base"),
            "skin": inputs.tactile("bench:skin"),
            "task": inputs.text("bench:task"),
            "reward": inputs.reward("bench:reward"),
            "success": inputs.success("bench:success"),
            "boxes": inputs.custom(
                "bench:boxes", kind="x/boxes", fields={"xy": parts.array("float32", 2)}
            ),
            "boxes_of": inputs.of(BOXES, at="bench:boxes"),
        },
        actions={
            "arm": actions.joints("bench:arm"),
            "hand": actions.hand("bench:hand"),
            "ft": actions.wrench("bench:ft", chunk=3),
            "tcp": actions.pose("bench:tcp"),
            "gripper": actions.gripper("bench:gripper"),
            "relay": actions.switch("bench:relay"),
            "dimmer": actions.value("bench:dimmer"),
            "base": actions.velocity("bench:base", chunk=3),
            "boxes": actions.custom(
                "bench:boxes",
                kind="x/boxes",
                fields={"xy": parts.array("float32", 2)},
                chunk=3,
            ),
        },
    )
    assert [i["entry"] for i in table.json["inputs"]] == [
        "cam", "depth", "arm", "hand", "ft", "imu", "tcp", "gripper", "relay",
        "dimmer", "base", "skin", "task", "reward", "success", "boxes", "boxes_of",
    ]  # fmt: skip
    assert len(table.json["actions"]) == 9


OPTIONS: list[tuple[str, dict[str, Any]]] = [
    (
        "camera",
        {
            "inputs": {
                "cam": inputs.camera(
                    "bench:cam",
                    size=32,
                    layout="chw",
                    format="bgr8",
                    resample="area",
                    crop=0.9,
                    upside_down=True,
                    dtype="float32",
                    range=(0, 1),
                    frame="cam_optical",
                    max_age_ms=500,
                    allow=["resize", "crop", "bgr", "rotate180"],
                )
            }
        },
    ),
    (
        "depth",
        {
            "inputs": {
                "depth": inputs.depth(
                    "bench:depth",
                    size=(24, 32),
                    units={"depth": "mm"},
                    frame="cam_optical",
                    allow=["resize", "units"],
                )
            }
        },
    ),
    (
        "joints",
        {
            "inputs": {
                "q": inputs.joints(
                    "bench:arm",
                    names=["b", "a"],
                    fields=["pos"],
                    dtype=np.float64,
                    units={"pos": "deg"},
                    history=3,
                    history_hz=50,
                    source="applied",
                )
            }
        },
    ),
    (
        "joints-positional",
        {"inputs": {"q": inputs.joints("bench:arm", names="positional", count=2)}},
    ),
    (
        "hand",
        {"inputs": {"h": inputs.hand("bench:hand", names=["f2"], allow=["select"])}},
    ),
    (
        "wrench",
        {"inputs": {"ft": inputs.wrench("bench:ft", frame="tool0", fields=["force"])}},
    ),
    (
        "imu",
        {
            "inputs": {
                "imu": inputs.imu(
                    "bench:imu",
                    frame="base",
                    fields=["orientation"],
                    rotation="quat_wxyz",
                )
            }
        },
    ),
    (
        "pose",
        {
            "inputs": {
                "tcp": inputs.pose(
                    "bench:tcp",
                    frame="base",
                    child="tool0",
                    rotation="matrix",
                    allow=["rotation"],
                )
            }
        },
    ),
    (
        "gripper",
        {
            "inputs": {
                "g": inputs.gripper("bench:gripper", range=(0, 255), allow=["rescale"])
            }
        },
    ),
    ("switch", {"inputs": {"relay": inputs.switch("bench:relay", source="applied")}}),
    ("value", {"inputs": {"dimmer": inputs.value("bench:dimmer", scale=0.01)}}),
    (
        "velocity",
        {
            "inputs": {
                "base": inputs.velocity("bench:base", frame="base", fields=["linear"])
            }
        },
    ),
    ("tactile", {"inputs": {"skin": inputs.tactile("bench:skin", shape=[4, 4])}}),
    (
        "events",
        {
            "inputs": {
                "task": inputs.text("bench:task", max_age_ms=1000),
                "reward": inputs.reward("bench:reward"),
                "note": inputs.text("bench:note", optional=True, allow=["blank"]),
            }
        },
    ),
    (
        "joints-action",
        {
            "actions": {
                "arm": actions.joints(
                    "bench:arm",
                    command=Command.POSITION,
                    hz=100,
                    chunk=10,
                    names=["b", "a"],
                    t0="send",
                    ttl_ms=200,
                )
            }
        },
    ),
    (
        "hand-action",
        {
            "actions": {
                "h": actions.hand("bench:hand", command=Command.POSITION, count=2)
            }
        },
    ),
    (
        "wrench-action",
        {
            "actions": {
                "ft": actions.wrench(
                    "bench:ft", command=Command.WRENCH, frame="tool0", chunk=3
                )
            }
        },
    ),
    (
        "pose-action",
        {
            "actions": {
                "tcp": actions.pose(
                    "bench:tcp",
                    command=Command.ABSOLUTE,
                    frame="base",
                    child="tool0",
                    rotation="rot6d",
                    allow=["rotation"],
                )
            }
        },
    ),
    (
        "gripper-action",
        {
            "actions": {
                "g": actions.gripper(
                    "bench:gripper",
                    command=Command.POSITION,
                    open=0,
                    closed=1,
                    allow=["rescale"],
                )
            }
        },
    ),
    (
        "switch-action",
        {"actions": {"r": actions.switch("bench:relay", command=Command.SET, chunk=2)}},
    ),
    (
        "value-action",
        {
            "actions": {
                "d": actions.value(
                    "bench:dimmer", command=Command.SET, range=(0, 1), allow=["rescale"]
                )
            }
        },
    ),
    (
        "velocity-action",
        {
            "actions": {
                "b": actions.velocity(
                    "bench:base", command=Command.VELOCITY, frame="base", chunk=3
                )
            }
        },
    ),
    (
        "custom-action",
        {
            "actions": {
                "boxes": actions.custom(
                    "bench:boxes",
                    kind="x/boxes",
                    command="place",
                    fields={"xy": parts.array("float32", 2)},
                    hz=10,
                    chunk=3,
                )
            }
        },
    ),
    (
        "optional-action",
        {
            "inputs": {"task": inputs.text("bench:task")},
            "actions": {
                "x": actions.joints("bench:missing", optional=True, allow=["drop"])
            },
        },
    ),
]


@pytest.mark.parametrize(
    ("name", "controller"), OPTIONS, ids=[name for name, _ in OPTIONS]
)
def test_every_builder_with_its_options_binds(
    bench: tuple[realtime.Host, realtime.Robot], name: str, controller: dict[str, Any]
) -> None:
    host, _ = bench
    table = binds(host, name, hz=10, **controller)
    assert table.warnings == [] or all(isinstance(w, str) for w in table.warnings)


def test_a_hand_written_dict_and_a_builder_bind_alike(
    bench: tuple[realtime.Host, realtime.Robot],
) -> None:
    host, _ = bench
    built = binds(
        host,
        "alike",
        hz=10,
        inputs={"q": inputs.joints("bench:arm", fields=["pos"])},
        actions={"arm": actions.joints("bench:arm", command=Command.POSITION, chunk=4)},
    )
    with realtime.Controller(
        {
            "hz": 10,
            "inputs": {"q": {"kind": "joints", "at": "bench:arm", "fields": ["pos"]}},
            "actions": {
                "arm": {
                    "kind": "joints",
                    "at": "bench:arm",
                    "command": "position",
                    "chunk": 4,
                }
            },
        },
        session=host,
        name="alike",
    ) as written:
        assert written.bind("bench").binding.fingerprint == built.fingerprint


SERVOS = parts.Joints(
    names=["pan", "tilt"], hz=200, command=Command.POSITION, safe=Safe.HOLD
)
GIMBAL = {"servos": SERVOS, "task": parts.Text()}
AIM = {
    "aim": parts.Custom(kind="x/aim", hz=20, fields={"xy": parts.array("float32", 2)})
}


def test_a_keyword_controller_drives_a_robot_through_its_part_handles() -> None:
    with realtime.Host(lease_grace_ms=1000) as host:
        robot = realtime.Robot("gimbal", session=host)
        servos = robot.add("servos", SERVOS)
        task = robot.add("task", parts.Text())
        assert (servos.path, servos.kind, servos.commanded) == (
            "servos",
            "joints",
            True,
        )
        assert repr(servos) == "Part(gimbal:servos, joints)"
        robot.connect()
        with pytest.raises(TypeError, match="task takes no commands: due"):
            task.due()
        assert servos.due() is None and servos.tick is None
        with pytest.raises(TypeError, match="not a camera declared encoding='jpeg'"):
            servos.publish_jpeg(b"")
        robot.arm()
        task.publish("look around")
        stop = threading.Event()
        applied: list[float] = []

        def loop() -> None:
            q = np.zeros(2, np.float32)
            rate = realtime.Rate(200)
            while not stop.is_set():
                servos.publish(pos=q)
                target = servos.due()
                if isinstance(target, np.ndarray):
                    q = target.astype(np.float32)
                    applied.append(float(q[0]))
                rate.sleep()

        ticker = threading.Thread(target=loop, daemon=True)
        ticker.start()
        ages: list[float | None] = []
        seen: list[realtime.Controller] = []

        def predict(
            obs: realtime.Observation, controller: realtime.Controller
        ) -> dict[str, Any]:
            ages.append(obs.age_ms("q"))
            seen.append(controller)
            controller.publish("aim", xy=np.array([0.25, 0.5], np.float32))
            return {"servos": np.full((4, 2), 0.3, np.float32)}

        try:
            with (
                realtime.Controller(
                    hz=20,
                    inputs={"q": inputs.joints("gimbal:servos", fields=["pos"])},
                    actions={
                        "servos": actions.joints(
                            "gimbal:servos", command=Command.POSITION, hz=100, chunk=4
                        )
                    },
                    session=host,
                    name="tracker",
                    publishes=AIM,
                ) as tracker,
                realtime.Controller(
                    hz=20,
                    inputs={"aim": inputs.of(AIM["aim"], at="tracker:aim")},
                    session=host,
                    name="viewer",
                ) as viewer,
            ):
                tracker.bind("gimbal")
                running: list[object] = []
                thread = threading.Thread(
                    target=lambda: running.append(tracker.run(predict, duration=30.0)),
                    daemon=True,
                )
                thread.start()
                wait_until(
                    "the servos driven",
                    lambda: bool(applied) and abs(applied[-1] - 0.3) < 1e-6,
                )
                assert seen and all(controller is tracker for controller in seen)
                assert ages and all(age is not None and age >= 0.0 for age in ages)

                viewer.bind()
                observed: list[realtime.Observation] = []

                def aim_seen() -> bool:
                    try:
                        obs = viewer.observe()
                    except realtime.StartSkipped:
                        return False
                    observed.append(obs)
                    return obs.meta.ages_ns["aim"] is not None

                wait_until("the viewer reading the tracker's aim", aim_seen)
                obs = observed[-1]
                assert obs["aim"].tolist() == [0.25, 0.5]
                age = obs.age_ms("aim")
                assert age is not None and age == obs.meta.ages_ns["aim"] / 1e6
                with pytest.raises(
                    KeyError, match="no input 'cam' \\(the inputs: aim\\)"
                ):
                    obs.age_ms("cam")

                check(tracker.stats(), results.ControllerStats, "stats()")
                check(tracker.health(), results.Health, "Controller.health()")
                check(robot.health(), results.Health, "Robot.health()")
                check(servos.edge_stats(), results.EdgeStats, "Part.edge_stats()")
                check(tracker.held, list[results.Held], "held")
                check(robot.held, list[results.Held], "held")

                def reported() -> bool:
                    link = tracker.health(wait=True)["links"].get("tracker")
                    return link is not None and link["run"] is not None

                wait_until("the tracker's run in the host's health", reported)
                check(
                    tracker.health(), results.Health, "Controller.health() with a run"
                )
                wait_until(
                    "the host's own rows",
                    lambda: any(r["chunks_accepted"] > 0 for r in host.health()),
                )
                check(host.health(), list[results.HostLink], "Host.health()")
                tracker.stop()
                thread.join(WAIT)
                [stats] = running
                check(stats, results.ControllerStats, "run()")
                check(tracker.events(), list[results.Event], "events()")
        finally:
            stop.set()
            ticker.join(WAIT)
            robot.close()


def test_a_controller_without_a_timeout_waits_for_a_late_robot() -> None:
    with realtime.Host() as host:
        controller = realtime.Controller(
            hz=10,
            inputs={"q": inputs.joints("late:servos")},
            session=host,
            name="patient",
            timeout=None,
        )
        bound: list[object] = []
        thread = threading.Thread(
            target=lambda: bound.append(controller.bind("late")), daemon=True
        )
        thread.start()
        time.sleep(1.5)
        assert thread.is_alive() and not bound
        with connect("late", GIMBAL, session=host)[0]:
            thread.join(WAIT)
            assert bound[0] is controller and isinstance(
                controller.binding, realtime.BindingTable
            )
        controller.close()


def test_a_long_bind_says_what_it_waits_for(capfd: pytest.CaptureFixture[str]) -> None:
    with realtime.Host() as host:
        quick = realtime.Controller(
            hz=10,
            inputs={"q": inputs.joints("near:servos")},
            session=host,
            name="quick",
        )
        with connect("near", GIMBAL, session=host)[0]:
            quick.bind("near")
            quick.close()
        assert "waiting for" not in capfd.readouterr().err
        controller = realtime.Controller(
            hz=10,
            inputs={"q": inputs.joints("late:servos")},
            session=host,
            name="patient",
            timeout=None,
        )
        thread = threading.Thread(target=lambda: controller.bind("late"), daemon=True)
        thread.start()
        time.sleep(1.0)
        assert "waiting for" not in capfd.readouterr().err
        time.sleep(3.0)
        err = capfd.readouterr().err
        assert err.count("waiting for robot late to declare its parts") == 1, err
        with connect("late", GIMBAL, session=host)[0]:
            thread.join(WAIT)
            assert not thread.is_alive()
        controller.close()


def test_bind_overrides_the_timeout_of_its_controller() -> None:
    with realtime.Host() as host:
        controller = realtime.Controller(
            hz=10,
            inputs={"q": inputs.joints("absent:servos")},
            session=host,
            name="hurried",
            timeout=None,
        )
        started = time.monotonic()
        with pytest.raises(TimeoutError, match="absent"):
            controller.bind("absent", timeout=0.3)
        assert time.monotonic() - started < 5.0
        with pytest.raises(ValueError, match='"controller"'):
            controller.bind("absent", timeout="later")  # pyright: ignore[reportArgumentType]
        controller.close()


def test_bind_takes_the_controller_timeout_by_name() -> None:
    with realtime.Host() as host:
        controller = realtime.Controller(
            hz=10,
            inputs={"q": inputs.joints("absent:servos")},
            session=host,
            name="named",
            timeout=0.3,
        )
        with pytest.raises(TimeoutError, match="absent"):
            controller.bind("absent", timeout="controller")
        controller.close()


def test_an_optional_input_that_may_not_go_blank_is_refused_at_once() -> None:
    with realtime.Host() as host:
        controller = realtime.Controller(
            hz=10,
            inputs={
                "left": inputs.joints(
                    "gimbal-left:servos", optional=True, allow=["hold"]
                )
            },
            session=host,
            name="eager",
            timeout=None,
        )
        started = time.monotonic()
        with pytest.raises(realtime.BindingRefused, match=r'allow=\["blank"\]'):
            controller.bind()
        assert time.monotonic() - started < 5.0
        controller.close()


def test_a_wait_without_a_timeout_stops_on_ctrl_c() -> None:
    with realtime.Host() as host:
        controller = realtime.Controller(
            hz=10,
            inputs={"q": inputs.joints("absent:servos")},
            session=host,
            name="interrupted",
            timeout=None,
        )
        timer = threading.Timer(0.5, _thread.interrupt_main)
        timer.start()
        try:
            with pytest.raises(KeyboardInterrupt):
                controller.bind("absent")
        finally:
            timer.cancel()
            controller.close()


def test_a_lockstep_robot_reads_each_steps_command_from_its_part() -> None:
    gym = pytest.importorskip("gymnasium")
    import rlmesh.numpy

    with realtime.Host() as host:
        robot = realtime.Robot("arm1", session=host, clock=realtime.Clock.LOCKSTEP)
        servos = robot.add("servos", SERVOS)
        robot.connect()
        q = np.zeros(2, np.float32)

        def step() -> Any:
            nonlocal q
            q = np.asarray(servos.due(), np.float32)
            servos.publish(pos=q)
            return 1.0, False, False

        def reset(seed: int | None, options: Any) -> None:
            servos.publish(pos=q)

        with pytest.raises(realtime.SessionException, match="inside its step"):
            servos.due()
        with pytest.raises(
            TypeError, match=r"edge_stats\(\) is for a wall-clock robot"
        ):
            servos.edge_stats()
        robot.serve(step, reset, background=True)
        env = rlmesh.numpy.RemoteEnv(f"{host.address}/arm1")
        try:
            assert isinstance(env, gym.Env)
            env.reset(seed=0)
            obs, reward, *_ = env.step({"servos": np.array([0.5, -0.5], np.float32)})
            assert obs["servos"].tolist() == [0.5, -0.5] and reward == 1.0
            assert servos.tick is None and not servos.safe
        finally:
            env.close()
            robot.close()


def test_a_lockstep_robot_declares_steps_and_delivers_event_parts() -> None:
    pytest.importorskip("gymnasium")
    import rlmesh.numpy

    with realtime.Host() as host:
        robot = realtime.Robot("scored", session=host, clock="lockstep")
        servos = robot.add("servos", SERVOS)
        score = robot.add("score", parts.Reward())
        task = robot.add("task", parts.Text())
        robot.connect()

        def step() -> Any:
            servos.publish(pos=np.asarray(servos.due(), np.float32))
            score.publish(0.25)
            task.publish("reach")
            return 1.0, False, False

        def reset(seed: int | None, options: Any) -> None:
            servos.publish(pos=np.zeros(2, np.float32))
            task.publish("start")

        robot.serve(step, reset, background=True)
        env = rlmesh.numpy.RemoteEnv(f"{host.address}/scored")
        try:
            obs, _ = env.reset(seed=0)
            assert obs["task"] == "start"
            obs, *_ = env.step({"servos": np.array([0.5, -0.5], np.float32)})
            assert obs["task"] == "reach" and float(obs["score"]) == 0.25
        finally:
            env.close()
            robot.close()


def test_a_wall_clock_robot_is_not_served() -> None:
    with (
        realtime.Host() as host,
        connect("wall", GIMBAL, session=host, clock="wall")[0] as robot,
    ):
        with pytest.raises(RuntimeError, match=r"clock=Clock\.LOCKSTEP"):
            robot.serve(lambda: None)
