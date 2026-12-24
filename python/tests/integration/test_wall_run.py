# Every wait is on an event or a condition; nothing asserts on how long anything took.

from __future__ import annotations

import contextlib
import dataclasses
import signal
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from typing import Any, cast

import gymnasium
import numpy as np
import pytest
import rlmesh
import rlmesh.adapters as adapt
import rlmesh.numpy
from live_support import served_model, wait_until
from rlmesh import parts
from rlmesh.adapters import resolver
from rlmesh.parts import Command, Safe

WAIT = 20.0
CLOCK = rlmesh.Clock.wall(tick_hz=20, replan_every=4)

GRIPPER = adapt.Actuator(adapt.ACTION_GRIPPER, dim=1, range=(0, 1), polarity="open")

SPEC = adapt.ModelSpec(
    input={
        "primary": adapt.Image(
            role=adapt.IMAGE_PRIMARY, height=4, width=4, fit="stretch"
        ),
        "wrist": adapt.Image(role=adapt.IMAGE_WRIST, height=4, width=4, fit="stretch"),
        "instruction": adapt.Text(adapt.INSTRUCTION),
        "state": adapt.Concat(
            adapt.State(adapt.EEF_POS, dim=3, unit=1, frame="robot_base"),
            adapt.State(
                adapt.EEF_ROT, encoding="axis_angle", unit=1, frame="robot_base"
            ),
            adapt.State(adapt.GRIPPER_POS, dim=1, range=(0, 1), polarity="open"),
        ),
    },
    output=adapt.Action(
        adapt.Actuator(
            adapt.ACTION_DELTA_POS,
            dim=3,
            unit=1.0,
            frame="robot_base",
            reference="current",
        ),
        adapt.Actuator(
            adapt.ACTION_DELTA_ROT,
            dim=3,
            encoding="axis_angle",
            unit=1.0,
            frame="robot_base",
            reference="current",
        ),
        adapt.Actuator(adapt.ACTION_GRIPPER, dim=1, range=(0, 1), polarity="open"),
    ),
)


class Policy(rlmesh.numpy.Model):
    spec = SPEC
    native_chunk = 8

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[Any] = []

    def predict(self, observation: Any) -> Any:
        return self.predict_chunk(observation, 1)[0]

    def predict_chunk(self, observation: Any, horizon: int) -> Any:
        self.seen.append(observation)
        return np.tile(np.arange(7, dtype=np.float32) / 100, (8, 1))


class Arm:
    def __init__(self, host: rlmesh.Host) -> None:
        self.robot = rlmesh.numpy.Robot("arm", session=host)
        camera = parts.Camera(hz=30, width=8, height=6)
        self.cameras = [
            self.robot.add(path, camera) for path in ("scene/cam", "wrist/cam")
        ]
        self.tcp = self.robot.add(
            "tcp",
            parts.Pose(
                frame="robot_base",
                child="tool0",
                hz=100,
                command=Command.DELTA,
                safe=Safe.STOP,
                max_action_age_ms=5000,
                hold_max_ms=5000,
            ),
        )
        self.gripper = self.robot.add(
            "gripper",
            parts.Gripper(
                hz=100,
                command=Command.POSITION,
                safe=Safe.HOLD,
                max_action_age_ms=5000,
                hold_max_ms=5000,
            ),
        )
        self.task = self.robot.add("task", parts.Text())
        self.robot.connect()
        self.stop = threading.Event()
        self.commanded = threading.Event()
        self.commands: list[Any] = []
        self.grips: list[float] = []
        self.loop = threading.Thread(target=self._loop, daemon=True)
        self.loop.start()

    def _loop(self) -> None:
        while not self.stop.wait(0.01):
            for camera in self.cameras:
                camera.publish(np.zeros((6, 8, 3), np.uint8))
            self.tcp.publish(
                pos=np.array([0.1, 0.2, 0.3], np.float32),
                rot=np.array([0, 0, 0, 1], np.float32),
            )
            self.gripper.publish(np.array([0.5], np.float32))
            self.task.publish("pick the cube")
            command = self.tcp.due()
            if command is not None:
                self.commands.append(command)
                self.commanded.set()
            grip = self.gripper.due()
            if grip is not None:
                self.grips.append(float(np.asarray(grip)[0]))

    def received(self) -> int:
        return self.tcp.edge_stats()["received"] + self.gripper.edge_stats()["received"]

    def close(self) -> None:
        self.stop.set()
        self.loop.join(WAIT)
        self.robot.close()


@pytest.fixture
def arm() -> Iterator[Arm]:
    with rlmesh.Host() as host:
        arm = Arm(host)
        try:
            yield arm
        finally:
            arm.close()


class Record(rlmesh.RunHooks):
    def __init__(self, steps: int = 3) -> None:
        self.steps = steps
        self.calls: list[str] = []
        self.events: list[rlmesh.StepEvent] = []
        self.results: list[rlmesh.RunResult] = []
        self.first = threading.Event()

    def on_run_start(self, context: Any) -> None:
        self.calls.append("run_start")

    def on_episode_start(self, *, episode: int, seed: int | None) -> None:
        self.calls.append("episode_start")

    def on_episode_end(self, result: rlmesh.EpisodeResult) -> None:
        self.calls.append("episode_end")

    def transform_action(self, action: Any, *, episode: int, step: int) -> Any:
        self.calls.append("transform_action")
        return np.concatenate([action[:6], np.array([1.0], np.float32)])

    def on_step(self, event: rlmesh.StepEvent) -> None:
        self.calls.append("step")
        self.events.append(event)
        self.first.set()
        if len(self.events) >= self.steps:
            raise rlmesh.StopRun("enough")

    def on_run_end(self, result: rlmesh.RunResult) -> None:
        self.calls.append("run_end")
        self.results.append(result)


def notes(result: rlmesh.RunResult) -> Sequence[str]:
    return [advisory.message for advisory in result.advisories]


def test_a_vla_spec_drives_a_robot_by_the_roles_its_parts_give(arm: Arm) -> None:
    arm.robot.arm()
    hooks = Record()
    with closing(Policy()) as model:
        result = model.run(
            arm.robot.address, clock=CLOCK, hooks=hooks, instruction="stack the cups"
        )
        seen = model.seen[0]
    assert arm.commanded.wait(WAIT)
    assert set(arm.commands[0]) == {"pos", "rot"}
    np.testing.assert_allclose(arm.commands[0]["pos"], [0.0, 0.01, 0.02], atol=1e-6)

    assert seen["instruction"] == "stack the cups"
    assert seen["primary"].shape == (4, 4, 3)
    np.testing.assert_allclose(seen["state"], [0.1, 0.2, 0.3, 0, 0, 0, 0.5], atol=1e-6)

    assert result.episodes == ()
    assert result.stop_reason == "enough"
    assert result.wall is not None
    assert result.wall.starts == 3
    assert result.wall.chunks_sent >= 3
    assert result.wall.duration > 0
    assert set(result.wall.skipped) == {
        "busy_skip",
        "waiting_for",
        "stale_input",
        "decode",
        "no_lease",
        "publisher_gone",
        "parked",
    }
    assert str(result.clock).startswith("clock     wall, 20 Hz ticks (given)")
    for line in (
        "image/primary is read from arm:scene/cam (camera)",
        "proprio/eef_pos is read from arm:tcp (pose, field pos)",
        "action/gripper commands arm:gripper (gripper, position)",
    ):
        assert line in notes(result)

    assert hooks.calls[0] == "run_start"
    assert hooks.calls[-1] == "run_end"
    assert set(hooks.calls) == {"run_start", "transform_action", "step", "run_end"}
    assert hooks.calls.count("transform_action") == 3 * 8
    assert [event.step for event in hooks.events] == [0, 1, 2]
    np.testing.assert_allclose(hooks.events[0].action[6], 1.0)
    np.testing.assert_allclose(
        cast("Any", hooks.events[0].read(adapt.EEF_POS)), [0.1, 0.2, 0.3], atol=1e-6
    )
    assert hooks.results == [result]


@pytest.mark.parametrize("name", ["custom", "degrees"])
def test_a_run_says_that_nothing_checks_the_model_s_own_packing(
    arm: Arm, name: str
) -> None:
    turned = adapt.CustomEncoding(
        "axis_angle", to_base=lambda turn: np.asarray(turn) * 57.3, name=name
    )
    moves, turns, grips = SPEC.output.components
    turns = dataclasses.replace(turns, encoding=turned)

    class Turned(Policy):
        spec = dataclasses.replace(SPEC, output=adapt.Action(moves, turns, grips))

    arm.robot.arm()
    with closing(Turned()) as model:
        result = model.run(
            arm.robot.address, clock=CLOCK, mode="shadow", hooks=Record()
        )
    said = [line for line in notes(result) if "own encoding" in line]
    assert len(said) == 1, notes(result)
    assert "action/delta_eef_rot" in said[0]
    assert "nothing checks" in said[0]


def test_a_shadow_run_on_an_armed_free_robot_moves_nothing(arm: Arm) -> None:
    arm.robot.arm()
    with closing(Policy()) as model:
        result = model.run(
            arm.robot.address, clock=CLOCK, mode="shadow", hooks=Record()
        )
        assert len(model.seen) == 3
    assert result.wall is not None
    assert result.wall.shadow_predictions == 3
    assert result.wall.chunks_sent == 0
    assert (arm.received(), arm.commands) == (0, [])


def test_an_operator_run_takes_the_robot_and_gives_it_back(arm: Arm) -> None:
    arm.robot.arm()
    operator_done = threading.Event()

    class Driving(Record):
        def __init__(self) -> None:
            super().__init__()
            self.after = 0

        def on_step(self, event: rlmesh.StepEvent) -> None:
            self.first.set()
            if operator_done.is_set():
                self.after += 1
                if self.after >= 2:
                    raise rlmesh.StopRun

    driving = Driving()
    with (
        ThreadPoolExecutor(1) as pool,
        closing(Policy()) as model,
        closing(Policy()) as operator,
    ):
        run = pool.submit(
            model.run, arm.robot.address, clock=CLOCK, hooks=driving, duration=60
        )
        assert driving.first.wait(WAIT)
        operated = operator.run(
            arm.robot.address, clock=CLOCK, priority="operator", hooks=Record(steps=8)
        )
        operator_done.set()
        drove = run.result(WAIT)
    assert operated.wall is not None
    assert operated.wall.chunks_sent >= 8
    assert drove.wall is not None
    assert drove.wall.skipped["parked"] > 0
    assert drove.wall.parked > 0


OPERATOR = """
import ctypes, sys, time
import numpy as np
import rlmesh, rlmesh.numpy
from rlmesh.adapters import Action, Actuator, ModelSpec

address, where = sys.argv[1:]
calls = 0


def predict(obs):
    global calls
    calls += 1
    if calls == 3:
        print("inside", flush=True)
        if where == "hung":
            time.sleep(3600)
        if where == "holding the GIL":
            ctypes.PyDLL(None).sleep(3600)
    return np.array([1.0], np.float32)


grip = Actuator("action/gripper", dim=1, range=(0, 1), polarity="open")
model = rlmesh.numpy.Model(predict, spec=ModelSpec({}, Action(grip)))
try:
    model.run(address, clock=rlmesh.Clock.wall(tick_hz=20), priority="operator")
except KeyboardInterrupt as stopped:
    assert isinstance(stopped, rlmesh.Interrupted)
    assert stopped.result.wall is not None
    print("interrupted", flush=True)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize("where", ["between", "hung", "holding the GIL"])
def test_ctrl_c_gives_the_robot_back_at_once_and_a_second_ends_the_program(
    arm: Arm, where: str
) -> None:
    arm.robot.arm()
    grips = arm.grips
    spec = adapt.ModelSpec({}, adapt.Action(GRIPPER))
    model = rlmesh.numpy.Model(lambda obs: np.array([0.25], np.float32), spec=spec)
    done = threading.Event()

    class Until(rlmesh.RunHooks):
        def on_step(self, event: rlmesh.StepEvent) -> None:
            if done.is_set():
                raise rlmesh.StopRun

    clock = rlmesh.Clock.wall(tick_hz=20)
    with ThreadPoolExecutor(1) as pool, closing(model):
        run = pool.submit(
            model.run, arm.robot.address, clock=clock, hooks=Until(), duration=60
        )
        operator = None
        try:
            wait_until("the model driving", lambda: 0.25 in grips)
            operator = subprocess.Popen(
                [sys.executable, "-c", OPERATOR, arm.robot.address, where],
                stdout=subprocess.PIPE,
                text=True,
            )
            assert operator.stdout is not None
            assert operator.stdout.readline() == "inside\n"
            wait_until("the operator driving", lambda: grips[-1] == 1.0)
            operator.send_signal(signal.SIGINT)
            wait_until("the model driving again", lambda: grips[-1] == 0.25)
            if where == "holding the GIL":
                assert operator.poll() is None
                operator.send_signal(signal.SIGINT)
                assert operator.wait(WAIT) == -signal.SIGINT
            else:
                assert operator.stdout.readline() == "interrupted\n"
                assert operator.wait(WAIT) == 0
        finally:
            done.set()
            if operator is not None:
                operator.kill()
                operator.communicate()
            run.result(WAIT)


def test_a_ctrl_c_while_the_run_reads_the_spec_stays_one(
    arm: Arm, monkeypatch: pytest.MonkeyPatch
) -> None:
    presses = iter([signal.SIGINT])
    read = resolver.spec_text

    def pressed(spec: Any) -> str:
        for press in presses:
            signal.raise_signal(press)
        return read(spec)

    monkeypatch.setattr(resolver, "spec_text", pressed)
    spec = adapt.ModelSpec({}, adapt.Action(GRIPPER))
    model = rlmesh.numpy.Model(lambda obs: np.array([1.0], np.float32), spec=spec)
    with closing(model), pytest.raises(KeyboardInterrupt):
        clock = rlmesh.Clock.wall(tick_hz=20)
        model.run(arm.robot.address, clock=clock, duration=10)


LONG = 20_000


class LongEnv(gymnasium.Env[int, int]):
    observation_space = action_space = gymnasium.spaces.Discrete(2)
    steps = 0

    def reset(self, **_: Any) -> tuple[int, dict[str, Any]]:
        return 0, {}

    def step(self, action: int) -> tuple[int, float, bool, bool, dict[str, Any]]:
        self.steps += 1
        return 0, 0.0, self.steps == LONG, False, {}


@pytest.mark.parametrize(
    ("asked", "of"),
    [
        ("FacadeHookRelay.observes", "env"),
        ("FacadeHookRelay.transforms_actions", "env"),
        ("FacadeHookRelay.observes", "robot"),
        ("EnvTarget.robot_address", "robot"),
    ],
)
def test_a_ctrl_c_while_the_run_asks_its_hooks_ends_it(
    arm: Arm, monkeypatch: pytest.MonkeyPatch, asked: str, of: str
) -> None:
    # A second one would end the tests' own process.
    presses = iter([signal.SIGINT])

    def pressed(_: object) -> None:
        for press in presses:
            signal.raise_signal(press)

    name = f"rlmesh._models._facade.{asked}"
    monkeypatch.setattr(name, property(pressed) if "address" in asked else pressed)
    env = LongEnv()
    with closing(rlmesh.numpy.Model(lambda obs: 0)) as model:
        with pytest.raises(KeyboardInterrupt):
            if of == "env":
                model.run(env, seeds=[0], hooks=rlmesh.RunHooks())
            else:
                arm.robot.arm()
                clock = rlmesh.Clock.wall(tick_hz=20)
                model.spec = adapt.ModelSpec({}, adapt.Action(GRIPPER))
                model.run(arm.robot.address, clock=clock, hooks=Record(), duration=10)
    assert env.steps < LONG


SERVES_DURING_A_RUN = """
import sys, threading, time
import gymnasium
import numpy as np
import rlmesh, rlmesh.numpy
from rlmesh.adapters import Action, Actuator, ModelSpec


class Env(gymnasium.Env):
    observation_space = action_space = gymnasium.spaces.Discrete(2)


def serve():
    up = threading.Event()
    rlmesh._rlmesh.set_ready_hook(lambda _: up.set())
    server = rlmesh.EnvServer(Env(), ":0")
    serving = threading.Thread(target=server.serve)
    serving.start()
    up.wait()
    server.shutdown()
    serving.join()


class Once(rlmesh.RunHooks):
    def on_step(self, event):
        serve()
        raise rlmesh.StopRun


grip = Actuator("action/gripper", dim=1, range=(0, 1), polarity="open")
model = rlmesh.numpy.Model(
    lambda obs: np.array([1.0], np.float32), spec=ModelSpec({}, Action(grip))
)
model.run(sys.argv[1], clock=rlmesh.Clock.wall(tick_hz=20), hooks=Once())
try:
    print("over", flush=True)
    time.sleep(60)
except KeyboardInterrupt:
    print("interrupted", flush=True)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_ctrl_c_still_reaches_a_program_that_served_an_env_during_a_run(
    arm: Arm,
) -> None:
    arm.robot.arm()
    with subprocess.Popen(
        [sys.executable, "-c", SERVES_DURING_A_RUN, arm.robot.address],
        stdout=subprocess.PIPE,
        text=True,
    ) as program:
        try:
            assert program.stdout is not None
            assert program.stdout.readline() == "over\n"
            program.send_signal(signal.SIGINT)
            assert program.stdout.readline() == "interrupted\n"
            assert program.wait(WAIT) == 0
        finally:
            program.kill()


def test_a_model_runs_by_the_spec_it_has_when_the_run_starts(arm: Arm) -> None:
    arm.robot.arm()
    silent = adapt.Actuator(adapt.ACTION_GRIPPER, dim=1)
    closes = adapt.Actuator(adapt.ACTION_GRIPPER, dim=1, range=(0, 1), polarity="close")
    model = rlmesh.numpy.Model(
        lambda obs: np.array([1.0], np.float32),
        spec=adapt.ModelSpec({}, adapt.Action(silent)),
    )
    clock = rlmesh.Clock.wall(tick_hz=20)
    with closing(model):
        with pytest.raises(adapt.AdapterResolutionError, match="polarity"):
            model.run(arm.robot.address, clock=clock, hooks=Two())
        assert arm.grips == []
        model.spec = adapt.ModelSpec({}, adapt.Action(closes), allow=("flip_gripper",))
        hooks = Two(until=lambda: arm.grips)
        model.run(arm.robot.address, clock=clock, hooks=hooks, duration=WAIT)
    assert set(arm.grips) == {0.0}, "one is closed to this model"


def test_the_line_a_refusal_prints_is_python_that_the_run_takes(arm: Arm) -> None:
    arm.robot.arm()
    turn = adapt.Rotation(encoding="axis_angle", value=(0.0, 0.0, 1.0))
    unsaid = adapt.State(adapt.EEF_ROT, encoding="quat_wxyz", post_rotate=turn)
    model = rlmesh.numpy.Model(
        lambda obs: np.zeros(1, np.float32),
        spec=adapt.ModelSpec({"turn": unsaid}, adapt.Action(GRIPPER)),
    )
    clock = rlmesh.Clock.wall(tick_hz=20)
    with closing(model):
        with pytest.raises(adapt.AdapterResolutionError) as refused:
            model.run(arm.robot.address, clock=clock, hooks=Two())
        printed = [x for x in str(refused.value).splitlines() if "State(" in x]
        said = eval(printed[0], vars(adapt))
        assert said == dataclasses.replace(unsaid, frame="robot_base")
        model.spec = adapt.ModelSpec({"turn": said}, adapt.Action(GRIPPER))
        model.run(arm.robot.address, clock=clock, hooks=Two())


def test_a_role_no_part_gives_names_the_parts_a_custom_input_reads() -> None:
    spec = adapt.ModelSpec(
        input={"pose": adapt.State(adapt.EEF_POS, dim=3)},
        output=adapt.Action(GRIPPER),
    )
    hooks = Record()
    with rlmesh.Host() as host, rlmesh.numpy.Robot("arm", session=host) as robot:
        robot.add("skin", parts.Tactile(shape=(4,), hz=50))
        robot.add(
            "gripper", parts.Gripper(hz=50, command=Command.POSITION, safe=Safe.HOLD)
        )
        robot.connect()
        model = rlmesh.numpy.Model(lambda obs: np.zeros(1, np.float32), spec=spec)
        with closing(model), pytest.raises(adapt.AdapterResolutionError) as refused:
            model.run(robot.address, clock=CLOCK, hooks=hooks)
    message = str(refused.value)
    assert "proprio/eef_pos" in message
    assert "skin (tactile)" in message
    assert "custom input" in message
    assert hooks.calls == ["run_start", "run_end"]


class Two(rlmesh.RunHooks):
    """Stops the run at its second predict or the first one after `until`, and keeps what the
    model was given."""

    def __init__(self, until: Callable[[], Any] = lambda: True) -> None:
        self.observations: list[Any] = []
        self.until = until

    def on_step(self, event: rlmesh.StepEvent) -> None:
        self.observations.append(event.observation)
        if event.step >= 1 and self.until():
            raise rlmesh.StopRun


@pytest.mark.parametrize("served", [False, True])
@pytest.mark.parametrize("spec", [SPEC, rlmesh.NO_ADAPTER], ids=["spec", "no_adapter"])
def test_a_model_with_or_without_a_spec_runs_here_or_served(
    arm: Arm, spec: Any, served: bool
) -> None:
    arm.robot.arm()
    model = rlmesh.numpy.Model(lambda obs: np.zeros(7, np.float32), spec=spec)
    with contextlib.ExitStack() as stack:
        if served:
            address = stack.enter_context(served_model(model))
            model = rlmesh.numpy.Model(address)
        stack.callback(model.close)
        hooks = Two(until=arm.commanded.is_set)
        clock = rlmesh.Clock.wall(tick_hz=20)
        result = model.run(arm.robot.address, clock=clock, hooks=hooks, duration=WAIT)
    assert result.wall is not None
    assert arm.commanded.is_set(), (result.wall, arm.tcp.edge_stats())
    assert set(hooks.observations[0]) == {
        "scene.cam",
        "wrist.cam",
        "tcp",
        "gripper",
        "task",
    }


def test_a_custom_input_reads_a_part_as_the_robot_sends_it(arm: Arm) -> None:
    arm.robot.arm()
    given: list[Any] = []

    def predict(observation: Any) -> Any:
        given.append(observation["height"])
        return np.zeros(1, np.float32)

    spec = adapt.ModelSpec(
        input={"height": adapt.Custom(transform=lambda obs: obs["tcp"]["pos"][2:])},
        output=adapt.Action(GRIPPER),
    )
    with closing(rlmesh.numpy.Model(predict, spec=spec)) as model:
        model.run(arm.robot.address, clock=rlmesh.Clock.wall(tick_hz=20), hooks=Two())
    np.testing.assert_allclose(given[0], [0.3], atol=1e-6)


def test_a_run_that_resumes_on_its_own_drives_again_after_an_operator_failed(
    arm: Arm,
) -> None:
    arm.robot.arm()
    failed = threading.Event()

    class Driving(Record):
        def on_step(self, event: rlmesh.StepEvent) -> None:
            self.first.set()
            if failed.is_set():
                raise rlmesh.StopRun

    class Fails(Policy):
        def predict_chunk(self, observation: Any, horizon: int) -> Any:
            if len(self.seen) == 2:
                raise RuntimeError("the device went away")
            return super().predict_chunk(observation, horizon)

    driving = Driving()
    with (
        ThreadPoolExecutor(1) as pool,
        closing(Policy()) as model,
        closing(Fails()) as operator,
    ):
        address = arm.robot.address
        run = pool.submit(
            model.run,
            address,
            clock=CLOCK,
            hooks=driving,
            resume="auto",
            duration=60,
        )
        assert driving.first.wait(WAIT)
        with pytest.raises(RuntimeError, match="device went away"):
            operator.run(address, clock=CLOCK, priority="operator")
        failed.set()
        assert run.result(WAIT).stop_reason is not None


def test_a_run_with_no_start_says_what_it_waited_for(arm: Arm) -> None:
    with closing(Policy()) as model:
        result = model.run(arm.robot.address, clock=CLOCK, duration="200ms")
        assert result.wall is not None
        assert result.wall.starts == 0
        assert "DISARMED" in (result.wall.waited_for or "")
        assert repr(result).startswith("RunResult(no predict in 0.")
        assert "DISARMED" in repr(result)
        with pytest.raises(ValueError, match="60"):
            model.run(arm.robot.address, clock=CLOCK, duration="60")


def test_a_wall_clock_run_is_not_recorded_as_episodes(arm: Arm, tmp_path: Any) -> None:
    arm.robot.arm()
    with closing(Policy()) as model, rlmesh.Recorder() as recorder:
        hooks = recorder.capture(model="vla", env="arm")
        with pytest.raises(ValueError, match="no episodes"):
            model.run(arm.robot.address, clock=CLOCK, hooks=hooks)
        assert model.seen == []
        result = model.run(arm.robot.address, clock=CLOCK, hooks=Record())
    with pytest.raises(ValueError, match="no episodes"):
        result.save(tmp_path / "bundle")
    with pytest.raises(ValueError, match="no episodes"):
        rlmesh.RunResult.merge([result])
    assert "predicts" in repr(result)


def test_the_lines_a_refusal_prints_build_the_spec_that_runs() -> None:
    degree = 0.017453292519943295

    class Turns(rlmesh.numpy.Model):
        native_chunk = 4

        def predict(self, observation: Any) -> Any:
            return self.predict_chunk(observation, 1)[0]

        def predict_chunk(self, observation: Any, horizon: int) -> Any:
            return np.tile(np.array([np.pi / 2] * 2, np.float32), (4, 1))

    def spec(line: adapt.Actuator, *allow: str) -> adapt.ModelSpec:
        return adapt.ModelSpec(input={}, output=adapt.Action(line), allow=allow)

    raw = adapt.Actuator(
        adapt.ACTION_JOINT_POS,
        dim=2,
        labels=["a", "b"],
        unit=1.0,
        scale=[1 / degree, -1 / degree],
    )
    with rlmesh.Host() as host:
        robot = rlmesh.numpy.Robot("arm", session=host)
        arm = robot.add(
            "arm",
            parts.Joints(
                names=["a", "b"], hz=100, command=Command.POSITION, safe=Safe.HOLD
            ),
        )
        with closing(robot):
            robot.connect()
            robot.arm()
            with pytest.raises(
                ValueError, match="no robot is told that far"
            ) as refused:
                Turns(spec=spec(raw)).run(robot.address, clock=CLOCK, duration=WAIT)
            text = str(refused.value)
            assert '"convert_units"' in text, text
            line = next(line for line in text.splitlines() if line.startswith("    "))
            pasted = eval(line, {"Actuator": adapt.Actuator})
            assert pasted.scale == raw.scale and pasted.unit == 0.0174533
            model = Turns(spec=spec(pasted, "convert_units"))
            with ThreadPoolExecutor(1) as pool:
                run = pool.submit(model.run, robot.address, clock=CLOCK, duration=2)
                dues: list[Any] = []

                def commanded() -> bool:
                    if (due := arm.due()) is not None:
                        dues.append(np.asarray(due))
                    return bool(dues) or run.done()

                wait_until("a command", commanded)
                assert np.allclose(dues[0], [np.pi / 2, -np.pi / 2], atol=1e-4)
                run.result(WAIT)
