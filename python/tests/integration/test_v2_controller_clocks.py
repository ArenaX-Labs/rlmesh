from __future__ import annotations

import sys
import threading
import time
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
import pytest
import rlmesh
import rlmesh.numpy
from live_support import session_of
from rlmesh import spaces
from rlmesh._rlmesh import episode_seed
from rlmesh.numpy import realtime as v2
from rlmesh.numpy.realtime import Command, Safe, actions, inputs, parts, results
from typed_results import check

ARM = parts.Joints(names=["a", "b"], hz=100, command=Command.POSITION, safe=Safe.STOP)


def reach(session: v2.Host | str, name: str = "reach") -> v2.Controller:
    return v2.Controller(
        hz=25,
        inputs={"q": inputs.joints("arm", fields=["pos"])},
        actions={
            "arm": actions.joints("arm", command=Command.POSITION, hz=100, chunk=4)
        },
        session=session,
        name=name,
    )


def predict(obs: v2.Observation) -> dict[str, Any]:
    assert obs["q"].shape == (2,)
    return {"arm": np.ones((4, 2), np.float32)}


class Sim:
    def __init__(self, host: v2.Host, name: str = "sim", length: int = 10) -> None:
        self.robot = v2.Robot(name, session=host, clock=v2.Clock.LOCKSTEP)
        self.arm = self.robot.add("arm", ARM)
        self.robot.connect()
        self.length = length
        self.q = np.zeros(2, np.float32)
        self.t = 0
        self.seeds: list[int | None] = []
        self.rewards: list[float] = []
        self.steps = 0

    def serve(self) -> None:
        self.robot.serve(self.step, self.reset, background=True)

    def step(self) -> Any:
        self.q = self.q + 0.5 * (self.arm.due() - self.q)
        self.t += 1
        self.steps += 1
        self.arm.publish(pos=self.q)
        reward = -float(np.abs(1 - self.q).sum())
        self.rewards.append(reward)
        return reward, False, self.t >= self.length

    def reset(self, seed: int | None, options: Any) -> None:
        self.seeds.append(seed)
        self.q = np.full(2, 0.0 if seed is None else (seed % 7) / 10, np.float32)
        self.t = 0
        self.arm.publish(pos=self.q)


class Arm:
    def __init__(self, host: v2.Host, name: str = "ur10e") -> None:
        self.robot = v2.Robot(name, session=host)
        self.arm = self.robot.add("arm", ARM)
        self.robot.connect()
        self.played = 0
        self._stop = threading.Event()
        self._loop = threading.Thread(target=self._run, daemon=True)
        self._loop.start()

    def _run(self) -> None:
        q = np.zeros(2, np.float32)
        rate = v2.Rate(100)
        while not self._stop.is_set():
            self.arm.publish(pos=q)
            target = self.arm.due()
            if target is not None:
                self.played += 1
                q = np.asarray(target, np.float32)
            rate.sleep()

    def close(self) -> None:
        self._stop.set()
        self._loop.join()
        self.robot.close()


def test_one_predict_runs_a_lockstep_robot_and_a_wall_clock_robot() -> None:
    with v2.Host() as host:
        sim = Sim(host)
        sim.serve()
        arm = Arm(host)
        arm.robot.rearm("ur10e")
        try:
            with reach(host) as controller:
                stats = controller.bind("sim").run(predict, episodes=2, seed=3)
                assert controller.clock is v2.Clock.LOCKSTEP
                assert (
                    controller.holds
                    and controller.events() == []
                    and controller.held == []
                )
            assert stats["clock"] == "lockstep"
            check(stats, results.LockstepStats, "run()")
            assert [e["steps"] for e in stats["episodes"]] == [10, 10]
            assert [e["return"] for e in stats["episodes"]] == [
                sum(sim.rewards[:10]),
                sum(sim.rewards[10:]),
            ]
            assert all(
                e["truncated"] and not e["terminated"] for e in stats["episodes"]
            )

            with reach(host, "reach-wall") as controller:
                stats = controller.bind("ur10e").run(predict, duration=1.5)
                assert controller.clock is v2.Clock.WALL
            assert stats["clock"] == "wall"
            check(stats, results.ControllerStats, "run()")
            assert stats["completions"] > 0
            assert arm.played > 0, "the arm played the chunks"
        finally:
            arm.close()
            sim.robot.close()


def test_a_seed_runs_the_same_episodes_again() -> None:
    with v2.Host() as host:
        sim = Sim(host)
        sim.serve()
        try:
            with reach(host) as controller:
                controller.bind("sim")
                first = controller.run(predict, episodes=3, seed=11)
                first_seeds, sim.seeds = sim.seeds, []
                again = controller.run(predict, episodes=3, seed=11)
                assert again == first
                assert sim.seeds == first_seeds
                assert first_seeds == [episode_seed(11, "sim", i) for i in range(3)]
                assert len(set(first_seeds)) == 3
                sim.seeds = []
                controller.run(predict)
                assert sim.seeds == [None]
        finally:
            sim.robot.close()


def test_a_seed_draws_the_episodes_a_model_run_draws() -> None:
    class Seeded(gym.Env):  # type: ignore[misc]
        observation_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)

        def __init__(self) -> None:
            self.seeds: list[int | None] = []
            self.t = 0

        def reset(self, *, seed: int | None = None, options: Any = None) -> Any:
            self.seeds.append(seed)
            self.t = 0
            return np.zeros(2, np.float32), {}

        def step(self, action: Any) -> Any:
            self.t += 1
            return np.zeros(2, np.float32), 1.0, self.t >= 2, False, {}

    env = Seeded()
    server = rlmesh.EnvServer(env, ":0/seeded")
    server.start()
    base = session_of(server.address)
    try:
        box = {"kind": "gym/box", "fields": {"value": ["float32", [2]]}}
        with v2.Controller(
            hz=10,
            inputs={"x": {**box, "at": "obs"}},
            actions={"a": {**box, "at": "action"}},
            session=base,
            name="p",
        ) as controller:
            controller.bind("seeded").run(
                lambda obs: {"a": np.zeros((1, 2), np.float32)}, episodes=3, seed=5
            )
        by_controller, env.seeds = env.seeds, []
        model = rlmesh.numpy.Model(lambda obs: np.zeros(2, np.float32))
        [result] = model.run_routes([server], episodes=3, base_seed=5)
        assert not isinstance(result, Exception), result
        assert env.seeds == by_controller
        assert len(set(by_controller)) == 3
    finally:
        server.shutdown()


class _Trials:
    metadata: ClassVar[dict[str, Any]] = {rlmesh.ENV_RESET_OPTIONS_KEY: ["trial_index"]}

    def __init__(self) -> None:
        from rlmesh import spaces

        self.observation_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.trials: list[int | None] = []
        self.t = 0

    def reset(self, *, seed: int | None = None, options: Any = None) -> Any:
        self.trials.append(rlmesh.trial_index(options))
        self.t = 0
        return np.zeros(2, np.float32), {}

    def step(self, action: Any) -> Any:
        self.t += 1
        return np.zeros(2, np.float32), 1.0, self.t >= 2, False, {}

    def close(self) -> None:
        pass


def test_an_env_declaring_trial_index_gets_the_ordinals_a_model_run_sends() -> None:
    env = _Trials()
    server = rlmesh.EnvServer(env, ":0/trials")
    server.start()
    base = session_of(server.address)
    try:
        box = {"kind": "gym/box", "fields": {"value": ["float32", [2]]}}
        with v2.Controller(
            hz=10,
            inputs={"x": {**box, "at": "obs"}},
            actions={"a": {**box, "at": "action"}},
            session=base,
            name="p",
        ) as controller:
            controller.bind("trials").run(
                lambda obs: {"a": np.zeros((1, 2), np.float32)}, episodes=3, seed=5
            )
        by_controller, env.trials = env.trials, []
        assert by_controller == [0, 1, 2]
        model = rlmesh.numpy.Model(lambda obs: np.zeros(2, np.float32))
        [result] = model.run_routes([server], episodes=3, base_seed=5)
        assert not isinstance(result, Exception), result
        assert env.trials == by_controller
    finally:
        server.shutdown()


def test_a_chunk_of_four_is_four_steps_with_its_rewards_summed() -> None:
    with v2.Host() as host:
        sim = Sim(host, length=8)
        sim.serve()
        played: list[tuple[int, ...]] = []
        try:
            with reach(host) as controller:
                stats = controller.bind("sim").run(
                    predict,
                    on_step=lambda step: played.append(
                        step.actions["arm"]["pos"].shape
                    ),
                )
            assert stats["clock"] == "lockstep"
            assert stats["starts"] == stats["chunks_sent"] == 2
            assert sim.steps == 8
            assert played == [(4, 2), (4, 2)]
            [episode] = stats["episodes"]
            assert episode["steps"] == 8
            assert episode["return"] == sum(sim.rewards)
        finally:
            sim.robot.close()


def test_input_ages_are_session_time_and_never_stale() -> None:
    with v2.Host() as host:
        robot = v2.Robot("eye", session=host, clock=v2.Clock.LOCKSTEP)
        cam = robot.add("cam", parts.Camera(hz=50, width=4, height=4))
        arm = robot.add("arm", ARM)
        robot.connect()
        t = 0

        def publish() -> None:
            arm.publish(pos=np.zeros(2, np.float32))
            if t % 4 == 0:
                cam.publish(np.zeros((4, 4, 3), np.uint8))

        def step() -> Any:
            nonlocal t
            t += 1
            publish()
            return 0.0, False, t >= 8

        def reset(seed: int | None, options: Any) -> None:
            nonlocal t
            t = 0
            publish()

        robot.serve(step, reset, background=True)
        ages: list[float | None] = []
        stale: list[frozenset[str]] = []

        def look(obs: v2.Observation) -> dict[str, Any]:
            ages.append(obs.age_ms("cam"))
            stale.append(obs.meta.stale)
            return {"arm": np.zeros((1, 2), np.float32)}

        try:
            with v2.Controller(
                hz=100,
                inputs={"cam": inputs.camera("cam", max_age_ms=25)},
                actions={
                    "arm": actions.joints("arm", command=Command.POSITION, chunk=1)
                },
                session=host,
            ) as controller:
                controller.bind("eye").run(look)
            assert ages == [0.0, 10.0, 20.0, 30.0] * 2
            assert all(not s for s in stale)
        finally:
            robot.close()


def test_each_clock_refuses_the_other_s_settings_at_once() -> None:
    with v2.Host() as host:
        sim = Sim(host)
        sim.serve()
        arm = Arm(host)
        arm.robot.rearm("ur10e")
        try:
            with reach(host) as controller:
                controller.bind("sim")
                for given, says in [
                    ({"duration": 1.0}, "duration= is for a wall-clock robot"),
                    (
                        {"mode": v2.RunMode.SHADOW},
                        "mode=shadow is for a wall-clock robot",
                    ),
                    ({"resume": v2.Resume.MANUAL}, "resume= is for a wall-clock robot"),
                    ({"episodes": 0}, "episodes=0"),
                ]:
                    started = time.monotonic()
                    with pytest.raises(ValueError, match=says):
                        controller.run(predict, **given)
                    assert time.monotonic() - started < 5, (
                        "refused before its 10 s timeout"
                    )
                assert sim.steps == 0, "nothing was stepped"
            with reach(host, "reach-wall") as controller:
                controller.bind("ur10e")
                for given, says in [
                    ({"episodes": 2}, "episodes= is for a lockstep robot"),
                    ({"seed": 1}, "seed= is for a lockstep robot"),
                ]:
                    with pytest.raises(ValueError, match=says):
                        controller.run(predict, **given)
            with reach(host, "reach-calls") as controller:
                controller.bind("sim")
                with pytest.raises(v2.SessionException, match="runs in lockstep"):
                    controller.acquire()
        finally:
            arm.close()
            sim.robot.close()


def test_a_controller_binding_a_lockstep_robot_among_others_is_refused() -> None:
    with v2.Host() as host:
        sim = Sim(host)
        sim.serve()
        board = v2.Robot("board", session=host)
        board.add("arm", ARM)
        board.connect()
        try:
            both = v2.Controller(
                hz=25,
                inputs={
                    "sim": inputs.joints("sim:arm", fields=["pos"]),
                    "board": inputs.joints("board:arm", fields=["pos"]),
                },
                session=host,
                name="both",
            )
            with both, pytest.raises(v2.BindingRefused, match="sim runs in lockstep"):
                both.bind()
        finally:
            board.close()
            sim.robot.close()


def test_a_lockstep_robot_is_known_by_its_declaration_before_it_serves() -> None:
    with v2.Host() as host:
        sim = Sim(host)
        bound: list[v2.Controller] = []
        controller = reach(host)
        binder = threading.Thread(target=lambda: bound.append(controller.bind("sim")))
        binder.start()
        time.sleep(0.3)
        assert not bound, "waiting for the robot's parts"
        sim.serve()
        binder.join(10)
        try:
            assert bound and controller.clock is v2.Clock.LOCKSTEP
            stats = controller.run(predict)
            assert stats["clock"] == "lockstep" and len(stats["episodes"]) == 1
        finally:
            controller.close()
            sim.robot.close()


def test_a_served_gym_env_is_run_by_a_controller_binding_by_kind() -> None:
    server = rlmesh.EnvServer(gym.make("CartPole-v1"), ":0/cartpole")
    server.start()
    base = session_of(server.address)
    try:
        balance = v2.Controller(
            hz=50,
            inputs={"x": {"kind": "gym/box", "fields": {"value": ["float32", [4]]}}},
            actions={
                "push": {"kind": "gym/discrete", "fields": {"value": ["int64", []]}}
            },
            session=base,
            name="balance",
        )

        def lean(obs: v2.Observation) -> dict[str, Any]:
            return {"push": np.array([int(obs["x"][2] > 0)], np.int64)}

        with balance:
            stats = balance.bind("cartpole").run(lean, episodes=2, seed=0)
            assert balance.clock is v2.Clock.LOCKSTEP
        assert stats["clock"] == "lockstep"
        assert len(stats["episodes"]) == 2
        for episode in stats["episodes"]:
            assert episode["terminated"] or episode["truncated"]
            assert episode["return"] == episode["steps"] > 0
    finally:
        server.shutdown()


def test_a_lockstep_robot_s_participant_address_given_as_a_session_is_refused() -> None:
    with v2.Host() as host:
        sim = Sim(host)
        sim.serve()
        with (
            v2.Controller(
                hz=10,
                inputs={"q": inputs.joints("arm", fields=["pos"])},
                session=f"{host.address}/sim",
                name="reader",
                timeout=4,
            ) as reader,
            pytest.raises(
                v2.BindingRefused, match="participant address, not a session"
            ),
        ):
            reader.bind()
        sim.robot.close()


def test_a_controller_binding_an_env_object_runs_what_a_served_env_runs() -> None:
    def lean(obs: v2.Observation) -> dict[str, Any]:
        return {"push": np.array([int(obs["x"][2] > 0)], np.int64)}

    cart = spaces.Box(-np.inf, np.inf, (4,), np.float32)

    def balance(session: v2.Host | None = None, x: Any = cart) -> v2.Controller:
        return v2.Controller(
            hz=50,
            inputs={"x": x},
            actions={"push": spaces.Discrete(2)},
            session=session,
            timeout=2,
        )

    server = rlmesh.EnvServer(gym.make("CartPole-v1"), ":0/env")
    server.start()
    base = session_of(server.address)
    try:
        explicit = v2.Controller(
            hz=50,
            inputs={"x": {"kind": "gym/box", "fields": {"value": ["float32", [4]]}}},
            actions={
                "push": {"kind": "gym/discrete", "fields": {"value": ["int64", []]}}
            },
            session=base,
        )
        with explicit:
            served = explicit.bind("env").run(lean, episodes=2, seed=0)
    finally:
        server.shutdown()

    with balance() as own:
        hosted = own.bind(gym.make("CartPole-v1")).run(lean, episodes=2, seed=0)
    assert hosted["episodes"] == served["episodes"]

    with v2.Host() as host:
        with balance(host) as joined:
            assert joined.bind(gym.make("CartPole-v1")).clock is v2.Clock.LOCKSTEP
            assert (
                joined.run(lean, episodes=2, seed=0)["episodes"] == served["episodes"]
            )
        with balance(host) as probe, pytest.raises(TimeoutError):
            probe.bind("env")
        with pytest.raises(v2.BindingRefused):
            balance(host, x=spaces.Box(-1.0, 1.0, (3,), np.float32)).bind(
                gym.make("CartPole-v1")
            )
        with balance(host) as probe, pytest.raises(TimeoutError):
            probe.bind("env")


class _Leaves:
    def __init__(self, space: Any) -> None:
        self.observation_space = self.action_space = space

    def reset(self, *, seed: int | None = None, options: Any = None) -> Any:
        return self.observation_space.sample(), {}

    def step(self, action: Any) -> Any:
        return self.observation_space.sample(), 0.0, True, False, {}

    def close(self) -> None:
        pass


def _gym_box() -> Any:
    return gym.spaces.Box(-1.0, 1.0, (3,), np.float32)


@pytest.mark.parametrize(
    "space",
    [
        lambda: spaces.Box(-1.0, 1.0, (3,), np.float32),
        lambda: spaces.Box(0, 255, (2, 3), np.uint8),
        lambda: spaces.Discrete(3),
        lambda: spaces.Discrete(3, dtype="int32"),
        lambda: spaces.MultiDiscrete([3, 4]),
        lambda: spaces.MultiBinary(4),
        lambda: spaces.Text(8),
        _gym_box,
    ],
    ids=[
        "box",
        "box-uint8",
        "discrete",
        "discrete-int32",
        "multi-discrete",
        "multi-binary",
        "text",
        "gymnasium-box",
    ],
)
def test_a_leaf_space_binds_the_part_a_served_env_declares_for_it(
    space: Any,
) -> None:
    leaf = space()
    with v2.Controller(hz=10, inputs={"x": leaf}, actions={"a": leaf}) as controller:
        controller.bind(_Leaves(leaf), at={"x": "obs", "a": "action"})
        assert controller.clock is v2.Clock.LOCKSTEP


def _inet_sockets() -> int:
    """TCP and UDP sockets this process holds."""
    import os

    inodes: set[str] = set()
    for table in ("tcp", "tcp6", "udp", "udp6"):
        with open(f"/proc/net/{table}", encoding="ascii") as rows:
            inodes.update(row.split()[9] for row in list(rows)[1:])
    held = 0
    for fd in os.listdir("/proc/self/fd"):
        try:
            link = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            continue
        if link.startswith("socket:[") and link[8:-1] in inodes:
            held += 1
    return held


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_a_controller_binding_an_env_object_opens_no_socket_and_dials_a_wired_env_at_its_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def lean(obs: v2.Observation) -> dict[str, Any]:
        return {"push": np.array([int(obs["x"][2] > 0)], np.int64)}

    def balance() -> v2.Controller:
        return v2.Controller(
            hz=50,
            inputs={"x": spaces.Box(-np.inf, np.inf, (4,), np.float32)},
            actions={"push": spaces.Discrete(2)},
            timeout=5,
        )

    before = _inet_sockets()
    with balance() as direct:
        assert direct.bind(gym.make("CartPole-v1")).clock is v2.Clock.LOCKSTEP
        assert _inet_sockets() == before, "no listener and no link"
        ran = direct.run(lean, episodes=1, seed=0)

    monkeypatch.setenv("RLMESH_IN_PROCESS_WIRE", "1")
    with balance() as wired:
        assert wired.bind(gym.make("CartPole-v1")).clock is v2.Clock.LOCKSTEP
        assert wired.run(lean, episodes=1, seed=0)["episodes"] == ran["episodes"]
