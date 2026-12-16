from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest


@contextmanager
def _served(model: Any, port: int, **options: Any) -> Iterator[str]:
    session = f"127.0.0.1:{port}"
    thread = threading.Thread(
        target=model.serve, args=(session,), kwargs={"name": "policy", **options}
    )
    thread.start()
    try:
        yield f"{session}/policy"
    finally:
        model.close()
        thread.join(10)
        assert not thread.is_alive()


class ThreeStepEnv:
    def __init__(self) -> None:
        from rlmesh import spaces

        self.observation_space = spaces.Discrete(2)
        self.action_space = spaces.Discrete(2)
        self.steps = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[int, dict[str, object]]:
        _ = seed, options
        self.steps = 0
        return 0, {}

    def step(self, action: object) -> tuple[int, float, bool, bool, dict[str, object]]:
        self.steps += 1
        return 1, 1.0, self.steps >= 3, False, {}

    def close(self) -> None:
        return None


def test_a_served_model_drives_a_local_env_with_numpy_values(session_port: int) -> None:
    import gymnasium as gym
    import numpy as np
    import rlmesh

    class BoxEnv:
        observation_space = gym.spaces.Box(-10.0, 10.0, (3,), np.float32)
        action_space = gym.spaces.Box(-10.0, 10.0, (2,), np.float32)

        def __init__(self) -> None:
            self.n = 0
            self.actions: list[Any] = []

        def reset(self, *, seed: Any = None, options: Any = None) -> tuple[Any, Any]:
            _ = seed, options
            self.n = 0
            return np.zeros(3, np.float32), {}

        def step(self, action: Any) -> tuple[Any, Any, Any, Any, Any]:
            self.n += 1
            self.actions.append(action)
            return np.full(3, self.n, np.float32), 1.0, self.n >= 3, False, {}

        def close(self) -> None:
            return None

    seen: list[Any] = []

    class Policy(rlmesh.numpy.Model):
        def predict(self, observation: Any) -> Any:
            seen.append(observation.copy())
            return np.asarray([observation[0], -observation[0]], np.float32)

    env = BoxEnv()
    with _served(Policy(), session_port) as address:
        result = rlmesh.numpy.Model(address).run(env, episodes=1)
    assert result.episodes[0].steps == 3
    assert [float(obs[0]) for obs in seen] == [0.0, 1.0, 2.0]
    assert np.asarray(env.actions[1]).tolist() == [1.0, -1.0]


def test_a_served_model_ends_each_episode_once_and_seeds_as_a_local_one(
    session_port: int,
) -> None:
    import rlmesh

    def policy(seeds: list[int | None], ended: list[str]) -> Any:
        class Policy(rlmesh.Model):
            def predict(self, observation: object, context: dict[str, Any]) -> int:
                _ = observation
                seeds.append(context["predict_seed"])
                return 1

            def on_episode_end(self, episode_id: str = "") -> None:
                ended.append(episode_id)

        return Policy()

    local_seeds: list[int | None] = []
    policy(local_seeds, []).run(ThreeStepEnv(), seeds=[11])

    served_seeds: list[int | None] = []
    ended: list[str] = []
    with _served(policy(served_seeds, ended), session_port) as address:
        rlmesh.Model(address).run(ThreeStepEnv(), seeds=[11, 12])

    assert local_seeds == [rlmesh.predict_seed(11, index) for index in range(3)]
    assert served_seeds[:3] == local_seeds
    assert len(ended) == 2 and len(set(ended)) == 2 and all(ended), ended


def test_a_served_model_reads_its_previous_action_through_replayed_history(
    session_port: int,
) -> None:
    import gymnasium as gym
    import numpy as np
    import rlmesh.adapters as adapt
    from rlmesh.numpy import Model

    class JointEnv:
        observation_space = gym.spaces.Dict(
            {"joint_pos": gym.spaces.Box(-10.0, 10.0, (2,), np.float32)}
        )
        action_space = gym.spaces.Box(-1000.0, 1000.0, (2,), np.float32)

        def __init__(self) -> None:
            self.n = 0

        def reset(self, *, seed: Any = None, options: Any = None) -> tuple[Any, Any]:
            self.n = 0
            return {"joint_pos": np.zeros(2, np.float32)}, {}

        def step(self, action: Any) -> tuple[Any, Any, Any, Any, Any]:
            self.n += 1
            done = self.n >= 9
            return {"joint_pos": np.full(2, self.n, np.float32)}, 1.0, done, False, {}

        def close(self) -> None:
            return None

    out = adapt.Action(adapt.Actuator(adapt.ACTION_JOINT_POS, dim=2))
    tags = adapt.EnvTags(
        observation={"joint_pos": adapt.StateTag(adapt.JOINT_POS)}, action=out
    )
    seen: list[float] = []

    class Walk(Model):
        native_chunk = 4
        spec = adapt.ModelSpec(
            input=adapt.Concat(
                adapt.State(adapt.JOINT_POS, dim=2),
                adapt.Previous(adapt.ACTION_JOINT_POS),
            ),
            output=out,
        )

        def load(self) -> None:
            self.calls = 0

        def predict_chunk(self, observation: Any) -> Any:
            seen.append(float(observation[2]))
            chunk = np.full((4, 2), 100 * self.calls + 1, np.float32)
            chunk += np.arange(4, dtype=np.float32)[:, None]
            self.calls += 1
            return chunk

    with _served(Walk(), session_port) as address:
        Model(address).run(adapt.tag(JointEnv(), tags), episodes=1, execution_horizon=4)
    assert seen == [0.0, 4.0, 104.0]


def test_old_model_shapes_say_what_replaced_them() -> None:
    import rlmesh

    with pytest.raises(ValueError, match="no longer dials a v1 model endpoint"):
        rlmesh.Model("127.0.0.1:5555")
    with pytest.raises(TypeError, match=r'Model\("host:port/name"\)'):
        rlmesh.RemoteModel("127.0.0.1:5555")
    with pytest.raises(TypeError, match="without a name is gone"):
        rlmesh.Model(lambda obs: 0).serve("lab:7447/bench")


def _perturbed_run(inner: Any) -> list[Any]:
    import gymnasium as gym
    import numpy as np
    import rlmesh

    class BoxEnv:
        observation_space = gym.spaces.Box(-10.0, 10.0, (2,), np.float32)
        action_space = gym.spaces.Box(-10.0, 10.0, (2,), np.float32)

        def __init__(self) -> None:
            self.n = 0
            self.actions: list[Any] = []

        def reset(self, *, seed: Any = None, options: Any = None) -> tuple[Any, Any]:
            _ = seed, options
            self.n = 0
            return np.zeros(2, np.float32), {}

        def step(self, action: Any) -> tuple[Any, Any, Any, Any, Any]:
            self.n += 1
            self.actions.append(np.asarray(action).tolist())
            return np.full(2, self.n, np.float32), 1.0, self.n >= 3, False, {}

        def close(self) -> None:
            return None

    class Perturb(rlmesh.numpy.Model):
        def __init__(self, inner: Any) -> None:
            self.inner = inner

        def predict(self, observation: Any) -> Any:
            return self.inner.predict(observation + 0.5)

    env = BoxEnv()
    result = Perturb(inner).run(env, episodes=1)
    assert result.episodes[0].steps == 3
    return env.actions


def test_a_wrapper_predicts_through_a_served_inner_model(session_port: int) -> None:
    import numpy as np
    import rlmesh

    seen: list[list[float]] = []

    class Policy(rlmesh.numpy.Model):
        def predict(self, observation: Any) -> Any:
            seen.append(observation.tolist())
            return np.asarray(observation * 2, np.float32)

    with _served(Policy(), session_port) as address:
        inner = rlmesh.numpy.Model(address)
        actions = _perturbed_run(inner)
        with pytest.raises(TypeError, match="served elsewhere"):
            inner.predict(np.zeros(2, np.float32))
    assert seen == [[0.5, 0.5], [1.5, 1.5], [2.5, 2.5]]
    assert actions == [[1.0, 1.0], [3.0, 3.0], [5.0, 5.0]]


def test_a_wrapper_predicts_through_a_local_inner_model() -> None:
    import numpy as np
    import rlmesh

    inner = rlmesh.numpy.Model(lambda observation: np.asarray(-observation, np.float32))
    actions = _perturbed_run(inner)
    assert actions == [[-0.5, -0.5], [-1.5, -1.5], [-2.5, -2.5]]


@pytest.mark.parametrize("served", [False, True])
def test_a_wrapper_on_a_tagged_env_leaves_the_spec_to_its_inner_model(
    served: bool, session_port: int
) -> None:
    import gymnasium as gym
    import numpy as np
    import rlmesh
    import rlmesh.adapters as adapt

    box = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
    action = adapt.Action(adapt.Actuator(adapt.ACTION_DELTA_POS, dim=3))
    model_spec = adapt.ModelSpec(adapt.State(adapt.EEF_POS), action)
    tags = adapt.EnvTags(
        observation={"eef_pos": adapt.StateTag(adapt.EEF_POS)}, action=action
    )

    class ArmEnv:
        observation_space = gym.spaces.Dict({"eef_pos": box})
        action_space = box

        def reset(
            self, *, seed: object = None, options: object = None
        ) -> tuple[dict[str, Any], dict[str, Any]]:
            return {"eef_pos": np.zeros(3, np.float32)}, {}

        def step(
            self, action: object
        ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
            return {"eef_pos": np.zeros(3, np.float32)}, 0.0, True, False, {}

        def close(self) -> None:
            pass

    class Wrapper(rlmesh.numpy.Model):
        spec = model_spec

        def __init__(self, inner: Any) -> None:
            self.inner = inner

        def predict(self, observation: Any) -> Any:
            return self.inner.predict(observation)

    class Unadapted(Wrapper):
        spec = rlmesh.NO_ADAPTER

    def answer(observation: Any) -> Any:
        return np.full(3, 0.5, np.float32)

    with contextlib.ExitStack() as stack:
        address = None
        if served:
            policy = rlmesh.numpy.Model(answer, spec=model_spec)
            address = stack.enter_context(_served(policy, session_port))

        def inner() -> Any:
            if address is not None:
                return rlmesh.numpy.Model(address)
            return rlmesh.numpy.Model(answer, spec=model_spec)

        error = TypeError if served else NotImplementedError
        with pytest.raises(error, match=r"no spec.*NO_ADAPTER"):
            Wrapper(inner()).run(adapt.tag(ArmEnv(), tags), episodes=1)
        result = Unadapted(inner()).run(adapt.tag(ArmEnv(), tags), episodes=1)
    assert result.episodes[0].steps == 1


@pytest.mark.parametrize("served", [False, True])
def test_reset_options_reach_each_episode_reset(
    served: bool, session_port: int
) -> None:
    import rlmesh

    received: list[Any] = []

    class OptionsEnv(ThreeStepEnv):
        def reset(
            self, *, seed: int | None = None, options: dict[str, object] | None = None
        ) -> tuple[int, dict[str, object]]:
            received.append(options)
            return super().reset(seed=seed, options=options)

    asked: list[dict[str, Any]] = []

    class Perturb(rlmesh.Model):
        def predict(self, observation: Any) -> Any:
            return 0

        def reset_options(self, episode: Any) -> dict[str, Any]:
            asked.append(dict(episode))
            return {"friction": 0.1 * len(asked)}

    if served:
        with _served(Perturb(), session_port) as address:
            result = rlmesh.Model(address).run(OptionsEnv(), seeds=[3, 4])
    else:
        result = Perturb().run(OptionsEnv(), seeds=[3, 4])
    assert result.num_episodes == 2
    assert [o and round(float(o["friction"]), 3) for o in received] == [0.1, 0.2]
    assert [a["seed"] for a in asked] == [3, 4]
    assert [a["trial_index"] for a in asked] == [0, 1]
    assert all(a["episode_id"] for a in asked)


@contextmanager
def _sandbox_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    import rlmesh
    from rlmesh._sandbox import _docker

    server = rlmesh.EnvServer(ThreeStepEnv(), ":0/env")
    server.start()

    class Started(_docker.Docker):
        def start_build(self, *_a: object, **_kw: object) -> dict[str, str]:
            return {
                "requested_source": "CartPole-v1",
                "resolved_source": "gym://CartPole-v1",
                "address": server.address,
                "container_id": "container-1",
            }

        def stop(self, *, container_id: str, kill: bool = False) -> None:
            pass

        def reap_orphans(self) -> None:
            pass

    monkeypatch.setattr(_docker, "DOCKER", Started())
    try:
        with rlmesh.SandboxEnv("CartPole-v1") as env:
            yield env
    finally:
        server.shutdown()


def test_a_run_or_binding_borrows_a_sandbox_env_and_hands_it_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import rlmesh

    with _sandbox_env(monkeypatch) as env:
        result = rlmesh.run(rlmesh.Model(lambda obs: 0), env, seeds=[0, 1])
        assert (result.num_episodes, result.total_steps) == (2, 6)
        env.reset(seed=0)
        assert env.step(0)[1] == 1.0
        with rlmesh.Model(lambda obs: 0).bind(env) as binding:
            binding.reset(seed=0)
            assert binding.step()[1] == 1.0
            with pytest.raises(RuntimeError, match="held by another driver"):
                rlmesh.run(rlmesh.Model(lambda obs: 0), env)
            assert binding.step()[1] == 1.0
        env.reset(seed=0)
        assert env.step(0)[1] == 1.0


def test_a_sandboxed_model_joins_a_sandbox_env_where_its_container_reaches_it(
    monkeypatch: pytest.MonkeyPatch, session_port: int
) -> None:
    import rlmesh
    from rlmesh._sandbox import session as sandbox

    with (
        _served(rlmesh.Model(lambda obs: 0), session_port) as address,
        _sandbox_env(monkeypatch) as env,
    ):
        model = rlmesh.Model(address)
        model._env_session = address.rsplit("/", 1)[0]  # pyright: ignore[reportPrivateUsage]
        monkeypatch.setattr(
            sandbox, "peer_session", lambda info: info.address.rsplit("/", 1)[0]
        )
        assert model.run(env, seeds=[0, 1]).total_steps == 6
        with model.bind(env) as binding:
            binding.reset(seed=0)
            assert [binding.step()[2] for _ in range(3)] == [False, False, True]
        monkeypatch.setattr(
            sandbox, "peer_session", lambda _info: "nowhere.invalid:7447"
        )
        with pytest.raises(ConnectionError, match=r"nowhere\.invalid:7447"):
            model.run(env)
        with pytest.raises(ConnectionError, match=r"nowhere\.invalid:7447"):
            model.bind(env)
        model.close()


def test_a_served_models_resolve_failure_arrives_typed(session_port: int) -> None:
    import gymnasium as gym
    import numpy as np
    import rlmesh
    from rlmesh import adapters as adapt

    class UntaggedEnv:
        observation_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
        action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)

        def reset(self, *, seed: Any = None, options: Any = None) -> tuple[Any, Any]:
            _ = seed, options
            return np.zeros(3, np.float32), {}

        def step(self, action: Any) -> tuple[Any, Any, Any, Any, Any]:
            return np.zeros(3, np.float32), 0.0, True, False, {}

        def close(self) -> None:
            return None

    spec = adapt.ModelSpec(
        input={"image": adapt.Image(adapt.IMAGE_PRIMARY)},
        output=adapt.Action(adapt.Actuator(adapt.ACTION_DELTA_POS, dim=3)),
    )
    model = rlmesh.numpy.Model(lambda obs: np.zeros(3, np.float32), spec=spec)
    with _served(model, session_port) as address:
        with pytest.raises(adapt.AdapterResolutionError, match="no adapter tags"):
            rlmesh.numpy.Model(address).run(UntaggedEnv(), episodes=1)


def test_a_runs_resolve_advisories_reach_its_result_local_or_served(
    session_port: int,
) -> None:
    import gymnasium as gym
    import numpy as np
    import rlmesh
    from rlmesh import adapters as adapt

    class OneCameraEnv:
        observation_space = gym.spaces.Dict(
            {"cam": gym.spaces.Box(0, 255, (4, 4, 3), np.uint8)}
        )
        action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)

        def reset(self, *, seed: Any = None, options: Any = None) -> tuple[Any, Any]:
            _ = seed, options
            return {"cam": np.zeros((4, 4, 3), np.uint8)}, {}

        def step(self, action: Any) -> tuple[Any, Any, Any, Any, Any]:
            return {"cam": np.zeros((4, 4, 3), np.uint8)}, 0.0, True, False, {}

        def close(self) -> None:
            return None

    tags = adapt.EnvTags(
        observation={"cam": adapt.ImageTag(adapt.IMAGE_PRIMARY)},
        action=adapt.Action(adapt.Actuator(adapt.ACTION_DELTA_POS, dim=3)),
    )
    spec = adapt.ModelSpec(
        input={"wrist": adapt.Image(adapt.IMAGE_WRIST)},
        output=adapt.Action(adapt.Actuator(adapt.ACTION_DELTA_POS, dim=3)),
        allow=("rebind_camera",),
    )

    def policy() -> Any:
        return rlmesh.numpy.Model(lambda obs: np.zeros(3, np.float32), spec=spec)

    local = policy().run(adapt.tag(OneCameraEnv(), tags), episodes=1)
    with _served(policy(), session_port) as address:
        served = rlmesh.numpy.Model(address).run(
            adapt.tag(OneCameraEnv(), tags), episodes=1
        )
    notes = [str(note) for note in local.advisories]
    assert any("rebind_camera (allowed)" in note for note in notes), notes
    assert [str(note) for note in served.advisories] == notes


@pytest.mark.parametrize(
    "loaded,timing,override,expected",
    [
        (3, 2, None, 3),
        (None, 2, None, 2),
        (None, None, None, 1),
        (3, 2, 1, 1),
    ],
)
@pytest.mark.parametrize("remote", [False, True])
def test_horizon_defaults_use_rust_selection_and_preserve_action_bytes(
    session_port: int,
    loaded: int | None,
    timing: int | None,
    override: int | None,
    expected: int,
    remote: bool,
) -> None:
    import contextlib

    import numpy as np
    import rlmesh
    import rlmesh.adapters as adapt
    from rlmesh.numpy import Model

    action = adapt.Action(adapt.Actuator(adapt.ACTION_JOINT_POS, dim=1))
    tags = adapt.EnvTags(adapt.StateTag(adapt.JOINT_POS), action)

    class World:
        observation_space = rlmesh.spaces.Box(-10.0, 10.0, [1], "float32")
        action_space = rlmesh.spaces.Box(-10.0, 10.0, [1], "float32")

        def __init__(self):
            self.actions = []

        def reset(self, *, seed=None, options=None):
            self.actions.clear()
            return np.zeros(1, np.float32), {}

        def step(self, value):
            self.actions.append(np.asarray(value, dtype=np.float32).tobytes())
            return np.zeros(1, np.float32), 0.0, len(self.actions) == 6, False, {}

        def close(self):
            pass

    seen = []

    class Walk(Model):
        native_chunk = 3
        spec = adapt.ModelSpec(
            adapt.State(adapt.JOINT_POS, dim=1),
            action,
            timing=adapt.Timing(execution=timing),
        )

        def load(self):
            self.execution_horizon = loaded

        def predict_chunk(self, observation, execution_horizon):
            seen.append(execution_horizon)
            return np.arange(3, dtype=np.float32).reshape(3, 1)

    model = Walk()
    model.execution_horizon = 1
    if loaded is not None:
        assert rlmesh.describe(model)["execution_horizon"] == loaded
    scope = _served(model, session_port) if remote else contextlib.nullcontext(None)
    with scope as address:
        policy = Model(address) if remote else model
        world = World()
        policy.run(adapt.tag(world, tags), episodes=1, execution_horizon=override)
        first = list(world.actions)
        assert seen == [expected] * (6 // expected)
        seen.clear()
        policy.run(adapt.tag(world, tags), episodes=1, execution_horizon=expected)
        assert world.actions == first
        assert seen == [expected] * (6 // expected)
        seen.clear()
        with policy.bind(adapt.tag(world, tags), execution_horizon=override) as binding:
            binding.reset()
            while not binding.done:
                binding.step()
        assert world.actions == first
        assert seen == [expected] * (6 // expected)


SERVE_IN_ITS_OWN_PROCESS = """
import sys, rlmesh
from rlmesh.realtime import Host

class Policy(rlmesh.Model):
    workflow_edition = "2026.12"

    def predict(self, observation):
        return 1

# The host's address, with its key, is the invite the driver joins by.
host = Host(sys.argv[1])
print(host.address, flush=True)
Policy().serve(host.address, name="policy")
"""

DRIVE_MANY_ROUTES = """
import sys, rlmesh
from rlmesh import spaces

class Env:
    observation_space = spaces.Discrete(2)
    action_space = spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        return 0, {}

    def step(self, action):
        return 1, 1.0, True, False, {}

    def close(self):
        pass

model = rlmesh.Model(sys.argv[1])
for _ in range(4):
    results = model.run_routes(
        [Env() for _ in range(32)], episodes=32
    )
    assert all(isinstance(r, rlmesh.RunResult) for r in results), results
"""


def test_many_routes_of_one_process_drive_a_model_another_process_hosts(
    session_port: int,
) -> None:
    import subprocess
    import sys

    session = f"127.0.0.1:{session_port}"
    host = subprocess.Popen(
        [sys.executable, "-c", SERVE_IN_ITS_OWN_PROCESS, session],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert host.stdout is not None
        address = host.stdout.readline().strip()
        driver = subprocess.run(
            [sys.executable, "-c", DRIVE_MANY_ROUTES, f"{address}/policy"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert driver.returncode == 0, driver.stderr[-2000:]
    finally:
        host.kill()
        host.wait(10)


def test_a_served_models_failure_names_its_exception_and_where_it_raised(
    session_port: int,
) -> None:
    import rlmesh

    class Asserting(rlmesh.Model):
        def predict(self, observation: object, context: dict[str, Any]) -> int:
            _ = observation, context
            raise AssertionError

    class Raising(rlmesh.Model):
        def predict(self, observation: object, context: dict[str, Any]) -> int:
            _ = observation, context
            raise KeyError("camera")

    with _served(Asserting(), session_port) as address:
        with pytest.raises(rlmesh.ModelException) as failed:
            rlmesh.Model(address).run(ThreeStepEnv(), episodes=1)
    text = str(failed.value)
    head, _, traceback = text.partition("\n")
    assert head == "[INTERNAL] AssertionError", text
    assert traceback.startswith("Traceback (most recent call last):\n  File "), text
    assert __file__ in traceback and "raise AssertionError" in traceback, text
    assert "_models" not in traceback, text

    with _served(Raising(), session_port) as address:
        with pytest.raises(rlmesh.ModelException) as failed:
            rlmesh.Model(address).run(ThreeStepEnv(), episodes=1)
    assert str(failed.value).startswith("[INTERNAL] KeyError: 'camera'\n"), failed.value

    with pytest.raises(AssertionError):
        Asserting().run(ThreeStepEnv(), episodes=1)


class EchoTextEnv:
    def __init__(self) -> None:
        from rlmesh import spaces

        self.observation_space = spaces.Text(256, min_length=0)
        self.action_space = spaces.Text(256, min_length=0)
        self.seed = 0
        self.steps = 0
        self.actions: list[str] = []

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[str, dict[str, object]]:
        _ = options
        self.seed, self.steps = seed or 0, 0
        return f"{self.seed}:0", {}

    def step(self, action: str) -> tuple[str, float, bool, bool, dict[str, object]]:
        self.actions.append(action)
        self.steps += 1
        return f"{self.seed}:{self.steps}", 1.0, self.steps >= 3, False, {}

    def close(self) -> None:
        return None


def test_a_spec_less_batched_model_answers_concurrent_sessions_in_one_call(
    session_port: int,
) -> None:
    import time

    import rlmesh

    calls: list[list[tuple[str, str]]] = []

    class Harness(rlmesh.Model):
        def predict_batch(
            self, observations: list[str], context: list[dict[str, Any]]
        ) -> list[str]:
            calls.append(
                [
                    (row["episode_id"], obs)
                    for obs, row in zip(observations, context, strict=True)
                ]
            )
            time.sleep(0.3)
            return [f"re:{obs}" for obs in observations]

    envs = [EchoTextEnv() for _ in range(3)]
    with _served(Harness(), session_port) as address:
        clients = [
            threading.Thread(
                target=lambda env=env, seed=seed: rlmesh.Model(address).run(
                    env, seeds=[seed]
                )
            )
            for seed, env in enumerate(envs)
        ]
        for client in clients:
            client.start()
        for client in clients:
            client.join(60)

    for seed, env in enumerate(envs):
        assert env.actions == [f"re:{seed}:{step}" for step in range(3)]
    assert sum(len(call) for call in calls) == 9
    assert max(len(call) for call in calls) > 1, calls
    for call in calls:
        episodes = [episode for episode, _ in call]
        assert len(set(episodes)) == len(episodes), call


def test_a_fused_spec_less_batch_gives_each_row_its_own_route_context(
    session_port: int,
) -> None:
    import rlmesh

    ready = threading.Barrier(2)

    class TextEnv:
        observation_space = rlmesh.spaces.Text(8)

        def __init__(self, text: str, action_limit: int) -> None:
            self.text = text
            self.action_space = rlmesh.spaces.Text(action_limit)
            self.actions: list[str] = []

        def reset(
            self, *, seed: int | None = None, options: dict[str, Any] | None = None
        ) -> tuple[str, dict[str, Any]]:
            ready.wait(timeout=10)
            return self.text, {}

        def step(self, action: str) -> tuple[str, float, bool, bool, dict[str, Any]]:
            self.actions.append(action)
            return self.text, 1.0, True, False, {}

        def close(self) -> None:
            return None

    batches: list[list[tuple[str, str, int | None, int]]] = []
    ended: list[str] = []

    class Policy(rlmesh.Model):
        def predict_batch(
            self, observations: list[str], context: list[dict[str, Any]]
        ) -> list[str]:
            batches.append(
                [
                    (
                        obs,
                        row["episode_id"],
                        row["episode_seed"],
                        row["action_space"].max_length,
                    )
                    for obs, row in zip(observations, context, strict=True)
                ]
            )
            return [f"reply {obs}" for obs in observations]

        def on_episode_end(self, episode_id: str = "") -> None:
            ended.append(episode_id)

    left, right = TextEnv("left", 16), TextEnv("right", 32)
    batching = rlmesh.BatchOptions(max_batch_size=2, batch_window_ms=1000)
    with _served(Policy(), session_port, batching=batching) as address:
        results = rlmesh.Model(address).run_routes([left, right], seeds=[11, 22])

    assert all(isinstance(result, rlmesh.RunResult) for result in results), results
    assert (left.actions, right.actions) == (["reply left"], ["reply right"])
    (batch,) = batches
    assert sorted((obs, seed, limit) for obs, _, seed, limit in batch) == [
        ("left", 11, 16),
        ("right", 22, 32),
    ]
    assert sorted(ended) == sorted(episode for _, episode, _, _ in batch)


def test_a_batched_wrapper_reaches_its_inner_model_on_every_route(
    session_port: int,
) -> None:
    import rlmesh

    ready = threading.Barrier(2)

    class TextEnv:
        observation_space = rlmesh.spaces.Text(8)
        action_space = rlmesh.spaces.Text(32)

        def __init__(self, text: str) -> None:
            self.text = text
            self.actions: list[str] = []

        def reset(
            self, *, seed: int | None = None, options: dict[str, Any] | None = None
        ) -> tuple[str, dict[str, Any]]:
            ready.wait(timeout=10)
            return self.text, {}

        def step(self, action: str) -> tuple[str, float, bool, bool, dict[str, Any]]:
            self.actions.append(action)
            return self.text, 1.0, True, False, {}

        def close(self) -> None:
            return None

    class Wrapper(rlmesh.Model):
        def __init__(self) -> None:
            super().__init__()
            self.inner = rlmesh.Model(lambda observation: f"inner {observation}")

        def predict_batch(self, observations: list[str]) -> list[str]:
            return [self.inner.predict(observation) for observation in observations]

    left, right = TextEnv("left"), TextEnv("right")
    batching = rlmesh.BatchOptions(max_batch_size=2, batch_window_ms=1000)
    with _served(Wrapper(), session_port, batching=batching) as address:
        results = rlmesh.Model(address).run_routes([left, right])

    assert all(isinstance(result, rlmesh.RunResult) for result in results), results
    assert (left.actions, right.actions) == (["inner left"], ["inner right"])


def test_a_framework_model_batches_only_observations_of_one_shape(
    session_port: int,
) -> None:
    import numpy as np
    import rlmesh
    import rlmesh.numpy

    ready = threading.Barrier(3)

    class BoxEnv:
        action_space = rlmesh.spaces.Box(-100.0, 100.0, (1,), np.float32)

        def __init__(self, size: int) -> None:
            self.observation_space = rlmesh.spaces.Box(-1.0, 1.0, (size,), np.float32)
            self.size = size
            self.actions: list[float] = []

        def reset(
            self, *, seed: int | None = None, options: dict[str, Any] | None = None
        ) -> tuple[Any, dict[str, Any]]:
            ready.wait(timeout=10)
            return np.zeros(self.size, np.float32), {}

        def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
            self.actions.append(float(action[0]))
            return np.zeros(self.size, np.float32), 1.0, True, False, {}

        def close(self) -> None:
            return None

    shapes: list[tuple[int, ...]] = []

    class Width(rlmesh.numpy.Model):
        def predict_batch(self, observations: Any) -> Any:
            shapes.append(observations.shape)
            width = observations.shape[1]
            return np.full((observations.shape[0], 1), width, np.float32)

    envs = [BoxEnv(4), BoxEnv(6), BoxEnv(4)]
    batching = rlmesh.BatchOptions(max_batch_size=3, batch_window_ms=1000)
    with _served(Width(), session_port, batching=batching) as address:
        results = rlmesh.Model(address).run_routes(envs)

    assert all(isinstance(result, rlmesh.RunResult) for result in results), results
    assert [env.actions for env in envs] == [[4.0], [6.0], [4.0]]
    assert sorted(shapes) == [(1, 6), (2, 4)], shapes


class _Overlap:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.running = 0
        self.most = 0

    def __enter__(self) -> None:
        with self.lock:
            self.running += 1
            self.most = max(self.most, self.running)

    def __exit__(self, *_: object) -> None:
        with self.lock:
            self.running -= 1


def _run_sessions(
    address: str, seeds: list[int], lengths: list[int] | None = None
) -> tuple[list[EchoTextEnv], dict[int, BaseException]]:
    import rlmesh

    envs = [EchoTextEnv() for _ in seeds]
    for env, length in zip(envs, lengths or [], strict=False):
        env.observation_space = rlmesh.spaces.Text(length, min_length=0)
    failures: dict[int, BaseException] = {}

    def client(env: EchoTextEnv, seed: int) -> None:
        try:
            rlmesh.Model(address).run(env, seeds=[seed])
        except BaseException as error:
            failures[seed] = error

    threads = [
        threading.Thread(target=client, args=(env, seed))
        for env, seed in zip(envs, seeds, strict=True)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    return envs, failures


def test_an_async_predict_overlaps_across_sessions(session_port: int) -> None:
    import asyncio

    import rlmesh

    overlap = _Overlap()
    indices: dict[str, list[int]] = {}

    class Agent(rlmesh.Model):
        async def predict(self, observation: str, context: Any) -> str:
            indices.setdefault(context["episode_id"], []).append(
                context["predict_index"]
            )
            with overlap:
                await asyncio.sleep(0.2)
            return f"re:{observation}"

    with _served(Agent(), session_port) as address:
        envs, failures = _run_sessions(address, [0, 1, 2, 3])

    assert failures == {}
    for seed, env in enumerate(envs):
        assert env.actions == [f"re:{seed}:{step}" for step in range(3)]
    assert overlap.most > 1
    assert all(seen == [0, 1, 2] for seen in indices.values()), indices


def test_a_sync_predict_overlaps_on_threads_when_it_opts_in(session_port: int) -> None:
    import time

    import rlmesh

    overlap = _Overlap()

    def predict(observation: str) -> str:
        with overlap:
            time.sleep(0.2)
        return f"re:{observation}"

    with _served(rlmesh.Model(predict, concurrency=4), session_port) as address:
        envs, failures = _run_sessions(address, [0, 1, 2])

    assert failures == {}
    for seed, env in enumerate(envs):
        assert env.actions == [f"re:{seed}:{step}" for step in range(3)]
    assert overlap.most > 1


def test_a_failing_concurrent_predict_fails_only_its_own_session(
    session_port: int,
) -> None:
    import asyncio

    import rlmesh

    class Agent(rlmesh.Model):
        async def predict(self, observation: str) -> str:
            await asyncio.sleep(0.1)
            if observation.startswith("1:"):
                raise KeyError("the provider refused")
            return f"re:{observation}"

    with _served(Agent(), session_port) as address:
        envs, failures = _run_sessions(address, [0, 1, 2])

    assert sorted(failures) == [1]
    assert isinstance(failures[1], rlmesh.ModelException)
    assert "KeyError: 'the provider refused'" in str(failures[1])
    assert envs[0].actions == [f"re:0:{step}" for step in range(3)]
    assert envs[2].actions == [f"re:2:{step}" for step in range(3)]


def test_predicts_overlap_across_sessions_whose_observation_spaces_differ(
    session_port: int,
) -> None:
    import asyncio

    import rlmesh

    overlap = _Overlap()

    class Agent(rlmesh.Model):
        async def predict(self, observation: str) -> str:
            with overlap:
                await asyncio.sleep(0.2)
            return f"re:{observation}"

    with _served(Agent(), session_port) as address:
        envs, failures = _run_sessions(address, [0, 1, 2, 3], [256, 300, 400, 512])

    assert failures == {}
    for seed, env in enumerate(envs):
        assert env.actions == [f"re:{seed}:{step}" for step in range(3)]
    assert overlap.most > 1
