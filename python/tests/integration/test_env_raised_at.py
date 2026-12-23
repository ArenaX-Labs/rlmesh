from __future__ import annotations

import re
import sys
import urllib.error
from email.message import Message
from pathlib import Path
from typing import Any, cast

import gymnasium as gym
import pytest
import rlmesh
from rlmesh import spaces


class Arm:
    observation_space = spaces.Discrete(2)
    action_space = spaces.Discrete(2)

    def reset(self, *, seed: int | None = None, options: object = None):
        return 0, {}

    def step(self, action: object):
        return self._drive()

    def _drive(self):
        raise ValueError("motor 3 is on fire")

    def close(self) -> None:
        pass


class DeepArm(Arm):
    def _drive(self):
        return Path("/nowhere/at/all").read_text()


PLACE = r"motor 3 is on fire \(test_env_raised_at\.py:\d+ in _drive\)"


def test_an_env_object_says_where_it_raised(capfd: pytest.CaptureFixture[str]) -> None:
    model = rlmesh.Model(lambda observation: 0)
    with pytest.raises(ValueError, match=PLACE):
        model.run(Arm(), seeds=[1])
    logged = capfd.readouterr().err
    assert logged.count("Traceback (most recent call last)") == 1
    assert __file__ in logged and "ValueError: motor 3 is on fire" in logged


def test_a_served_env_says_where_and_only_its_server_logs_the_path(
    capfd: pytest.CaptureFixture[str],
) -> None:
    server = rlmesh.EnvServer(Arm(), "127.0.0.1:0")
    server.start()
    try:
        with rlmesh.RemoteEnv(server.address) as remote:
            remote.reset(seed=0)
            with pytest.raises(ValueError, match=PLACE) as raised:
                remote.step(0)
        assert str(Path(__file__).parent) not in str(raised.value)
        assert __file__ in capfd.readouterr().err
    finally:
        server.shutdown()


def test_an_error_from_a_library_names_the_line_of_the_env_that_called_it() -> None:
    with pytest.raises(rlmesh.EnvironmentException) as raised:
        rlmesh.Model(lambda observation: 0).run(DeepArm(), seeds=[1])
    assert re.search(r"\(test_env_raised_at\.py:\d+ in _drive\)$", str(raised.value))


class CallsAService(Arm):
    def _drive(self):
        raise urllib.error.HTTPError("http://arm", 503, "busy", Message(), None)


def test_an_error_with_a_code_of_its_own_is_placed_and_logged(
    capfd: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(
        rlmesh.EnvironmentException, match=r"503: busy \(\w+\.py:\d+ in _drive\)"
    ):
        rlmesh.Model(lambda observation: 0).run(CallsAService(), seeds=[1])
    assert "Traceback (most recent call last)" in capfd.readouterr().err


INSTALLED = """
import gymnasium as gym
import numpy as np

class Deep(gym.Env):
    observation_space = action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        return 0, {}

    def step(self, action):
        return self._stack()

    def _stack(self):
        return np.stack([np.zeros(2), np.zeros(3)])
"""
WRAPPER = """
import gymnasium as gym

class Wrap(gym.Wrapper):
    def step(self, action):
        return self.env.step(action)
"""


@pytest.fixture
def installed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    packages = tmp_path / "site-packages"
    for name, text in (("acme_env", INSTALLED), ("acme_wrap", WRAPPER)):
        (packages / name).mkdir(parents=True)
        (packages / name / "__init__.py").touch()
        (packages / name / "deep.py").write_text(text)
    monkeypatch.syspath_prepend(str(packages))
    import acme_env.deep  # pyright: ignore[reportMissingImports]
    import acme_wrap.deep  # pyright: ignore[reportMissingImports]

    yield lambda: cast("Any", acme_wrap.deep.Wrap(acme_env.deep.Deep()))
    for name in [name for name in sys.modules if name.startswith("acme_")]:
        del sys.modules[name]


def test_an_installed_env_names_its_own_line_not_one_of_its_wrapper_or_a_library(
    installed: Any,
) -> None:
    with pytest.raises(ValueError, match=r"\(deep\.py:15 in _stack\)$"):
        rlmesh.Model(lambda observation: 0).run(installed(), seeds=[1])


class GymArm(gym.Env[Any, Any]):
    observation_space = action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed: int | None = None, options: Any = None) -> Any:
        return 0, {}

    def step(self, action: Any) -> Any:
        raise ValueError("motor 3 is on fire")


@pytest.mark.filterwarnings("ignore:.*ERROR:UserWarning")
def test_an_env_in_a_worker_of_gymnasium_gets_no_place_and_a_log(
    capfd: pytest.CaptureFixture[str],
) -> None:
    env = gym.vector.AsyncVectorEnv([GymArm, GymArm], context="spawn")
    try:
        with pytest.raises(ValueError, match=r"motor 3 is on fire$"):
            rlmesh.Model(lambda batch: [0, 0]).run(cast("Any", env), episodes=2)
    finally:
        env.close(terminate=True)
    assert "the env's step raised" in capfd.readouterr().err


def test_an_env_behind_another_server_is_placed_once() -> None:
    inner = rlmesh.EnvServer(Arm(), "127.0.0.1:0")
    inner.start()
    try:
        with rlmesh.RemoteEnv(inner.address) as remote:
            outer = rlmesh.EnvServer(remote, "127.0.0.1:0")
            outer.start()
            try:
                with rlmesh.RemoteEnv(outer.address) as relayed:
                    relayed.reset(seed=0)
                    with pytest.raises(
                        rlmesh.EnvironmentException, match=PLACE
                    ) as raised:
                        relayed.step(0)
            finally:
                outer.shutdown()
        assert str(raised.value).count(".py:") == 1
    finally:
        inner.shutdown()
