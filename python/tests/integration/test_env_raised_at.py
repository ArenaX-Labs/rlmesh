from __future__ import annotations

import re
from pathlib import Path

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
