"""The payload protection a served env or model offers, and the least a driver accepts."""

from __future__ import annotations

import pytest
import rlmesh
import rlmesh.launch
from live_support import served_model
from rlmesh import spaces


class Env:
    observation_space = spaces.Discrete(2)
    action_space = spaces.Discrete(2)

    def reset(self, *, seed: int | None = None, options: object = None):
        return 0, {}

    def step(self, action: object):
        return 0, 1.0, True, False, {}

    def close(self) -> None:
        pass


def test_serve_options_name_a_protection_level() -> None:
    assert rlmesh.ServeOptions().protection is None
    assert rlmesh.ServeOptions(protection="Encrypted").protection == "encrypted"
    with pytest.raises(ValueError, match="integrity or encrypted"):
        rlmesh.ServeOptions(protection="sealed")


@pytest.mark.parametrize("protection", ["integrity", "encrypted"])
def test_a_served_env_offers_its_level_and_a_driver_refuses_less_than_its_minimum(
    protection: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = rlmesh.EnvServer(
        Env(), "127.0.0.1:0", options=rlmesh.ServeOptions(protection=protection)
    )
    server.start()
    try:
        monkeypatch.setenv("RLMESH_PAIR_MIN_PROTECTION", "encrypted")
        if protection == "encrypted":
            with rlmesh.RemoteEnv(server.address) as remote:
                remote.reset(seed=0)
                assert remote.step(0)[1] == 1.0
        else:
            with pytest.raises(Exception, match="integrity") as refused:
                rlmesh.RemoteEnv(server.address)
            assert "encrypted" in str(refused.value)
        monkeypatch.delenv("RLMESH_PAIR_MIN_PROTECTION")
        with rlmesh.RemoteEnv(server.address) as remote:
            remote.reset(seed=0)
    finally:
        server.shutdown()


@pytest.mark.parametrize("protection", ["integrity", "encrypted"])
def test_a_served_model_offers_its_level_and_a_driver_refuses_less_than_its_minimum(
    protection: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = rlmesh.Model(lambda observation: 0)
    with served_model(
        model, options=rlmesh.ServeOptions(protection=protection)
    ) as address:
        monkeypatch.setenv("RLMESH_PAIR_MIN_PROTECTION", "encrypted")
        if protection == "encrypted":
            assert rlmesh.Model(address).run(Env()).num_episodes == 1
        else:
            with pytest.raises(Exception, match="integrity") as refused:
                rlmesh.Model(address).run(Env())
            assert "encrypted" in str(refused.value)
        monkeypatch.delenv("RLMESH_PAIR_MIN_PROTECTION")
        assert rlmesh.Model(address).run(Env()).num_episodes == 1


@pytest.mark.parametrize(
    ("host", "expected"), [("127.0.0.1", "integrity"), ("0.0.0.0", "encrypted")]
)
def test_a_served_envs_default_level_follows_the_address_it_listens_on(
    host: str, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    identity, _ = rlmesh.launch.launch_identity()
    monkeypatch.setenv("RLMESH_HOST_IDENTITY", identity)
    monkeypatch.delenv("RLMESH_PAIR_PROTECTION", raising=False)
    server = rlmesh.EnvServer(Env(), f"{host}:0")
    server.start()
    try:
        monkeypatch.setenv("RLMESH_PAIR_MIN_PROTECTION", "encrypted")
        if expected == "encrypted":
            with rlmesh.RemoteEnv(server.address) as remote:
                remote.reset(seed=0)
        else:
            with pytest.raises(Exception, match="integrity"):
                rlmesh.RemoteEnv(server.address)
    finally:
        server.shutdown()


def test_serve_options_print_what_they_set() -> None:
    assert (
        repr(rlmesh.ServeOptions())
        == "ServeOptions(close_timeout_seconds=None, protection=None)"
    )
    options = rlmesh.ServeOptions(close_timeout_seconds=2, protection="encrypted")
    assert repr(options) == (
        'ServeOptions(close_timeout_seconds=2.0, protection="encrypted")'
    )


def test_a_server_and_a_driver_refuse_an_unknown_suite_in_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = rlmesh.EnvServer(Env(), "127.0.0.1:0")
    server.start()
    try:
        monkeypatch.setenv("RLMESH_PAIR_SUITES", "quantum")
        with pytest.raises(Exception, match="RLMESH_PAIR_SUITES"):
            rlmesh.RemoteEnv(server.address)
        with pytest.raises(Exception, match="RLMESH_PAIR_SUITES"):
            rlmesh.EnvServer(Env(), "127.0.0.1:0").start()
        monkeypatch.setenv("RLMESH_PAIR_SUITES", "Classical")
        with rlmesh.RemoteEnv(server.address) as remote:
            remote.reset(seed=0)
            assert remote.step(0)[1] == 1.0
    finally:
        server.shutdown()
