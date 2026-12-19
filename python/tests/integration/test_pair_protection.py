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


def test_serve_options_name_the_allowed_suites() -> None:
    assert rlmesh.ServeOptions().suites is None
    assert rlmesh.ServeOptions(suites=["Classical"]).suites == ["classical"]
    assert rlmesh.ServeOptions().post_quantum_integrity is False
    with pytest.raises(ValueError, match="quantum"):
        rlmesh.ServeOptions(suites=["classical", "quantum"])


def test_the_experimental_suite_is_refused_as_not_in_this_wheel() -> None:
    with pytest.raises(
        ValueError,
        match=r'suites: pair suite "x25519-mlkem768-hfs-experimental" is not in this '
        r"build: it needs the Rust feature x25519-mlkem768-experimental",
    ):
        rlmesh.ServeOptions(suites=["x25519-mlkem768-hfs-experimental"])
    with pytest.raises(ValueError, match="is not in this build"):
        rlmesh.RemoteEnv("127.0.0.1:1", suites=["x25519-mlkem768-hfs-experimental"])


def test_a_served_env_takes_its_suites_from_its_options_over_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RLMESH_PAIR_SUITES", "quantum")
    with pytest.raises(Exception, match="RLMESH_PAIR_SUITES"):
        rlmesh.EnvServer(Env(), "127.0.0.1:0").start()
    server = rlmesh.EnvServer(
        Env(), "127.0.0.1:0", options=rlmesh.ServeOptions(suites=["classical"])
    )
    server.start()
    monkeypatch.delenv("RLMESH_PAIR_SUITES")
    try:
        with rlmesh.RemoteEnv(server.address) as remote:
            remote.reset(seed=0)
            assert remote.step(0)[1] == 1.0
    finally:
        server.shutdown()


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


def test_a_remote_env_takes_its_suites_from_the_argument_over_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = rlmesh.EnvServer(Env(), "127.0.0.1:0")
    server.start()
    try:
        monkeypatch.setenv("RLMESH_PAIR_SUITES", "quantum")
        with pytest.raises(Exception, match="RLMESH_PAIR_SUITES") as refused:
            rlmesh.RemoteEnv(server.address)
        assert "quantum" in str(refused.value)
        with rlmesh.RemoteEnv(server.address, suites=["classical"]) as remote:
            remote.reset(seed=0)
            assert remote.step(0)[1] == 1.0
        with pytest.raises(ValueError, match="suites"):
            rlmesh.RemoteEnv(server.address, suites=["nope"])
    finally:
        server.shutdown()


def test_suites_on_a_model_are_for_one_served_elsewhere() -> None:
    with pytest.raises(TypeError, match="served elsewhere"):
        rlmesh.Model(lambda observation: 0, suites=["classical"])
    model = rlmesh.Model("127.0.0.1:1/policy", suites=["classical"])
    assert model is not None


def test_a_run_against_an_address_takes_its_suites_from_the_argument(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = rlmesh.EnvServer(Env(), "127.0.0.1:0")
    server.start()
    try:
        monkeypatch.setenv("RLMESH_PAIR_SUITES", "quantum")
        model = rlmesh.Model(lambda observation: 0)
        with pytest.raises(Exception, match="RLMESH_PAIR_SUITES"):
            model.run(server.address, seeds=[0])
        result = model.run(server.address, seeds=[0], suites=["classical"])
        assert len(result.episodes) == 1
        result = rlmesh.run(model, server.address, seeds=[1], suites=["classical"])
        assert len(result.episodes) == 1
    finally:
        server.shutdown()


def test_a_binding_to_an_address_takes_its_suites_from_the_argument(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = rlmesh.EnvServer(Env(), "127.0.0.1:0")
    server.start()
    try:
        monkeypatch.setenv("RLMESH_PAIR_SUITES", "quantum")
        model = rlmesh.Model(lambda observation: 0)
        with pytest.raises(Exception, match="RLMESH_PAIR_SUITES"):
            model.bind(server.address)
        with model.bind(server.address, suites=["classical"]) as binding:
            binding.reset(seed=0)
            binding.step()
    finally:
        server.shutdown()
