from __future__ import annotations

import subprocess
import sys
import threading
import time

import pytest
import rlmesh
from rlmesh import spaces


class Env:
    observation_space = spaces.Discrete(2)
    action_space = spaces.Discrete(2)

    def reset(self, *, seed: int | None = None, options: object = None):
        return 0, {}

    def step(self, action: object):
        return 0, 0.0, True, False, {}

    def close(self) -> None:
        pass


def test_session_clients_refuse_credentials_and_owner_shutdown() -> None:
    server = rlmesh.EnvServer(Env(), ":0/env")
    server.start()
    try:
        with pytest.raises(TypeError, match="unexpected keyword"):
            rlmesh.RemoteEnv(server.address, api_key="key")
        with pytest.raises(TypeError, match="unexpected keyword"):
            rlmesh.RemoteEnv(server.address, tls_ca_file="ca.pem")
        model = rlmesh.Model(lambda observation: 0)
        with pytest.raises(ValueError, match=r"server\.shutdown\(\)"):
            model.run(server.address, close_env=True)
        with pytest.raises(ValueError, match=r"server\.shutdown\(\)"):
            model.bind(server.address, close_env=True)
        with rlmesh.RemoteEnv(server.address) as remote:
            with pytest.raises(AttributeError, match="shutdown"):
                remote.shutdown()
    finally:
        server.shutdown()


def test_a_second_env_at_a_serving_envs_address_is_refused_at_construction() -> None:
    server = rlmesh.EnvServer(Env(), ":0/env")
    server.start()
    try:
        with pytest.raises(
            ConnectionError, match=r"is taken: env \(an env\) is served here"
        ):
            rlmesh.EnvServer(Env(), server.address)
    finally:
        server.shutdown()


_FEW_HANDLES = """
import resource, sys, rlmesh
resource.setrlimit(resource.RLIMIT_NOFILE, (24, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
try:
    rlmesh.RemoteEnv(sys.argv[1])
except ConnectionError as refused:
    print(refused)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="needs setrlimit (POSIX)")
def test_a_driver_short_of_file_handles_hears_that_and_not_that_its_key_is_wrong() -> (
    None
):
    server = rlmesh.EnvServer(Env(), ":0/env")
    server.start()
    try:
        said = subprocess.run(
            [sys.executable, "-c", _FEW_HANDLES, server.address],
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout
    finally:
        server.shutdown()
    assert "this process cannot open a connection: Too many open files" in said
    assert "raise the limit (ulimit -n)" in said
    assert "key" not in said


class CountedEnv(Env):
    def __init__(self) -> None:
        self.steps = 0

    def step(self, action: object):
        self.steps += 1
        return super().step(action)


def test_two_served_envs_are_each_driven_at_their_own_address() -> None:
    envs = CountedEnv(), CountedEnv()
    first = rlmesh.EnvServer(envs[0], ":0/first")
    first.start()
    second = rlmesh.EnvServer(envs[1], ":0/second")
    second.start()
    try:
        for address in (first.address, second.address, first.address):
            with rlmesh.RemoteEnv(address) as remote:
                remote.reset(seed=0)
                assert remote.step(0)[2] is True
    finally:
        second.shutdown()
        first.shutdown()
    assert [env.steps for env in envs] == [2, 1]


def test_a_driver_waiting_for_an_env_drives_it_once_it_serves() -> None:
    import socket

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    address = f"127.0.0.1:{port}/env"
    outcome: list[object] = []

    def drive() -> None:
        try:
            with rlmesh.RemoteEnv(address) as remote:
                outcome.append(remote.reset(seed=0)[0])
        except Exception as error:
            outcome.append(error)

    driver = threading.Thread(target=drive)
    driver.start()
    time.sleep(0.5)
    server = rlmesh.EnvServer(Env(), address)
    server.start()
    try:
        driver.join(30)
        assert outcome == [0]
    finally:
        server.shutdown()


@pytest.mark.parametrize(
    "address",
    [
        "https://host:443#key/env",
        "tcp://host:1#key/env",
        "unix:///tmp/env.sock#key/env",
    ],
)
def test_keyed_v1_env_addresses_are_refused_before_connect(address: str) -> None:
    with pytest.raises(
        ValueError, match=r"has a scheme, as addresses of RLMesh 0\.1 had"
    ):
        rlmesh.RemoteEnv(address)
    with pytest.raises(
        ValueError, match=r"has a scheme, as addresses of RLMesh 0\.1 had"
    ):
        rlmesh.EnvServer(Env(), address)
