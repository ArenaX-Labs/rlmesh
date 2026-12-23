from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any, cast

import pytest
import rlmesh
import rlmesh._rlmesh as native
from rlmesh._sandbox import _docker, _sources
from rlmesh._sandbox import session as sandbox

if TYPE_CHECKING:
    from conftest import FakeDocker


def _start_result(*_args: object, **_kwargs: object) -> dict[str, str]:
    return {
        "requested_source": "gym://CartPole-v1",
        "resolved_source": "gym://CartPole-v1",
        "address": "127.0.0.1:40000/env",
        "container_id": "container-1",
    }


class _Contract:
    num_envs = 1


class _OkClient:
    def __init__(
        self,
        address: str,
        *,
        connect_timeout_seconds: float | None = None,
        request_timeout_seconds: float | None = None,
    ) -> None:
        self._address = address

    def address(self) -> str:
        return self._address

    def handshake(self) -> _Contract:
        return _Contract()

    def env_id(self) -> str:
        return "env-id"

    def close(self) -> None:
        pass


def _stopped(fake: FakeDocker) -> list[str]:
    return [container_id for container_id, _kill in fake.stops]


def test_sandbox_cleanup_runs_on_keyboard_interrupt(
    monkeypatch: pytest.MonkeyPatch, fake_docker: FakeDocker
) -> None:
    captured: dict[str, object] = {}

    class InterruptingClient:
        def __init__(
            self,
            address: str,
            *,
            connect_timeout_seconds: float,
            request_timeout_seconds: float | None = None,
        ) -> None:
            captured["address"] = address
            captured["connect_timeout_seconds"] = connect_timeout_seconds
            raise KeyboardInterrupt

    monkeypatch.setattr(native, "PyEnvClient", InterruptingClient)

    with pytest.raises(KeyboardInterrupt):
        rlmesh.SandboxEnv("CartPole-v1")

    assert fake_docker.stops == [("container-1", True)]
    assert captured["address"] == "127.0.0.1:40000/env"


def test_sandbox_cleanup_runs_on_remote_attach_exception(
    monkeypatch: pytest.MonkeyPatch, fake_docker: FakeDocker
) -> None:
    class FailingClient:
        def __init__(
            self,
            address: str,
            *,
            connect_timeout_seconds: float,
            request_timeout_seconds: float | None = None,
        ) -> None:
            raise RuntimeError("attach failed")

    fake_docker.reply("docker", "inspect", returncode=1)
    monkeypatch.setattr(native, "PyEnvClient", FailingClient)

    with pytest.raises(RuntimeError, match="attach failed"):
        rlmesh.SandboxEnv("CartPole-v1")

    assert _stopped(fake_docker) == ["container-1"]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork (POSIX)")
@pytest.mark.parametrize("kind", ["env", "model"])
def test_a_forked_child_leaves_its_parents_container_alone(
    kind: str, monkeypatch: pytest.MonkeyPatch, fake_docker: FakeDocker
) -> None:
    from rlmesh._sandbox._model import SandboxModel

    monkeypatch.setattr(native, "PyEnvClient", _OkClient)
    made: Any
    if kind == "env":
        made, end, use = rlmesh.SandboxEnv("CartPole-v1"), "close", "_lend_to_run"
    else:
        made, end, use = SandboxModel("docker://image"), "shutdown", "serve"
        made._container_id = "container-1"
    read, write = os.pipe()
    child = os.fork()
    if child == 0:
        said = ""
        try:
            with getattr(made, use)():
                pass
        except RuntimeError as refused:
            said = str(refused)
        getattr(made, end)()
        made.__del__()
        os.write(write, f"{_stopped(fake_docker)} {said}".encode())
        os._exit(0)
    os.waitpid(child, 0)
    said = os.read(read, 1000).decode()
    os.close(read)
    os.close(write)
    assert said.startswith("[] this Sandbox"), said
    assert "belongs to the process it was made in" in said
    getattr(made, end)()
    assert _stopped(fake_docker) == ["container-1"]


def test_sandbox_options_set_rlmesh_package_and_params_are_the_binding(
    monkeypatch: pytest.MonkeyPatch, fake_docker: FakeDocker
) -> None:
    monkeypatch.setattr(native, "PyEnvClient", _OkClient)

    with rlmesh.SandboxEnv(
        "CartPole-v1",
        build=rlmesh.SandboxBuild(rlmesh_package="local"),
        render_mode="rgb_array",
    ):
        pass

    captured = fake_docker.started[-1]
    assert captured["rlmesh_package"] == "local"
    assert json.loads(cast(str, captured["kwargs_json"])) == {
        "render_mode": "rgb_array"
    }
    assert _stopped(fake_docker) == ["container-1"]


def test_sandbox_retries_close_after_transient_stop_failure(
    monkeypatch: pytest.MonkeyPatch, fake_docker: FakeDocker
) -> None:
    fake_docker.stop_failures.append(RuntimeError("docker daemon unavailable"))
    monkeypatch.setattr(native, "PyEnvClient", _OkClient)

    session = rlmesh.SandboxEnv("CartPole-v1")

    with pytest.raises(RuntimeError, match="docker daemon unavailable"):
        session.close()
    assert session._closed is False

    session.close()
    assert session._closed is True
    assert _stopped(fake_docker) == ["container-1", "container-1"]


@pytest.mark.parametrize("field", ["packages", "imports"])
def test_sandbox_options_reject_bare_str_packages_imports(field: str) -> None:
    with pytest.raises(TypeError, match=rf"{field}= expects a sequence of strings"):
        build = rlmesh.SandboxBuild(**{field: "ale-py"})  # type: ignore[arg-type]
        rlmesh.SandboxEnv("CartPole-v1", build=build)


@pytest.mark.parametrize("field", ["packages", "imports"])
def test_sandbox_options_accept_string_sequence(
    field: str,
    monkeypatch: pytest.MonkeyPatch,
    fake_docker: FakeDocker,
) -> None:
    monkeypatch.setattr(native, "PyEnvClient", _OkClient)

    build = rlmesh.SandboxBuild(**{field: ["ale-py"]})  # type: ignore[arg-type]
    with rlmesh.SandboxEnv("CartPole-v1", build=build):
        pass

    assert fake_docker.started[-1][field] == ["ale-py"]


def test_start_sandbox_gym_path_forwards_imports(fake_docker: FakeDocker) -> None:
    sandbox.start_sandbox_container(
        "CartPole-v1",
        build=rlmesh.SandboxBuild(imports=["ale_py"]),
        runtime=None,
        num_envs=1,
        vectorization_mode=None,
        binding={},
    )

    captured = fake_docker.started[-1]
    assert captured["imports"] == ["ale_py"]
    assert "recipe_json" not in captured


def test_sandbox_model_shutdown_is_idempotent(fake_docker: FakeDocker) -> None:
    from rlmesh._sandbox._model import SandboxModel

    model = object.__new__(SandboxModel)
    model._address = "127.0.0.1:40000/model"
    model._container_id = "container-x"
    model._model = None
    model._closed = False
    model._serving = threading.Lock()

    with model:
        model.shutdown()
    model.shutdown()
    assert _stopped(fake_docker) == ["container-x"]


def test_sandbox_model_source_resolution() -> None:
    from rlmesh._sandbox._model import SandboxModel

    assert SandboxModel("smolvla:latest")._image == "smolvla:latest"
    assert SandboxModel("policy/run-test")._image == "policy/run-test"
    assert SandboxModel("image://m:latest")._image == "m:latest"
    assert SandboxModel("docker://m:latest")._image == "m:latest"

    with pytest.raises(TypeError, match="prebuilt image source"):
        SandboxModel(123)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="image tag"):
        SandboxModel("image://")
    with pytest.raises(ValueError, match="gym env id"):
        SandboxModel("CartPole-v1")


def test_gym_module_id_with_colon_routes_to_build_not_docker() -> None:
    assert _sources.looks_like_gym_id("my_envs:MyEnv-v0") is True
    assert _sources._is_image_shaped("my_envs:MyEnv-v0") is False
    kind, ref = _sources.resolve_source_kind("my_envs:MyEnv-v0")
    assert (kind, ref) == ("build", "my_envs:MyEnv-v0")
    assert _sources._is_image_shaped("registry/img:v1.2") is True


def test_an_explicit_image_source_is_used_without_a_resolution_line(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _sources.resolve_source_kind("docker://sha256:abcd") == (
        "prebuilt",
        "sha256:abcd",
    )
    assert _sources.resolve_source_kind("image://m:latest") == ("prebuilt", "m:latest")
    assert capsys.readouterr().err == ""


def test_tagless_name_with_local_image_resolves_to_prebuilt(
    fake_docker: FakeDocker,
) -> None:
    fake_docker.reply("docker", "image", "inspect")
    assert _sources.resolve_source_kind("myenv") == ("prebuilt", "myenv")


def test_tagless_name_without_local_image_names_both_spellings(
    fake_docker: FakeDocker,
) -> None:
    fake_docker.reply("docker", "image", "inspect", returncode=1)
    with pytest.raises(ValueError) as excinfo:
        _sources.resolve_source_kind("myenv")
    assert "docker://myenv" in str(excinfo.value)
    assert "gym://myenv" in str(excinfo.value)


def test_tagless_name_without_docker_cli_mentions_the_cli(
    fake_docker: FakeDocker,
) -> None:
    fake_docker.on_path = False
    with pytest.raises(ValueError) as excinfo:
        _sources.resolve_source_kind("myenv")
    assert "Docker CLI not on PATH" in str(excinfo.value)
    assert "docker://myenv" in str(excinfo.value)
    assert "gym://myenv" in str(excinfo.value)
    assert fake_docker.runs == []


def test_tagged_and_digest_sources_still_probe_and_pull(
    fake_docker: FakeDocker,
) -> None:
    fake_docker.reply("docker", "image", "inspect", returncode=1)
    fake_docker.reply("docker", "pull")
    assert _sources.resolve_source_kind("repo/img:tag") == ("prebuilt", "repo/img:tag")
    assert _sources.resolve_source_kind("img@sha256:abcd") == (
        "prebuilt",
        "img@sha256:abcd",
    )
    assert [cmd[2] for cmd in fake_docker.runs if cmd[1] == "pull"] == [
        "repo/img:tag",
        "img@sha256:abcd",
    ]


class _ManualSession(sandbox.SandboxLifecycle):
    def __init__(self) -> None:
        self._source = "img:1"
        self._closed = False
        self.sandbox = sandbox.SandboxInfo(
            requested_source="img:1",
            resolved_source="docker://img:1",
            address="127.0.0.1:1/env",
            container_id="container-1",
        )

    def _initialize(self, *args: object, **kwargs: object) -> None:
        raise OSError("connection refused")

    def _detach(self) -> None:
        pass


DIES = """
import os, sys
import gymnasium as gym
import rlmesh

class Env(gym.Env):
    observation_space = action_space = gym.spaces.Discrete(3)
    steps = 0
    def reset(self, **_):
        return 0, {}
    def step(self, action):
        self.steps += 1
        if self.steps == 3 and sys.argv[1] == "dies":
            os._exit(137)
        return 0, 0.0, False, False, {}

server = rlmesh.EnvServer(Env(), "127.0.0.1:0")
server.start()
print(server.address, flush=True)
sys.stdin.read()
"""


class _LentSession(_ManualSession):
    """A sandbox whose container is a process of this test."""

    env_contract = object()

    def __init__(self, address: str) -> None:
        super().__init__()
        self._connect_timeout = 0.0
        self.sandbox = dataclasses.replace(self.sandbox, address=address)

    def reset(self) -> None:
        raise AssertionError("a run dials the address")

    step = reset


@contextlib.contextmanager
def _lent_session(how: str) -> Iterator[_LentSession]:
    with subprocess.Popen(
        [sys.executable, "-c", DIES, how],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as served:
        assert served.stdout is not None
        yield _LentSession(served.stdout.readline().strip())
        served.kill()


def _step_until_it_fails(model: rlmesh.Model, env: Any) -> Exception:
    binding = model.bind(env)
    binding.reset()
    with pytest.raises(Exception) as failed:
        while True:
            binding.step()
    with contextlib.suppress(Exception):
        binding.close()
    return failed.value


def _run(model: rlmesh.Model, env: Any) -> Exception:
    with pytest.raises(Exception) as failed:
        model.run(env, max_episode_steps=5)
    return failed.value


def _route(model: rlmesh.Model, env: Any) -> Exception:
    (outcome,) = model.run_routes([env], max_episode_steps=5)
    assert isinstance(outcome, Exception)
    return outcome


@pytest.mark.parametrize("drive", [_run, _route, _step_until_it_fails])
def test_an_env_that_dies_in_use_is_the_error_with_its_containers_end(
    fake_docker: FakeDocker, drive: Callable[[rlmesh.Model, Any], Exception]
) -> None:
    fake_docker.reply("docker", "inspect", stdout="false 137\n")
    fake_docker.reply("docker", "logs", stdout="Killed\n")
    with _lent_session("dies") as session:
        text = str(drive(rlmesh.Model(lambda _: 1), session))
    failure, _, end = text.partition("\n")
    assert "went away" in failure, text
    # A binding's caller knows which step it is.
    assert drive is _step_until_it_fails or "runtime step 3" in failure, text
    assert end == (
        "the env container exited with code 137 during use ('img:1', container container-1); "
        "its last log lines:\nKilled"
    )
    assert session._closed
    assert _stopped(fake_docker) == ["container-1"]


def test_a_good_run_keeps_its_result_when_the_env_cannot_be_taken_back(
    fake_docker: FakeDocker,
) -> None:
    fake_docker.reply("docker", "inspect", stdout="true 0\n")
    fake_docker.reply("docker", "logs", stdout="")
    with (
        _lent_session("lives") as session,
        pytest.warns(RuntimeWarning, match="results are kept.*did not become ready"),
    ):
        result = rlmesh.Model(lambda _: 1).run(session, max_episode_steps=5)
    assert result.num_episodes == 1


def test_a_container_that_dies_after_a_good_run_is_said_at_its_next_use(
    fake_docker: FakeDocker,
) -> None:
    fake_docker.reply("docker", "inspect", stdout="false 137\n")
    fake_docker.reply("docker", "logs", stdout="Killed\n")
    model = rlmesh.Model(lambda _: 1)
    ended = "the env container exited with code 137 during use"
    with _lent_session("lives") as session:
        with pytest.warns(RuntimeWarning, match=f"results are kept.*{ended}") as said:
            result = model.run(session, max_episode_steps=5)
        assert result.num_episodes == 1
        assert len(said) == 1
        for use in (lambda: model.run(session), lambda: session._client.reset()):
            with pytest.raises(RuntimeError, match=ended):
                use()


def test_attach_failure_with_failing_stop_leaves_session_retryable(
    fake_docker: FakeDocker,
) -> None:
    fake_docker.stop_failures.append(RuntimeError("docker daemon unavailable"))
    fake_docker.reply("docker", "inspect", stdout="false 3\n")
    fake_docker.reply("docker", "logs", stdout="boom")

    session = _ManualSession()
    with pytest.raises(RuntimeError, match="exited with code 3 during startup"):
        session._attach(connect_timeout_seconds=1.0)

    assert session._closed is False
    assert _stopped(fake_docker) == ["container-1"]

    session.close()
    assert session._closed is True
    assert _stopped(fake_docker) == ["container-1", "container-1"]


def test_a_container_that_exits_during_startup_is_the_error_not_the_dial(
    fake_docker: FakeDocker,
) -> None:
    key = "k" * 52
    fake_docker.reply("docker", "inspect", stdout="false 1\n")
    fake_docker.reply(
        "docker",
        "logs",
        stdout=f"listening on 0.0.0.0:40000#{key}/env\n",
        stderr="ImportError: libvulkan.so.1: cannot open shared object file\n",
    )
    info = sandbox.SandboxInfo(**_start_result())

    for raised in (
        TimeoutError(
            "operation timed out after 900ms waiting for the session host at "
            "127.0.0.1:40000"
        ),
        rlmesh.ProtocolException("the session closed"),
    ):

        def dial(_attempt: float, raised: Exception = raised) -> None:
            raise raised

        with pytest.raises(RuntimeError) as failed:
            sandbox.wait_serving(info, 30.0, dial)
        text = str(failed.value)
        assert text.startswith(
            "the env container exited with code 1 during startup ("
        ), text
        assert text.endswith(
            "its last log lines:\nlistening on 0.0.0.0:40000#…/env\n"
            "ImportError: libvulkan.so.1: cannot open shared object file"
        ), text
        assert key not in text and "timed out" not in text, text
        assert failed.value.__cause__ is None and failed.value.__suppress_context__
        assert ["docker", "logs", "--tail", "40"] == fake_docker.runs[-1][:4]


def test_attach_reports_inspect_failure_distinctly(fake_docker: FakeDocker) -> None:
    fake_docker.reply("docker", "inspect", returncode=1)

    session = _ManualSession()
    with pytest.raises(RuntimeError, match="could not inspect sandbox container"):
        session._attach(connect_timeout_seconds=1.0)


def test_attach_retries_in_short_attempts(
    monkeypatch: pytest.MonkeyPatch, fake_docker: FakeDocker
) -> None:
    timeouts: list[float] = []

    class FlakyClient:
        calls = 0

        def __init__(
            self,
            address: str,
            *,
            connect_timeout_seconds: float | None = None,
            request_timeout_seconds: float | None = None,
        ) -> None:
            assert connect_timeout_seconds is not None
            timeouts.append(connect_timeout_seconds)
            self._address = address
            type(self).calls += 1
            if type(self).calls == 1:
                raise OSError("connection refused")

        def address(self) -> str:
            return self._address

        def handshake(self) -> _Contract:
            return _Contract()

        def env_id(self) -> str:
            return "env-id"

        def close(self) -> None:
            pass

    FlakyClient.calls = 0
    fake_docker.reply("docker", "inspect", stdout="true 0\n")
    monkeypatch.setattr(native, "PyEnvClient", FlakyClient)

    with rlmesh.SandboxEnv("CartPole-v1"):
        pass

    assert timeouts == [1.0, 1.0]


def test_prebuilt_source_rejects_security_build_options() -> None:
    for name in ("trust_remote_code", "allow_unpinned_hf"):
        with pytest.raises(ValueError, match=name):
            sandbox._warn_ignored_build_options(
                rlmesh.SandboxBuild(**{name: True})  # type: ignore[arg-type]
            )


def test_binding_json_names_unserializable_param() -> None:
    with pytest.raises(TypeError, match="construction param 'camera'"):
        sandbox.binding_json({"camera": object()})


def test_sandbox_vector_env_rejects_unknown_vectorization_mode() -> None:
    with pytest.raises(ValueError, match="vectorization_mode"):
        rlmesh.SandboxVectorEnv("CartPole-v1", 2, vectorization_mode="Async")


def test_sandbox_vector_env_default_mode_is_auto(
    monkeypatch: pytest.MonkeyPatch, fake_docker: FakeDocker
) -> None:
    class _VecContract:
        num_envs = 2

    class _OkVectorClient:
        def __init__(
            self,
            address: str,
            *,
            connect_timeout_seconds: float | None = None,
            request_timeout_seconds: float | None = None,
        ) -> None:
            self._address = address

        def address(self) -> str:
            return self._address

        def handshake(self) -> _VecContract:
            return _VecContract()

        def env_id(self) -> str:
            return "env-id"

        def num_envs(self) -> int:
            return 2

        def close(self) -> None:
            pass

    monkeypatch.setattr(native, "PyVectorEnvClient", _OkVectorClient)

    with rlmesh.SandboxVectorEnv("CartPole-v1", 2):
        pass

    assert fake_docker.started[-1]["vectorization_mode"] is None


def test_top_level_sandbox_option_is_rejected_not_swallowed() -> None:
    for name in (
        "trust_remote_code",
        "allow_unpinned_hf",
        "packages",
        "gpus",
        "volumes",
    ):
        with pytest.raises(TypeError, match="build=SandboxBuild"):
            sandbox.reject_sandbox_option_params({name: True})


def test_an_image_built_with_rlmesh_0_1_is_refused_naming_it(
    fake_docker: FakeDocker,
) -> None:
    import socket

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(2)

    def v1_server() -> None:
        for _ in range(2):
            conn, _ = listener.accept()
            with conn:
                if conn.recv(64):
                    conn.sendall(bytes([0, 0, 0, 4, 0, 0, 0, 0, 0]))

    thread = threading.Thread(target=v1_server, daemon=True)
    thread.start()
    real = _docker.Docker()
    fake_docker.is_listening = real.is_listening
    fake_docker.answers_v1 = real.answers_v1
    info = sandbox.SandboxInfo(
        requested_source="old-model:0.1",
        resolved_source="docker://old-model:0.1",
        address=f"127.0.0.1:{listener.getsockname()[1]}/model",
        container_id="container-1",
    )

    def never(_attempt: float) -> None:
        raise ConnectionError("no session here")

    with pytest.raises(ValueError, match=r"'old-model:0.1' was built with rlmesh 0.1"):
        sandbox.wait_serving(info, 30.0, never)
    thread.join(timeout=5)
    listener.close()


_OLDER_HOST = (
    "participant driver-1 speaks session wire revision 5 (a later pre-release); "
    "this host speaks revision 2 (declared editions); rebuild both from the same release"
)
_ALPHA_8_HOST = (
    "participant driver-1 speaks session wire revision 5 (a later pre-release); "
    "this host speaks revision 4 (the pair channel); rebuild both from the same release"
)


@pytest.mark.parametrize(
    "refusal",
    [
        rlmesh.ProtocolException(f"refused by the host: Incompatible: {_OLDER_HOST}"),
        rlmesh.ProtocolException(f"refused by the host: Incompatible: {_ALPHA_8_HOST}"),
        rlmesh.ProtocolException(
            "the model server refused a dial for model 'model': "
            + _OLDER_HOST.replace("driver-1", "probe-1")
        ),
        ValueError(
            "env speaks pair revision 2; this build speaks pair revision 1; "
            "rebuild both from the same release"
        ),
        ConnectionError(
            "could not connect to an env at '127.0.0.1:40000#…/env'; is the "
            f"EnvServer running? (refused by the host: GroupBusy: {_OLDER_HOST})"
        ),
    ],
)
def test_an_image_on_another_wire_revision_is_refused_on_the_first_attempt(
    fake_docker: FakeDocker, refusal: Exception
) -> None:
    info = sandbox.SandboxInfo(
        requested_source="image://old-env:a5",
        resolved_source="docker://old-env:a5",
        address="127.0.0.1:40000/env",
        container_id="container-1",
    )
    attempts: list[float] = []

    def refused(attempt: float) -> None:
        attempts.append(attempt)
        raise refusal

    with pytest.raises(ValueError) as failed:
        sandbox.wait_serving(info, 30.0, refused)

    assert str(failed.value) == (
        "'image://old-env:a5' was built with an rlmesh release on another wire "
        f"revision; rebuild it with this release, rlmesh {rlmesh.__version__}: "
        f"{refusal}"
    )
    assert failed.value.__cause__ is refusal
    assert len(attempts) == 1
    assert fake_docker.runs == []


def test_a_container_not_serving_yet_is_dialled_again(
    monkeypatch: pytest.MonkeyPatch, fake_docker: FakeDocker
) -> None:
    fake_docker.reply("docker", "inspect", stdout="true 0\n")
    monkeypatch.setattr(sandbox.time, "sleep", lambda _seconds: None)
    info = sandbox.SandboxInfo(**_start_result())
    failures: list[Exception] = [
        ConnectionError(
            "could not connect to an env at '127.0.0.1:40000#…/env'; is the "
            "EnvServer running? (no reply from the session host within 900ms)"
        ),
        TimeoutError(
            "operation timed out after 900ms waiting for model model to answer at "
            "127.0.0.1:40000"
        ),
    ]
    attempts: list[float] = []

    def comes_up(attempt: float) -> None:
        attempts.append(attempt)
        if failures:
            raise failures.pop(0)

    sandbox.wait_serving(info, 30.0, comes_up)

    assert len(attempts) == 3
