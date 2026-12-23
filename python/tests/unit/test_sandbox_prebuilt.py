from __future__ import annotations

import json
import subprocess
from typing import TYPE_CHECKING, Any, cast

import gymnasium  # noqa: F401
import pytest
import rlmesh
from rlmesh._sandbox import _model, _sources
from rlmesh._sandbox import session as sandbox

if TYPE_CHECKING:
    from conftest import FakeDocker


@pytest.fixture(autouse=True)
def _serves(monkeypatch: pytest.MonkeyPatch, fake_docker: FakeDocker) -> None:
    monkeypatch.setattr(_model, "wait_serving", lambda *_args, **_kwargs: None)


def _local_image(fake: FakeDocker) -> None:
    fake.reply("docker", "image", "inspect", stdout="[]\n")
    fake.reply("docker", "run", "-d", stdout="container-9\n")


def _run_cmd(fake: FakeDocker) -> list[str]:
    return next(cmd for cmd in fake.runs if cmd[:3] == ["docker", "run", "-d"])


def test_gym_and_explicit_schemes_skip_docker_probe(fake_docker: FakeDocker) -> None:
    assert _sources.resolve_source_kind("CartPole-v1") == ("build", "CartPole-v1")
    assert _sources.resolve_source_kind("gym://Foo-v0") == ("build", "gym://Foo-v0")
    assert _sources.resolve_source_kind("ALE/Pong-v5") == ("build", "ALE/Pong-v5")
    assert _sources.resolve_source_kind("docker://lib:1") == ("prebuilt", "lib:1")
    assert _sources.resolve_source_kind("image://lib:1") == ("prebuilt", "lib:1")
    assert fake_docker.runs == []


def test_bare_image_tag_resolves_to_local_prebuilt(fake_docker: FakeDocker) -> None:
    fake_docker.reply("docker", "image", "inspect")
    assert _sources.resolve_source_kind("libero:latest") == (
        "prebuilt",
        "libero:latest",
    )


def test_bare_image_tag_pulls_when_not_local(fake_docker: FakeDocker) -> None:
    fake_docker.reply("docker", "image", "inspect", returncode=1)
    fake_docker.reply("docker", "pull")
    assert _sources.resolve_source_kind("repo/img:tag") == ("prebuilt", "repo/img:tag")
    assert [cmd for cmd in fake_docker.runs if cmd[1] == "pull"] == [
        ["docker", "pull", "repo/img:tag"]
    ]


def test_bare_image_tag_not_found_raises_with_pull_stderr(
    fake_docker: FakeDocker,
) -> None:
    fake_docker.reply("docker", "image", "inspect", returncode=1)
    fake_docker.reply(
        "docker", "pull", returncode=1, stderr="unauthorized: authentication required"
    )
    with pytest.raises(ValueError, match="not found locally or pullable") as excinfo:
        _sources.resolve_source_kind("nope:latest")
    assert "unauthorized: authentication required" in str(excinfo.value)


def test_a_gym_shaped_name_that_is_also_a_local_image_says_which_it_runs(
    monkeypatch: pytest.MonkeyPatch, fake_docker: FakeDocker
) -> None:
    fake_docker.reply("docker", "image", "inspect", returncode=1)
    registered: set[str] = set()
    monkeypatch.setattr(_sources, "gym_id_registered", lambda v: v in registered)

    assert _sources.resolve_source_kind("rlmesh-libero-v1") == (
        "build",
        "rlmesh-libero-v1",
    )
    assert fake_docker.runs == [["docker", "image", "inspect", "rlmesh-libero-v1"]]

    fake_docker.reply("docker", "image", "inspect", "rlmesh-libero-v1")
    assert _sources.resolve_source_kind("rlmesh-libero-v1") == (
        "prebuilt",
        "rlmesh-libero-v1",
    )

    registered.add("rlmesh-libero-v1")
    with pytest.warns(UserWarning, match=r"docker://rlmesh-libero-v1 to run the image"):
        assert _sources.resolve_source_kind("rlmesh-libero-v1") == (
            "build",
            "rlmesh-libero-v1",
        )

    registered.clear()
    with pytest.warns(UserWarning, match="because build options were given"):
        assert _sources.resolve_source_kind("rlmesh-libero-v1", prefer_build=True) == (
            "build",
            "rlmesh-libero-v1",
        )

    fake_docker.runs.clear()
    fake_docker.reply("docker", "image", "inspect", "Rlmesh-Libero-v1")
    fake_docker.reply("docker", "image", "inspect", "pkg:env-v1")
    assert _sources.resolve_source_kind("Rlmesh-Libero-v1")[0] == "build"
    assert _sources.resolve_source_kind("pkg:env-v1")[0] == "build"
    assert _sources.resolve_source_kind("gym://rlmesh-libero-v1")[0] == "build"
    assert fake_docker.runs == []


def test_gym_id_registered_reads_the_registry_without_importing() -> None:
    assert _sources.gym_id_registered("CartPole-v1")
    assert not _sources.gym_id_registered("rlmesh-libero-v1")


def test_build_options_ask_for_a_build() -> None:
    assert not sandbox._asks_for_build(sandbox.SandboxBuild())
    assert sandbox._asks_for_build(sandbox.SandboxBuild(packages=["libero"]))
    assert sandbox._asks_for_build(sandbox.SandboxBuild(trust_remote_code=True))


def test_prebuilt_run_cmd_is_hardened_with_image_last() -> None:
    cmd = sandbox.prebuilt_run_cmd(
        "img:1",
        container="c1",
        env_vars={"RLMESH_MAKE_KWARGS": '{"suite": "a"}'},
        gpus="2",
        host_port=40000,
        owner_pid=123,
        owner_pid_ns=None,
        devices=["nvidia.com/gpu=all"],
        volumes=["/h/a:/c/a", "/h/b:/c/b:ro"],
    )
    assert cmd[:3] == ["docker", "run", "-d"]
    assert "--cap-drop" in cmd and "ALL" in cmd
    assert "no-new-privileges" in cmd
    assert cmd[cmd.index("--gpus") + 1] == "2"
    assert cmd[cmd.index("--device") + 1] == "nvidia.com/gpu=all"
    v_idxs = [i for i, a in enumerate(cmd) if a == "-v"]
    assert [cmd[i + 1] for i in v_idxs] == ["/h/a:/c/a", "/h/b:/c/b:ro"]
    assert cmd[cmd.index("-e") + 1] == 'RLMESH_MAKE_KWARGS={"suite": "a"}'
    assert [cmd[i + 1] for i, a in enumerate(cmd) if a == "-p"] == [
        "127.0.0.1:40000:40000"
    ]
    assert cmd[-1] == "img:1"


def test_start_prebuilt_container_injects_binding_and_serves_in_a_session(
    fake_docker: FakeDocker,
) -> None:
    _local_image(fake_docker)

    info = sandbox.start_prebuilt_container(
        "libero:latest",
        requested_source="libero:latest",
        name="env",
        binding={"suite": "libero_spatial", "task_id": 3},
        num_envs=4,
        vectorization_mode="sync",
    )

    run_cmd = _run_cmd(fake_docker)
    assert run_cmd[-1] == "libero:latest"
    payload = next(
        a[len("RLMESH_MAKE_KWARGS=") :]
        for a in run_cmd
        if a.startswith("RLMESH_MAKE_KWARGS=")
    )
    assert json.loads(payload) == {"suite": "libero_spatial", "task_id": 3}
    assert any(a.startswith("RLMESH_NUM_ENVS=4") for a in run_cmd)
    assert any(a.startswith("RLMESH_VECTORIZATION_MODE=sync") for a in run_cmd)
    assert "RLMESH_ADDRESS=0.0.0.0:40000" in run_cmd
    assert "RLMESH_NAME=env" in run_cmd
    assert run_cmd[run_cmd.index("RLMESH_HOST_IDENTITY") - 1] == "-e"
    assert not any("secret" in a for a in run_cmd)
    assert info.container_id == "container-9"
    assert info.address == "127.0.0.1:40000#k/env"
    assert info.resolved_source == "docker://libero:latest"


def test_sandbox_model_params_inject_make_kwargs(fake_docker: FakeDocker) -> None:
    _local_image(fake_docker)

    model = rlmesh.SandboxModel(
        "smolvla:latest", checkpoint="lerobot/smolvla_base", dtype="bfloat16"
    )
    model.serve()

    run_cmd = _run_cmd(fake_docker)
    assert run_cmd[-1] == "smolvla:latest"
    payload = next(
        a[len("RLMESH_MAKE_KWARGS=") :]
        for a in run_cmd
        if a.startswith("RLMESH_MAKE_KWARGS=")
    )
    assert json.loads(payload) == {
        "checkpoint": "lerobot/smolvla_base",
        "dtype": "bfloat16",
    }


def test_prebuilt_run_cmd_emits_user_before_image() -> None:
    cmd = sandbox.prebuilt_run_cmd(
        "img:1",
        container="c1",
        env_vars={},
        gpus=None,
        host_port=40000,
        owner_pid=123,
        owner_pid_ns=None,
        user="1000",
    )
    user_index = cmd.index("--user")
    assert cmd[user_index + 1] == "1000"
    assert user_index < cmd.index("img:1")


def test_prebuilt_run_cmd_default_emits_no_user_flag() -> None:
    cmd = sandbox.prebuilt_run_cmd(
        "img:1",
        container="c1",
        env_vars={},
        gpus=None,
        host_port=40000,
        owner_pid=123,
        owner_pid_ns=None,
    )
    assert "--user" not in cmd


def test_normalize_user_accepts_uid_forms_and_rejects_blank() -> None:
    assert sandbox.normalize_user(None) is None
    assert sandbox.normalize_user(1000) == "1000"
    assert sandbox.normalize_user("1000:1000") == "1000:1000"
    for bad in ("", "  "):
        with pytest.raises(ValueError, match="user="):
            sandbox.normalize_user(bad)
    with pytest.raises(ValueError, match="user="):
        sandbox.normalize_user(-1)


def test_start_prebuilt_container_forwards_user(fake_docker: FakeDocker) -> None:
    _local_image(fake_docker)

    sandbox.start_prebuilt_container(
        "libero:latest",
        requested_source="libero:latest",
        name="env",
        binding={},
        user="1000:1000",
    )

    run_cmd = _run_cmd(fake_docker)
    assert run_cmd[run_cmd.index("--user") + 1] == "1000:1000"


def test_source_build_rejects_runtime_user(fake_docker: FakeDocker) -> None:
    with pytest.raises(ValueError, match="prebuilt"):
        sandbox.start_sandbox_container(
            "CartPole-v1",
            build=None,
            runtime=rlmesh.SandboxRuntime(user=1000),
            num_envs=1,
            vectorization_mode=None,
            binding={},
        )
    assert fake_docker.started == []


def test_sandbox_model_forwards_user(fake_docker: FakeDocker) -> None:
    _local_image(fake_docker)

    model = rlmesh.SandboxModel(
        "smolvla:latest", runtime=rlmesh.SandboxRuntime(user=1000)
    )
    assert model._user == "1000"
    model.serve()

    run_cmd = _run_cmd(fake_docker)
    assert run_cmd[run_cmd.index("--user") + 1] == "1000"


def test_sandbox_model_runtime_and_rejects_build_runtime_params() -> None:
    m = rlmesh.SandboxModel(
        "m:latest",
        runtime=rlmesh.SandboxRuntime(gpus="all", devices=["nvidia.com/gpu=all"]),
    )
    assert m._gpus == "all"
    assert m._devices == ["nvidia.com/gpu=all"]
    for name in ("gpus", "volumes", "base_image", "packages"):
        with pytest.raises(TypeError, match="build=SandboxBuild"):
            rlmesh.SandboxModel("m:latest", **{name: "x"})  # type: ignore[arg-type]


def test_a_docker_command_that_takes_too_long_is_named_with_the_wait(
    fake_docker: FakeDocker,
) -> None:
    fake_docker.reply(
        "docker",
        "inspect",
        raises=subprocess.TimeoutExpired(cmd=["docker", "inspect"], timeout=60.0),
    )
    with pytest.raises(
        RuntimeError, match="waited 60s for 'docker inspect x', and Docker has not"
    ):
        _sources.run_docker(["docker", "inspect", "x"])


def test_start_prebuilt_container_pre_pulls_missing_image(
    fake_docker: FakeDocker,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_docker.reply(
        "docker", "image", "inspect", returncode=1, stderr="No such image\n"
    )
    fake_docker.reply("docker", "pull")
    fake_docker.reply("docker", "run", "-d", stdout="container-9\n")

    info = sandbox.start_prebuilt_container(
        "img:9", requested_source="img:9", name="env", binding={}
    )

    assert [cmd for cmd in fake_docker.runs if cmd[1] == "pull"] == [
        ["docker", "pull", "img:9"]
    ]
    assert info.container_id == "container-9"
    assert "pulling image 'img:9'" in capsys.readouterr().err


def test_a_model_failure_carries_the_containers_log_lines_without_secrets(
    fake_docker: FakeDocker,
) -> None:
    key = "a" * 26 + "b2c3d4e5f6g7" + "z" * 14
    fake_docker.reply("docker", "inspect", stdout="true\n")
    fake_docker.reply(
        "docker",
        "logs",
        stdout=f"serving at 0.0.0.0:7447#{key}/model\nloading weights\n",
        stderr="Traceback: boom\n",
    )

    class Failing:
        def run(self, env: object, **options: object) -> object:
            raise rlmesh.ModelException("AssertionError")

        def run_routes(self, envs: object, **options: object) -> list[object]:
            return [rlmesh.ModelException("AssertionError"), ValueError("not mine")]

    model = rlmesh.SandboxModel("policy:latest")
    model._address = "127.0.0.1:40000#k/model"  # pyright: ignore[reportPrivateUsage]
    model._container_id = "c1"  # pyright: ignore[reportPrivateUsage]
    model._model = Failing()  # type: ignore[assignment]  # pyright: ignore[reportPrivateUsage]
    model._closed = True  # pyright: ignore[reportPrivateUsage]

    with pytest.raises(rlmesh.ModelException) as failed:
        model.run(cast(Any, object()))
    text = str(failed.value)
    assert text.startswith(
        "[INTERNAL] AssertionError\nthe model container's last log lines:\n"
    )
    assert "loading weights" in text and "Traceback: boom" in text
    assert key not in text and "0.0.0.0:7447#…/model" in text
    assert fake_docker.runs[-1] == ["docker", "logs", "--tail", "40", "c1"]

    first, other = model.run_routes(cast(Any, [object(), object()]))
    assert "the model container's last log lines" in str(first)
    assert str(other) == "not mine"
