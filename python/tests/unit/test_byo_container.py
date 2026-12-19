from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import rlmesh
import rlmesh._sandbox._model as model_mod

if TYPE_CHECKING:
    from conftest import FakeDocker


@pytest.fixture(autouse=True)
def _serves(monkeypatch: pytest.MonkeyPatch, fake_docker: FakeDocker) -> None:
    monkeypatch.setattr(model_mod, "wait_serving", lambda *_args, **_kwargs: None)
    fake_docker.reply("docker", "image", "inspect", stdout="[]\n")
    fake_docker.reply("docker", "run", "-d", stdout="container-abc\n")


def test_image_source_serve_starts_a_published_container(
    fake_docker: FakeDocker,
) -> None:
    model = rlmesh.SandboxModel("image://my-model:latest")
    assert model.serve() is model

    cmd = fake_docker.runs[-1]
    assert cmd[:3] == ["docker", "run", "-d"]
    assert cmd[-1] == "my-model:latest"
    assert "127.0.0.1:40000:40000" in cmd
    assert "RLMESH_NAME=model" in cmd
    assert "--cap-drop" in cmd and "no-new-privileges" in cmd
    assert model.container_id == "container-abc"
    assert model.address == "127.0.0.1:40000#k/model"


def test_gpus_requests_the_device_on_serve(fake_docker: FakeDocker) -> None:
    model_mod.SandboxModel(
        "image://m:latest", runtime=rlmesh.SandboxRuntime(gpus=2)
    ).serve()
    serve_cmd = fake_docker.runs[-1]
    assert serve_cmd[serve_cmd.index("--gpus") + 1] == "2"


def test_no_gpus_by_default(fake_docker: FakeDocker) -> None:
    model_mod.SandboxModel("image://m:latest").serve()
    assert "--gpus" not in fake_docker.runs[-1]


def test_gpus_rejects_empty() -> None:
    with pytest.raises(ValueError, match="gpus="):
        rlmesh.SandboxModel(
            "image://m:latest", runtime=rlmesh.SandboxRuntime(gpus="  ")
        )


def test_image_source_requires_a_tag() -> None:
    with pytest.raises(ValueError, match="image tag"):
        rlmesh.SandboxModel("image://")
