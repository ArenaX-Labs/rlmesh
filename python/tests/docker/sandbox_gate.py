from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
IMAGES = Path(__file__).resolve().parent / "images"
LABEL = "rlmesh.test.run"

TIMINGS: dict[str, list[float]] = defaultdict(list)


def run_id() -> str:
    raw = os.environ.get("RLMESH_DOCKER_GATE_RUN") or (
        f"rlmesh-gate-{ROOT.name}-{os.getpid()}"
    )
    return re.sub(r"[^a-z0-9_.-]", "-", raw.lower())


def docker_missing() -> str | None:
    if shutil.which("docker") is None:
        return "the docker CLI is not on PATH"
    try:
        proc = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return "the Docker daemon did not answer `docker info` within 30s"
    if proc.returncode != 0:
        return f"the Docker daemon is unreachable: {proc.stderr.strip()}"
    return None


def docker(*args: str, env: dict[str, str] | None = None) -> str:
    proc = subprocess.run(
        ["docker", *args],
        capture_output=True,
        text=True,
        timeout=600,
        env=None if env is None else {**os.environ, **env},
    )
    if proc.returncode != 0:
        raise RuntimeError(f"docker {args[0]} failed: {proc.stderr.strip()}")
    return proc.stdout.strip()


def remove_labelled(run: str) -> None:
    selector = f"label={LABEL}={run}"
    containers = docker("ps", "-aq", "--filter", selector).split()
    if containers:
        docker("rm", "-f", *containers)
    images = sorted(set(docker("images", "-q", "--filter", selector).split()))
    if images:
        docker("rmi", "-f", *images)


@dataclass(frozen=True)
class GateImages:
    run: str
    env: str
    model: str
    exits: str
    raises: str


def _wheel() -> Path:
    if wheel := os.environ.get("RLMESH_DOCKER_GATE_WHEEL"):
        return Path(wheel)
    pytest.fail(
        "RLMESH_DOCKER_GATE_WHEEL names no wheel: run `mise run test:sandbox:docker`, "
        "which builds one from this tree"
    )


def _image_exists(tag: str) -> bool:
    proc = subprocess.run(
        ["docker", "image", "inspect", tag], capture_output=True, timeout=60
    )
    return proc.returncode == 0


def build_images(run: str) -> GateImages:
    images = GateImages(
        run=run,
        env=f"{run}-env:gate",
        model=f"{run}-model:gate",
        exits=f"{run}-exits:gate",
        raises=f"{run}-raises:gate",
    )
    if os.environ.get("RLMESH_DOCKER_GATE_KEEP_IMAGES") == "1" and all(
        _image_exists(tag)
        for tag in (images.env, images.model, images.exits, images.raises)
    ):
        return images
    wheel = _wheel()
    with tempfile.TemporaryDirectory(prefix="rlmesh-docker-gate-") as context:
        ctx = Path(context)
        shutil.copy2(wheel, ctx / wheel.name)
        shutil.copy2(IMAGES / "env_entrypoint.py", ctx / "env_entrypoint.py")
        shutil.copy2(IMAGES / "model_entrypoint.py", ctx / "model_entrypoint.py")
        shutil.copy2(IMAGES / "exits.py", ctx / "exits.py")
        shutil.copy2(IMAGES / "raises.py", ctx / "raises.py")
        base = os.environ.get("RLMESH_DOCKER_GATE_BASE", "python:3.12-slim")
        for target, tag in (
            ("env", images.env),
            ("model", images.model),
            ("exits", images.exits),
            ("raises", images.raises),
        ):
            docker(
                "build",
                "--quiet",
                "--target",
                target,
                "--build-arg",
                f"BASE={base}",
                "--label",
                f"{LABEL}={run}",
                "-t",
                tag,
                "-f",
                str(IMAGES / "Dockerfile"),
                str(ctx),
            )
    return images


def check_same_build(images: GateImages) -> None:
    """The containers run the wheel under test, and it speaks as this host does."""
    from rlmesh._rlmesh import build_info

    probe = (
        "import hashlib, pathlib, rlmesh._rlmesh as native; i = native.build_info(); "
        "print(f'{i.version} wire {i.session_wire_revision}'); "
        "print(hashlib.sha256(pathlib.Path(native.__file__).read_bytes()).hexdigest())"
    )
    inside, extension = docker(
        "run",
        "--rm",
        "--label",
        f"{LABEL}={images.run}",
        "--entrypoint",
        "python",
        images.env,
        "-c",
        probe,
    ).splitlines()
    wheel = _wheel()
    with zipfile.ZipFile(wheel) as archive:
        built = hashlib.sha256(archive.read("rlmesh/_rlmesh.abi3.so")).hexdigest()
    if extension != built:
        pytest.fail(f"the gate's images do not run {wheel}: another wheel is in them")
    info = build_info()
    here = f"{info.version} wire {info.session_wire_revision}"
    if inside != here:
        pytest.fail(
            f"{wheel} is rlmesh build {inside!r} and this host runs {here!r}; rebuild "
            "the wheel from this tree (`mise run test:sandbox:docker --rebuild`)"
        )
