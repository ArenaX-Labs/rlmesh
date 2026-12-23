"""What a sandbox source means: a gym id to build, or a Docker image to run."""

from __future__ import annotations

import re
import shlex
import subprocess
import sys
import warnings
from collections.abc import Mapping
from typing import Literal

from . import _docker

SourceKind = Literal["build", "prebuilt"]

DOCKER_TIMEOUT_SECONDS = 60.0

#: A 40 GB image took over 60 s to mount on a busy machine.
DOCKER_RUN_TIMEOUT_SECONDS = 300.0

DOCKER_PULL_TIMEOUT_SECONDS = 1800.0


def run_docker(
    cmd: list[str],
    *,
    timeout: float = DOCKER_TIMEOUT_SECONDS,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """``env`` holds what ``-e NAME`` passes on, so that a secret stays out of argv."""
    try:
        return _docker.DOCKER.run(cmd, timeout=timeout, env=env)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"waited {timeout:.0f}s for {shlex.join(cmd)!r}, and Docker has not "
            "answered: its daemon is busy or stuck; see whether 'docker ps' answers, "
            "then try again"
        ) from exc


_GYM_VERSION_RE = re.compile(r"-v\d+$")

#: Gymnasium ids are CamelCase or ``module:Env-v0``, which Docker refuses.
_COMPONENT = r"[a-z0-9]+(?:(?:\.|_|__|-+)[a-z0-9]+)*"
_DOCKER_NAME_RE = re.compile(rf"^{_COMPONENT}(?:/{_COMPONENT})*$")


def resolve_source_kind(
    source: str, *, prefer_build: bool = False
) -> tuple[SourceKind, str]:
    """Classify a sandbox source and return ``(kind, resolved_ref)``.

    * ``gym://``, ``hf://``: build. ``docker://``, ``image://``: run.
    * ``...-v<int>``: build, also when a local image has that name and a gym package registers the id
      or build options were given, with a warning; else that image runs.
    * ``img:tag`` or a digest: run, pulled if needed.
    * Any other name: run a local image of that name, never pulled; else an error naming
      ``docker://`` and ``gym://``.
    """
    value = source.strip()
    if not value:
        raise ValueError("sandbox source must not be empty")
    if value.startswith(("gym://", "hf://")):
        return "build", value
    for scheme in ("docker://", "image://"):
        if value.startswith(scheme):
            ref = value[len(scheme) :].strip()
            if not ref:
                raise ValueError(f"{scheme} source must include an image tag")
            return "prebuilt", ref
    if "://" in value:
        raise ValueError(f"unsupported sandbox source scheme: {source!r}")
    if looks_like_gym_id(value):
        return _resolve_gym_shaped(source, value, prefer_build=prefer_build)
    if not _is_image_shaped(value):
        return _resolve_tagless(source, value)
    if not _docker.DOCKER.available():
        raise RuntimeError(
            f"{source!r} looks like a Docker image but the Docker CLI is not on "
            "PATH; install Docker, or use gym://... to build from source / "
            "docker://... to force a prebuilt image"
        )
    if docker_image_exists(value):
        _log_resolution(source, "prebuilt", "local Docker image")
        return "prebuilt", value
    pulled, pull_stderr = docker_pull(value)
    if pulled:
        _log_resolution(source, "prebuilt", "pulled Docker image")
        return "prebuilt", value
    detail = f"; docker pull failed with:\n{pull_stderr}" if pull_stderr else ""
    raise ValueError(
        f"{source!r} looks like a Docker image but was not found locally or "
        "pullable; use gym://... to build from source or docker://... to force a "
        f"prebuilt image{detail}"
    )


def _resolve_tagless(source: str, value: str) -> tuple[SourceKind, str]:
    if not _docker.DOCKER.available():
        raise ValueError(
            f"cannot classify sandbox source {source!r} (Docker CLI not on PATH "
            "to probe local images); use docker://"
            f"{value} to run it as a prebuilt image (pulls if needed) or gym://"
            f"{value} to build it from source"
        )
    if docker_image_exists(value):
        _log_resolution(source, "prebuilt", "local Docker image")
        return "prebuilt", value
    raise ValueError(
        f"{source!r} matches no local Docker image and has no gym version "
        "suffix; use docker://"
        f"{value} to run it as a prebuilt image (pulls if needed) or gym://"
        f"{value} to build it from source"
    )


def _resolve_gym_shaped(
    source: str, value: str, *, prefer_build: bool
) -> tuple[SourceKind, str]:
    if (
        _DOCKER_NAME_RE.match(value) is None
        or not _docker.DOCKER.available()
        or not docker_image_exists(value)
    ):
        _log_resolution(source, "build", "gym id")
        return "build", value
    if prefer_build or gym_id_registered(value):
        why = (
            "build options were given" if prefer_build else "it is a registered gym id"
        )
        warnings.warn(
            f"sandbox source {source!r} names both a gym id and a local Docker "
            f"image; building the gym env from source because {why}. Use "
            f"docker://{value} to run the image, or gym://{value} to build "
            "without this warning",
            stacklevel=3,
        )
        _log_resolution(source, "build", "gym id; a local image has the same name")
        return "build", value
    _log_resolution(
        source, "prebuilt", "local Docker image; no installed gym package registers it"
    )
    return "prebuilt", value


def gym_id_registered(value: str) -> bool:
    """Imports nothing, so an id that a package registers on import reads as unregistered."""
    try:
        from gymnasium.envs.registration import registry
    except ImportError:
        return False
    return value in registry


def looks_like_gym_id(value: str) -> bool:
    """Every Gymnasium id ends in ``-v<int>``; a colon alone could be ``pkg:Env-v0`` or an image."""
    return _GYM_VERSION_RE.search(value) is not None


def _is_image_shaped(value: str) -> bool:
    if looks_like_gym_id(value):
        return False
    return "@sha256:" in value or ":" in value.rsplit("/", 1)[-1]


def docker_image_exists(image: str) -> bool:
    proc = run_docker(["docker", "image", "inspect", image])
    return proc.returncode == 0


def docker_pull(image: str) -> tuple[bool, str]:
    """``(ok, last lines of stderr)``."""
    print(f"rlmesh: pulling image {image!r}...", file=sys.stderr, flush=True)
    proc = run_docker(["docker", "pull", image], timeout=DOCKER_PULL_TIMEOUT_SECONDS)
    stderr_tail = "\n".join(proc.stderr.strip().splitlines()[-5:])
    return proc.returncode == 0, stderr_tail


def _log_resolution(source: str, kind: SourceKind, detail: str) -> None:
    print(
        f"rlmesh: resolved {source!r} -> {kind} ({detail})", file=sys.stderr, flush=True
    )


__all__ = [
    "DOCKER_PULL_TIMEOUT_SECONDS",
    "DOCKER_RUN_TIMEOUT_SECONDS",
    "DOCKER_TIMEOUT_SECONDS",
    "SourceKind",
    "docker_image_exists",
    "docker_pull",
    "gym_id_registered",
    "looks_like_gym_id",
    "resolve_source_kind",
    "run_docker",
]
