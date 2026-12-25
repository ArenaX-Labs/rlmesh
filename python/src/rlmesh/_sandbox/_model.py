from __future__ import annotations

import os
import threading
from typing import TYPE_CHECKING, Any, NoReturn

from .._upgrade import removed
from . import _docker
from ._sources import looks_like_gym_id
from .session import (
    OF_ANOTHER_PROCESS,
    SANDBOX_REMOTE_CONNECT_TIMEOUT_SECONDS,
    SandboxRuntime,
    container_stopped,
    normalize_gpus,
    normalize_user,
    reject_sandbox_option_params,
    start_prebuilt_container,
    string_sequence,
    wait_serving,
    with_container_logs,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .._models import Binding, RunResult
    from .._models.base import ModelBase
    from ..types import LocalEnvTarget

__all__ = ["SandboxModel"]

_IMAGE_SCHEMES = ("image://", "docker://")


def _resolve_model_source(source: object) -> str:
    if not isinstance(source, str):
        raise TypeError(
            "SandboxModel requires a prebuilt image source string (e.g. "
            f"'smolvla:latest' or 'docker://smolvla:latest'); got "
            f"{type(source).__name__}"
        )
    raw = source.strip()
    tag = raw
    had_scheme = False
    for scheme in _IMAGE_SCHEMES:
        if tag.startswith(scheme):
            tag = tag[len(scheme) :].strip()
            had_scheme = True
            break
    if not tag or "://" in tag:
        raise ValueError(
            "SandboxModel source must be an image tag (e.g. 'smolvla:latest') or "
            f"image://<tag> / docker://<tag>; got {source!r}"
        )
    if not had_scheme and looks_like_gym_id(tag):
        raise ValueError(
            f"SandboxModel source {source!r} looks like a gym env id, not a model "
            "image; pass a prebuilt image (e.g. 'smolvla:latest') or image://<tag>"
        )
    return tag


class SandboxModel:
    """A model served from a Docker container of its own.

    The source is an image that serves a model with rlmesh 0.2 (``smolvla:latest``,
    ``docker://...``), and ``**params`` are the arguments of the model's ``load``. ``runtime`` sets
    ``docker run`` flags, such as ``gpus`` or ``volumes`` for a checkpoint.

    :meth:`run` and :meth:`bind` drive it as ``rlmesh.Model(address)`` would, and start the container
    first. :meth:`run` also takes a :class:`~rlmesh.SandboxEnv`.
    """

    _process: int | None = None

    def __init__(
        self,
        source: object,
        /,
        *,
        runtime: SandboxRuntime | None = None,
        connect_timeout_seconds: float = SANDBOX_REMOTE_CONNECT_TIMEOUT_SECONDS,
        **params: object,
    ) -> None:
        self._image = _resolve_model_source(source)
        reject_sandbox_option_params(params)
        run = runtime or SandboxRuntime()
        self._gpus = normalize_gpus(run.gpus)
        self._devices = string_sequence("devices", run.devices)
        self._volumes = string_sequence("volumes", run.volumes)
        self._user = normalize_user(run.user)
        self._binding = dict(params)
        self._connect_timeout = connect_timeout_seconds
        self._address: str | None = None
        self._container_id: str | None = None
        self._model: ModelBase[Any, Any] | None = None
        self._closed = False
        self._serving = threading.Lock()
        self._process = os.getpid()

    def serve(self) -> SandboxModel:
        """Start the container and return once the model answers; a running one is kept.

        One that does not answer is stopped before the error is raised.
        """
        if self._process not in (None, os.getpid()):
            raise RuntimeError(OF_ANOTHER_PROCESS.format("SandboxModel"))
        with self._serving:
            return self._serve()

    def _serve(self) -> SandboxModel:
        if self._address is not None:
            return self
        from .._rlmesh import model_answers

        info = start_prebuilt_container(
            self._image,
            requested_source=self._image,
            name="model",
            binding=self._binding,
            gpus=self._gpus,
            devices=self._devices,
            volumes=self._volumes,
            user=self._user,
        )
        try:
            wait_serving(
                info,
                self._connect_timeout,
                lambda attempt: model_answers(info.address, attempt),
                role="model",
            )
        except BaseException:
            _docker.DOCKER.stop(container_id=info.container_id, kill=True)
            raise
        self._container_id = info.container_id
        self._address = info.address
        self._closed = False
        return self

    def run(self, env: LocalEnvTarget, **options: Any) -> RunResult:
        """Run the served model against ``env``, as :meth:`rlmesh.Model.run` does."""
        model = self._served()
        try:
            return model.run(env, **options)
        except Exception as exc:
            self._explain(exc)
            raise

    def run_routes(
        self, envs: Sequence[LocalEnvTarget], **options: Any
    ) -> list[RunResult | Exception]:
        """Drive the served model as :meth:`Model.run_routes <rlmesh.Model.run_routes>` does (Experimental)."""
        model = self._served()
        try:
            results = model.run_routes(envs, **options)
        except Exception as exc:
            self._explain(exc)
            raise
        for result in results:
            if isinstance(result, Exception):
                self._explain(result)
        return results

    def _explain(self, exc: Exception) -> None:
        """Add the container's last log lines to a failure of the model: they are gone once it is removed."""
        from .._rlmesh import ModelException

        container_id = self._container_id
        if container_id is None:
            return
        if isinstance(exc, ModelException) or container_stopped(container_id):
            with_container_logs(exc, container_id, "model")

    def bind(self, env: LocalEnvTarget, **options: Any) -> Binding[Any, Any]:
        """Bind the served model to ``env``, as :meth:`rlmesh.Model.bind` does."""
        return self._served().bind(env, **options)

    def _served(self) -> ModelBase[Any, Any]:
        self.serve()
        if self._model is None:
            from .._native import Model

            self._model = Model(self.address)
        return self._model

    def session(self, *args: object, **kwargs: object) -> NoReturn:
        """Removed in 0.2: use ``bind(target)``."""
        _ = args, kwargs
        removed(
            "SandboxModel.session(env)",
            "SandboxModel(...).bind(target) returns a Binding you step by hand",
        )

    @property
    def address(self) -> str:
        if self._address is None:
            raise RuntimeError(
                "SandboxModel is not serving; call serve() (or use it as a context "
                "manager) before reading address"
            )
        return self._address

    @property
    def container_id(self) -> str:
        if self._container_id is None:
            raise RuntimeError(
                "SandboxModel is not serving; call serve() before reading container_id"
            )
        return self._container_id

    def shutdown(self) -> None:
        """Stop the container, if one runs. A forked child leaves its parent's alone."""
        if self._process not in (None, os.getpid()):
            return
        if self._model is not None:
            self._model.close()
            self._model = None
        if self._closed or self._container_id is None:
            return
        # Mark closed only after the stop succeeds, so a failed stop can be retried.
        _docker.DOCKER.stop(container_id=self._container_id)
        self._closed = True
        self._address = None
        self._container_id = None

    def __enter__(self) -> SandboxModel:
        return self.serve()

    def __exit__(self, *exc: object) -> bool:
        self.shutdown()
        return False

    def __del__(self) -> None:
        try:
            self.shutdown()
        except Exception:
            pass
