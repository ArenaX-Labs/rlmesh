from __future__ import annotations

from typing import TypeVar

from .._client import RemoteEnvBase, RemoteVectorEnvBase
from .session import (
    SANDBOX_REMOTE_CONNECT_TIMEOUT_SECONDS,
    SandboxBuild,
    SandboxInfo,
    SandboxLifecycle,
    SandboxRuntime,
    model_render_size,
    reject_sandbox_option_params,
    reject_single_env_vector_option,
    start_sandbox_container,
)

ValueT = TypeVar("ValueT")
ActionT = TypeVar("ActionT")

__all__ = [
    "SandboxBuild",
    "SandboxEnvBase",
    "SandboxInfo",
    "SandboxRuntime",
    "SandboxVectorEnvBase",
]


class SandboxEnvBase(SandboxLifecycle, RemoteEnvBase[ValueT, ActionT]):
    """One environment in a Docker container of its own, stopped on close (experimental).

    Args:
        source: A Gymnasium id, ``gym://`` or ``hf://`` to build an image, or an image that serves
            an env (``docker://img``, ``img:tag``).
        build: How to build; ignored for an image.
        runtime: How to run an image, such as ``gpus="all"``. For SAPIEN or Vulkan use
            ``devices=["nvidia.com/gpu=all"]``.
        connect_timeout_seconds: How long to wait for the env. The container answers only once
            ``make()`` has returned: raise it for a large simulator.
        model: The model the env will run against: the camera size its spec asks for is set on the
            env (:attr:`~rlmesh.EnvFactory.render_params`). Images only.
        **params: The arguments of the env's ``make``.
    """

    def __init__(
        self,
        source: str,
        /,
        *,
        build: SandboxBuild | None = None,
        runtime: SandboxRuntime | None = None,
        connect_timeout_seconds: float = SANDBOX_REMOTE_CONNECT_TIMEOUT_SECONDS,
        model: object | None = None,
        **params: object,
    ) -> None:
        reject_single_env_vector_option(params)
        reject_sandbox_option_params(params)
        self._source = source
        self._closed = False
        self.sandbox = start_sandbox_container(
            source,
            build=build,
            runtime=runtime,
            num_envs=1,
            vectorization_mode=None,
            binding=params,
            render_size=model_render_size(model, connect_timeout_seconds),
        )
        self._attach(connect_timeout_seconds)

    def _detach(self) -> None:
        super(SandboxLifecycle, self).close()


class SandboxVectorEnvBase(SandboxLifecycle, RemoteVectorEnvBase[ValueT, ActionT]):
    """A vector environment in a Docker container of its own, stopped on close (experimental).

    Args:
        source: As for a single env.
        num_envs: How many lanes, at least 2.
        vectorization_mode: ``"sync"`` or ``"async"``; ``None`` lets the container choose.
        build: How to build; ignored for an image.
        runtime: How to run an image.
        connect_timeout_seconds: How long to wait for the env, whose ``make()`` comes first.
        model: The model the env will run against, for its camera size.
        **params: The arguments of the env's ``make``.
    """

    def __init__(
        self,
        source: str,
        /,
        num_envs: int,
        *,
        vectorization_mode: str | None = None,
        build: SandboxBuild | None = None,
        runtime: SandboxRuntime | None = None,
        connect_timeout_seconds: float = SANDBOX_REMOTE_CONNECT_TIMEOUT_SECONDS,
        model: object | None = None,
        **params: object,
    ) -> None:
        if num_envs < 2:
            raise ValueError("SandboxVectorEnv requires num_envs >= 2")
        if vectorization_mode not in (None, "sync", "async"):
            raise ValueError(
                "vectorization_mode must be 'sync' or 'async' (or None to let "
                f"the container choose); got {vectorization_mode!r}"
            )
        reject_sandbox_option_params(params)
        self._source = source
        self._closed = False
        self.sandbox = start_sandbox_container(
            source,
            build=build,
            runtime=runtime,
            num_envs=num_envs,
            vectorization_mode=vectorization_mode,
            binding=params,
            render_size=model_render_size(model, connect_timeout_seconds),
        )
        self._attach(connect_timeout_seconds)

    def _detach(self) -> None:
        super(SandboxLifecycle, self).close()
