"""Run and binding targets.

Their classification, a local env's contract and factory build, the env-side
value bridge, and the owner-shutdown shim.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from .._server import EnvServer
    from .._value_conversion import ValueBridge

__all__ = [
    "adapter_env_bridge",
    "classify_env_target",
    "factory_env",
    "local_contract",
    "local_edition",
    "serve_local",
    "shutdown_env",
]


def classify_env_target(target: object) -> tuple[str, Any]:
    """Classify a session/run env target under ONE duck-type precedence.

    Returns ``(kind, payload)``:

    * ``("address", str)`` -- a bare address string, or an object exposing a
      dialable ``address`` (the payload is the address string).
    * ``("handle", env)`` -- a live env exposing a native ``env_contract``
      (a remote/served handle such as ``RemoteEnv`` / ``RemoteVectorEnv``).
    * ``("env", env)`` -- a plain local env exposing ``reset``/``step``.
    * ``("factory", factory)`` -- an :class:`~rlmesh.EnvFactory` (``make``).

    Both :func:`connect_env` (the session loop) and ``Model.run`` (the native
    loop) resolve their targets through this single classifier, so an object
    never classifies differently between the two entry points -- what differs
    is only what each loop *does* with a kind (a session drives a handle
    in-process; the native loop dials its address).
    """
    if isinstance(target, str):
        return ("address", target)
    if hasattr(target, "reset") and hasattr(target, "step"):
        if _native_contract(target) is not None:
            return ("handle", target)
        return ("env", target)
    if hasattr(target, "make"):
        return ("factory", target)
    address = getattr(target, "address", None)
    if isinstance(address, str):
        return ("address", address)
    raise TypeError(
        "run()/bind() expect a live env exposing reset() and step(), an "
        "EnvFactory exposing make(), an object exposing a dialable address, or "
        f"an address string; got {type(target).__name__} (an object exposing "
        "only env_contract cannot be stepped)"
    )


@dataclass(frozen=True)
class _LocalEnvContract:
    """Client-side stand-in for an env contract when driving a *local* env.

    A served env publishes a native ``EnvContract`` (spaces + metadata) over the
    handshake; a local env object exposes the same pieces directly. Bundling them
    here lets the adapter-resolution path be identical for local and remote envs --
    the env's tags ride in ``env.metadata`` (attached by :func:`rlmesh.adapters.tag`
    or :meth:`rlmesh.EnvFactory.make`).
    """

    metadata: Mapping[str, Any] | None
    observation_space: object
    action_space: object
    num_envs: int


def _native_contract(env: object) -> object | None:
    """Return a real ``env_contract`` (a remote/served handle) or ``None`` for a local env.

    Reads the attribute off the type or instance ``__dict__`` rather than via
    ``getattr``, so a gymnasium env does not trigger its deprecated
    wrapper-attribute forwarding warning just because we probed for a contract.
    """
    if getattr(type(env), "env_contract", None) is not None or (
        "env_contract" in getattr(env, "__dict__", {})
    ):
        try:
            return cast("Any", env).env_contract
        except AttributeError:
            return None
    return None


def local_contract(env: object) -> Any:
    return _LocalEnvContract(
        metadata=getattr(env, "metadata", None),
        observation_space=getattr(env, "observation_space", None),
        action_space=getattr(env, "action_space", None),
        num_envs=_num_envs(env),
    )


def _num_envs(env: object) -> int:
    # Probe the type / instance __dict__, not getattr: a gymnasium env warns on
    # wrapper-attribute forwarding.
    if getattr(type(env), "num_envs", None) is not None or (
        "num_envs" in getattr(env, "__dict__", {})
    ):
        try:
            return int(cast("Any", env).num_envs or 1)
        except (AttributeError, TypeError, ValueError):
            return 1
    return 1


def factory_env(factory: object) -> Any:
    """Build a local env from an EnvFactory: ``prepare()`` + ``make()``.

    ``EnvFactory.make`` stamps the factory's ``tags`` onto the env it returns, so a
    spec'd model can resolve its adapter from the local env alone -- no serving.
    """
    from .._bootstrap.loaders import construct_authored_env

    return construct_authored_env(factory)


def local_edition(source: object) -> str:
    """The edition a local env (or the factory that builds it) runs at when served in this process."""
    from .._editions import resolve_workflow_edition

    declared = getattr(type(source), "workflow_edition", None)
    return resolve_workflow_edition(declared if isinstance(declared, str) else None)


def serve_local(env: object, address: str, workflow_edition: str) -> EnvServer:
    """Serve a caller's local env at ``address`` from this process, started.

    The server announces nothing and leaves the env's ``close()`` to its caller.
    """
    from .._editions import declaring
    from .._server import EnvServer, VectorServerEnvLike, loopback

    token = loopback.set(True)
    try:
        with declaring(workflow_edition):
            server = EnvServer(
                cast("VectorServerEnvLike", env),
                address,
                framework=getattr(env, "_bridge", None),
                close_env_on_shutdown=False,
            )
    finally:
        loopback.reset(token)
    server.start()
    return server


def adapter_env_bridge(client: Any) -> ValueBridge:
    """The bridge for the framework the env hands its observations *in*.

    The env-side encoder/decoder must match the env's own value type, never the
    model's. A remote/served handle decodes the wire payload into its framework
    before returning it (a torch ``RemoteEnv`` hands the loop torch tensors), so
    its ``_bridge`` is the right re-encoder for the native plan -- and is why the
    served cross-framework path works. A raw local env returns observations in its
    native array type, which for a gym/gymnasium env is numpy, so default to the
    numpy bridge: the model's framework bridge would reject numpy (the
    cross-framework local-driving bug). A custom local env that emits another
    framework's tensors can expose ``_bridge`` on its class to override.
    """
    bridge = getattr(client, "_bridge", None)
    if bridge is not None:
        return cast("ValueBridge", bridge)
    from ..numpy import _numpy_bridge  # pyright: ignore[reportPrivateUsage]

    return _numpy_bridge


def shutdown_env(target: object) -> None:
    """Stop an env: a sandbox container via ``close``, else a remote owner.

    Calls the first of ``shutdown``/``close`` the target exposes, with no
    arguments (a remote owner's ``shutdown(reason=...)`` keeps its default).
    """
    # close() stops a sandbox session's container; its inherited shutdown() is the
    # remote owner-shutdown.
    from .._sandbox.session import SandboxLifecycle

    if isinstance(target, SandboxLifecycle):
        target.close()
        return
    for name in ("shutdown", "close"):
        fn = getattr(target, name, None)
        if callable(fn):
            fn()
            return
