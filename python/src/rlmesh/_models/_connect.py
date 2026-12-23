from __future__ import annotations

from collections.abc import Mapping, Sequence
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
    "refuse_class",
    "serve_local",
    "shutdown_env",
]


def refuse_class(env: object) -> None:
    if isinstance(env, type) and hasattr(env, "reset") and hasattr(env, "step"):
        raise TypeError(
            f"{env.__name__} is an env class: pass an env, {env.__name__}()"
        )


def classify_env_target(target: object) -> tuple[str, Any]:
    if isinstance(target, str):
        return ("address", target)
    if hasattr(target, "reset") and hasattr(target, "step"):
        refuse_class(target)
        if _native_contract(target) is not None:
            return ("handle", target)
        return ("env", target)
    if hasattr(target, "make"):
        return ("factory", target)
    address = getattr(target, "address", None)
    if isinstance(address, str):
        return ("address", address)
    if isinstance(target, (list, tuple)):
        copies = len(cast("Sequence[Any]", target))
        raise TypeError(
            "run()/bind() take one env, not several: serve the copies together and run on "
            f"their address: server = EnvServer([make_env() for _ in range({copies})], "
            '":0"); server.start(); model.run(server.address, ...)'
        )
    raise TypeError(
        "run()/bind() expect a live env exposing reset() and step(), an "
        "EnvFactory exposing make(), an object exposing a dialable address, or "
        f"an address string; got {type(target).__name__} (an object exposing "
        "only env_contract cannot be stepped)"
    )


@dataclass(frozen=True)
class _LocalEnvContract:
    metadata: Mapping[str, Any] | None
    observation_space: object
    action_space: object
    num_envs: int


def _native_contract(env: object) -> object | None:
    """Not read by ``getattr``: a gymnasium env warns when it forwards a wrapper's attribute."""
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
    from .._bootstrap.loaders import construct_authored_env

    return construct_authored_env(factory)


def local_edition(source: object) -> str:
    from .._editions import edition_declared_by, resolve_workflow_edition

    return resolve_workflow_edition(edition_declared_by(source))


def serve_local(env: object, address: str, workflow_edition: str) -> EnvServer:
    """The server announces nothing and leaves the env's ``close()`` to its caller."""
    from .._editions import declaring
    from .._server import EnvServer, VectorServerEnvLike, serving_for_a_run

    token = serving_for_a_run.set(True)
    try:
        with declaring(workflow_edition):
            server = EnvServer(
                cast("VectorServerEnvLike", env),
                address,
                framework=getattr(env, "_bridge", None),
                close_env_on_shutdown=False,
            )
    finally:
        serving_for_a_run.reset(token)
    server.start()
    return server


def adapter_env_bridge(client: Any) -> ValueBridge:
    """The framework the env hands its observations in, never the model's; NumPy for a local env."""
    bridge = getattr(client, "_bridge", None)
    if bridge is not None:
        return cast("ValueBridge", bridge)
    from ..numpy import _numpy_bridge  # pyright: ignore[reportPrivateUsage]

    return _numpy_bridge


def shutdown_env(target: object) -> None:
    # A sandbox's inherited shutdown() would stop the remote owner, not its container.
    from .._sandbox.session import SandboxLifecycle

    if isinstance(target, SandboxLifecycle):
        target.close()
        return
    for name in ("shutdown", "close"):
        fn = getattr(target, name, None)
        if callable(fn):
            fn()
            return
