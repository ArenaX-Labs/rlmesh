from __future__ import annotations

import contextvars
import json
import os
import threading
import weakref
from collections.abc import Sequence
from types import FrameType, TracebackType
from typing import TYPE_CHECKING, Any, cast

from ._client import normalize_bind_address
from ._client._endpoint import redact_address
from ._editions import declared_edition, resolve_workflow_edition
from ._exit import env_servers, raise_after_hook
from ._load_native import load_native
from ._value_conversion import resolve_bridge
from .specs import EnvContract
from .types import EnvLike, VectorEnvLike

if TYPE_CHECKING:
    from rlmesh._rlmesh import PyEnvServer, ServeOptions

    from ._value_conversion import ValueBridge
    from .adapters import EnvTags

VectorServerEnvLike = VectorEnvLike[Any, Any, Any]


def _bridge_wraps(bridge: ValueBridge | None) -> bool:
    return bridge is not None and bridge.name not in ("numpy", "rlmesh")


def _is_vector_env(env: object) -> bool:
    return (
        hasattr(env, "num_envs")
        or hasattr(env, "single_observation_space")
        or hasattr(env, "single_action_space")
    )


#: Must outlast the serve loop's 5 s drain and close.
_FINALIZE_JOIN_SECONDS = 15.0


def _stop_server(server: PyEnvServer, process: int, *, at_exit: bool = False) -> None:
    if os.getpid() != process:  # A forked child's copy: the parent serves on.
        return
    try:
        server.shutdown()
        server.wait(_FINALIZE_JOIN_SECONDS)
    except Exception:
        raise
    except BaseException as raised:
        if at_exit or threading.current_thread() is not threading.main_thread():
            raise
        raise_after_hook(raised)


#: Set while a run serves a local env itself; that server announces nothing.
serving_for_a_run: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "rlmesh_env_server_loopback", default=False
)

EXPECTED_ENV_BRANCH_VAR = "RLMESH_EXPECTED_ENV_BRANCH"


def _check_spaces(env: object, *, vector: bool) -> None:
    from ._models._connect import refuse_class

    refuse_class(env)
    if hasattr(env, "make") and not hasattr(env, "reset"):
        kind = env if isinstance(env, type) else type(env)
        raise TypeError(
            f"{kind.__name__} is an env factory: serve the env that it makes, "
            f"EnvServer({kind.__name__}().make(), address)"
        )
    names = (
        ("single_observation_space", "single_action_space")
        if vector
        else ("observation_space", "action_space")
    )
    for name in names:
        if not hasattr(env, name):
            raise TypeError(f"env must have '{name}'")


def _check_expected_branch(env: object) -> None:
    """Refuse to serve a contract branch the caller did not ask for."""
    expected = os.environ.get(EXPECTED_ENV_BRANCH_VAR)
    if not expected:
        return
    from collections.abc import Mapping

    from .adapters.constants import ENV_BRANCH_METADATA_KEY

    metadata = getattr(env, "metadata", None)
    stamped = (
        cast("Mapping[str, Any]", metadata).get(ENV_BRANCH_METADATA_KEY)
        if isinstance(metadata, Mapping)
        else None
    )
    if stamped != json.loads(expected):
        raise ValueError(
            f"{EXPECTED_ENV_BRANCH_VAR} expects the env to serve contract branch "
            f"{expected}, but it published {json.dumps(stamped)}; the image and "
            "the pairing that launched it declare different contracts"
        )


class EnvServer:
    """Serves an environment, from :meth:`start` (in the background) or :meth:`serve` (blocking) on.

    ``with EnvServer(...) as server:`` only shuts it down at the end: call ``server.start()`` inside.

    One driver holds the env at a time. When its process ends, the env is free at once. When its
    machine or link vanishes without closing, the env is free after 10 to 12 s: until then another
    driver tries again for 1 s and then raises ``ConnectionError``. A driver and its env survive a
    gap in their link of about 5 s, or of under 2 s while an answer of several MB is on its way.

    Args:
        env: An environment, a vectorized one, or a list of environments, which become lanes that
            step independently.
        address: Where to serve: ``"host:port/name"``, ``":0/name"`` for a free port, or
            ``"session/name"``. ``"host:port"`` is short for ``"host:port/env"``.
        options: Optional serve options.
        tags: The env's :class:`rlmesh.adapters.EnvTags`, checked against its spaces.
        framework: What the env's ``step`` takes: ``"numpy"`` (the default), ``"torch"`` or
            ``"jax"``. Observations need no declaration. ``render()`` must return NumPy or CPU
            frames.
        device: Where incoming actions go, such as ``"cuda:0"`` (torch and jax only).
        close_env_on_shutdown: ``False`` leaves the env's ``close()`` to you.

    With ``RLMESH_READY_FILE`` set, that file exists while the env can answer.

    Examples:
        >>> from rlmesh import EnvServer, spaces
        >>>
        >>> class TinyEnv:
        ...     observation_space = spaces.Discrete(4)
        ...     action_space = spaces.Discrete(2)
        ...
        ...     def reset(self, *, seed=None, options=None):
        ...         return 0, {}
        ...
        ...     def step(self, action):
        ...         return 0, 0.0, False, False, {}
        ...
        ...     def close(self):
        ...         return None
        >>> server = EnvServer(TinyEnv(), "localhost:5555/tiny")  # doctest: +SKIP
        >>> server.serve()  # doctest: +SKIP
    """

    def __init__(
        self,
        env: EnvLike[Any, Any] | VectorServerEnvLike | Sequence[EnvLike[Any, Any]],
        address: str | None = None,
        *,
        options: ServeOptions | None = None,
        tags: EnvTags | None = None,
        framework: str | ValueBridge | None = None,
        device: object | None = None,
        close_env_on_shutdown: bool = True,
    ) -> None:
        lanes: list[Any] | None = (
            list(cast("Sequence[Any]", env)) if isinstance(env, (list, tuple)) else None
        )
        editions = {
            resolve_workflow_edition(declared_edition(one)) for one in lanes or [env]
        }
        if len(editions) > 1:
            raise ValueError(f"the lanes run at different editions: {sorted(editions)}")
        if lanes is not None:
            if not lanes:
                raise ValueError("EnvServer needs at least one environment")
            if any(_is_vector_env(lane) for lane in lanes):
                raise TypeError(
                    "lanes must be scalar environments; serve a vectorized env "
                    "on its own instead of inside a list"
                )
            for lane in lanes:
                _check_spaces(lane, vector=False)
            is_vector = False
        else:
            is_vector = _is_vector_env(env)
            _check_spaces(env, vector=is_vector)
            if is_vector and getattr(env, "num_envs", None) == 1:
                from ._single_lane import SingleLaneEnv

                env, is_vector = SingleLaneEnv(env), False

        bridge = resolve_bridge(framework) if framework is not None else None
        native_values = _bridge_wraps(bridge)
        if device is not None and not (
            native_values and bridge is not None and bridge.supports_device()
        ):
            raise ValueError(
                "device=... requires a framework with a device (framework='torch' "
                "or 'jax'); numpy envs and the default backend have no device."
            )

        def prepare(one: Any) -> Any:
            if tags is not None:
                from .adapters import tag

                one = tag(one, tags)
            else:
                # A factory adds its tags unchecked: check them now, at startup.
                from collections.abc import Mapping

                metadata = getattr(one, "metadata", None)
                if isinstance(metadata, Mapping):
                    from .adapters import EnvTags
                    from .adapters.tag import check_tags

                    published = EnvTags.from_metadata(
                        cast("Mapping[str, Any]", metadata)
                    )
                    if published is not None:
                        check_tags(one, published)
            _check_expected_branch(one)
            if native_values:
                from ._server_bridge import BridgedEnv

                assert bridge is not None
                one = BridgedEnv(one, bridge, device)
            return one

        if lanes is not None:
            env = cast("Any", [prepare(lane) for lane in lanes])
        else:
            env = prepare(env)

        normalized_address = normalize_bind_address(address)
        self._server: PyEnvServer = load_native("PyEnvServer")(
            env=env,
            address=normalized_address,
            vector=is_vector,
            options=options,
            native_values=native_values,
            close_env_on_shutdown=close_env_on_shutdown,
            announce=not serving_for_a_run.get(),
            workflow_edition=editions.pop(),
        )
        self._finalizer = weakref.finalize(
            self, _stop_server, self._server, os.getpid()
        )
        # `_exit` stops it when the program ends, after the bindings that may use it.
        self._finalizer.atexit = False
        env_servers.add(self)

    @property
    def address(self) -> str:
        """The address it is served at, port and key included."""
        return self._server.address()

    @property
    def env_contract(self) -> EnvContract:
        """What the env declares to its drivers."""
        return self._server.env_contract

    def serve(self) -> None:
        """Serve the environment on this thread (blocking).

        Every env call runs here, for a simulator that works only on the thread that made it. On the main
        thread, Ctrl-C lets the env call finish, closes the env and then raises
        :class:`KeyboardInterrupt`; a second one interrupts the call.
        """
        if threading.current_thread() is not threading.main_thread():
            self._server.serve()
            return
        from ._control import _signals  # pyright: ignore[reportPrivateUsage]

        interrupts = 0

        def on_sigint(signum: int, frame: FrameType | None) -> None:
            nonlocal interrupts
            if _signals.comes_first(on_sigint, signum, frame):
                return
            interrupts += 1
            if interrupts > 1:
                raise KeyboardInterrupt
            self._server.shutdown()

        previous = _signals.goes_over(on_sigint)
        try:
            self._server.serve()
        finally:
            _signals.goes_off(on_sigint, previous)
        if interrupts:
            raise KeyboardInterrupt

    def start(self) -> None:
        """Serve the environment on a background thread."""
        self._server.start()

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for a background server to stop; ``False`` when ``timeout`` seconds passed first."""
        return self._server.wait(timeout)

    def shutdown(self) -> None:
        """Stop the server if it is running.

        The env finishes the reset or step it is in and gets no other, also when that step made this
        call.
        """
        self._finalizer.detach()
        self._server.shutdown()

    def __repr__(self) -> str:
        return f"EnvServer(address={redact_address(self.address)!r})"

    def __enter__(self) -> EnvServer:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        _ = exc_type, exc_val, exc_tb
        self.shutdown()


__all__ = ["EnvLike", "EnvServer", "VectorServerEnvLike"]
