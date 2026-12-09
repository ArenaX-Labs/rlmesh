"""Serve each lane of an environment in a child process of its own."""

from __future__ import annotations

import ast
import builtins
import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, TypeVar, cast

from ._entrypoint import resolve_entrypoint
from ._server import _FINALIZE_JOIN_SECONDS  # pyright: ignore[reportPrivateUsage]

if TYPE_CHECKING:
    from ._server import EnvServer

T = TypeVar("T")

#: Each workflow edition's lane mode when none is set; every edition this build knows has one.
LANE_DEFAULT = {"2026.12": "process"}
LANE_MODE_VAR = "RLMESH_LANE_MODE"
LANE_MODES = ("thread", "process")
_SHARED_INTERPRETER = (
    "the lanes share one interpreter, so they run in parallel only while the "
    "environment releases the interpreter lock"
)
# The child serves alone on loopback under its own keys, announces to its own ready file, and makes one env.
_NOT_INHERITED = (
    "RLMESH_ADDRESS",
    "RLMESH_NAME",
    "RLMESH_HOST_IDENTITY",
    "RLMESH_READY_FILE",
    "RLMESH_NUM_ENVS",
    LANE_MODE_VAR,
    "RLMESH_VECTORIZATION_MODE",
    "RLMESH_RENDER_SIZE",
    "RLMESH_LOCKSTEP_RECORD",
    "RLMESH_FRAMEWORK",
    "RLMESH_DEVICE",
    "RLMESH_MAKE_KWARGS",
)


class LaneModeError(ValueError):
    """Lane processes were asked for where they cannot run."""


class LaneExitedError(RuntimeError):
    """A lane's environment process exited while it served."""


def _say(line: str) -> None:
    print(f"RLMesh lanes: {line}", file=sys.stderr, flush=True)


def _resolves_to(target: str, source: object) -> bool:
    try:
        return resolve_entrypoint(target) is source
    except Exception:
        return False


def _entrypoint(source: object, given: str | None) -> str | None:
    if given is not None and _resolves_to(given, source):
        return given
    module = getattr(source, "__module__", None)
    qualname = getattr(source, "__qualname__", None)
    if not isinstance(module, str) or not isinstance(qualname, str):
        return None
    if module == "__main__" or "<" in qualname:
        return None
    target = f"{module}:{qualname}"
    return target if _resolves_to(target, source) else None


def _survives_json(make_kwargs: Mapping[str, object]) -> bool:
    try:
        return json.loads(json.dumps(dict(make_kwargs))) == dict(make_kwargs)
    except (TypeError, ValueError):
        return False


def choose_lane_mode(
    source: object,
    *,
    num_envs: int,
    lane_mode: str | None,
    edition: str,
    vectorization_mode: str | None,
    make_kwargs: Mapping[str, object],
    entrypoint: str | None = None,
) -> str | None:
    """The target to start one process per lane from, or ``None`` for threads.

    ``entrypoint`` is the ``module:attr`` text the source was resolved from,
    when there is one. Prints which mode it chose and why; raises
    :class:`LaneModeError` when ``lane_mode="process"`` cannot be met.
    """
    lanes = f"{num_envs} lanes"
    if lane_mode == "thread":
        _say(f"{lanes} on threads: the lane mode is thread")
        return None
    if lane_mode is None and vectorization_mode is not None:
        _say(
            f"{lanes} as one vector environment: vectorization mode "
            f"{vectorization_mode!r} is set"
        )
        return None
    target = _entrypoint(source, entrypoint)
    if sys.platform == "win32":
        blocker = "lane processes are not supported on Windows"
    elif vectorization_mode is not None:
        blocker = (
            f"vectorization mode {vectorization_mode!r} steps them as one vector env"
        )
    elif target is None:
        blocker = (
            f"a child process cannot import {source!r} by module:qualname (it is "
            "an instance, a lambda, or defined in __main__ or inside a function)"
        )
    elif not _survives_json(make_kwargs):
        blocker = "its make arguments do not survive JSON, which a child process needs"
    else:
        blocker = None
    if lane_mode == "process":
        if blocker is not None:
            raise LaneModeError(f"lane mode process: {blocker}")
        return target
    if blocker is None and LANE_DEFAULT[edition] == "thread":
        blocker = (
            f"workflow edition {edition} serves lanes on threads unless "
            f"{LANE_MODE_VAR}=process"
        )
    if blocker is not None:
        _say(f"{lanes} on threads: {blocker}; {_SHARED_INTERPRETER}")
        return None
    return target


class _Child:
    def __init__(self, index: int, proc: subprocess.Popen[bytes], ready: str) -> None:
        self.index = index
        self.proc = proc
        self.ready = ready
        self.closing = False
        self.idle = threading.Event()
        self.idle.set()
        self.ended = threading.Event()
        self.status: int | None = None

    def exited(self, status: int) -> LaneExitedError:
        how = (
            f"was killed by signal {-status}"
            if status < 0
            else f"exited with status {status}"
        )
        return LaneExitedError(f"lane {self.index}: its environment process {how}")


class _Lane:
    """One served lane, answered by an environment in a child process."""

    def __init__(self, child: _Child, client: Any) -> None:
        from .spaces import space_from_spec

        self._child = child
        self._client = client
        contract = client.handshake()
        self.observation_space = space_from_spec(contract.observation_space)
        self.action_space = space_from_spec(contract.action_space)
        self.metadata = dict(contract.metadata or {})
        self.render_mode = contract.render_mode or None
        self.spec = SimpleNamespace(id=contract.id)

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> Any:
        seeds = None if seed is None else [seed]
        return self._call(
            "reset", lambda: self._client.reset(seeds=seeds, options=options)
        )

    def step(self, action: object) -> Any:
        return self._call("step", lambda: self._client.step(action))

    def render(self) -> Any:
        from .numpy import _numpy_bridge  # pyright: ignore[reportPrivateUsage]

        frame = self._call("render", lambda: self._client.render(env_index=0))
        return _numpy_bridge.decode(frame)

    def close(self) -> None:
        self._child.closing = True
        with contextlib.suppress(Exception):
            self._client.close()
        if self._child.proc.poll() is None:
            self._child.proc.send_signal(signal.SIGTERM)

    def _call(self, phase: str, call: Callable[[], T]) -> T:
        from ._rlmesh import EnvironmentException

        self._child.idle.clear()
        try:
            return call()
        except EnvironmentException as exc:
            # The child answered, so it is alive: its env raised.
            raise _as_raised(exc, phase) from None
        except Exception:
            # The watcher reaps the child and records its status; the lane never waits on the process itself.
            if self._child.ended.wait(1.0) and self._child.status is not None:
                raise self._child.exited(self._child.status) from None
            raise
        finally:
            self._child.idle.set()


def _as_raised(exc: Exception, phase: str) -> Exception:
    """The exception the child's env raised, as far as the wire carried it."""
    from ._rlmesh import EnvironmentException, RecoverableEnvironmentException

    message = str(exc).removeprefix(f"{phase} failed: ")
    if getattr(exc, "is_recoverable", False):
        return RecoverableEnvironmentException(message)
    builtin = getattr(builtins, type(exc).__name__, None)
    if isinstance(builtin, type) and issubclass(builtin, Exception):
        argument: object = message
        if builtin is KeyError:
            # The wire carries str(KeyError(k)), which is repr(k).
            with contextlib.suppress(ValueError, SyntaxError):
                argument = ast.literal_eval(message)
        try:
            return builtin(argument)
        except Exception:
            pass
    return EnvironmentException(message)


class ProcessLanes:
    """The child processes behind one endpoint's lanes, one environment each."""

    def __init__(self) -> None:
        self.children: list[_Child] = []
        self.lanes: list[_Lane] = []
        self.failure: LaneExitedError | None = None
        self._server: EnvServer | None = None
        self._stopping = False
        self._dir = tempfile.mkdtemp(prefix="rlmesh-lanes-")
        self._watch_fd: int | None = None

    def start(
        self,
        target: str,
        num_envs: int,
        make_kwargs: Mapping[str, object],
        *,
        framework: str | None,
        device: object | None,
    ) -> list[_Lane]:
        """Start one child per lane at once and connect to each once it is ready."""
        from .launch import launch_identity, launched_address

        base = {k: v for k, v in os.environ.items() if k not in _NOT_INHERITED}
        base |= {
            "RLMESH_ADDRESS": "127.0.0.1:0",
            "RLMESH_MAKE_KWARGS": json.dumps(dict(make_kwargs)),
        }
        if framework is not None:
            base["RLMESH_FRAMEWORK"] = framework
        if device is not None:
            base["RLMESH_DEVICE"] = str(device)
        read_fd, self._watch_fd = os.pipe()
        identities: list[str] = []
        try:
            command = [
                sys.executable,
                "-m",
                "rlmesh._process_lanes",
                str(read_fd),
                target,
                json.dumps(sys.path),
            ]
            for index in range(num_envs):
                identity, _ = launch_identity()
                identities.append(identity)
                ready = os.path.join(self._dir, f"lane-{index}.json")
                env = base | {
                    "RLMESH_HOST_IDENTITY": identity,
                    "RLMESH_READY_FILE": ready,
                }
                proc = subprocess.Popen(
                    command, env=env, pass_fds=(read_fd,), start_new_session=True
                )
                self.children.append(_Child(index, proc, ready))
        except BaseException:
            os.close(read_fd)
            self.stop()
            raise
        os.close(read_fd)
        try:
            ports = self._wait_ready()
            from ._load_native import load_native

            client_cls = load_native("PyEnvClient")
            for child, identity, port in zip(
                self.children, identities, ports, strict=True
            ):
                address = launched_address(identity, f"127.0.0.1:{port}", "env")
                self.lanes.append(_Lane(child, client_cls(address, runtime_info=False)))
        except BaseException:
            self.stop()
            raise
        _say(f"{num_envs} lanes in {num_envs} processes, one per lane")
        return self.lanes

    def _wait_ready(self) -> list[int]:
        ports: dict[int, int] = {}
        while len(ports) < len(self.children):
            for child in self.children:
                if child.index in ports:
                    continue
                with contextlib.suppress(OSError, ValueError):
                    with open(child.ready, encoding="utf-8") as ready:
                        ports[child.index] = int(json.load(ready)["port"])
                        continue
                status = child.proc.poll()
                if status is not None:
                    raise LaneExitedError(
                        f"{child.exited(status)} before it was ready; its output is above"
                    )
            time.sleep(0.05)
        return [ports[child.index] for child in self.children]

    def watch(self, server: EnvServer) -> None:
        """Stop ``server`` when a child exits that was not asked to."""
        self._server = server
        for child in self.children:
            threading.Thread(
                target=self._watch_child,
                args=(child,),
                name=f"rlmesh-lane-{child.index}-watch",
                daemon=True,
            ).start()

    def _watch_child(self, child: _Child) -> None:
        status = child.proc.wait()
        child.status = status
        child.ended.set()
        if self._stopping or child.closing:
            return
        if self.failure is None:
            self.failure = child.exited(status)
        # A call in flight on this lane answers with the lane's exit before the endpoint stops.
        child.idle.wait(_FINALIZE_JOIN_SECONDS)
        if self._server is not None:
            self._server.shutdown()

    def stop(self) -> None:
        """Ask every child to stop, wait for them, then kill the ones still running."""
        self._stopping = True
        for child in self.children:
            child.closing = True
            if child.proc.poll() is None:
                child.proc.send_signal(signal.SIGTERM)
        deadline = time.monotonic() + _FINALIZE_JOIN_SECONDS
        for child in self.children:
            try:
                child.proc.wait(max(deadline - time.monotonic(), 0.0))
            except subprocess.TimeoutExpired:
                child.proc.kill()
                child.proc.wait()
        if self._watch_fd is not None:
            os.close(self._watch_fd)
            self._watch_fd = None
        shutil.rmtree(self._dir, ignore_errors=True)


_orphaned = threading.Event()


def _remove_ready_dir() -> None:
    """Remove this child's ready file and, once it is the last, the parent's directory."""
    ready = os.environ.get("RLMESH_READY_FILE")
    if ready:
        with contextlib.suppress(OSError):
            os.remove(ready)
        with contextlib.suppress(OSError):
            os.rmdir(os.path.dirname(ready))


def _exit_with_parent(fd: int) -> None:
    # The parent holds the only write end: end of file means it is gone, however it ended.
    with contextlib.suppress(OSError):
        while os.read(fd, 1):
            pass
    _orphaned.set()
    os.kill(os.getpid(), signal.SIGTERM)
    time.sleep(_FINALIZE_JOIN_SECONDS)
    _remove_ready_dir()
    os._exit(1)


def _die_with_parent_on_linux() -> None:
    # Backstop for an env call that never returns, which would keep the pipe watcher from running.
    if not sys.platform.startswith("linux"):
        return
    import ctypes

    pr_set_pdeathsig = 1
    with contextlib.suppress(OSError, AttributeError):
        ctypes.CDLL(None, use_errno=True).prctl(pr_set_pdeathsig, signal.SIGKILL)


def _child_main(argv: list[str]) -> int:
    fd, target, path = int(argv[0]), argv[1], cast("list[str]", json.loads(argv[2]))
    sys.path[:] = path
    _die_with_parent_on_linux()
    threading.Thread(
        target=_exit_with_parent, args=(fd,), name="rlmesh-lane-parent", daemon=True
    ).start()
    from . import serve

    # The parent announces the endpoint; a child's own serving line would read as the endpoint's.
    serve._print_serving_line = lambda _ready: None  # pyright: ignore[reportPrivateUsage]
    try:
        return serve.main(["--env", target])
    finally:
        if _orphaned.is_set():
            _remove_ready_dir()


if __name__ == "__main__":
    raise SystemExit(_child_main(sys.argv[1:]))
