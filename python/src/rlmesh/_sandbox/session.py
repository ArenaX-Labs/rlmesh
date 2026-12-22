"""Docker-backed sandbox container lifecycle, shared by the env sessions."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields
from os import PathLike, fspath
from typing import TYPE_CHECKING, TypedDict, cast

from .._client._endpoint import redact_address
from .._rlmesh import names_revision_mismatch as _names_revision_mismatch
from .._rlmesh import redact_secrets as _redact_secrets
from . import _docker, _sources
from ._sources import (
    docker_image_exists,
    docker_pull,
    resolve_source_kind,
    run_docker,
)

#: Seconds to wait for a container to start serving; the server joins only after the env ``make()`` or model ``load()`` returns, which can be slow.
SANDBOX_REMOTE_CONNECT_TIMEOUT_SECONDS = 30.0

#: Env var a container's session host reads its keys from.
HOST_IDENTITY_VAR = "RLMESH_HOST_IDENTITY"

_READY_ATTEMPT_SECONDS = 1.0
#: Held from picking free ports until ``docker run`` binds them.
_PORTS_LOCK = threading.Lock()


def normalize_gpus(gpus: str | int | None) -> str | None:
    """Normalize the ``gpus`` knob into a docker ``--gpus`` value, or None.

    Passes straight through to ``docker run --gpus``: ``"all"``, a count
    (``2`` / ``"2"``), or a device selector (``"device=0,1"``). Shared by the
    model and env prebuilt paths so the two never drift.
    """
    if gpus is None:
        return None
    value = str(gpus).strip()
    if not value:
        raise ValueError("gpus= must be non-empty, e.g. 'all', 1, or 'device=0,1'")
    return value


def normalize_user(user: str | int | None) -> str | None:
    """Normalize the ``user`` knob into a docker ``--user`` value, or None.

    Passes straight through to ``docker run --user``: an int uid (``1000``) or a
    ``"uid[:gid]"`` string (``"1000:1000"``). Shared by the model and env
    prebuilt paths so the two never drift.
    """
    if user is None:
        return None
    if isinstance(user, int):
        if user < 0:
            raise ValueError(f"user= must be a uid >= 0, got {user}")
        return str(user)
    value = user.strip()
    if not value:
        raise ValueError("user= must be non-empty, e.g. 1000 or '1000:1000'")
    return value


@dataclass(frozen=True)
class SandboxBuild:
    """Build-from-source infrastructure for a sandbox image.

    Configures the build from a ``gym://``/``hf://`` source (base image, extra
    packages, the rlmesh pin, ...). Ignored with a warning for a prebuilt image.
    Pair with :class:`SandboxRuntime` for ``docker run`` settings.
    """

    base_image: str | None = None
    rlmesh_package: str | PathLike[str] | None = None
    packages: Sequence[str] | None = None
    imports: Sequence[str] | None = None
    trust_remote_code: bool = False
    allow_unpinned_hf: bool = False
    build_memory: str | None = None


@dataclass(frozen=True)
class SandboxRuntime:
    """Container run-time settings for a sandbox -- ``docker run`` flags.

    Applies whenever the container is run. Host-resource knobs for sim
    envs/models:

    - ``gpus``: ``docker run --gpus`` (``"all"`` / a count / ``"device=0,1"``) --
      legacy GPU injection (CUDA compute only). NOTE: this does *not* inject the
      graphics/Vulkan driver; for SAPIEN/Vulkan use ``devices`` with a CDI ref.
    - ``devices``: ``docker run --device`` entries, e.g. ``["nvidia.com/gpu=all"]``
      (a CDI device ref -- the full graphics+compute driver) or a ``/dev`` node.
    - ``volumes``: ``docker run -v`` mounts, e.g.
      ``["/host/assets:/ctr/assets", "/host/ro:/ctr/ro:ro"]``.
    - ``user``: ``docker run --user`` passthrough -- an int uid or a
      ``"uid[:gid]"`` string. Set it to the owner of writable volume mounts
      (typically ``os.getuid()``); the container runs ``--cap-drop ALL``, so
      even root inside it obeys the mount's permission bits.

    Set these only for a prebuilt image source.
    """

    gpus: str | int | None = None
    devices: Sequence[str] | None = None
    volumes: Sequence[str] | None = None
    user: str | int | None = None


@dataclass(frozen=True, repr=False)
class SandboxInfo:
    """Information about a running RLMesh sandbox container."""

    requested_source: str
    resolved_source: str
    address: str
    container_id: str

    def __repr__(self) -> str:
        return (
            f"SandboxInfo(requested_source={self.requested_source!r}, "
            f"resolved_source={self.resolved_source!r}, "
            f"address={redact_address(self.address)!r}, "
            f"container_id={self.container_id!r})"
        )


class _SandboxStartInfo(TypedDict):
    requested_source: str
    resolved_source: str
    address: str
    container_id: str


_TRANSIENT_DIAL_ERRORS = (ConnectionError, TimeoutError, OSError)


def _base(address: str) -> tuple[str, int]:
    """The host and base port of a sandbox's ``host:port[#key]/name`` address."""
    host, _, port = address.split("/", 1)[0].split("#", 1)[0].rpartition(":")
    return host, int(port)


def _accepts(address: str) -> bool:
    """Whether something listens on the base port behind ``address``.

    Until then, joining would host the session here instead of reaching the
    container's.
    """
    return _docker.DOCKER.accepts(_base(address))


def _answers_v1(address: str) -> bool:
    """Whether the container behind ``address`` answers the v1 gRPC wire.

    An image built with rlmesh 0.1 serves gRPC (HTTP/2) where a 0.2 one hosts
    its session: it answers an HTTP/2 preface with a SETTINGS frame.
    """
    return _docker.DOCKER.answers_v1(_base(address))


def wait_serving(
    sandbox: SandboxInfo,
    timeout: float,
    ready: Callable[[float], None],
    *,
    role: str = "env",
) -> None:
    """Wait up to ``timeout`` seconds for the container to serve, or raise.

    ``ready(attempt_timeout)`` connects to what it serves, raising a dial error
    until it answers. An image built with rlmesh 0.1, or with a release on
    another wire or pair revision, is refused at once naming it. If the
    container exited, the error leads with its exit code and last log lines.
    """
    deadline = time.monotonic() + timeout
    short_id = sandbox.container_id[:12]
    source = sandbox.requested_source
    while True:
        attempt = min(_READY_ATTEMPT_SECONDS, max(deadline - time.monotonic(), 0.1))
        try:
            if not _accepts(sandbox.address):
                raise ConnectionError(
                    f"nothing listens at {redact_address(sandbox.address)} yet"
                )
            ready(attempt)
            return
        except Exception as exc:
            if _names_revision_mismatch(str(exc)):
                from .. import __version__

                raise ValueError(
                    f"{source!r} was built with an rlmesh release on another wire "
                    f"revision; rebuild it with this release, rlmesh {__version__}: "
                    f"{exc}"
                ) from exc
            transient = isinstance(exc, _TRANSIENT_DIAL_ERRORS)
            if transient and _answers_v1(sandbox.address):
                raise ValueError(
                    f"{source!r} was built with rlmesh 0.1; rebuild it with rlmesh "
                    "0.2: a 0.2 sandbox joins the session its container hosts, and "
                    "this image serves the v1 wire instead"
                ) from exc
            try:
                state = _container_state(sandbox.container_id)
            except Exception:
                if not transient:
                    raise exc from None
                raise
            if state is not None and not state.running:
                raise RuntimeError(
                    _exited_during_startup(role, source, sandbox.container_id, state)
                ) from None
            if not transient:
                raise
            if state is None:
                raise RuntimeError(
                    f"could not inspect sandbox container {short_id} for "
                    f"{source!r} (docker daemon busy?); last dial error: {exc}"
                ) from exc
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"sandbox container {short_id} for {source!r} did not become "
                    f"ready within {timeout:.0f}s; recent logs:\n"
                    f"{_container_logs(sandbox.container_id)}"
                ) from exc
            time.sleep(0.1)


def _exited_during_startup(
    role: str, source: str, container_id: str, state: ContainerState
) -> str:
    """The error of a container that exited before its session answered."""
    short_id = container_id[:12]
    exited = (
        f"the {role} container exited with code {state.exit_code} during startup"
        if state.exit_code is not None
        else f"the {role} container stopped during startup"
    )
    logs = _container_logs(container_id)
    shown = f"its last log lines:\n{logs}" if logs else "it logged nothing"
    return f"{exited} ({source!r}, container {short_id}); {shown}"


@dataclass(frozen=True)
class ContainerState:
    """A container's run state, as ``docker inspect`` reports it."""

    running: bool
    exit_code: int | None


def _container_state(container_id: str) -> ContainerState | None:
    """The container's run state, or ``None`` if unknowable.

    ``None`` means the inspect itself failed (daemon busy/erroring), which
    callers must surface as "could not inspect" rather than misreporting
    the container as exited.
    """
    proc = run_docker(
        [
            "docker",
            "inspect",
            "-f",
            "{{.State.Running}} {{.State.ExitCode}}",
            container_id,
        ]
    )
    if proc.returncode != 0:
        return None
    running, _, code = proc.stdout.strip().partition(" ")
    if running == "true":
        return ContainerState(running=True, exit_code=None)
    try:
        return ContainerState(running=False, exit_code=int(code))
    except ValueError:
        return ContainerState(running=False, exit_code=None)


def container_stopped(container_id: str) -> bool:
    """Whether the container is known to have stopped (not when unknowable)."""
    state = _container_state(container_id)
    return state is not None and not state.running


CONTAINER_LOG_TAIL = 40


def _container_logs(container_id: str, tail: int = CONTAINER_LOG_TAIL) -> str:
    """Recent container logs for error messages, degrading instead of raising.

    Only ever called while building a failure message, so a stalled daemon
    yields a placeholder rather than masking the original error. A secret
    the container printed (its address key, its host identity) reads ``…``.
    """
    try:
        proc = run_docker(["docker", "logs", "--tail", str(tail), container_id])
    except RuntimeError as exc:
        return f"<no logs: {exc}>"
    return _redact_secrets((proc.stdout + proc.stderr).strip())


def with_container_logs(exc: BaseException, container_id: str, role: str) -> None:
    """Add the last lines ``role``'s container logged to ``exc``, in place.

    For a failure the container caused (a model's predict raised), read
    before the container goes, since its logs go with it. The lines join
    the exception's message when it has one (so ``str(exc)`` shows them),
    else its notes.
    """
    logs = _container_logs(container_id)
    if not logs:
        return
    text = f"the {role} container's last log lines:\n{logs}"
    args = exc.args
    add_note: Callable[[str], None] | None = getattr(exc, "add_note", None)
    if len(args) == 1 and isinstance(args[0], str):
        exc.args = (f"{args[0]}\n{text}",)
    elif add_note is not None:
        add_note(text)


class SandboxLifecycle:
    """Container-lifecycle mixin for Docker-backed env sessions.

    Combined with a ``Remote*EnvBase``; closing detaches the client and stops the
    container. The subclass supplies :meth:`_detach` (its remote base's ``close``)
    and starts the container in ``__init__`` before attaching ``self``.
    """

    _source: str
    _closed: bool
    _connect_timeout: float
    sandbox: SandboxInfo
    _on_loan: bool = False

    if TYPE_CHECKING:

        def _initialize(
            self,
            address: str | None = None,
            *,
            connect_timeout_seconds: float | None,
            request_timeout_seconds: float | None = None,
            suites: Sequence[str] | None = None,
            post_quantum_integrity: bool | None = None,
        ) -> None: ...

    def _detach(self) -> None:
        """Detach the remote client; supplied by the ``Remote*EnvBase`` mixed in."""
        raise NotImplementedError

    @contextlib.contextmanager
    def _lent(self) -> Iterator[str]:
        """Lend the container to a run on its address, then attach again.

        This handle lets go of its lease (and episode) for the run and takes it
        back after, unless the run closed the sandbox. A second loan is refused
        before it lets go of anything.
        """
        if self._on_loan:
            raise RuntimeError(
                "the env is held by another driver (a binding, a run or a "
                "RemoteEnv): close that one first"
            )
        self._detach()
        self._on_loan = True
        try:
            yield self.sandbox.address
        finally:
            self._on_loan = False
            if not self._closed:
                self._attach(self._connect_timeout)

    def _attach(self, connect_timeout_seconds: float) -> None:
        """Attach the client to the started container once it serves.

        Stops the container on any failure so it is never leaked; ``_closed``
        is only set once that stop succeeds, so ``close()``/``__del__`` can
        retry a failed stop instead of leaking the container for the process
        lifetime (mirroring :meth:`_stop`).
        """
        sandbox = self.sandbox
        self._connect_timeout = connect_timeout_seconds
        try:
            wait_serving(
                sandbox,
                connect_timeout_seconds,
                lambda attempt: self._initialize(
                    sandbox.address, connect_timeout_seconds=attempt
                ),
            )
        except BaseException:
            try:
                _docker.DOCKER.stop(container_id=sandbox.container_id, kill=True)
            except BaseException:
                pass
            else:
                self._closed = True
            raise

    @property
    def source(self) -> str:
        """Original sandbox source string requested by the caller."""
        return self._source

    def close(self) -> None:
        """Detach the remote client and stop the owned sandbox container."""
        self._stop()

    def _stop(self) -> None:
        if self._closed:
            return
        sandbox = getattr(self, "sandbox", None)
        remote_error: BaseException | None = None
        try:
            self._detach()
        except BaseException as exc:
            remote_error = exc
        # Mark closed only after the stop succeeds, so a failed stop can be retried.
        if sandbox is not None:
            _docker.DOCKER.stop(container_id=sandbox.container_id)
        self._closed = True
        if remote_error is not None:
            raise remote_error

    def __del__(self) -> None:
        try:
            self._stop()
        except Exception:
            pass

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}("
            f"source={self._source!r}, "
            f"address={redact_address(self.sandbox.address)!r}, "
            f"container_id={self.sandbox.container_id!r})"
        )


def start_sandbox_container(
    source: str,
    *,
    build: SandboxBuild | None,
    runtime: SandboxRuntime | None,
    num_envs: int,
    vectorization_mode: str | None,
    binding: Mapping[str, object],
    render_size: tuple[int, int] | None = None,
) -> SandboxInfo:
    """Resolve the source, then build-from-source or run a prebuilt image.

    A ``gym://``/``hf://`` (or bare gym id) source is built from source; a
    ``docker://``/``image://`` or bare image-shaped source runs as a prebuilt
    image, with the binding injected as ``RLMESH_MAKE_KWARGS``.

    :class:`SandboxRuntime` applies to the prebuilt path only; the build path
    rejects a set runtime flag. ``render_size`` is the model's camera size, bound
    on a prebuilt image's camera dial.
    """
    build = build or SandboxBuild()
    run = runtime or SandboxRuntime()
    gpus = normalize_gpus(run.gpus)
    devices = string_sequence("devices", run.devices)
    volumes = string_sequence("volumes", run.volumes)
    user = normalize_user(run.user)
    kind, resolved = resolve_source_kind(source, prefer_build=_asks_for_build(build))
    if kind == "prebuilt":
        _warn_ignored_build_options(build)
        return start_prebuilt_container(
            resolved,
            requested_source=source,
            name="env",
            binding=binding,
            num_envs=num_envs,
            vectorization_mode=vectorization_mode,
            render_size=render_size,
            gpus=gpus,
            devices=devices,
            volumes=volumes,
            user=user,
        )
    if gpus is not None or devices or volumes or user is not None:
        raise ValueError(
            "SandboxRuntime (gpus/devices/volumes/user) is only supported for a "
            f"prebuilt sandbox image; building an env from source ({source!r}) has no "
            "docker-run step -- pass a prebuilt image (docker://img / bare img:tag) "
            "instead"
        )
    return _start_build(
        source,
        build=build,
        num_envs=num_envs,
        vectorization_mode=vectorization_mode,
        binding=binding,
    )


def model_render_size(model: object, timeout_seconds: float) -> tuple[int, int] | None:
    """The camera size ``model``'s ``Image(render=...)`` inputs assert, or ``None``.

    ``model`` is a :class:`~rlmesh.adapters.ModelSpec`, a model carrying one as
    its ``spec``, a served model (``Model("host:port/name")``) or a
    :class:`~rlmesh.SandboxModel` -- served first, so its own spec is read off
    its describe envelope. A model with no spec asserts nothing.
    """
    from .._rlmesh import adapters_render_size, model_describe
    from ..adapters import ModelSpec
    from ._model import SandboxModel

    spec_json: str | None = None
    address: str | None = None
    if isinstance(model, ModelSpec):
        spec_json = model.to_json()
    elif isinstance(model, SandboxModel):
        address = model.serve().address
    elif isinstance(served := getattr(model, "_served_address", None), str):
        address = served
    elif isinstance(spec := getattr(model, "spec", None), ModelSpec):
        spec_json = spec.to_json()
    if address is not None:
        envelope = model_describe(address, timeout_seconds)
        described = json.loads(envelope).get("model_spec") if envelope else None
        if isinstance(described, dict) and "input" in described:
            spec_json = json.dumps(described)
    return None if spec_json is None else adapters_render_size(spec_json)


def start_prebuilt_container(
    image: str,
    *,
    requested_source: str,
    name: str,
    binding: Mapping[str, object],
    num_envs: int | None = None,
    vectorization_mode: str | None = None,
    render_size: tuple[int, int] | None = None,
    gpus: str | None = None,
    devices: Sequence[str] | None = None,
    volumes: Sequence[str] | None = None,
    user: str | None = None,
) -> SandboxInfo:
    """Run a prebuilt rlmesh-serving image and return its connection info.

    The image runs as-is (its own ``CMD``), hosting a session on
    ``RLMESH_ADDRESS`` and serving in it as ``RLMESH_NAME`` (``name``); the
    binding and eval shape are injected as environment variables
    (``RLMESH_MAKE_KWARGS`` etc.), and the session's ports are published on
    consecutive loopback ports.

    ``num_envs`` / ``vectorization_mode`` are the vectorized-env eval shape; when
    ``None`` the matching env vars are not injected. A missing image is pulled
    here, announced on stderr.
    """
    docker = _docker.DOCKER
    if not docker.available():
        raise RuntimeError(
            "Docker CLI not found on PATH; install Docker to run a prebuilt "
            "sandbox image, or use gym://... to build from source"
        )
    reap_orphans()
    if not docker_image_exists(image):
        pulled, pull_stderr = docker_pull(image)
        if not pulled:
            detail = f":\n{pull_stderr}" if pull_stderr else ""
            raise RuntimeError(f"could not pull prebuilt image {image!r}{detail}")
    # The secret reaches docker through its environment, never argv.
    identity, key = docker.host_identity()
    with _PORTS_LOCK:
        host_port = docker.session_port()
        env_vars = {
            "RLMESH_ADDRESS": f"0.0.0.0:{host_port}",
            "RLMESH_NAME": name,
        }
        if binding:
            env_vars["RLMESH_MAKE_KWARGS"] = binding_json(binding)
        if num_envs and num_envs != 1:
            env_vars["RLMESH_NUM_ENVS"] = str(num_envs)
        if vectorization_mode:
            env_vars["RLMESH_VECTORIZATION_MODE"] = vectorization_mode
        if render_size is not None:
            env_vars["RLMESH_RENDER_SIZE"] = f"{render_size[0]}x{render_size[1]}"

        # Named before it exists, so that a start cut short can still remove it.
        container = f"rlmesh-sandbox-{name}-{uuid.uuid4().hex}"
        cmd = prebuilt_run_cmd(
            image,
            container=container,
            env_vars=env_vars,
            gpus=gpus,
            devices=devices,
            volumes=volumes,
            user=user,
            host_port=host_port,
            owner_pid=os.getpid(),
            owner_pid_ns=pid_namespace_id(),
            pass_env=[HOST_IDENTITY_VAR],
        )
        timeout = _sources.DOCKER_RUN_TIMEOUT_SECONDS
        with _discarded_on_ctrl_c(container):
            try:
                proc = docker.start(
                    cmd,
                    name=container,
                    timeout=timeout,
                    env={HOST_IDENTITY_VAR: identity},
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"waited {timeout:.0f}s for Docker to start a container of "
                    f"{image!r}, and it has not answered: its daemon is busy or stuck; "
                    "the container is removed if it still starts; see whether 'docker "
                    "ps' answers, then try again"
                ) from exc
            if proc.returncode != 0:
                raise RuntimeError(
                    f"failed to start prebuilt container ({proc.returncode}):\n"
                    f"{proc.stderr}"
                )
            return SandboxInfo(
                requested_source=requested_source,
                resolved_source=f"docker://{image}",
                address=f"127.0.0.1:{host_port}#{key}/{name}",
                container_id=proc.stdout.strip(),
            )


@contextlib.contextmanager
def _discarded_on_ctrl_c(container: str) -> Iterator[None]:
    """Removes ``container`` when a Ctrl-C comes once its start was confirmed, too late for that."""
    try:
        yield
    except KeyboardInterrupt:
        removal = _docker.DOCKER.discard(container)
        threading.Thread(target=removal.wait, daemon=True).start()
        raise


def prebuilt_run_cmd(
    image: str,
    *,
    container: str,
    env_vars: Mapping[str, str],
    gpus: str | None,
    host_port: int,
    owner_pid: int,
    owner_pid_ns: str | None,
    devices: Sequence[str] | None = None,
    volumes: Sequence[str] | None = None,
    user: str | None = None,
    pass_env: Sequence[str] = (),
) -> list[str]:
    """Build the ``docker run`` argv for a prebuilt sandbox container (pure).

    Container hardening lives here (``--cap-drop ALL``, ``--security-opt
    no-new-privileges``, owner labels for orphan reaping). The session's port
    publishes on loopback from ``host_port`` to the same number inside. The image
    is always last and env vars precede it. ``pass_env`` names variables passed
    from docker's own environment (``-e NAME``), so a secret stays out of argv.
    """
    cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        container,
        "-p",
        f"127.0.0.1:{host_port}:{host_port}",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--label",
        "rlmesh.sandbox=1",
        "--label",
        f"rlmesh.sandbox.owner-pid={owner_pid}",
    ]
    if owner_pid_ns is not None:
        cmd += ["--label", f"rlmesh.sandbox.owner-pid-ns={owner_pid_ns}"]
    if gpus is not None:
        cmd += ["--gpus", gpus]
    if user is not None:
        cmd += ["--user", user]
    for device in devices or []:
        cmd += ["--device", device]
    for volume in volumes or []:
        cmd += ["-v", volume]
    for key, value in env_vars.items():
        cmd += ["-e", f"{key}={value}"]
    for name in pass_env:
        cmd += ["-e", name]
    cmd.append(image)
    return cmd


def reap_orphans() -> None:
    """Best-effort sweep of containers orphaned by a prior hard kill.

    Delegates to the native ``sandbox_reap_orphans`` reaper; failures are
    swallowed -- reaping is hygiene, never a reason to fail a start.
    """
    try:
        _docker.DOCKER.reap_orphans()
    except Exception:
        pass


def pid_namespace_id() -> str | None:
    try:
        return os.readlink("/proc/self/ns/pid")
    except OSError:
        return None


def _asks_for_build(options: SandboxBuild) -> bool:
    """Whether ``options`` configure a from-source build.

    A reason to build a source that names both a gym id and a local image.
    """
    return (
        options.trust_remote_code
        or options.allow_unpinned_hf
        or any(
            getattr(options, name) is not None
            for name in (
                "base_image",
                "rlmesh_package",
                "packages",
                "imports",
                "build_memory",
            )
        )
    )


def _warn_ignored_build_options(options: SandboxBuild) -> None:
    """Reject or warn on build-only options set on a run-prebuilt (not built) source.

    ``trust_remote_code`` / ``allow_unpinned_hf`` are security grants, so setting
    either on a prebuilt source is a hard error; other build knobs only warn.
    """
    granted = [
        name
        for name in ("trust_remote_code", "allow_unpinned_hf")
        if getattr(options, name)
    ]
    if granted:
        raise ValueError(
            f"{', '.join(granted)} configure the from-source build and have no "
            "effect on a prebuilt image source (the image is already built); "
            "remove them, or build from a gym://.../hf://... source"
        )
    ignored = [
        name
        for name in (
            "base_image",
            "rlmesh_package",
            "packages",
            "imports",
            "build_memory",
        )
        if getattr(options, name) is not None
    ]
    if ignored:
        import warnings

        warnings.warn(
            "prebuilt image source ignores build options "
            f"{', '.join(ignored)} (the image is already built)",
            stacklevel=3,
        )


def _start_build(
    source: str,
    *,
    build: SandboxBuild,
    num_envs: int,
    vectorization_mode: str | None,
    binding: Mapping[str, object],
) -> SandboxInfo:
    rlmesh_package = (
        fspath(build.rlmesh_package) if build.rlmesh_package is not None else None
    )
    kwargs_json = binding_json(binding) if binding else None
    started = cast(
        _SandboxStartInfo,
        _docker.DOCKER.start_build(
            source,
            base_image=build.base_image,
            rlmesh_package=rlmesh_package,
            packages=string_sequence("packages", build.packages),
            imports=string_sequence("imports", build.imports),
            kwargs_json=kwargs_json,
            num_envs=num_envs,
            vectorization_mode=vectorization_mode,
            trust_remote_code=build.trust_remote_code,
            allow_unpinned_hf=build.allow_unpinned_hf,
            build_memory=build.build_memory,
        ),
    )
    return SandboxInfo(**started)


def binding_json(binding: Mapping[str, object]) -> str:
    """Serialize the construction-param binding to canonical JSON, or raise.

    The one encoder for ``RLMESH_MAKE_KWARGS`` (prebuilt) and the native build's
    ``kwargs_json``, so both emit identical, key-sorted JSON. A value JSON cannot
    represent is named by its param -- a raw ``TypeError`` from ``json.dumps``
    points at nothing the caller typed.
    """
    try:
        return json.dumps(dict(binding), sort_keys=True)
    except TypeError:
        for key, value in binding.items():
            try:
                _ = json.dumps(value)
            except TypeError as exc:
                raise TypeError(
                    f"construction param {key!r} is not JSON-serializable "
                    f"({type(value).__name__}); pass JSON-encodable values"
                ) from exc
        raise


def string_sequence(name: str, value: Sequence[str] | None) -> list[str]:
    """Normalize a package/import sequence, rejecting a bare ``str``.

    A bare ``str`` satisfies ``Sequence[str]`` but iterating it yields single
    characters, which would silently forward one-letter package or import names
    to the sandbox. Require an explicit list/tuple of names instead.
    """
    if value is None:
        return []
    if isinstance(value, str):
        raise TypeError(
            f"{name}= expects a sequence of strings, not a bare str; "
            f"pass [{value!r}] for a single entry"
        )
    return list(value)


def reject_single_env_vector_option(params: Mapping[str, object]) -> None:
    for name in ("num_envs", "vectorization_mode"):
        if name in params:
            raise TypeError(
                f"SandboxEnv is single-env only; use SandboxVectorEnv for {name}=..."
            )


def reject_sandbox_option_params(params: Mapping[str, object]) -> None:
    """Reject construction params that collide with a sandbox build/runtime field.

    These names configure how the container is built or run, not the env/model;
    falling into ``**params`` would silently drop the setting, so fail and point
    at ``build=``/``runtime=``.
    """
    reserved = {f.name for f in fields(SandboxBuild)} | {
        f.name for f in fields(SandboxRuntime)
    }
    collisions = sorted(reserved & set(params))
    if collisions:
        raise TypeError(
            f"{', '.join(collisions)} configure the sandbox container build/run, not "
            "the env/model construction params; pass them via build=SandboxBuild(...) "
            "or runtime=SandboxRuntime(...)"
        )


__all__ = [
    "SANDBOX_REMOTE_CONNECT_TIMEOUT_SECONDS",
    "SandboxBuild",
    "SandboxInfo",
    "SandboxLifecycle",
    "SandboxRuntime",
    "binding_json",
    "normalize_gpus",
    "normalize_user",
    "prebuilt_run_cmd",
    "reap_orphans",
    "reject_sandbox_option_params",
    "reject_single_env_vector_option",
    "start_prebuilt_container",
    "start_sandbox_container",
    "string_sequence",
    "wait_serving",
]
