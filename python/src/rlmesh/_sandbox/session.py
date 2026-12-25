"""The life of a sandbox's Docker container."""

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
from typing import TYPE_CHECKING, Any

from .._client._endpoint import redact_address
from .._rlmesh import names_revision_mismatch as _names_revision_mismatch
from .._rlmesh import redact_secrets as _redact_secrets
from ..launch import HOST_IDENTITY_VAR
from . import _docker, _sources
from ._sources import (
    docker_image_exists,
    docker_pull,
    resolve_source_kind,
    run_docker,
)

#: The container answers only after the env's ``make()`` or the model's ``load()``.
SANDBOX_REMOTE_CONNECT_TIMEOUT_SECONDS = 30.0


_READY_ATTEMPT_SECONDS = 1.0
#: Held from picking free ports until ``docker run`` binds them.
_ports_lock = threading.Lock()
OF_ANOTHER_PROCESS = (
    "this {} belongs to the process it was made in: make one in this process, or start it with "
    "spawn or forkserver"
)


def _renew_in_child() -> None:
    global _ports_lock
    _ports_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_renew_in_child)


def normalize_gpus(gpus: str | int | None) -> str | None:
    if gpus is None:
        return None
    value = str(gpus).strip()
    if not value:
        raise ValueError("gpus= must be non-empty, e.g. 'all', 1, or 'device=0,1'")
    return value


def normalize_user(user: str | int | None) -> str | None:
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
    """How to build a sandbox image from a ``gym://`` or ``hf://`` source; ignored for an image."""

    base_image: str | None = None
    rlmesh_package: str | PathLike[str] | None = None
    packages: Sequence[str] | None = None
    imports: Sequence[str] | None = None
    trust_remote_code: bool = False
    allow_unpinned_hf: bool = False
    build_memory: str | None = None


@dataclass(frozen=True)
class SandboxRuntime:
    """``docker run`` flags for a sandbox that runs an image.

    - ``gpus``: ``--gpus`` (``"all"``, a count, ``"device=0,1"``), for CUDA. It does not bring the
      graphics driver.
    - ``devices``: ``--device``. ``["nvidia.com/gpu=all"]`` brings the full driver, for SAPIEN or Vulkan.
    - ``volumes``: ``-v`` mounts, such as ``["/host/assets:/ctr/assets:ro"]``.
    - ``user``: ``--user``. Give the owner of a volume the container writes to: it runs without
      capabilities, so even root obeys the mount's permissions.
    """

    gpus: str | int | None = None
    devices: Sequence[str] | None = None
    volumes: Sequence[str] | None = None
    user: str | int | None = None


@dataclass(frozen=True, repr=False)
class SandboxInfo:
    """A running sandbox container."""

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


_TRANSIENT_DIAL_ERRORS = (ConnectionError, TimeoutError, OSError)


def _host_and_port(address: str) -> tuple[str, int]:
    host, _, port = address.split("/", 1)[0].split("#", 1)[0].rpartition(":")
    return host, int(port)


def _is_listening(address: str) -> bool:
    """Until something listens, joining would host the session here instead of in the container."""
    return _docker.DOCKER.is_listening(_host_and_port(address))


def _answers_v1(address: str) -> bool:
    """Whether the image was built with rlmesh 0.1, which serves gRPC."""
    return _docker.DOCKER.answers_v1(_host_and_port(address))


def wait_serving(
    sandbox: SandboxInfo,
    timeout: float,
    ready: Callable[[float], None],
    *,
    role: str = "env",
) -> None:
    deadline = time.monotonic() + timeout
    short_id = sandbox.container_id[:12]
    source = sandbox.requested_source
    while True:
        attempt = min(_READY_ATTEMPT_SECONDS, max(deadline - time.monotonic(), 0.1))
        try:
            if not _is_listening(sandbox.address):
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
                    _exited(role, source, sandbox.container_id, state, "startup")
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


def _exited(
    role: str, source: str, container_id: str, state: ContainerState, during: str
) -> str:
    short_id = container_id[:12]
    exited = (
        f"the {role} container exited with code {state.exit_code} during {during}"
        if state.exit_code is not None
        else f"the {role} container stopped during {during}"
    )
    logs = _container_logs(container_id)
    shown = f"its last log lines:\n{logs}" if logs else "it logged nothing"
    return f"{exited} ({source!r}, container {short_id}); {shown}"


@dataclass(frozen=True)
class ContainerState:
    running: bool
    exit_code: int | None


def _container_state(container_id: str) -> ContainerState | None:
    """``None`` when Docker did not answer, which says nothing about the container."""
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


def _container_logs(container_id: str) -> str:
    """For error messages: a placeholder instead of raising, and no secrets."""
    try:
        proc = run_docker(["docker", "logs", "--tail", "40", container_id])
    except RuntimeError as exc:
        return f"<no logs: {exc}>"
    return _redact_secrets((proc.stdout + proc.stderr).strip())


def with_container_logs(exc: BaseException, container_id: str, role: str) -> None:
    """Add the last lines ``role``'s container logged to ``exc``, in place."""
    if logs := _container_logs(container_id):
        _add_text(exc, f"the {role} container's last log lines:\n{logs}")


def _add_text(exc: BaseException, text: str) -> None:
    args = exc.args
    add_note: Callable[[str], None] | None = getattr(exc, "add_note", None)
    if len(args) == 1 and isinstance(args[0], str):
        exc.args = (f"{args[0]}\n{text}",)
    elif add_note is not None:
        add_note(text)


class _Dead:
    """Stands in for the client of a sandbox whose container died: any use of it says how."""

    def __init__(self, death: str) -> None:
        self._death = death

    def __getattr__(self, name: str) -> Any:
        raise RuntimeError(self._death)


class SandboxLifecycle:
    """Mixed into a remote env: closing it also stops the container."""

    _source: str
    _closed: bool
    _connect_timeout: float
    sandbox: SandboxInfo
    _on_loan: bool = False
    _death: str | None = None
    #: The one whose container it is: a forked child leaves it alone.
    _process: int | None = None
    _client: Any

    if TYPE_CHECKING:

        def _initialize(
            self,
            address: str | None = None,
            *,
            connect_timeout_seconds: float | None,
            request_timeout_seconds: float | None = None,
        ) -> None: ...

    def _detach(self) -> None:
        super().close()  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]

    @contextlib.contextmanager
    def _lend_to_run(self) -> Iterator[str]:
        """Let go of the env for a run and take it back after.

        A second loan is refused before anything is let go.
        """
        if self._process not in (None, os.getpid()):
            raise RuntimeError(OF_ANOTHER_PROCESS.format(type(self).__name__))
        if self._death is not None:
            raise RuntimeError(self._death)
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
            if (died := self._died()) is not None:
                self._discard()
                self._client = _Dead(died)
                raise RuntimeError(died)
            if not self._closed:
                self._attach(self._connect_timeout)

    def _died(self) -> str | None:
        """How the container ended, if it did so by itself. Its log goes with it once it is stopped."""
        if self._death is None and not self._closed:
            container_id = self.sandbox.container_id
            with contextlib.suppress(Exception):
                state = _container_state(container_id)
                if state is not None and not state.running:
                    self._death = _exited(
                        "env", self._source, container_id, state, "use"
                    )
        return self._death

    def _explain(self, exc: BaseException) -> None:
        """Add to ``exc``, the failure of a run on this env, that the container died."""
        died = self._died()
        if died is not None and died not in str(exc):
            _add_text(exc, died)

    def _discard(self) -> None:
        with contextlib.suppress(BaseException):
            _docker.DOCKER.stop(container_id=self.sandbox.container_id, kill=True)
            self._closed = True

    def _attach(self, connect_timeout_seconds: float) -> None:
        """Stops the container on a failure; ``_closed`` only once that worked, so a later close tries again."""
        sandbox = self.sandbox
        self._process = os.getpid()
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
            self._discard()
            raise

    @property
    def source(self) -> str:
        """The source it was made from."""
        return self._source

    def close(self) -> None:
        """Let go of the env and stop the container."""
        self._stop()

    def _stop(self) -> None:
        if self._closed or self._process not in (None, os.getpid()):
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
    """The camera size a model's spec asks for; a sandboxed model is served first, to read it."""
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
    with _ports_lock:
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
    """For a Ctrl-C after the start was confirmed, when the start no longer cleans up."""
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
    """``pass_env`` names variables taken from docker's own environment, so a secret stays out of argv."""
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
    """The two that grant trust are refused, not ignored."""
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
    started = _docker.DOCKER.start_build(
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
    )
    return SandboxInfo(**started)


def binding_json(binding: Mapping[str, object]) -> str:
    """Names the parameter JSON cannot hold, which ``json.dumps`` does not."""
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
    """Refuses a bare ``str``, which would pass as a list of letters."""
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
