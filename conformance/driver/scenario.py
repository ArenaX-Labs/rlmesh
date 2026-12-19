"""The scenario registry and the trial a scenario runs in."""

from __future__ import annotations

import signal
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from typing import Any, TypeVar

import numpy as np

from . import program as transport
from . import reference as ref
from .program import BindingError, Blocking, Failure, Launch, Session, Unsupported

T = TypeVar("T")

M63 = (1 << 63) - 1


@dataclass(frozen=True)
class Scenario:
    """One scenario: a detail of doing a capability right."""

    capability: str
    name: str
    kind: str
    scope: str
    run: Callable[[Trial], None]
    process: str = "session"

    @property
    def id(self) -> str:
        return f"{self.capability}/{self.name}"


SCENARIOS: dict[str, Scenario] = {}


def scenario(
    capability: str,
    name: str,
    *,
    kind: str = "usable",
    scope: str = "env_host",
    process: str = "session",
) -> Callable[[Callable[[Trial], None]], Callable[[Trial], None]]:
    """Register a scenario of a capability."""

    def register(run: Callable[[Trial], None]) -> Callable[[Trial], None]:
        entry = Scenario(capability, name, kind, scope, run, process)
        if entry.id in SCENARIOS:
            raise ValueError(f"scenario {entry.id} is registered twice")
        SCENARIOS[entry.id] = entry
        return run

    return register


@dataclass
class Served:
    """A server the program started, and its address."""

    server: int
    address: str


@dataclass
class Trial:
    """One run of one scenario, for one binding and one seed."""

    binding: str
    scenario: Scenario
    seed: int
    session: Session
    launch: Launch | None
    trace: Callable[[str], None]
    outcome: list[tuple[str, str, Any]] = field(default_factory=list)
    touched: set[str] = field(default_factory=set)
    current: str = "start"
    _cleanup: list[Callable[[], object]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def step(self, name: str) -> None:
        """Name the step that follows, for failure reports and expected failures."""
        self.current = name
        self.trace(f"step {name}")

    def number(self) -> int:
        """Return a driver choice from this trial's seed."""
        return int(self.rng.integers(0, M63))

    def call(self, op: str, **args: Any) -> dict[str, Any]:
        """Send an operation; an `unsupported` reply or a binding error fails the step."""
        try:
            return self.session.call(op, self.current, **args)
        except Unsupported as reason:
            raise Failure("unsupported", self.current, f"{op}: {reason}") from None
        except BindingError as error:
            raise Failure(
                "error", self.current, f"{op} raised {error.cls}: {error.text}"
            ) from None

    def call_error(self, op: str, **args: Any) -> BindingError:
        """Send an operation that must raise in the binding, and return the error."""
        try:
            self.session.call(op, self.current, **args)
        except Unsupported as reason:
            raise Failure("unsupported", self.current, f"{op}: {reason}") from None
        except BindingError as error:
            return error
        raise Failure("check", self.current, f"{op} succeeded; it must raise")

    def serve(self, script: Mapping[str, Any], **args: Any) -> Served:
        """Serve a scripted env in the background and shut it down at the end."""
        reply = self.call(
            "env.serve", script=script, address=args.pop("address", ":0/env"), **args
        )
        served = Served(
            self.field(reply, "server", kind=int),
            self.field(reply, "address", kind=str),
        )
        self.later(
            lambda: self.session.call(
                "server.shutdown", "cleanup", server=served.server
            )
        )
        return served

    def report(self, served: Served) -> dict[str, Any]:
        """Return what the served env's callbacks saw."""
        return self.call("env.report", server=served.server)

    def lane(self, served: Served, lane: int = 0) -> dict[str, Any]:
        """Return one lane of the served env's report."""
        return self.field(self.report(served), "lanes", lane, kind=dict)

    def field(self, reply: Any, *path: str | int, kind: type[T] = object) -> T:
        """Read a field of a program's reply; a missing field or one of the wrong type is `malformed`."""
        value: Any = reply
        for i, key in enumerate(path):
            if isinstance(key, str) and isinstance(value, dict) and key in value:
                value = value[key]
            elif (
                isinstance(key, int)
                and isinstance(value, list)
                and 0 <= key < len(value)
            ):
                value = value[key]
            else:
                raise Failure(
                    "malformed",
                    self.current,
                    f"the reply has no {_where(path[: i + 1])}: {_show(reply)}",
                )
        if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
            raise Failure(
                "malformed",
                self.current,
                f"the reply's {_where(path)} is {_show(value)}, not {kind.__name__}",
            )
        return value

    def value(self, reply: Any, *path: str | int, kind: type[T] = object) -> T:
        """Read a tagged-JSON field of a program's reply and decode it; a bad one is `malformed`."""
        raw = self.field(reply, *path)
        try:
            decoded = ref.decode(raw)
        except Exception as error:
            raise Failure(
                "malformed",
                self.current,
                f"the reply's {_where(path)} is not tagged JSON: {error}",
            ) from None
        if not isinstance(decoded, kind):
            raise Failure(
                "malformed",
                self.current,
                f"the reply's {_where(path)} is {_show(decoded)}, not {kind.__name__}",
            )
        return decoded

    def blocking(self, args: Mapping[str, Any]) -> Blocking:
        """Start a blocking serve in its own process."""
        if self.launch is None:
            raise Failure(
                "unsupported", self.current, "this binding has no program process"
            )
        process = Blocking(self.launch, args, self.trace)
        self.later(process.kill)
        return process

    def stop(self, process: Blocking, sig: signal.Signals) -> dict[str, Any]:
        """Signal a blocking serve and return its report, recording what it touched."""
        report = process.stop(sig, self.current)
        if "touched" in report:
            self.touched.update(self.field(report, "touched", kind=list))
        return report

    def later(self, action: Callable[[], object]) -> None:
        """Run `action` when the trial ends, newest first."""
        self._cleanup.append(action)

    def finish(self) -> None:
        """Run every cleanup, keeping going past failures."""
        while self._cleanup:
            action = self._cleanup.pop()
            try:
                action()
            except Exception as error:
                self.trace(f"cleanup: {error}")

    @contextmanager
    def client(self, address: str, *, vector: bool = False) -> Iterator[Any]:
        """Dial a served env with the Python client."""
        import rlmesh.numpy

        cls = rlmesh.numpy.RemoteVectorEnv if vector else rlmesh.numpy.RemoteEnv
        with self.driving("connect"):
            env = cls(
                address,
                connect_timeout_seconds=transport.CONNECT_SECONDS,
                request_timeout_seconds=transport.REPLY_SECONDS,
            )
        try:
            yield env
        except BaseException:
            with suppress(Exception):
                env.close()
            raise
        with self.driving("close"):
            env.close()

    def bounded(self, what: str, action: Callable[[], T]) -> T:
        """Run a Python client call that has no timeout of its own, bounded by the reply deadline."""
        with self.driving(what):
            return transport.bounded(
                action, transport.REPLY_SECONDS, self.current, what
            )

    @contextmanager
    def driving(self, what: str) -> Iterator[None]:
        """Turn an exception of the Python client into an `error` failure, or a `timeout` one."""
        try:
            yield
        except Failure:
            raise
        except Exception as error:
            raise self._client_failure(what, error) from None

    def raises(self, action: Callable[[], Any]) -> BaseException:
        """Run a client action that must raise, and return the exception."""
        try:
            action()
        except TimeoutError as error:
            raise self._client_failure("the call", error) from None
        except Exception as error:
            return error
        raise Failure("check", self.current, "the call succeeded; it must raise")

    def _client_failure(self, what: str, error: Exception) -> Failure:
        kind = "timeout" if isinstance(error, TimeoutError) else "error"
        return Failure(kind, self.current, f"{what}: {type(error).__name__}: {error}")

    def check(self, what: str, got: Any, want: Any) -> None:
        """Fail the step unless `got` equals `want` bit for bit."""
        if not ref.same(got, want):
            raise Failure(
                "check", self.current, f"{what}: want {_show(want)}, got {_show(got)}"
            )

    def record(self, what: str, value: Any) -> None:
        """Record a value every binding must give as Python does."""
        self.outcome.append((self.current, what, ref.encode(value)))


def _where(path: tuple[str | int, ...]) -> str:
    return "".join(f"[{key!r}]" for key in path)


def _show(value: Any) -> str:
    if isinstance(value, np.ndarray) and value.size > 16:
        return f"array({value.dtype}, shape={list(value.shape)}, digest={ref.digest(None, value)})"
    text = repr(value)
    return text if len(text) <= 200 else f"{text[:200]}…"
