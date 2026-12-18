"""The scenario registry and the trial a scenario runs in."""

from __future__ import annotations

import signal
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import reference as ref
from .program import BindingError, Blocking, Failure, Launch, Session, Unsupported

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
        served = Served(int(reply["server"]), str(reply["address"]))
        self.later(
            lambda: self.session.call(
                "server.shutdown", "cleanup", server=served.server
            )
        )
        return served

    def report(self, served: Served) -> dict[str, Any]:
        """Return what the served env's callbacks saw."""
        return self.call("env.report", server=served.server)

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
        self.touched.update(report.get("touched", []))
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
            env = cls(address)
        try:
            yield env
        finally:
            env.close()

    @contextmanager
    def driving(self, what: str) -> Iterator[None]:
        """Turn an unexpected exception on the Python side into an `error` failure."""
        try:
            yield
        except Failure:
            raise
        except Exception as error:
            raise Failure(
                "error", self.current, f"{what}: {type(error).__name__}: {error}"
            ) from None

    def raises(self, action: Callable[[], Any]) -> BaseException:
        """Run a client action that must raise, and return the exception."""
        try:
            action()
        except Exception as error:
            return error
        raise Failure("check", self.current, "the call succeeded; it must raise")

    def check(self, what: str, got: Any, want: Any) -> None:
        """Fail the step unless `got` equals `want` bit for bit."""
        if not ref.same(got, want):
            raise Failure(
                "check", self.current, f"{what}: want {_show(want)}, got {_show(got)}"
            )

    def record(self, what: str, value: Any) -> None:
        """Record a value every binding must give as Python does."""
        self.outcome.append((self.current, what, ref.encode(value)))


def _show(value: Any) -> str:
    if isinstance(value, np.ndarray) and value.size > 16:
        return f"array({value.dtype}, shape={list(value.shape)}, digest={ref.digest(None, value)})"
    text = repr(value)
    return text if len(text) <= 200 else f"{text[:200]}…"
