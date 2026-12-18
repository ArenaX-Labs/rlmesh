"""Talking to a conformance program: in process, over a socket, or as a blocking serve."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CONNECT_SECONDS = 30.0
REPLY_SECONDS = 60.0
EXIT_SECONDS = 30.0
READY_SECONDS = 60.0

#: Failure kinds no binding file may accept.
FATAL = frozenset({"crash", "timeout", "malformed", "reference"})


class Failure(Exception):
    """A scenario failed at a step, with one of the failure kinds."""

    def __init__(self, kind: str, step: str, detail: str) -> None:
        super().__init__(f"{kind} at {step}: {detail}")
        self.kind = kind
        self.step = step
        self.detail = detail


class BindingError(Exception):
    """The binding raised; `cls` is its class name by the naming rule."""

    def __init__(self, cls: str, text: str) -> None:
        super().__init__(f"{cls}: {text}")
        self.cls = cls
        self.text = text


class Unsupported(Exception):
    """The program does not implement the operation."""


Dispatch = Callable[[Mapping[str, Any]], dict[str, Any]]


def _reply(reply: Mapping[str, Any]) -> dict[str, Any]:
    if "ok" in reply and isinstance(reply["ok"], dict):
        return reply["ok"]
    if "error" in reply and isinstance(reply["error"], dict):
        raise BindingError(
            str(reply["error"].get("class")), str(reply["error"].get("text"))
        )
    if "unsupported" in reply:
        raise Unsupported(str(reply["unsupported"]))
    raise Failure("malformed", "reply", json.dumps(reply)[:200])


@dataclass
class Launch:
    """How to start a binding's program as a process."""

    command: list[str]
    env: dict[str, str]


class Session:
    """One program instance a scenario talks to."""

    def __init__(
        self,
        launch: Launch | None,
        dispatch: Dispatch | None,
        trace: Callable[[str], None],
    ) -> None:
        self._launch = launch
        self._dispatch = dispatch
        self._trace = trace
        self._next = 0
        self._process: subprocess.Popen[bytes] | None = None
        self._socket: socket.socket | None = None
        self._reader: Any = None
        self._log = tempfile.TemporaryFile()
        self._broken = False

    def call(self, op: str, step: str, **args: Any) -> dict[str, Any]:
        """Send one operation and return its `ok` reply."""
        self._next += 1
        request = {"id": self._next, "op": op, "args": args}
        self._trace(f"-> {_summary(request)}")
        reply = (
            self._dispatch(request) if self._dispatch else self._remote(request, step)
        )
        self._trace(f"<- {_summary(reply)}")
        if reply.get("id") != request["id"]:
            raise Failure(
                "malformed",
                step,
                f"reply id {reply.get('id')!r} for request {request['id']}",
            )
        return _reply(reply)

    def _remote(self, request: Mapping[str, Any], step: str) -> dict[str, Any]:
        if self._socket is None:
            self._start(step)
        assert self._socket is not None
        self._socket.sendall(json.dumps(request).encode() + b"\n")
        self._socket.settimeout(REPLY_SECONDS)
        try:
            line = self._reader.readline()
        except TimeoutError:
            self._broken = True
            raise Failure(
                "timeout", step, f"no reply to {request['op']} in {REPLY_SECONDS:.0f} s"
            ) from None
        if not line:
            self._broken = True
            raise Failure(
                "crash", step, f"the program closed the connection{self._tail()}"
            )
        try:
            reply = json.loads(line)
        except json.JSONDecodeError:
            self._broken = True
            raise Failure(
                "malformed", step, line[:200].decode(errors="replace")
            ) from None
        if not isinstance(reply, dict):
            raise Failure("malformed", step, line[:200].decode(errors="replace"))
        return reply

    def _start(self, step: str) -> None:
        assert self._launch is not None
        listener = socket.create_server(("127.0.0.1", 0))
        listener.settimeout(CONNECT_SECONDS)
        port = listener.getsockname()[1]
        self._process = subprocess.Popen(
            [*self._launch.command, "--connect", f"127.0.0.1:{port}"],
            stdout=self._log,
            stderr=self._log,
            env={**os.environ, **self._launch.env},
        )
        try:
            self._socket, _ = listener.accept()
        except TimeoutError:
            raise Failure(
                "timeout",
                step,
                f"the program did not connect in {CONNECT_SECONDS:.0f} s{self._tail()}",
            ) from None
        finally:
            listener.close()
        self._reader = self._socket.makefile("rb")

    def close(self, step: str = "exit") -> None:
        """End the program, failing on a crash or a hang."""
        if self._broken:
            self.kill()
            return
        if self._socket is not None:
            try:
                self.call("exit", step)
            except Unsupported:
                pass
            finally:
                self._socket.close()
                self._socket = None
        if self._process is not None:
            process, self._process = self._process, None
            try:
                code = process.wait(timeout=EXIT_SECONDS)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise Failure(
                    "timeout", step, f"the program did not exit in {EXIT_SECONDS:.0f} s"
                ) from None
            if code != 0:
                raise Failure("crash", step, f"the program exited {code}{self._tail()}")

    def kill(self) -> None:
        """Stop the program without asking."""
        if self._socket is not None:
            self._socket.close()
            self._socket = None
        if self._process is not None and self._process.poll() is None:
            self._process.kill()
            self._process.wait()
        self._process = None

    def _tail(self) -> str:
        self._log.seek(0)
        text = self._log.read().decode(errors="replace").strip().splitlines()[-12:]
        return ("\n    " + "\n    ".join(text)) if text else ""


class Blocking:
    """A blocking serve in its own process: ready file in, report file out."""

    def __init__(
        self, launch: Launch, args: Mapping[str, Any], trace: Callable[[str], None]
    ) -> None:
        self._dir = tempfile.TemporaryDirectory(prefix="rlmesh-conformance-")
        root = Path(self._dir.name)
        self.ready_file = root / "ready.json"
        self.report_file = root / "report.json"
        args_file = root / "args.json"
        args_file.write_text(json.dumps(args))
        self._log = tempfile.TemporaryFile()
        trace(f"serve {_summary(dict(args))}")
        from rlmesh.launch import HOST_IDENTITY_VAR, launch_identity

        self._identity, _ = launch_identity()
        self._process = subprocess.Popen(
            [
                *launch.command,
                "--serve",
                str(args_file),
                "--report",
                str(self.report_file),
            ],
            stdout=self._log,
            stderr=self._log,
            env={
                **os.environ,
                **launch.env,
                "RLMESH_READY_FILE": str(self.ready_file),
                HOST_IDENTITY_VAR: self._identity,
            },
        )

    def address(self, step: str) -> str:
        """Wait for the ready file and return the served address."""
        deadline = time.monotonic() + READY_SECONDS
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise Failure(
                    "crash",
                    step,
                    f"the program exited {self._process.returncode} before it was ready{self._tail()}",
                )
            if self.ready_file.exists():
                try:
                    ready = json.loads(self.ready_file.read_text())
                except json.JSONDecodeError:
                    ready = None
                if ready is not None:
                    return self._dialable(
                        str(ready["address"]), str(ready["participant"])
                    )
            time.sleep(0.02)
        self.kill()
        raise Failure(
            "timeout", step, f"no ready file in {READY_SECONDS:.0f} s{self._tail()}"
        )

    def _early_outcome(self) -> dict[str, Any]:
        try:
            report = json.loads(self.report_file.read_text())
        except (OSError, json.JSONDecodeError):
            return {}
        outcome = report.get("outcome") if isinstance(report, dict) else None
        return outcome if isinstance(outcome, dict) else {}

    def _dialable(self, redacted: str, participant: str) -> str:
        from rlmesh.launch import launched_address

        host = redacted.split("#", 1)[0].split("/", 1)[0]
        return launched_address(self._identity, host, participant)

    def stop(self, sig: signal.Signals, step: str) -> dict[str, Any]:
        """Signal the program, wait for it to exit and return its report."""
        self._process.send_signal(sig)
        try:
            code = self._process.wait(timeout=EXIT_SECONDS)
        except subprocess.TimeoutExpired:
            self.kill()
            raise Failure(
                "timeout",
                step,
                f"the program did not exit in {EXIT_SECONDS:.0f} s after {sig.name}",
            ) from None
        if code != 0:
            raise Failure("crash", step, f"the program exited {code}{self._tail()}")
        try:
            report = json.loads(self.report_file.read_text())
        except (OSError, json.JSONDecodeError) as error:
            raise Failure("malformed", step, f"no report: {error}") from None
        if not isinstance(report, dict):
            raise Failure("malformed", step, "the report is not an object")
        return report

    def kill(self) -> None:
        """Stop the program without asking."""
        if self._process.poll() is None:
            self._process.kill()
            self._process.wait()
        self._dir.cleanup()

    def _tail(self) -> str:
        self._log.seek(0)
        text = self._log.read().decode(errors="replace").strip().splitlines()[-12:]
        return ("\n    " + "\n    ".join(text)) if text else ""


def _summary(message: Mapping[str, Any]) -> str:
    text = json.dumps(message, default=str)
    return text if len(text) <= 300 else f"{text[:280]}… ({len(text)} chars)"
