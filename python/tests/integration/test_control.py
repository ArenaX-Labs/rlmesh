"""``Robot.control``: however a real program ends, its motor's last word is a stop."""

from __future__ import annotations

import contextlib
import os
import re
import signal
import subprocess
import sys
import textwrap
import threading
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest
import rlmesh
from live_support import wait_until
from rlmesh.numpy import realtime
from robots import connect

WHEEL = {
    "kind": "joints",
    "names": ["axle"],
    "fields": ["pos"],
    "hz": 100,
    "command": "velocity",
    "safe": "brake",
}
SPIN = {
    "kind": "joints",
    "command": "velocity",
    "names": ["axle"],
    "hz": 100,
    "chunk": 20,
}

# A robot's program. ENDING runs on the fifth command; what the motor is told goes to stdout.
PROGRAM = '''
import asyncio, os, signal, sys, threading, time
import rlmesh
from rlmesh.numpy import realtime

def say(*words):
    os.write(1, (" ".join(map(str, words)) + "\\n").encode())

def wait_for_the_test():
    say("here")
    os.read(0, 1)

class Motor:
    """Says what it is told, and when two threads use it at once."""
    def __init__(self, name):
        self.name, self.users = name, 0
    def use(self, what, how=lambda: None):
        self.users += 1
        if self.users > 1:
            say("overlap")
        try:
            say(self.name, what)
            how()
        finally:
            self.users -= 1
    def turn(self, speed, how=lambda: None):
        self.use("turn", how)
    def stop(self):
        self.use("stop", lambda: STOPPING(self.name))
    def __enter__(self):
        return self
    def __exit__(self, *_):
        say(self.name, "closed")

STOPPING = lambda name: None
WHEEL = dict(kind="joints", names=["axle"], fields=["pos"], hz=100, command="velocity", safe="brake",
    # Long, so that a busy machine does not pass for a loop that hangs.
    hold_max_ms=60_000)
SETUP
cart = realtime.Robot("cart", session=sys.argv[1])
left, right = cart.add("left", WHEEL), cart.add("right", WHEEL)
turns = 0
def play(commands, motors):
    global turns
    for name, motor in motors.items():
        if name in commands:
            turns += 1
            motor.turn(commands[name][0])
    left.publish([0.0]); right.publish([0.0])

def main():
    global turns
    with Motor("left") as l, Motor("right") as r, cart.connect():
        cart.arm()
        try:
            with cart.control({"right": r.stop, "left": l.stop}) as ticks:
                for commands in ticks:
                    play(commands, {"left": l, "right": r})
                    if turns >= 10:
                        ENDING
        except rlmesh.UnsafeError:
            while cart.mode != "estop":
                time.sleep(0.01)
            say("e-stopped")
            raise
    say("after")

def leaves_the_block_open():
    global cart
    l, r = Motor("left"), Motor("right")
    cart.connect().arm()
    ticks = cart.control({"right": r.stop, "left": l.stop}).__enter__()
    for commands in ticks:
        play(commands, {"left": l, "right": r})
        if turns >= 10:
            ENDING

async def amain():
    with Motor("left") as l, Motor("right") as r, cart.connect():
        cart.arm()
        with cart.control({"right": r.stop, "left": l.stop}) as ticks:
            async for commands in ticks:
                play(commands, {"left": l, "right": r})
                if turns >= 10 and turns < 1000:
                    turns_seen()

def turns_seen():
    global turns
    turns = 1000
    say("here")

if __name__ == "__main__":
    RUN
'''


class Program:
    """One run of ``PROGRAM``, with a model that drives both wheels."""

    def __init__(
        self,
        host: realtime.Host,
        ending: str,
        *,
        setup: str = "",
        run: str = "main()",
    ) -> None:
        source = PROGRAM.replace("SETUP", setup)
        for name, code in {"ENDING": ending, "RUN": run}.items():
            source = re.sub(
                rf"( *){name}\b", lambda at, c=code: textwrap.indent(c, at[1]), source
            )
        self.process = subprocess.Popen(
            [sys.executable, "-c", source, host.address],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.lines: list[str] = []
        #: Whether the test hung the loop, when a second thread may use a motor.
        self.hung = False
        self.said: list[str] = []
        self._readers = [
            threading.Thread(target=self._read_lines),
            threading.Thread(target=self._read_errors),
        ]
        for reader in self._readers:
            reader.start()
        self._driver = realtime.Controller(
            {"hz": 20, "actions": {p: {**SPIN, "at": p} for p in ("left", "right")}},
            session=host,
            name="driver",
        )
        self._driving = threading.Thread(target=self._drive, daemon=True)
        self._driving.start()

    def _read_lines(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            self.lines.append(line.strip())

    def _read_errors(self) -> None:
        assert self.process.stderr is not None
        for line in self.process.stderr:
            self.said.append(line)

    @property
    def errors(self) -> str:
        return "".join(self.said)

    def _drive(self) -> None:
        spin = np.full((20, 1), 3.0, np.float32)
        # The robot goes away under it: that is the test.
        with contextlib.suppress(rlmesh.RLMeshException, TimeoutError):
            self._driver.bind("cart")
            self._driver.run(lambda _: {"left": spin, "right": spin}, duration=60)

    def until(self, line: str, times: int = 1) -> None:
        wait_until(line, lambda: self.lines.count(line) >= times or self.over())
        assert self.lines.count(line) >= times, (self.lines[-12:], self.errors)

    def over(self) -> bool:
        return self.process.poll() is not None

    def go_on(self) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write("x")
        self.process.stdin.flush()

    def end(self) -> int:
        """Waits for the program's end, and returns its status."""
        status = self.process.wait(timeout=30)
        for reader in self._readers:
            reader.join()
        assert "Exception in thread" not in self.errors, self.errors
        if not self.hung:
            assert "overlap" not in self.lines
        return status

    def after_the_last_turn(self) -> list[str]:
        turns = [i for i, line in enumerate(self.lines) if line.endswith("turn")]
        return [line for line in self.lines[turns[-1] + 1 :] if line != "here"]

    def close(self) -> None:
        self.process.kill()
        self.process.wait()
        for reader in self._readers:
            reader.join()
        with contextlib.suppress(rlmesh.RLMeshException):
            self._driver.stop()
        self._driving.join(10)
        with contextlib.suppress(rlmesh.RLMeshException):
            self._driver.close()
        for pipe in (self.process.stdin, self.process.stdout, self.process.stderr):
            assert pipe is not None
            with contextlib.suppress(BrokenPipeError):
                pipe.close()


@pytest.fixture
def host() -> Iterator[realtime.Host]:
    with realtime.Host(lease_grace_ms=1000) as host:
        yield host


@pytest.fixture
def program(host: realtime.Host) -> Iterator[Callable[..., Program]]:
    programs: list[Program] = []

    def start(ending: str, **options: Any) -> Program:
        programs.append(Program(host, ending, **options))
        return programs[-1]

    yield start
    for running in programs:
        running.close()


STOPPED = ["right stop", "left stop"]
CLOSED = ["right closed", "left closed"]


@pytest.mark.parametrize(
    ("ending", "status", "error"),
    [
        ("break", 0, ""),
        ("raise ValueError('mine')", 1, "ValueError: mine"),
        ("sys.exit(3)", 3, ""),
        ("raise asyncio.CancelledError", 1, "CancelledError"),
        ("os.kill(os.getpid(), signal.SIGINT)", -signal.SIGINT, "KeyboardInterrupt"),
        ("os.kill(os.getpid(), signal.SIGTERM)", 143, ""),
        ("os.kill(os.getpid(), signal.SIGHUP)", 129, ""),
        ("cart.close()", 1, "SessionException: robot cart is closed"),
    ],
)
def test_whatever_ends_the_loop_each_driven_part_stops_before_its_driver_closes(
    program: Callable[..., Program], ending: str, status: int, error: str
) -> None:
    cart = program(ending)
    assert cart.end() == status, cart.errors
    after = cart.after_the_last_turn()
    assert after == STOPPED + CLOSED + ["after"] * (ending == "break"), cart.lines
    assert error in cart.errors
    assert "During handling" not in cart.errors


@pytest.mark.parametrize("gap", [0, 0.02, 0.3])
@pytest.mark.parametrize("stop", ["pass", "time.sleep(0.2)"])
def test_a_second_ctrl_c_cuts_no_stop_short(
    program: Callable[..., Program], gap: float, stop: str
) -> None:
    setup = f"def STOPPING(name):\n    {stop}\n    say('stopped')"
    cart = program("say('here'); turns = -10**9", setup=setup)
    cart.until("here")
    cart.process.send_signal(signal.SIGINT)
    with contextlib.suppress(subprocess.TimeoutExpired):
        cart.process.wait(gap)
    cart.process.send_signal(signal.SIGINT)
    status = cart.end()
    stops = ["right stop", "stopped", "left stop", "stopped"]
    assert cart.after_the_last_turn()[:4] == stops, (cart.lines[-9:], cart.errors)
    assert status == -signal.SIGINT, cart.errors
    assert "KeyboardInterrupt" in cart.errors


def test_a_ctrl_c_while_a_part_stops_comes_out_once_all_have(
    program: Callable[..., Program],
) -> None:
    setup = "STOPPING = lambda name: wait_for_the_test()"
    cart = program("raise ValueError('mine')", setup=setup)
    cart.until("here")
    cart.process.send_signal(signal.SIGINT)
    cart.go_on()
    cart.until("here", 2)
    cart.go_on()
    assert cart.end() == -signal.SIGINT, cart.errors
    assert cart.after_the_last_turn() == STOPPED + CLOSED
    assert "ValueError: mine" in cart.errors


def test_signals_during_a_stop_all_reach_the_program_after_it(
    program: Callable[..., Program],
) -> None:
    setup = (
        "STOPPING = lambda name: wait_for_the_test()\n"
        "for s in (signal.SIGINT, signal.SIGTERM):\n"
        "    signal.signal(s, lambda got, _: say('mine', got))"
    )
    cart = program("break", setup=setup)
    cart.until("here")
    cart.process.send_signal(signal.SIGTERM)
    cart.process.send_signal(signal.SIGINT)
    cart.go_on()
    cart.until("here", 2)
    cart.go_on()
    assert cart.end() == 0, cart.errors
    after = cart.after_the_last_turn()
    assert after[:2] == STOPPED
    assert sorted(after[2:4]) == ["mine 15", "mine 2"], after
    assert after[4:] == [*CLOSED, "after"]


def test_a_handler_installed_in_the_block_gets_a_signal_of_the_last_stop(
    program: Callable[..., Program],
) -> None:
    setup = "STOPPING = lambda name: os.kill(os.getpid(), signal.SIGTERM)"
    ending = "signal.signal(signal.SIGTERM, lambda *_: say('mine')); break"
    cart = program(ending, setup=setup)
    assert cart.end() == 0, cart.errors
    after = cart.after_the_last_turn()
    assert after[:2] == STOPPED
    assert set(after[2:-3]) == {"mine"}, after


def test_a_handler_that_never_returns_leaves_the_other_signals_working(
    program: Callable[..., Program],
) -> None:
    setup = "signal.signal(signal.SIGINT, lambda *_: (say('here'), time.sleep(3600)))"
    cart = program("say('here'); turns = -10**9", setup=setup)
    cart.until("here")
    cart.process.send_signal(signal.SIGINT)
    cart.until("here", 2)
    cart.process.send_signal(signal.SIGTERM)
    assert cart.end() == 143, cart.errors
    assert cart.after_the_last_turn()[-4:] == STOPPED + CLOSED


def test_a_signal_during_a_stop_is_not_kept_by_another_robots_block(
    program: Callable[..., Program],
) -> None:
    run = textwrap.dedent("""
        van = realtime.Robot("van", session=sys.argv[1])
        van.add("wheel", WHEEL)
        l, r = Motor("left"), Motor("right")
        with cart.connect(), van.connect():
            cart.arm()
            with (
                cart.control({"right": r.stop, "left": l.stop}) as ticks,
                van.control({"wheel": print}),
            ):
                for commands in ticks:
                    play(commands, {"left": l, "right": r})
                    if turns >= 10:
                        turns = -10**9
                        cart.disarm()""")
    setup = "STOPPING = lambda name: os.kill(os.getpid(), signal.SIGINT)"
    cart = program("pass", run=run, setup=setup)
    assert cart.end() == -signal.SIGINT, cart.errors
    assert cart.after_the_last_turn() == STOPPED


@pytest.mark.parametrize("gap", [None, 0.02])
@pytest.mark.parametrize("sent", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize("first", ["serve", "control"])
def test_a_serve_in_another_thread_takes_no_signal_from_the_control_loop(
    program: Callable[..., Program], first: str, sent: signal.Signals, gap: float | None
) -> None:
    setup = textwrap.dedent("""
        import gymnasium
        class Env(gymnasium.Env):
            observation_space = action_space = gymnasium.spaces.Discrete(2)
        def serve():
            try:
                rlmesh.EnvServer(Env(), ":0").serve()
            finally:
                say("serve ended")
        served = threading.Event()
        rlmesh._rlmesh.set_ready_hook(lambda _: served.set())
        serving = threading.Thread(target=serve)
        def STOPPING(name):
            time.sleep(0.05)
            say(name, "stopped")""")
    start = "serving.start(); served.wait()"
    ending = "say('here'); turns = -10**9"
    cart = program(
        ending if first == "serve" else f"{start}; {ending}",
        setup=setup,
        run=f"{start}; main()" if first == "serve" else "main()",
    )
    cart.until("here")
    cart.process.send_signal(sent)
    if gap is not None:
        with contextlib.suppress(subprocess.TimeoutExpired):
            cart.process.wait(gap)
        cart.process.send_signal(sent)
    status = cart.end()
    assert status == (143 if sent == signal.SIGTERM else -sent), cart.errors
    after = [line for line in cart.after_the_last_turn() if line != "serve ended"]
    stops = ["right stop", "right stopped", "left stop", "left stopped"]
    assert after == stops + CLOSED, cart.errors
    assert "serve ended" in cart.lines


def test_a_signal_the_program_uses_for_itself_stops_no_serve(
    program: Callable[..., Program],
) -> None:
    setup = textwrap.dedent("""
        import gymnasium
        class Env(gymnasium.Env):
            observation_space = action_space = gymnasium.spaces.Discrete(2)
        served, reloaded, passed = threading.Event(), threading.Event(), []
        rlmesh._rlmesh.set_ready_hook(lambda _: served.set())
        serve = rlmesh.EnvServer(Env(), ":0").serve
        serving = threading.Thread(target=serve, daemon=True)
        signal.signal(signal.SIGHUP, lambda *_: reloaded.set())""")
    ending = (
        "if not passed: os.kill(os.getpid(), signal.SIGHUP)\n"
        "passed.append(reloaded.is_set())\n"
        "if sum(passed) == 100: say('serving', serving.is_alive()); break"
    )
    cart = program(ending, setup=setup, run="serving.start(); served.wait(); main()")
    assert cart.end() == 0, cart.errors
    assert "serving True" in cart.lines


def test_a_handler_installed_in_the_block_may_call_the_one_before_it(
    program: Callable[..., Program],
) -> None:
    ending = (
        "before = signal.getsignal(signal.SIGINT)\n"
        "signal.signal(signal.SIGINT, lambda *a: (say('mine'), before(*a)))\n"
        "break"
    )
    run = "main(); os.kill(os.getpid(), signal.SIGINT); time.sleep(10)"
    cart = program(ending, run=run)
    assert cart.end() == -signal.SIGINT, cart.errors
    assert cart.after_the_last_turn() == [*STOPPED, *CLOSED, "after", "mine"]


def test_a_programs_own_signal_handler_gets_its_signals(
    program: Callable[..., Program],
) -> None:
    setup = (
        "ended = threading.Event()\n"
        "for s in (signal.SIGINT, signal.SIGTERM):\n"
        "    signal.signal(s, lambda *_: (say('mine'), ended.set()))"
    )
    ending = "os.kill(os.getpid(), signal.SIGTERM)\nif ended.is_set(): break"
    cart = program(ending, setup=setup)
    assert cart.end() == 0, cart.errors
    assert cart.after_the_last_turn() == ["mine", *STOPPED, *CLOSED, "after"]


@pytest.mark.parametrize("how", ["disarm()", "estop()"])
def test_a_disarm_or_an_e_stop_stops_the_parts_and_the_loop_goes_on(
    program: Callable[..., Program], how: str
) -> None:
    ending = (
        f"ticked.append(1); len(ticked) == 1 and cart.{how}\n"
        "if len(ticked) == 20: break"
    )
    cart = program(ending, setup="ticked = []")
    assert cart.end() == 0, cart.errors
    assert cart.after_the_last_turn() == [*STOPPED, *CLOSED, "after"]


def test_a_lost_host_stops_the_parts(
    host: realtime.Host, program: Callable[..., Program]
) -> None:
    cart = program("say('here'); turns = -10**9")
    cart.until("here")
    host.close()
    wait_until("the stop", lambda: cart.after_the_last_turn()[:2] == STOPPED)
    assert not cart.over()


def test_a_robot_whose_name_was_taken_stops_and_the_loop_raises(
    host: realtime.Host, program: Callable[..., Program]
) -> None:
    cart = program("say('here'); turns = -10**9")
    cart.until("here")
    cart.process.send_signal(signal.SIGSTOP)
    taker: list[realtime.Robot] = []

    def taken() -> bool:
        with contextlib.suppress(rlmesh.RLMeshException, TimeoutError):
            taker.append(connect("cart", {"arm": WHEEL}, session=host, timeout=1)[0])
        return bool(taker)

    wait_until("the name taken", taken)
    try:
        cart.process.send_signal(signal.SIGCONT)
        assert cart.end() == 1
    finally:
        taker[0].close()
    after = cart.after_the_last_turn()
    assert after[-2:] == CLOSED, after
    assert set(after[:-2]) == set(STOPPED), after
    assert "another process joined as robot cart" in cart.errors


def test_a_cancelled_task_stops_the_parts(program: Callable[..., Program]) -> None:
    run = textwrap.dedent("""
        async def cancelled():
            task = asyncio.create_task(amain())
            while turns < 1000:
                await asyncio.sleep(0.01)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                say("cancelled")
        asyncio.run(cancelled())""")
    cart = program("pass", run=run)
    assert cart.end() == 0, cart.errors
    assert cart.after_the_last_turn() == [*STOPPED, *CLOSED, "cancelled"]


def test_ctrl_c_ends_an_asyncio_program_as_it_ends_any(
    program: Callable[..., Program],
) -> None:
    cart = program("pass", run="asyncio.run(amain())")
    cart.until("here")
    cart.process.send_signal(signal.SIGINT)
    assert cart.end() == -signal.SIGINT, cart.errors
    assert cart.after_the_last_turn() == [*STOPPED, *CLOSED]


def test_a_loop_that_hangs_has_its_parts_stopped_until_it_is_back(
    program: Callable[..., Program],
) -> None:
    ending = (
        "hangs += 1; l.turn(1, wait_for_the_test)\n"
        "say('late'); l.turn(1); wait_for_the_test()\n"
        "say('back'); turns = 0"
    ).replace("hangs", "hangs[0]")
    setup = "hangs = [0]; WHEEL['hold_max_ms'] = 300"
    cart = program(ending, setup=setup)
    cart.hung = True

    def stopped_after(line: str, times: int) -> None:
        def stopped() -> bool:
            at = [i for i, said in enumerate(cart.lines) if said == line]
            return "left stop" in cart.lines[at[times - 1] + 1 :][-3:]

        cart.until(line, times)
        wait_until(f"the stop after {line}", stopped)

    for hang in (1, 2):
        stopped_after("here", 2 * hang - 1)
        cart.go_on()
        # A command it still had, and then it is away again.
        cart.until("late", hang)
        stopped_after("here", 2 * hang)
        cart.go_on()
        cart.until("back", hang)
    back = cart.lines[cart.lines.index("back") + 1 :]
    assert back[:2] == STOPPED, back
    assert "left turn" in back
    cart.process.send_signal(signal.SIGINT)
    assert cart.end() == -signal.SIGINT, cart.errors
    assert cart.after_the_last_turn()[-4:] == STOPPED + CLOSED
    assert "the control loop is late: " in cart.errors
    assert "the control loop is back after " in cart.errors


def test_a_part_that_could_not_be_stopped_is_tried_again_when_the_loop_is_back(
    program: Callable[..., Program],
) -> None:
    setup = (
        "WHEEL['hold_max_ms'] = 300\n"
        "inside = threading.Event()\n"
        "def STOPPING(name):\n"
        "    if inside.is_set(): raise OSError('the port is busy')\n"
        "    say(name, 'stopped')"
    )
    ending = "inside.set(); l.turn(1, wait_for_the_test); inside.clear(); break"
    cart = program(ending, setup=setup)
    cart.hung = True
    cart.until("here")
    wait_until("the e-stop", lambda: "the port is busy" in cart.errors)
    cart.go_on()
    assert cart.end() == 1
    after = [line for line in cart.lines if line.endswith(" stopped")]
    assert after[-2:] == ["right stopped", "left stopped"], cart.lines
    assert "UnsafeError: right may still be moving" in cart.errors


@pytest.mark.parametrize(
    ("stopping", "again", "why"),
    [
        ("raise OSError('no reply')", True, "no reply"),
        ("raise Mute", True, "Mute"),
        ("time.sleep(3600)", False, "it has not returned after 1 s"),
    ],
)
def test_a_part_that_cannot_be_stopped_is_named_and_offered_to_nobody(
    host: realtime.Host,
    program: Callable[..., Program],
    stopping: str,
    again: bool,
    why: str,
) -> None:
    setup = (
        "class Mute(Exception):\n"
        "    def __str__(self): raise ValueError\n"
        f"def STOPPING(name):\n    if name == 'right': {stopping}"
    )
    cart = program("raise ValueError('mine')", setup=setup)
    assert cart.end() == 1
    after = cart.after_the_last_turn()
    assert after == [*STOPPED, *["right stop"] * again, "e-stopped", *CLOSED]
    last = cart.errors.strip().splitlines()[-1]
    assert last == (
        "rlmesh.UnsafeError: right may still be moving: "
        f"its safe function failed ({why})"
    ), cart.errors
    assert "ValueError: mine" in cart.errors


RETRY = """
tries, blocks = 0, 0
def STOPPING(name):
    global tries
    if name == "right":
        tries += 1
        if FAILS: raise OSError("no reply")
def estop_ticks():
    return right.edge_stats()["modes"].get("estop", (0, 0))[0]
def control_again():
    global cart, left, right, blocks
    with Motor("left") as l, Motor("right") as r:
        cart.connect().arm()
        while True:
            blocks += 1
            try:
                with cart.control({"right": r.stop, "left": l.stop}) as ticks:
                    for commands in ticks:
                        play(commands, {"left": l, "right": r})
                        if blocks == 1 and turns >= 10: cart.estop()
                        if blocks > 1 and estop_ticks() > 1: return say("confirmed")
            except rlmesh.UnsafeError:
                say("unsafe", estop_ticks() > 1)
            if blocks == 6: return
            if ANEW:
                cart.close()
                cart = realtime.Robot("cart", session=sys.argv[1])
                left, right = cart.add("left", WHEEL), cart.add("right", WHEEL)
                cart.connect()
"""


def test_a_new_block_calls_its_own_safe_function_after_one_that_hung(
    program: Callable[..., Program],
) -> None:
    setup = "STOPPING = lambda name: name == 'right' and time.sleep(3600)"
    run = """
try: main()
except rlmesh.UnsafeError: pass
cart = realtime.Robot("cart", session=sys.argv[1])
cart.add("left", WHEEL); cart.add("right", WHEEL); cart.connect()
with cart.control({"right": lambda: say("new stop"), "left": lambda: None}) as ticks:
    next(ticks)
cart.close()
"""
    cart = program("raise ValueError", setup=setup, run=run)
    assert cart.end() == 0, cart.errors
    assert "new stop" in cart.after_the_last_turn()


@pytest.mark.parametrize("anew", [False, True], ids=["the same robot", "a new Robot"])
@pytest.mark.parametrize("works_at", [None, 5])
def test_a_new_block_first_makes_safe_what_the_last_one_could_not(
    program: Callable[..., Program], works_at: int | None, anew: bool
) -> None:
    fails = "True" if works_at is None else f"tries < {works_at}"
    setup = RETRY.replace("FAILS", fails).replace("ANEW", str(anew))
    cart = program("pass", setup=setup, run="control_again(); cart.close()")
    assert cart.end() == 0, cart.errors
    after = [x for x in cart.after_the_last_turn() if not x.startswith("left")]
    if works_at is None:
        assert "confirmed" not in after
        assert after.count("unsafe False") == 6
    else:
        assert after == [
            *(["right stop"] * (works_at - 1) + ["unsafe False"]),
            *("right stop", "confirmed", "right closed"),
        ]


@pytest.mark.parametrize(
    "run",
    [
        "leaves_the_block_open()",
        "threading.Thread(target=leaves_the_block_open, daemon=True).start()\n"
        "while turns < 10: time.sleep(0.01)",
    ],
)
def test_a_program_that_ends_without_leaving_the_block_still_stops_its_parts(
    program: Callable[..., Program], run: str
) -> None:
    cart = program("return" if run.startswith("leaves") else "pass", run=run)
    assert cart.end() == 0, cart.errors
    assert cart.after_the_last_turn()[:2] == STOPPED, cart.lines[-5:]


def test_a_signal_cuts_no_stop_short_while_python_shuts_down(
    program: Callable[..., Program],
) -> None:
    setup = "STOPPING = lambda name: wait_for_the_test()"
    cart = program("return", run="leaves_the_block_open()", setup=setup)
    cart.until("here")
    for again in (1, 2):
        cart.until("here", again)
        cart.process.send_signal(signal.SIGINT)
        cart.process.send_signal(signal.SIGTERM)
        cart.go_on()
    # Once every part is safe, a signal ends the program as it does without a loop.
    assert cart.end() in (0, -signal.SIGTERM), cart.errors
    assert cart.after_the_last_turn() == STOPPED


def test_a_signal_while_python_waits_for_a_worker_cuts_no_stop_short(
    program: Callable[..., Program],
) -> None:
    setup = (
        "from concurrent.futures import ThreadPoolExecutor\n"
        "WHEEL['hold_max_ms'] = 300\n"
        "STOPPING = lambda name: (wait_for_the_test(), say(name, 'stopped'))\n"
        "worker = ThreadPoolExecutor()"
    )
    run = "leaves_the_block_open()\nworker.submit(time.sleep, 5)"
    cart = program("return", run=run, setup=setup)
    cart.hung = True
    cart.until("here")
    cart.process.send_signal(signal.SIGINT)
    # Python may notice the signal only when the worker is done. The guard goes on until then.
    for _ in range(200):
        cart.go_on()
    cart.end()
    after = cart.after_the_last_turn()
    assert after[-4:] == ["right stop", "right stopped", "left stop", "left stopped"]


def test_a_second_signal_while_python_shuts_down_is_heeded_too(
    program: Callable[..., Program],
) -> None:
    setup = (
        "from concurrent.futures import ThreadPoolExecutor\n"
        "WHEEL['hold_max_ms'] = 300\n"
        "signal.signal(signal.SIGINT, lambda *_: say('mine'))\n"
        "STOPPING = lambda name: wait_for_the_test()\n"
        "worker = ThreadPoolExecutor()"
    )
    run = "leaves_the_block_open()\nworker.submit(time.sleep, 25)"
    cart = program("return", run=run, setup=setup)
    cart.hung = True
    cart.until("here")
    cart.process.send_signal(signal.SIGINT)
    cart.go_on()
    cart.until("here", 2)
    cart.go_on()
    # The guard is done. These stops are what the signal waits for.
    cart.until("here", 3)
    cart.process.send_signal(signal.SIGTERM)
    cart.go_on()
    cart.until("here", 4)
    cart.go_on()
    cart.until("mine")
    wait_until("the end SIGTERM asks for", lambda: "SystemExit" in cart.errors)


@pytest.mark.parametrize("ending", ["break", "raise ValueError('mine')"])
def test_a_block_that_python_leaves_while_it_shuts_down_does_not_hang(
    program: Callable[..., Program], ending: str
) -> None:
    # In a module of its own, as a driver is: Python clears the program's before the block.
    driver = textwrap.dedent("""
        import os, queue, threading
        asked = queue.Queue()
        def port():
            while True:
                name, answered = asked.get()
                os.write(1, (name + " stop\\n").encode())
                answered.set()
        threading.Thread(target=port, daemon=True).start()
        def stop(name):
            answered = threading.Event()
            asked.put((name, answered))
            answered.wait()""")
    run = textwrap.dedent(f"""
        import functools, types
        driver = types.ModuleType("driver")
        exec({driver!r}, vars(driver))
        def drive(safe):
            with cart.control(safe) as ticks:
                yield from ticks
        cart.connect().arm()
        l, r = Motor("left"), Motor("right")
        stops = {{p: functools.partial(driver.stop, p) for p in ("right", "left")}}
        driving = drive(stops)
        for commands in driving:
            play(commands, {{"left": l, "right": r}})
            if turns >= 10:
                {ending}""")
    cart = program("pass", run=run)
    assert cart.end() == (ending != "break"), cart.errors
    assert cart.after_the_last_turn() == STOPPED
    assert "may still be moving" not in cart.errors


def test_a_stop_that_was_stuck_is_sent_again_after_what_the_loop_did_last(
    program: Callable[..., Program],
) -> None:
    setup = textwrap.dedent("""
        WHEEL["hold_max_ms"] = 300
        port, answer, sent = threading.Event(), threading.Event(), threading.Event()
        inside = threading.Event()
        def STOPPING(name):
            if inside.is_set() and name == "left":
                port.wait()
                say("left stopped")
                sent.set()
                answer.wait()""")
    ending = (
        "inside.set(); wait_for_the_test(); port.set(); sent.wait()\n"
        "l.turn(1); threading.Timer(0.2, answer.set).start(); break"
    )
    cart = program(ending, setup=setup)
    cart.hung = True
    cart.until("here")
    wait_until("the e-stop", lambda: "it has not returned" in cart.errors)
    cart.go_on()
    assert cart.end() == 1
    assert "left stopped" in cart.after_the_last_turn(), cart.lines[-12:]


def test_a_part_that_is_stuck_holds_up_no_other(
    program: Callable[..., Program],
) -> None:
    setup = textwrap.dedent("""
        WHEEL["hold_max_ms"] = 300
        stuck = threading.Event()
        def STOPPING(name):
            if name == "right" and not stuck.is_set():
                stuck.set()
                left_again.wait()
                say("right free")
            elif late.is_set():
                left_again.set()
        late, left_again = threading.Event(), threading.Event()""")
    cart = program("wait_for_the_test(); late.set(); l.turn(1); break", setup=setup)
    cart.hung = True
    cart.until("here")
    wait_until("the e-stop", lambda: "it has not returned" in cart.errors)
    cart.go_on()
    assert cart.end() == 1
    # Right comes free only once left has stopped, and is then stopped again.
    after = cart.after_the_last_turn()
    assert after[:4] == ["left stop", "right free", "right stop", "e-stopped"], after


def test_a_block_whose_thread_died_does_not_bar_the_next(host: realtime.Host) -> None:
    robot, _ = connect("cart", {"wheel": WHEEL}, session=host)
    try:
        dead = robot.control({"wheel": print})
        thread = threading.Thread(target=dead.__enter__)
        thread.start()
        thread.join()

        def free() -> bool:
            with contextlib.suppress(RuntimeError), robot.control({"wheel": print}):
                return True
            return False

        wait_until("the next control", free)
    finally:
        robot.close()


def test_a_handover_that_hangs_leaves_no_other_part_moving(
    host: realtime.Host,
) -> None:
    speed = {**WHEEL, "group": "arm"}
    stopped = threading.Event()
    waited: list[bool] = []
    robot, _ = connect(
        "cart",
        {"pose": {**speed, "command": "position"}, "speed": speed, "wheel": WHEEL},
        session=host,
        on_handover=lambda *_: (stopped.clear(), waited.append(stopped.wait(10))),
    )
    safe = {"wheel": stopped.set, "pose": lambda: None, "speed": lambda: None}
    drivers: list[threading.Thread] = []

    def drive(priority: str, **commands: str) -> None:
        actions = {p: {**SPIN, "at": p, "command": c} for p, c in commands.items()}
        value = np.full((20, 1), 0.5, np.float32)

        def run() -> None:
            with realtime.Controller(
                {"hz": 20, "actions": actions},
                session=host,
                name=priority,
                priority=priority,
            ) as driver:
                driver.bind("cart")
                driver.run(lambda _: dict.fromkeys(commands, value), duration=1)

        drivers.append(threading.Thread(target=run))
        drivers[-1].start()

    with robot:
        robot.arm()
        drive("model", speed="velocity", wheel="velocity")
        with robot.control(safe) as ticks:
            for commands in ticks:
                if len(drivers) == 1 and len(commands) == 2:
                    drive("operator", pose="position")
                if waited:
                    break
        for driver in drivers:
            driver.join()
    assert waited == [True]


IN_A_SECOND_THREAD = """
import gymnasium
class Env(gymnasium.Env):
    observation_space = action_space = gymnasium.spaces.Discrete(2)
    def reset(self, *, seed=None, options=None):
        return 0, {}
    def step(self, action):
        time.sleep(0.01)
        return 0, 0.0, False, False, {}
class Zero(rlmesh.Model):
    def predict(self, observation):
        return 0
class Block:
    def __enter__(self):
        return self
    def __exit__(self, kind, *_):
        say("main ends", kind and kind.__name__)
def evaluate():
    Zero().run(Env(), max_episode_steps=10**9)
def serve():
    rlmesh.EnvServer(Env(), ":0").serve()
async def idle():
    await asyncio.sleep(3600)
class Policy(Zero):
    spec = None
def serve_a_model():
    Policy().serve(":0", name="policy")
def another_robots_block(name="other"):
    other = realtime.Robot(name, session=sys.argv[1])
    other.add("wheel", WHEEL)
    return other.connect().control({"wheel": lambda: None})
def beside_the_loop():
    # The main thread opens and closes a block of its own while the loop drives.
    loop.start()
    while not turns:
        time.sleep(0.01)
    with another_robots_block("third") as ticks:
        next(ticks)
"""


@pytest.mark.parametrize(
    ("busy", "sent", "status", "raised"),
    [
        ("evaluate()", signal.SIGTERM, 143, "SystemExit"),
        ("evaluate()", signal.SIGHUP, 129, "SystemExit"),
        ("serve()", signal.SIGTERM, 143, "SystemExit"),
        ("serve()", signal.SIGHUP, 129, "SystemExit"),
        ("loop.join()", signal.SIGTERM, 143, "SystemExit"),
        ("serve_a_model()", signal.SIGTERM, 143, "SystemExit"),
        ("time.sleep(3600)", signal.SIGTERM, -signal.SIGINT, "KeyboardInterrupt"),
        ("asyncio.run(idle())", signal.SIGTERM, -signal.SIGINT, "KeyboardInterrupt"),
    ],
)
def test_a_signal_stops_a_loop_in_a_second_thread_before_the_program_ends(
    program: Callable[..., Program],
    busy: str,
    sent: signal.Signals,
    status: int,
    raised: str,
) -> None:
    run = (
        "loop = threading.Thread(target=main); loop.start()\n"
        f"with Block():\n    {busy}\nsay('main went on')"
    )
    ending = "say('here'); turns = -10**9"
    cart = program(ending, setup=IN_A_SECOND_THREAD, run=run)
    cart.until("here")
    cart.process.send_signal(sent)
    assert cart.end() == status, cart.errors
    after = [line for line in cart.after_the_last_turn() if "main" not in line]
    assert after[:2] == STOPPED
    assert after[-2:] == CLOSED
    assert "main went on" not in cart.lines
    assert f"main ends {raised}" in cart.lines
    assert "robot.control() runs outside the main thread" in cart.errors


def test_what_a_loop_does_after_a_signal_stopped_its_parts_is_stopped_too(
    program: Callable[..., Program],
) -> None:
    setup = """
stopped = threading.Event()
STOPPING = lambda name: name == "left" and stopped.set()
"""
    ending = "say('here'); stopped.wait(); l.turn(3.0); turns = -10**9"
    run = "loop = threading.Thread(target=main); loop.start(); loop.join()"
    cart = program(ending, setup=setup, run=run)
    cart.until("here")
    cart.process.send_signal(signal.SIGTERM)
    assert cart.end() == 143, cart.errors
    assert cart.after_the_last_turn() == [*STOPPED, *CLOSED]


@pytest.mark.parametrize(
    "first",
    [
        "loop.start(); server = rlmesh.EnvServer(Env(), ':0')\n"
        "ready = lambda _: threading.Thread(target=server.shutdown).start()\n"
        "rlmesh._rlmesh.set_ready_hook(ready); server.serve()",
        "beside_the_loop()",
    ],
    ids=["a serve", "a loop in the main thread"],
)
def test_a_signal_still_stops_a_loop_beside_which_something_else_ended(
    program: Callable[..., Program], first: str
) -> None:
    run = (
        f"loop = threading.Thread(target=main)\n{first}\n"
        "say('it ended', signal.getsignal(signal.SIGTERM)); loop.join()"
    )
    cart = program("say('here'); turns = -10**9", setup=IN_A_SECOND_THREAD, run=run)
    wait_until("the end", lambda: any("it ended" in line for line in cart.lines))
    cart.until("here")
    cart.process.send_signal(signal.SIGTERM)
    assert cart.end() == 143, cart.errors
    assert cart.after_the_last_turn()[:2] == STOPPED
    if "beside" in first:
        assert "it ended 0" not in cart.lines, "the default action, for a moment"


def test_a_serve_after_a_block_of_the_main_thread_ends_after_the_loops_parts_are_safe(
    program: Callable[..., Program],
) -> None:
    run = """
loop = threading.Thread(target=main)
with Block():
    beside_the_loop()
    rlmesh._rlmesh.set_ready_hook(lambda _: say("serving"))
    serve()
"""
    cart = program("pass", setup=IN_A_SECOND_THREAD, run=run)
    cart.until("serving")
    cart.process.send_signal(signal.SIGTERM)
    assert cart.end() == 143, cart.errors
    assert cart.after_the_last_turn()[:2] == STOPPED


def test_a_serve_that_outlives_every_loop_still_ends_at_a_signal(
    program: Callable[..., Program],
) -> None:
    run = """
loop = threading.Thread(target=main)
def ready(_):
    threading.Thread(target=lambda: (over.set(), loop.join(), say("over"))).start()
beside_the_loop()
rlmesh._rlmesh.set_ready_hook(ready)
serve()
say("the serve returned")
"""
    setup = f"{IN_A_SECOND_THREAD}\nover = threading.Event()"
    cart = program("if over.is_set(): break", setup=setup, run=run)
    cart.until("over")
    cart.process.send_signal(signal.SIGTERM)
    assert cart.end() == 0, cart.errors
    assert cart.lines[-1] == "the serve returned"


@pytest.mark.parametrize("when", ["while it drives", "after it"])
def test_a_programs_own_handler_outlives_a_block_beside_a_loop(
    program: Callable[..., Program], when: str
) -> None:
    run = """
def mine(*_):
    over.set()
    loop.join()
    say("mine")
    done.set()
with another_robots_block() as ticks:
    next(ticks)
signal.signal(signal.SIGTERM, mine)
loop = threading.Thread(target=main)
beside_the_loop()
if WHEN == "after it":
    over.set()
    loop.join()
say("now")
done.wait()
""".replace("WHEN", repr(when))
    setup = f"{IN_A_SECOND_THREAD}\nover, done = threading.Event(), threading.Event()"
    cart = program("if over.is_set(): break", setup=setup, run=run)
    cart.until("now")
    cart.process.send_signal(signal.SIGTERM)
    assert cart.end() == 0, cart.errors
    assert "mine" in cart.lines


def test_a_second_signal_during_the_programs_own_handler_is_heeded_after_it(
    program: Callable[..., Program],
) -> None:
    run = """
calls = []
def mine(*_):
    calls.append(1)
    if len(calls) == 1:
        signal.raise_signal(signal.SIGTERM)
        say("still in the first")
    say("handled", len(calls))
signal.signal(signal.SIGTERM, mine)
loop = threading.Thread(target=main)
beside_the_loop()
over.set()
loop.join()
signal.raise_signal(signal.SIGTERM)
"""
    setup = f"{IN_A_SECOND_THREAD}\nover = threading.Event()"
    cart = program("if over.is_set(): break", setup=setup, run=run)
    assert cart.end() == 0, cart.errors
    assert cart.lines[-3:] == ["still in the first", "handled 1", "handled 2"]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork (POSIX)")
@pytest.mark.parametrize("beside", ["loop.start()", "beside_the_loop()", "in a block"])
def test_a_forked_child_ends_at_a_signal_and_stops_no_part_of_its_parents(
    program: Callable[..., Program], beside: str
) -> None:
    run = """
import multiprocessing
def fork():
    end_one(lambda: os.read(up, 1))
    for _ in range(5):
        end_one(lambda: None)
def end_one(wait):
    child = multiprocessing.get_context("fork").Process(target=in_the_child)
    child.start()
    wait()
    child.terminate()
    child.join(10)
    say("child ended", child.exitcode)
    child.kill()
def in_the_child():
    os.write(ready, b"x")
    time.sleep(3600)
up, ready = os.pipe()
loop = threading.Thread(target=main)
if BESIDE:
    loop.start()
    while not turns: time.sleep(0.01)
    with another_robots_block() as ticks:
        fork()
else:
    START
    while not turns: time.sleep(0.01)
    fork()
over.set()
loop.join()
""".replace("BESIDE", str(beside == "in a block")).replace(
        "START", "pass" if beside == "in a block" else beside
    )
    setup = f"{IN_A_SECOND_THREAD}\nover = threading.Event()"
    cart = program("if over.is_set(): break", setup=setup, run=run)
    assert cart.end() == 0, cart.errors
    assert cart.lines.count(f"child ended {-signal.SIGTERM}") == 6
    assert [line for line in cart.lines if "stop" in line] == STOPPED


SLOW_TO_CLOSE = """
def close(self, *_):
    time.sleep(0.2)
    say(self.name, "closed")
Motor.__exit__ = close
"""


@pytest.mark.parametrize(
    ("sent", "status"), [(signal.SIGTERM, 143), (signal.SIGINT, -signal.SIGINT)]
)
def test_one_signal_lets_a_loop_in_a_second_thread_close_its_drivers(
    program: Callable[..., Program], sent: signal.Signals, status: int
) -> None:
    run = "loop = threading.Thread(target=main); loop.start(); loop.join()"
    cart = program("say('here'); turns = -10**9", setup=SLOW_TO_CLOSE, run=run)
    cart.until("here")
    cart.process.send_signal(sent)
    assert cart.end() == status, cart.errors
    after = cart.after_the_last_turn()
    assert after[:2] == STOPPED
    assert [line for line in after if "closed" in line] == CLOSED


def test_a_driver_closes_when_ctrl_c_interrupted_an_earlier_join_of_its_thread(
    program: Callable[..., Program],
) -> None:
    run = """
loop = threading.Thread(target=main); loop.start()
try: loop.join()
except KeyboardInterrupt:
    over.set(); loop.join()
while any(t.name == "rlmesh-guard" for t in threading.enumerate()): time.sleep(0.01)
"""
    setup = f"{SLOW_TO_CLOSE}\nover, said = threading.Event(), []"
    cart = program(
        "if not said: say('here'); said.append(1)\nif over.is_set(): break",
        setup=setup,
        run=run,
    )
    cart.until("here")
    cart.process.send_signal(signal.SIGINT)
    assert cart.end() == 0, cart.errors
    assert cart.after_the_last_turn() == [*STOPPED, *CLOSED, "after"]


@pytest.mark.parametrize(
    "start",
    [
        "threading.Thread(target=worker, daemon=True).start()",
        "import _thread; _thread.start_new_thread(worker, ())",
    ],
    ids=["a daemon", "a thread Python does not know"],
)
def test_a_worker_that_python_does_not_wait_for_does_not_hold_the_program(
    program: Callable[..., Program], start: str
) -> None:
    setup = """
driving = threading.Event()
def worker():
    main()
    threading.Event().wait()
"""
    run = f"{start}; driving.wait()"
    cart = program("driving.set(); turns = -10**9", setup=setup, run=run)
    assert cart.end() == 0, cart.errors
    assert cart.after_the_last_turn()[:2] == STOPPED


#: A loop in a daemon thread, whose block is over and at its first stop when the main thread ends.
#: That stop never returns once nothing holds the program for it.
AT_ITS_STOPS = """
import rlmesh._control
rlmesh._control._LIMIT_S = 10
threading.excepthook = lambda error: None
turning, closed, stopping = [threading.Event() for _ in range(3)]
def STOPPING(name):
    if not stopping.is_set():
        guards = [t for t in threading.enumerate() if t.name == "rlmesh-guard"]
        stopping.set(); threading.main_thread().join()
        for guard in guards:
            guard.join(0.2)
        if not any(guard.is_alive() for guard in guards):
            threading.Event().wait()
    say(name, "stopped")
def loop():
    l, r = Motor("left"), Motor("right")
    with cart.control({"right": r.stop, "left": l.stop}) as ticks:
        for commands in ticks:
            play(commands, {"left": l, "right": r})
            if turns >= 10:
                turning.set()
                END
def start():
    cart.arm(); threading.Thread(target=loop, daemon=True).start(); turning.wait()
"""


@pytest.mark.parametrize(
    ("end", "run"),
    [
        ("closed.wait(); left.publish([0.0])", "cart.connect(); start(); cart.close()"),
        ("closed.wait(); left.publish([0.0])", "with cart.connect(): start()"),
        ("break", "cart.connect(); start()"),
        ("raise ValueError", "cart.connect(); start()"),
    ],
    ids=["robot.close()", "with robot.connect()", "break", "an error in the loop"],
)
def test_a_program_that_ends_while_a_daemon_loop_is_at_its_stops_waits_for_them(
    program: Callable[..., Program], end: str, run: str
) -> None:
    run += "\nclosed.set(); stopping.wait()"
    cart = program("pass", setup=AT_ITS_STOPS.replace("END", end), run=run)
    assert cart.end() == 0, cart.errors
    last = {line.split()[0]: line for line in cart.lines}
    assert last == {"right": "right stopped", "left": "left stopped"}, cart.lines[-6:]


def test_a_daemon_whose_stop_hangs_holds_no_program_and_the_part_is_named(
    program: Callable[..., Program],
) -> None:
    setup = AT_ITS_STOPS.replace("END", "break").replace(
        "_LIMIT_S = 10", "_LIMIT_S = 1"
    )
    setup += """
def STOPPING(name):
    stopping.set()
    if name == "right":
        threading.Event().wait()
"""
    cart = program("pass", setup=setup, run="cart.connect(); start(); stopping.wait()")
    assert cart.end() == 0, cart.errors
    assert cart.lines[-1] == "left stop"
    assert "right may still be moving" in cart.errors
    assert "left may still be moving" not in cart.errors


def test_a_ctrl_c_while_a_second_block_is_entered_runs_no_safe_function(
    program: Callable[..., Program],
) -> None:
    run = """
closed = threading.Event()
def STOPPING(name): assert not closed.is_set()
l, r = Motor("left"), Motor("right")
def drive():
    with cart.control({"right": r.stop, "left": l.stop}) as ticks:
        for commands in ticks:
            play(commands, {"left": l, "right": r})
            if turns >= 10: break
start = threading.Thread.start
def start_and_interrupt(thread):
    start(thread)
    if thread.name == "rlmesh-guard":
        os.kill(os.getpid(), signal.SIGINT)
with cart.connect():
    cart.arm(); drive()
    threading.Thread.start = start_and_interrupt
    try:
        drive()
    except KeyboardInterrupt:
        closed.set(); say("interrupted")
    threading.Thread.start = start
    for thread in threading.enumerate():
        if thread.name == "rlmesh-guard": thread.join()
    say("e-stopped" if cart.mode == "estop" else "goes on")
"""
    cart = program("pass", run=run)
    assert cart.end() == 0, cart.errors
    assert cart.after_the_last_turn() == [*STOPPED, "interrupted", "goes on"]


def test_a_stop_that_something_was_raised_into_is_done_again(
    program: Callable[..., Program],
) -> None:
    setup = """
import ctypes
raised = []
def STOPPING(name):
    if not raised:
        raised.append(name)
        main = ctypes.c_ulong(threading.main_thread().ident)
        ctypes.pythonapi.PyThreadState_SetAsyncExc(main, ctypes.py_object(SystemExit))
"""
    cart = program("break", setup=setup)
    assert cart.end() == 0, cart.errors
    assert cart.after_the_last_turn() == ["right stop", *STOPPED, *CLOSED]


def test_a_signal_ends_a_loop_that_is_late_to_hear_of_it(
    program: Callable[..., Program],
) -> None:
    run = """
loop = threading.Thread(target=main); loop.start()
try:
    with another_robots_block() as ticks:
        for _ in ticks: pass
finally:
    gone.set()
"""
    setup = f"{IN_A_SECOND_THREAD}\ngone = threading.Event()"
    ending = "say('here'); gone.wait(); turns = -10**9"
    cart = program(ending, setup=setup, run=run)
    cart.until("here")
    cart.process.send_signal(signal.SIGTERM)
    assert cart.end() == 143, cart.errors
    assert cart.after_the_last_turn()[:2] == STOPPED
    assert "after" not in cart.lines


def test_a_block_whose_thread_died_keeps_no_signal_from_the_program(
    program: Callable[..., Program],
) -> None:
    run = """
loop = threading.Thread(target=leaves_the_block_open); loop.start(); loop.join()
while True: time.sleep(0.01)
"""
    cart = program(
        "open_blocks.append(ticks); return", setup="open_blocks = []", run=run
    )
    cart.until("left stop")
    cart.process.send_signal(signal.SIGTERM)
    assert cart.end() in (143, -signal.SIGTERM), cart.errors
    assert cart.after_the_last_turn() == STOPPED


def test_a_program_that_goes_on_after_a_signal_is_told_why_no_loop_starts(
    program: Callable[..., Program],
) -> None:
    run = """
loop = threading.Thread(target=main); loop.start()
try: loop.join()
except SystemExit: loop.join()
again = threading.Thread(target=another_robots_block().__enter__); again.start(); again.join()
say(signal.getsignal(signal.SIGTERM) is signal.SIG_DFL)
"""
    cart = program("say('here'); turns = -10**9", setup=IN_A_SECOND_THREAD, run=run)
    cart.until("here")
    cart.process.send_signal(signal.SIGTERM)
    assert cart.end() == 0, cart.errors
    assert "no control loop starts: a signal is ending the program" in cart.errors
    assert "True" in cart.lines


def test_a_programs_own_handler_wins_over_a_loop_in_a_second_thread(
    program: Callable[..., Program],
) -> None:
    setup = "signal.signal(signal.SIGTERM, lambda *_: (say('mine'), ended.set()))\nended = threading.Event()"
    run = "loop = threading.Thread(target=main); loop.start(); loop.join(); say('main went on')"
    cart = program("if ended.is_set(): break", setup=setup, run=run)
    cart.until("left turn", 10)
    cart.process.send_signal(signal.SIGTERM)
    assert cart.end() == 0, cart.errors
    assert "mine" in cart.lines
    after = cart.after_the_last_turn()
    assert [line for line in after if line != "mine"] == [
        *STOPPED,
        *CLOSED,
        "after",
        "main went on",
    ]


def test_ctrl_c_stops_a_loop_that_outlives_the_main_thread(
    program: Callable[..., Program],
) -> None:
    ending = "if not threading.main_thread().is_alive(): say('here'); turns = -10**9"
    run = "threading.Thread(target=main).start()"
    cart = program(ending, run=run)
    cart.until("here")
    wait_until("a second of driving", lambda: cart.lines.count("left turn") > 60)
    cart.process.send_signal(signal.SIGINT)
    cart.end()
    assert cart.after_the_last_turn()[:2] == STOPPED


def test_a_part_that_loses_its_group_to_another_stops_first(
    host: realtime.Host,
) -> None:
    speed = {**WHEEL, "group": "arm"}
    robot = realtime.Robot("cart", session=host)
    for path, part in {
        "pose": {**speed, "command": "position"},
        "speed": speed,
    }.items():
        robot.add(path, part)
    with pytest.warns(UserWarning, match=r"or loop with control\(\)"):
        robot.connect()
    told: list[str] = []
    threads: list[threading.Thread] = []

    def drive(path: str, command: str, priority: str) -> None:
        spec = {"hz": 20, "actions": {path: {**SPIN, "at": path, "command": command}}}
        value = np.full((20, 1), 0.5, np.float32)

        def run() -> None:
            with realtime.Controller(
                spec, session=host, name=priority, priority=priority
            ) as driver:
                driver.bind("cart")
                driver.run(lambda _: {path: value}, duration=1)

        threads.append(threading.Thread(target=run))
        threads[-1].start()

    with robot:
        robot.arm()
        safe = {
            path: lambda path=path: told.append(f"{path} stop") for path in robot.parts
        }
        drive("speed", "velocity", "model")
        with robot.control(safe) as ticks:
            for commands in ticks:
                for path in commands:
                    if path not in told:
                        told.append(path)
                if told == ["speed"] and len(threads) == 1:
                    drive("pose", "position", "operator")
                if "pose" in told:
                    break
        for thread in threads:
            thread.join()
    assert list(dict.fromkeys(told)) == ["speed", "speed stop", "pose", "pose stop"]


def test_control_refuses_what_it_could_not_keep_safe(host: realtime.Host) -> None:
    async def brake() -> None: ...

    robot, _ = connect("cart", {"wheel": WHEEL}, session=host)
    try:
        for safe, why in [
            ({}, "control needs a function that makes 'wheel' safe"),
            ({"wheel": print, "whel": print}, "cart has no commanded part 'whel'"),
            ({"wheel": "brake"}, "'brake' is not a function"),
            ({"wheel": brake}, "an async function cannot make a part safe"),
        ]:
            with pytest.raises(TypeError, match=why):
                robot.control(safe)  # pyright: ignore[reportArgumentType]
        with pytest.raises(TypeError, match=r"use it as `with robot.control"):
            next(robot.control({"wheel": print}))
        with (
            robot.control({"wheel": print}),
            pytest.raises(RuntimeError, match="cart already has a control loop"),
            robot.control({"wheel": print}),
        ):
            pass
    finally:
        robot.close()


CLIENT = """
import sys, time
import numpy as np
from rlmesh.numpy import realtime
_, address, part, kind, command, end = sys.argv
spec = {"kind": kind, "at": part, "command": command, "hz": 100, "chunk": 20}
if kind == "joints":
    spec["names"] = ["axle"]
value = np.ones((20, 1) if kind == "joints" else 20, np.float32 if kind == "joints" else bool)
calls = 0
def predict(_):
    global calls
    calls += 1
    if calls == 10:
        print("here", flush=True)
        if end == "hangs":
            time.sleep(3600)
    return {part: value}
with realtime.Controller({"hz": 20, "actions": {part: spec}}, session=address) as client:
    client.bind("cart")
    client.run(predict, duration=60)
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs SIGSTOP (POSIX)")
@pytest.mark.parametrize(
    ("part", "client", "stops"),
    [
        ("wheel", "hangs", True),
        ("wheel", "is frozen", True),
        ("lamp", "is frozen", True),
        ("lamp", "hangs", False),
    ],
)
def test_only_a_latched_part_outlives_a_hung_client(
    part: str, client: str, stops: bool
) -> None:
    host = realtime.Host()
    lamp = {"kind": "switch", "hz": 100, "command": "set", "safe": "off"}
    declared = {"wheel": WHEEL, "lamp": lamp}[part]
    robot, _ = connect("cart", {part: declared}, session=host)
    program = subprocess.Popen(
        [
            *(sys.executable, "-c", CLIENT, host.address, part),
            *(str(declared["kind"]), str(declared["command"]), client),
        ],
        stdout=subprocess.PIPE,
    )
    assert program.stdout is not None
    os.set_blocking(program.stdout.fileno(), False)
    stopped: list[bool] = []
    try:
        robot.arm()
        with robot.control({part: lambda: stopped.append(True)}) as ticks:
            while not program.stdout.readline():
                next(ticks)
            if client == "is frozen":
                program.send_signal(signal.SIGSTOP)
            # Three times what the last chunk and the wait after it can last.
            for _ in range(90):
                next(ticks)
            assert stopped == [True] * stops
    finally:
        program.kill()
        program.communicate()
        robot.close()
        host.close()
