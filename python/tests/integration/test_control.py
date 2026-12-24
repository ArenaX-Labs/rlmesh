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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, cast

import pytest
import rlmesh
import rlmesh.numpy
from live_support import wait_until
from rlmesh import _control
from rlmesh.adapters import ACTION_JOINT_POS, ACTION_JOINT_VEL, Actuator
from robots import connect, driving

WHEEL = {
    "kind": "joints",
    "names": ["axle"],
    "fields": ["pos"],
    "hz": 100,
    "command": "velocity",
    "safe": "brake",
    "max_action_age_ms": 5000,
}


def axle(path: str, role: str = ACTION_JOINT_VEL) -> Actuator:
    return Actuator(role, dim=1, labels=["axle"], unit=1, part=path)


# A robot's program. ENDING runs on the fifth command; what the motor is told goes to stdout.
PROGRAM = '''
import asyncio, os, signal, sys, threading, time
import rlmesh
import rlmesh.numpy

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
    hold_max_ms=60_000, max_action_age_ms=5000)
SETUP
cart = rlmesh.numpy.Robot("cart", session=sys.argv[1])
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
        host: rlmesh.Host,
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
        self._ended = threading.Event()
        self._driving = threading.Thread(
            name="drives a program",
            target=self._drive,
            args=(f"{host.address}/cart",),
            daemon=True,
        )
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

    def _drive(self, cart: str) -> None:
        # The robot goes away under it: that is the test.
        with contextlib.suppress(rlmesh.RLMeshException, OSError):
            with driving(cart, [3.0, 3.0], axle("left"), axle("right"), duration=60):
                self._ended.wait()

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
        told = "KeyboardInterrupt: Ctrl-C ended the control loop of"
        threads = self.errors.count("Exception in thread")
        assert threads == self.errors.count(told), self.errors
        if not self.hung:
            assert "overlap" not in self.lines
        assert not self.left_moving(), (self.lines, self.errors)
        return status

    def after_the_last_turn(self) -> list[str]:
        turns = [i for i, line in enumerate(self.lines) if line.endswith("turn")]
        after = self.lines[turns[-1] + 1 :]
        return [line for line in after if line not in ("here", "off")]

    def left_moving(self) -> list[str]:
        """The motors that were not told to stop after their own last turn."""
        last: dict[str, str] = {}
        for name, _, what in (line.partition(" ") for line in self.lines):
            if what in ("turn", "stop"):
                last[name] = what
        return [name for name, what in last.items() if what == "turn"]

    def close(self) -> None:
        self.process.kill()
        self.process.wait()
        for reader in self._readers:
            reader.join()
        # The run ends with the host, once its robot is gone.
        self._ended.set()
        for pipe in (self.process.stdin, self.process.stdout, self.process.stderr):
            assert pipe is not None
            with contextlib.suppress(BrokenPipeError):
                pipe.close()


@pytest.fixture
def host() -> Iterator[rlmesh.Host]:
    with rlmesh.Host(lease_grace_ms=1000) as host:
        yield host


@pytest.fixture
def program(host: rlmesh.Host) -> Iterator[Callable[..., Program]]:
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
        van = rlmesh.numpy.Robot("van", session=sys.argv[1])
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
    ended_by_signals(cart, sent, twice=gap is not None, beside="serve ended")


def ended_by_signals(
    cart: Program, sent: signal.Signals, *, twice: bool, beside: str
) -> None:
    """Every motor was told to stop, in order. Only one signal also promises what follows that.

    A second one may cut it short, so that a driver that hangs holds nobody up.
    """
    status, expected = cart.end(), -sent if sent == signal.SIGINT else 128 + sent
    after = [line for line in cart.after_the_last_turn() if line != beside]
    stops = ["right stop", "right stopped", "left stop", "left stopped"]
    assert after[:4] == stops, (cart.lines[-40:], cart.errors)
    if twice:
        assert status in (expected, -sent), cart.errors
        assert after[4:] == CLOSED[: len(after) - 4], cart.errors
        return
    assert status == expected, cart.errors
    assert after[4:] == CLOSED, cart.errors
    assert beside in cart.lines
    assert cart.errors.count("KeyboardInterrupt") <= 1, cart.errors


@pytest.mark.parametrize("gap", [None, 0.0, 0.3])
@pytest.mark.parametrize("sent", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
@pytest.mark.parametrize("first", ["run", "control"])
def test_a_run_on_another_robot_gives_it_back_and_the_signal_comes_once(
    program: Callable[..., Program], first: str, sent: signal.Signals, gap: float | None
) -> None:
    setup = textwrap.dedent("""
        import numpy as np
        from rlmesh.adapters import ACTION_JOINT_VEL, Action, Actuator, ModelSpec
        van = rlmesh.numpy.Robot("van", session=sys.argv[1])
        wheel = van.add("wheel", WHEEL)
        driven = threading.Event()
        # Whichever robot joins the armed session second is held until it is re-armed.
        arm = rlmesh.numpy.Robot.arm
        def arm_again(robot):
            arm(robot)
            robot.rearm(robot.name)
        rlmesh.numpy.Robot.arm = arm_again
        def loop():
            while True:
                if wheel.due() is not None:
                    driven.set()
                time.sleep(0.01)
        class Turn(rlmesh.numpy.Model):
            spec = ModelSpec({}, Action(
                Actuator(ACTION_JOINT_VEL, dim=1, labels=["axle"], unit=1)))
            native_chunk = 10
            def predict_chunk(self, observation, horizon):
                return np.ones((10, 1), np.float32)
        def run():
            clock = rlmesh.Clock.wall(tick_hz=50, replan_every=5)
            try:
                Turn().run(van.address, clock=clock)
            except KeyboardInterrupt:
                pass
            say("run ended")
        running = threading.Thread(target=run)
        def begin():
            van.connect().arm()
            threading.Thread(target=loop, daemon=True).start()
            running.start()
            driven.wait()
        def STOPPING(name):
            time.sleep(0.05)
            say(name, "stopped")""")
    ending = "say('here'); turns = -10**9"
    cart = program(
        ending if first == "run" else f"begin(); {ending}",
        setup=setup,
        run="begin(); main()" if first == "run" else "main()",
    )
    cart.until("here")
    cart.process.send_signal(sent)
    if gap is not None:
        with contextlib.suppress(subprocess.TimeoutExpired):
            cart.process.wait(gap)
        cart.process.send_signal(sent)
    ended_by_signals(cart, sent, twice=gap is not None, beside="run ended")
    if gap is None:
        assert "the robot's parts are given back" in cart.errors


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
    host: rlmesh.Host, program: Callable[..., Program]
) -> None:
    cart = program("say('here'); turns = -10**9")
    cart.until("here")
    host.close()

    # One may play a last command after the other has stopped: each loses its own lease.
    def stopped() -> bool:
        last = {line.split()[0]: line for line in cart.lines}
        return {*STOPPED} <= {*last.values()}

    wait_until("the stop", stopped)
    assert not cart.over()


def test_a_robot_whose_name_was_taken_stops_and_the_loop_raises(
    host: rlmesh.Host, program: Callable[..., Program]
) -> None:
    cart = program("say('here'); turns = -10**9")
    cart.until("here")
    cart.process.send_signal(signal.SIGSTOP)
    taker: list[rlmesh.numpy.Robot] = []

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
    host: rlmesh.Host,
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
                cart = rlmesh.numpy.Robot("cart", session=sys.argv[1])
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
cart = rlmesh.numpy.Robot("cart", session=sys.argv[1])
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


def test_the_parts_are_stopped_before_the_exit_waits_for_a_run_in_the_program(
    program: Callable[..., Program],
) -> None:
    setup = """
import contextlib, gymnasium as gym
from rlmesh import _exit
class Env(gym.Env):
    observation_space = action_space = gym.spaces.Discrete(2)
    def reset(self, **_): return 0, {}
    def step(self, action):
        stepping.set()
        time.sleep(0.3)
        return 0, 0.0, False, False, {}
leave_python = _exit._leave_python
_exit._leave_python = lambda *args: (say("exit waits"), leave_python(*args))
stepping = threading.Event()
model = rlmesh.Model(lambda _: 0)
def endless():
    # The exit may end the env first, and then the run says so.
    with contextlib.suppress(ConnectionError):
        model.run(Env(), max_episode_steps=10**9)
threading.Thread(target=endless, daemon=True).start()
assert stepping.wait(20)
"""
    cart = program("return", run="leaves_the_block_open()", setup=setup)
    assert cart.end() == 0, cart.errors
    assert cart.after_the_last_turn() == [*STOPPED, "exit waits"]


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


@pytest.mark.parametrize("sent", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize("loop", ["the main thread's", "another's", "a daemon's"])
def test_a_signal_that_cuts_the_wait_for_a_worker_ends_the_program(
    program: Callable[..., Program], loop: str, sent: signal.Signals
) -> None:
    begin = {
        "the main thread's": "leaves_the_block_open()",
        "another's": "threading.Thread(target=main).start(); up.wait()",
        "a daemon's": "threading.Thread(target=main, daemon=True).start(); up.wait()",
    }[loop]
    ending = "return" if loop == "the main thread's" else "up.set()"
    run = f"""
from concurrent.futures import ThreadPoolExecutor
threading.excepthook = lambda _: None
up, worker = threading.Event(), ThreadPoolExecutor()
{begin}; worker.submit(time.sleep, 1.5)
threading.Timer(0.5, os.kill, (os.getpid(), {int(sent)})).start()
"""
    cart = program(ending, run=run)
    cart.end()
    stops = [line for line in cart.lines if line.endswith((" turn", " stop"))]
    assert stops[-2:] == STOPPED, cart.lines[-6:]


@pytest.mark.parametrize("sent", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize("waits", ["", "ThreadPoolExecutor().submit(time.sleep, 2)"])
@pytest.mark.parametrize("does", ["sys.exit(3)", "raise ValueError"])
def test_a_handler_of_the_programs_own_that_cuts_the_exit_ends_the_loop(
    program: Callable[..., Program], sent: signal.Signals, waits: str, does: str
) -> None:
    run = f"""
from concurrent.futures import ThreadPoolExecutor
threading.excepthook = lambda _: None
def leaves(*_): {does}
signal.signal({int(sent)}, leaves); up = threading.Event()
threading.Thread(target=main).start(); up.wait(); {waits}
threading.Timer(0.5, os.kill, (os.getpid(), {int(sent)})).start()
"""
    cart = program("up.set()", run=run)
    cart.end()
    stops = [line for line in cart.lines if line.endswith((" turn", " stop"))]
    assert stops[-2:] == STOPPED, cart.lines[-6:]


@pytest.mark.parametrize("sent", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize("ending", ["up.set(); break", "turns = -10**9; up.set()"])
@pytest.mark.parametrize("own", ["", "leaves", "returns"])
def test_the_exit_waits_for_no_thread_that_goes_on_after_its_loop(
    program: Callable[..., Program], own: str, ending: str, sent: signal.Signals
) -> None:
    does = {
        "": "",
        "leaves": f"signal.signal({int(sent)}, lambda *_: sys.exit(3))",
        # For the other signal: this one is still the module's.
        "returns": f"signal.signal({int(INT + TERM - sent)}, lambda *_: None)",
    }[own]
    run = f"""
threading.excepthook = lambda _: None
def works_on():
    try: main()
    finally: time.sleep(600)
{does}
up = threading.Event(); threading.Thread(target=works_on).start(); up.wait()
threading.Timer(0.3, os.kill, (os.getpid(), {int(sent)})).start()
"""
    cart = program(ending, run=run)
    cart.end()


@pytest.mark.parametrize("before", [False, True], ids=["after", "before"])
def test_the_parts_are_safe_before_the_programs_own_exit_hooks_run(
    program: Callable[..., Program], before: bool
) -> None:
    hook = "atexit.register(lambda: (say('hook'), time.sleep(1), say('hook over')))"
    run = f"""
import atexit
threading.excepthook = lambda _: None
def leaves(*_): sys.exit(3)
signal.signal(signal.SIGTERM, leaves); up = threading.Event()
{hook if before else ""}
threading.Thread(target=main).start(); up.wait()
{"" if before else hook}
threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGTERM)).start()
"""
    cart = program("up.set()", run=run)
    cart.end()
    stops = [n for n, line in enumerate(cart.lines) if line.endswith(" stop")]
    if before:
        assert stops[-1] < cart.lines.index("hook")
    told = [line for line in cart.lines if line.endswith((" turn", " stop"))]
    assert told[-2:] == STOPPED, cart.lines[-6:]


@pytest.mark.parametrize("hangs", ["the guard", "the write"])
def test_the_exit_makes_the_parts_safe_when_nothing_else_does(
    program: Callable[..., Program], hangs: str
) -> None:
    setup = {
        "the guard": "rlmesh._control.Control._watch = lambda *_: time.sleep(600)",
        "the write": "",
    }[hangs]
    ending = "up.set(); time.sleep(600)" if hangs == "the write" else "up.set()"
    run = """
rlmesh._control._EXIT_S = 4
threading.excepthook = lambda _: None
def leaves(*_): sys.exit(3)
signal.signal(signal.SIGTERM, leaves); up = threading.Event()
threading.Thread(target=main).start(); up.wait()
threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGTERM)).start()
"""
    cart = program(ending, setup=setup, run=run)
    cart.end()
    stops = [line for line in cart.lines if line.endswith((" turn", " stop"))]
    assert stops[-2:] == STOPPED, cart.lines[-6:]


@pytest.mark.parametrize("sent", [signal.SIGINT, signal.SIGTERM])
def test_a_signal_that_another_thread_gets_reaches_the_programs_handler_at_its_end(
    program: Callable[..., Program], sent: signal.Signals
) -> None:
    run = f"""
threading.excepthook = lambda _: None
def leaves(*_): say("handler"); sys.exit(3)
signal.signal({int(sent)}, leaves); up = threading.Event()
threading.Thread(target=main).start(); up.wait()
# As the system does now and then: it gives the signal to a thread that Python runs no handler in.
signal.pthread_sigmask(signal.SIG_BLOCK, [{int(sent)}])
threading.Timer(0.3, os.kill, (os.getpid(), {int(sent)})).start()
"""
    cart = program("up.set()", run=run)
    cart.end()
    assert "handler" in cart.lines
    stops = [line for line in cart.lines if line.endswith((" turn", " stop"))]
    assert stops[-2:] == STOPPED, cart.lines[-6:]


#: A second thread that does one short run on a robot after the other.
RUNS_ON = """
class Drives(rlmesh.RunHooks):
    def on_step(self, event): up.set()
def drives():
    cart.connect().arm()
    while True:
        try: Turn().run(f"{sys.argv[1]}/cart", clock=clock, mode="shadow", duration=0.2, hooks=Drives())
        except BaseException: time.sleep(0.01)
threading.excepthook = lambda _: None
up = threading.Event()
"""


@pytest.mark.parametrize("sent", [signal.SIGINT, signal.SIGTERM])
def test_a_signal_that_another_thread_gets_ends_the_runs_once_the_main_thread_is_over(
    program: Callable[..., Program], sent: signal.Signals
) -> None:
    run = f"""
{RUNS_ON}
def leaves(*_): say("handler"); sys.exit(3)
signal.signal({int(sent)}, leaves)
threading.Thread(target=drives).start(); up.wait()
signal.pthread_sigmask(signal.SIG_BLOCK, [{int(sent)}])
threading.Timer(0.3, os.kill, (os.getpid(), {int(sent)})).start()
"""
    cart = program("pass", setup=RUNS_AGAIN.replace("LASTS", "60"), run=run)
    cart.end()
    assert "handler" in cart.lines


def test_a_run_that_is_set_up_as_the_exit_begins_does_not_drive_through_it(
    program: Callable[..., Program],
) -> None:
    run = """
import atexit
atexit.register(lambda: (time.sleep(0.7), say("half"), time.sleep(0.7), say("saved")))
first = rlmesh._control._come_first_at_exit
def begins():
    first(); os.kill(os.getpid(), signal.SIGTERM); time.sleep(0.1)
rlmesh._control._come_first_at_exit = begins
class Steps(rlmesh.RunHooks):
    def on_step(self, event): say("step")
threading.excepthook = lambda _: None
signal.signal(signal.SIGTERM, lambda *_: sys.exit(3)); cart.connect().arm()
def drives(): time.sleep(0.3); Turn().run(f"{sys.argv[1]}/cart", clock=clock, mode="shadow", hooks=Steps())
threading.Thread(target=drives).start()
"""
    cart = program("pass", setup=RUNS_AGAIN.replace("LASTS", "60"), run=run)
    cart.end()
    assert cart.lines[cart.lines.index("half") :] == ["half", "saved"]


@pytest.mark.parametrize("drives", ["main", "drives"], ids=["a loop", "runs"])
@pytest.mark.parametrize("where", ["the program", "its own exit hook"])
def test_nothing_interrupts_a_system_call_of_the_programs_own(
    program: Callable[..., Program], drives: str, where: str
) -> None:
    at = "calls()" if where == "the program" else "atexit.register(calls)"
    run = f"""
import atexit, ctypes
{RUNS_ON}
signal.signal(signal.SIGTERM, lambda *_: sys.exit(3))
def calls():
    # What the begin of a loop asks of the main thread is done by then.
    time.sleep(0.5); say("interrupted", [ctypes.CDLL(None).poll(None, 0, 300) for _ in range(4)].count(-1))
threading.Thread(target={drives}, daemon={where == "the program"}).start(); up.wait(); {at}
threading.Timer(0.6, os.kill, (os.getpid(), signal.SIGTERM)).start()
"""
    cart = program("up.set()", setup=RUNS_AGAIN.replace("LASTS", "60"), run=run)
    cart.end()
    assert "interrupted 0" in cart.lines, cart.lines[-6:]


def test_a_loop_that_begins_while_the_exit_hooks_run_does_not_take_its_end_away(
    program: Callable[..., Program],
) -> None:
    run = """
import atexit
threading.excepthook = lambda _: None
signal.signal(signal.SIGTERM, lambda *_: sys.exit(3)); up, hook = threading.Event(), threading.Event()
def again():
    l, r = Motor("left"), Motor("right"); cart.connect().arm()
    while True:
        n = 0
        with cart.control({"right": r.stop, "left": l.stop}) as ticks:
            for commands in ticks:
                play(commands, {"left": l, "right": r}); n += len(commands)
                if n > 5: up.set()
                if n > 5 and hook.is_set(): break
threading.Thread(target=again).start(); up.wait()
atexit.register(lambda: (hook.set(), time.sleep(1)))
threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGTERM)).start()
"""
    cart = program("pass", run=run)
    cart.end()
    stops = [line for line in cart.lines if line.endswith((" turn", " stop"))]
    assert stops[-2:] == STOPPED, cart.lines[-6:]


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


def test_a_block_whose_thread_died_does_not_bar_the_next(host: rlmesh.Host) -> None:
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
    host: rlmesh.Host,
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
    with contextlib.ExitStack() as drivers, robot:
        robot.arm()
        cart, second = robot.address, {"duration": 1}
        # A run of its own for the wheel, which the operator does not take.
        for part in ("speed", "wheel"):
            drivers.enter_context(driving(cart, [0.5], axle(part), **second))
        operated = False
        with robot.control(safe) as ticks:
            for commands in ticks:
                if not operated and len(commands) == 2:
                    operated = True
                    pose = axle("pose", ACTION_JOINT_POS)
                    drivers.enter_context(
                        driving(cart, [0.5], pose, priority="operator", **second)
                    )
                if waited:
                    break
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
    other = rlmesh.Robot(name, session=sys.argv[1])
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


def test_a_write_that_lands_while_the_program_ends_is_stopped_too(
    program: Callable[..., Program],
) -> None:
    setup = """
stopped = threading.Event()
STOPPING = lambda name: name == "left" and stopped.set()
WHEEL["hold_max_ms"] = 200
"""
    ending = (
        "say('here'); stopped.wait(); l.turn(3.0); stopped.clear()\n"
        "say('back' if stopped.wait(4) else 'left alone'); turns = -10**9"
    )
    run = "loop = threading.Thread(target=main); loop.start(); loop.join()"
    cart = program(ending, setup=setup, run=run)
    cart.hung = True
    cart.until("here")
    cart.process.send_signal(signal.SIGTERM)
    assert cart.end() == 143, cart.errors
    assert "back" in cart.lines, cart.lines[-12:]


def test_a_part_counts_as_moving_until_the_loop_that_drove_it_is_back(
    host: rlmesh.Host,
) -> None:
    def back() -> rlmesh.numpy.Robot:
        return connect("cart", {"wheel": WHEEL}, session=host)[0]

    robot, told = back(), threading.Event()
    away, write = threading.Event(), threading.Event()

    def loop() -> None:
        with contextlib.suppress(rlmesh.RLMeshException):
            with robot.control({"wheel": told.set}) as ticks:
                for commands in ticks:
                    if commands:
                        away.set()
                        write.wait()

    robot.arm()
    looping = threading.Thread(target=loop)
    with driving(robot.address, [3.0], axle("wheel"), duration=2):
        looping.start()
        again: list[str] = []
        try:
            assert away.wait(30)
            assert told.wait(30)
            robot.close()
            with (
                back() as next_robot,
                next_robot.control({"wheel": lambda: again.append("stop")}),
            ):
                assert again == ["stop"]
        finally:
            write.set()
            looping.join()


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
else:  # Until a guard has looked at the signals with that block gone.
    import rlmesh._control as control
    looks, real = [], control.taken_signal
    control.taken_signal = lambda: (looks.append(1), real())[1]
    while len(looks) < 3: time.sleep(0.01)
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
signal.raise_signal(signal.SIGTERM)
over.set()
loop.join()
"""
    setup = f"{IN_A_SECOND_THREAD}\nover = threading.Event()"
    cart = program("if over.is_set(): break", setup=setup, run=run)
    assert cart.end() == 0, cart.errors
    said = [line for line in cart.lines if "handled" in line or "first" in line]
    assert said == ["still in the first", "handled 1", "handled 2"]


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


@pytest.mark.parametrize("then", ["threading.Event().wait()", "pass"])
def test_a_driver_that_hangs_in_a_second_thread_does_not_keep_the_program(
    program: Callable[..., Program], then: str
) -> None:
    run = (
        "loop = threading.Thread(target=main); loop.start()\n"
        f"try: loop.join()\nfinally:\n    say('main ends'); {then}"
    )
    cart = program("say('here'); threading.Event().wait()", run=run)
    cart.until("here")
    cart.process.send_signal(signal.SIGTERM)
    cart.until("main ends")

    wait_until("the end", lambda: ended_by_another(cart, signal.SIGTERM), interval=0.1)
    assert cart.after_the_last_turn()[:2] == STOPPED


@pytest.mark.parametrize("again", ["signal.raise_signal(signal.SIGTERM)", "say('off')"])
def test_a_handler_put_on_and_taken_off_beside_a_loop_leaves_it_covered(
    program: Callable[..., Program], again: str
) -> None:
    run = f"""
loop = threading.Thread(target=main); loop.start()
while not turns: time.sleep(0.01)
got = threading.Event()
before = signal.signal(signal.SIGTERM, lambda *_: got.set())
say("on"); got.wait()
signal.signal(signal.SIGTERM, before)
{again}
loop.join()
"""
    cart = program("say('here'); turns = -10**9", run=run)
    cart.until("on")
    cart.until("here")
    cart.process.send_signal(signal.SIGTERM)
    if "off" in again:
        cart.until("off")
        cart.process.send_signal(signal.SIGTERM)
    assert cart.end() == 143, cart.errors
    assert cart.after_the_last_turn()[:2] == STOPPED


SLOW_TO_STOP = """
stopping = threading.Event()
def STOPPING(name):
    stopping.set()
    time.sleep(0.05)
    say(name, "stopped")
"""
STOPPED_SLOWLY = ["right stop", "right stopped", "left stop", "left stopped"]


@pytest.mark.parametrize("sent", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize(
    ("ending", "run"),
    [
        ("return", "leaves_the_block_open()"),
        ("break", "threading.Thread(target=main).start()"),
    ],
    ids=["a block left open", "a loop that ends in a second thread"],
)
def test_no_signal_cuts_a_stop_short_once_the_main_thread_is_over(
    program: Callable[..., Program], ending: str, run: str, sent: signal.Signals
) -> None:
    over = "while threading.main_thread().is_alive(): time.sleep(0.001)\n"
    ending = ending if ending == "return" else over + ending
    cart = program(ending, setup=SLOW_TO_STOP, run=run)
    cart.until("right stop")
    for _ in range(2):
        cart.process.send_signal(sent)
    cart.end()
    assert cart.after_the_last_turn()[:4] == STOPPED_SLOWLY


SLOW_TO_CLOSE = """
def close(self, *_):
    time.sleep(0.2)
    say(self.name, "closed")
Motor.__exit__ = close
"""


@pytest.mark.parametrize(
    ("wait", "sent", "status"),
    [
        ("loop.join()", signal.SIGTERM, 143),
        ("loop.join()", signal.SIGINT, -signal.SIGINT),
        ("while True: time.sleep(0.01)", signal.SIGTERM, 143),
        ("while True: time.sleep(0.01)", signal.SIGINT, -signal.SIGINT),
        ("try: loop.join()\nfinally: open('/no/log')", signal.SIGINT, 1),
    ],
)
def test_one_signal_lets_a_loop_in_a_second_thread_close_its_drivers(
    program: Callable[..., Program], wait: str, sent: signal.Signals, status: int
) -> None:
    run = f"loop = threading.Thread(target=main); loop.start()\n{wait}"
    cart = program("say('here'); turns = -10**9", setup=SLOW_TO_CLOSE, run=run)
    cart.until("here")
    cart.process.send_signal(sent)
    assert cart.end() == status, cart.errors
    after = cart.after_the_last_turn()
    assert after[:2] == STOPPED
    assert [line for line in after if "closed" in line] == CLOSED


@pytest.mark.parametrize(
    ("then", "status"),
    [("raise SystemError('NULL without an exception') from None", 1), ("pass", 0)],
    ids=["dies by another error", "ends by itself"],
)
def test_a_ctrl_c_that_something_swallows_ends_the_loop_with_the_main_thread(
    program: Callable[..., Program], then: str, status: int
) -> None:
    run = f"""
class Swallows:
    def __enter__(self): pass
    def __exit__(self, kind, error, tb): return True
threading.Thread(target=main).start()
with Swallows():
    while True: time.sleep(0.01)
sys.last_value = None
{then}
"""
    cart = program("say('here'); turns = -10**9", setup=SLOW_TO_CLOSE, run=run)
    cart.until("here")
    cart.process.send_signal(signal.SIGINT)
    assert cart.end() == status, cart.errors
    assert cart.after_the_last_turn()[:2] == STOPPED


SWALLOWS = """
class Swallows:
    def __enter__(self): pass
    def __exit__(self, kind, error, tb): return True
class Env:
    metadata, render_mode = {}, None
    observation_space = action_space = rlmesh.spaces.Discrete(2)
    def reset(self, **_): return 0, {}
    def step(self, action): return 0, 0.0, False, False, {}
    def close(self): pass
waiting = threading.Event()
async def sleeps():
    waiting.set()
    while True: await asyncio.sleep(0.01)
def waits():
    waiting.set()
    while True: time.sleep(0.01)
"""


@pytest.mark.parametrize(
    "waits",
    [
        *("waits()", "asyncio.run(sleeps())", "rlmesh.EnvServer(Env(), ':0').serve()"),
        # One call that begins before the loop, and runs no Python code meanwhile.
        *("time.sleep(60)", "asyncio.run(asyncio.sleep(60))"),
    ],
    ids=["Python's handler", "asyncio's", "a serve's", "asleep", "asleep in asyncio"],
)
@pytest.mark.parametrize("first", ["loop", "main"])
def test_a_ctrl_c_that_the_main_thread_swallows_ends_the_loop_and_it_may_start_again(
    program: Callable[..., Program], waits: str, first: str
) -> None:
    begins, says = "threading.Thread(target=loop).start(); up.wait(); say('here')", ""
    if first == "main":
        begins, says = "threading.Timer(0.3, loop).start()", "say('here')"
    run = f"""
up, ended, again = [threading.Event() for _ in range(3)]
def loop():
    l, r = Motor("left"), Motor("right")
    try:
        with cart.control({{"right": r.stop, "left": l.stop}}) as ticks:
            for commands in ticks:
                play(commands, {{"left": l, "right": r}})
                if turns >= 10 and again.is_set(): break
                if turns >= 10 and not up.is_set(): up.set(); {says}
    except KeyboardInterrupt as error: say("ended:", error)
    ended.set()
cart.connect().arm()
with Swallows(): {begins}; {waits}
ended.wait(); say("goes on"); again.set(); turns = 0
again_too = threading.Thread(target=loop); again_too.start(); again_too.join()
"""
    cart = program("pass", setup=SWALLOWS, run=run)
    cart.until("here")
    cart.process.send_signal(INT)
    assert cart.end() == 0, cart.errors
    on = cart.lines.index("goes on")
    said = next(line for line in cart.lines if line.startswith("ended:"))
    assert "Ctrl-C ended the control loop of cart" in said and "again" in said
    before, then = cart.lines[:on], cart.lines[on:]
    assert [line for line in before if line.endswith((" turn", " stop"))][
        -2:
    ] == STOPPED
    assert "left turn" in then and then[-2:] == STOPPED, then[-6:]


@pytest.mark.parametrize("set_up", [True, False], ids=["", "as it is set up"])
def test_a_ctrl_c_that_the_main_thread_swallows_ends_a_run_on_a_robot_too(
    program: Callable[..., Program], set_up: bool
) -> None:
    setup = RUNS_AGAIN.replace("LASTS", "60").replace("while True:", "if True:")
    run = """
threading.excepthook = lambda error: None
cart.connect().arm()
def drives():
    l, r = Motor("left"), Motor("right")
    with cart.control({"right": r.stop, "left": l.stop}) as ticks:
        for commands in ticks: play(commands, {"left": l, "right": r})
threading.Thread(target=drives).start()
while turns < 10: time.sleep(0.001)
import rlmesh._control
driving = threading.Event()
if not SET_UP:
    # The run is not known to anything yet that could stop it.
    rlmesh._control.wait_for_the_robots = lambda *_: None
    rlmesh._control.stop_serves = lambda *_: None
def begins(self, observation, horizon):
    driving.set(); return np.ones((10, 1), np.float32)
Turn.predict_chunk = begins
running = threading.Thread(target=again_and_again); running.start()
with Swallows(): driving.wait(); say("here"); waits()
running.join()
"""
    run = run.replace("SET_UP", str(set_up))
    cart = program("pass", setup=setup + SWALLOWS, run=run)
    cart.until("here")
    cart.process.send_signal(INT)
    assert cart.end() == 0, cart.errors
    assert "run Interrupted" in cart.lines


@pytest.mark.parametrize("first", ["loop", "main"])
@pytest.mark.parametrize(
    "waits", ["waits()", "rlmesh.EnvServer(Env(), ':0').serve()"], ids=["", "a serve"]
)
def test_a_second_ctrl_c_during_the_stops_of_the_first_cuts_and_freezes_nothing(
    program: Callable[..., Program], waits: str, first: str
) -> None:
    setup = AWAY.replace("SENT", "(signal.SIGINT,)").replace(
        "UNTIL", "threading.Event().wait()"
    )
    begins = "start()" if first == "loop" else "threading.Timer(0.3, start).start()"
    run = f"""
{begins}
threading.Thread(target=lambda: (away.wait(), os.kill(os.getpid(), signal.SIGINT))).start()
{waits}
"""
    cart = program("pass", setup=SWALLOWS + setup, run=run)
    assert cart.end() == -INT, cart.errors
    stopped = ["right stop", "right stopped", "left stop", "left stopped"]
    assert cart.after_the_last_turn()[:4] == stopped, cart.lines[-9:]


@pytest.mark.parametrize("waits", ["waits()", "time.sleep(60)"], ids=["", "asleep"])
def test_a_ctrl_c_ends_no_loop_that_began_after_it_and_leaves_the_handlers_as_they_were(
    program: Callable[..., Program], waits: str
) -> None:
    run = f"""
van = rlmesh.numpy.Robot("van", session=sys.argv[1])
van.add("wheel", WHEEL)
here = []
def loop():
    l, r = Motor("left"), Motor("right")
    with cart.control({{"right": r.stop, "left": l.stop}}) as ticks:
        for commands in ticks:
            play(commands, {{"left": l, "right": r}})
            if turns >= 10 and not here: here.append(1); say("here")
def after():
    with van.control({{"wheel": lambda: None}}) as ticks:
        for tick, commands in enumerate(ticks):
            if tick > 60: say("it drove on"); break
threading.excepthook = lambda error: None
van.connect(); cart.connect().arm()
first = threading.Thread(target=loop); second = threading.Thread(target=after)
with Swallows(): first.start(); {waits}
second.start(); first.join(); second.join()
def interrupted():
    try:
        os.kill(os.getpid(), signal.SIGINT); time.sleep(5)
    except KeyboardInterrupt: return signal.getsignal(signal.SIGINT) is signal.default_int_handler
say("handlers", interrupted())
child = os.fork()
if not child: os._exit(0 if interrupted() else 1)
say("child", os.waitpid(child, 0)[1])
"""
    cart = program("pass", setup=SWALLOWS, run=run)
    cart.until("here")
    cart.process.send_signal(INT)
    assert cart.end() == 0, cart.errors
    assert cart.lines[-3:] == ["it drove on", "handlers True", "child 0"], cart.errors


@pytest.mark.parametrize(
    "waits", ["waits()", "asyncio.run(sleeps())"], ids=["Python's handler", "asyncio's"]
)
@pytest.mark.parametrize(
    ("of", "at"),
    [
        *(("loop", "end"), ("loop and run", "end")),
        *(("run", "end"), ("run", "start")),
    ],
)
def test_a_ctrl_c_that_comes_as_a_loop_or_a_run_begins_or_ends_comes_out_of_it(
    program: Callable[..., Program], waits: str, of: str, at: str
) -> None:
    threads = {"loop": "loops,", "loop and run": "loops, runs", "run": "runs,"}[of]
    run = f"""
signals = rlmesh._control._signals
def press(once=[1]):
    if not once: return
    once.clear()
    # A handler that goes on anew is over what notes a Ctrl-C, until the next look.
    while {of != "run"} and signal.getsignal(signal.SIGINT) != signals._on_signal: time.sleep(0.001)
    signals._heed_the_note(for_a_run=True)
    # To this thread: it is noted before the call returns.
    signal.pthread_kill(threading.get_ident(), signal.SIGINT)
def loops():
    l, r = Motor("left"), Motor("right")
    def stops():
        r.stop()
        if {of == "loop"} and turns >= 10: press()
    with cart.control({{"right": stops, "left": l.stop}}) as ticks:
        for commands in ticks:
            play(commands, {{"left": l, "right": r}})
            if turns >= 10: up.set()
            if turns >= 10 and {of == "loop"}: break
class Presses(rlmesh.RunHooks):
    def on_run_{at}(self, _): press()
def runs():
    if {of != "run"}: up.wait()
    Turn().run(f"{{sys.argv[1]}}/cart", clock=clock, mode="shadow", duration=0.3, hooks=Presses())
def tells(what):
    waiting.wait()
    try: what(); say("not told")
    except KeyboardInterrupt: say("told")
up = threading.Event()
cart.connect().arm()
threads = [threading.Thread(target=tells, args=(what,)) for what in ({threads})]
with Swallows(): [thread.start() for thread in threads]; {waits}
for thread in threads: thread.join()
say("goes on")
"""
    setup = RUNS_AGAIN.replace("LASTS", "60") + SWALLOWS
    cart = program("pass", setup=setup, run=run)
    assert cart.end() == 0, cart.errors
    told = [line for line in cart.lines if "told" in line or line == "goes on"]
    assert told == ["told"] * (2 if "and" in of else 1) + ["goes on"], cart.errors


def test_a_loop_drives_through_a_ctrl_c_that_the_program_has_a_handler_for(
    program: Callable[..., Program],
) -> None:
    run = """
heard = threading.Event()
signal.signal(signal.SIGINT, lambda *_: heard.set())
threading.Thread(target=main).start()
heard.wait(); say("heard"); turns = 10
"""
    ending = "if globals().get('heard') and heard.is_set() and turns > 20: break\nsay('here')"
    cart = program(ending, run=run)
    cart.until("here")
    cart.process.send_signal(INT)
    assert cart.end() == 0, cart.errors
    assert "left turn" in cart.lines[cart.lines.index("heard") :], cart.lines[-9:]


def test_a_loop_drives_on_while_the_programs_handler_takes_its_time(
    program: Callable[..., Program],
) -> None:
    run = """
van = rlmesh.numpy.Robot("van", session=sys.argv[1])
van.add("wheel", WHEEL)
handled, looks, still, looked = False, rlmesh._control._Signals._heed_the_note, threading.Event(), []
def look(signals):
    looks(signals)
    if still.is_set() and threading.current_thread() is not threading.main_thread(): looked.append(1)
rlmesh._control._Signals._heed_the_note = look
def slow(*_):
    global handled
    still.set()
    while len(looked) < 4: time.sleep(0.001)
    say("handled"); handled = True
with van.connect(), van.control({"wheel": lambda: None}) as own:
    next(own); signal.signal(signal.SIGINT, slow)
    loop = threading.Thread(target=main); loop.start()
    while turns < 10: next(own)
    os.kill(os.getpid(), signal.SIGINT)
    while loop.is_alive(): next(own)
"""
    ending = "if not handled: turns = 10\nelif turns > 20: break"
    cart = program(ending, run=run)
    assert cart.end() == 0, cart.errors
    assert "left turn" in cart.lines[cart.lines.index("handled") :], cart.lines[-9:]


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
    assert cart.after_the_last_turn() == [*STOPPED, *CLOSED]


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
    status = cart.end()
    assert cart.after_the_last_turn()[:2] == STOPPED
    assert status == 0, cart.errors


#: A loop in a daemon thread, whose block is over and at its first stop when the main thread ends.
#: That stop never returns once nothing holds the program for it.
AT_ITS_STOPS = """
import rlmesh._control
rlmesh._control._LIMIT_S = 10
threading.excepthook = lambda error: None
turning, stopping = threading.Event(), threading.Event()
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
    l, r, moved = Motor("left"), Motor("right"), set()
    with cart.control({"right": r.stop, "left": l.stop}) as ticks:
        for commands in ticks:
            play(commands, {"left": l, "right": r}); moved.update(commands)
            if turns >= 10 and len(moved) == 2:
                turning.set()
                END
def start(daemon=True):
    cart.arm(); threading.Thread(target=loop, daemon=daemon).start(); turning.wait()
"""


@pytest.mark.parametrize(
    ("end", "run"),
    [
        ("break", "cart.connect(); start()"),
        ("raise ValueError", "cart.connect(); start()"),
    ],
    ids=["break", "an error in the loop"],
)
def test_a_program_that_ends_while_a_daemon_loop_is_at_its_stops_waits_for_them(
    program: Callable[..., Program], end: str, run: str
) -> None:
    run += "\nstopping.wait()"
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


@pytest.mark.parametrize(
    ("end", "limit_s"),
    [
        # The loop is in its driver, and hears of it as it publishes.
        ("while True: left.publish([0.0]); time.sleep(0.001)", 30),
        ("threading.Event().wait()", 1),
    ],
    ids=["the loop comes back", "the loop hangs"],
)
@pytest.mark.parametrize(
    "run",
    ["cart.connect(); start(); cart.close()", "with cart.connect(): start()"],
    ids=["robot.close()", "with robot.connect()"],
)
def test_a_robot_is_closed_once_the_parts_of_a_loop_in_another_thread_are_safe(
    program: Callable[..., Program], run: str, end: str, limit_s: float
) -> None:
    setup = AT_ITS_STOPS.replace("END", end).replace("= 10", f"= {limit_s}")
    setup += "def STOPPING(name): time.sleep(0.05); say(name, 'stopped')\n"
    cart = program("pass", setup=setup, run=f"{run}\nsay('is closed')")
    assert cart.end() == 0, cart.errors
    before = cart.lines[: cart.lines.index("is closed")]
    last = {line.split()[0]: line for line in before}
    assert last == {"right": "right stopped", "left": "left stopped"}, cart.lines[-6:]


#: A Ctrl-C as soon as the guard of a block has started, when parts stand on a command from before.
#: The program closes its drivers on it.
INTERRUPTED_AS_IT_ENTERS = """
closed = threading.Event()
def STOPPING(name): assert not closed.is_set()
l, r = Motor("left"), Motor("right")
def drive():
    with cart.control({"right": r.stop, "left": l.stop}) as ticks:
        for commands in ticks:
            play(commands, {"left": l, "right": r})
            if turns >= 10: break
def drive_without():
    parts = {"left": (left, l), "right": (right, r)}
    while turns < 10:
        for name, (part, motor) in parts.items():
            command = part.due()
            if command is not None:
                play({name: command}, {name: motor})
        time.sleep(0.01)
start = threading.Thread.start
def start_and_interrupt(thread):
    start(thread)
    if thread.name == "rlmesh-guard":
        os.kill(os.getpid(), signal.SIGINT)
with cart.connect():
    cart.arm(); BEFORE()
    threading.Thread.start = start_and_interrupt
    try:
        drive()
    except KeyboardInterrupt:
        closed.set(); say("interrupted")
    except rlmesh.UnsafeError as error:
        closed.set(); say(type(error.__cause__).__name__, error)
        while cart.mode != "estop": time.sleep(0.01)
    threading.Thread.start = start
    for thread in threading.enumerate():
        if thread.name == "rlmesh-guard": thread.join()
    if cart.mode != "estop":
        # Refused once the host has heard of an e-stop.
        cart.arm()
    say(cart.mode)
"""


@pytest.mark.parametrize(
    ("before", "stops"), [("drive", [*STOPPED, *STOPPED]), ("drive_without", STOPPED)]
)
def test_a_block_that_a_ctrl_c_keeps_from_starting_stops_what_was_driven_before(
    program: Callable[..., Program], before: str, stops: list[str]
) -> None:
    run = INTERRUPTED_AS_IT_ENTERS.replace("BEFORE", before)
    cart = program("pass", run=run)
    assert cart.end() == 0, cart.errors
    assert cart.after_the_last_turn() == [*stops, "interrupted", "active"]


@pytest.mark.parametrize("fails", ["at once", "with its guard"])
def test_no_other_block_begins_while_one_that_did_not_start_stops_its_parts(
    program: Callable[..., Program], fails: str
) -> None:
    run = INTERRUPTED_AS_IT_ENTERS.replace("BEFORE", "drive_without").replace(
        "assert not closed.is_set()",
        """
    if name == "right" and not tried:
        other = threading.Thread(target=enters); other.start(); other.join()
tried = []
def enters():
    tried.append(1)
    try:
        with cart.control({"right": lambda: None, "left": lambda: None}): say("entered")
    except RuntimeError as error: say(error)
""",
    )
    if fails == "at once":
        run = run.replace(
            "    threading.Thread.start = start_and_interrupt\n",
            "    take = rlmesh._control._signals.take\n"
            "    def interrupted(control):\n"
            "        rlmesh._control._signals.take = take; raise KeyboardInterrupt\n"
            "    rlmesh._control._signals.take = interrupted\n",
        )
    cart = program("pass", run=run)
    assert cart.end() == 0, cart.errors
    assert cart.after_the_last_turn() == [
        "right stop",
        "robot cart already has a control loop",
        "left stop",
        "interrupted",
        "active",
    ]


def test_a_block_that_does_not_start_names_what_it_could_not_stop(
    program: Callable[..., Program],
) -> None:
    run = INTERRUPTED_AS_IT_ENTERS.replace("BEFORE", "drive_without").replace(
        "assert not closed.is_set()", "assert name != 'right', 'no bus'"
    )
    cart = program("pass", run=run)
    assert cart.end() == 0, cart.errors
    *stops, said, mode = cart.after_the_last_turn()
    assert stops == ["right stop", "left stop", "right stop"]
    # It tries as it begins, before the Ctrl-C comes.
    assert said.startswith("AssertionError right may still be moving"), said
    assert mode == "estop"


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


def test_a_server_that_raises_its_signal_again_cuts_no_stop_short(
    program: Callable[..., Program],
) -> None:
    run = """
loop = threading.Thread(target=main); loop.start()
while not turns: time.sleep(0.01)
got = threading.Event()
before = signal.signal(signal.SIGTERM, lambda *_: got.set())
say("on"); got.wait()
over.set(); stopping.wait()
signal.signal(signal.SIGTERM, before)
signal.raise_signal(signal.SIGTERM)
loop.join()
"""
    setup = f"{SLOW_TO_STOP}\nover = threading.Event()"
    cart = program("if over.is_set(): break", setup=setup, run=run)
    cart.until("on")
    cart.process.send_signal(signal.SIGTERM)
    assert cart.end() == 143, cart.errors
    assert cart.after_the_last_turn()[:4] == STOPPED_SLOWLY


@pytest.mark.skipif(sys.platform != "linux", reason="locks a pthread mutex twice")
def test_a_second_signal_ends_a_program_whose_main_thread_is_stuck_in_native_code(
    program: Callable[..., Program],
) -> None:
    run = """
import ctypes
def looped():
    try: main()
    finally: say("loop over")
loop = threading.Thread(target=looped); loop.start()
mutex, lock = ctypes.create_string_buffer(64), ctypes.CDLL(None).pthread_mutex_lock
lock(mutex); lock(mutex)
"""
    cart = program("say('here'); turns = -10**9", run=run)
    cart.until("here")
    cart.process.send_signal(signal.SIGTERM)
    cart.until("left closed")
    wait_until("the loop's thread to end", lambda: "loop over" in cart.lines)
    cart.process.send_signal(signal.SIGTERM)
    assert cart.end() == -signal.SIGTERM, cart.errors
    assert cart.after_the_last_turn()[:2] == STOPPED


def ended_by_another(cart: Program, sent: signal.Signals) -> bool:
    with contextlib.suppress(ProcessLookupError):
        cart.process.send_signal(sent)
    return cart.over()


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


#: Sends ``SENT`` to the program itself, once, while the main thread is in ``WHERE`` for the loop of
#: another thread, around its exchange of the handler ``AT``: after it in ``_install``, else before.
IN_THE_MOMENT = """
exchange, armed, sent = signal.signal, threading.Event(), []
def exchanges(signum, handler):
    def send():
        sent.append(signum); say("sent")
        for each in SENT:
            os.kill(os.getpid(), each)
    frame, inside = sys._getframe(1), set()
    while frame is not None:
        inside.add(frame.f_code.co_name); frame = frame.f_back
    here = "WHERE" in inside and signum == signal.AT and armed.is_set() and not sent
    if here and "WHERE" != "_install":
        send()
    was = exchange(signum, handler)
    if here and "WHERE" == "_install":
        send()
    return was
signal.signal = exchanges
interrupted = threading.Event()
"""
TERM, HUP, INT = signal.SIGTERM, signal.SIGHUP, signal.SIGINT
#: A loop in a second thread, and a main thread that would run on for ever.
BESIDE = """
armed.set(); loop = threading.Thread(target=main); loop.start()
try:
    while True: time.sleep(0.01)
except KeyboardInterrupt:
    say("interrupted"); interrupted.set()
loop.join()
"""
#: The same beside a block of the main thread's own, whose next tick never comes.
IN_A_BLOCK = """
van = rlmesh.numpy.Robot("van", session=sys.argv[1])
van.add("wheel", WHEEL)
with van.connect(), van.control({"wheel": lambda: None}) as own:
    next(own)
""" + textwrap.indent(BESIDE, "    ")


@pytest.mark.parametrize(
    "sent",
    [(TERM,), (HUP,), (INT,), (TERM, TERM), (TERM, HUP), (HUP, TERM), (INT, TERM)],
    ids=lambda sent: "+".join(each.name for each in sent),
)
@pytest.mark.parametrize(
    ("where", "at", "run"),
    [
        ("_install", "SIGHUP", BESIDE),
        ("_install", "SIGHUP", IN_A_BLOCK),
        ("_hand_back", "SIGTERM", BESIDE),
        ("_hand_back", "SIGINT", BESIDE),
    ],
    ids=[
        "as the loop starts",
        "in the main thread's own block",
        "as the loop ends",
        "as SIGINT is the program's again",
    ],
)
def test_a_signal_while_the_main_thread_changes_its_handlers_is_acted_on(
    program: Callable[..., Program],
    where: str,
    at: str,
    run: str,
    sent: tuple[signal.Signals, ...],
) -> None:
    ending = "if interrupted.is_set(): break" if where == "_install" else "break"
    names = f"({', '.join(f'signal.{each.name}' for each in sent)},)"
    setup = IN_THE_MOMENT.replace("WHERE", where).replace("SENT", names)
    setup = setup.replace("signal.AT", f"signal.{at}")
    cart = program(ending, setup=setup, run=run)
    cart.until("sent")
    status = cart.end()
    ends = {code for each in sent for code in (128 + each, -each)}
    if "interrupted" in cart.lines and sent == (INT,):
        ends = {0}
    assert status in ends, (status, cart.errors)
    last = {
        line.split()[0]: line for line in cart.lines if line.endswith(("turn", "stop"))
    }
    assert sorted(last.values()) in ([], sorted(STOPPED)), cart.lines[-9:]


@pytest.mark.parametrize("sent", [TERM, HUP], ids=lambda sent: sent.name)
def test_a_signal_whose_default_is_back_ends_the_program_before_python_knows_of_it(
    program: Callable[..., Program], sent: signal.Signals
) -> None:
    setup = f"""
import rlmesh._control as control
to_default = control.default_signal
def then_a_signal(signum):
    to_default(signum)
    if signum == {int(sent)}:
        say("sent"); os.kill(os.getpid(), signum); say("lives on")
control.default_signal = then_a_signal
"""
    cart = program("break", setup=setup)
    assert cart.end() == -sent, cart.errors
    assert "lives on" not in cart.lines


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
    assert "no control loop starts: SIGTERM is ending the program" in cart.errors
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
    host: rlmesh.Host,
) -> None:
    speed = {**WHEEL, "group": "arm"}
    robot = rlmesh.numpy.Robot("cart", session=host)
    for path, part in {
        "pose": {**speed, "command": "position"},
        "speed": speed,
    }.items():
        robot.add(path, part)
    with pytest.warns(UserWarning, match=r"or loop with control\(\)"):
        robot.connect()
    told: list[str] = []
    with contextlib.ExitStack() as drivers, robot:
        robot.arm()
        safe = {
            path: lambda path=path: told.append(f"{path} stop") for path in robot.parts
        }
        cart, operated = robot.address, False
        drivers.enter_context(driving(cart, [0.5], axle("speed"), duration=1))
        with robot.control(safe) as ticks:
            for commands in ticks:
                for path in commands:
                    if path not in told:
                        told.append(path)
                if told == ["speed"] and not operated:
                    operated = True
                    pose = axle("pose", ACTION_JOINT_POS)
                    drivers.enter_context(
                        driving(cart, [0.5], pose, priority="operator", duration=1)
                    )
                if "pose" in told:
                    break
    assert list(dict.fromkeys(told)) == ["speed", "speed stop", "pose", "pose stop"]


class Answers:
    """A robot's native side that calls ``then`` once ``path`` has answered with a command."""

    def __init__(self, native: Any, path: str, then: Callable[[], None]) -> None:
        self._native, self._path, self._then = native, path, then

    def __getattr__(self, name: str) -> Any:
        return getattr(self._native, name)

    def due(self, path: str) -> Any:
        due = self._native.due(path)
        if path == self._path and due is not None and due.fields:
            self._then()
        return due


@pytest.mark.parametrize("stop", ["disarm", "estop"])
@pytest.mark.parametrize(
    "moment", ["left has answered", "mid has answered", "left is written"]
)
def test_no_command_comes_after_a_stop_in_the_middle_of_a_tick(
    host: rlmesh.Host, stop: str, moment: str
) -> None:
    parts = ("left", "mid", "right")
    robot, _ = connect("cart", dict.fromkeys(parts, WHEEL), session=host)
    told: list[str] = []
    stopped: list[int] = []

    def comes() -> None:
        if not stopped and {*parts} <= {*told}:
            getattr(robot, stop)()
            stopped.append(len(told))

    path, _, what = moment.partition(" ")
    if what == "has answered":
        robot._native = cast("Any", Answers(robot._native, path, comes))  # pyright: ignore[reportPrivateUsage]
    with robot, contextlib.ExitStack() as drivers:
        robot.arm()
        drivers.enter_context(driving(robot.address, [3.0] * 3, *map(axle, parts)))
        safe = {p: lambda p=p: told.append(f"{p} stop") for p in parts}
        with robot.control(safe) as ticks:
            for commands in ticks:
                for p in parts:
                    if p in commands:
                        told.append(p)
                        if moment == f"{p} is written":
                            comes()
                if stopped:
                    break
            assert told[stopped[0] :] == [f"{p} stop" for p in parts]
        robot.clear_estop()
        robot.disarm()
        robot.arm()  # The run ends at its next step.


def test_a_target_that_a_disarm_kept_back_is_not_the_one_that_is_held(
    host: rlmesh.Host,
) -> None:
    held = {**WHEEL, "command": "position"}
    robot, _ = connect("cart", {"left": held, "right": held}, session=host)
    told: list[float] = []
    disarmed: list[int] = []
    with robot, contextlib.ExitStack() as drivers:
        robot.arm()
        axles = axle("left", ACTION_JOINT_POS), axle("right", ACTION_JOINT_POS)
        rising = [[step, step] for step in range(100)]
        drivers.enter_context(driving(robot.address, rising, *axles))
        stopped = threading.Event()
        with robot.control({"left": lambda: None, "right": stopped.set}) as ticks:
            for commands in ticks:
                ahead = dict.get(commands, "right")
                if "left" in commands and told and ahead is not None:
                    if not disarmed and ahead[0] != told[-1]:
                        robot.disarm()
                        disarmed.append(len(told))
                        stopped.clear()
                if "right" in commands:
                    told.append(float(commands["right"][0]))
                if disarmed and stopped.is_set():
                    break
        robot.arm()
    before, after = told[: disarmed[0]], told[disarmed[0] :]
    assert {*after} <= {before[-1]}


def test_the_commands_of_an_earlier_tick_are_empty_in_every_thread(
    host: rlmesh.Host,
) -> None:
    robot, _ = connect("cart", {"left": WHEEL}, session=host)
    kept: list[dict[str, Any]] = []

    def writes() -> list[Any]:
        late = kept[-1]
        with pytest.raises(KeyError, match="command for left no longer counts"):
            late["left"]
        return [*late, *late.values(), *dict(late), late.get("left"), "left" in late]

    with (
        robot,
        contextlib.ExitStack() as drivers,
        ThreadPoolExecutor(1) as writer,
    ):
        robot.arm()
        drivers.enter_context(driving(robot.address, [3.0], axle("left")))
        with robot.control({"left": lambda: None}) as ticks:
            for commands in ticks:
                if "left" in commands:
                    kept.append(commands)
                    break
            next(ticks)  # The yes above does not hold for this.
            assert writer.submit(writes).result() == [None, False]
            for commands in ticks:
                if "left" in commands:
                    kept.append(commands)
                    break
            robot.estop()
        assert writer.submit(writes).result() == [None, False]
        robot.clear_estop()
        robot.disarm()
        robot.arm()


def test_no_old_command_comes_on_top_of_a_stop_of_the_guard(host: rlmesh.Host) -> None:
    robot, _ = connect("cart", {"left": WHEEL, "right": WHEEL}, session=host)
    told: list[str] = []
    with robot, contextlib.ExitStack() as drivers:
        robot.arm()
        wheels = axle("left"), axle("right")
        drivers.enter_context(driving(robot.address, [3.0, 3.0], *wheels))
        safe = {p: lambda p=p: told.append(f"{p} stop") for p in ("left", "right")}
        with robot.control(safe) as ticks:
            for commands in ticks:
                if "left" in commands and "right" in told:
                    wait_until("the guard", lambda: "right stop" in told)
                    assert "right" not in commands
                    break
                told.extend(commands)
    assert told[-1] == "right stop"


def test_a_stop_during_a_handover_keeps_the_commands_of_its_tick_back(
    host: rlmesh.Host,
) -> None:
    told: list[str] = []

    def switches(*_: str) -> None:
        robot.disarm()
        told.append("disarmed")

    robot = rlmesh.numpy.Robot("cart", session=host, on_handover=switches)
    speed = {**WHEEL, "group": "arm"}
    pose = {**speed, "command": "position"}
    for path, part in {"left": WHEEL, "pose": pose, "speed": speed}.items():
        robot.add(path, part)
    with robot.connect(), contextlib.ExitStack() as drivers:
        robot.arm()
        drivers.enter_context(driving(robot.address, [3.0], axle("left")))
        # Nobody gives it back: it ends by its time.
        drivers.enter_context(driving(robot.address, [3.0], axle("speed"), duration=1))
        safe = {p: lambda p=p: told.append(f"{p} stop") for p in robot.parts}
        with robot.control(safe) as ticks:
            for commands in ticks:
                told.extend(commands)
                if "disarmed" in told:
                    break
                if {"left", "speed"} <= {*told} and "taken" not in told:
                    told.append("taken")
                    taken = driving(
                        robot.address,
                        [0.5],
                        axle("pose", ACTION_JOINT_POS),
                        priority="operator",
                    )
                    drivers.enter_context(taken)
        assert "left" not in told[told.index("disarmed") :]
        robot.arm()


class Stops:
    """In place of a loop: from the `at`th look on, every part is stopped."""

    def __init__(self, at: int = 1) -> None:
        self.at = at

    def _check(self, commands: dict[str, Any], path: str) -> None:
        self.at -= 1
        if self.at <= 0:
            dict.pop(commands, path, None)


def commands_of_a_tick(loop: Stops) -> dict[str, Any]:
    return _control._Commands(cast("Any", loop), {"left": 3.0, "right": 3.0})  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    "take",
    [
        dict,
        list,
        sorted,
        lambda c: {**c},
        lambda c: c | {},
        lambda c: {} | c,
        lambda c: c.copy(),
        lambda c: dict(c.items()),
        lambda c: [*c.values()],
        lambda c: [*reversed(c)],
        lambda c: c.get("left") or c.pop("left", None) or c.setdefault("left"),
        lambda c: "left" in c,
        len,
        bool,
    ],
)
def test_no_way_to_take_a_command_passes_a_stop_by(
    take: Callable[[dict[str, Any]], Any],
) -> None:
    commands = commands_of_a_tick(Stops())
    assert not take(commands)
    with pytest.raises(KeyError, match="no command is left"):
        commands.popitem()


def test_a_yes_to_in_holds_for_the_lookup_right_after_it_and_no_longer() -> None:
    stops = Stops(at=2)
    commands = commands_of_a_tick(stops)
    assert "left" in commands
    stops.at = 0
    assert commands["left"] == 3.0
    with pytest.raises(KeyError, match=r"command for left no longer counts.*is safe"):
        commands["left"]

    stops = Stops(at=3)
    commands = commands_of_a_tick(stops)
    assert "left" in commands
    assert "right" in commands
    assert commands["left"] == 3.0
    stops.at = 0  # As a slow write of `left` ends.
    with pytest.raises(KeyError, match="command for right no longer counts"):
        commands["right"]
    assert commands.get("right") is None


def test_an_e_stop_stops_a_part_that_no_command_moved_too(host: rlmesh.Host) -> None:
    robot, _ = connect("cart", {"left": WHEEL, "right": WHEEL}, session=host)
    told: list[str] = []
    with (
        robot,
        robot.control(
            {
                "right": lambda: told.append("right"),
                "left": lambda: told.append("left"),
            }
        ) as ticks,
    ):
        for expected in ([], ["right", "left"], ["right", "left"] * 2):
            for _ in range(5):
                next(ticks)
            assert told == expected
            if expected:
                robot.clear_estop()
                robot.disarm()
                next(ticks)
            robot.estop()
        # Or the next robot of the name in this process begins stopped.
        robot.clear_estop()


def test_a_loop_that_is_away_confirms_no_e_stop_while_it_may_still_command(
    host: rlmesh.Host,
) -> None:
    robot, wheels = connect("cart", {"left": WHEEL}, session=host)
    told: list[str] = []

    def stops() -> int:
        return wheels["left"].edge_stats()["modes"]["estop"][0]

    with robot, robot.control({"left": lambda: told.append("left")}) as ticks:
        next(ticks)
        robot.estop()
        ending = threading.Thread(target=ticks._leave)  # pyright: ignore[reportPrivateUsage]
        ending.start()
        ending.join()
        assert (stops(), told) == (0, [])
        ticks.__exit__(None, None, None)
        assert (stops(), told) == (1, ["left"])
        robot.clear_estop()


def test_a_block_first_makes_safe_what_a_killed_program_left_moving(
    host: rlmesh.Host, program: Callable[..., Program]
) -> None:
    killed = program("say('here'); turns = -10**9")
    killed.until("here")
    killed.process.kill()
    killed.process.wait()
    told: list[str] = []

    def block() -> list[str]:
        told.clear()
        with contextlib.closing(back()) as robot:
            safe = {p: lambda p=p: told.append(p) for p in ("right", "left")}
            with robot.control(safe) as ticks:
                next(ticks)
                at_first = list(told)
        assert told == at_first
        return at_first

    def back() -> rlmesh.numpy.Robot:
        joined: list[rlmesh.numpy.Robot] = []

        # The host may still hear the killed one's name.
        def join() -> bool:
            with contextlib.suppress(rlmesh.SessionException):
                joined.append(
                    connect("cart", {"left": WHEEL, "right": WHEEL}, session=host)[0]
                )
            return bool(joined)

        wait_until("the robot to join again", join)
        return joined[0]

    assert block() == ["right", "left"]
    assert block() == []


def test_control_refuses_what_it_could_not_keep_safe(host: rlmesh.Host) -> None:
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
import rlmesh, rlmesh.numpy
from rlmesh.adapters import Action, Actuator, ModelSpec
_, address, role, end = sys.argv
joint = dict(labels=["axle"], unit=1) if role != "x/value" else {}
class Client(rlmesh.numpy.Model):
    spec = ModelSpec({}, Action(Actuator(role, dim=1, **joint)))
    native_chunk = 20
    calls = 0
    def predict_chunk(self, observation, horizon):
        self.calls += 1
        if self.calls == 10:
            print("here", flush=True)
            if end == "hangs":
                time.sleep(3600)
        return np.ones((20, 1), np.float32)
clock = rlmesh.Clock.wall(tick_hz=100, replan_every=5)
Client().run(address, clock=clock, duration=60)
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
    host = rlmesh.Host()
    lamp = {"kind": "value", "hz": 100, "command": "set", "safe": "off"}
    declared = {"wheel": WHEEL, "lamp": lamp}[part]
    robot, _ = connect("cart", {part: declared}, session=host)
    program = subprocess.Popen(
        [
            *(sys.executable, "-c", CLIENT, robot.address),
            *({"wheel": ACTION_JOINT_VEL, "lamp": "x/value"}[part], client),
        ],
        stdout=subprocess.PIPE,
    )
    assert program.stdout is not None
    os.set_blocking(program.stdout.fileno(), False)
    told: list[str] = []
    try:
        robot.arm()
        with robot.control({part: lambda: told.append("stop")}) as ticks:
            while not program.stdout.readline():
                told.extend(next(ticks))
            if client == "is frozen":
                program.send_signal(signal.SIGSTOP)
            # Three times what the last chunk and the wait after it can last.
            for _ in range(90):
                told.extend(next(ticks))
            # A chunk that came late had one before.
            assert told[-1] == ("stop" if stops else part)
            assert stops or "stop" not in told
    finally:
        program.kill()
        program.communicate()
        robot.close()
        host.close()


def test_a_sigterm_beside_a_ctrl_c_whose_handler_waits_for_the_loop_ends_the_program(
    program: Callable[..., Program],
) -> None:
    run = """
import rlmesh._control
rlmesh._control.take_signal = lambda signum: None
done, both = threading.Event(), [signal.SIGINT, signal.SIGTERM]
def ends(signum, frame):
    done.set(); loop.join(); time.sleep(0.05)
signal.signal(signal.SIGINT, ends)
loop = threading.Thread(target=main); loop.start()
while turns < 10: time.sleep(0.001)
signal.pthread_sigmask(signal.SIG_BLOCK, both)
for each in both: signal.pthread_kill(threading.get_ident(), each)
signal.pthread_sigmask(signal.SIG_UNBLOCK, both)
while True: time.sleep(0.01)
"""
    cart = program("if done.is_set(): break", run=run)
    assert cart.end() in (143, -TERM), cart.errors


def test_a_thread_that_opens_block_after_block_ends_with_a_program_that_ctrl_c_ended(
    program: Callable[..., Program],
) -> None:
    run = """
def again_and_again():
    global turns
    l, r = Motor("left"), Motor("right")
    while True:
        turns = 0
        try:
            with cart.control({"right": r.stop, "left": l.stop}) as ticks:
                for commands in ticks:
                    play(commands, {"left": l, "right": r})
                    if turns >= 4:
                        say("here"); break
        except KeyboardInterrupt: pass
cart.connect().arm()
threading.Thread(target=again_and_again).start()
while True: time.sleep(0.01)
"""
    cart = program("pass", run=run)
    cart.until("here", 2)
    cart.process.send_signal(INT)
    assert cart.end() == -INT, cart.errors
    assert "no control loop starts: SIGINT is ending the program" in cart.errors
    last = {line.split()[0]: line for line in cart.lines if line != "here"}
    assert last == {"right": "right stop", "left": "left stop"}, cart.lines[-9:]


#: A thread that starts one run on the robot after the other, beside a control loop on it.
RUNS_AGAIN = """
import numpy as np
from rlmesh.adapters import ACTION_JOINT_VEL, Action, Actuator, ModelSpec
moves = Action(Actuator(ACTION_JOINT_VEL, dim=1, labels=["axle"], unit=1, part="left"))
class Turn(rlmesh.numpy.Model):
    spec = ModelSpec({}, moves)
    native_chunk = 10
    def predict_chunk(self, observation, horizon):
        return np.ones((10, 1), np.float32)
clock = rlmesh.Clock.wall(tick_hz=50, replan_every=5)
def again_and_again():
    while True:
        try:
            Turn().run(f"{sys.argv[1]}/cart", clock=clock, mode="shadow", duration=LASTS)
            say("run over")
        except (Exception, KeyboardInterrupt) as error:
            say("run", type(error).__name__)
def beside():
    loop = threading.Thread(target=main); loop.start()
    while turns < 10: time.sleep(0.001)
    threading.Thread(target=again_and_again).start()
    return loop
"""


@pytest.mark.parametrize("what", ["loop", "run"])
@pytest.mark.parametrize("begins", ["before", "after"])
@pytest.mark.parametrize(
    "waits",
    [
        *("asyncio.run(sleeps_long())", "waiting.set(); time.sleep(5)", "waits()"),
        "waiting.set(); rlmesh.EnvServer(Env(), ':0').serve()",
    ],
    ids=["asyncio.run", "one sleep", "short sleeps", "a serve"],
)
@pytest.mark.parametrize(
    "then", ["returns", "goes on", "starts anew", "returns, beside a library"]
)
def test_a_caught_ctrl_c_ends_what_began_before_it_and_nothing_else(
    program: Callable[..., Program], waits: str, what: str, begins: str, then: str
) -> None:
    start = "threading.Thread(target=drives, args=('first',)).start()"
    begin = {
        "before": f"{start}; driving.wait()",
        "after": f"threading.Timer(0.3, lambda: {start}).start()",
    }[begins]
    does = {
        "returns": "pass",
        "returns, beside a library": "pass",
        "goes on": "over.wait(20); say('main goes on')",
        "starts anew": "threading.Thread(target=drives, args=('new',)).start(); anew.wait(20)",
    }[then]
    run = f"""
van = rlmesh.numpy.Robot("van", session=sys.argv[1])
van.add("wheel", WHEEL)
driving, over, anew = [threading.Event() for _ in range(3)]
main = threading.main_thread()
async def sleeps_long(): waiting.set(); await asyncio.sleep(60)
looks, told = rlmesh._control._Signals._heed_the_note, []
def look(*args, **how):
    # `asyncio.run` puts a handler over what notes a Ctrl-C, until the next look.
    first = driving.is_set() and waiting.is_set() and not told
    looks(*args, **how)
    if first: told.append(1); say("here")
rlmesh._control._Signals._heed_the_note = look
def goes_on(name, steps=[]):
    {{"first": driving, "new": anew}}[name].set()
    if name == "new" and not main.is_alive(): steps.append(1)
    return len(steps) > 10
def loop(name):
    robot = {{"first": van, "new": cart}}[name]
    with robot.control({{part: lambda: None for part in robots[name]}}) as ticks:
        for _ in ticks:
            if goes_on(name): break
robots = {{"first": ["wheel"], "new": ["left", "right"]}}
class Steps(rlmesh.RunHooks):
    def __init__(self, name): self.name = name
    def on_step(self, event):
        if goes_on(self.name): raise rlmesh.StopRun
def run(name):
    Turn().run(f"{{sys.argv[1]}}/cart", clock=clock, mode="shadow", hooks=Steps(name))
def drives(name):
    try: {what}(name); say(name, "went on")
    except KeyboardInterrupt: say(name, "ended")
    over.set()
van.connect(); cart.connect().arm()
if {"library" in then}:
    # A native handler that calls the one from before it, as those of drivers do.
    import faulthandler
    faulthandler.register(signal.SIGINT, file=open(os.devnull, "w"), chain=True, all_threads=False)
{begin}
try: {waits}
except KeyboardInterrupt:
    say("caught"); {does}
"""
    setup = RUNS_AGAIN.replace("LASTS", "60") + SWALLOWS
    cart = program("pass", setup=setup, run=run)
    cart.until("here")
    cart.process.send_signal(INT)
    assert cart.end() == 0, cart.errors
    said = {"goes on": ["main goes on"], "starts anew": ["new went on"]}.get(then, [])
    lines = [line for line in cart.lines if line != "here"]
    assert sorted(lines) == sorted(["caught", "first ended", *said])


#: Each of the two ways by which a Ctrl-C reaches a loop in another thread, by itself.
ONE_WAY = {
    "the serve's handler": """
rlmesh._control.note_interrupts = lambda: None
comes_first = rlmesh._control._Signals.comes_first
def late(signals, *args):
    # As what the loop asked of the main thread does, once Python has chosen the serve's handler.
    signals._install()
    return comes_first(signals, *args)
rlmesh._control._Signals.comes_first = late
""",
    "the note": "rlmesh._control._Signals.comes_first = lambda *_: False",
}


@pytest.mark.parametrize("way", ONE_WAY)
def test_a_ctrl_c_during_a_serve_ends_a_loop_that_began_after_it(
    program: Callable[..., Program], way: str
) -> None:
    run = """
def loop():
    try:
        with cart.control({"right": lambda: None, "left": lambda: None}) as ticks:
            for tick, _ in enumerate(ticks):
                if tick == 30: say("here")
    except KeyboardInterrupt: say("ended")
cart.connect().arm()
threading.Timer(0.3, loop).start()
try: rlmesh.EnvServer(Env(), ":0").serve()
except KeyboardInterrupt: say("served")
"""
    cart = program("pass", setup=SWALLOWS + ONE_WAY[way], run=run)
    cart.until("here")
    cart.process.send_signal(INT)
    assert cart.end() == 0, cart.errors
    assert sorted(cart.lines) == ["ended", "here", "served"]


#: As Qt's event loop: no signal ends it, and Python runs nothing meanwhile.
ONE_NATIVE_CALL = """
import ctypes
native, other = ctypes.CDLL(None), ctypes.c_ulong()
endless = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)(lambda _: threading.Event().wait())
def exec_():
    native.pthread_create(ctypes.byref(other), None, endless, None)
    native.pthread_join(other, None)
"""


@pytest.mark.parametrize("sent", [INT, TERM], ids=["SIGINT", "SIGTERM"])
@pytest.mark.parametrize("waits", ["exec_()", "waits()", "main()"])
def test_a_ctrl_c_with_its_default_action_ends_the_program_once_the_parts_are_safe(
    program: Callable[..., Program], waits: str, sent: signal.Signals
) -> None:
    start = "" if waits == "main()" else "threading.Thread(target=main).start(); "
    run = f"signal.signal(signal.SIGINT, signal.SIG_DFL); {start}{waits}"
    cart = program("say('here')", setup=SWALLOWS + ONE_NATIVE_CALL, run=run)
    cart.until("here")
    cart.process.send_signal(sent)
    assert cart.end() in (-sent, 128 + sent), cart.errors
    stops = [line for line in cart.lines if line.endswith((" turn", " stop"))]
    assert stops[-2:] == STOPPED, cart.lines[-6:]


def test_a_sigterm_ends_a_program_whose_own_ctrl_c_handler_ends_nothing(
    program: Callable[..., Program],
) -> None:
    run = """
signal.signal(signal.SIGINT, lambda *_: say("own"))
threading.Thread(target=main).start(); asyncio.run(asyncio.sleep(3600))
"""
    cart = program("say('here')", run=run)
    cart.until("here")
    cart.process.send_signal(TERM)
    assert cart.end() in (-TERM, 128 + TERM), cart.errors
    stops = [line for line in cart.lines if line.endswith((" turn", " stop"))]
    assert stops[-2:] == STOPPED, cart.lines[-6:]


@pytest.mark.parametrize("sent", [INT, TERM, None], ids=str)
@pytest.mark.parametrize(
    "waits",
    [
        "time.sleep(30)",
        # Up to Python 3.12 this marks the thread as over, though it runs on.
        "loop.join()",
        "[t.join() for t in threading.enumerate() if not t.daemon and t is not me]",
    ],
    ids=["sleeps", "joins the loop", "joins the guard"],
)
def test_a_write_of_a_daemons_loop_that_lands_as_the_program_ends_is_stopped(
    program: Callable[..., Program], sent: signal.Signals | None, waits: str
) -> None:
    setup = """
rlmesh._control._LIMIT_S = 30
stopped = threading.Event()
def STOPPING(name): name == "left" and stopped.set()
"""
    ending = """
up.set(); say("here"); stopped.wait(); threading.main_thread().join()
time.sleep(0.3); l.turn(3.0); say("landed"); turns = -10**9
"""
    kill = f"threading.Timer(0.2, os.kill, (os.getpid(), {int(sent or 0)})).start()"
    ends = f"{kill}; {waits}" if sent else "pass"
    run = f"""
threading.excepthook = lambda _: None
up, me = threading.Event(), threading.main_thread()
loop = threading.Thread(target=main, daemon=True); loop.start(); up.wait()
try: {ends}
except KeyboardInterrupt: pass
"""
    cart = program(ending, setup=setup, run=run)
    cart.end()
    after = cart.lines[cart.lines.index("landed") :]
    assert after.count("left stop") == 1, (cart.lines[-9:], cart.errors)


def test_a_loop_drives_on_when_the_programs_own_handler_interrupts_a_join_of_it(
    program: Callable[..., Program],
) -> None:
    run = """
class Cut(Exception): pass
def cuts(*_): raise Cut
signal.signal(signal.SIGINT, cuts); up = threading.Event()
loop = threading.Thread(target=main); loop.start(); up.wait()
threading.Timer(0.2, os.kill, (os.getpid(), signal.SIGINT)).start()
try: loop.join()
except Cut: say("cut")
time.sleep(0.5); before = turns; time.sleep(0.5); say("went on", turns > before); os.kill(os.getpid(), signal.SIGTERM)
"""
    cart = program("up.set()", run=run)
    cart.end()
    said = [line for line in cart.lines if line.startswith(("cut", "went"))]
    assert said == ["cut", "went on True"], cart.lines[-9:]


def test_one_ctrl_c_ends_a_run_that_is_set_up_beside_one_in_the_main_thread(
    program: Callable[..., Program],
) -> None:
    run = """
class Presses(rlmesh.RunHooks):
    def on_run_start(self, _): os.kill(os.getpid(), signal.SIGINT)
class Drives(rlmesh.RunHooks):
    def on_step(self, event): driving.set()
def run(name, hooks):
    try: Turn().run(f"{sys.argv[1]}/cart", clock=clock, mode="shadow", hooks=hooks)
    except KeyboardInterrupt: say(name, "ended")
driving = threading.Event(); cart.connect().arm()
def second(): driving.wait(); run("second", Presses())
other = threading.Thread(target=second); other.start()
run("first", Drives())
"""
    cart = program("pass", setup=RUNS_AGAIN.replace("LASTS", "60"), run=run)
    assert cart.end() in (0, 1, -INT), cart.errors
    assert sorted(cart.lines) == ["first ended", "second ended"], cart.errors


def test_a_run_in_a_daemon_thread_gives_the_robot_back_after_a_caught_ctrl_c(
    program: Callable[..., Program],
) -> None:
    run = """
# Its look comes only every so often: here never before the program has returned.
look = rlmesh._control._Signals.look_of_a_run
def late(signals):
    looks = look(signals)
    def later(*args):
        if threading.main_thread().is_alive(): looks(*args)
    return later
rlmesh._control._Signals.look_of_a_run = late
driving = threading.Event()
class Drives(rlmesh.RunHooks):
    def on_step(self, event): driving.set()
def run():
    try: Turn().run(f"{sys.argv[1]}/cart", clock=clock, mode="shadow", hooks=Drives())
    except BaseException as error: say("run", type(error).__name__)
cart.connect().arm(); threading.Thread(target=run, daemon=True).start(); driving.wait()
waited = rlmesh._control.wait_for_the_robots
def told(limit, stops=None):
    say("stops it" if stops is not None else "waits"); return waited(limit, stops)
rlmesh._control.wait_for_the_robots = told
signal.signal(signal.SIGINT, signal.default_int_handler)  # Over the run's own.
rlmesh._control.note_interrupts()
try: os.kill(os.getpid(), signal.SIGINT); time.sleep(5)
except KeyboardInterrupt: say("caught")
"""
    cart = program("pass", setup=RUNS_AGAIN.replace("LASTS", "60"), run=run)
    assert cart.end() == 0, cart.errors
    assert "stops it" in cart.lines[cart.lines.index("caught") :], cart.lines


def test_a_native_handler_of_a_library_still_hears_a_ctrl_c_once_a_loop_has_run(
    program: Callable[..., Program], tmp_path: Path
) -> None:
    heard = tmp_path / "heard"
    run = f"""
import faulthandler
faulthandler.register(signal.SIGINT, file=open({str(heard)!r}, "w"), chain=True, all_threads=False)
loop = threading.Thread(target=main); loop.start(); loop.join(); say("here")
try: time.sleep(60)
except KeyboardInterrupt: say("caught")
"""
    cart = program("break", run=run)
    cart.until("here")
    assert not heard.read_text()
    cart.process.send_signal(INT)
    assert cart.end() == 0, cart.errors
    assert cart.lines[-1] == "caught"
    assert "most recent call first" in heard.read_text()


def test_a_ctrl_c_that_a_run_had_first_wakes_the_main_thread_from_one_long_call(
    program: Callable[..., Program],
) -> None:
    run = """
class Drives(rlmesh.RunHooks):
    def on_step(self, event): driving.set()
def run():
    try: Turn().run(f"{sys.argv[1]}/cart", clock=clock, mode="shadow", hooks=Drives())
    except KeyboardInterrupt: say("ended")
driving = threading.Event()
cart.connect().arm(); threading.Thread(target=run).start(); driving.wait()
# So that the system gives it to another thread, as it now and then does anyway.
signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGINT]); say("here")
try: time.sleep(3600)
except KeyboardInterrupt: say("caught")
"""
    cart = program("pass", setup=RUNS_AGAIN.replace("LASTS", "60"), run=run)
    cart.until("here")
    cart.process.send_signal(INT)
    assert cart.end() == 0, cart.errors
    assert sorted(cart.lines) == ["caught", "ended", "here"]


@pytest.mark.parametrize("what", ["run", "loop"])
def test_what_begins_after_a_caught_ctrl_c_goes_on_when_the_main_thread_returns(
    program: Callable[..., Program], what: str
) -> None:
    run = f"""
safe = {{"right": lambda: None, "left": lambda: None}}
first, second = threading.Event(), threading.Event()
def ended():
    with cart.control(safe) as ticks:
        for _ in ticks: first.set()
class Outlives(rlmesh.RunHooks):
    def on_step(self, event):
        global turns
        second.set(); threading.main_thread().join(); turns += 1
        if turns > 5: raise rlmesh.StopRun
def run():
    Turn().run(f"{{sys.argv[1]}}/cart", clock=clock, mode="shadow", hooks=Outlives()); say("went on")
def loop():
    with cart.control(safe) as ticks:
        for tick, _ in enumerate(ticks):
            second.set(); threading.main_thread().join()
            if tick > 20: break
    say("went on")
threading.excepthook = lambda error: None
cart.connect().arm(); before = threading.Thread(target=ended); before.start(); first.wait()
try: os.kill(os.getpid(), signal.SIGINT); time.sleep(30)
except KeyboardInterrupt: say("caught")
before.join(); threading.Thread(target={what}).start(); second.wait()
"""
    cart = program("pass", setup=RUNS_AGAIN.replace("LASTS", "60"), run=run)
    assert cart.end() == 0, cart.errors
    assert cart.lines[-2:] == ["caught", "went on"], cart.errors


@pytest.mark.parametrize("lasts", [0.05, 60], ids=["between two runs", "in a run"])
@pytest.mark.parametrize("sent", [TERM, HUP, INT], ids=lambda sent: sent.name)
def test_no_run_on_a_robot_goes_on_or_starts_once_a_signal_ends_the_program(
    program: Callable[..., Program], sent: signal.Signals, lasts: float
) -> None:
    setup = RUNS_AGAIN.replace("LASTS", str(lasts))
    run = "beside()\nsay('ready')\nwhile True: time.sleep(0.01)"
    cart = program("pass", setup=setup, run=run)
    if lasts < 1:
        cart.until("run over", 2)
    else:
        cart.until("ready")
    cart.process.send_signal(sent)
    assert cart.end() in (128 + sent, -sent), cart.errors


@pytest.mark.parametrize("own", [True, False], ids=["its own handler", "it catches it"])
def test_a_run_on_a_robot_starts_again_where_the_program_goes_on_after_a_signal(
    program: Callable[..., Program], own: bool
) -> None:
    setup = RUNS_AGAIN.replace("LASTS", "0.05").replace(
        "while True:", "for _ in range(2):"
    )
    heeded = "signal.signal(signal.SIGTERM, lambda *_: got.set())" if own else "pass"
    sent = "SIGTERM" if own else "SIGINT"
    run = f"""
got, ran = threading.Event(), threading.Event()
{heeded}
def drives():
    l, r = Motor("left"), Motor("right")
    with cart.control({{"right": r.stop, "left": l.stop}}) as ticks:
        for commands in ticks:
            play(commands, {{"left": l, "right": r}})
            if ran.is_set(): break
threading.excepthook = lambda error: None
cart.connect().arm()
loop = threading.Thread(target=drives); loop.start()
while turns < 10: time.sleep(0.001)
try:
    os.kill(os.getpid(), signal.{sent})
    while not got.wait(0.01): pass
except KeyboardInterrupt:
    say("caught"); loop.join()
    loop = threading.Thread(target=drives); loop.start()
runs = threading.Thread(target=again_and_again); runs.start(); runs.join()
ran.set(); loop.join()
"""
    cart = program("pass", setup=setup, run=run)
    assert cart.end() == 0, cart.errors
    assert cart.lines.count("run over") == 2, cart.lines[-9:]


#: A loop in a second thread that is away in its driver, and safe functions that take a while.
#: The first of them sends ``SENT`` to the program itself.
AWAY = """
away, sent = threading.Event(), []
def STOPPING(name):
    if not sent:
        sent.append(name)
        for each in SENT:
            os.kill(os.getpid(), each)
    time.sleep(0.05); say(name, "stopped")
def loop():
    l, r = Motor("left"), Motor("right")
    with cart.control({"right": r.stop, "left": l.stop}) as ticks:
        for commands in ticks:
            play(commands, {"left": l, "right": r})
            if turns >= 10:
                away.set()
                UNTIL
def start():
    cart.connect().arm()
    threading.Thread(target=loop, daemon=True).start(); away.wait()
"""
IN_ANOTHER_BLOCK = """
van = rlmesh.numpy.Robot("van", session=sys.argv[1])
van.add("wheel", WHEEL)
with van.connect(), van.control({"wheel": lambda: None}) as own:
    next(own); start(); cart.close()
    while True: time.sleep(0.01)
"""


@pytest.mark.parametrize("sent", [(INT,), (TERM,), (INT, TERM)], ids=str)
@pytest.mark.parametrize(
    ("until", "take"),
    [
        ("threading.Event().wait()", ""),
        ("while True: left.publish([0.0]); time.sleep(0.001)", ""),
        # The guard looks ten times a second, and takes them from Python's handler.
        ("while True: left.publish([0.0]); time.sleep(0.001)", "lambda signum: None"),
    ],
    ids=["the loop hangs", "the loop comes back", "before the guard has looked"],
)
@pytest.mark.parametrize(
    "run",
    [
        "start()\ntry: cart.close()\nexcept KeyboardInterrupt: say('caught')",
        IN_ANOTHER_BLOCK,
    ],
    ids=["alone", "in a block of its own"],
)
def test_a_signal_cuts_no_stop_short_while_the_robot_is_closed(
    program: Callable[..., Program],
    run: str,
    until: str,
    take: str,
    sent: tuple[signal.Signals, ...],
) -> None:
    names = f"({', '.join(f'signal.{each.name}' for each in sent)},)"
    if TERM in sent:
        run += "\nwhile True: time.sleep(0.01)"
    setup = AWAY.replace("SENT", names).replace("UNTIL", until)
    setup += "threading.excepthook = lambda error: None\n"
    if take:
        setup += f"import rlmesh._control; rlmesh._control.take_signal = {take}\n"
    cart = program("pass", setup=setup, run=run)
    status = cart.end()
    stopped = ["right stop", "right stopped", "left stop", "left stopped"]
    assert cart.after_the_last_turn()[:4] == stopped, cart.errors
    if sent == (INT,):
        assert status == (0 if "caught" in cart.lines else -INT), cart.errors
    else:
        assert status in (128 + TERM, -TERM), cart.errors


#: A loop whose write to "left" hangs until the robot is closed, lands then, and hangs again.
HANGS_TWICE = """
WHEEL["hold_max_ms"] = 100
lands, landed, stopped, ends = [threading.Event() for _ in range(4)]
away = threading.Event()
def STOPPING(name):
    if name == "left" and landed.is_set(): stopped.set()
def loop():
    l, r = Motor("left"), Motor("right")
    with cart.control({"right": r.stop, "left": l.stop}) as ticks:
        for commands in ticks:
            play(commands, {"left": l, "right": r})
            if turns >= 10:
                away.set(); lands.wait(); l.turn(3.0); landed.set(); ends.wait()
"""


@pytest.mark.parametrize(
    ("daemon", "then"),
    [
        (False, "stopped.wait(); ends.set()"),
        (True, "stopped.wait(); ends.set()"),
        (True, "say('main ends')"),
    ],
    ids=["an ordinary thread", "a daemon", "a daemon, and the program ends"],
)
def test_what_a_loop_that_hangs_does_after_the_robot_was_closed_is_stopped_too(
    program: Callable[..., Program], daemon: bool, then: str
) -> None:
    run = f"""
cart.connect().arm()
threading.Thread(target=loop, daemon={daemon}).start()
away.wait(); cart.close(); lands.set(); landed.wait()
{then}
"""
    cart = program("pass", setup=HANGS_TWICE, run=run)
    cart.hung = True
    assert cart.end() == 0, cart.errors
    assert "left stop" in cart.after_the_last_turn(), cart.lines[-9:]


@pytest.mark.parametrize("at", ["before", "in"])
def test_a_sigterm_around_the_robots_close_ends_the_program_as_it_returns(
    program: Callable[..., Program], at: str
) -> None:
    run = f"""
sent = threading.Event()
def STOPPING(name):
    if {at!r} == "in" and not sent.is_set():
        sent.set(); os.kill(os.getpid(), signal.SIGTERM)
cart.connect().arm()
threading.Thread(target=main_again).start()
with Motor("grip"):
    while turns < 10: time.sleep(0.001)
    if {at!r} == "before": os.kill(os.getpid(), signal.SIGTERM)
    cart.close()
    for step in range(50): time.sleep(0.01)
    say("goes on")
"""
    setup = """
def main_again():
    l, r = Motor("left"), Motor("right")
    with cart.control({"right": r.stop, "left": l.stop}) as ticks:
        for commands in ticks: play(commands, {"left": l, "right": r})
threading.excepthook = lambda error: None
"""
    cart = program("pass", setup=setup, run=run)
    assert cart.end() == 143, cart.errors
    assert "goes on" not in cart.lines and "grip closed" in cart.lines


def test_the_robot_is_closed_once_the_stops_that_a_signal_began_are_done(
    program: Callable[..., Program],
) -> None:
    setup = """
stopping = threading.Event()
def STOPPING(name): stopping.set(); time.sleep(0.05); say(name, "stopped")
def close():
    stopping.wait(); cart.close(); say("is closed")
"""
    run = """
closing = threading.Thread(target=close); closing.start()
threading.Thread(target=main).start()
while True: time.sleep(0.01)
"""
    ending = "os.kill(os.getpid(), signal.SIGTERM); turns = -10**9"
    cart = program(ending, setup=setup, run=run)
    assert cart.end() == 143, cart.errors
    before = cart.lines[: cart.lines.index("is closed")]
    # The loop closes the robot too, and then its drivers.
    before = [line for line in before if not line.endswith(" closed")]
    last = {line.split()[0]: line for line in before}
    assert last == {"right": "right stopped", "left": "left stopped"}, cart.lines[-9:]


#: ``SENT`` while the first part stops, in a program that heeds only a Ctrl-C or a part that failed.
HEEDS_LITTLE = """
sent = []
def STOPPING(name):
    if not sent:
        sent.append(name)
        for each in SENT:
            os.kill(os.getpid(), each)
    assert not FAILS
def drive():
    global turns
    l, r = Motor("left"), Motor("right")
    with cart.control({"right": r.stop, "left": l.stop}) as ticks:
        for commands in ticks:
            play(commands, {"left": l, "right": r})
            if turns >= 10: break
"""
AGAIN = """
cart.connect().arm()
try: drive()
except (KeyboardInterrupt, rlmesh.UnsafeError) as error: say("caught", type(error).__name__)
sent.append("no more"); turns = 0
STOPPING = lambda name: None
cart.clear_estop(); cart.disarm(); cart.arm()
drive(); say("drove again")
"""


@pytest.mark.parametrize("fails", [False, True], ids=["they stop", "one fails"])
@pytest.mark.parametrize(
    "sent", [(TERM,), (TERM, INT), (INT, TERM), (HUP, INT)], ids=str
)
def test_a_program_that_catches_something_else_still_ends_by_a_sigterm(
    program: Callable[..., Program], sent: tuple[signal.Signals, ...], fails: bool
) -> None:
    names = f"({', '.join(f'signal.{each.name}' for each in sent)},)"
    setup = HEEDS_LITTLE.replace("SENT", names)
    cart = program("pass", setup=setup.replace("FAILS", str(fails)), run=AGAIN)
    status = cart.end()
    assert "drove again" not in cart.lines
    assert status == 128 + (HUP if HUP in sent else TERM), cart.errors
    assert ("caught UnsafeError" in cart.lines) == fails


def test_a_ctrl_c_that_an_unsafe_part_hid_comes_out_of_the_next_block(
    program: Callable[..., Program],
) -> None:
    setup = HEEDS_LITTLE.replace("SENT", "(signal.SIGINT,)").replace("FAILS", "True")
    cart = program("pass", setup=setup, run=AGAIN)
    assert cart.end() == -INT, cart.errors
    assert "drove again" not in cart.lines


def test_a_ctrl_c_as_a_part_fails_again_does_not_hide_the_part(
    program: Callable[..., Program],
) -> None:
    setup = HEEDS_LITTLE.replace("SENT", "()").replace("FAILS", "(name == 'right')")
    run = """
cart.connect().arm()
try: drive()
except rlmesh.UnsafeError: STOPPED_BEFORE = STOPPING
def STOPPING(name):
    os.kill(os.getpid(), signal.SIGINT); STOPPED_BEFORE(name)
try: drive()
except KeyboardInterrupt: say("interrupted")
except rlmesh.UnsafeError as error: say(type(error.__cause__).__name__, error)
"""
    cart = program("pass", setup=setup, run=run)
    assert cart.end() == 0, cart.errors
    assert cart.lines[-1].startswith("KeyboardInterrupt right may still be moving")


def test_a_second_ctrl_c_cuts_no_stop_short_of_a_block_that_did_not_start(
    program: Callable[..., Program],
) -> None:
    run = INTERRUPTED_AS_IT_ENTERS.replace("BEFORE", "drive_without").replace(
        "assert not closed.is_set()",
        "name == 'right' and os.kill(os.getpid(), signal.SIGINT); say(name, 'stopped')",
    )
    run = run.replace(
        "threading.Thread.start = start_and_interrupt",
        """
    from rlmesh._control import _signals
    take, taken = _signals.take, []
    def interrupted_first(control):
        if not taken:
            taken.append(control); raise KeyboardInterrupt
        take(control)
    _signals.take = interrupted_first""",
    )
    cart = program("pass", run=run)
    assert cart.end() == 0, cart.errors
    after = [line for line in cart.after_the_last_turn() if line.endswith("stopped")]
    assert after == ["right stopped", "left stopped"], cart.lines[-6:]


def test_a_sigterm_ends_the_program_though_the_part_fails_again_and_again(
    program: Callable[..., Program],
) -> None:
    setup = HEEDS_LITTLE.replace("SENT", "(signal.SIGTERM,)").replace("FAILS", "True")
    run = """
cart.connect().arm()
for _ in range(3):
    try: drive()
    except rlmesh.UnsafeError: say("caught")
STOPPING = lambda name: None
drive()
"""
    cart = program("pass", setup=setup, run=run)
    assert cart.end() == 143, cart.errors
    assert cart.lines.count("caught") == 3


@pytest.mark.parametrize("fails", [False, True], ids=["they stop", "one fails"])
def test_a_ctrl_c_during_the_stops_hides_no_sigterm_that_kept_a_block_from_starting(
    program: Callable[..., Program], fails: bool
) -> None:
    run = INTERRUPTED_AS_IT_ENTERS.replace("BEFORE", "drive_without")
    run = run.replace("signal.SIGINT", "signal.SIGTERM").replace(
        "assert not closed.is_set()",
        f"os.kill(os.getpid(), signal.SIGINT); assert not {fails}",
    )
    cart = program("pass", run=run)
    status = cart.end()
    said = cart.after_the_last_turn()
    assert "interrupted" not in said
    if fails:
        # The program heeds the part that is not safe, and ends by itself.
        # The block tries it as it begins, before the SIGTERM comes.
        assert any(line.startswith("KeyboardInterrupt right may") for line in said)
    else:
        assert status == 143, cart.errors


def test_a_handler_that_closes_robots_does_all_of_it_though_a_sigterm_waits(
    program: Callable[..., Program],
) -> None:
    setup = HEEDS_LITTLE.replace("SENT", "(signal.SIGTERM, signal.SIGINT)")
    setup = setup.replace("FAILS", "False")
    run = """
van = rlmesh.numpy.Robot("van", session=sys.argv[1])
van.add("wheel", WHEEL)
def closes(signum, frame):
    cart.close(); say("cart closed"); van.close(); say("van closed")
signal.signal(signal.SIGINT, closes)
van.connect(); cart.connect().arm()
drive()
say("goes on")
"""
    cart = program("pass", setup=setup, run=run)
    assert cart.end() == 143, cart.errors
    assert cart.after_the_last_turn() == [*STOPPED, "cart closed", "van closed"]


@pytest.mark.parametrize("threads", [True, False], ids=["", "no thread to be had"])
def test_a_safe_function_may_close_the_robot(
    program: Callable[..., Program], threads: bool
) -> None:
    setup = f"""
def STOPPING(name): cart.close()
start = threading.Thread.start
def starts(thread):
    if thread.name.startswith("rlmesh-safe-") and not {threads}:
        raise RuntimeError("can't start new thread")
    start(thread)
threading.Thread.start = starts
"""
    cart = program("break", setup=setup)
    assert cart.end() == 0, cart.errors
    assert cart.after_the_last_turn()[:2] == STOPPED
