"""An exit or a Ctrl-C raised in a user's code reaches the program as itself."""

from __future__ import annotations

import _thread
import contextlib
import enum
import functools
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Callable
from typing import Any, ClassVar, cast

import gymnasium as gym
import numpy as np
import pytest
import rlmesh
import rlmesh.adapters as adapt
import rlmesh.numpy
import rlmesh.spaces

ZERO = np.zeros(1, np.float32)
TURN = {"q": np.array([0, 0, 0, 1], np.float32)}
ACTION = adapt.Action(adapt.Actuator(adapt.ACTION_JOINT_POS, dim=1))
TAGS = adapt.EnvTags(
    observation={"q": adapt.StateTag(adapt.EEF_ROT, encoding="quat_xyzw")},
    action=ACTION,
)


class Ends(BaseException):
    """What a program may define for itself."""


class Raises:
    """Raises ``error`` in the one ``place`` that a test names."""

    place: ClassVar[str] = ""
    error: ClassVar[BaseException] = Ends()

    @classmethod
    def at(cls, place: str) -> None:
        if place == cls.place:
            raise cls.error

    @classmethod
    def once_at(cls, place: str) -> None:
        if place == cls.place:
            cls.place = ""
            raise cls.error


class Number:
    def __init__(self, place: str) -> None:
        self.place = place

    def __float__(self) -> float:
        Raises.at(self.place)
        return 0.0


class Env(gym.Env[Any, Any]):
    observation_space = gym.spaces.Dict({"q": gym.spaces.Box(-1, 1, (4,), np.float32)})
    action_space = gym.spaces.Box(-1, 1, (1,), np.float32)

    def reset(self, **_: Any) -> tuple[Any, dict[str, Any]]:
        Raises.at("reset")
        return TURN, {}

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        Raises.at("step")
        seen = {"q": [0, 0, 0, Number("an observation")]}
        return seen, 0.0, True, False, {}

    def close(self) -> None:
        Raises.at("close")


class Model(rlmesh.numpy.Model):
    def predict(self, observation: Any) -> Any:
        Raises.at("predict")
        return [Number("an action")]

    def on_episode_end(self, *_: Any) -> None:
        Raises.at("on_episode_end")


class Chunks(Model):
    def predict_chunk(self, observation: Any) -> Any:
        Raises.at("predict_chunk")
        return [[Number("a chunk")], [0.0]]


class Prepares(Model):
    def preprocess(self, observation: Any, *_: Any) -> Any:
        Raises.at("preprocess")
        return observation


def _raises_at(place: str, value: Any) -> Any:
    Raises.at(place)
    return value


def _checked_where() -> str:
    main = threading.current_thread() is threading.main_thread()
    return "the first check of an encoding" if main else "its check on a route"


class Adapted(Model):
    spec = adapt.ModelSpec(
        {
            "c": adapt.Custom(lambda _: _raises_at("a custom input", ZERO)),
            "r": adapt.State(
                adapt.EEF_ROT,
                encoding=adapt.CustomEncoding(
                    base="quat_xyzw",
                    from_base=lambda turn: _raises_at("a custom encoding", turn),
                ),
            ),
        },
        adapt.Action(
            adapt.Actuator(adapt.ACTION_JOINT_POS, dim=1),
        ),
    )


class Checked(Model):
    spec = adapt.ModelSpec(
        {
            "r": adapt.State(
                adapt.EEF_ROT,
                encoding=adapt.CustomEncoding(
                    base="quat_xyzw",
                    from_base=lambda turn: turn,
                    to_base=lambda turn: _raises_at(_checked_where(), turn),
                ),
            ),
        },
        ACTION,
    )


class Asks(Model):
    spec = rlmesh.NO_ADAPTER

    def __init__(self) -> None:
        super().__init__()
        self.inner = rlmesh.numpy.Model(
            lambda _: ZERO,
            spec=Adapted.spec,
            on_episode_end=lambda *_: Raises.at("on_episode_end"),
        )

    def predict(self, observation: Any) -> Any:
        return self.inner.predict(observation)


class Hooks(rlmesh.RunHooks):
    def on_step(self, event: rlmesh.StepEvent) -> None:
        Raises.at("a hook")

    def on_run_end(self, result: rlmesh.RunResult) -> None:
        Raises.at("on_run_end")


PLACES: dict[str, type[Model]] = {
    **dict.fromkeys(
        ["reset", "step", "close", "an observation", "a hook", "on_run_end"], Model
    ),
    **dict.fromkeys(["predict", "an action", "on_episode_end"], Model),
    **dict.fromkeys(["predict_chunk", "a chunk"], Chunks),
    "preprocess": Prepares,
    **dict.fromkeys(["a custom input", "a custom encoding"], Adapted),
    **dict.fromkeys(
        ["the first check of an encoding", "its check on a route"], Checked
    ),
}


def _env(model: type[Model]) -> Any:
    return adapt.tag(Env(), TAGS) if hasattr(model, "spec") and model.spec else Env()


def _run(model: type[Model], env: Any) -> None:
    clock = rlmesh.Clock.stepped(replan_every=2 if model is Chunks else 1)
    model().run(env, episodes=1, clock=clock, hooks=Hooks(), close_env=True)


def _bind(model: type[Model], env: Any) -> None:
    every = 2 if model is Chunks else 1
    with model().bind(env, replan_every=every, hooks=Hooks(), close_env=True) as bound:
        bound.reset()
        bound.step()


@pytest.mark.filterwarnings("ignore:the results are kept")
@pytest.mark.parametrize("drive", [_run, _bind])
@pytest.mark.parametrize(
    "error", [SystemExit(7), KeyboardInterrupt(), Ends()], ids=repr
)
@pytest.mark.parametrize("place", PLACES)
def test_what_ends_the_program_comes_out_as_itself(
    place: str,
    error: BaseException,
    drive: Callable[[type[Model], Any], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = PLACES[place]
    env = _env(model)
    monkeypatch.setattr(Raises, "place", place)
    monkeypatch.setattr(Raises, "error", error)
    with pytest.raises(type(error)) as raised:
        drive(model, env)
    assert raised.value is error or raised.value.__cause__ is error


class Read(Env):
    """An env whose class and spec run code when a server reads them."""

    @property
    def unwrapped(self) -> Any:
        Raises.at("unwrapped")
        return self

    @property
    def spec(self) -> Any:
        return Spec()


class Spec:
    id = ""

    def to_json(self) -> str:
        Raises.at("a spec")
        return "{}"


@pytest.mark.parametrize("place", ["unwrapped", "a spec"])
def test_what_ends_the_program_while_a_server_is_made_comes_out(
    monkeypatch: pytest.MonkeyPatch, place: str
) -> None:
    monkeypatch.setattr(Raises, "place", place)
    with pytest.raises(Ends):
        rlmesh.EnvServer(Read(), ":0")


def _native_server() -> Any:
    from rlmesh import _rlmesh

    return _rlmesh.PyEnvServer(Env(), ":0", announce=False)


@pytest.mark.parametrize("make", [_native_server, lambda: Model().bind(Env())])
def test_an_error_goes_on_past_what_closes_as_it_is_dropped(
    make: Callable[[], Any],
) -> None:
    with pytest.raises(ValueError, match="invalid literal"):
        _ = [make(), int("no number")]


def test_an_exit_in_a_server_that_another_thread_drops_stays_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    servers = [_native_server()]
    monkeypatch.setattr(Raises, "place", "close")
    thread = threading.Thread(target=servers.clear)
    thread.start()
    thread.join()
    for _ in range(100):
        pass


SIGNALLED = """
import os, signal, sys, threading
import gymnasium as gym, rlmesh
from rlmesh import _rlmesh

place, signum = sys.argv[1], getattr(signal, sys.argv[2])
signal.signal(signal.SIGTERM, lambda *_: sys.exit(7))
closed = []

class Spec:
    id = ""
    def to_json(self):
        if place == "the start":
            os.kill(os.getpid(), signum)
        return "{}"

class Env(gym.Env):
    observation_space = action_space = gym.spaces.Discrete(2)
    spec = Spec()
    def close(self):
        closed.append(True)
        os.kill(os.getpid(), signum)

if place == "a dropped native server":
    server = _rlmesh.PyEnvServer(Env(), ":0", announce=False)
elif place == "a dropped binding":
    server = rlmesh.Model(lambda _: 0).bind(Env(), close_env=True)
else:
    server = rlmesh.EnvServer(Env(), ":0")
if place == "shutdown":
    server.shutdown()
else:
    del server
assert closed
threading.Event().wait(30)
os._exit(3)
"""


@pytest.mark.skipif(os.name != "posix", reason="needs a signal sent to itself (POSIX)")
@pytest.mark.parametrize(
    ("signum", "code"), [("SIGINT", -signal.SIGINT), ("SIGTERM", 7)]
)
@pytest.mark.parametrize(
    "place",
    [
        "the start",
        "shutdown",
        "a dropped native server",
        "a dropped server",
        "a dropped binding",
    ],
)
def test_a_signal_while_a_server_or_binding_starts_or_stops_ends_the_program(
    place: str, signum: str, code: int
) -> None:
    ran = subprocess.run(
        [sys.executable, "-c", SIGNALLED, place, signum],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert ran.returncode == code, ran.stderr


@pytest.mark.filterwarnings("ignore:the results are kept")
@pytest.mark.parametrize("place", ["step", "predict", "on_episode_end", "close"])
def test_run_routes_raises_an_exit_and_does_not_return_it(
    place: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Raises, "place", place)
    monkeypatch.setattr(Raises, "error", SystemExit(7))
    with pytest.raises(SystemExit) as raised:
        Model().run_routes([Env()], episodes=1, close_env=True)
    assert raised.value.code == 7


@pytest.mark.parametrize("place", ["a custom input", "on_episode_end"])
def test_an_exit_in_an_inner_model_ends_the_outer_ones_run(
    place: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Raises, "place", place)
    monkeypatch.setattr(Raises, "error", SystemExit(7))
    with pytest.raises(SystemExit):
        Asks().run(adapt.tag(Env(), TAGS), episodes=1)


# A foreground serve takes a SIGTERM itself and never calls the program's handler.
@pytest.mark.skipif(os.name != "posix", reason="POSIX signals")
def test_what_waits_for_a_hooks_end_comes_out_though_a_robots_loop_ends_in_that_moment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rlmesh import _control, _exit

    send, before = signal.raise_signal, signal.getsignal(signal.SIGURG)

    def with_another(signum: int) -> None:
        send(signal.SIGUSR1)
        send(signum)

    monkeypatch.setattr(signal, "raise_signal", with_another)
    programs = signal.signal(
        signal.SIGUSR1, lambda *_: _exit.raise_after_hook(Ends("late"))
    )
    try:
        with pytest.raises(Ends, match="late"):
            _control._run_handlers()  # pyright: ignore[reportPrivateUsage]
            threading.Event().wait(10)
    finally:
        signal.signal(signal.SIGUSR1, programs)
        signal.signal(signal.SIGURG, before)


PROGRAM = """
import signal, sys, threading
import gymnasium as gym, rlmesh, rlmesh.numpy

signal.signal(signal.SIGTERM, lambda *_: sys.exit(5))
how = sys.argv[1]

class Env(gym.Env):
    observation_space = action_space = gym.spaces.Discrete(2)
    def reset(self, **_):
        return 0, {}
    def step(self, action):
        if how == "an env's serve":
            sys.exit(5)
        if how == "a run":
            signal.raise_signal(signal.SIGTERM)
        return 0, 0.0, False, False, {}

served = threading.Event()
rlmesh._rlmesh.set_ready_hook(lambda ready: (address.append(ready["address"]), served.set()))
address = []

def drive(run):
    def quietly():
        served.wait()
        try:
            host, _, key = address[0].partition("#")
            run(f"{host}/{key.rpartition('/')[2] or 'env'}" if key else host)
        except Exception:
            pass
    threading.Thread(target=quietly, daemon=True).start()

model = rlmesh.numpy.Model(lambda _: 0)
if how == "a run":
    model.run(Env(), max_episode_steps=1000)
elif how == "an env's serve":
    drive(lambda env: model.run(env, max_episode_steps=1000))
    rlmesh.EnvServer(Env(), ":0/env").serve()
else:
    drive(lambda model: rlmesh.numpy.Model(model).run(Env(), max_episode_steps=1000))
    def predict(_):
        if how == "a model's serve that ends":
            signal.raise_signal(signal.SIGTERM)
            # The serve has heard of it by then, and waits only for this call.
            threading.Event().wait(0.5)
        sys.exit(5)
    rlmesh.numpy.Model(predict).serve("127.0.0.1:0", name="model")
print("goes on")
"""


@pytest.mark.skipif(os.name != "posix", reason="POSIX signals")
@pytest.mark.parametrize(
    "how", ["a run", "an env's serve", "a model's serve", "a model's serve that ends"]
)
def test_an_exit_in_a_users_code_ends_the_program_with_its_code(
    how: str,
) -> None:
    ended = subprocess.run(
        [sys.executable, "-c", PROGRAM, how], capture_output=True, text=True, timeout=60
    )
    assert (ended.returncode, ended.stdout) == (5, ""), ended.stderr


class Two(str):
    __index__ = staticmethod(functools.partial(int, 2))


class Pressed(str):
    """Its ``repr`` presses Ctrl-C and runs no line of Python, so that nobody has looked for one yet."""

    __repr__ = staticmethod(
        functools.partial(
            cast("Any", min), [Two("'pressed'")], key=_thread.interrupt_main
        )
    )


def test_a_ctrl_c_while_metadata_is_read_comes_out() -> None:
    class Described(Env):
        metadata: ClassVar[dict[str, Any]] = {Pressed("level"): 1}

    with pytest.raises(KeyboardInterrupt):
        rlmesh.EnvServer(Described(), ":0")


class Spaces(Env):
    observation_space = gym.spaces.Dict(
        {
            "box": gym.spaces.Box(-1, 1, (2,), np.float32),
            "discrete": gym.spaces.Discrete(3),
            "text": gym.spaces.Text(4),
        }
    )


def _make_and_stop() -> None:
    rlmesh.EnvServer(Spaces(), ":0").shutdown()


def _bind_and_close() -> None:
    Model().bind(Spaces()).close()


class Level(enum.Enum):
    LOW = np.float32(0.5)


class Pair(Env):
    observation_space = gym.spaces.Tuple(
        (gym.spaces.Box(-1, 1, (2,), np.float32), gym.spaces.Discrete(2))
    )
    action_space = gym.spaces.Box(-1, 1, (1,), np.float32)

    def reset(self, **_: Any) -> tuple[Any, dict[str, Any]]:
        return (np.zeros(2, np.float32), 0), {"level": Level.LOW}

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        return (np.zeros(2, np.float32), 0), 0.0, False, False, {"level": Level.LOW}


def test_a_reset_with_an_info_is_not_read_as_one_observation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # NumPy 2.2 drops a Ctrl-C that comes while it refuses what is no array.
    given: list[Any] = []
    for name in ("asarray", "array"):
        real = getattr(np, name)

        def watched(value: Any, *args: Any, real: Any = real, **options: Any) -> Any:
            given.append(value)
            return real(value, *args, **options)

        monkeypatch.setattr(np, name, watched)
    bound = Model().bind(Pair())
    bound.reset()
    bound.close()
    assert given
    assert not [value for value in given if isinstance(value, tuple)]


class Traced(np.ndarray[Any, Any]):
    """Computes its shape in Python, as a JAX array does."""

    @property
    def shape(self) -> Any:
        return super().shape


class Plans(rlmesh.numpy.Model):
    def predict_chunk(self, observation: Any) -> Any:
        return np.zeros((2, 1), np.float32).view(Traced)


class Ours(Env):
    observation_space = cast(
        "Any",
        rlmesh.spaces.Dict(
            {
                "box": rlmesh.spaces.Box(-1.0, 1.0, (2,)),
                "pair": rlmesh.spaces.Tuple((rlmesh.spaces.Discrete(3),)),
            }
        ),
    )


def _make_with_our_spaces() -> None:
    rlmesh.EnvServer(Ours(), ":0").shutdown()


def _reset_with_options() -> None:
    bound = Model().bind(Pair())
    try:
        bound.reset(options={"level": 1})
    finally:
        bound.close()


def _play_a_chunk() -> None:
    bound = Plans().bind(Pair(), replan_every=2)
    try:
        bound.reset()
        bound.step()
    finally:
        bound.close()


class Refuses(Env):
    def step(self, action: Any) -> Any:
        raise ValueError("bad seed")


def _step_that_the_env_refuses() -> None:
    server = rlmesh.EnvServer(Refuses(), ":0")
    server.start()
    try:
        remote = rlmesh.RemoteEnv(server.address)
        try:
            remote.reset()
            remote.step(np.zeros(1, np.float32))
        except rlmesh.EnvironmentException:
            pass
        finally:
            remote.close()
    finally:
        server.shutdown()


class Lazy(np.ndarray[Any, Any]):
    """Computes its shape and its dimensions in Python, as a JAX array does."""

    @property
    def shape(self) -> Any:
        Raises.once_at("a frame")
        return super().shape

    @property
    def ndim(self) -> int:
        Raises.once_at("a final observation")
        return super().ndim


class Many(gym.vector.VectorEnv[Any, Any, Any]):
    num_envs = 2
    metadata: ClassVar[dict[str, Any]] = {
        "autoreset_mode": gym.vector.AutoresetMode.SAME_STEP
    }
    render_mode = "rgb_array"
    single_observation_space = gym.spaces.Box(-1, 1, (2,), np.float32)
    single_action_space = gym.spaces.Box(-1, 1, (1,), np.float32)
    observation_space = gym.spaces.Box(-1, 1, (2, 2), np.float32)
    action_space = gym.spaces.Box(-1, 1, (2, 1), np.float32)

    def reset(self, **_: Any) -> tuple[Any, dict[str, Any]]:
        return np.zeros((2, 2), np.float32), {}

    def step(self, actions: Any) -> Any:
        finals = np.empty(2, object)
        finals[:] = [np.zeros(2, np.float32)] * 2
        done, seen = np.ones(2, bool), np.zeros((2, 2), np.float32)
        return seen, np.zeros(2), done, ~done, {"final_obs": finals.view(Lazy)}

    def render(self) -> Any:
        return (np.zeros((8, 8, 3), np.uint8).view(Lazy),) * 2


@pytest.mark.parametrize("place", ["a frame", "a final observation"])
def test_what_ends_the_program_in_a_served_vector_env_ends_the_serve(
    monkeypatch: pytest.MonkeyPatch, place: str
) -> None:
    server = rlmesh.EnvServer(Many(), ":0")
    monkeypatch.setattr(Raises, "place", place)

    def drive() -> None:
        with contextlib.suppress(Exception):
            remote = rlmesh.RemoteVectorEnv(server.address)
            remote.reset()
            remote.step([[0.0], [0.0]])
            remote.render()
        server.shutdown()

    driver = threading.Thread(target=drive)
    driver.start()
    with pytest.raises(Ends):
        server.serve()
    driver.join()


def _raise_at(line: int, use: Callable[[], None]) -> tuple[str, bool]:
    """Raises at the ``line``-th line of Python that ``use`` runs: where that is, and if it came out."""
    seen, where = 0, ""

    def trace(frame: Any, event: str, _: Any) -> Any:
        nonlocal seen, where
        seen += event == "line"
        if seen == line and not where:
            where = f"{frame.f_code.co_filename}:{frame.f_lineno}"
            sys.settrace(None)
            raise Ends
        return trace

    traced = sys.gettrace()
    sys.settrace(trace)
    try:
        use()
    except Ends:
        return where, True
    finally:
        sys.settrace(traced)
    return where, False


def lost_lines(use: Callable[[], None]) -> list[str]:
    use()  # What only a first use imports is not looked at.
    lost: list[str] = []
    for line in range(1, 10_000):
        where, came_out = _raise_at(line, use)
        if not where:
            break
        if not came_out:
            lost.append(where)
    assert line > 100
    return lost


@pytest.mark.parametrize(
    "use",
    [
        _make_and_stop,
        _make_with_our_spaces,
        _bind_and_close,
        _reset_with_options,
        _play_a_chunk,
        _step_that_the_env_refuses,
    ],
)
def test_an_exit_at_any_line_of_python_comes_out(use: Callable[[], None]) -> None:
    # In a process of its own, as one that comes in a `finally` leaves its work undone.
    tests = os.path.splitext(os.path.basename(__file__))[0]
    ran = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import {tests} as t; print(t.lost_lines(t.{use.__name__}))",
        ],
        cwd=os.path.dirname(__file__),
        capture_output=True,
        text=True,
        timeout=100,
    )
    assert (ran.returncode, ran.stdout) == (0, "[]\n"), ran.stderr


EXITS_AS_IT_ENDS = """
import sys
import gymnasium as gym, rlmesh

class Env(gym.Env):
    observation_space = action_space = gym.spaces.Discrete(2)
    def reset(self, **_): return 0, {}
    def close(self):
        print("closed", flush=True)
        sys.exit(7)

bound = rlmesh.Model(lambda _: 0).bind(Env(), close_env=True)
servers = [rlmesh.EnvServer(Env(), ":0") for _ in range(2)]
"""


def test_an_exit_in_one_envs_close_at_the_end_leaves_no_other_open() -> None:
    ran = subprocess.run(
        [sys.executable, "-c", EXITS_AS_IT_ENDS],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert ran.stdout.split() == ["closed"] * 3, ran.stderr
