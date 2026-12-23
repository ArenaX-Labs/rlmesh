"""How a program ends while threads of rlmesh run its Python code."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX threads")

PRELUDE = """
import os, signal, sys, threading, time, weakref
import gymnasium as gym, numpy as np
import rlmesh, rlmesh.adapters as adapt, rlmesh.numpy
import rlmesh._rlmesh as native
from rlmesh import _exit

class Lingers:
    # Python flushes this when it has begun to end other threads.
    closed = False
    def __init__(self, to):
        self.to = to
    def write(self, text):
        self.to.write(text)
    def flush(self):
        self.to.flush()
        if sys.is_finalizing():
            time.sleep(0.8)
sys.stdout = Lingers(sys.stdout)

inside = threading.Event()

def stay(seconds=0.4):
    # Python shuts down meanwhile, unless somebody waits for this to return.
    inside.set()
    time.sleep(seconds)

class Env(gym.Env):
    observation_space = gym.spaces.Dict({"q": gym.spaces.Box(-1, 1, (1,), np.float32)})
    action_space = gym.spaces.Box(-1, 1, (1,), np.float32)
    metadata = {"render_modes": []}
    def reset(self, *, seed=None, options=None):
        return {"q": np.zeros(1, np.float32)}, {}
    def step(self, action):
        return self.reset()[0], 0.0, False, False, {}

class Model(rlmesh.numpy.Model):
    spec = None
    def predict(self, observation):
        return np.zeros(1, np.float32)

TAGS = adapt.EnvTags(
    observation={"q": adapt.StateTag(adapt.JOINT_POS)},
    action=adapt.Action(adapt.Actuator(adapt.ACTION_JOINT_POS, dim=1)),
)

def in_a_daemon(call):
    def quietly():
        try:
            call()
        except BaseException:
            pass
    threading.Thread(target=quietly, daemon=True).start()

def run(model=None, env=None, **options):
    model, env = model or Model(), env or Env()
    in_a_daemon(lambda: model.run(env, max_episode_steps=10**9, **options))
"""

KINDS = {
    "a step": """
        class Slow(Env):
            def step(self, action):
                stay()
                return super().step(action)
        run(env=Slow())
    """,
    "a reset": """
        class Slow(Env):
            def reset(self, **kwargs):
                stay()
                return super().reset(**kwargs)
        run(env=Slow())
    """,
    "a predict": """
        class Slow(Model):
            def predict(self, observation):
                stay()
                return super().predict(observation)
        run(Slow())
    """,
    "a hook": """
        class Hooks(rlmesh.RunHooks):
            def on_step(self, event):
                stay()
        run(hooks=Hooks())
    """,
    "a warning": """
        import warnings
        warnings.simplefilter("always")
        warnings.showwarning = lambda *_args, **_kwargs: stay()
        recorder = rlmesh.Recorder()
        class Camera(Env):
            observation_space = gym.spaces.Dict(
                {"cam": gym.spaces.Box(0, 255, (16, 16, 3), np.uint8)}
            )
            def reset(self, **kwargs):
                return {"cam": np.zeros((16, 16, 3), np.uint8)}, {}
        tags = adapt.EnvTags(
            observation={"cam": adapt.ImageTag(role=adapt.IMAGE_PRIMARY)},
            action=adapt.Action(adapt.Actuator(adapt.ACTION_JOINT_POS, dim=1)),
        )
        model = rlmesh.numpy.Model(
            lambda obs: np.zeros(1, np.float32), spec=rlmesh.NO_ADAPTER
        )
        hooks = recorder.record(
            model="m", env="e", spec={"video": {"raw": ["no-such-camera"]}}
        )
        run(model, adapt.tag(Camera(), tags), hooks=hooks)
    """,
    "a custom input": """
        def custom(observation):
            stay()
            return np.zeros(1, np.float32)
        class Custom(Model):
            spec = adapt.ModelSpec(
                {"a": adapt.Custom(custom), "b": adapt.Custom(custom)},
                adapt.Action(adapt.Actuator(adapt.ACTION_JOINT_POS, dim=1)),
            )
        run(Custom(), adapt.tag(Env(), TAGS))
    """,
    "a custom encoding": """
        def custom(rotation):
            stay()
            return np.asarray(rotation)
        encoding = adapt.CustomEncoding(base="quat_xyzw", from_base=custom)
        class Custom(Model):
            spec = adapt.ModelSpec(
                {"a": adapt.State(adapt.EEF_ROT, encoding=encoding)},
                adapt.Action(adapt.Actuator(adapt.ACTION_JOINT_POS, dim=1)),
            )
        class Turned(Env):
            observation_space = gym.spaces.Dict(
                {"q": gym.spaces.Box(-1, 1, (4,), np.float32)}
            )
            def reset(self, **kwargs):
                return {"q": np.array([0, 0, 0, 1], np.float32)}, {}
        tags = adapt.EnvTags(
            observation={"q": adapt.StateTag(adapt.EEF_ROT, encoding="quat_xyzw")},
            action=TAGS.action,
        )
        run(Custom(), adapt.tag(Turned(), tags))
    """,
    "a served env's step": """
        class Slow(Env):
            def step(self, action):
                stay()
                return super().step(action)
        server = rlmesh.EnvServer(Slow(), ":0/env")
        in_a_daemon(server.serve)
        run(env=server.address)
    """,
    "a binding's step": """
        class Slow(Env):
            def step(self, action):
                stay()
                return super().step(action)
        binding = Model().bind(Slow())
        binding.reset()
        in_a_daemon(binding.step)
    """,
}


def _ends(program: str, *, timeout: float = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", PRELUDE + textwrap.dedent(program)],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


@pytest.mark.parametrize("kind", KINDS)
def test_a_program_that_ends_while_a_thread_is_in_its_code_exits_with_zero(
    kind: str,
) -> None:
    ended = _ends(
        textwrap.dedent(KINDS[kind])
        + "assert inside.wait(20)\nprint('ends', flush=True)\n"
    )
    assert (ended.returncode, ended.stdout) == (0, "ends\n"), ended.stderr
    assert ended.stderr == ""


@pytest.mark.parametrize(
    "kind", ["a step", "a custom input", "a custom encoding", "a binding's step"]
)
def test_the_main_thread_drops_its_objects_while_a_thread_is_parked(kind: str) -> None:
    ended = _ends(
        textwrap.dedent(KINDS[kind])
        + """
import gc
kept = Model().bind(Env())
kept.reset()
server = rlmesh.EnvServer(Env(), ":0/kept")
server.start()
assert inside.wait(20)
_exit._at_exit()
globals().pop("binding", None)
del kept, server
gc.collect()
print("dropped", flush=True)
"""
    )
    assert (ended.returncode, ended.stdout) == (0, "dropped\n"), ended.stderr


def test_an_idle_serve_and_an_idle_binding_are_not_waited_for() -> None:
    ended = _ends(
        """
        server = rlmesh.EnvServer(Env(), ":0/env")
        in_a_daemon(server.serve)
        served = Model().bind(server.address)
        served.reset()
        served.step()
        print(native.threads_inside())
        """
    )
    assert (ended.returncode, ended.stdout, ended.stderr) == (0, "[]\n", "")


def test_a_server_is_stopped_before_the_gate_closes_whoever_registered_first() -> None:
    # The hook of `weakref` is older than rlmesh's here, so it runs after it.
    ended = subprocess.run(
        [
            sys.executable,
            "-c",
            "import atexit, weakref\n"
            "class Mine: pass\n"
            "mine = Mine()\n"
            "atexit.register(lambda: print(server._finalizer.alive))\n"
            "weakref.finalize(mine, int)\n"
            + PRELUDE
            + "server = rlmesh.EnvServer(Env(), ':0/env')\nserver.start()\n",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert (ended.returncode, ended.stdout, ended.stderr) == (0, "False\n", "")


def test_a_long_wait_says_what_it_waits_for_and_a_longer_one_ends() -> None:
    program = """
        _exit._TELL_S, _exit._LIMIT_S = 0.05, {limit}
        class Slow(Env):
            def step(self, action):
                stay(1.0)
                return super().step(action)
        run(env=Slow())
        assert inside.wait(20)
        print(_exit._leave_python(native), flush=True)
        os._exit(0)
    """
    waited = _ends(program.format(limit=20))
    assert waited.stdout == "True\n", waited.stderr
    assert "rlmesh: waiting up to 20 s for stay (<string>:" in waited.stderr
    assert waited.stderr.count("\n") == 1
    assert _ends(program.format(limit=0.1)).stdout == "False\n"


def test_ctrl_c_ends_the_wait_without_a_traceback() -> None:
    ended = _ends(
        """
        _exit._TELL_S, _exit._LIMIT_S = 0.0, 1000
        class Told:
            def write(self, text):
                os.kill(os.getpid(), signal.SIGINT)
            def flush(self):
                pass
        class Slow(Env):
            def step(self, action):
                stay(1000)
        run(env=Slow())
        assert inside.wait(20)
        said, sys.stderr = sys.stderr, Told()
        _exit._at_exit()
        sys.stderr = said
        print("ends", flush=True)
        os._exit(0)
        """
    )
    assert (ended.stdout, ended.stderr) == ("ends\n", "")


def test_a_forked_child_does_not_wait_for_its_parents_threads() -> None:
    ended = _ends(
        """
        class Slow(Env):
            def step(self, action):
                stay(1000)
        run(env=Slow())
        assert inside.wait(20)
        child = os.fork()
        if child == 0:
            print(_exit._leave_python(native), flush=True)
            os._exit(0)
        os.waitpid(child, 0)
        os._exit(0)
        """
    )
    assert ended.stdout == "True\n", ended.stderr


def test_a_step_that_uses_rlmesh_itself_finishes() -> None:
    ended = _ends(
        """
        class Nested(Env):
            def step(self, action):
                stay()
                rlmesh.spaces.Discrete(3).sample()
                print("finished", flush=True)
                return super().step(action)
        run(env=Nested())
        assert inside.wait(20)
        """
    )
    assert ended.returncode == 0, ended.stderr
    # From 3.14 on Python ends the thread itself, wherever it is.
    assert ended.stdout == ("finished\n" if sys.version_info < (3, 14) else "")


def test_a_step_that_waits_for_other_threads_of_rlmesh_is_given_up() -> None:
    ended = _ends(
        """
        _exit._LIMIT_S = 0.5
        class Nested(Env):
            def step(self, action):
                inside.set()
                Model().run(Env(), max_episode_steps=10**9)
        run(env=Nested())
        assert inside.wait(20)
        """
    )
    assert (ended.returncode, ended.stderr) == (0, "")


def test_what_could_never_end_is_refused_once_the_gate_is_closed() -> None:
    ended = _ends(
        """
        binding = Model().bind(Env())
        binding.reset()
        server = rlmesh.EnvServer(Env(), ":0/env")
        _exit._leave_python(native)
        for call in (binding.step, server.start, lambda: Model().run(Env()),
                     lambda: Model().bind(Env())):
            try:
                call()
            except RuntimeError as refused:
                print(refused)
        binding.close()
        """
    )
    assert ended.returncode == 0, ended.stderr
    assert ended.stdout.count("Python is shutting down") == 4, ended.stdout
