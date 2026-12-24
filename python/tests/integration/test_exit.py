"""How a program ends while threads of rlmesh run its Python code."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import rlmesh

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
    "an error's text": """
        class Slow(Exception):
            def __str__(self):
                stay()
                return "slow"
        class Hooks(rlmesh.RunHooks):
            def on_step(self, event):
                raise Slow
        run(hooks=Hooks())
    """,
    "a custom input's error": """
        class Slow(Exception):
            def __str__(self):
                stay()
                return "slow"
        def custom(observation):
            raise Slow
        class Custom(Model):
            spec = adapt.ModelSpec(
                {"a": adapt.Custom(custom)},
                adapt.Action(adapt.Actuator(adapt.ACTION_JOINT_POS, dim=1)),
            )
        run(Custom(), adapt.tag(Env(), TAGS))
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


def _ends(
    program: str, *args: str, before: str = "", after: str = "", timeout: float = 60
) -> subprocess.CompletedProcess[str]:
    whole = f"{before}\n{PRELUDE}{textwrap.dedent(program)}{after}"
    return subprocess.run(
        [sys.executable, "-c", whole, *args],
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
    said = [
        line for line in ended.stderr.splitlines() if "adapter advisory" not in line
    ]
    assert said == []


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
    ended = _ends(
        """
        server = rlmesh.EnvServer(Env(), ":0/env")
        server.start()
        """,
        before="""
import atexit, weakref
class Mine: pass
mine = Mine()
atexit.register(lambda: print(server._finalizer.alive))
weakref.finalize(mine, int)
""",
    )
    assert (ended.returncode, ended.stdout, ended.stderr) == (0, "False\n", "")


def test_a_binding_closes_before_the_server_it_uses() -> None:
    ended = _ends(
        """
        class Says(Model):
            def on_episode_end(self, episode_id=""):
                print("binding closes", flush=True)
        class Closes(Env):
            def close(self):
                print("env closes", flush=True)
        server = rlmesh.EnvServer(Closes(), ":0/env")
        server.start()
        binding = Says().bind(server.address)
        binding.reset()
        """
    )
    assert ended.returncode == 0, ended.stderr
    assert ended.stdout == "binding closes\nenv closes\n"


def test_a_long_wait_says_what_it_waits_for_and_a_longer_one_ends() -> None:
    program = """
        _exit._TELL_S, _exit._LIMIT_S = 0.05, {limit}
        class Slow(Env):
            def step(self, action):
                stay(1.0)
                return super().step(action)
        run(env=Slow())
        assert inside.wait(20)
        print(_exit._leave_python(native, _exit._LIMIT_S), flush=True)
        os._exit(0)
    """
    waited = _ends(program.format(limit=20))
    assert waited.stdout == "True\n", waited.stderr
    if sys.version_info >= (3, 14):
        # Python stops that thread itself.
        assert waited.stderr == ""
        return
    assert "rlmesh: waiting up to 20 s for stay (<string>:" in waited.stderr
    assert waited.stderr.count("\n") == 1
    assert _ends(program.format(limit=0.1)).stdout == "False\n"


def test_a_served_model_that_is_still_in_a_predict_holds_no_exit_for_ever() -> None:
    ended = _ends(
        """
        _exit._LIMIT_S = 0.5
        class Slow(Model):
            def predict(self, observation):
                stay(1000)
        model = Slow()
        in_a_daemon(lambda: model.serve("127.0.0.1:0", name="policy"))
        while not len(_exit.serving_models): time.sleep(0.01)
        run(model)
        assert inside.wait(20)
        """
    )
    assert ended.returncode == 0, ended.stderr
    assert "a model is still in a predict; the program ends without it" in ended.stderr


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
            print(_exit._leave_python(native, _exit._LIMIT_S), flush=True)
            os._exit(0)
        os.waitpid(child, 0)
        os._exit(0)
        """
    )
    assert ended.stdout == "True\n", ended.stderr


def test_no_thread_comes_to_python_for_the_first_time_while_it_shuts_down() -> None:
    env = """
        class Never(Env):
            def step(self, action):
                print("in a step", flush=True)
                time.sleep(1000)
        server = rlmesh.EnvServer(Never(), ":0/env")
        server.start()
        print(server.address, flush=True)
        server.wait()
    """
    ended = _ends(
        """
        import subprocess
        other = subprocess.Popen(
            [sys.executable, "-c", sys.argv[1]], stdout=subprocess.PIPE, text=True
        )
        class Ends(Lingers):
            def flush(self):
                if sys.is_finalizing():
                    # The run hears of it on a thread that Python has not seen yet.
                    other.kill()
                super().flush()
        sys.stdout = Ends(sys.stdout)
        class Told(Model):
            def on_episode_end(self, *_):
                os.write(1, b"told in a Python that shuts down\\n")
        run(Told(), other.stdout.readline().strip())
        assert other.stdout.readline() == "in a step\\n"
        """,
        PRELUDE + textwrap.dedent(env),
    )
    assert (ended.returncode, ended.stdout) == (0, ""), ended.stderr


def test_the_exit_lets_a_thread_that_waits_for_pythons_lock_arrive() -> None:
    ended = _ends(
        """
        server = rlmesh.EnvServer(Env(), ":0/env")
        server.start()
        run(env=server.address)
        # From one `sleep` to the next nobody else gets the lock.
        sys.setswitchinterval(1000)
        while not native.threads_inside(arriving=True):
            time.sleep(0)
        sys.setswitchinterval(0.005)
        # From 3.14 on it is waited for even when the bindings used up the limit.
        limit = 0 if sys.version_info >= (3, 14) else _exit._LIMIT_S
        arrived = _exit._leave_python(native, limit)
        print(arrived, native.threads_inside(arriving=True), flush=True)
        """
    )
    assert (ended.returncode, ended.stdout) == (0, "True []\n"), ended.stderr


def test_a_stopped_thread_stays_until_the_exit_is_done_however_long_that_takes() -> (
    None
):
    ended = _ends(
        """
        steps = 0
        class Counts(Env):
            def step(self, action):
                global steps
                steps += 1
                inside.set()
                return super().step(action)
        server = rlmesh.EnvServer(Counts(), ":0/env")
        server.start()
        run(env=server.address)
        assert inside.wait(20)
        native.close_gate(sealed=True)
        while native.threads_inside():
            time.sleep(0.001)
        before = steps
        time.sleep(1.5)
        print(steps - before, flush=True)
        native.close_gate(sealed=True, last=True)
        while steps == before:
            time.sleep(0.001)
        print("goes on, as Python does not end", flush=True)
        os._exit(0)
        """
    )
    assert ended.stdout == "0\ngoes on, as Python does not end\n", ended.stderr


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
    assert ended.returncode == 0, ended.stderr
    # The inner run may still end with its env, and then the outer step's error is logged.
    assert "Traceback" not in ended.stderr or "the env stopped serving" in ended.stderr


#: Each drives an env until something ends it.
DRIVES = {
    "a run": "Model().run(Quick(), max_episode_steps=10**9)",
    "a run on a served env": "Model().run(server.address, max_episode_steps=10**9)",
    "a run of a served model": "rlmesh.Model(policy).run(Quick(), max_episode_steps=10**9)",
    "a remote env's steps": "remote = rlmesh.numpy.RemoteEnv(server.address)\n"
    "            remote.reset()\n"
    "            while True: remote.step(np.zeros(1, np.float32))",
    "a binding that the exit has taken": "binding = Model().bind(Quick()); binding.reset()\n"
    "            inside.set(); begun.wait()\n"
    "            while True: gone.wait(); binding.step()",
    "a binding's steps": "binding = Model().bind(Quick()); binding.reset()\n"
    "            while True: binding.step()",
}


def _ends_beside(drive: str, fails: str = "pass") -> subprocess.CompletedProcess[str]:
    # The exit waits for the thread once it has stopped the env, so that its end is always seen.
    return _ends(
        f"""
        import atexit
        begun, gone = threading.Event(), threading.Event()
        atexit.register(begun.set)
        class Quick(Env):
            def step(self, action):
                inside.set()
                time.sleep(0.001)
                if begun.is_set(): {fails}
                return super().step(action)[0], 0.0, False, False, {{}}
        server = rlmesh.EnvServer(Quick(), ":0/env")
        server.start()
        ports = []
        native.set_ready_hook(
            lambda ready: ready["kind"] == "model" and ports.append(ready["port"])
        )
        served = Model()
        in_a_daemon(lambda: served.serve("127.0.0.1:0", name="policy"))
        while not ports: time.sleep(0.01)
        policy = f"127.0.0.1:{{ports[0]}}/policy"
        class Fails(Model):
            def predict(self, observation):
                if begun.is_set(): raise RuntimeError("the model is closed")
                return super().predict(observation)
        def drives():
            {drive}
        thread = threading.Thread(target=drives, daemon=True)
        thread.start()
        assert inside.wait(20)
        close_bindings, leave_python = _exit._close_bindings, _exit._leave_python
        def closes(limit):
            left = close_bindings(limit)
            gone.set()
            return left
        _exit._close_bindings = closes
        def leaves(*args):
            thread.join(20)
            print("thread ended:", not thread.is_alive(), flush=True)
            leave_python(*args)
        _exit._leave_python = leaves
        """
    )


@pytest.mark.parametrize("drive", DRIVES)
def test_a_thread_whose_run_the_exit_ends_says_nothing(drive: str) -> None:
    ended = _ends_beside(DRIVES[drive])
    assert (ended.returncode, ended.stdout) == (0, "thread ended: True\n"), ended.stderr
    assert "Exception in thread" not in ended.stderr


@pytest.mark.parametrize("error", ["ValueError", "ConnectionError"])
@pytest.mark.parametrize("drive", ["a run", "a binding's steps"])
def test_an_envs_own_error_is_still_said_while_the_program_ends(
    drive: str, error: str
) -> None:
    ended = _ends_beside(DRIVES[drive], fails=f"raise {error}('of the env')")
    assert ended.returncode == 0, ended.stderr
    assert "Exception in thread" in ended.stderr
    assert "of the env" in ended.stderr.rpartition("Exception in thread")[2]


@pytest.mark.parametrize("drive", ["a run", "a binding's steps"])
def test_a_models_own_error_is_still_said_while_the_program_ends(drive: str) -> None:
    ended = _ends_beside(DRIVES[drive].replace("Model()", "Fails()"))
    assert ended.returncode == 0, ended.stderr
    assert "RuntimeError: the model is closed" in ended.stderr


def test_a_hook_of_the_program_gets_each_other_error_once() -> None:
    ended = _ends(
        """
        threading.excepthook = lambda ended: print("hook:", ended.exc_value, flush=True)
        def fails(): raise ValueError("of the program")
        def ends(): Model().run(Env())
        _exit._at_exit()
        for call in (fails, ends):
            thread = threading.Thread(target=call, daemon=True)
            thread.start()
            thread.join(20)
            assert not thread.is_alive()
        """
    )
    assert (ended.returncode, ended.stdout) == (0, "hook: of the program\n"), (
        ended.stderr
    )


@pytest.mark.parametrize("serves", [False, True])
def test_a_server_elsewhere_that_is_lost_is_still_said_if_the_program_serves_none(
    serves: bool,
) -> None:
    ended = _ends(
        f"serves = {serves}\n"
        + textwrap.dedent("""
        if serves:
            server = rlmesh.EnvServer(Env(), ":0/env")
            server.start()
        import subprocess
        code = (
            "import gymnasium as gym, rlmesh, time\\n"
            "class Env(gym.Env):\\n"
            "    observation_space = action_space = gym.spaces.Discrete(2)\\n"
            "    def reset(self, **_): return 0, {}\\n"
            "    def step(self, action): return 0, 0.0, False, False, {}\\n"
            "server = rlmesh.EnvServer(Env(), ':0/env'); server.start()\\n"
            "print(server.address, flush=True); time.sleep(60)"
        )
        other = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
        address = other.stdout.readline().strip()
        class Zero(rlmesh.numpy.Model):
            def predict(self, observation): inside.set(); return 0
        thread = threading.Thread(target=lambda: Zero().run(address, episodes=1), daemon=True)
        thread.start()
        assert inside.wait(20)
        close_bindings = _exit._close_bindings
        def closes(limit):
            other.kill()
            other.wait()
            thread.join(20)
            return close_bindings(limit)
        _exit._close_bindings = closes
        """)
    )
    assert ended.returncode == 0, ended.stderr
    said = ended.stderr.rpartition("Exception in")[2]
    assert ("went away before it answered" in said) is not serves, ended.stderr


def test_a_run_on_a_robot_that_the_exit_stops_says_nothing() -> None:
    ended = _ends(
        f"sys.path[:0] = {[str(path) for path in Path(__file__).parents[:2]]}\n"
        + textwrap.dedent("""
        from test_wall_run import GRIPPER, Arm
        def predict(observation): inside.set(); return np.array([1.0], np.float32)
        model = rlmesh.numpy.Model(predict, spec=adapt.ModelSpec({}, adapt.Action(GRIPPER)))
        host = rlmesh.Host().__enter__()
        arm = Arm(host)
        arm.robot.arm()
        clock = rlmesh.Clock.wall(tick_hz=20)
        thread = threading.Thread(
            target=lambda: model.run(arm.robot.address, clock=clock, duration=60), daemon=True
        )
        thread.start()
        assert inside.wait(20)
        close_bindings = _exit._close_bindings
        def closes(limit):
            thread.join(20)
            print("thread ended:", not thread.is_alive(), flush=True)
            return close_bindings(limit)
        _exit._close_bindings = closes
        """)
    )
    assert (ended.returncode, ended.stdout) == (0, "thread ended: True\n"), ended.stderr
    assert "Exception in thread" not in ended.stderr


def test_an_error_is_still_said_where_the_program_has_set_no_hook() -> None:
    ended = _ends(
        """
        threading.excepthook = None
        def fails(): raise ValueError("of the program")
        _exit._at_exit()
        thread = threading.Thread(target=fails, daemon=True)
        thread.start()
        thread.join(20)
        """
    )
    assert ended.returncode == 0, ended.stderr
    assert ended.stderr.count("ValueError: of the program") == 1
    assert "TypeError" not in ended.stderr


def test_a_run_that_begins_too_late_says_nothing() -> None:
    ended = _ends(
        """
        _exit._at_exit()
        thread = threading.Thread(target=lambda: Model().run(Env()), daemon=True)
        thread.start()
        thread.join(20)
        print("thread ended:", not thread.is_alive(), flush=True)
        """
    )
    assert (ended.returncode, ended.stdout) == (0, "thread ended: True\n"), ended.stderr
    assert "Exception in thread" not in ended.stderr


def test_the_exit_begins_once_an_ordinary_thread_has_ended_its_run() -> None:
    ended = _ends(
        """
        import atexit
        begun = threading.Event()
        atexit.register(begun.set)
        def ordinary():
            Model().run(Env(), episodes=1, max_episode_steps=50)
            print("run ended, exit begun:", begun.is_set(), flush=True)
        threading.Thread(target=ordinary).start()
        """
    )
    assert (ended.returncode, ended.stdout) == (0, "run ended, exit begun: False\n")


def test_what_could_never_end_is_refused_once_the_gate_is_closed() -> None:
    ended = _ends(
        """
        binding = Model().bind(Env())
        binding.reset()
        server = rlmesh.EnvServer(Env(), ":0/env")
        _exit._leave_python(native, _exit._LIMIT_S)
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


HALT = """
import atexit, threading, weakref
stop, guard, made = threading.Event(), threading.Lock(), {}
def halt():
    stop.set()
    made["thread"].join()
    print("joined", flush=True)
"""


@pytest.mark.parametrize(
    "older",
    [
        "atexit.register(halt)",
        "class Mine: pass\nmine = Mine()\nweakref.finalize(mine, halt)",
        "atexit.register(lambda: guard.acquire() and print('joined', flush=True))",
    ],
)
def test_a_thread_goes_on_for_an_exit_hook_older_than_rlmesh(older: str) -> None:
    program = """
        remote = rlmesh.numpy.RemoteEnv(sys.argv[1])
        remote.reset()
        def drive():
            while not stop.is_set():
                with guard:
                    remote.step(np.zeros(1, np.float32))
                stepped.set()
        stepped = threading.Event()
        made["thread"] = threading.Thread(target=drive, daemon=True)
        made["thread"].start()
        assert stepped.wait(20)
        print("ends", flush=True)
    """

    class Env:
        observation_space = action_space = rlmesh.spaces.Box(-1, 1, (1,), "float32")

        def reset(self, **_: object) -> tuple[list[float], dict[str, object]]:
            return [0.0], {}

        def step(
            self, action: object
        ) -> tuple[list[float], float, bool, bool, dict[str, object]]:
            return [0.0], 0.0, False, False, {}

        def close(self) -> None:
            pass

    with rlmesh.EnvServer(Env(), "127.0.0.1:0") as server:
        server.start()
        ended = _ends(program, server.address, before=HALT + older)
    assert (ended.returncode, ended.stdout) == (0, "ends\njoined\n"), ended.stderr


def test_a_robots_call_in_another_thread_goes_on_past_the_gate() -> None:
    ended = _ends(
        """
        host = rlmesh.Host()
        robot = rlmesh.numpy.Robot("cart", session=host)
        robot.add("wheel", {"kind": "joints", "names": ["axle"], "fields": ["pos"],
                            "hz": 100, "command": "velocity", "safe": "brake"})
        robot.connect()
        robot.estop("button")
        host.close()
        _exit._leave_python(native, _exit._LIMIT_S)
        # No host answers it, so it looks for signals until its timeout.
        call = threading.Thread(target=robot.clear_estop, kwargs={"timeout": 0.5}, daemon=True)
        call.start()
        call.join(20)
        print(call.is_alive(), flush=True)
        os._exit(0)
        """
    )
    assert ended.stdout == "False\n", ended.stderr


@pytest.mark.parametrize(
    "disturbed",
    [
        "sys.stderr.close()",
        "class Stops:\n"
        "    def _finalizer(self): raise KeyboardInterrupt\n"
        "_exit.env_servers = [Stops()]",
    ],
)
def test_the_exit_waits_for_a_step_whatever_comes_between(disturbed: str) -> None:
    ended = _ends(
        """
        _exit._TELL_S = 0.05
        class Slow(Env):
            def step(self, action):
                stay(1.0)
                return super().step(action)
        run(env=Slow())
        assert inside.wait(20)
        """,
        after=disturbed + "\nprint('ends', flush=True)\n",
    )
    assert (ended.returncode, ended.stdout) == (0, "ends\n"), ended.stderr


def test_ctrl_c_while_a_binding_closes_still_closes_a_served_env() -> None:
    ended = _ends(
        """
        class Closes(Env):
            def close(self):
                print("env closes", flush=True)
        class Stuck(Model):
            def on_episode_end(self, episode_id=""):
                os.kill(os.getpid(), signal.SIGINT)
                threading.Event().wait()
        server = rlmesh.EnvServer(Closes(), ":0/env")
        server.start()
        _exit._leave_python = lambda *args: True
        binding = Stuck().bind(Env())
        binding.reset()
        """
    )
    assert (ended.returncode, ended.stdout) == (0, "env closes\n"), ended.stderr


def test_ctrl_c_ends_the_wait_for_a_binding_that_does_not_close() -> None:
    ended = _ends(
        """
        _exit._LIMIT_S = 1000
        leaving, leave_python = threading.Event(), _exit._leave_python
        _exit._leave_python = lambda *args: (leaving.set(), leave_python(*args))
        class Stuck(Model):
            def on_episode_end(self, episode_id=""):
                os.kill(os.getpid(), signal.SIGINT)
                leaving.wait()
                os.kill(os.getpid(), signal.SIGINT)
                threading.Event().wait()
        binding = Stuck().bind(Env())
        binding.reset()
        print("ends", flush=True)
        """
    )
    assert (ended.returncode, ended.stdout) == (0, "ends\n"), ended.stderr
