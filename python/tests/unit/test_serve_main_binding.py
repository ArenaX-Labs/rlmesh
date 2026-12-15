from __future__ import annotations

import enum
import inspect
from typing import Any, cast

import pytest
import rlmesh
from rlmesh import serve


def _capture_env(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    captured: dict[str, Any] = {}
    sentinel = object()
    monkeypatch.setattr(serve, "resolve_entrypoint", lambda *a, **k: sentinel)

    def fake_serve_env(
        env: object,
        address: str,
        *,
        num_envs: int = 1,
        vectorization_mode: str | None = None,
        framework: object = None,
        device: object = None,
        lane_mode: str | None = None,
        **binding: object,
    ) -> None:
        captured["env"] = env
        captured["lane_mode"] = lane_mode
        captured["address"] = address
        captured["num_envs"] = num_envs
        captured["vectorization_mode"] = vectorization_mode
        captured["framework"] = framework
        captured["device"] = device
        captured["binding"] = binding

    monkeypatch.setattr(serve, "serve_env", fake_serve_env)
    return captured


def test_env_forwards_kwargs_json_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _capture_env(monkeypatch)
    code = serve.main(
        ["--env", "pkg:Env", "--kwargs-json", '{"suite": "a", "task_id": 3}']
    )
    assert code == 0
    assert captured["binding"] == {"suite": "a", "task_id": 3}


def test_env_reads_binding_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _capture_env(monkeypatch)
    monkeypatch.setenv("RLMESH_MAKE_KWARGS", '{"suite": "b"}')
    code = serve.main(["--env", "pkg:Env"])
    assert code == 0
    assert captured["binding"] == {"suite": "b"}


def test_env_absent_binding_serves_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _capture_env(monkeypatch)
    monkeypatch.delenv("RLMESH_MAKE_KWARGS", raising=False)
    code = serve.main(["--env", "pkg:Env"])
    assert code == 0
    assert captured["binding"] == {}


def test_explicit_flag_wins_over_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _capture_env(monkeypatch)
    monkeypatch.setenv("RLMESH_MAKE_KWARGS", '{"suite": "env"}')
    serve.main(["--env", "pkg:Env", "--kwargs-json", '{"suite": "flag"}'])
    assert captured["binding"] == {"suite": "flag"}


def test_non_object_kwargs_json_is_rejected() -> None:
    with pytest.raises(SystemExit):
        serve.main(["--env", "pkg:Env", "--kwargs-json", "[]"])


def test_model_binding_is_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    monkeypatch.setattr(serve, "resolve_entrypoint", lambda *a, **k: object())

    def fake_serve_model(
        model: object,
        address: str,
        *,
        name: str,
        binding: object = None,
        batching: object = None,
    ) -> None:
        captured["binding"] = binding

    monkeypatch.setattr(serve, "serve_model", fake_serve_model)
    code = serve.main(["pkg:Model", "--kwargs-json", '{"checkpoint": "x"}'])
    assert code == 0
    assert captured["binding"] == {"checkpoint": "x"}


@pytest.mark.parametrize(
    ("argv", "expected"),
    [(["pkg:Default"], "pkg:Checkpoint"), ([], "pkg:Checkpoint")],
)
def test_serve_target_overrides_the_model_entrypoint(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], expected: str
) -> None:
    resolved: list[str] = []
    monkeypatch.setattr(
        serve, "resolve_entrypoint", lambda target, **k: resolved.append(target)
    )
    monkeypatch.setattr(serve, "serve_model", lambda *a, **k: None)
    monkeypatch.setenv("RLMESH_SERVE_TARGET", expected)
    assert serve.main(argv) == 0
    assert resolved == [expected]


def test_serve_target_leaves_an_env_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _capture_env(monkeypatch)
    monkeypatch.setenv("RLMESH_SERVE_TARGET", "pkg:Model")
    assert serve.main(["--env", "pkg:Env"]) == 0
    assert "env" in captured


def test_serve_env_reserved_names_are_positional_only() -> None:
    params = inspect.signature(serve.serve_env).parameters
    assert params["env_source"].kind is inspect.Parameter.POSITIONAL_ONLY
    assert params["address"].kind is inspect.Parameter.POSITIONAL_ONLY


def test_serve_env_binding_named_address_does_not_collide(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class FakeServer:
        def __init__(self, env: object, address: str, **_: object) -> None:
            captured["env"], captured["address"] = env, address
            self.address = address

        def serve(self) -> None: ...

    monkeypatch.setattr(rlmesh, "EnvServer", FakeServer)

    def make_env(**kw: object) -> object:
        captured["make_kwargs"] = kw
        return object()

    serve.serve_env(make_env, "127.0.0.1:1", address="from-binding")
    assert captured["address"] == "127.0.0.1:1"
    assert captured["make_kwargs"] == {"address": "from-binding"}


def test_main_forwards_runtime_vectorization(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _capture_env(monkeypatch)
    monkeypatch.setenv("RLMESH_NUM_ENVS", "4")
    monkeypatch.setenv("RLMESH_VECTORIZATION_MODE", "async")
    code = serve.main(["--env", "pkg:Env"])
    assert code == 0
    assert captured["num_envs"] == 4
    assert captured["vectorization_mode"] == "async"
    assert captured["binding"] == {}


def test_main_rejects_non_integer_num_envs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(serve, "resolve_entrypoint", lambda *a, **k: object())
    monkeypatch.setenv("RLMESH_NUM_ENVS", "lots")
    with pytest.raises(SystemExit):
        serve.main(["--env", "pkg:Env"])


def test_serve_env_serves_factory_lanes_and_keeps_tags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    g = pytest.importorskip("gymnasium")
    captured: dict[str, Any] = {}

    class FakeServer:
        def __init__(
            self,
            env: object,
            address: str,
            *,
            tags: object = None,
            framework: object = None,
            device: object = None,
            options: object = None,
        ) -> None:
            captured["env"], captured["tags"] = env, tags
            captured["framework"], captured["device"] = framework, device
            captured["options"] = options
            self.address = address

        def serve(self) -> None: ...

    monkeypatch.setattr(rlmesh, "EnvServer", FakeServer)

    class _GymEnv(g.Env):
        observation_space = g.spaces.Box(low=0.0, high=1.0, shape=(2,))
        action_space = g.spaces.Discrete(2)

        def reset(self, *, seed: object = None, options: object = None) -> object:
            return self.observation_space.sample(), {}

        def step(self, action: object) -> object:
            return self.observation_space.sample(), 0.0, False, False, {}

    class _FakeTags:
        def to_metadata(self) -> dict[str, object]:
            return {"rlmesh.adapters.v1.env_tags": "x"}

    class _Factory(rlmesh.EnvFactory):
        tags = cast("Any", _FakeTags())
        params = None

        def make(self) -> object:
            return _GymEnv()

    serve.serve_env(_Factory, "127.0.0.1:1", num_envs=2, lane_mode="thread")
    assert isinstance(captured["env"], list)
    assert len(captured["env"]) == 2
    assert all(isinstance(lane, _GymEnv) for lane in captured["env"])
    assert captured["tags"] is _Factory.tags

    serve.serve_env(_Factory, "127.0.0.1:1", num_envs=2, vectorization_mode="sync")
    assert getattr(captured["env"], "num_envs", None) == 2
    assert captured["tags"] is None


def test_cli_rejects_framework_and_device_for_model_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RLMESH_FRAMEWORK", raising=False)
    monkeypatch.delenv("RLMESH_DEVICE", raising=False)
    with pytest.raises(SystemExit):
        serve.main(["pkg:Model", "--framework", "torch"])
    with pytest.raises(SystemExit):
        serve.main(["pkg:Model", "--device", "cuda:0"])


def test_cli_rejects_serve_controls_in_binding() -> None:
    with pytest.raises(SystemExit):
        serve.main(["--env", "pkg:Env", "--kwargs-json", '{"framework": "torch"}'])
    with pytest.raises(SystemExit):
        serve.main(["--env", "pkg:Env", "--kwargs-json", '{"device": "cuda:0"}'])


def test_resolve_entrypoint_accepts_env_factory_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    from rlmesh._entrypoint import resolve_entrypoint

    class _FactoryInstance:
        def make(self) -> object:
            return object()

    module = types.ModuleType("fake_factory_mod")
    module.factory = _FactoryInstance()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fake_factory_mod", module)

    resolved = resolve_entrypoint("fake_factory_mod:factory", label="env entrypoint")
    assert hasattr(resolved, "make")

    module.not_serveable = object()  # type: ignore[attr-defined]
    with pytest.raises(TypeError, match="callable or an object"):
        resolve_entrypoint("fake_factory_mod:not_serveable", label="env entrypoint")


def test_resolve_model_enforces_required_param_with_empty_binding() -> None:
    from rlmesh.params import MissingParamError

    class _Req(rlmesh.Model):
        params = rlmesh.ParamSpec(rlmesh.Param("checkpoint"))

        def load(self, *, checkpoint: str) -> None: ...

        def predict(self, observation: object) -> int:
            return 0

    with pytest.raises(MissingParamError, match="checkpoint"):
        serve._resolve_model(_Req, None)


def test_serve_env_reads_the_lane_mode_variable_below_its_keyword(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class Server:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def serve(self) -> None:
            pass

    monkeypatch.setattr(rlmesh, "EnvServer", Server)
    monkeypatch.setattr(serve, "_stamp_startup", lambda *a, **k: None)
    monkeypatch.setenv("RLMESH_LANE_MODE", "thread")
    serve.serve_env(LaneFactory, "127.0.0.1:1/env", num_envs=2)
    assert "the lane mode is thread" in capsys.readouterr().err
    monkeypatch.setenv("RLMESH_LANE_MODE", "fork")
    with pytest.raises(ValueError, match="RLMESH_LANE_MODE must be"):
        serve.serve_env(LaneFactory, "127.0.0.1:1/env", num_envs=2)
    serve.serve_env(LaneFactory, "127.0.0.1:1/env", num_envs=2, lane_mode="thread")
    with pytest.raises(ValueError, match="lane_mode must be"):
        serve.serve_env(LaneFactory, "127.0.0.1:1/env", lane_mode="fork")
    monkeypatch.setattr(serve, "resolve_entrypoint", lambda *a, **k: LaneFactory)
    with pytest.raises(SystemExit) as refused:
        serve.main(["--env", "pkg:Env", "--address", "127.0.0.1:1"])
    assert refused.value.code == 2
    assert "RLMESH_LANE_MODE must be" in capsys.readouterr().err


class LaneFactory(rlmesh.EnvFactory):
    def make(self) -> object:
        return object()


LANE_FACTORY = LaneFactory()


class _Mode(enum.IntEnum):
    HARD = 1


def _choose(
    source: object,
    lane_mode: str | None,
    edition: str = "2026.12",
    vectorization_mode: str | None = None,
    entrypoint: str | None = None,
    device: object | None = None,
    **make_kwargs: object,
) -> str | None:
    from rlmesh._process_lanes import choose_lane_mode

    return choose_lane_mode(
        source,
        num_envs=4,
        lane_mode=lane_mode,
        edition=edition,
        vectorization_mode=vectorization_mode,
        make_kwargs=make_kwargs,
        entrypoint=entrypoint,
        device=device,
    )


def test_lane_mode_rule(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from rlmesh._process_lanes import LaneModeError

    class Local(rlmesh.EnvFactory):
        def make(self) -> object:
            return object()

    target = f"{__name__}:LaneFactory"
    assert _choose(LaneFactory, None) == target
    assert capsys.readouterr().err == ""
    assert _choose(Local, None) is None
    assert _choose(LaneFactory(), None) is None
    assert _choose(LaneFactory, None, seed=object()) is None
    assert _choose(LaneFactory, None, pair=(1, 2)) is None
    assert _choose(LaneFactory, "thread") is None
    assert _choose(LaneFactory, None, levels=[{"mode": _Mode.HARD}]) is None
    assert _choose(LaneFactory, None, nested={"a": [1, {"b": (2,)}]}) is None
    assert _choose(LaneFactory, None, device=0) is None
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 8
    assert all(line.startswith("RLMesh lanes: 4 lanes on threads") for line in lines)
    assert _choose(LaneFactory, None, vectorization_mode="sync") is None
    assert "one vector environment" in capsys.readouterr().err
    assert _choose(LaneFactory, "thread", vectorization_mode="sync") is None
    assert "one vector environment" in capsys.readouterr().err
    assert (
        _choose(LaneFactory, None, device="cuda:0", nested={"a": [1.5, None]}) == target
    )
    capsys.readouterr()
    assert _choose(LaneFactory(), None, entrypoint=f"{__name__}:LaneFactory") is None
    assert _choose(LANE_FACTORY, None, entrypoint=f"{__name__}:LANE_FACTORY") == (
        f"{__name__}:LANE_FACTORY"
    )
    capsys.readouterr()
    with pytest.raises(LaneModeError, match="lane mode process"):
        _choose(Local, "process")
    with pytest.raises(LaneModeError, match="lane mode process"):
        _choose(LaneFactory, "process", seed=object())
    monkeypatch.setattr("sys.platform", "win32")
    assert _choose(LaneFactory, None) is None
    with pytest.raises(LaneModeError, match="Windows"):
        _choose(LaneFactory, "process")


def test_one_lane_takes_the_path_it_always_took(tmp_path: Any) -> None:
    import subprocess
    import sys

    script = """
import sys, threading, rlmesh, rlmesh.serve as serve
from test_serve_main_binding import LaneFactory
class Server:
    def __init__(self, *args, **kwargs): pass
    def serve(self): pass
rlmesh.EnvServer = Server
before = threading.active_count()
serve.serve_env(LaneFactory, "127.0.0.1:0/env")
print("rlmesh._process_lanes" in sys.modules, threading.active_count() - before)
"""
    from pathlib import Path

    out = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.split() == ["False", "0"]


def test_a_lane_reraises_what_its_child_env_raised() -> None:
    from rlmesh._process_lanes import _as_raised  # pyright: ignore[reportPrivateUsage]
    from rlmesh._rlmesh import EnvironmentException

    def wire(name: str, message: str) -> Exception:
        typed = type(name, (EnvironmentException,), {"__str__": BaseException.__str__})
        return cast("Exception", typed(message))

    missing = _as_raised(wire("KeyError", "step failed: 'gripper'"), "step")
    assert type(missing) is KeyError and str(missing) == "'gripper'"
    odd = _as_raised(wire("UnicodeDecodeError", "step failed: bad byte"), "step")
    assert type(odd) is EnvironmentException and str(odd).endswith("bad byte")
    plain = _as_raised(wire("ValueError", "step failed: nope"), "step")
    assert type(plain) is ValueError and str(plain) == "nope"


def test_every_edition_this_build_knows_sets_its_lane_default() -> None:
    from rlmesh._editions import validate_workflow_edition
    from rlmesh._process_lanes import LANE_DEFAULT

    known = set()
    for year in range(2026, 2041):
        for month in range(1, 13):
            name = f"{year}.{month:02d}"
            try:
                known.add(validate_workflow_edition(name))
            except ValueError:
                pass
    assert known and known == set(LANE_DEFAULT)
    assert set(LANE_DEFAULT.values()) <= {"thread", "process"}
