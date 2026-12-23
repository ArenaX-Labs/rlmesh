from __future__ import annotations

from typing import Any

import pytest
import rlmesh
from rlmesh import serve


def test_marks_are_monotonic_and_prefixed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(serve, "_marks", {})
    first = serve._mark("imports")
    second = serve._mark("model")
    assert 0 <= first <= second

    marks = serve.startup_marks()
    assert marks["rlmesh.startup.imports_ms"] == str(first)
    assert marks["rlmesh.startup.model_ms"] == str(second)
    assert all(key.startswith("rlmesh.startup.") for key in marks)
    if serve._PROCESS_AGE_MS is not None:
        assert int(marks["rlmesh.startup.process_ms"]) <= first


def test_serving_a_model_prints_the_phases(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(serve, "_marks", {})

    class Served:
        def _class_workflow_edition(self) -> None:
            return None

        def _edition_origin(self) -> object:
            return type(self)

        def serve(
            self,
            address: str,
            *,
            name: str,
            options: object = None,
            batching: object = None,
        ) -> None:
            self.address = address
            self.options = options
            assert "RLMesh serving" not in capsys.readouterr().out
            serve._print_serving_line(  # pyright: ignore[reportPrivateUsage]
                {"kind": "model", "address": "lab:7447#…/model"}
            )

    served = Served()
    monkeypatch.setattr(serve, "_resolve_model", lambda source, binding: served)

    serve.serve_model(object(), "127.0.0.1:0")

    assert served.address == "127.0.0.1:0"
    assert {
        "rlmesh.startup.model_ms",
        "rlmesh.startup.listen_ms",
    } <= serve.startup_marks().keys()
    line = capsys.readouterr().out
    assert line.startswith("RLMesh serving model on lab:7447#…/model (startup: ")
    assert "listen " in line and "ready " in line


def test_serving_a_specced_model_does_not_warn(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import rlmesh.adapters as adapt

    monkeypatch.setattr(serve, "_marks", {})

    class Specced(rlmesh.Model):
        spec = adapt.ModelSpec(
            input=adapt.Text(role=adapt.INSTRUCTION),
            output=adapt.Action(adapt.Actuator(adapt.ACTION_GRIPPER, dim=1)),
        )

        def predict(self, observation: object) -> int:
            return 0

        def serve(
            self,
            address: str,
            *,
            name: str,
            options: object = None,
            batching: object = None,
        ) -> None:
            pass

    monkeypatch.setattr(serve, "_resolve_model", lambda source, binding: Specced())

    serve.serve_model(Specced, "127.0.0.1:0")

    assert capsys.readouterr().err == ""


class _Declared(rlmesh.Model):
    edition = rlmesh.current_workflow_edition()

    def predict(self, observation: object) -> int:
        return 0


class _Worker:
    envelope: str | None = "not served"

    def serve(
        self,
        address: str,
        name: str,
        options: object,
        envelope: str | None,
        **_: object,
    ) -> None:
        self.envelope = envelope

    def stop_serving(self) -> None: ...


def _served_envelope(
    model: rlmesh.Model[Any, Any], monkeypatch: pytest.MonkeyPatch
) -> str | None:
    worker = _Worker()
    monkeypatch.setattr(model, "_install_worker", lambda: worker)
    monkeypatch.setattr(serve, "_marks", {})
    monkeypatch.setattr(serve, "_resolve_model", lambda source, binding: model)
    serve.serve_model(type(model), "127.0.0.1:0")
    return worker.envelope


def test_a_served_model_hands_its_describe_envelope_to_the_handshake(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    envelope = json.loads(_served_envelope(_Declared(), monkeypatch) or "")
    assert envelope["kind"] == "model"
    assert envelope["target"]["qualname"].endswith("_Declared")
    runtime = envelope["runtime"]
    assert runtime["workflow_edition"] == rlmesh.build_info().workflow_edition
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "declares no spec" in err, err


def test_an_undescribable_model_still_serves_and_says_so_once(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fails(*_: object, **__: object) -> str:
        raise RuntimeError("no metadata")

    monkeypatch.setattr("rlmesh._describe.describe_json", fails)
    assert _served_envelope(_Declared(), monkeypatch) is None
    said = "could not describe the served model (no metadata)"
    assert capsys.readouterr().err.count(said) == 1


def test_an_env_prints_no_serving_line_before_it_answers(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(serve, "_marks", {})
    monkeypatch.setenv("RLMESH_HOST_IDENTITY", "launched")

    class Server:
        def __init__(self, env: object, address: str, **_: object) -> None:
            self.address = "127.0.0.1:7610#SECRETKEY.HOSTKEY/env"

        def serve(self) -> None: ...

    monkeypatch.setattr(rlmesh, "EnvServer", Server)
    serve.serve_env(lambda: object(), "0.0.0.0:7610/env")

    out = capsys.readouterr().out
    assert "RLMesh serving" not in out
    assert "SECRET" not in out


def test_all_interfaces_without_a_launch_identity_stops_before_loading(
    capsys: pytest.CaptureFixture[str],
) -> None:
    made: list[object] = []
    probed: list[int] = []
    plan = serve._parse(["--env", "pkg:Env", "--address", "0.0.0.0:7610"], {})

    def port_in_use(port: int) -> bool:
        probed.append(port)
        return False

    with pytest.raises(SystemExit) as stopped:
        serve._execute(
            plan,
            resolve=lambda *a, **k: lambda: made.append(1),
            serve_env=lambda *a, **k: made.append("served"),
            port_in_use=port_in_use,
        )

    assert stopped.value.code == 2
    assert probed == [7610]
    assert made == [], "nothing is constructed before the refusal"
    err = capsys.readouterr().err
    assert "RLMESH_HOST_IDENTITY" in err
    assert "RLMESH_ADDRESS=127.0.0.1:7610" in err
