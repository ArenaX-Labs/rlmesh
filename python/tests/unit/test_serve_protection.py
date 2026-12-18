from __future__ import annotations

import os
from typing import Any

import pytest
from rlmesh import serve


def test_the_flag_names_the_level_and_the_variable_is_its_default() -> None:
    assert serve._parse(["pkg:Model"], {}).protection is None
    assert serve._parse(["pkg:Model", "--protection", "encrypted"], {}).protection == (
        "encrypted"
    )
    environ = {"RLMESH_PAIR_PROTECTION": "encrypted"}
    assert serve._parse(["--env", "pkg:Env"], environ).protection == "encrypted"
    assert (
        serve._parse(
            ["--env", "pkg:Env", "--protection", "integrity"], environ
        ).protection
        == "integrity"
    )


def test_another_word_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exited:
        serve._parse(["pkg:Model", "--protection", "sealed"], {})
    assert exited.value.code == 2
    with pytest.raises(SystemExit) as exited:
        serve._parse(["pkg:Model"], {"RLMESH_PAIR_PROTECTION": "sealed"})
    assert exited.value.code == 2
    assert "RLMESH_PAIR_PROTECTION" in capsys.readouterr().err


def test_serving_hands_the_level_to_the_server(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RLMESH_PAIR_PROTECTION", raising=False)
    seen: list[str | None] = []

    def serve_model(*_args: Any, **_kwargs: Any) -> None:
        seen.append(os.environ.get("RLMESH_PAIR_PROTECTION"))

    plan = serve._parse(
        ["pkg:Model", "--address", "127.0.0.1:0", "--protection", "encrypted"], {}
    )
    status = serve._execute(
        plan, resolve=lambda *_a, **_k: object(), serve_model=serve_model
    )
    assert status == 0
    assert seen == ["encrypted"]
