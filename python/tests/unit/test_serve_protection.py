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


def test_the_suites_flag_names_the_suites_and_the_variable_is_its_default(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert serve._parse(["pkg:Model"], {}).suites is None
    assert (
        serve._parse(["pkg:Model", "--suites", "classical"], {}).suites == "classical"
    )
    environ = {"RLMESH_PAIR_SUITES": "Classical"}
    assert serve._parse(["--env", "pkg:Env"], environ).suites == "Classical"
    with pytest.raises(SystemExit) as exited:
        serve._parse(["pkg:Model"], {"RLMESH_PAIR_SUITES": "classical,quantum"})
    assert exited.value.code == 2
    err = capsys.readouterr().err
    assert "RLMESH_PAIR_SUITES" in err and "quantum" in err
    with pytest.raises(SystemExit):
        serve._parse(["pkg:Model", "--suites", "x25519-mlkem768-hfs-experimental"], {})
    assert "is not in this build" in capsys.readouterr().err


def test_serving_hands_the_suites_to_the_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RLMESH_PAIR_SUITES", raising=False)
    seen: list[str | None] = []

    def serve_model(*_args: Any, **_kwargs: Any) -> None:
        seen.append(os.environ.get("RLMESH_PAIR_SUITES"))

    plan = serve._parse(
        ["pkg:Model", "--address", "127.0.0.1:0", "--suites", "classical"], {}
    )
    status = serve._execute(
        plan, resolve=lambda *_a, **_k: object(), serve_model=serve_model
    )
    assert status == 0
    assert seen == ["classical"]


def test_the_suites_variable_empty_or_only_whitespace_is_unset_but_an_empty_flag_is_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    for blank in ("", "  ", "\t"):
        assert serve._parse(["pkg:Model"], {"RLMESH_PAIR_SUITES": blank}).suites is None
    assert (
        serve._parse(["pkg:Model"], {"RLMESH_PAIR_SUITES": " classical, "}).suites
        == "classical,"
    )
    with pytest.raises(SystemExit) as exited:
        serve._parse(["pkg:Model", "--suites", " , "], {})
    assert exited.value.code == 2
    assert "RLMESH_PAIR_SUITES" in capsys.readouterr().err
