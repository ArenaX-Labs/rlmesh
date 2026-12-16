from __future__ import annotations

from typing import Any

import pytest
from rlmesh import BatchOptions, serve


def _batching(
    argv: list[str], environ: dict[str, str] | None = None
) -> BatchOptions | None:
    return serve._parse(argv, environ or {}).batching


def _refused(
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    environ: dict[str, str] | None = None,
) -> str:
    with pytest.raises(SystemExit) as exited:
        serve._parse(argv, environ or {})
    assert exited.value.code == 2
    return capsys.readouterr().err


def test_unset_keeps_the_defaults() -> None:
    assert _batching(["pkg:Model"]) is None


def test_every_field_has_a_flag() -> None:
    argv = [
        "pkg:Model",
        "--max-batch-size=8",
        "--batch-window-ms=0",
        "--batch-byte-budget=1024",
        "--max-in-flight-batches=1",
        "--batch-records=/tmp/batches.jsonl",
    ]
    assert _batching(argv) == BatchOptions(
        max_batch_size=8,
        batch_window_ms=0,
        batch_byte_budget=1024,
        max_in_flight_batches=1,
        batch_records="/tmp/batches.jsonl",
    )


def test_every_field_has_a_variable() -> None:
    environ = {
        "RLMESH_MAX_BATCH_SIZE": "16",
        "RLMESH_BATCH_WINDOW_MS": "3",
        "RLMESH_BATCH_BYTE_BUDGET": "4096",
        "RLMESH_MAX_IN_FLIGHT_BATCHES": "2",
        "RLMESH_BATCH_RECORDS": "batches.jsonl",
    }
    assert _batching(["pkg:Model"], environ) == BatchOptions(
        max_batch_size=16,
        batch_window_ms=3,
        batch_byte_budget=4096,
        max_in_flight_batches=2,
        batch_records="batches.jsonl",
    )


def test_a_flag_wins_over_its_variable_and_the_rest_stay_unset() -> None:
    environ = {
        "RLMESH_MAX_BATCH_SIZE": "16",
        "RLMESH_BATCH_RECORDS": "from-env.jsonl",
    }
    argv = ["pkg:Model", "--max-batch-size", "4", "--batch-records", "flag.jsonl"]
    assert _batching(argv, environ) == BatchOptions(
        max_batch_size=4, batch_records="flag.jsonl"
    )


@pytest.mark.parametrize(
    ("var", "raw"),
    [
        ("RLMESH_MAX_BATCH_SIZE", "0"),
        ("RLMESH_MAX_BATCH_SIZE", "lots"),
        ("RLMESH_BATCH_WINDOW_MS", "-1"),
        ("RLMESH_BATCH_WINDOW_MS", "2.5"),
        ("RLMESH_BATCH_BYTE_BUDGET", "0"),
        ("RLMESH_MAX_IN_FLIGHT_BATCHES", "0"),
        ("RLMESH_MAX_IN_FLIGHT_BATCHES", str(2**64)),
    ],
)
def test_a_bad_variable_stops_startup_naming_it(
    capsys: pytest.CaptureFixture[str], var: str, raw: str
) -> None:
    err = _refused(capsys, ["pkg:Model"], {var: raw})
    assert f"{var} must be an integer from" in err
    assert f"got {raw!r}" in err


def test_a_bad_flag_stops_startup_naming_it(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = _refused(capsys, ["pkg:Model", "--max-batch-size", "0"])
    assert "argument --max-batch-size: must be an integer from 1" in err


def test_a_good_flag_covers_a_bad_variable() -> None:
    argv = ["pkg:Model", "--max-batch-size", "2"]
    assert _batching(argv, {"RLMESH_MAX_BATCH_SIZE": "lots"}) == BatchOptions(
        max_batch_size=2
    )


def test_batching_is_refused_for_an_env(capsys: pytest.CaptureFixture[str]) -> None:
    err = _refused(capsys, ["--env", "pkg:Env"], {"RLMESH_MAX_BATCH_SIZE": "4"})
    assert "the batching options apply only to a model" in err
    assert "RLMESH_MAX_BATCH_SIZE" in err


def test_serve_model_hands_batching_to_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rlmesh._models.base import ModelBase

    served: dict[str, Any] = {}

    def fake_serve(self: object, address: str, **kwargs: Any) -> None:
        served.update(kwargs)

    monkeypatch.setattr(ModelBase, "serve", fake_serve)
    monkeypatch.setattr(serve, "_stamp_startup", lambda *a, **k: None)
    batching = BatchOptions(max_batch_size=3)
    serve.serve_model(lambda observation: 0, "127.0.0.1:0", batching=batching)
    assert served["batching"] is batching
