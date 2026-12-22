from __future__ import annotations

import re
from pathlib import Path
from typing import Any, get_type_hints

import pytest
from rlmesh import types as results

SESSION = Path(__file__).resolve().parents[2] / "native" / "src" / "session"
KEY = re.compile(r'\.set_item\(\s*"([a-z0-9_]+)"|\(\s*"([a-z0-9_]+)",\s*row\.\w+\s*\)')


def body(signature: str) -> str:
    source = "".join(path.read_text() for path in sorted(SESSION.glob("*.rs")))
    assert source.count(signature) == 1, (
        f"{signature!r} is not one function in the session binding"
    )
    start = source.index("{", source.index(signature))
    depth = 0
    for end in range(start, len(source)):
        depth += {"{": 1, "}": -1}.get(source[end], 0)
        if depth == 0:
            return source[start : end + 1]
    raise AssertionError(f"{signature!r} never closes")


def built(source: str) -> set[str]:
    return {literal or paired for literal, paired in KEY.findall(source)}


def keys(*typed: Any) -> set[str]:
    return {key for t in typed for key in get_type_hints(t)}


@pytest.mark.parametrize(
    ("signature", "typed"),
    [
        (
            "fn health_dict<'py>(",
            (
                results.Health,
                results.Link,
                results.ClockRefusal,
                results.Published,
                results.LinkRun,
            ),
        ),
        (
            "fn health<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>>",
            (
                results.HostLink,
                results.ChunkTiming,
                results.DatagramEnd,
                results.PathTime,
                results.DatagramRelay,
            ),
        ),
        ("fn edge_stats<'py>(", (results.EdgeStats, results.EdgeClockRefusal)),
        ("fn held_list<'py>(", (results.Held,)),
    ],
)
def test_a_result_has_the_keys_its_dicts_are_built_with(
    signature: str, typed: tuple[Any, ...]
) -> None:
    made = built(body(signature))
    declared = keys(*typed)
    assert made - declared == set(), f"built, not typed: {sorted(made - declared)}"
    assert declared - made == set(), f"typed, not built: {sorted(declared - made)}"
