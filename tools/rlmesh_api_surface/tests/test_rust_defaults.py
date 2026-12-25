from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from rlmesh_api_surface.rust_defaults import RustType, generate, python_defaults

RUN = RustType("RunOptions", ("run", "Model.run"), "default()", frozenset({"device"}))


def defaults(**changed: Any) -> Callable[[str], dict[str, Any]]:
    signatures = {
        "run": {"seeds": None, "device": "cpu"},
        "Model.run": {"seeds": None, "device": "cpu", **changed},
    }
    return signatures.__getitem__


def test_a_seconds_keyword_is_a_duration_field() -> None:
    source = generate([RUN], defaults(max_episode_seconds=2, episodes=1))
    assert 'assert!(value.seeds.is_none(), "run.seeds");' in source
    assert "value.max_episode.as_secs_f64()" in source
    assert 'assert_eq!(value.episodes, 1, "Model.run.episodes");' in source
    assert "device" not in source


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ({"seeds": False}, "run.seeds is None, but Model.run has False"),
        ({"hooks": object()}, "Model.run.hooks: no Rust assertion"),
    ],
)
def test_a_default_that_cannot_be_checked_fails(
    changed: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        generate([RUN], defaults(**changed))


def test_a_python_only_keyword_that_is_gone_fails() -> None:
    entry = RustType("RunOptions", ("run",), "default()", frozenset({"gone"}))
    with pytest.raises(ValueError, match="python_only names gone"):
        generate([entry], defaults())


def test_only_keywords_with_a_default_count() -> None:
    def run(env: str, *, seeds: tuple[int, ...] = (1,)) -> None: ...

    assert python_defaults(run) == {"seeds": (1,)}
