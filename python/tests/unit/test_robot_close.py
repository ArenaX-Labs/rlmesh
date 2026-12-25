from __future__ import annotations

import logging

import pytest
import rlmesh


class _SlowHost:
    def __init__(self, *_: object) -> None: ...

    def close(self) -> None:
        raise TimeoutError("no reply from the session host within 2s")


@pytest.fixture(autouse=True)
def _slow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("rlmesh._robots._host.V2Host", _SlowHost)


def test_a_failed_close_does_not_replace_the_exception_in_flight(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="rlmesh.robots"):
        with pytest.raises(ValueError, match="the robot failed"):
            with rlmesh.Host():
                raise ValueError("the robot failed")
    assert "no reply from the session host" in caplog.text


def test_a_failed_close_is_raised_when_nothing_else_is() -> None:
    with pytest.raises(TimeoutError, match="no reply"):
        with rlmesh.Host():
            pass
