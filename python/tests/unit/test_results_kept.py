"""Nothing that happens while a finished run lets go of its env takes the results away."""

from __future__ import annotations

import warnings
from typing import Any

import pytest
import rlmesh


class _FailsToClose:
    def __init__(self, error: BaseException) -> None:
        from rlmesh import spaces

        self.observation_space = self.action_space = spaces.Discrete(1)
        self._error = error

    def reset(self, **_: object) -> tuple[int, dict[str, object]]:
        return 0, {}

    def step(self, action: object) -> tuple[int, float, bool, bool, dict[str, object]]:
        return 0, 1.0, True, False, {"is_success": True}

    def close(self) -> None:
        raise self._error


class _Keeps(rlmesh.RunHooks):
    result: rlmesh.RunResult | None = None

    def on_run_end(self, result: rlmesh.RunResult) -> None:
        self.result = result


def _run(env: Any) -> rlmesh.RunResult | Exception | None:
    return rlmesh.Model(lambda _: 0).run(env, episodes=2, close_env=True)


def _route(env: Any) -> rlmesh.RunResult | Exception | None:
    (outcome,) = rlmesh.Model(lambda _: 0).run_routes([env], episodes=2, close_env=True)
    return outcome


def _bind(env: Any) -> rlmesh.RunResult | Exception | None:
    hooks = _Keeps()
    with rlmesh.Model(lambda _: 0).bind(env, hooks=hooks, close_env=True) as binding:
        for _ in range(2):
            binding.reset()
            binding.step()
    return hooks.result


@pytest.mark.parametrize("drive", [_run, _route, _bind])
def test_an_env_that_fails_to_close_leaves_the_results(drive: Any) -> None:
    with pytest.warns(RuntimeWarning, match="results are kept.*disk full") as said:
        result = drive(_FailsToClose(OSError("disk full")))
    assert len(said) == 1
    assert isinstance(result, rlmesh.RunResult)
    assert (result.num_episodes, result.success_rate) == (2, 1.0)


@pytest.mark.parametrize("drive", [_run, _route, _bind])
def test_warnings_as_errors_leave_the_results_too(drive: Any) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = drive(_FailsToClose(OSError("disk full")))
    assert isinstance(result, rlmesh.RunResult) and result.num_episodes == 2


@pytest.mark.filterwarnings("ignore:the results are kept")
def test_a_ctrl_c_that_the_env_takes_while_it_closes_is_raised() -> None:
    with pytest.raises(rlmesh.Interrupted) as interrupted:
        _run(_FailsToClose(KeyboardInterrupt()))
    assert interrupted.value.result.num_episodes == 2
    with pytest.raises(KeyboardInterrupt):
        _bind(_FailsToClose(KeyboardInterrupt()))
