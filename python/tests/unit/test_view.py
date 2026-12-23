from __future__ import annotations

import io
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import pytest
import rlmesh._rlmesh as native
from rlmesh._models import _view
from rlmesh._models._binding import Binding
from rlmesh._models._view import (
    FrameSources,
    View,
    ViewerDriver,
    _resolve_render,
    _to_hwc_u8,
    _ttys_can_quit,
    resolve_view,
)


def _resolved(spec: object) -> View:
    view = resolve_view(spec)
    assert view is not None
    return view


def _u8(frame: object) -> tuple[bytes, int, int, int]:
    out = _to_hwc_u8(frame)
    assert out is not None
    return out


def test_resolve_view_shorthands() -> None:
    assert resolve_view(None) is None
    assert resolve_view(False) is None
    assert resolve_view(True) == View()
    assert _resolved("terminal").backend == "terminal"
    assert _resolved("both").backend == "both"
    http = _resolved("http")
    assert http.backend == "http" and http.port == 8008
    assert _resolved("http:9000").port == 9000


def test_resolve_view_bad_port_raises() -> None:
    with pytest.raises(ValueError):
        resolve_view("http:nine")


def test_resolve_view_unknown_backend_raises() -> None:
    with pytest.raises(ValueError):
        resolve_view("web")


def test_view_validates_backend_and_port() -> None:
    with pytest.raises(ValueError):
        View(backend="termnal")
    with pytest.raises(ValueError):
        View(backend="http", port=99999)
    with pytest.raises(ValueError):
        View(backend="http", port=0)


def test_view_validates_fps_format_and_quality() -> None:
    with pytest.raises(ValueError, match="fps"):
        View(fps=0)
    with pytest.raises(ValueError, match="format"):
        View(format="gif")
    with pytest.raises(ValueError, match="quality"):
        View(quality=0)
    with pytest.raises(ValueError, match="quality"):
        View(quality=101)
    View(fps=1, format="png", quality=100)


def test_viewer_driver_feed_failure_warns_once_and_disables() -> None:
    from rlmesh._models._view import ViewerDriver

    class _BoomPV:
        def wants_frame(self) -> bool:
            raise RuntimeError("boom-feed")

        def close(self) -> None:
            pass

    driver = ViewerDriver(View())
    driver._pv = _BoomPV()
    with pytest.warns(UserWarning, match="disabled after feed error: boom-feed"):
        driver.feed(
            contract=None,
            client=None,
            obs=None,
            read=lambda o, i: None,
            steps=1,
            reward=0.0,
            outcome="",
        )
    assert driver._pv is None
    driver.feed(
        contract=None,
        client=None,
        obs=None,
        read=lambda o, i: None,
        steps=2,
        reward=0.0,
        outcome="",
    )


def test_to_hwc_u8_uint8_passthrough() -> None:
    arr = np.arange(2 * 2 * 3, dtype=np.uint8).reshape(2, 2, 3)
    data, h, w, c = _u8(arr)
    assert (h, w, c) == (2, 2, 3)
    assert data == arr.tobytes()


def test_to_hwc_u8_unit_float_scales() -> None:
    arr = np.zeros((1, 2, 3), dtype=np.float32)
    arr[0, 1, :] = 1.0
    data, h, w, c = _u8(arr)
    px = np.frombuffer(data, dtype=np.uint8).reshape(h, w, c)
    assert px[0, 0, 0] == 0
    assert px[0, 1, 0] == 255


def test_to_hwc_u8_signed_normalized_is_not_crushed() -> None:
    arr = np.array([[[-1.0, 0.0, 1.0]]], dtype=np.float32)
    data, h, w, c = _u8(arr)
    px = np.frombuffer(data, dtype=np.uint8).reshape(h, w, c)
    assert px[0, 0, 0] == 0
    assert 126 <= px[0, 0, 1] <= 129
    assert px[0, 0, 2] == 255


def test_to_hwc_u8_high_range_stretches() -> None:
    arr = np.array([[[0, 2000, 4000]]], dtype=np.float32)
    data, h, w, c = _u8(arr)
    px = np.frombuffer(data, dtype=np.uint8).reshape(h, w, c)
    assert px[0, 0, 0] == 0
    assert px[0, 0, 2] == 255
    assert 100 <= px[0, 0, 1] <= 160


def test_to_hwc_u8_rejects_non_image() -> None:
    assert _to_hwc_u8(np.zeros((4, 4))) is None
    assert _to_hwc_u8(np.zeros((2, 2, 5))) is None


def test_resolve_render_picks_convention_by_signature() -> None:
    class RemoteLike:
        def render(self, *, env_index: int) -> object:
            return ("remote", env_index)

    class GymLike:
        def render(self) -> object:
            return "gym"

    class NoRender:
        pass

    assert _resolve_render(RemoteLike())() == ("remote", 0)
    assert _resolve_render(GymLike())() == "gym"
    assert _resolve_render(NoRender())() is None


def test_pyviewer_api_smoke() -> None:
    from rlmesh._rlmesh import PyViewer

    pv = PyViewer(terminal=False, http_port=None, fps=30, format="jpeg", quality=75)
    pv.set_sources(["a", "b"], 0)
    assert pv.selected_source() == "a"
    pv.feed_hud(1, 0.5, "success")
    assert pv.should_quit() is False
    assert pv.warnings() == []
    pv.close()


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("port", 0, "View.port must be in 1..65535; got 0"),
        ("fps", 0, "View.fps must be >= 1; got 0"),
        ("quality", 0, "View.quality must be in 1..100; got 0"),
        ("step_hz", 0.0, "View.step_hz must be a finite rate > 0 or None; got 0.0"),
    ],
)
def test_view_refusals_name_the_field_and_the_value(
    field: str, value: float, message: str
) -> None:
    with pytest.raises(ValueError) as raised:
        cast(Any, View)(**{field: value})
    assert str(raised.value) == message


def test_view_validates_hold_and_step_hz() -> None:
    View(hold=True)
    View(hold=2.5)
    View(hold=0)
    View(step_hz=20.0)
    with pytest.raises(ValueError, match="hold"):
        View(hold=-1.0)
    with pytest.raises(ValueError, match="hold"):
        View(hold=float("inf"))
    with pytest.raises(ValueError, match="step_hz"):
        View(step_hz=0)
    with pytest.raises(ValueError, match="step_hz"):
        View(step_hz=float("nan"))


def test_frame_sources_default_to_the_first_image_role() -> None:
    def render() -> object:
        return None

    both = FrameSources(
        roles=("wrist", "agentview"), render_label="render", render=render
    )
    assert both.labels == ("render", "wrist", "agentview")
    assert both.default_label == "wrist"
    only_render = FrameSources(roles=(), render_label="render", render=render)
    assert only_render.default_label == "render"
    assert FrameSources(roles=(), render_label=None, render=None).default_label is None


class _FakePV:
    def __init__(self) -> None:
        self.sources: list[str] = []
        self.selected = 0
        self.frames: list[tuple[int, int]] = []
        self.outcomes: list[str] = []
        self.quit = False
        self.closed = False

    def warnings(self) -> list[str]:
        return []

    def set_sources(self, sources: list[str], default: int) -> None:
        self.sources, self.selected = sources, default

    def selected_source(self) -> str | None:
        return self.sources[self.selected] if self.sources else None

    def wants_frame(self) -> bool:
        return True

    def feed_frame(self, data: bytes, width: int, height: int, channels: int) -> None:
        self.frames.append((width, height))

    def feed_hud(self, steps: int, reward: float, outcome: str, **_: object) -> None:
        self.outcomes.append(outcome)

    def should_quit(self) -> bool:
        return self.quit

    def take_skip(self) -> bool:
        return False

    def close(self) -> None:
        self.closed = True


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.waits: list[float] = []
        self.script: dict[int, Callable[[], object]] = {}

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)
        self.now += seconds
        if action := self.script.get(len(self.waits)):
            action()


def _driver(
    monkeypatch: pytest.MonkeyPatch,
    view: View,
    clock: _Clock | None = None,
    interactive: bool | None = None,
) -> tuple[ViewerDriver, _FakePV]:
    clock = clock or _Clock()
    pv = _FakePV()
    monkeypatch.setattr(native, "PyViewer", lambda *a, **k: pv)
    monkeypatch.setattr(
        _view,
        "discover_frame_sources",
        lambda contract, client: FrameSources(
            roles=("wrist",),
            render_label="render",
            render=lambda: np.zeros((4, 6, 3), dtype=np.uint8),
        ),
    )
    driver = ViewerDriver(view, clock=clock, sleep=clock.sleep, interactive=interactive)
    driver.feed(
        contract=None,
        client=None,
        obs=np.zeros((2, 3, 3), dtype=np.uint8),
        read=lambda obs, item: obs,
        steps=7,
        reward=1.0,
        outcome="success",
    )
    return driver, pv


def test_viewer_selects_the_image_role_not_render_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, pv = _driver(monkeypatch, View())
    assert pv.sources == ["render", "wrist"]
    assert pv.selected_source() == "wrist"
    assert pv.frames == [(3, 2)]
    _, pv = _driver(monkeypatch, View(source="render"))
    assert pv.selected_source() == "render"


def test_a_render_that_raises_is_a_missing_frame_warned_once_per_episode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pv = _FakePV()
    monkeypatch.setattr(native, "PyViewer", lambda *a, **k: pv)

    def render() -> object:
        raise RuntimeError("no display")

    monkeypatch.setattr(
        _view,
        "discover_frame_sources",
        lambda contract, client: FrameSources(
            roles=(), render_label="render", render=render
        ),
    )
    driver = ViewerDriver(View(), clock=_Clock(), interactive=False)
    obs = np.zeros(2, np.float32)
    with pytest.warns(UserWarning) as caught:
        for episode, steps in [(0, 1), (0, 2), (1, 1), (1, 2)]:
            driver.feed(
                contract=None,
                client=None,
                obs=obs,
                read=lambda obs, item: obs,
                steps=steps,
                reward=0.0,
                outcome="running",
                episode=episode,
            )
    failed = [str(w.message) for w in caught if "failed to render" in str(w.message)]
    assert failed == [
        f"rlmesh view: the environment failed to render lane 0 at tick 1 of episode {e}: "
        "no display. The view goes on without that frame and does not warn again for this "
        "episode."
        for e in (0, 1)
    ]
    assert pv.frames == [] and pv.outcomes == ["running"] * 4
    assert not driver.quit_requested()


def test_viewer_closes_immediately_without_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _Clock()
    driver, pv = _driver(monkeypatch, View(backend="http"), clock)
    driver.close()
    assert clock.waits == []
    assert pv.closed and pv.outcomes == ["success"]


def test_viewer_hold_serves_the_final_frame_until_it_elapses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _Clock()
    driver, pv = _driver(monkeypatch, View(backend="http", hold=0.2), clock)
    driver.close()
    assert clock.waits == [0.05] * 4
    assert pv.closed
    assert pv.outcomes[-1] == "success [held]"
    assert len(pv.frames) == 2


def test_viewer_hold_redraws_on_source_switch_and_ends_on_quit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _Clock()
    driver, pv = _driver(
        monkeypatch, View(backend="http", hold=True), clock, interactive=True
    )
    clock.script = {
        3: lambda: setattr(pv, "selected", 0),
        6: lambda: setattr(pv, "quit", True),
    }
    driver.close()
    assert clock.waits == [0.05] * 6
    assert pv.closed
    assert pv.frames == [(3, 2), (3, 2), (6, 4)]


def test_unbounded_hold_without_a_way_to_quit_does_not_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    driver, pv = _driver(
        monkeypatch, View(backend="terminal", hold=True), interactive=False
    )
    with pytest.warns(UserWarning, match="hold=True needs an interactive terminal"):
        driver.close()
    assert pv.closed


def test_unbounded_http_hold_without_a_tty_does_not_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _Clock()
    driver, pv = _driver(
        monkeypatch, View(backend="http", hold=True), clock, interactive=False
    )
    _hold_quits_on_first_wait(clock, pv)
    with pytest.warns(UserWarning, match="hold=True needs an interactive terminal"):
        driver.close()
    assert pv.closed
    assert not _held(pv)


def test_bounded_http_hold_runs_without_a_tty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _Clock()
    driver, pv = _driver(
        monkeypatch, View(backend="http", hold=30.0), clock, interactive=False
    )
    _hold_quits_on_first_wait(clock, pv)
    driver.close()
    assert pv.closed and pv.outcomes[-1] == "success [held]"


def test_an_unbounded_hold_asks_the_ttys_whether_someone_can_quit() -> None:
    tty, pipe, closed = _Tty(), io.StringIO(), io.StringIO()
    closed.close()
    assert _ttys_can_quit("terminal", tty, tty)
    assert not _ttys_can_quit("terminal", tty, pipe)
    assert not _ttys_can_quit("terminal", pipe, tty)
    assert _ttys_can_quit("http", tty, pipe)
    assert not _ttys_can_quit("both", pipe, tty)
    assert not _ttys_can_quit("http", None, None)
    assert not _ttys_can_quit("http", closed, closed)


def _held(pv: _FakePV) -> bool:
    return any(o.endswith("[held]") for o in pv.outcomes)


class _Tty(io.StringIO):
    def isatty(self) -> bool:
        return True


def _hold_quits_on_first_wait(clock: _Clock, pv: _FakePV) -> None:
    clock.script = {1: lambda: setattr(pv, "quit", True)}


class _CrashEnv:
    def __init__(self) -> None:
        from rlmesh import spaces

        self.observation_space = spaces.Discrete(1)
        self.action_space = spaces.Discrete(1)

    def reset(
        self, *, seed: object = None, options: object = None
    ) -> tuple[int, dict[str, object]]:
        return 0, {}

    def step(self, action: object) -> tuple[int, float, bool, bool, dict[str, object]]:
        raise RuntimeError("env crashed")

    def close(self) -> None:
        self.closed = True


class _DoneEnv(_CrashEnv):
    def step(self, action: object) -> tuple[int, float, bool, bool, dict[str, object]]:
        return 0, 1.0, True, False, {}


def _held_binding(
    monkeypatch: pytest.MonkeyPatch, env: _CrashEnv | None = None
) -> tuple[Binding[Any, Any], _FakePV]:
    import rlmesh

    clock = _Clock()
    driver, pv = _driver(
        monkeypatch, View(backend="http", hold=True), clock, interactive=True
    )
    pv.sources, pv.selected = ["render"], 0
    _hold_quits_on_first_wait(clock, pv)
    binding = rlmesh.Model(lambda obs: 0).bind(env or _CrashEnv())
    binding._view = driver  # pyright: ignore[reportPrivateUsage]
    return binding, pv


@pytest.mark.parametrize("error", [RuntimeError("boom"), KeyboardInterrupt()])
def test_a_binding_exiting_on_an_error_skips_the_hold(
    monkeypatch: pytest.MonkeyPatch, error: BaseException
) -> None:
    binding, pv = _held_binding(monkeypatch)
    with pytest.raises(type(error)):
        with binding:
            raise error
    assert pv.closed
    assert not _held(pv)


def test_a_binding_exiting_on_a_crashed_step_skips_the_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    binding, pv = _held_binding(monkeypatch, _CrashEnv())
    with pytest.raises(Exception, match="env crashed"):
        with binding:
            binding.reset()
            binding.step()
    assert pv.closed and not _held(pv)


def test_close_after_a_failed_step_skips_the_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    binding, pv = _held_binding(monkeypatch)
    with pytest.raises(Exception, match="env crashed"):
        try:
            binding.reset()
            binding.step()
        finally:
            binding.close()
    assert pv.closed and not _held(pv)


def test_a_binding_ending_normally_still_holds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    binding, pv = _held_binding(monkeypatch, _DoneEnv())
    with binding:
        binding.reset()
        binding.step()
    assert pv.closed and _held(pv)


def test_hold_is_skipped_after_the_user_quit(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _Clock()
    driver, pv = _driver(monkeypatch, View(backend="http", hold=30.0), clock)
    pv.quit = True
    driver.feed(
        contract=None,
        client=None,
        obs=np.zeros((2, 3, 3), dtype=np.uint8),
        read=lambda obs, item: obs,
        steps=8,
        reward=1.0,
        outcome="",
    )
    assert driver.quit_requested()
    driver.close()
    assert clock.waits == []
    assert pv.closed


def test_step_hz_paces_steps_without_bursting() -> None:
    clock = _Clock()
    driver = ViewerDriver(View(step_hz=8.0), clock=clock, sleep=clock.sleep)
    slept = [driver.pace() for _ in range(6)]
    assert slept == [0.0] + [0.125] * 5
    assert clock.waits == [0.125] * 5
    clock.now += 1.0
    assert driver.pace() == 0.0
    assert driver.pace() == 0.125
    assert clock.waits == [0.125] * 6
    assert ViewerDriver(View(), clock=clock, sleep=clock.sleep).pace() == 0.0


@pytest.mark.parametrize(
    "port", ["+9000", "9_000", "90 00", "\u0669\u0660\u0660\u0660"]
)
def test_resolve_view_takes_only_ascii_digits_for_the_port(port: str) -> None:
    with pytest.raises(ValueError, match="invalid view port"):
        resolve_view(f"http:{port}")


def test_run_with_a_local_model_takes_view_false_as_none() -> None:
    import rlmesh

    class _Env:
        def __init__(self) -> None:
            from rlmesh import spaces

            self.observation_space = spaces.Discrete(1)
            self.action_space = spaces.Discrete(1)

        def reset(self, *, seed: object = None, options: object = None) -> Any:
            return 0, {}

        def step(self, action: object) -> Any:
            return 0, 1.0, True, False, {}

        def close(self) -> None:
            pass

    with pytest.raises(TypeError, match="view must be"):
        rlmesh.run(rlmesh.Model(lambda obs: 0), _Env(), view=cast("Any", 3))
    result = rlmesh.run(rlmesh.Model(lambda obs: 0), _Env(), view=False)
    assert result.num_episodes == 1
