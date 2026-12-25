"""The live viewer of a run. A failure in it warns and turns it off; it never breaks the run."""

from __future__ import annotations

import math
import sys
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

#: Public: the recorder's ``cameras`` and the viewer name the env's ``render()`` frame with it.
RENDER_SOURCE = "render"


@dataclass(frozen=True)
class FrameSources:
    """What a connected env can show, under the names the viewer and the recorder both use.

    Attributes:
        roles: The env's declared image roles.
        render_label: The name of its ``render()`` frame: ``"render"``, or ``"render()"`` when a
            role has that name. ``None`` without an rgb render mode.
        render: Returns the ``render()`` frame, or ``None``.
    """

    roles: tuple[str, ...]
    render_label: str | None
    render: Callable[[], object] | None

    @property
    def labels(self) -> tuple[str, ...]:
        """Every source's name, ``render()`` first."""
        head = (self.render_label,) if self.render_label is not None else ()
        return head + self.roles

    @property
    def default_label(self) -> str | None:
        """The first image role; ``render()``, which costs a round trip per frame, only without one."""
        if self.roles:
            return self.roles[0]
        return self.render_label


def discover_frame_sources(contract: Any, client: Any) -> FrameSources:
    from ._read import env_image_roles

    roles = tuple(env_image_roles(contract))
    render_mode = getattr(client, "render_mode", None)
    if not (isinstance(render_mode, str) and "rgb" in render_mode.lower()):
        return FrameSources(roles=roles, render_label=None, render=None)
    label = f"{RENDER_SOURCE}()" if RENDER_SOURCE in roles else RENDER_SOURCE
    return FrameSources(roles=roles, render_label=label, render=_resolve_render(client))


@dataclass(frozen=True)
class View:
    """How to show a run live: ``view=`` of ``run`` and ``bind``.

    ``"terminal"``, ``"http"``, ``"http:9000"`` and ``"both"`` do for the common cases.

    Attributes:
        backend: ``"terminal"``, ``"http"`` (a local web page) or ``"both"``.
        port: The web page's port.
        fps: The most frames drawn per second. The run itself is not slowed; see ``step_hz``.
        source: The source shown first, by name; ``None`` is the first image role, else ``render()``.
        format: The web page's frames: ``"jpeg"`` or ``"png"``.
        quality: JPEG quality, 1 to 100.
        hold: Keep the last frame up after the run: ``True`` until you quit, or at most this many
            seconds. ``True`` needs a terminal to quit from and is skipped without one. A run
            that failed is not held.
        step_hz: Run at most this many env steps per second, to watch a fast simulation at its
            real rate. Lost time is not made up.
    """

    backend: str = "terminal"
    port: int = 8008
    fps: int = 30
    source: str | None = None
    format: str = "jpeg"
    quality: int = 75
    hold: bool | float = False
    step_hz: float | None = None

    def __post_init__(self) -> None:
        if self.backend not in ("terminal", "http", "both"):
            raise ValueError(
                f"View.backend must be 'terminal', 'http', or 'both'; got {self.backend!r}"
            )
        if not 0 < self.port < 65536:
            raise ValueError(f"View.port must be in 1..65535; got {self.port}")
        if self.fps < 1:
            raise ValueError(f"View.fps must be >= 1; got {self.fps}")
        if self.format not in ("jpeg", "png"):
            raise ValueError(
                f"View.format must be 'jpeg' or 'png'; got {self.format!r}"
            )
        if not 1 <= self.quality <= 100:
            raise ValueError(f"View.quality must be in 1..100; got {self.quality}")
        if not isinstance(self.hold, bool) and not (
            math.isfinite(self.hold) and self.hold >= 0
        ):
            raise ValueError(
                "View.hold must be a bool or a finite number of seconds >= 0; "
                f"got {self.hold!r}"
            )
        if self.step_hz is not None and not (
            math.isfinite(self.step_hz) and self.step_hz > 0
        ):
            raise ValueError(
                f"View.step_hz must be a finite rate > 0 or None; got {self.step_hz!r}"
            )


def resolve_view(view: object) -> View | None:
    if view is None or view is False:
        return None
    if view is True:
        return View()
    if isinstance(view, View):
        return view
    if isinstance(view, str):
        spec = view.strip().lower()
        if spec in ("", "terminal", "term", "tty"):
            return View(backend="terminal")
        if spec == "both":
            return View(backend="both")
        if spec == "http" or spec.startswith("http:"):
            _, _, tail = spec.partition(":")
            if not tail:
                return View(backend="http")
            # ASCII digits only: int() would also take signs, separators
            # and other scripts' digits.
            if not (tail.isascii() and tail.isdigit()):
                raise ValueError(
                    f"invalid view port {tail!r} in view={view!r}; use 'http:PORT' "
                    "with an integer port"
                )
            return View(backend="http", port=int(tail))
        raise ValueError(
            f"unrecognized view={view!r}; use 'terminal', 'http', 'http:PORT', "
            "'both', or a View(...)"
        )
    raise TypeError(f"view must be str, bool, View, or None; got {type(view).__name__}")


class ViewerDriver:
    """``interactive`` says whether someone can quit an unbounded hold, instead of asking the terminal."""

    def __init__(
        self,
        view: View,
        *,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
        interactive: bool | None = None,
    ) -> None:
        self._view = view
        self._clock = clock
        self._sleep = sleep
        self._interactive = interactive
        self._pv: Any = None
        self._items: dict[str, Any] = {}
        self._render_ok = False
        self._render_label = RENDER_SOURCE
        self._render_call: Callable[[], object] | None = None
        self._render_warned: int | None = None
        self._disabled = False
        self._quit = False
        self._frame_w = 0
        self._frame_h = 0
        self._last_obs: object = None
        self._last_read: Callable[[object, object], object] | None = None
        self._last_hud: dict[str, Any] | None = None
        self._drawn_source: str | None = None
        self._next_step_t: float | None = None

    def _ensure(self, contract: Any, client: Any) -> None:
        if self._pv is not None or self._disabled:
            return
        try:
            from ..adapters import Image

            discovered = discover_frame_sources(contract, client)
            for role in discovered.roles:
                self._items[role] = Image(role, layout="hwc")

            self._render_ok = discovered.render_label is not None
            if discovered.render_label is not None:
                self._render_label = discovered.render_label
                self._render_call = discovered.render

            sources = list(discovered.labels)
            if not sources:
                warnings.warn(
                    "rlmesh view: env declares no image roles and has no rgb "
                    "render mode; viewer disabled.",
                    stacklevel=2,
                )
                self._disabled = True
                return

            from .._rlmesh import PyViewer

            terminal = self._view.backend in ("terminal", "both")
            http_port = (
                self._view.port if self._view.backend in ("http", "both") else None
            )
            self._pv = PyViewer(
                terminal=terminal,
                http_port=http_port,
                fps=self._view.fps,
                format=self._view.format,
                quality=self._view.quality,
            )
            for warning in self._pv.warnings():
                warnings.warn(f"rlmesh view: {warning}", stacklevel=2)
            wanted = (
                self._view.source
                if self._view.source in sources
                else discovered.default_label
            )
            self._pv.set_sources(sources, sources.index(wanted) if wanted else 0)
        except Exception as exc:
            warnings.warn(
                f"rlmesh view: disabled after setup error: {exc}", stacklevel=2
            )
            self._disabled = True
            self._pv = None

    def feed(
        self,
        *,
        contract: Any,
        client: Any,
        obs: object,
        read: Callable[[object, object], object],
        steps: int,
        reward: float,
        outcome: str,
        model_ms: float = 0.0,
        env_ms: float = 0.0,
        sps: float = 0.0,
        elapsed_s: float = 0.0,
        episode: int = 0,
        episodes: int = 0,
        seed: int | None = None,
        chunk_pos: int = 0,
        chunk_len: int = 0,
    ) -> None:
        self._ensure(contract, client)
        if self._pv is None:
            return
        self._last_obs, self._last_read = obs, read
        self._last_hud = {
            "steps": steps,
            "reward": reward,
            "outcome": outcome,
            "model_ms": model_ms,
            "env_ms": env_ms,
            "sps": sps,
            "elapsed_s": elapsed_s,
            "episode": episode,
            "episodes": episodes,
            "seed": seed if seed is not None else -1,
            "chunk_pos": chunk_pos,
            "chunk_len": chunk_len,
        }
        try:
            if self._pv.wants_frame():
                self._draw(obs, read, self._pv.selected_source())
            self._feed_hud()
            if self._pv.should_quit():
                self._quit = True
        except Exception as exc:
            warnings.warn(
                f"rlmesh view: disabled after feed error: {exc}", stacklevel=2
            )
            self._disabled = True
            pv, self._pv = self._pv, None
            if pv is not None:
                try:
                    pv.close()
                except Exception:
                    pass

    def _draw(
        self,
        obs: object,
        read: Callable[[object, object], object],
        selected: str | None,
    ) -> None:
        frame = self._frame_for(obs, read, selected)
        if frame is None:
            return
        converted = _to_hwc_u8(frame)
        if converted is None:
            return
        data, height, width, channels = converted
        self._frame_w, self._frame_h = width, height
        self._drawn_source = selected
        self._pv.feed_frame(data, width, height, channels)

    def _feed_hud(self, outcome_suffix: str = "") -> None:
        hud = self._last_hud
        if hud is None:
            return
        self._pv.feed_hud(
            hud["steps"],
            hud["reward"],
            f"{hud['outcome']} {outcome_suffix}".strip(),
            model_ms=hud["model_ms"],
            env_ms=hud["env_ms"],
            sps=hud["sps"],
            elapsed_s=hud["elapsed_s"],
            episode=hud["episode"],
            episodes=hud["episodes"],
            seed=hud["seed"],
            width=self._frame_w,
            height=self._frame_h,
            chunk_pos=hud["chunk_pos"],
            chunk_len=hud["chunk_len"],
        )

    def pace(self) -> float:
        """Wait for the next step under :attr:`View.step_hz`; a late step starts the schedule again, with no burst."""
        hz = self._view.step_hz
        if hz is None or self._quit:
            return 0.0
        period = 1.0 / hz
        now = self._clock()
        due = self._next_step_t
        if due is None or due < now:
            self._next_step_t = now + period
            return 0.0
        self._sleep(due - now)
        self._next_step_t = due + period
        return due - now

    def quit_requested(self) -> bool:
        return self._quit

    def _frame_for(
        self,
        obs: object,
        read: Callable[[object, object], object],
        selected: str | None,
    ) -> object:
        if selected is None:
            return None
        if selected == self._render_label and self._render_call is not None:
            try:
                return self._render_call()
            except Exception as exc:
                self._missed_render(exc)
                return None
        item = self._items.get(selected)
        return read(obs, item) if item is not None else None

    def _missed_render(self, exc: Exception) -> None:
        hud = self._last_hud or {}
        episode = hud.get("episode", 0)
        if self._render_warned == episode:
            return
        self._render_warned = episode
        warnings.warn(
            "rlmesh view: the environment failed to render lane 0 at tick "
            f"{hud.get('steps', 0)} of episode {episode}: {exc}. The view goes on without "
            "that frame and does not warn again for this episode.",
            stacklevel=2,
        )

    def consume_skip(self) -> bool:
        if self._pv is None:
            return False
        try:
            return bool(self._pv.take_skip())
        except Exception:
            return False

    def close(self, *, hold: bool = True) -> None:
        """``hold=False`` when the run failed, so that its error is not held back."""
        self._disabled = True
        if self._pv is not None:
            try:
                if hold:
                    self._hold()
            finally:
                try:
                    self._pv.close()
                finally:
                    self._pv = None

    def _hold(self) -> None:
        hold = self._view.hold
        if hold is False or self._quit or self._last_hud is None:
            return
        if hold is True and not self._quittable():
            warnings.warn(
                "rlmesh view: hold=True needs an interactive terminal to quit "
                "from (pass a number of seconds to hold without one); closing "
                "the viewer instead.",
                stacklevel=3,
            )
            return
        deadline = None if hold is True else self._clock() + float(hold)
        if deadline is not None and deadline <= self._clock():
            return
        pv = self._pv
        try:
            self._feed_hud("[held]")
            redraw = True
            while not pv.should_quit():
                if deadline is not None and self._clock() >= deadline:
                    break
                selected = pv.selected_source()
                if (redraw or selected != self._drawn_source) and pv.wants_frame():
                    redraw = False
                    if self._last_read is not None:
                        self._draw(self._last_obs, self._last_read, selected)
                    self._feed_hud("[held]")
                self._sleep(0.05)
        except KeyboardInterrupt:
            pass
        except Exception as exc:
            warnings.warn(f"rlmesh view: hold ended after error: {exc}", stacklevel=3)

    def _quittable(self) -> bool:
        if self._interactive is not None:
            return self._interactive
        return _ttys_can_quit(self._view.backend, sys.stdin, sys.stdout)


def _ttys_can_quit(backend: str, stdin: Any, stdout: Any) -> bool:
    """The web page has a quit button, but without a terminal on stdin nobody is there to press it."""
    try:
        if backend in ("http", "both"):
            return bool(stdin.isatty())
        return bool(stdin.isatty() and stdout.isatty())
    except (AttributeError, ValueError):
        return False


def _resolve_render(client: Any) -> Callable[[], object]:
    """By signature, not by trying: that would also catch a ``TypeError`` raised inside ``render()``."""
    import inspect

    render = getattr(client, "render", None)
    if render is None:
        return lambda: None
    try:
        params = inspect.signature(render).parameters
        wants_index = "env_index" in params or any(
            p.kind is p.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        wants_index = False
    if wants_index:
        return lambda: render(env_index=0)
    return lambda: render()


def normalize_frame(frame: object) -> Any:
    """A camera frame as a contiguous uint8 HWC array, ``None`` when it is not an image of 1, 3 or 4 channels.

    A float frame's range is guessed: ``[0, 1]``, ``[-1, 1]``, ``[0, 255]``, else its own minimum and maximum.
    """
    import numpy as np

    array: Any = frame
    if hasattr(array, "detach"):
        array = array.detach().to("cpu").numpy()
    array = np.asarray(array)
    if array.ndim != 3 or array.shape[2] not in (1, 3, 4):
        return None
    if array.dtype != np.uint8:
        a: Any = array.astype(np.float64)
        lo = float(a.min()) if a.size else 0.0
        hi = float(a.max()) if a.size else 0.0
        if lo >= 0.0 and hi <= 1.0 + 1e-6:
            a = a * 255.0
        elif lo >= -1.0 - 1e-6 and hi <= 1.0 + 1e-6:
            a = (a + 1.0) * 127.5
        elif not (lo >= 0.0 and hi <= 255.0 + 1e-6):
            span = hi - lo
            a = (a - lo) * (255.0 / span) if span > 1e-12 else a - lo
        array = a.clip(0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(array)


def _to_hwc_u8(frame: object) -> tuple[bytes, int, int, int] | None:
    array = normalize_frame(frame)
    if array is None:
        return None
    height, width, channels = (int(dim) for dim in array.shape)
    return array.tobytes(), height, width, channels
