from __future__ import annotations

import contextlib
import difflib
import os
import sys
import threading
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TypeVar, cast

from ._coerce import RANDOM_SAMPLE
from ._connect import (
    adapter_env_bridge,
)
from ._read import Reader, resolve_read_adapter
from ._resolve import resolve_adapter
from ._view import FrameSources, discover_frame_sources

if TYPE_CHECKING:
    from rlmesh._rlmesh import Advisory, ClockSummary


__all__ = [
    "RANDOM_SAMPLE",
    "EndEpisode",
    "EpisodeResult",
    "EvalReport",
    "Interrupted",
    "RunHooks",
    "RunResult",
    "StepEvent",
    "StopRun",
    "TelemetryRow",
    "WallRun",
    "resolve_adapter",
]

ObsT = TypeVar("ObsT")
ActT = TypeVar("ActT")


def success_rate(outcomes: Iterable[bool | None]) -> float | None:
    """An unknown outcome counts as a failure; ``None`` when no episode reported one."""
    flags = list(outcomes)
    if all(flag is None for flag in flags):
        return None
    return sum(1 for flag in flags if flag) / len(flags)


@dataclass(frozen=True)
class EpisodeResult:
    """The outcome of one episode.

    Attributes:
        index: Its place in the run, from 0.
        seed: The seed it was reset with, or ``None``.
        steps: Env steps taken.
        reward: Total reward.
        terminated: Whether the env reported a terminal state.
        truncated: Whether it was cut short, by the env, a cap or a hook. The env's own truncation
            and a cap look the same: compare ``steps`` or ``duration_s`` with the cap you gave.
        success: What the env reported in the last step's ``info``, under ``is_success``,
            ``success`` or ``task_success``; ``None`` when it reported nothing. Never inferred from
            ``terminated``.
        duration_s: Seconds from its reset to its end.
        predict_ms: Mean time per step spent in ``predict``, a chunk's spread over the steps it
            served. ``None`` when no step was timed.
        step_ms: Mean time per env step, round trip included.
        trial: Its trial ordinal, ``trial_index_base + index``, also for an env that does not
            take the option. ``None`` for a hand-driven reset without one and for an env that
            resets itself.
        end_reason: The reason of the :class:`EndEpisode` or :class:`StopRun` that ended it;
            ``None`` for any other end, a cap's among them.
    """

    index: int
    seed: int | None
    steps: int
    reward: float
    terminated: bool
    truncated: bool
    success: bool | None = None
    duration_s: float = 0.0
    predict_ms: float | None = None
    step_ms: float | None = None
    trial: int | None = None
    end_reason: str | None = None


@dataclass(frozen=True)
class TelemetryRow:
    """One measured series of a run, such as ``model.predict`` / ``rpc.total``.

    ``rpc.total`` is a call's round trip and ``endpoint.total`` the other side's part of it, split
    into ``endpoint.queue``, ``endpoint.decode``, ``endpoint.user`` and ``endpoint.encode``.
    ``predict.adapter`` is the adapter's share of ``endpoint.user``. ``runner.round`` is one full
    predict and step, ``runner.wait`` the waits for more copies to share a predict,
    ``predict.in_flight`` the model's calls in progress, ``held.episodes`` and ``held.bytes`` the
    frame stacks it keeps, and ``lane.skew`` how far apart a vector env's lanes finish. A series
    nobody measured has no row.

    Attributes:
        op: The operation, such as ``model.predict`` or ``env.step``.
        component: Who measured it: ``model``, ``env`` or ``runner``.
        metric: The series, such as ``rpc.total``.
        unit: ``ms``, ``bytes`` or ``count``.
        count: Samples in this row.
        avg: Mean.
        p50: Median.
        p95: 95th percentile.
        p99: 99th percentile.
    """

    op: str
    component: str
    metric: str
    unit: str
    count: int
    avg: float
    p50: float
    p95: float
    p99: float


@dataclass(frozen=True)
class WallRun:
    """What a :meth:`Model.run` on ``Clock.wall()`` counted: :attr:`RunResult.wall`.

    Experimental.
    """

    #: Seconds, the time it waited or stood parked included.
    duration: float
    starts: int
    completions: int
    #: Starts skipped, by reason, every reason present: ``busy_skip`` (the
    #: model was still predicting), ``waiting_for`` (an input it reads has not
    #: arrived yet), ``stale_input`` (an input is older than ``max_age``),
    #: ``decode`` (an input did not decode), ``no_lease`` (the robot was not
    #: armed, or not yet given to the run), ``publisher_gone`` (the robot left)
    #: and ``parked`` (a higher class had one of its parts).
    skipped: Mapping[str, int]
    #: One for each part the run commands.
    chunks_sent: int
    #: Predicted chunks dropped whole, for every part, by reason, every reason
    #: present: ``lease_changed`` (the robot was stopped or changed hands while
    #: the model predicted) and ``not_finite`` (an action held NaN, an
    #: infinity, or a rotation with no direction: near zero, or two columns
    #: nearly parallel).
    dropped: Mapping[str, int]
    #: Chunks the robot refused, by reason, as it last reported them (once a
    #: second), such as ``invalid_value``, ``too_old`` or ``clock_uncertain``.
    #: Empty when it refused none. A run whose robot took no chunk at all
    #: raises :class:`RuntimeError`.
    refused: Mapping[str, int]
    #: Starts a shadow run predicted, sending nothing.
    shadow_predictions: int
    #: Gripper values the model gave below 0 or above 1, sent as 0 or 1.
    clamped: int
    #: Steps of a delta command the robot was not given, between two it was:
    #: every one is distance it did not go. ``None`` for a run that commands no
    #: delta, or on a robot whose reports it may not read.
    lost_steps: int | None
    #: From a start's snapshot to the end of its predict.
    latency_p50_ms: float | None
    latency_p99_ms: float | None
    latency_max_ms: float | None
    #: The model fell behind the replan rate.
    drifting: bool
    #: How long the run commanded nothing because a higher class took one of
    #: its parts, in seconds: from the first part taken until it held them all
    #: again.
    parked: float
    #: What the run waited for as it ended, when it never predicted or had
    #: stopped to: an input, whoever holds the robot, a robot not armed.
    waited_for: str | None = None

    def __str__(self) -> str:
        if self.starts == 0:
            text = f"no predict in {self.duration:.1f} s on the wall clock"
        else:
            text = (
                f"{self.duration:.1f} s on the wall clock, {self.completions} predicts, "
                f"{self.chunks_sent} chunks sent"
            )
            if dropped := sum(self.dropped.values()):
                text += f", {dropped} dropped"
            if refused := sum(self.refused.values()):
                text += f", {refused} refused by the robot"
            if self.lost_steps:
                text += f", {self.lost_steps} of its delta steps lost"
            if self.clamped:
                text += f", {self.clamped} gripper values clamped"
            if self.parked:
                text += f", parked {self.parked:.1f} s"
        return text if self.waited_for is None else f"{text}: {self.waited_for}"


@dataclass(frozen=True)
class RunResult:
    """What a :meth:`Model.run` returns."""

    #: The completed episodes by :attr:`~EpisodeResult.index`, which is the order of the seeds.
    #: With several lanes they may finish in another order, and :class:`RunHooks` see that one.
    episodes: tuple[EpisodeResult, ...] = ()
    #: Empty for a binding.
    telemetry: tuple[TelemetryRow, ...] = ()
    #: What the adapter tolerated or applied for this env, such as a zero-filled camera.
    advisories: tuple[Advisory, ...] = ()
    #: The reason of the :class:`StopRun` that ended it, else ``None``.
    stop_reason: str | None = None
    #: What the run's :class:`~rlmesh.Clock` resolved to. ``None`` for a binding's result and a
    #: loaded one.
    clock: ClockSummary | None = None
    #: Set for a run on ``Clock.wall()``, which has no episodes.
    wall: WallRun | None = None

    @property
    def num_episodes(self) -> int:
        """How many episodes it holds."""
        return len(self.episodes)

    @property
    def total_steps(self) -> int:
        """Env steps of all episodes."""
        return sum(e.steps for e in self.episodes)

    @property
    def mean_reward(self) -> float:
        """Mean total reward per episode (``0.0`` when empty)."""
        if not self.episodes:
            return 0.0
        return sum(e.reward for e in self.episodes) / len(self.episodes)

    @property
    def success_rate(self) -> float | None:
        """Successes over episodes, or ``None`` when no episode reported an outcome.

        An env reports it in the ``info`` of an episode's last step: the first of ``is_success``,
        ``success`` and ``task_success`` that holds a bool or a number.
        An episode that reported none counts as a failure; ``terminated`` says nothing about it.
        """
        return success_rate(e.success for e in self.episodes)

    def format_telemetry(self) -> str:
        """The :attr:`telemetry` as a text table: where the run's time went."""
        if not self.telemetry:
            return "(no telemetry recorded)"
        header = ("op", "metric", "unit", "count", "avg", "p50", "p95", "p99")
        rows = [
            (
                r.op,
                r.metric,
                r.unit,
                str(r.count),
                f"{r.avg:.2f}",
                f"{r.p50:.2f}",
                f"{r.p95:.2f}",
                f"{r.p99:.2f}",
            )
            for r in self.telemetry
        ]
        widths = [
            max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(header)
        ]

        def line(cells: tuple[str, ...]) -> str:
            return "  ".join(
                cell.ljust(width) if i < 3 else cell.rjust(width)
                for i, (cell, width) in enumerate(zip(cells, widths, strict=True))
            )

        return "\n".join([line(header), *(line(row) for row in rows)])

    def save(
        self,
        path: str | os.PathLike[str],
        *,
        model: str = "model",
        env: str = "env",
        config: Mapping[str, Any] | None = None,
    ) -> Path:
        """Write an ``rlmesh.result.v1`` bundle, a folder or a ``.zip``, and return its path.

        It keeps each episode's outcome, not its trial or its latency. For media, use
        :meth:`Recorder.capture <rlmesh.Recorder.capture>`. A run on ``Clock.wall()`` has no
        episodes and raises ``ValueError``.
        """
        from ..recorder import Recorder

        with Recorder() as recorder:
            recorder.add(
                self, model=model, env=env, config=dict(config) if config else None
            )
            return recorder.export(Path(path))

    @classmethod
    def load(
        cls, path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]]
    ) -> RunResult:
        """The result in the bundles at ``path``: one, a folder of them, or a list.

        Episodes are indexed afresh, those left out of the metrics are dropped, and the telemetry is
        merged per series, its percentiles as means weighted by count. Bundles of several models
        raise ``ValueError``; use :class:`EvalReport`.
        """
        from .._rlmesh import load_run_result
        from ._facade import result_from_native

        return result_from_native(load_run_result(_bundle_paths(path)))

    @classmethod
    def merge(cls, results: Iterable[RunResult]) -> RunResult:
        """Several results as one, such as those of :meth:`Model.run_routes <rlmesh.Model.run_routes>`.

        Experimental. Episodes are indexed afresh; telemetry is merged as :meth:`load` does. When the
        clocks differ, the first one is kept with a note on each. A result of ``Clock.wall()``
        raises ``ValueError``.
        """
        from .._rlmesh import merge_clocks, merge_telemetry

        results = list(results)
        if any(result.wall is not None for result in results):
            raise ValueError(
                "a run on the wall clock has no episodes to merge: read each result's wall"
            )
        episodes = [e for result in results for e in result.episodes]
        advisories: list[Advisory] = []
        for advisory in (a for result in results for a in result.advisories):
            if advisory not in advisories:
                advisories.append(advisory)
        rows = [asdict(row) for result in results for row in result.telemetry]
        return cls(
            episodes=tuple(replace(e, index=i) for i, e in enumerate(episodes)),
            telemetry=tuple(TelemetryRow(**row) for row in merge_telemetry(rows)),
            advisories=tuple(advisories),
            stop_reason=next(
                (r.stop_reason for r in results if r.stop_reason is not None), None
            ),
            clock=merge_clocks([r.clock for r in results]),
        )

    def __repr__(self) -> str:
        if self.wall is not None:
            return f"RunResult({self.wall})"
        return (
            f"RunResult(episodes={self.num_episodes}, mean_reward={self.mean_reward:.3f}, "
            f"total_steps={self.total_steps})"
        )


def _bundle_paths(
    path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
) -> list[str]:
    paths = [path] if isinstance(path, (str, os.PathLike)) else path
    return [os.fspath(p) for p in paths]


class EvalReport:
    """Success and telemetry of saved ``rlmesh.result.v1`` bundles, per model.

    Experimental. Per task, per suite (a workload's ``config["suite"]``) and overall, with a
    Wilson 95% interval. An episode that reported no outcome counts as a failure and is listed
    as ``unknown``.
    """

    def __init__(self, document: dict[str, Any], table: str) -> None:
        self._document = document
        self._table = table

    @classmethod
    def load(
        cls, path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]]
    ) -> EvalReport:
        """The report of the bundles at ``path``, given as to :meth:`RunResult.load`."""
        import json

        from .._rlmesh import eval_report

        document, table = eval_report(_bundle_paths(path))
        return cls(json.loads(document), table)

    def to_dict(self) -> dict[str, Any]:
        """The report as JSON-native data: ``{"models": [...]}``."""
        import copy

        return copy.deepcopy(self._document)

    def format_table(self) -> str:
        """The report as text tables, one per model."""
        return self._table

    def __str__(self) -> str:
        return self._table


class Interrupted(KeyboardInterrupt):
    """Ctrl-C during :meth:`Model.run <rlmesh.Model.run>`, with the finished episodes in :attr:`result`.

    A ``KeyboardInterrupt``, so code that stops on Ctrl-C still stops.
    """

    def __init__(self, result: RunResult) -> None:
        super().__init__(
            f"run interrupted after {result.num_episodes} completed episode(s)"
            if result.wall is None
            else f"run interrupted: {result.wall}"
        )
        self.result = result


class EndEpisode(Exception):  # noqa: N818
    """Raised by a run hook to end the current episode and go on to the next.

    Raise it from :meth:`RunHooks.on_step`, :meth:`~RunHooks.on_episode_start` or a transform;
    from another hook it is an ordinary error. The episode is truncated at that tick, and an
    action being transformed is not sent. On a vector env it ends one lane; an env that resets
    its own lanes cannot end one, and the run fails.

    Args:
        reason: Recorded as :attr:`EpisodeResult.end_reason`.
    """

    def __init__(self, reason: str | None = None) -> None:
        super().__init__(*(() if reason is None else (reason,)))
        self.reason = reason


class StopRun(Exception):  # noqa: N818
    """Raised by a run hook to end the run cleanly: it returns its result instead of raising.

    Raise it where :class:`EndEpisode` may be, or from :meth:`RunHooks.on_run_start` or
    :meth:`RunHooks.on_episode_end`. Running episodes are truncated. On a binding it ends the
    episode and leaves the binding open.

    Args:
        reason: Recorded as :attr:`RunResult.stop_reason`.
    """

    def __init__(self, reason: str | None = None) -> None:
        super().__init__(*(() if reason is None else (reason,)))
        self.reason = reason


@dataclass(frozen=True)
class StepEvent:
    """One env step, passed to :meth:`RunHooks.on_step`.

    Attributes:
        episode: 0-based episode index.
        seed: The episode's reset seed, or ``None``.
        step: 0-based step index within the episode.
        observation: What the action was predicted from, before the step.
        action: What the env received.
        reward: The step's reward.
        terminated: Whether the env reported a terminal state on this step.
        truncated: Whether this step truncated the episode.
        info: The step's ``info``. From a vector env, the lane's own entry of every list or array with
            one entry per lane, and every other value as it is.
        predict_ms: Time in the predicts since the step before. Zero while a chunk is replayed;
            with a latency, the next chunk's predict is on the step it landed on. The lanes of a
            vector env share it, and ``step_ms``.
        step_ms: Time of the env's ``step``, round trip included.
        read: ``event.read(role)`` reads one role off ``observation``; see :meth:`Binding.read`.
        final_observation: The observation the last step returned, which no action follows, before
            any transform. ``None`` on every other step.
    """

    episode: int
    seed: int | None
    step: int
    observation: Any
    action: Any
    reward: float
    terminated: bool
    truncated: bool
    info: Mapping[str, Any]
    predict_ms: float
    step_ms: float
    read: Callable[[object], object]
    final_observation: Any = None


class RunContext(Protocol):
    """What a run gives its hooks, in :meth:`RunHooks.on_run_start`; a :class:`~rlmesh.Binding` is one.

    ``frame_sources`` includes the env's ``render()`` only for a local env object or a binding.
    """

    @property
    def contract(self) -> Any: ...

    @property
    def num_envs(self) -> int: ...

    def read(self, observation: object, item: object) -> Any: ...

    def frame_sources(self) -> FrameSources: ...


class RunHooks:
    """Callbacks of a run: subclass, override any, and pass one or a list as ``hooks=``.

    They run inline, so a slow one slows the loop. An exception aborts the run, and
    :meth:`on_run_end` is still called once. To end an episode or the run without an error, raise
    :class:`EndEpisode` or :class:`StopRun`. In a list, one raised from :meth:`on_run_start`,
    :meth:`on_episode_start`, :meth:`on_step` or :meth:`on_episode_end` waits until every hook
    was called; then the first :class:`StopRun` counts, or else the first :class:`EndEpisode`.

    On ``Clock.wall()`` there are no episodes: :meth:`on_episode_start` and
    :meth:`on_episode_end` are never called, an observation holds only the parts the model
    reads, and ``EndEpisode`` ends the run.
    """

    def on_run_start(self, context: RunContext) -> None:
        """Called once, before the first episode."""

    def on_episode_start(self, *, episode: int, seed: int | None) -> None:
        """Called after each episode's reset, with its 0-based index."""

    def on_step(self, event: StepEvent) -> None:
        """Called after each env step.

        On ``Clock.wall()``, called after each predict, once its chunk is sent or, in shadow, checked:
        ``event.step`` counts the predicts, ``action`` is the chunk's first action, and the reward
        and flags are empty.
        """

    def on_episode_end(self, result: EpisodeResult) -> None:
        """Called with each completed episode."""

    def on_run_end(self, result: RunResult) -> None:
        """Called exactly once, also on an error or interrupt, with what completed."""

    def transform_observation(
        self, observation: Any, *, episode: int, step: int
    ) -> Any | None:
        """Replace one lane's observation before the model sees it (Experimental); ``None`` keeps it.

        Called for each reset and each step that does not end the episode. ``step`` counts the steps
        taken, 0 at the reset. :meth:`on_step` reports the observation the model saw.

        On ``Clock.wall()``, called for each predict, with its count as ``step``. Raising
        :class:`StopRun` here ends the run before the model predicts.
        """
        return None

    def transform_action(self, action: Any, *, episode: int, step: int) -> Any | None:
        """Replace one lane's action before the env receives it (Experimental); ``None`` keeps it.

        Also called for an action passed to :meth:`Binding.step <rlmesh.Binding.step>`.
        :meth:`on_step` reports the action the env received.

        On ``Clock.wall()``, called for each action of a chunk before the chunk is sent, with the
        predict's count as ``step``. Raising :class:`StopRun` here sends none of that chunk.
        """
        return None


def overrides_transforms(hooks: RunHooks) -> bool:
    if isinstance(hooks, _HookList):
        return any(overrides_transforms(hook) for hook in hooks.hooks)
    kind = type(hooks)
    return (
        kind.transform_observation is not RunHooks.transform_observation
        or kind.transform_action is not RunHooks.transform_action
    )


def action_transformer(hooks: RunHooks) -> str | None:
    if isinstance(hooks, _HookList):
        return next(
            (
                name
                for hook in hooks.hooks
                if (name := action_transformer(hook)) is not None
            ),
            None,
        )
    kind = type(hooks)
    if kind.transform_action is RunHooks.transform_action:
        return None
    return kind.__qualname__


def artifact_tap(hooks: RunHooks | None) -> Any:
    listed = hooks.hooks if isinstance(hooks, _HookList) else (hooks,)
    return next(
        (
            tap
            for hook in listed
            if (tap := getattr(hook, "_artifact_tap", None)) is not None
        ),
        None,
    )


HooksArg = RunHooks | Sequence[RunHooks] | None


class _HookList(RunHooks):
    """``on_run_end`` reaches every hook, and the first exception is raised after the last one ran.

    The other callbacks but the transforms do so for :class:`StopRun` and :class:`EndEpisode` alone, and
    a :class:`StopRun` goes before an :class:`EndEpisode`.
    """

    def __init__(self, hooks: Sequence[RunHooks]) -> None:
        self._hooks = tuple(hooks)

    @property
    def hooks(self) -> tuple[RunHooks, ...]:
        return self._hooks

    def _call_each(self, call: Callable[[RunHooks], None]) -> None:
        signal: EndEpisode | StopRun | None = None
        for hook in self._hooks:
            try:
                call(hook)
            except StopRun as raised:
                if not isinstance(signal, StopRun):
                    signal = raised
            except EndEpisode as raised:
                signal = signal or raised
        if signal is not None:
            try:
                raise signal
            finally:
                # Its traceback holds this frame, and so the event and the model.
                del signal

    def on_run_start(self, context: RunContext) -> None:
        self._call_each(lambda hook: hook.on_run_start(context))

    def on_episode_start(self, *, episode: int, seed: int | None) -> None:
        self._call_each(lambda hook: hook.on_episode_start(episode=episode, seed=seed))

    def on_step(self, event: StepEvent) -> None:
        self._call_each(lambda hook: hook.on_step(event))

    def on_episode_end(self, result: EpisodeResult) -> None:
        self._call_each(lambda hook: hook.on_episode_end(result))

    def transform_observation(
        self, observation: Any, *, episode: int, step: int
    ) -> Any | None:
        changed = False
        for hook in self._hooks:
            out = hook.transform_observation(observation, episode=episode, step=step)
            if out is not None:
                observation, changed = out, True
        return observation if changed else None

    def transform_action(self, action: Any, *, episode: int, step: int) -> Any | None:
        changed = False
        for hook in self._hooks:
            out = hook.transform_action(action, episode=episode, step=step)
            if out is not None:
                action, changed = out, True
        return action if changed else None

    def on_run_end(self, result: RunResult) -> None:
        error: BaseException | None = None
        for hook in self._hooks:
            try:
                hook.on_run_end(result)
            except BaseException as exc:
                error = error or exc
        if error is not None:
            raise error


def _listed(hooks: Iterable[RunHooks]) -> tuple[RunHooks, ...]:
    from ..recorder import Recorder

    try:
        return tuple(hooks)
    except TypeError:
        given = type(hooks).__name__
        want = (
            "record with hooks=recorder.capture(model=..., env=...)"
            if isinstance(hooks, Recorder)
            else "subclass rlmesh.RunHooks and override what you need, such as on_step"
        )
        raise TypeError(
            f"hooks= takes a RunHooks or a list of them, not a {given}: {want}"
        ) from None


def _warn_of_misspelt(hook: RunHooks) -> None:
    level, frame = 1, sys._getframe()  # pyright: ignore[reportPrivateUsage]
    while frame.f_back and frame.f_globals["__name__"].partition(".")[0] == "rlmesh":
        level, frame = level + 1, frame.f_back
    known = [name for name in vars(RunHooks) if not name.startswith("_")]
    for name in dir(type(hook)):
        if name in known or not name.startswith(("on_", "transform_")):
            continue
        if difflib.get_close_matches(name, known, n=1, cutoff=0.7):
            warnings.warn(
                f"a run does not call {type(hook).__name__}.{name}: the hooks are "
                f"{', '.join(known)}",
                stacklevel=level,
            )


def as_hooks(hooks: HooksArg) -> RunHooks | None:
    if hooks is None or isinstance(hooks, RunHooks):
        if hooks is not None:
            _warn_of_misspelt(hooks)
        return hooks
    listed = _listed(hooks)
    for hook in listed:
        _warn_of_misspelt(hook)
    if not listed:
        return None
    return listed[0] if len(listed) == 1 else _HookList(listed)


class NativeRunContext:
    def __init__(self, *, trust: bool) -> None:
        self._trust = trust
        self._contract: Any = None
        self._core: Any = None
        self._client: object | None = None
        self._bridge = adapter_env_bridge(None)
        self._read_cache: dict[Any, Reader] = {}
        self._hook_thread: int | None = None
        self._rendering = False

    @property
    def contract(self) -> Any:
        return self._core.env_contract if self._core is not None else self._contract

    @contract.setter
    def contract(self, value: Any) -> None:
        self._contract = value

    @contextlib.contextmanager
    def _dispatch(self) -> Iterator[None]:
        previous = self._hook_thread
        self._hook_thread = threading.get_ident()
        try:
            yield
        finally:
            self._hook_thread = previous

    @property
    def client(self) -> object | None:
        return self._client

    def bind_client(self, client: object | None, *, local: bool = True) -> None:
        """``local`` also reaches its ``render()``; a remote handle lent to the run is not reachable."""
        self._client = client if local else None
        self._bridge = adapter_env_bridge(client)

    @property
    def num_envs(self) -> int:
        return int(getattr(self.contract, "num_envs", 1) or 1)

    def _decode(self, value: object) -> Any:
        return self._bridge.decode(cast("Any", value))

    def read(self, observation: object, item: object) -> Any:
        reader = self._read_cache.get(item)
        if reader is None:
            adapter, roles = resolve_read_adapter(self.contract, (item,), self._trust)
            reader = Reader(adapter, roles, self._bridge)
            self._read_cache[item] = reader
        return reader(observation)[reader.roles[0]]

    def frame_sources(self) -> FrameSources:
        sources = discover_frame_sources(self.contract, self._client)
        raw = sources.render
        if raw is None or self._hook_thread != threading.get_ident() or self._rendering:
            return FrameSources(sources.roles, None, None)

        def render() -> object:
            if self._hook_thread != threading.get_ident() or self._rendering:
                raise RuntimeError("render is unreachable outside its hook dispatch")
            self._rendering = True
            try:
                return raw()
            finally:
                self._rendering = False

        return FrameSources(sources.roles, sources.render_label, render)
