"""A run's results and hooks, shared by every framework ``Model``.

The Rust facade drives both runs and manual bindings. Python converts its
callbacks and values into :class:`RunHooks` and typed :class:`RunResult`.
"""

from __future__ import annotations

import contextlib
import os
import threading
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
    """Successes over episodes, an unknown outcome counting as a failure.

    ``None`` when no episode reported an outcome. The same rule as the Rust
    ``RunResult::success_rate`` implementation.
    """
    flags = list(outcomes)
    if all(flag is None for flag in flags):
        return None
    return sum(1 for flag in flags if flag) / len(flags)


@dataclass(frozen=True)
class EpisodeResult:
    """The outcome of one evaluation episode.

    Attributes:
        index: 0-based episode index within the run.
        seed: The seed the episode was reset with, or ``None``.
        steps: Number of env steps taken.
        reward: Total reward accumulated over the episode.
        terminated: Whether the env reported a terminal state.
        truncated: Whether the episode was cut short (env truncation, a
            ``max_episode_steps`` / ``max_episode_seconds`` cap, the built-in
            step bound, or a hook raising :class:`EndEpisode` or :class:`StopRun`).
        success: The env-reported task outcome from the final step's ``info``
            (the first of the success keys the env publishes in its
            ``driver_defaults`` that holds a bool or number decides), or
            ``None`` when the env emits no such signal. Distinct from ``terminated`` (which only
            says the episode reached a terminal state, not how it ended); an
            unknown outcome is never inferred from it.
        duration_s: Wall time from reset-return to episode end, in seconds.
        predict_ms: This episode's mean per-step wall time of ``predict``, in
            milliseconds -- the mean of its :attr:`StepEvent.predict_ms`
            values, so on the native loop a chunk's predict is spread over the
            steps it served. ``None`` when no step was timed (an episode that
            ended before its first step); never a run-wide average.
        step_ms: This episode's mean per-step wall time of the env ``step``
            round trip, in milliseconds, or ``None`` on the same terms.
        trial: The trial ordinal the episode walked, ``trial_index_base + index``
            on ``run()``. Delivered as ``reset(options={"trial_index": ...})``
            only to an env that declared the option, but recorded either way so
            the sweep can be read off the result. ``None`` for a hand-driven
            :meth:`Binding.reset` that passed no ``trial_index``, and for an env
            that owns its resets (``NEXT_STEP`` autoreset).
        end_reason: Why a hook ended the episode: the reason of the
            :class:`EndEpisode` or :class:`StopRun` it raised, or
            ``"ended by a run hook"`` / ``"stopped by a run hook"`` when it gave
            none. ``None`` for an episode no hook ended.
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
    """One aggregated metric series from a :meth:`Model.run` eval.

    The runtime aggregates every measurement per ``(op, component, metric)``
    over the whole run. ``rpc.total`` is the client-observed round trip of an
    op; ``endpoint.total`` the peer's own handling wall, split by
    ``endpoint.decode`` / ``endpoint.user`` / ``endpoint.encode``;
    ``endpoint.queue`` the wait before the op's handler ran (the model's
    permit, gate, and handler lock; the env's lock) and ``predict.in_flight``
    the model endpoint's slot occupancy at dispatch; ``predict.adapter`` the RLMesh
    adapter work (observation assembly + action apply) inside the handler's
    own time, so the model's own forward is ``endpoint.user`` minus it;
    ``held.episodes`` / ``held.bytes`` the per-episode frame-stack state the
    adapter engine was holding when the predict was stamped (what grows with
    concurrent episodes and shrinks on episode-end GC; a zero is a real sample);
    ``lane.skew`` a vector env's straggler dispersion, only from an env that
    times its own lanes; ``runner.wait`` each time a ready predict waited for more
    copies to share it (``count`` says how often, and no row that none did);
    ``runner.round`` one full
    predict -> step -> transform loop iteration (subtract the per-op rows for
    the driver's own residual). A metric a peer never stamps produces no row.

    Attributes:
        op: The measured operation (e.g. ``model.predict``, ``env.step``).
        component: Who produced the sample (``model``, ``env``, ``runner``).
        metric: The metric name (e.g. ``rpc.total``, ``endpoint.user``).
        unit: What the values measure: ``ms``, ``bytes``, or ``count``.
        count: Samples aggregated into this row.
        avg: Mean value, in :attr:`unit`.
        p50: Median value, in :attr:`unit`.
        p95: 95th-percentile value, in :attr:`unit`.
        p99: 99th-percentile value, in :attr:`unit`.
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

    #: How long the run lasted, in seconds, the time it waited or stood parked
    #: included.
    duration: float
    #: Predicts started.
    starts: int
    #: Predicts completed.
    completions: int
    #: Starts skipped, by reason, every reason present: ``busy_skip`` (the
    #: model was still predicting), ``waiting_for`` (an input it reads has not
    #: arrived yet), ``stale_input`` (an input is older than ``max_age``),
    #: ``decode`` (an input did not decode), ``no_lease`` (the robot was not
    #: armed, or not yet given to the run), ``publisher_gone`` (the robot left)
    #: and ``parked`` (a higher class had one of its parts).
    skipped: Mapping[str, int]
    #: Chunks sent to the robot, one for each part the run commands.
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
    #: The latency from a start's snapshot to the end of its predict, in
    #: milliseconds: median, 99th percentile and longest.
    latency_p50_ms: float | None
    latency_p99_ms: float | None
    latency_max_ms: float | None
    #: Whether the completion rate was drifting behind the replan rate when the
    #: run ended.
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
    """The result of a :meth:`Model.run` eval."""

    episodes: tuple[EpisodeResult, ...] = ()
    #: The run's aggregated timing/size telemetry, one :class:`TelemetryRow`
    #: per measured series: every series the run's peers stamp. A binding's
    #: result carries none.
    telemetry: tuple[TelemetryRow, ...] = ()
    #: Each :class:`~rlmesh.adapters.Advisory` the model's adapter resolve
    #: raised for the env: what it tolerated or applied, such as a zero-filled
    #: camera or an allowed projection (``select_state``). A served model sends
    #: them to a driver that reads them. Empty for a spec-less model.
    advisories: tuple[Advisory, ...] = ()
    #: Why a hook stopped the run: the reason of the :class:`StopRun` it raised,
    #: or ``"stopped by a run hook"`` when it gave none. ``None`` when the run
    #: ran to its end.
    stop_reason: str | None = None
    #: The :class:`~rlmesh.Clock` the run followed, resolved against its env
    #: and model: ``print(result.clock)`` shows the tick rate, the replan
    #: cadence with the model's and env's chunks, the latency and what
    #: lateness costs. ``None`` for a binding's result and a loaded one.
    clock: ClockSummary | None = None
    #: What a run on ``Clock.wall()`` counted. ``None`` on ``Clock.stepped()``.
    #: A wall-clock run has no episodes.
    wall: WallRun | None = None

    @property
    def num_episodes(self) -> int:
        """Number of episodes in this result."""
        return len(self.episodes)

    @property
    def total_steps(self) -> int:
        """Total env steps across all episodes."""
        return sum(e.steps for e in self.episodes)

    @property
    def mean_reward(self) -> float:
        """Mean total reward per episode (``0.0`` when empty)."""
        if not self.episodes:
            return 0.0
        return sum(e.reward for e in self.episodes) / len(self.episodes)

    @property
    def success_rate(self) -> float | None:
        """Fraction of episodes the env reported as a success, or ``None``.

        Counts the env-reported task outcome only (read from the final step's
        ``info`` under the success keys the env publishes, captured per episode
        in :attr:`EpisodeResult.success`), as in
        ``rlmesh eval report``: an episode
        without that signal counts as a failure, and the rate is ``None`` when
        no episode reported one. An outcome is never inferred from
        ``terminated``; read :attr:`EpisodeResult.terminated` yourself if a
        terminal state is the metric you want.
        """
        return success_rate(e.success for e in self.episodes)

    def format_telemetry(self) -> str:
        """The :attr:`telemetry` rows as an aligned text table.

        One line per row -- op, metric, unit, count, avg/p50/p95/p99 -- so
        ``print(result.format_telemetry())`` answers where a run's time went
        (model forward, env step, serialization, queueing) without a profiler.
        """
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
        """Write this result as an ``rlmesh.result.v1`` bundle and return its path.

        One workload of ``model`` on ``env``, with ``config`` recorded beside
        it: a folder, or a zip when ``path`` ends ``.zip`` (as
        :meth:`Recorder.export <rlmesh.Recorder.export>` writes). The bundle
        keeps each episode's outcome, not its trial ordinal or latency; the
        run's telemetry rows are kept beside the workload. For media, record
        the run with :meth:`Recorder.capture <rlmesh.Recorder.capture>` instead.
        A run on ``Clock.wall()`` has no episodes to keep and raises
        ``ValueError``.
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
        """The result the ``rlmesh.result.v1`` bundles at ``path`` hold.

        ``path`` is a bundle (folder or zip) of one or several workloads, a
        folder of bundles (read in name order), or a list of these. The
        workloads' counted episodes come back in order with the fields the
        bundle keeps, indexed afresh from 0 (one left out of the metrics,
        ``included_in_metrics=False``, is dropped), and their telemetry
        merged per series (counts add; ``avg`` and percentiles are
        count-weighted means).
        Workloads of several models raise ``ValueError``; report them with
        :class:`EvalReport` instead.
        """
        from .._rlmesh import load_run_result
        from ._facade import result_from_native

        return result_from_native(load_run_result(_bundle_paths(path)))

    @classmethod
    def merge(cls, results: Iterable[RunResult]) -> RunResult:
        """Several results as one.

        Experimental. The episodes in order, indexed afresh from 0 (each keeps
        its seed, trial ordinal and end reason), the telemetry merged per series
        as :meth:`load` merges workloads, each advisory once, the first stop
        reason, and the routes' clock: theirs when every route followed the same
        one, else the first route's with a note naming each route's. Joins the
        per-route results of :meth:`Model.run_routes <rlmesh.Model.run_routes>`.
        A result of ``Clock.wall()`` raises ``ValueError``: it has no episodes
        to join.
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

    Experimental. Per task, per suite (a workload's ``config["suite"]``) and
    overall: counted episodes, successes, the success rate with its Wilson
    95% interval, steps, mean episode length and wall time; and the runs'
    telemetry merged per series. An episode with no success signal counts as
    a failure and is reported as ``unknown``.
    """

    def __init__(self, document: dict[str, Any], table: str) -> None:
        self._document = document
        self._table = table

    @classmethod
    def load(
        cls, path: str | os.PathLike[str] | Sequence[str | os.PathLike[str]]
    ) -> EvalReport:
        """The report of the bundles at ``path`` (as :meth:`RunResult.load` reads them)."""
        import json

        from .._rlmesh import eval_report

        document, table = eval_report(_bundle_paths(path))
        return cls(json.loads(document), table)

    def to_dict(self) -> dict[str, Any]:
        """The report as a JSON-native dict: ``{"models": [...]}``."""
        import copy

        return copy.deepcopy(self._document)

    def format_table(self) -> str:
        """The report as aligned text tables, one per model."""
        return self._table

    def __str__(self) -> str:
        return self._table


class Interrupted(KeyboardInterrupt):
    """Ctrl-C during :meth:`Model.run <rlmesh.Model.run>`, with what it finished.

    A ``KeyboardInterrupt``, so code that stops on Ctrl-C still stops; catch it
    to keep :attr:`result`, the :class:`RunResult` of the episodes that
    completed before the interrupt (the one in progress is not in it).
    """

    def __init__(self, result: RunResult) -> None:
        super().__init__(
            f"run interrupted after {result.num_episodes} completed episode(s)"
            if result.wall is None
            else f"run interrupted: {result.wall}"
        )
        #: The episodes that completed before the interrupt.
        self.result = result


class EndEpisode(Exception):  # noqa: N818
    """Raised by a run hook to end the current episode and go on to the next.

    Raise it from :meth:`RunHooks.on_step`, :meth:`~RunHooks.on_episode_start`,
    :meth:`~RunHooks.transform_observation` or :meth:`~RunHooks.transform_action`:
    the episode ends at that tick, truncated, with ``reason`` in
    :attr:`EpisodeResult.end_reason`, and the run carries on. From
    ``transform_action`` the action is not sent, so the episode ends at the
    previous tick. On a vector env it ends only the lane whose event raised it;
    an env that resets its own lanes (autoreset) cannot end one, and the run
    fails. On a :meth:`Model.bind <rlmesh.Model.bind>` binding the episode ends
    (``binding.done`` becomes true) and the caller decides what comes next.
    Raised from any other hook it is an ordinary error.

    A signal, not an error: the run does not raise it.

    Args:
        reason: Why, recorded as the episode's ``end_reason``; ``None``
            records ``"ended by a run hook"``.
    """

    def __init__(self, reason: str | None = None) -> None:
        super().__init__(*(() if reason is None else (reason,)))
        #: The reason given, or ``None``.
        self.reason = reason


class StopRun(Exception):  # noqa: N818
    """Raised by a run hook to end the run cleanly.

    Raised where :class:`EndEpisode` may be, it ends the current episode the
    same way (every running lane's, on a vector env), starts no further
    episode, fires :meth:`RunHooks.on_run_end` once as always, and the run
    returns the :class:`RunResult` of what finished, with ``reason`` in
    :attr:`RunResult.stop_reason`, instead of raising. From
    :meth:`RunHooks.on_run_start` it stops the run before the first episode,
    from :meth:`RunHooks.on_episode_end` before the next one; from
    :meth:`RunHooks.on_run_end` it is an ordinary error. On a binding it ends
    the current episode and leaves the binding open.

    A signal, not an error: the run does not raise it.

    Args:
        reason: Why, recorded as the result's ``stop_reason``; ``None``
            records ``"stopped by a run hook"``.
    """

    def __init__(self, reason: str | None = None) -> None:
        super().__init__(*(() if reason is None else (reason,)))
        #: The reason given, or ``None``.
        self.reason = reason


@dataclass(frozen=True)
class StepEvent:
    """One env step of a run, passed to :meth:`RunHooks.on_step`.

    The same event in a run and on a :class:`Binding`, with one timing
    definition: ``step_ms`` is the wall time of this step's env round trip, and
    ``predict_ms`` the wall time of the model predict(s) that produced an action
    since the previous step. In a run it is zero for a step served from chunk
    replay (``replan_every > 1``: the chunk's predict lands on the step
    that first consumed it) and, with a clock ``latency > 0``, the next chunk's
    predict on the step it landed on. On a vectorized env every lane of a
    group shares both numbers. The per-episode means of these values are
    :attr:`EpisodeResult.predict_ms` / :attr:`EpisodeResult.step_ms`. A
    ``NEXT_STEP`` autoreset roll is not a step of any episode and never
    surfaces here.

    Attributes:
        episode: 0-based episode index (equals :attr:`EpisodeResult.index`).
        seed: The episode's reset seed, or ``None``.
        step: 0-based step index within the episode.
        observation: The raw observation the action was predicted from (pre-step).
        action: The env-ready action applied to the env.
        reward: The step's reward.
        terminated: Whether the env reported a terminal state on this step.
        truncated: Whether this step truncated the episode.
        info: The step's ``info`` mapping.
        predict_ms: Wall time of the predict(s) charged to this step, in
            milliseconds (see above); zero on a chunk-replay step.
        step_ms: Wall time of the env ``step`` round trip, in milliseconds.
        read: Lazy role reader bound to ``observation`` -- ``event.read(item)``
            delegates to :meth:`Binding.read`, so resolution is cached per item
            and never triggered unless called.
        final_observation: The observation this step returned when the step
            ended the episode (``terminated`` or ``truncated``): the episode's
            final observation, which no action follows -- a chat episode's closing
            tool results, a robot episode's terminal frame. The env's own value,
            before any ``transform_observation``. ``None`` on every other step.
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
    """What a run exposes to its hooks: the connected env.

    :meth:`RunHooks.on_run_start` receives one: :meth:`Model.run
    <rlmesh.Model.run>` passes its own, and a :class:`~rlmesh.Binding` is one.
    ``contract`` and ``num_envs`` are known once the env is connected (before
    the first :meth:`RunHooks.on_episode_start`); ``read`` resolves a role over
    one observation, and
    ``frame_sources`` lists the env's image roles plus its ``render()`` thunk
    when one is reachable (a native run reaches it only for a local env object).
    """

    @property
    def contract(self) -> Any: ...

    @property
    def num_envs(self) -> int: ...

    def read(self, observation: object, item: object) -> Any: ...

    def frame_sources(self) -> FrameSources: ...


class RunHooks:
    """Observer callbacks for a run; every default is a no-op.

    Subclass and override any subset, then pass an instance (or a list of them,
    each called in order) as ``hooks=`` to :func:`rlmesh.run`,
    :meth:`Model.run <rlmesh.Model.run>`, or
    :meth:`Model.bind <rlmesh.Model.bind>`. A run and a binding fire the same
    callbacks in the same per-episode order. Hook exceptions propagate and abort the run with their own
    type; :meth:`on_run_end` still fires exactly once with the completed
    episodes. To end an episode or the run without an error, raise
    :class:`EndEpisode` or :class:`StopRun`; with a list of hooks, the first
    to raise one decides. Hooks run inline, so a slow hook slows the loop.

    A run on ``Clock.wall()`` has no episodes. It calls :meth:`on_run_start`,
    both transforms, :meth:`on_step` and :meth:`on_run_end`, and never
    :meth:`on_episode_start` or :meth:`on_episode_end`. An observation holds only the
    parts the model reads. ``EndEpisode`` ends the run there, as
    ``StopRun`` does.
    """

    def on_run_start(self, context: RunContext) -> None:
        """Called once per ``run``, before the first episode (no-op by default).

        Receives the run's :class:`RunContext` (the :class:`~rlmesh.Binding`
        itself on a binding) so a hook can read roles off observations and
        discover the env's frame sources without the caller wiring anything in.
        """

    def on_episode_start(self, *, episode: int, seed: int | None) -> None:
        """Called after each episode's reset returns (no-op by default).

        Never called on ``Clock.wall()``.

        Args:
            episode: 0-based episode index (equals :attr:`EpisodeResult.index`).
            seed: The seed the episode was reset with, or ``None``.
        """

    def on_step(self, event: StepEvent) -> None:
        """Called after each env step with its :class:`StepEvent` (no-op by default).

        On ``Clock.wall()``, called after each predict, once its chunk is sent
        or, in shadow, checked. ``event.step`` counts the predicts, ``action``
        is the chunk's first action, and the reward and flags are empty.
        """

    def on_episode_end(self, result: EpisodeResult) -> None:
        """Called with each completed episode's :class:`EpisodeResult` (no-op by default).

        Never called on ``Clock.wall()``.
        """

    def on_run_end(self, result: RunResult) -> None:
        """Called exactly once when the run ends (no-op by default).

        Fires even on an exception or interrupt, with the possibly-partial
        :class:`RunResult` of the episodes that completed.
        """

    def transform_observation(
        self, observation: Any, *, episode: int, step: int
    ) -> Any | None:
        """Replace one lane's observation before the model sees it (Experimental).

        Return the replacement, in the observation's own space, or ``None`` to
        keep it (the default). Runs for each reset and each step that does not
        end the episode, on ``run`` and on a :meth:`Model.bind
        <rlmesh.Model.bind>` alike; on a binding, ``reset`` and ``step`` return
        the replacement. An exception aborts the run, or ends a binding's
        episode. :meth:`on_step` reports the observation the model saw.

        On ``Clock.wall()``, called for each predict, with its count as ``step``.
        Raising :class:`StopRun` here ends the run before the model predicts.

        Args:
            observation: The lane's observation, decoded as the env's framework.
            episode: 0-based episode index.
            step: Steps the episode has taken (0 for its reset observation).
        """
        return None

    def transform_action(self, action: Any, *, episode: int, step: int) -> Any | None:
        """Replace one lane's action before the env receives it (Experimental).

        As :meth:`transform_observation`, once per env step, also for an action
        passed to :meth:`Binding.step <rlmesh.Binding.step>`, so a hook that
        keeps the episode's recent actions can delay them, drop one (send the
        previous action again) or freeze them for a burst. :meth:`on_step`
        reports the action the env received.

        On ``Clock.wall()``, called for each action of a chunk before the chunk
        is sent, with the predict's count as ``step``. Raising
        :class:`StopRun` here sends none of that chunk.
        """
        return None


def overrides_transforms(hooks: RunHooks) -> bool:
    """Whether ``hooks`` override either transform."""
    if isinstance(hooks, _HookList):
        return any(overrides_transforms(hook) for hook in hooks.hooks)
    kind = type(hooks)
    return (
        kind.transform_observation is not RunHooks.transform_observation
        or kind.transform_action is not RunHooks.transform_action
    )


def action_transformer(hooks: RunHooks) -> str | None:
    """The class name of the first hook that overrides ``transform_action``, if any."""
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
    """The first hook's artifact-tree writer (``Recorder.record``), if any."""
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
    """Several hooks as one: every callback reaches each hook, in order.

    ``on_run_end`` reaches every hook even when one raises; the first exception
    is raised after the last hook ran, so each still sees the run end once.
    """

    def __init__(self, hooks: Sequence[RunHooks]) -> None:
        self._hooks = tuple(hooks)

    @property
    def hooks(self) -> tuple[RunHooks, ...]:
        return self._hooks

    def on_run_start(self, context: RunContext) -> None:
        for hook in self._hooks:
            hook.on_run_start(context)

    def on_episode_start(self, *, episode: int, seed: int | None) -> None:
        for hook in self._hooks:
            hook.on_episode_start(episode=episode, seed=seed)

    def on_step(self, event: StepEvent) -> None:
        for hook in self._hooks:
            hook.on_step(event)

    def on_episode_end(self, result: EpisodeResult) -> None:
        for hook in self._hooks:
            hook.on_episode_end(result)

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


def as_hooks(hooks: HooksArg) -> RunHooks | None:
    """``hooks=`` as one :class:`RunHooks`: a list fans out, in order."""
    if hooks is None or isinstance(hooks, RunHooks):
        return hooks
    listed = tuple(hooks)
    if not listed:
        return None
    return listed[0] if len(listed) == 1 else _HookList(listed)


class NativeRunContext:
    """The :class:`RunContext` of a native :meth:`Model.run`.

    ``contract`` is filled when the runtime connects to the env (a local model's
    route resolve may refine it); ``client`` is the locally served env object
    (so ``render()`` is reachable while a hook runs, the env being idle between
    runtime events) or ``None`` for an address / handle target.
    """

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
        """Decode values in ``client``'s framework.

        ``local`` also reaches its ``render()``; a remote handle lent to the run
        is not reachable.
        """
        self._client = client if local else None
        self._bridge = adapter_env_bridge(client)

    @property
    def num_envs(self) -> int:
        return int(getattr(self.contract, "num_envs", 1) or 1)

    def _decode(self, value: object) -> Any:
        """A neutral runtime value in the env's own framework."""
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
