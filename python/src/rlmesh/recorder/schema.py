"""The ``rlmesh.result.v1`` document."""

from __future__ import annotations

from bisect import bisect_left, insort
from dataclasses import dataclass, field
from operator import attrgetter
from typing import TYPE_CHECKING, Any

from .._models._eval import success_rate
from .constants import SCHEMA

if TYPE_CHECKING:
    from .._models import EpisodeResult


@dataclass(frozen=True)
class MediaRef:
    """A video of an episode, at ``path`` in the bundle; the sizes are known for recorded ones."""

    camera: str
    kind: str
    path: str
    format: str
    frame_count: int | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-native manifest row for this asset."""
        out: dict[str, Any] = {
            "camera": self.camera,
            "kind": self.kind,
            "path": self.path,
            "format": self.format,
        }
        if self.frame_count is not None:
            out["frameCount"] = self.frame_count
        if self.width is not None:
            out["width"] = self.width
        if self.height is not None:
            out["height"] = self.height
        if self.fps is not None:
            out["fps"] = self.fps
        return out


@dataclass(frozen=True)
class EpisodeRecord:
    """One episode's outcome and its media, as in :class:`rlmesh.EpisodeResult`.

    ``included_in_metrics=False`` leaves a warm-up or discarded episode out of the metrics.
    """

    index: int
    seed: int | None
    steps: int
    reward: float
    terminated: bool
    truncated: bool
    success: bool | None = None
    duration_s: float = 0.0
    included_in_metrics: bool = True
    media: tuple[MediaRef, ...] = ()
    end_reason: str | None = None

    @classmethod
    def from_result(
        cls,
        result: EpisodeResult,
        *,
        index: int | None = None,
        included_in_metrics: bool = True,
        media: tuple[MediaRef, ...] = (),
    ) -> EpisodeRecord:
        """``index`` replaces the run's own, so that several runs in one workload stay apart."""
        return cls(
            index=result.index if index is None else index,
            seed=result.seed,
            steps=result.steps,
            reward=result.reward,
            terminated=result.terminated,
            truncated=result.truncated,
            success=result.success,
            duration_s=result.duration_s,
            included_in_metrics=included_in_metrics,
            media=media,
            end_reason=result.end_reason,
        )

    def to_dict(self) -> dict[str, Any]:
        """This record as JSON-native data."""
        out: dict[str, Any] = {
            "index": self.index,
            "seed": self.seed,
            "steps": self.steps,
            "reward": self.reward,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "success": self.success,
            "durationS": self.duration_s,
            "includedInMetrics": self.included_in_metrics,
        }
        if self.end_reason is not None:
            out["endReason"] = self.end_reason
        if self.media:
            out["media"] = [m.to_dict() for m in self.media]
        return out


def free_index(episodes: list[EpisodeRecord], index: int) -> int:
    """``index``, or the one after the last where an episode has it already."""
    at = bisect_left(episodes, index, key=attrgetter("index"))
    if at < len(episodes) and episodes[at].index == index:
        return episodes[-1].index + 1
    return index


def insert(episodes: list[EpisodeRecord], episode: EpisodeRecord) -> None:
    """Puts ``episode`` in its place by index."""
    insort(episodes, episode, key=attrgetter("index"))


@dataclass
class WorkloadRecord:
    """One model on one task of an env, over one or more runs.

    ``task`` is ``env`` when none was given. ``config`` is yours, kept as it is.
    """

    model: str
    env: str
    task: str
    config: dict[str, Any] = field(default_factory=dict)
    episodes: list[EpisodeRecord] = field(default_factory=list)
    stop_reason: str | None = None

    def _metric_episodes(self) -> list[EpisodeRecord]:
        return [e for e in self.episodes if e.included_in_metrics]

    @property
    def mean_reward(self) -> float:
        """Mean reward over the counted episodes (``0.0`` when none)."""
        counted = self._metric_episodes()
        if not counted:
            return 0.0
        return sum(e.reward for e in counted) / len(counted)

    @property
    def success_rate(self) -> float | None:
        """By the rule of :attr:`rlmesh.RunResult.success_rate`, over the counted episodes."""
        return success_rate(e.success for e in self._metric_episodes())

    @property
    def total_steps(self) -> int:
        """Env steps of all episodes, counted or not."""
        return sum(e.steps for e in self.episodes)

    def to_dict(self) -> dict[str, Any]:
        """This workload as JSON-native data, with its metrics."""
        out: dict[str, Any] = {
            "model": self.model,
            "env": self.env,
            "task": self.task,
            "config": self.config,
            "numEpisodes": len(self.episodes),
            "metrics": {
                "meanReward": self.mean_reward,
                "successRate": self.success_rate,
                "totalSteps": self.total_steps,
            },
            "episodes": [e.to_dict() for e in self.episodes],
        }
        if self.stop_reason is not None:
            out["stopReason"] = self.stop_reason
        return out


@dataclass
class ResultSet:
    """A whole bundle: an id, which every export keeps, and its workloads."""

    result_set_id: str
    workloads: list[WorkloadRecord] = field(default_factory=list)

    def to_dict(self, *, recorded_at: str) -> dict[str, Any]:
        """The full ``rlmesh.result.v1`` document as a JSON-native dict."""
        return {
            "schema": SCHEMA,
            "resultSetId": self.result_set_id,
            "recordedAt": recorded_at,
            "workloads": [w.to_dict() for w in self.workloads],
        }
