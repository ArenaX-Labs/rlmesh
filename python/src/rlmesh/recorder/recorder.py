"""The :class:`Recorder`."""

from __future__ import annotations

import dataclasses
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .constants import (
    DEFAULT_CODEC,
    DEFAULT_FPS,
    DEFAULT_QUALITY,
    DEFAULT_VIDEO_INFO_KEYS,
    NO_EPISODES,
)
from .export import write_bundle
from .frames import sanitize_part
from .hooks import CaptureHooks
from .media import MediaStager
from .schema import EpisodeRecord, ResultSet, WorkloadRecord, free_index, insert

if TYPE_CHECKING:
    from .._models import RunContext, RunHooks, RunResult, TelemetryRow
    from .._rlmesh import PyEpisodeArtifacts


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Recorder:
    """Records runs and exports them as one bundle.

    Each :meth:`add` or :meth:`capture` starts a workload: one model on one task of an env. Several
    runs with the same ``capture`` hooks go into one workload. Both number an episode as the run
    does; a second run goes on after the highest number used.

    Example, results only::

        rec = rlmesh.Recorder()
        result = rlmesh.run(model, env, episodes=50)
        rec.add(result, model="smolvla", env="libero", task="libero-spatial-0")
        rec.export("results/run.zip")

    Example, with video::

        rec = rlmesh.Recorder()
        hooks = rec.capture(model="smolvla", env="libero", task="libero-spatial-0")
        rlmesh.run(model, env, episodes=50, hooks=hooks)
        rec.export("results/run.zip")
    """

    def __init__(
        self,
        *,
        result_set_id: str | None = None,
        fps: int = DEFAULT_FPS,
        quality: int = DEFAULT_QUALITY,
        codec: str = DEFAULT_CODEC,
        ffmpeg: str | None = None,
    ) -> None:
        """Create a recorder.

        ``codec="av1"`` encodes in this process. ``"h264"``, which every browser plays, needs an
        ``ffmpeg`` with libx264 on ``PATH`` or at the path given, and raises :class:`RuntimeError` without
        it. ``quality`` is 1 to 100, for AV1 only.
        """
        if (
            not isinstance(fps, int)  # pyright: ignore[reportUnnecessaryIsInstance]
            or fps < 1
        ):
            raise ValueError(f"Recorder.fps must be an integer >= 1; got {fps!r}")
        if (
            not isinstance(quality, int)  # pyright: ignore[reportUnnecessaryIsInstance]
            or not 1 <= quality <= 100
        ):
            raise ValueError(
                f"Recorder.quality must be an integer in 1..=100; got {quality!r}"
            )
        from .._rlmesh import PyVideoWriter

        PyVideoWriter.check_codec(codec, ffmpeg)
        self._result_set = ResultSet(result_set_id=result_set_id or uuid.uuid4().hex)
        self._stager = MediaStager(fps=fps, quality=quality, codec=codec, ffmpeg=ffmpeg)
        self._telemetry: dict[int, list[TelemetryRow]] = {}
        self._trees: dict[int, tuple[PyEpisodeArtifacts, str]] = {}
        self._stamp: dict[str, Any] | None = None

    @property
    def result_set_id(self) -> str:
        """The bundle's id, by which an upload knows it again."""
        return self._result_set.result_set_id

    @property
    def workloads(self) -> tuple[WorkloadRecord, ...]:
        """The workloads so far."""
        return tuple(self._result_set.workloads)

    def _new_workload(
        self,
        model: str,
        env: str,
        task: str | None,
        config: dict[str, Any] | None,
    ) -> WorkloadRecord:
        workload = WorkloadRecord(
            model=model,
            env=env,
            task=task if task is not None else env,
            config=dict(config or {}),
        )
        self._result_set.workloads.append(workload)
        return workload

    def add(
        self,
        result: RunResult,
        *,
        model: str,
        env: str,
        task: str | None = None,
        config: dict[str, Any] | None = None,
        included_in_metrics: bool = True,
    ) -> WorkloadRecord:
        """Record a finished run as a new workload, without media.

        A run on ``Clock.wall()`` has no episodes and raises ``ValueError``.
        """
        if result.wall is not None:
            raise ValueError(NO_EPISODES)
        workload = self._new_workload(model, env, task, config)
        workload.stop_reason = result.stop_reason
        self._telemetry[id(workload)] = list(result.telemetry)
        for episode in result.episodes:
            insert(
                workload.episodes,
                EpisodeRecord.from_result(
                    episode,
                    index=free_index(workload.episodes, episode.index),
                    included_in_metrics=included_in_metrics,
                ),
            )
        return workload

    def capture(
        self,
        *,
        model: str,
        env: str,
        task: str | None = None,
        config: dict[str, Any] | None = None,
        cameras: list[str] | None = None,
        binding: RunContext | None = None,
        video_info_keys: tuple[str, ...] = DEFAULT_VIDEO_INFO_KEYS,
        included_in_metrics: bool = True,
        session: object = None,
    ) -> RunHooks:
        """Hooks that record a run into a new workload, with video.

        ``cameras`` names image roles, or ``"render"`` for the env's ``render()``. By default it is
        everything the live viewer would offer; ``[]`` records results only, which a vector env needs. A
        run reaches ``render()`` only for a local env object or a binding.

        ``binding`` is for hooks you call yourself, outside a run. ``video_info_keys`` are the ``info`` keys
        under which an env names a video of its own, which is copied.
        """
        if session is not None:
            from .._upgrade import removed

            removed(
                "Recorder.capture(session=...)",
                "the run context is binding=: Recorder.capture(..., binding=...)",
            )
        workload = self._new_workload(model, env, task, config)
        ordinal = len(self._result_set.workloads) - 1
        prefix = f"w{ordinal:03d}-{sanitize_part(model)}/{sanitize_part(workload.task)}"
        return CaptureHooks(
            workload=workload,
            stager=self._stager,
            prefix=prefix,
            cameras=cameras,
            binding=binding,
            video_keys=tuple(video_info_keys),
            included_in_metrics=included_in_metrics,
            telemetry=self._telemetry.setdefault(id(workload), []),
        )

    def record(
        self,
        *,
        model: str,
        env: str,
        spec: dict[str, Any] | None = None,
        task: str | None = None,
        config: dict[str, Any] | None = None,
        included_in_metrics: bool = True,
    ) -> RunHooks:
        """Hooks that record a run's artifact tree into a new workload (Experimental).

        Per episode: ``episode.json``, ``trajectory.parquet`` and videos, under
        ``workloads/cNNNN/attempts/a001/`` of the bundle. ``spec`` configures it
        (``{"video": {...}, "trajectory": {...}}``); by default there is no video, and the trajectory has
        reward, info and timing only. For runs, not for :meth:`Model.bind <rlmesh.Model.bind>`.
        """
        from .._rlmesh import PyEpisodeArtifacts

        workload = self._new_workload(model, env, task, config)
        ordinal = len(self._result_set.workloads)
        workload_id = f"c{ordinal:04d}"
        prefix = f"workloads/{workload_id}/attempts/a001"
        root = self._stager.tree_dir()
        tap = PyEpisodeArtifacts(
            root,
            json.dumps(spec or {}),
            workload.task,
            workload_id,
            self._stager.quality,
            self._stager.codec,
            self._stager.ffmpeg,
        )
        self._trees[id(workload)] = (tap, prefix)
        if self._stamp is None:
            self._stamp = json.loads(PyEpisodeArtifacts.stamp())
        return CaptureHooks(
            workload=workload,
            stager=self._stager,
            prefix=f"w{ordinal - 1:03d}-{sanitize_part(model)}/{sanitize_part(workload.task)}",
            cameras=[],
            binding=None,
            video_keys=DEFAULT_VIDEO_INFO_KEYS,
            included_in_metrics=included_in_metrics,
            telemetry=self._telemetry.setdefault(id(workload), []),
            tree=(tap, root, prefix),
        )

    def to_dict(self, *, recorded_at: str | None = None) -> dict[str, Any]:
        """The ``rlmesh.result.v1`` document."""
        document = self._result_set.to_dict(recorded_at=recorded_at or _now_iso())
        for workload, out in zip(
            self._result_set.workloads, document["workloads"], strict=True
        ):
            if rows := self._telemetry.get(id(workload)):
                out["telemetry"] = [dataclasses.asdict(row) for row in rows]
            if tree := self._trees.get(id(workload)):
                out["artifactRoot"] = tree[1]
                if phases := json.loads(tree[0].phases()):
                    out["phases"] = phases
        if self._stamp is not None:
            document["stamp"] = self._stamp
        return document

    def export(
        self,
        path: str | Path,
        *,
        archive: bool | str | None = None,
        recorded_at: str | None = None,
    ) -> Path:
        """Write the bundle to ``path`` and return it.

        A folder, or a zip when ``path`` ends in ``.zip`` or ``archive`` is ``True`` or ``"zip"``.
        """
        if self._stager.closed and self._stager.assets:
            raise RuntimeError(
                "Recorder is closed (its staged media was removed); "
                "export before close()"
            )
        return write_bundle(
            self.to_dict(recorded_at=recorded_at),
            Path(path),
            assets=self._stager.assets,
            archive=archive,
        )

    def close(self) -> None:
        """Remove the temporary files. Export first."""
        self._stager.cleanup()

    def __enter__(self) -> Recorder:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
