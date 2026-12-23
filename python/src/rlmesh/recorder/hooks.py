"""The hooks that record a run. A failure in them warns and drops the camera; it never ends the run."""

from __future__ import annotations

import dataclasses
import functools
import json
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .._models import RunContext, RunHooks
from .._models._view import FrameSources
from .constants import DEFAULT_CAMERA, NO_EPISODES, RENDER_CAMERA
from .frames import as_frame, read_frame
from .schema import EpisodeRecord, MediaRef, free_index, insert

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from .._models import EpisodeResult, RunResult, StepEvent, TelemetryRow
    from .._rlmesh import PyEpisodeArtifacts, PyVideoWriter
    from .media import MediaStager
    from .schema import WorkloadRecord


@dataclass
class _Cam:
    writer: PyVideoWriter
    staged: str
    rel: str


def _local_video_path(source: str) -> str | None:
    """The env's video path, only if it is a file inside the run directory.

    The env may be remote and names the path itself: without this check it could have any file this
    process can read copied into the bundle, by an absolute path, ``..`` or a symlink.
    """
    if not source:
        return None
    try:
        root = os.path.realpath(os.getcwd())
        resolved = os.path.realpath(os.path.join(root, source))
        if os.path.commonpath((root, resolved)) != root:
            return None
        return resolved if os.path.isfile(resolved) else None
    except (OSError, ValueError):
        return None


def _last_episode(root: str) -> int:
    """The highest number an episode directory under ``root`` has; 0 for none."""
    taken = Path(root, "episodes").glob("ep*")
    return max((int(path.name[2:]) for path in taken), default=0)


def _warn(message: str) -> None:
    """Never raises, also under ``python -W error``: a warning must not end the run."""
    try:
        warnings.warn(message, stacklevel=3)
    except Exception:
        pass


class CaptureHooks(RunHooks):
    """Made by :meth:`Recorder.capture`."""

    def __init__(
        self,
        *,
        workload: WorkloadRecord,
        stager: MediaStager,
        prefix: str,
        cameras: list[str] | None,
        binding: RunContext | None,
        video_keys: tuple[str, ...],
        included_in_metrics: bool,
        telemetry: list[TelemetryRow],
        tree: tuple[PyEpisodeArtifacts, str, str] | None = None,
    ) -> None:
        self._tree = tree
        self._artifact_tap = tree[0] if tree is not None else None
        self._workload = workload
        self._telemetry = telemetry
        self._stager = stager
        self._prefix = prefix
        self._cameras = tuple(cameras) if cameras is not None else ()
        self._binding = binding
        self._binding_given = binding is not None
        self._video_keys = video_keys
        self._included = included_in_metrics
        self._explicit = cameras is not None
        self._writers: dict[str, _Cam] = {}
        self._forget_sources()
        self._first_index = 0
        self._video_paths: dict[int, str] = {}
        self._render_warned = False

    def on_run_start(self, context: RunContext) -> None:
        """Take the run's context, unless ``capture`` was given one."""
        if getattr(getattr(context, "_core", None), "on_wall_clock", False):
            raise ValueError(NO_EPISODES)
        if not self._binding_given:
            self._binding = context
            self._forget_sources()
        episodes = self._workload.episodes
        self._first_index = episodes[-1].index + 1 if episodes else 0
        if self._tree is not None:
            tap, root, _ = self._tree
            while tap.take_finished() is not None:  # left by a run that failed
                pass
            self._first_index = max(self._first_index, _last_episode(root))
            tap.set_episode_offset(self._first_index)

    def _index(self, episode: int) -> int:
        return free_index(self._workload.episodes, self._first_index + episode)

    def _forget_sources(self) -> None:
        if not self._explicit:
            self._cameras = ()
        self._resolved = self._explicit
        self._render: Callable[[], object] | None = None
        self._render_resolved = False
        self._render_camera: str | None = RENDER_CAMERA if self._explicit else None
        self._disabled: set[str] = set()
        self._captured: set[str] = set()

    def on_episode_start(self, *, episode: int, seed: int | None) -> None:
        """Reset the per-episode writers, env-video path and render warning."""
        if (
            self._binding is not None
            and (self._cameras or not self._explicit)
            and self._binding.num_envs > 1
        ):
            raise ValueError(
                "recorder captures frames from a single env: a vector env's "
                "episodes interleave. Pass cameras=[] to record metrics only."
            )
        self._writers = {}
        self._video_paths.pop(episode, None)
        self._render_warned = False

    def _render_thunk(self) -> Callable[[], object] | None:
        if not self._render_resolved:
            self._render_resolved = True
            if self._binding is not None:
                self._render = self._discover().render
        return self._render

    def _discover(self) -> FrameSources:
        binding = self._binding
        if binding is None:
            return FrameSources(roles=(), render_label=None, render=None)
        try:
            return binding.frame_sources()
        except Exception:
            return FrameSources(roles=(), render_label=None, render=None)

    def _resolve_cameras(self) -> None:
        if self._resolved:
            return
        self._resolved = True
        if self._binding is None:
            return
        sources = self._discover()
        self._render = sources.render
        self._render_resolved = True
        self._render_camera = sources.render_label
        self._cameras = sources.labels
        if not self._cameras:
            _warn(
                "recorder: no render() or image roles discovered from the run; "
                "recording metrics only"
            )

    def _read_source(
        self, event: StepEvent, camera: str
    ) -> tuple[Any, int, int, int] | None:
        """``"render"`` means a role of that name first, then the env's ``render()``."""
        if camera == self._render_camera:
            if self._explicit:
                frame = read_frame(event, camera)
                if frame is not None:
                    return frame
            thunk = self._render_thunk()
            if thunk is None:
                return None
            try:
                value = thunk()
            except Exception as exc:
                if not self._render_warned:
                    self._render_warned = True
                    _warn(
                        "recorder: the environment failed to render lane 0 at tick "
                        f"{event.step + 1} of episode {event.episode}: {exc}. The recording "
                        "goes on without that frame and does not warn again for this episode."
                    )
                return None
            return as_frame(value)
        return read_frame(event, camera)

    def on_step(self, event: StepEvent) -> None:
        """Note an env-produced video path and stream any captured frames."""
        self._resolve_cameras()
        info = event.info
        for key in self._video_keys:
            value = info.get(key)
            if isinstance(value, str) and value:
                self._video_paths[event.episode] = value
                break
        final = self._final_event(event)
        for camera in self._cameras:
            if camera in self._disabled:
                continue
            try:
                frame = self._read_source(event, camera)
                if frame is not None:
                    self._write(event.episode, camera, frame)
                # A role frame is the observation before each step; the episode's
                # last one comes back only on its final step. render() runs after it.
                frame = None if final is None else self._read_final(final, camera)
                if frame is not None:
                    self._write(event.episode, camera, frame)
            except Exception as exc:
                _warn(f"recorder: disabling camera {camera!r} after an error: {exc}")
                self._disabled.add(camera)
                self._writers.pop(camera, None)

    def _final_event(self, event: StepEvent) -> StepEvent | None:
        final = event.final_observation
        if final is None or self._binding is None:
            return None
        return dataclasses.replace(
            event, observation=final, read=functools.partial(self._binding.read, final)
        )

    def _read_final(
        self, event: StepEvent, camera: str
    ) -> tuple[Any, int, int, int] | None:
        if camera == self._render_camera and not self._explicit:
            return None
        return read_frame(event, camera)

    def _write(
        self, episode: int, camera: str, frame: tuple[Any, int, int, int]
    ) -> None:
        data, height, width, channels = frame
        cam = self._writers.get(camera)
        if cam is None:
            writer, staged, rel = self._stager.open_video(
                prefix=self._prefix,
                episode_index=self._index(episode),
                camera=camera,
                width=width,
                height=height,
            )
            cam = _Cam(writer=writer, staged=staged, rel=rel)
            self._writers[camera] = cam
        cam.writer.write_frame(memoryview(data).cast("B"), width, height, channels)
        self._captured.add(camera)

    def on_episode_end(self, result: EpisodeResult) -> None:
        """Finalize this episode's media and append its record to the workload."""
        index = self._index(result.index)
        media, seed = self._adopt_episode()
        if result.seed is None:
            result = dataclasses.replace(result, seed=seed)
        for camera, cam in self._writers.items():
            try:
                meta = cam.writer.finish()
                if meta[0] > 0:
                    self._stager.commit(cam.staged, cam.rel)
                    media.append(
                        self._stager.video_ref(camera=camera, path=cam.rel, meta=meta)
                    )
            except Exception as exc:
                _warn(f"recorder: dropping video for {camera!r}: {exc}")
        video_path = self._video_paths.pop(result.index, None)
        if video_path is not None:
            source = _local_video_path(video_path)
            try:
                ref = (
                    None
                    if source is None
                    else self._stager.carry_file(
                        prefix=self._prefix,
                        episode_index=index,
                        camera=DEFAULT_CAMERA,
                        source=source,
                    )
                )
                if ref is not None:
                    media.append(ref)
                else:
                    _warn(
                        f"recorder: env video {video_path!r} is not a readable "
                        "local file under the run directory; skipping"
                    )
            except Exception as exc:
                _warn(f"recorder: dropping env video: {exc}")
        insert(
            self._workload.episodes,
            EpisodeRecord.from_result(
                result,
                index=index,
                included_in_metrics=self._included,
                media=tuple(media),
            ),
        )
        self._writers = {}

    def _adopt_episode(self) -> tuple[list[MediaRef], int | None]:
        """The videos and the seed of the episode that just ended."""
        if self._tree is None:
            return [], None
        tap, root, prefix = self._tree
        raw = tap.take_finished()
        if raw is None:
            return [], None
        record = json.loads(raw)
        episode_dir = f"episodes/ep{record['episodeIndex']:06d}"
        for path in [f["path"] for f in record["files"]] + [
            f"{episode_dir}/episode.json"
        ]:
            self._stager.adopt(os.path.join(root, path), f"{prefix}/{path}")
        media = [
            MediaRef(
                camera=f"{r['camera']}.{r['stream']}",
                kind="video",
                path=f"{prefix}/{r['path']}",
                format="mp4",
                frame_count=r["frames"],
                width=r["width"],
                height=r["height"],
                fps=float(r["fps"]),
            )
            for r in record["recordings"]
        ]
        return media, record.get("seed")

    def on_run_end(self, result: RunResult) -> None:
        """Keep the run's telemetry; flag cameras that never yielded a frame."""
        self._telemetry.extend(result.telemetry)
        if self._workload.stop_reason is None:
            self._workload.stop_reason = result.stop_reason
        if self._tree is not None:
            _, root, prefix = self._tree
            windows = os.path.join(root, "telemetry", "windows.jsonl")
            if os.path.isfile(windows):
                self._stager.adopt(windows, f"{prefix}/telemetry/windows.jsonl")
        for cam in self._writers.values():
            try:
                cam.writer.finish()
            except Exception:
                pass
        self._writers = {}
        missing = set(self._cameras) - self._captured - self._disabled
        if missing:
            _warn(
                f"recorder: no frames captured for {sorted(missing)} "
                "(role absent or not a 1/3/4-channel image)"
            )
