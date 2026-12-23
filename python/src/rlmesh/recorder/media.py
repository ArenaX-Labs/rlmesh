"""Recorded and copied videos in a temporary folder, until the export."""

from __future__ import annotations

import os
import shutil
import tempfile
from typing import TYPE_CHECKING

from .constants import DEFAULT_CODEC, DEFAULT_FPS, DEFAULT_QUALITY, MEDIA_DIR
from .frames import sanitize_part
from .schema import MediaRef

if TYPE_CHECKING:
    from .._rlmesh import PyVideoWriter


class MediaStager:
    """Holds the temporary folder and the list of files for the bundle."""

    def __init__(
        self,
        *,
        fps: int = DEFAULT_FPS,
        quality: int = DEFAULT_QUALITY,
        codec: str = DEFAULT_CODEC,
        ffmpeg: str | None = None,
    ) -> None:
        self._dir: str | None = None
        self._closed = False
        self.fps = fps
        self.quality = quality
        self.codec = codec
        self.ffmpeg = ffmpeg
        self.assets: list[tuple[str, str]] = []
        self._used: set[str] = set()

    def _staging_dir(self) -> str:
        if self._dir is None:
            self._dir = tempfile.mkdtemp(prefix="rlmesh-recorder-")
        return self._dir

    def _unique_rel(self, prefix: str, episode_index: int, filename: str) -> str:
        """Two cameras whose names differ only in unsafe characters would share a path."""
        rel = self._rel(prefix, episode_index, filename)
        if rel not in self._used:
            self._used.add(rel)
            return rel
        stem, dot, ext = filename.rpartition(".")
        i = 2
        while True:
            alt = self._rel(prefix, episode_index, f"{stem}-{i}{dot}{ext}")
            if alt not in self._used:
                self._used.add(alt)
                return alt
            i += 1

    @staticmethod
    def _rel(prefix: str, episode_index: int, filename: str) -> str:
        return f"{MEDIA_DIR}/{prefix}/ep{episode_index:05d}/{filename}"

    def open_video(
        self, *, prefix: str, episode_index: int, camera: str, width: int, height: int
    ) -> tuple[PyVideoWriter, str, str]:
        """``(writer, staged, rel)``; :meth:`commit` adds the file, so a failed one leaves no trace."""
        from .._rlmesh import PyVideoWriter

        rel = self._unique_rel(prefix, episode_index, f"{sanitize_part(camera)}.mp4")
        handle, staged = tempfile.mkstemp(suffix=".mp4", dir=self._staging_dir())
        os.close(handle)
        writer = PyVideoWriter(
            staged, width, height, self.fps, self.quality, self.codec, self.ffmpeg
        )
        return writer, staged, rel

    def commit(self, staged: str, rel: str) -> None:
        """Add a finished file to the bundle."""
        self.assets.append((staged, rel))

    def tree_dir(self) -> str:
        """A new folder for an artifact tree."""
        return tempfile.mkdtemp(dir=self._staging_dir())

    def adopt(self, staged: str, rel: str) -> None:
        """Add the file at ``staged`` as ``rel``, once."""
        if rel not in self._used:
            self._used.add(rel)
            self.assets.append((staged, rel))

    def carry_file(
        self, *, prefix: str, episode_index: int, camera: str, source: str
    ) -> MediaRef | None:
        """Copy the env's video now, since the env may write the next episode to the same path."""
        if not source or not os.path.isfile(source):
            return None
        ext = os.path.splitext(source)[1].lstrip(".").lower() or "bin"
        rel = self._unique_rel(prefix, episode_index, f"{sanitize_part(camera)}.{ext}")
        handle, staged = tempfile.mkstemp(suffix=f".{ext}", dir=self._staging_dir())
        os.close(handle)
        shutil.copyfile(source, staged)
        self.assets.append((staged, rel))
        return MediaRef(camera=camera, kind="video", path=rel, format=ext)

    def video_ref(
        self, *, camera: str, path: str, meta: tuple[int, int, int]
    ) -> MediaRef:
        """Manifest row for a recorded video from its ``(frames, width, height)``."""
        frames, width, height = meta
        return MediaRef(
            camera=camera,
            kind="video",
            path=path,
            format="mp4",
            frame_count=frames,
            width=width,
            height=height,
            fps=float(self.fps),
        )

    @property
    def closed(self) -> bool:
        """Whether :meth:`cleanup` ran (staged assets, if any, are gone)."""
        return self._closed

    def cleanup(self) -> None:
        """Remove the temporary folder."""
        self._closed = True
        if self._dir is not None:
            shutil.rmtree(self._dir, ignore_errors=True)
            self._dir = None
