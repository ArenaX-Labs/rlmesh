"""Record eval runs and export a portable bundle.

The :class:`Recorder` captures per-episode outcomes and optional video from a
run and writes an ``rlmesh.result.v1`` bundle. Video is recorded from image
observations as AV1 mp4 or copied from an env-produced file.

A robot session is recorded by :class:`SessionRecorder` to an MCAP file, which
:func:`read_recording` summarises and :mod:`rlmesh.recorder.lerobot` exports.
"""

from __future__ import annotations

from .constants import SCHEMA
from .recorder import Recorder
from .schema import EpisodeRecord, MediaRef, ResultSet, WorkloadRecord
from .session import SessionRecorder, read_recording

__all__ = [
    "SCHEMA",
    "EpisodeRecord",
    "MediaRef",
    "Recorder",
    "ResultSet",
    "SessionRecorder",
    "WorkloadRecord",
    "read_recording",
]
