"""Record runs and export them as an ``rlmesh.result.v1`` bundle.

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
