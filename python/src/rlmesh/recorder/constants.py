"""Names and defaults of the recorder."""

from __future__ import annotations

from .._models._view import RENDER_SOURCE

#: An added field keeps the tag; a breaking change gets a new one.
SCHEMA = "rlmesh.result.v1"

RESULT_FILENAME = "result.json"

MEDIA_DIR = "media"

#: The first hit wins.
DEFAULT_VIDEO_INFO_KEYS = ("video_artifact_path", "video_url")

DEFAULT_CAMERA = "default"

RENDER_CAMERA = RENDER_SOURCE

DEFAULT_FPS = 30

DEFAULT_CODEC = "av1"

DEFAULT_QUALITY = 60

NO_EPISODES = (
    "a run on the wall clock has no episodes, and a result bundle holds nothing "
    "else: read what the run counted in result.wall, and record the robot's session "
    "for its data"
)
