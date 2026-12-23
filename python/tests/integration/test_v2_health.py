from __future__ import annotations

import threading
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
from live_support import wait_until
from rlmesh.numpy import realtime as rlmesh
from robots import connect

WAIT = 10.0

EYE = {
    "eyes": {
        "kind": "joints",
        "names": ["pan", "tilt"],
        "fields": ["pos"],
        "hz": 200,
        "command": "position",
        "safe": "hold",
        "hold_max_ms": 200,
    }
}

TRACKER = {
    "hz": 25,
    "actions": {
        "one": {
            "kind": "joints",
            "at": "eye-1:eyes",
            "command": "position",
            "hz": 50,
            "chunk": 2,
        },
        "two": {
            "kind": "joints",
            "at": "eye-2:eyes",
            "command": "position",
            "hz": 50,
            "chunk": 2,
        },
    },
}

VIEWER = {
    "hz": 25,
    "inputs": {"gaze": {"kind": "joints", "at": "eye-1:eyes", "fields": ["pos"]}},
}

PROBE = {
    "hz": 25,
    "inputs": {"gaze": {"kind": "joints", "at": "eye-2:eyes", "fields": ["pos"]}},
    "actions": {
        "two": {
            "kind": "joints",
            "at": "eye-2:eyes",
            "command": "position",
            "hz": 50,
            "chunk": 2,
        }
    },
}


@pytest.fixture
def host() -> Iterator[rlmesh.Host]:
    with rlmesh.Host() as host:
        yield host


class Eyes:
    def __init__(self, host: rlmesh.Host) -> None:
        joined = [connect(name, EYE, session=host) for name in ("eye-1", "eye-2")]
        self.eyes = [robot for robot, _ in joined]
        self.gazes = [added["eyes"] for _, added in joined]
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def __enter__(self) -> Eyes:
        self.eyes[0].arm()
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(WAIT)
        for eye in self.eyes:
            eye.close()

    def _loop(self) -> None:
        rate = rlmesh.Rate(200)
        while not self._stop.is_set():
            for gaze in self.gazes:
                gaze.publish(pos=np.zeros(2, np.float32))
                gaze.due()
            rate.sleep()


def test_a_viewer_reads_every_link_and_each_robots_refusals(host: rlmesh.Host) -> None:
    def gaze(obs: rlmesh.Observation) -> dict[str, Any]:
        chunk = np.full((2, 2), 0.25, np.float32)
        return {"one": chunk, "two": chunk}

    with (
        Eyes(host) as rig,
        rlmesh.Controller(TRACKER, session=host, name="tracker") as tracker,
        rlmesh.Controller(VIEWER, session=host, name="viewer") as viewer,
        rlmesh.Controller(
            PROBE, session=host, name="prober", priority="operator"
        ) as prober,
    ):
        tracker.bind()
        viewer.bind()
        prober.bind()
        out: list[object] = []
        thread = threading.Thread(
            target=lambda: out.append(tracker.run(gaze, duration=30.0)), daemon=True
        )
        thread.start()
        wait_until("the tracker sending", lambda: tracker.stats()["chunks_sent"] > 5)

        prober.acquire()
        two = rig.gazes[1]

        def refused() -> bool:
            if two.edge_stats()["rejected_by"].get("invalid_value", 0) > 0:
                return True
            try:
                obs = prober.observe()
            except rlmesh.StartSkipped:
                return False
            prober.send({"two": np.full((2, 2), np.nan, np.float32)}, obs)
            return False

        wait_until("eye 2 refusing a chunk for its value", refused)

        seen = [viewer.health()]

        def reported() -> bool:
            eye = seen[-1]["links"].get("eye-2", {})
            if eye.get("rejected_by", {}).get("invalid_value", 0) > 0:
                return True
            seen.append(viewer.health(wait=True))
            return False

        wait_until("the viewer's health to show eye 2's refusal", reported, interval=0)
        links = seen[-1]["links"]
        assert {"eye-1", "eye-2", "tracker", "viewer", "prober"} <= set(links), links
        for name in ("eye-1", "eye-2", "tracker", "viewer", "prober"):
            link = links[name]
            assert link["heartbeats"] > 0, link
            assert link["rtt_ms"] is not None and link["rtt_ms"] > 0, link
            assert link["offset_error_ms"] is not None, link
            assert link["health"] == "ok", link
        assert links["eye-2"]["rejected"] >= 1
        assert links["eye-1"]["rejected_by"] == {}
        assert links["eye-1"]["last_chunk_accepted"] > 0
        assert links["eye-1"]["published"]["eye-1:eyes"]["published"] > 0
        assert links["tracker"]["run"]["chunks_sent"] > 0
        assert links["viewer"]["run"] is not None
        assert links["viewer"]["last_seq_seen"]["eye-1:eyes"] > 0
        assert links["eye-1"]["run"] is None

        now = rig.eyes[0].health()
        later = rig.eyes[0].health(wait=True)
        assert later["host_ns"] > now["host_ns"]
        assert set(later["links"]) == set(links)
        with pytest.raises(TimeoutError, match="health"):
            viewer.health(wait=True, timeout=0.001)

        tracker.stop()
        thread.join(WAIT)
        assert isinstance(out[0], dict)
