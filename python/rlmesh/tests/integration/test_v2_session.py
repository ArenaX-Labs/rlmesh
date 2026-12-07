from __future__ import annotations

import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import rlmesh.realtime as rlmesh
from rlmesh import _rlmesh
from rlmesh.realtime import results
from robots import connect
from typed_results import check

REPO_ROOT = Path(__file__).resolve().parents[4]
SPEC = REPO_ROOT / "crates" / "rlmesh-session-core" / "tests"
WAIT = 10.0

UR_JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]
HOME = np.array([0.0, -1.57, 1.57, -1.57, -1.57, 0.0], dtype=np.float32)

SINE = {
    "hz": 50,
    "inputs": {
        "q": {"kind": "joints", "at": "arm", "fields": ["pos"], "names": UR_JOINTS},
        "ft": {"kind": "wrench", "at": "wrist/ft", "frame": "tool0"},
        "wrist": {"kind": "camera", "at": "wrist/cam", "size": (96, 96)},
        "prompt": {"kind": "text", "at": "/task"},
    },
    "actions": {
        "arm": {
            "kind": "joints",
            "at": "arm",
            "command": "position",
            "names": UR_JOINTS,
            "hz": 100,
            "chunk": 10,
        },
        "gripper": {
            "kind": "gripper",
            "at": "gripper",
            "command": "position",
            "hz": 100,
            "chunk": 10,
        },
    },
    "allow": ["resize", "crop"],
}

HOLD = {
    "hz": 50,
    "inputs": {
        "q": {"kind": "joints", "at": "arm", "fields": ["pos"], "names": UR_JOINTS}
    },
    "actions": {
        "arm": {
            "kind": "joints",
            "at": "arm",
            "command": "position",
            "names": UR_JOINTS,
            "hz": 100,
            "chunk": 10,
        }
    },
}


def fixture(kind: str, name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(
        (SPEC / "fixtures" / kind / f"{name}.json").read_text()
    )
    return data


def golden(name: str) -> str:
    return (SPEC / "golden" / f"{name}.txt").read_text().rstrip("\n")


def wait_until(
    what: str, done: Callable[[], bool], context: Callable[[], object] = lambda: ""
) -> None:
    deadline = time.monotonic() + WAIT
    while not done():
        assert time.monotonic() < deadline, f"timed out waiting for {what} {context()}"
        time.sleep(0.01)


class FakeUR10e:
    def __init__(self, host: rlmesh.Host, name: str = "ur10e") -> None:
        self.robot, self.parts = connect(name, fixture("robots", "ur10e"), session=host)
        self.q = HOME.copy()
        self.gripper = 1.0
        self.log: list[rlmesh.Tick] = []
        self.targets: list[object] = []
        self._stop = threading.Event()
        self._threads = [
            threading.Thread(target=self._control, daemon=True),
            threading.Thread(target=self._cameras, daemon=True),
        ]

    def __enter__(self) -> FakeUR10e:
        self.robot.arm()
        self.parts["task"].publish("wave the arm")
        for thread in self._threads:
            thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        for thread in self._threads:
            thread.join()
        self.robot.close()

    def _control(self) -> None:
        rate = rlmesh.Rate(500)
        arm, gripper = self.parts["arm"], self.parts["gripper"]
        while not self._stop.is_set():
            arm.publish(pos=self.q, vel=np.zeros(6), effort=np.zeros(6))
            self.parts["wrist/ft"].publish(force=[0.0, 0.0, 9.8], torque=np.zeros(3))
            gripper.publish([self.gripper])
            target = arm.due()
            if arm.tick is not None:
                if isinstance(target, np.ndarray):
                    self.q = target.astype(np.float32)
                self.log.append(arm.tick)
                self.targets.append(target)
            opening = gripper.due()
            if isinstance(opening, np.ndarray):
                self.gripper = float(opening[0])
            rate.sleep()

    def _cameras(self) -> None:
        wrist = np.zeros((480, 640, 3), dtype=np.uint8)
        scene = np.zeros((720, 1280, 3), dtype=np.uint8)
        rate = rlmesh.Rate(10)
        frame = 0
        while not self._stop.is_set():
            wrist[:, :, 0] = frame % 255
            self.parts["wrist/cam"].publish(wrist)
            self.parts["scene/cam"].publish(scene)
            frame += 1
            rate.sleep()

    def driven(self, predicate: Callable[[rlmesh.Tick], bool], n: int = 5) -> bool:
        recent = self.log[-n:]
        return len(recent) == n and all(
            d.mode == "driving" and predicate(d) for d in recent
        )


@pytest.fixture
def host() -> Iterator[rlmesh.Host]:
    with rlmesh.Host(lease_grace_ms=1000) as host:
        yield host


def in_thread(target: Callable[[], object]) -> tuple[threading.Thread, list[object]]:
    out: list[object] = []

    def run() -> None:
        try:
            out.append(target())
        except BaseException as exc:
            out.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, out


def raised(out: list[object]) -> bool:
    if out and isinstance(out[0], BaseException):
        raise out[0]
    return False


def test_the_sessions_key_is_in_the_address_never_in_a_repr(host: rlmesh.Host) -> None:
    key = host.address.partition("#")[2]
    assert len(key) > 52
    with FakeUR10e(host) as ur:
        assert key in ur.robot.address
        for shown in (repr(host), str(host), repr(ur.robot)):
            assert key not in shown, shown


def test_a_python_controller_drives_a_python_robot_on_loopback(
    host: rlmesh.Host,
) -> None:
    seen: list[rlmesh.Observation] = []

    def predict(obs: rlmesh.Observation) -> dict[str, np.ndarray[Any, Any]]:
        seen.append(obs)
        t = obs.meta.time_ns / 1e9 + np.arange(10) * 0.01
        arm = HOME[None] + 0.1 * np.sin(2 * np.pi * t)[:, None]
        return {"arm": arm, "gripper": np.full((10, 1), 0.5)}

    with (
        FakeUR10e(host) as ur,
        rlmesh.Controller(SINE, session=host, name="sine") as controller,
    ):
        binding = controller.bind("ur10e").binding
        assert re.search(
            r"wrist +in +wrist/cam +bound +decode\(jpeg\) → crop\(640x480 → 96x96, bilinear\)",
            str(binding),
        )
        assert binding.json["actions"][0]["chunk"] == 10
        assert len(binding.fingerprint) == 16
        thread, result = in_thread(lambda: controller.run(predict, duration=30.0))
        wait_until(
            "the arm driven by the sine",
            lambda: (
                raised(result)
                or ur.driven(lambda d: abs(float(np.asarray(d.value)[0])) <= 0.1001)
            ),
            lambda: {"stats": controller.stats(), "holds": controller.holds},
        )
        wait_until("the gripper commanded", lambda: abs(ur.gripper - 0.5) < 1e-6)
        controller.stop()
        thread.join(WAIT)
        stats = result[0]
        assert isinstance(stats, dict), stats
        assert stats["completions"] > 0 and stats["chunks_sent"] > 0
        assert stats["send_errors"] == 0
        inputs = {i["entry"]: i for i in stats["inputs"]}
        assert inputs["q"]["part"] == "ur10e:arm"
        assert inputs["q"]["received"] > 0
        assert inputs["ft"]["lost"] >= 0, "counted, whatever the link dropped"
        assert not controller.holds, "a stopped run releases its leases"

        obs = seen[-1]
        assert set(obs) == {"q", "ft", "wrist", "prompt"}
        assert obs["q"].shape == (6,) and obs["q"].dtype == np.float32
        assert obs["ft"].shape == (6,)
        assert obs["wrist"].shape == (96, 96, 3) and obs["wrist"].dtype == np.uint8
        assert not obs["wrist"].flags.writeable, "observation arrays are read-only"
        assert obs["prompt"] == "wave the arm"
        assert set(obs.meta.ages_ns) == {"q", "ft", "wrist", "prompt"}
        assert not obs.meta.stale

        driving = [d for d in ur.log if d.mode == "driving"]
        assert driving and all(d.path == "arm" for d in driving)
        assert any(path == "arm" for path, _, _ in driving[-1].based_on)
        edge = ur.parts["arm"].edge_stats()
        assert edge["accepted"] > 0 and edge["rejected"] == 0, edge["rejected_by"]
        assert edge["clock_refused"] is None
        assert edge["received"] == edge["accepted"]
        assert len(edge["late_ms"]) == 8 and sum(edge["late_ms"]) == edge["accepted"]
        assert edge["late_max_ms"] >= 0.0 and edge["gap_max_ms"] >= 0.0

        def robot_row() -> dict[str, Any] | None:
            rows = {row["participant"]: row for row in host.health()}
            row = rows.get("ur10e")
            return row if row and row["chunks_accepted"] > 0 else None

        wait_until(
            "the robot's chunk timing in the host's health",
            lambda: robot_row() is not None,
        )
        row = robot_row()
        assert row is not None and row["data_path"] == "tcp"
        assert row["datagram_board"] is None and row["datagram_host"] is None
        timing = row["chunk_timing"]["ur10e:arm"]
        assert timing["accepted"] > 0 and len(timing["late_ms"]) == 8
        assert edge["modes"]["safe"] == (0, 0), "a released lease never latches safe"


def test_a_group_member_reads_only_its_own_command(host: rlmesh.Host) -> None:
    spec = {
        "hz": 50,
        "actions": {
            "tcp": rlmesh.actions.pose(
                "arm/tcp",
                command=rlmesh.Command.DELTA,
                rotation="axis_angle",
                hz=100,
                chunk=10,
            )
        },
    }

    def predict(obs: rlmesh.Observation) -> dict[str, np.ndarray[Any, Any]]:
        return {"tcp": np.zeros((10, 6))}

    with (
        FakeUR10e(host) as ur,
        rlmesh.Controller(spec, session=host, name="tcp") as controller,
    ):
        controller.bind("ur10e")
        thread, result = in_thread(lambda: controller.run(predict, duration=30.0))
        wait_until(
            "the tool pose driven through the arm's group",
            lambda: (
                raised(result)
                or ur.driven(
                    lambda d: d.path == "arm/tcp"
                    and set(cast("Any", d.value)) == {"pos", "rot"}
                )
            ),
            lambda: {"stats": controller.stats(), "log": ur.log[-1:]},
        )
        controller.stop()
        thread.join(WAIT)
        for_tcp = [
            target
            for tick, target in zip(ur.log, ur.targets, strict=False)
            if tick.path == "arm/tcp"
        ]
        assert for_tcp and all(target is None for target in for_tcp)


def test_the_binding_table_and_refusals_match_the_conformance_goldens(
    host: rlmesh.Host,
) -> None:
    robot, _ = connect("ur10e", fixture("robots", "ur10e"), session=host)
    rtde, _ = connect("ur10e_rtde", fixture("robots", "ur10e_rtde"), session=host)
    try:
        with rlmesh.Controller(
            fixture("controllers", "pi0_single"), session=host, name="pi0_single"
        ) as pi0:
            binding = pi0.bind("ur10e").binding
            assert binding.table.rstrip("\n") == golden("pi0_single__ur10e")
            assert binding.warnings and "gripper" in binding.warnings[0]

        refused = rlmesh.Controller(
            fixture("controllers", "force_controller"),
            session=host,
            name="force_controller",
        )
        with pytest.raises(rlmesh.BindingRefused) as caught:
            refused.bind("ur10e_rtde")
        assert str(caught.value).rstrip("\n") == golden(
            "force_controller__ur10e_rtde__refused"
        )
        assert caught.value.problems == [("incompatible", "input", "ft")]
        assert "wrist/ft" in str(refused.bind("ur10e").binding)
        refused.close()

        with pytest.raises(rlmesh.BindingRefused, match="unknown conversion"):
            rlmesh.Controller(HOLD, session=host, name="typo").bind(
                "ur10e", allow=["resise"]
            )
    finally:
        rtde.close()
        robot.close()


def test_an_operator_preempts_the_model_which_stays_stopped_until_resumed(
    host: rlmesh.Host,
) -> None:
    def hold(target: float) -> Callable[[rlmesh.Observation], dict[str, Any]]:
        return lambda obs: {"arm": np.full((10, 6), target, dtype=np.float32)}

    with (
        FakeUR10e(host) as ur,
        rlmesh.Controller(HOLD, session=host, name="model") as model,
        rlmesh.Controller(
            HOLD, session=host, name="teleop", priority="operator"
        ) as operator,
    ):
        model.bind("ur10e")
        operator.bind("ur10e")
        thread, result = in_thread(lambda: model.run(hold(0.25), duration=30.0))
        wait_until(
            "the model driving",
            lambda: (
                raised(result)
                or ur.driven(lambda d: float(np.asarray(d.value)[0]) == 0.25)
            ),
            lambda: {"stats": model.stats(), "holds": model.holds},
        )
        model_token = ur.log[-1].lease_token
        assert model_token is not None

        tokens = operator.acquire()
        assert tokens["ur10e:arm"] > model_token
        wait_until("the model's lease gone", lambda: not model.holds)
        streaming = threading.Event()

        def teleop() -> None:
            while not streaming.is_set():
                try:
                    obs = operator.observe()
                except rlmesh.StartSkipped:
                    time.sleep(0.01)
                    continue
                sent = operator.send({"arm": np.full((10, 6), 0.75)}, obs)
                if sent["arm"] is None:
                    raise AssertionError(
                        f"the operator lost its lease (holds={operator.holds})"
                    )
                time.sleep(0.01)

        operator_thread, operator_result = in_thread(teleop)
        wait_until(
            "the operator driving",
            lambda: (
                raised(operator_result)
                or ur.driven(lambda d: float(np.asarray(d.value)[0]) == 0.75)
            ),
            lambda: {
                "teleop": operator_result,
                "rejected_by": ur.parts["arm"].edge_stats()["rejected_by"],
                "recent": [(d.mode, d.lease_token) for d in ur.log[-5:]],
                "operator_holds": operator.holds,
            },
        )
        assert ur.log[-1].lease_token == tokens["ur10e:arm"]
        wait_until(
            "the preempted model skipping a start",
            lambda: raised(result) or model.stats()["skipped"]["parked"] > 0,
            lambda: {"stats": model.stats(), "holds": model.holds},
        )
        assert model.stats()["parked"] == ["ur10e:arm"]

        with pytest.raises(rlmesh.SessionRefused) as busy:
            model.acquire()
        assert busy.value.status == "LEASE_BUSY"

        streaming.set()
        operator_thread.join(WAIT)
        assert operator_result == [None]
        operator.release()
        parked = model.stats()["skipped"]["parked"]
        wait_until(
            "the model parked and the arm safe",
            lambda: (
                raised(result)
                or (
                    model.stats()["skipped"]["parked"] >= parked + 25
                    and ur.log[-1].mode == "safe"
                )
            ),
            lambda: {"stats": model.stats(), "recent": ur.log[-1:]},
        )
        assert not model.holds
        events = [e for e in model.events() if e["kind"] == "parked"]
        assert [(e["part"], e["by"], e["message"]) for e in events] == [
            (
                "ur10e:arm",
                "teleop",
                "ur10e:arm was taken by teleop at Operator; this controller stays "
                "stopped until controller.resume()",
            )
        ]

        assert model.resume() == ["ur10e:arm"]
        assert model.stats()["parked"] == []
        wait_until(
            "the model driving again",
            lambda: (
                raised(result)
                or ur.driven(lambda d: float(np.asarray(d.value)[0]) == 0.25)
            ),
            lambda: {"stats": model.stats(), "holds": model.holds},
        )
        resumed = ur.log[-1].lease_token
        assert resumed is not None and resumed > tokens["ur10e:arm"]
        model.stop()
        thread.join(WAIT)
        assert isinstance(result[0], dict)


def test_a_model_set_to_resume_on_its_own_takes_the_arm_back_when_the_operator_lets_go(
    host: rlmesh.Host,
) -> None:
    def hold(target: float) -> Callable[[rlmesh.Observation], dict[str, Any]]:
        return lambda obs: {"arm": np.full((10, 6), target, dtype=np.float32)}

    with (
        FakeUR10e(host) as ur,
        rlmesh.Controller(HOLD, session=host, name="model") as model,
        rlmesh.Controller(
            HOLD, session=host, name="teleop", priority="operator"
        ) as operator,
    ):
        model.bind("ur10e")
        operator.bind("ur10e")
        with pytest.raises(TypeError, match="Resume"):
            model.run(hold(0.25), resume="auto")  # type: ignore[arg-type]
        thread, result = in_thread(
            lambda: model.run(hold(0.25), duration=30.0, resume=rlmesh.Resume.AUTO)
        )

        def driving() -> bool:
            return raised(result) or ur.driven(
                lambda d: float(np.asarray(d.value)[0]) == 0.25
            )

        wait_until("the model driving", driving)
        operator.acquire()
        wait_until("the model's lease gone", lambda: not model.holds)
        assert model.stats()["parked"] == []
        operator.release()
        wait_until("the model driving again, unresumed", driving)
        stats = model.stats()
        assert stats["skipped"]["parked"] == 0
        assert not [e for e in model.events() if e["kind"] == "parked"]
        model.stop()
        thread.join(WAIT)
        assert isinstance(result[0], dict)


def test_an_operator_hands_the_arm_back_and_the_parked_model_resumes_it(
    host: rlmesh.Host,
) -> None:
    def hold(target: float) -> Callable[[rlmesh.Observation], dict[str, Any]]:
        return lambda obs: {"arm": np.full((10, 6), target, dtype=np.float32)}

    with (
        FakeUR10e(host) as ur,
        rlmesh.Controller(HOLD, session=host, name="model") as model,
        rlmesh.Controller(
            HOLD, session=host, name="teleop", priority="operator"
        ) as operator,
    ):
        model.bind("ur10e")
        operator.bind("ur10e")
        thread, result = in_thread(lambda: model.run(hold(0.25), duration=30.0))

        def driving() -> bool:
            return raised(result) or ur.driven(
                lambda d: float(np.asarray(d.value)[0]) == 0.25
            )

        wait_until("the model driving", driving)
        operator.acquire()
        wait_until("the model parked", lambda: model.stats()["parked"] == ["ur10e:arm"])

        handed = operator.release(to="model")
        assert handed == [{"to": "model", "parts": ["ur10e:arm"], "taken": True}]
        check(handed, list[results.HandBack], "release(to=)")
        wait_until("the model driving again, handed back", driving)
        assert model.stats()["parked"] == []
        taken = model.events()
        check(taken, list[results.Event], "events()")
        events = [e for e in taken if e["kind"] == "handed_back"]
        assert [(e["part"], e["by"]) for e in events] == [("ur10e:arm", "teleop")]
        with pytest.raises(rlmesh.SessionRefused, match="holds no lease"):
            operator.release(to="model")
        with pytest.raises(ValueError, match="priority"):
            operator.release(to="robot")
        model.stop()
        thread.join(WAIT)
        assert isinstance(result[0], dict)


def test_a_controller_whose_only_robot_closes_binds_again_when_it_returns(
    host: rlmesh.Host,
) -> None:
    def hold(obs: rlmesh.Observation) -> dict[str, Any]:
        return {"arm": np.full((10, 6), 0.25, dtype=np.float32)}

    def driving(ur: FakeUR10e) -> bool:
        return raised(result) or ur.driven(
            lambda d: float(np.asarray(d.value)[0]) == 0.25
        )

    with rlmesh.Controller(HOLD, session=host, name="model") as model:
        ur = FakeUR10e(host).__enter__()
        model.bind("ur10e")
        thread, result = in_thread(lambda: model.run(hold, duration=60.0))
        wait_until("the model driving", lambda: driving(ur))

        ur.__exit__(None, None, None)
        skipped = 0

        def waiting() -> bool:
            nonlocal skipped
            raised(result)
            skipped = model.stats()["skipped"]["publisher_gone"]
            return skipped >= 10

        wait_until("starts skipped while the robot is away", waiting)
        lost = [e for e in model.events() if e["kind"] == "input_lost"]
        assert lost and lost[0]["part"] == "ur10e:arm", lost
        assert "ur10e left the session" in lost[0]["message"]
        assert thread.is_alive()

        with FakeUR10e(host) as back:
            wait_until(
                "the controller bound again",
                lambda: raised(result)
                or any(e["kind"] == "rebound" for e in model.events()),
            )
            back.robot.rearm("ur10e")
            wait_until("the model driving again", lambda: driving(back))
            model.stop()
            thread.join(WAIT)
        assert isinstance(result[0], dict)


def test_a_recorder_writes_the_session_to_mcap_and_reads_it_back(
    host: rlmesh.Host, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "session.mcap"
    with rlmesh.SessionRecorder(path, session=host) as recorder:
        with (
            FakeUR10e(host) as ur,
            rlmesh.Controller(HOLD, session=host, name="model") as model,
        ):
            model.bind("ur10e")
            thread, result = in_thread(
                lambda: model.run(
                    lambda obs: {"arm": np.full((10, 6), 0.25, dtype=np.float32)},
                    duration=30.0,
                )
            )
            wait_until("the model driving", lambda: ur.driven(lambda d: True, n=50))
            model.stop()
            thread.join(WAIT)
            assert isinstance(result[0], dict)
    stats = recorder.stats
    assert stats is not None and stats["messages"] > 0
    assert recorder.close() == stats, "closing twice keeps the stats"

    summary = rlmesh.read_recording(path)
    assert summary["messages"] == stats["messages"]
    topics = summary["topics"]
    for topic in (
        "/ur10e/arm",
        "/ur10e/arm/_applied",
        "/ur10e/arm/_chunks",
        "/ur10e/wrist/cam",
        "/_session/authority",
        "/_session/bindings",
    ):
        row = topics[topic]
        assert row["messages"] > 0, topic
        assert row["undecodable"] == 0, topic
        assert row["log_time_monotonic"] and row["publish_time_monotonic"], topic
    assert topics["/ur10e/arm/_chunks"]["schema"] == "rlmesh.session.v2.ActionChunk"
    assert "rlmesh.robot.ur10e" in summary["metadata"]
    arm = [lease for lease in summary["leases"] if lease["part"] == "ur10e/arm"]
    assert arm[0]["holder"] == "model" and arm[0]["priority"] == "model"

    from rlmesh.realtime import lerobot

    take = tmp_path / "collected" / "default" / "1"
    take.mkdir(parents=True)
    path.rename(take / path.name)
    arm_topic = topics["/ur10e/arm"]
    (take / "episode.json").write_text(
        json.dumps(
            {
                "task": "hold",
                "start_ns": arm_topic["first_log_ns"],
                "end_ns": arm_topic["last_log_ns"],
                "success": True,
            }
        )
    )
    [episode] = lerobot._takes(take.parent, include_failed=False)
    frames = list(lerobot._frames(episode, fps=30))
    assert len(frames) > 1
    states, actions, cameras = lerobot._layout(frames[-1], None)
    assert "ur10e/arm" in states and actions == ["ur10e/arm/_applied"]
    assert cameras == {
        "observation.images.scene_cam": "ur10e/scene/cam",
        "observation.images.wrist_cam": "ur10e/wrist/cam",
    }
    np.testing.assert_allclose(lerobot._numbers(frames[-1]["ur10e/arm/_applied"]), 0.25)

    datasets = fake_lerobot(monkeypatch)
    out = tmp_path / "dataset"
    assert lerobot.export(take.parent, out, repo_id="me/ur10e", fps=30) == 1
    [dataset] = datasets
    assert dataset.root == out and dataset.fps == 30
    assert dataset.robot_type == "ur10e"
    assert dataset.features["action"]["shape"] == (6,)
    assert dataset.features["observation.images.wrist_cam"]["shape"] == (480, 640, 3)
    [rows] = dataset.episodes
    assert rows and all(row["task"] == "hold" for row in rows)
    assert rows[-1]["observation.images.scene_cam"].shape == (720, 1280, 3)
    np.testing.assert_allclose(rows[-1]["action"], 0.25)
    assert dataset.finalized

    segment = next(take.glob("*.mcap"))
    whole = fake_lerobot(monkeypatch)
    assert (
        lerobot.export(segment, tmp_path / "whole", repo_id="me/ur10e", task="wave")
        == 1
    )
    assert len(whole[0].episodes[0]) >= len(rows)
    assert whole[0].episodes[0][0]["task"] == "wave"


class FakeDataset:
    def __init__(
        self,
        repo_id: str,
        fps: int,
        features: dict[str, Any],
        root: Path,
        robot_type: str,
    ) -> None:
        self.repo_id, self.fps, self.features = repo_id, fps, features
        self.root, self.robot_type = Path(root), robot_type
        self.episodes: list[list[dict[str, Any]]] = []
        self.frames: list[dict[str, Any]] = []
        self.finalized = False

    def add_frame(self, row: dict[str, Any]) -> None:
        for key, feature in self.features.items():
            assert tuple(np.shape(row[key])) == tuple(feature["shape"]), key
        self.frames.append(row)

    def save_episode(self) -> None:
        self.episodes.append(self.frames)
        self.frames = []

    def finalize(self) -> None:
        self.finalized = True


def fake_lerobot(monkeypatch: pytest.MonkeyPatch) -> list[FakeDataset]:
    import types

    created: list[FakeDataset] = []

    class LeRobotDataset:
        @staticmethod
        def create(
            repo_id: str,
            fps: int,
            *,
            features: dict[str, Any],
            root: Path,
            robot_type: str,
            use_videos: bool,
        ) -> FakeDataset:
            assert use_videos
            created.append(FakeDataset(repo_id, fps, features, root, robot_type))
            return created[-1]

    module = types.ModuleType("lerobot.datasets.lerobot_dataset")
    module.LeRobotDataset = LeRobotDataset  # type: ignore[attr-defined]
    for name in ("lerobot", "lerobot.datasets"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return created


def test_a_controller_publishes_annotations_under_its_name_and_never_binds_them(
    host: rlmesh.Host, tmp_path: Path
) -> None:
    gaze = {
        "hz": 25,
        "actions": {
            "gaze": {"kind": "joints", "at": "eyes", "command": "position", "hz": 50}
        },
    }
    target = {
        "target": {"kind": "x/target", "hz": 25, "fields": {"xy": ["float32", [2]]}}
    }
    path = tmp_path / "tracked.mcap"
    eye, _ = connect("eye-1", EYE, session=host)
    try:
        eye.arm()
        with (
            rlmesh.SessionRecorder(path, session=host),
            rlmesh.Controller(
                gaze, session=host, name="tracker", publishes=target
            ) as tracker,
        ):
            binding = tracker.bind().binding
            assert "binding tracker on eye-1" in str(binding), str(binding)
            with pytest.raises(ValueError, match="no part 'boxes'"):
                tracker.publish("boxes", np.zeros(2, np.float32))
            sent = []
            for i in range(25):
                sent.append(
                    tracker.publish("target", np.array([0.01 * i, 0.5], np.float32))
                )
                time.sleep(0.02)
            assert any(seq is not None for seq in sent)
        with pytest.raises(ValueError, match="publishes nothing"):
            plain = rlmesh.Controller(gaze, session=host, name="plain")
            with plain:
                plain.bind("eye-1")
                plain.publish("target", np.zeros(2, np.float32))
    finally:
        eye.close()
    topics = rlmesh.read_recording(path)["topics"]
    assert topics["/tracker/target"]["messages"] >= 1
    assert topics["/tracker/target"]["undecodable"] == 0


def test_a_camera_publishes_frames_it_already_encoded(
    host: rlmesh.Host, tmp_path: Path
) -> None:
    pil = pytest.importorskip("PIL.Image")

    def jpeg(width: int, height: int) -> bytes:
        out = io.BytesIO()
        pil.new("RGB", (width, height), (200, 30, 30)).save(out, "JPEG")
        return out.getvalue()

    path = tmp_path / "jpeg.mcap"
    webcam = rlmesh.Robot("webcam", session=host)
    cam = webcam.add(
        "cam", rlmesh.parts.Camera(hz=20, width=64, height=48, encoding="jpeg")
    )
    with webcam.connect(), rlmesh.SessionRecorder(path, session=host):
        frame = jpeg(64, 48)
        for _ in range(10):
            cam.publish_jpeg(frame)
            time.sleep(0.06)
        with pytest.raises(ValueError, match="32x24"):
            cam.publish_jpeg(jpeg(32, 24))
        with pytest.raises(ValueError, match="not a JPEG"):
            cam.publish_jpeg(b"not a jpeg")
    raw = rlmesh.Robot("raw", session=host)
    raw_cam = raw.add("cam", rlmesh.parts.Camera(hz=20, width=64, height=48))
    with raw.connect(), pytest.raises(TypeError, match="encoding='jpeg'"):
        raw_cam.publish_jpeg(frame)
    topics = rlmesh.read_recording(path)["topics"]
    assert topics["/webcam/cam"]["messages"] >= 1
    assert topics["/webcam/cam"]["undecodable"] == 0


def test_eyes_with_no_state_export_and_an_idle_eye_keeps_its_last_action(
    host: rlmesh.Host, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rlmesh.realtime import lerobot

    gaze = {
        "hz": 25,
        "actions": {
            "gaze": {"kind": "joints", "at": "eyes", "command": "position", "hz": 50}
        },
    }
    eye = {**EYE, "eyes": {**EYE["eyes"], "safe": "stop"}}
    path = tmp_path / "eyes.mcap"
    stop = threading.Event()
    joined = [connect(name, eye, session=host) for name in ("eye-1", "eye-2")]
    eyes = [robot for robot, _ in joined]
    camera, pi = connect(
        "pi",
        {"cam": {"kind": "camera", "width": 64, "height": 48, "hz": 20}},
        session=host,
    )

    def loop() -> None:
        rate = rlmesh.Rate(200)
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        tick = 0
        while not stop.is_set():
            for _, added in joined:
                added["eyes"].due()
            if tick % 10 == 0:
                pi["cam"].publish(frame)
            tick += 1
            rate.sleep()

    try:
        eyes[0].arm()
        with rlmesh.SessionRecorder(path, session=host):
            ticker = threading.Thread(target=loop, daemon=True)
            ticker.start()
            with (
                rlmesh.Controller(gaze, session=host, name="one") as one,
                rlmesh.Controller(gaze, session=host, name="two") as two,
            ):
                one.bind("eye-1")
                two.bind("eye-2")
                runs = [
                    in_thread(
                        lambda p=p, v=v: p.run(
                            lambda obs, v=v: {"gaze": np.full((1, 2), v, np.float32)},
                            duration=30.0,
                        )
                    )
                    for p, v in ((one, 0.25), (two, 0.5))
                ]
                time.sleep(1.0)
                two.stop()
                runs[1][0].join(WAIT)
                time.sleep(1.5)
                one.stop()
                runs[0][0].join(WAIT)
                for _, out in runs:
                    assert not raised(out)
            stop.set()
            ticker.join(WAIT)
    finally:
        stop.set()
        for robot in (*eyes, camera):
            robot.close()

    datasets = fake_lerobot(monkeypatch)
    assert lerobot.export(path, tmp_path / "out", repo_id="me/eyes", task="track") == 1
    [dataset] = datasets
    assert "observation.state" not in dataset.features
    assert dataset.features["action"]["names"] == [
        "eye-1/eyes/_applied.pos[0]",
        "eye-1/eyes/_applied.pos[1]",
        "eye-2/eyes/_applied.pos[0]",
        "eye-2/eyes/_applied.pos[1]",
    ]
    assert dataset.features["observation.images.pi_cam"]["shape"] == (48, 64, 3)
    assert dataset.robot_type == "eye-1+eye-2+pi"
    [rows] = dataset.episodes
    dispatched: dict[str, list[int]] = {}
    for topic, _, capture_ns, fields in _rlmesh.V2Recorder.samples(str(path), False):
        if fields:
            dispatched.setdefault(topic, []).append(capture_ns)
    one_last = max(dispatched["eye-1/eyes/_applied"])
    two_last = max(dispatched["eye-2/eyes/_applied"])
    assert one_last - two_last > 1_000_000_000
    first = max(min(times) for times in dispatched.values())
    assert len(rows) >= 0.9 * (one_last - first) * 30 / 1e9, len(rows)
    np.testing.assert_allclose(rows[-1]["action"], [0.25, 0.25, 0.5, 0.5])


def test_a_leader_arm_stays_out_of_the_followers_state_unless_asked_for(
    host: rlmesh.Host, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rlmesh.realtime import lerobot

    joints = {"kind": "joints", "count": 2, "fields": ["pos"], "hz": 100}
    follower_map = {
        "arm": {**joints, "command": "position", "safe": "stop", "hold_max_ms": 500}
    }
    mirror = {
        "hz": 25,
        "inputs": {"q": {"kind": "joints", "at": "leader:arm", "fields": ["pos"]}},
        "actions": {"arm": {"kind": "joints", "at": "arm", "command": "position"}},
    }
    path = tmp_path / "teleop.mcap"
    stop = threading.Event()
    leader, leading = connect("leader", {"arm": joints}, session=host)
    follower, following = connect("follower", follower_map, session=host)

    def loop() -> None:
        rate = rlmesh.Rate(200)
        while not stop.is_set():
            leading["arm"].publish(pos=[0.1, 0.2])
            following["arm"].publish(pos=[0.3, 0.4])
            following["arm"].due()
            rate.sleep()

    try:
        follower.arm()
        with rlmesh.SessionRecorder(path, session=host):
            ticker = threading.Thread(target=loop, daemon=True)
            ticker.start()
            with rlmesh.Controller(mirror, session=host, name="mirror") as controller:
                controller.bind("follower")
                thread, out = in_thread(
                    lambda: controller.run(
                        lambda obs: {"arm": np.asarray(obs["q"])[None]}, duration=30.0
                    )
                )
                wait_until(
                    "the follower driven",
                    lambda: following["arm"].edge_stats()["accepted"] > 5,
                )
                controller.stop()
                thread.join(WAIT)
                assert not raised(out)
            stop.set()
            ticker.join(WAIT)
    finally:
        stop.set()
        leader.close()
        follower.close()

    datasets = fake_lerobot(monkeypatch)
    assert lerobot.export(path, tmp_path / "out", repo_id="me/teleop") == 1
    follower_state = ["follower/arm.pos[0]", "follower/arm.pos[1]"]
    assert datasets[0].features["observation.state"]["names"] == follower_state
    np.testing.assert_allclose(
        datasets[0].episodes[0][-1]["observation.state"], [0.3, 0.4]
    )

    both = fake_lerobot(monkeypatch)
    lerobot.export(
        path,
        tmp_path / "both",
        repo_id="me/teleop",
        state=["leader/arm", "follower/arm"],
    )
    assert both[0].features["observation.state"]["names"] == [
        "leader/arm.pos[0]",
        "leader/arm.pos[1]",
        *follower_state,
    ]


def test_a_run_on_a_disarmed_session_says_it_waits_to_be_armed(
    host: rlmesh.Host,
) -> None:
    arm_map = {
        "arm": {
            "kind": "joints",
            "count": 2,
            "fields": ["pos"],
            "hz": 100,
            "command": "position",
            "safe": "stop",
        }
    }
    hold = {
        "hz": 25,
        "actions": {"arm": {"kind": "joints", "at": "arm", "command": "position"}},
    }
    robot, added = connect("arm", arm_map, session=host)
    stop = threading.Event()

    def loop() -> None:
        rate = rlmesh.Rate(200)
        while not stop.is_set():
            added["arm"].due()
            rate.sleep()

    ticker = threading.Thread(target=loop, daemon=True)
    ticker.start()
    try:
        with rlmesh.Controller(hold, session=host, name="hold") as controller:
            controller.bind("arm")
            thread, out = in_thread(
                lambda: controller.run(
                    lambda obs: {"arm": np.zeros((1, 2), np.float32)}, duration=30.0
                )
            )
            said: list[Any] = []

            def says_it_waits() -> bool:
                said.extend(controller.events())
                return any(e["kind"] == "waiting_to_arm" for e in said)

            wait_until("the run says it waits", says_it_waits)
            check(said, list[results.Event], "events()")
            waiting = controller.stats()["waiting"]
            assert waiting.startswith("the session is DISARMED"), waiting
            assert "robot.arm()" in waiting
            assert thread.is_alive() and not raised(out)
            robot.arm()
            wait_until("the run commands once armed", lambda: controller.holds)
            assert controller.stats()["waiting"] is None
            controller.stop()
            thread.join(WAIT)
            assert not raised(out)
    finally:
        stop.set()
        ticker.join(WAIT)
        robot.close()


def test_a_raising_predict_releases_the_leases_and_propagates(
    host: rlmesh.Host,
) -> None:
    calls = 0

    def predict(obs: rlmesh.Observation) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("the model crashed")
        return {"arm": np.repeat(obs["q"][None], 10, axis=0)}

    with (
        FakeUR10e(host),
        rlmesh.Controller(HOLD, session=host, name="crashy") as controller,
    ):
        controller.bind("ur10e")
        with pytest.raises(RuntimeError, match="the model crashed"):
            controller.run(predict, duration=WAIT)
        assert not controller.holds
        with pytest.raises(ValueError, match=r"expected \[10, 6\]"):
            controller.send({"arm": np.zeros(6)}, controller.observe())
        with pytest.raises(ValueError, match="not an action"):
            controller.send({"legs": np.zeros((10, 6))}, controller.observe())


def test_a_local_estop_stops_the_robot_at_once_and_the_host_learns_why(
    host: rlmesh.Host,
) -> None:
    with FakeUR10e(host) as ur:
        ur.robot.estop("button")
        wait_until("the edge in estop", lambda: any(d.mode == "estop" for d in ur.log))
        wait_until(
            "ESTOP_LOCAL at the host",
            lambda: (ur.robot.mode, ur.robot.mode_reason) == ("estop", "estop_local"),
        )
        ur.robot.clear_estop()
        wait_until("the clear", lambda: ur.robot.mode_reason == "estop_cleared")
        assert ur.robot.mode == "estop", "leaving ESTOP still needs disarm and arm"
        ur.robot.disarm()
        ur.robot.arm()
        assert ur.robot.mode == "armed"


def test_publish_checks_fields_dtypes_and_sizes(host: rlmesh.Host) -> None:
    robot, added = connect("ur10e", fixture("robots", "ur10e"), session=host)
    with robot:
        assert robot.parts["wrist/cam"] == "camera"
        arm = added["arm"]
        arm.publish({"pos": HOME, "vel": np.zeros(6), "effort": np.zeros(6)})
        assert added["wrist/ft"].publish(force=[1, 2, 3], torque=[0, 0, 0]) is not None
        with pytest.raises(TypeError, match="missing"):
            arm.publish(pos=HOME)
        with pytest.raises(TypeError, match=r"one keyword per field \(pos=\.\.\.\)"):
            arm.publish(HOME)
        with pytest.raises(ValueError, match="7 elements"):
            added["gripper"].publish(np.zeros(7))
        with pytest.raises(TypeError, match="cannot publish float64 as uint8"):
            added["wrist/cam"].publish(np.zeros((480, 640, 3)))
        with pytest.raises(TypeError, match="publish a str"):
            added["task"].publish(3)
        assert arm.due() is None, "nothing is leased: nothing is due"
        assert not arm.safe
        with pytest.raises(TypeError, match="takes no commands"):
            added["wrist/ft"].due()
        with pytest.raises(rlmesh.SessionException, match="add its parts before"):
            robot.add("elbow", {"kind": "text"})


def test_frames_between_composes_two_placed_poses() -> None:
    from rlmesh.frames import between

    eye = {
        "at": "eyes/left",
        "pose": {"xyz": [0.035, 0.0, 0.30], "quat_xyzw": [0, 0, 0, 1]},
    }
    arm = {"xyz": [0.40, -0.20, 0.0], "quat_xyzw": [0, 0, 0.7071068, 0.7071068]}
    t = between(eye, arm)
    assert t["xyz"] == pytest.approx([0.2, 0.365, 0.3])
    assert t["quat_xyzw"] == pytest.approx([0, 0, -(0.5**0.5), 0.5**0.5])


LOBBY_ARM = {
    "arm": {
        "kind": "joints",
        "count": 2,
        "fields": ["pos"],
        "hz": 100,
        "command": "position",
        "safe": "stop",
        "hold_max_ms": 200,
    }
}
LOBBY_HOLD = {
    "hz": 20,
    "inputs": {"q": {"kind": "joints", "at": "arm", "fields": ["pos"]}},
    "actions": {
        "arm": {
            "kind": "joints",
            "at": "arm",
            "command": "position",
            "hz": 20,
            "chunk": 2,
        }
    },
}


def _free_base() -> int:
    for _ in range(64):
        with (
            socket.socket() as tcp,
            socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp,
        ):
            tcp.bind(("127.0.0.1", 0))
            port = int(tcp.getsockname()[1])
            try:
                udp.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("no free local port")


@pytest.fixture
def daemon(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    state = tempfile.mkdtemp(prefix="rlmd-", dir="/tmp")
    monkeypatch.setenv("RLMESH_STATE_DIR", state)
    base = _free_base()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "rlmesh",
            "host",
            "--lobby",
            "--no-record",
            "--listen",
            f"127.0.0.1:{base}",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        assert proc.stdout is not None
        line = proc.stdout.readline()
        assert "rlmesh host on" in line, line
        yield f"127.0.0.1:{base}"
    finally:
        proc.terminate()
        proc.wait(timeout=WAIT)
        shutil.rmtree(state, ignore_errors=True)


@pytest.mark.skipif(
    not hasattr(_rlmesh, "V2Scene"), reason="the lobby and scenes need a fleet build"
)
def test_a_scene_runs_a_lobby_robot_and_a_python_controller_on_one_machine(
    daemon: str, tmp_path: Path
) -> None:
    from rlmesh.realtime import _fleet

    scene_file = tmp_path / "bench.toml"
    scene_file.write_text(
        '[scene]\nformat = 1\nname = "bench"\nwait = "20s"\n\n'
        '[members.arm]\nrole = "robot"\n\n'
        '[members.pilot]\nrole = "controller"\ndevice = "local"\n'
    )

    def robot() -> str | None:
        lobby = rlmesh.Robot("arm", timeout=3 * WAIT)
        part = lobby.add("arm", LOBBY_ARM["arm"])
        with _fleet.wait_in_lobby(lobby, home=daemon, timeout=3 * WAIT) as arm:
            while _fleet.leaving(arm) is None:
                part.publish(pos=np.zeros(2, dtype=np.float32))
                time.sleep(0.01)
            return _fleet.leaving(arm)

    thread, out = in_thread(robot)
    with _fleet.run_scene(scene_file, home=daemon) as scene:
        assert scene.wait_until("binding", timeout=WAIT)["members"][0] == {
            "name": "arm",
            "stage": "declared",
            "error": None,
        }
        assert scene.address is not None
        with rlmesh.Controller(
            LOBBY_HOLD, session=scene.address, name="pilot"
        ) as controller:
            controller.bind("arm")
            assert scene.wait_until("running", timeout=WAIT)["error"] is None
            stats = controller.run(lambda obs: {"arm": np.zeros((2, 2))}, duration=1.0)
            assert stats["starts"] > 0
            with pytest.raises(rlmesh.SessionRefused, match="arm is in run") as busy:
                _fleet.run_scene(scene_file, home=daemon)
            assert busy.value.status == "ROBOT_BUSY"
        assert scene.stop()["stage"] == "ended"
    thread.join(WAIT)
    assert not raised(out)
    assert out == ["scene_ended"]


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

EYES = {
    "hz": 25,
    "actions": {
        "one": {"kind": "joints", "at": "eye-1:eyes", "command": "position", "hz": 50},
        "two": {"kind": "joints", "at": "eye-2:eyes", "command": "position", "hz": 50},
    },
}


def test_one_controller_bound_with_no_robot_drives_two_robots(
    host: rlmesh.Host,
) -> None:
    joined = [connect(name, EYE, session=host) for name in ("eye-1", "eye-2")]
    eyes = [robot for robot, _ in joined]
    try:
        eyes[0].arm()
        with rlmesh.Controller(EYES, session=host, name="tracker") as controller:
            binding = controller.bind().binding
            assert "binding tracker on scene" in str(binding)
            gaze = np.full((1, 2), 0.25, dtype=np.float32)
            thread, result = in_thread(
                lambda: controller.run(
                    lambda obs: {"one": gaze, "two": gaze}, duration=30.0
                )
            )
            driven = [False, False]

            def both() -> bool:
                for i, (_, added) in enumerate(joined):
                    gaze_part = added["eyes"]
                    gaze_part.publish(pos=np.zeros(2, dtype=np.float32))
                    target = gaze_part.due()
                    tick = gaze_part.tick
                    if (
                        tick is not None
                        and tick.mode == "driving"
                        and target is not None
                    ):
                        driven[i] |= abs(float(np.asarray(target)[0]) - 0.25) < 1e-6
                return all(driven)

            wait_until(
                "both eyes driven by one controller", lambda: raised(result) or both()
            )
            controller.stop()
            thread.join(WAIT)
            assert not raised(result)
    finally:
        for eye in eyes:
            eye.close()


def test_after_a_rebind_the_binding_is_the_one_in_force_and_inputs_pair_by_entry(
    host: rlmesh.Host,
) -> None:
    reader = {
        "hz": 25,
        "inputs": {"gaze": {"kind": "joints", "at": "eye-1:eyes", "fields": ["pos"]}},
    }

    def streams(table: rlmesh.BindingTable) -> dict[str, int]:
        return {row["entry"]: row["channel"] for row in table.json["inputs"]}

    other, _ = connect("eye-2", EYE, session=host)
    eye, _ = connect("eye-1", EYE, session=host)
    try:
        with rlmesh.Controller(reader, session=host, name="reader") as controller:
            before = streams(controller.bind().binding)
            eye.close()
            eye, added = connect("eye-1", EYE, session=host)
            events: list[dict[str, Any]] = []

            def rebound() -> bool:
                events.extend(controller.events())
                return any(e["kind"] == "rebound" for e in events)

            wait_until("the controller bound again", rebound, lambda: events)
            after = streams(controller.binding)
            assert after.keys() == before.keys()
            assert after["gaze"] != before["gaze"], "the binding in force"

            def observed() -> rlmesh.Observation | None:
                added["eyes"].publish(pos=np.zeros(2, dtype=np.float32))
                try:
                    return controller.observe()
                except rlmesh.StartSkipped:
                    return None

            seen: list[rlmesh.Observation] = []
            wait_until(
                "an observation after the rebind",
                lambda: (obs := observed()) is not None and not seen.append(obs),
            )
            meta = seen[0].meta
            assert set(meta.ages_ns) == set(meta.seqs) == {"gaze"}
            first, last = meta.seqs["gaze"] or (0, 0)
            assert 0 < first <= last
            assert [s for s, _, _ in meta.based_on] == [after["gaze"]]
    finally:
        eye.close()
        other.close()


def test_acquire_names_each_part_by_its_robot(host: rlmesh.Host) -> None:
    one, _ = connect("eye-1", EYE, session=host)
    two, _ = connect("eye-2", EYE, session=host)
    try:
        one.arm()
        with rlmesh.Controller(EYES, session=host, name="tracker") as controller:
            controller.bind()
            tokens = controller.acquire()
            assert sorted(tokens) == ["eye-1:eyes", "eye-2:eyes"]
            assert all(token > 0 for token in tokens.values())
    finally:
        one.close()
        two.close()


def test_a_robot_held_in_an_armed_session_needs_a_rearm_by_name(
    host: rlmesh.Host,
) -> None:
    first, _ = connect("eye-1", EYE, session=host)
    late = None
    try:
        with pytest.raises(rlmesh.SessionRefused, match="arm it first"):
            first.rearm("eye-1")
        first.arm()
        first.arm()
        with pytest.raises(rlmesh.SessionRefused, match="ghost") as unknown:
            first.rearm("ghost")
        assert unknown.value.status == "INVALID_REQUEST"
        first.rearm("eye-1")
        late, _ = connect("eye-2", EYE, session=host)
        actions = {"two": EYES["actions"]["two"]}
        with rlmesh.Controller(
            {**EYES, "actions": actions}, session=host, name="tracker"
        ) as controller:
            controller.bind()
            wait_until("the controller sees eye-2 held", lambda: bool(controller.held))
            [entry] = controller.held
            check(controller.held, list[results.Held], "Controller.held")
            check(first.held, list[results.Held], "Robot.held")
            assert (entry["robot"], entry["reason"]) == ("eye-2", "unspecified")
            assert entry["detail"] == "declared commandable parts while armed"
            assert entry["at_ns"] > 0
            with pytest.raises(
                rlmesh.SessionRefused, match=r'robot\.rearm\("eye-2"\)'
            ) as held:
                controller.acquire()
            assert held.value.status == "NOT_READY"
            assert str(held.value) == entry["message"]
            first.arm()
            with pytest.raises(rlmesh.SessionRefused, match="eye-2"):
                controller.acquire()
            first.rearm("eye-2")
            wait_until("every lease", lambda: bool(controller.acquire()))
            wait_until("the hold is gone", lambda: not first.held)
    finally:
        first.close()
        if late is not None:
            late.close()


_STALLED_ROBOT = """
import threading

import numpy as np
from rlmesh import realtime
from rlmesh.realtime import Command, Safe, parts

ARM = parts.Joints(
    names=["a", "b"], hz=200, command=Command.POSITION, safe=Safe.STOP,
    hold_max_ms=100, max_action_age_ms=1000,
)
CONTROLLER = {
    "hz": 20,
    "inputs": {"q": {"kind": "joints", "at": "arm", "fields": ["pos"], "names": ["a", "b"]}},
    "actions": {
        "arm": {"kind": "joints", "at": "arm", "command": "position",
                "names": ["a", "b"], "hz": 100, "chunk": 10},
    },
}

with realtime.Host() as host:
    robot = realtime.Robot("arm", session=host)
    arm = robot.add("arm", ARM)
    robot.connect()
    robot.arm()
    stop = threading.Event()
    driven = threading.Event()

    def loop():
        q = np.zeros(2)
        rate = realtime.Rate(200)
        while not stop.is_set():
            arm.publish(pos=q)
            if isinstance(arm.due(), np.ndarray):
                driven.set()
            rate.sleep()

    thread = threading.Thread(target=loop)
    thread.start()

    def predict(obs):
        if driven.is_set() and not predict.said:
            predict.said = True
            print("DRIVING", flush=True)
        return {"arm": np.repeat(obs["q"][None], 10, axis=0)}

    predict.said = False
    with realtime.Controller(CONTROLLER, session=host, name="hold") as controller:
        controller.bind("arm")
        controller.run(predict, duration=3.0)
    stop.set()
    thread.join()
    modes = arm.edge_stats()["modes"]
    robot.close()
print("SAFE", modes["safe"][1], "DRIVING", modes["driving"][1], flush=True)
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs SIGSTOP (POSIX)")
def test_a_driven_robot_is_driven_again_after_its_process_stalls() -> None:
    import signal

    child = subprocess.Popen(
        [sys.executable, "-c", _STALLED_ROBOT],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None
        if "DRIVING" not in child.stdout.readline():
            _out, err = child.communicate(timeout=30)
            if "Operation not permitted" in err:
                pytest.skip("local tcp bind is not permitted in this environment")
            raise AssertionError(f"the robot was never driven: {err}")
        os.kill(child.pid, signal.SIGSTOP)
        time.sleep(0.5)
        os.kill(child.pid, signal.SIGCONT)
        out, err = child.communicate(timeout=60)
        assert child.returncode == 0, err
        report = out.split()
        assert report[:2] == ["SAFE", "0"], f"{out!r}: {err}"
        assert int(report[3]) >= 2, out
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
