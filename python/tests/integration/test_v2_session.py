from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import subprocess
import sys
import threading
import time
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import numpy as np
import PIL.Image
import pytest
import rlmesh
import rlmesh.numpy
from live_support import WAIT, wait_until
from rlmesh import _rlmesh, parts, types
from rlmesh.adapters import (
    ACTION_DELTA_POS,
    ACTION_DELTA_ROT,
    ACTION_JOINT_POS,
    ACTION_JOINT_VEL,
    Actuator,
)
from rlmesh.recorder import SessionRecorder, lerobot, read_recording
from robots import connect, driving
from typed_results import check

ROBOTS = (
    Path(__file__).resolve().parents[3] / "crates/rlmesh-protocol/tests/fixtures/robots"
)

UR_JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]
HOME = np.array([0.0, -1.57, 1.57, -1.57, -1.57, 0.0], dtype=np.float32)
JOINTS = Actuator(ACTION_JOINT_POS, dim=6, labels=UR_JOINTS, unit=1)
GAZE = Actuator(ACTION_JOINT_POS, dim=2, labels=["pan", "tilt"], unit=1)
SPIN = Actuator(ACTION_JOINT_VEL, dim=1, labels=["axle"], unit=1)


def ur10e() -> dict[str, Any]:
    data: dict[str, Any] = json.loads((ROBOTS / "ur10e.json").read_text())
    return data


class FakeUR10e:
    def __init__(self, host: rlmesh.Host, name: str = "ur10e") -> None:
        self.robot, self.parts = connect(name, ur10e(), session=host)
        self.q = HOME.copy()
        self.gripper = 1.0
        self.log: list[parts.Tick[Any]] = []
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

    def driven(self, predicate: Callable[[parts.Tick[Any]], bool], n: int = 5) -> bool:
        recent = self.log[-n:]
        return len(recent) == n and all(
            d.mode == "driving" and predicate(d) for d in recent
        )


@pytest.fixture
def host() -> Iterator[rlmesh.Host]:
    with rlmesh.Host(lease_grace_ms=1000) as host:
        yield host


def test_the_sessions_key_is_in_the_address_never_in_a_repr(host: rlmesh.Host) -> None:
    key = host.address.partition("#")[2]
    assert len(key) > 52
    with FakeUR10e(host) as ur:
        assert key in ur.robot.address
        for shown in (repr(host), str(host), repr(ur.robot)):
            assert key not in shown, shown


def test_a_group_member_reads_only_its_own_command(host: rlmesh.Host) -> None:
    delta = (
        Actuator(
            ACTION_DELTA_POS, dim=3, unit=1, frame="robot_base", reference="current"
        ),
        Actuator(
            ACTION_DELTA_ROT,
            dim=3,
            encoding="axis_angle",
            unit=1,
            frame="robot_base",
            reference="current",
        ),
    )
    with FakeUR10e(host) as ur, driving(ur.robot.address, [0.0] * 6, *delta):
        wait_until(
            "the tool pose driven through the arm's group",
            lambda: ur.driven(
                lambda d: (
                    d.path == "arm/tcp" and set(cast("Any", d.value)) == {"pos", "rot"}
                )
            ),
            lambda: ur.log[-1:],
        )
        for_tcp = [
            target
            for tick, target in zip(ur.log, ur.targets, strict=False)
            if tick.path == "arm/tcp"
        ]
    assert for_tcp and all(target is None for target in for_tcp)


def test_a_recorder_writes_the_session_to_mcap_and_reads_it_back(
    host: rlmesh.Host, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "session.mcap"
    with SessionRecorder(path, session=host) as recorder:
        with FakeUR10e(host) as ur, driving(ur.robot.address, [0.25] * 6, JOINTS):
            wait_until("the model driving", lambda: ur.driven(lambda d: True, n=50))
    stats = recorder.stats
    assert stats is not None and stats["messages"] > 0
    assert recorder.close() == stats, "closing twice keeps the stats"

    summary = read_recording(path)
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
    assert arm[0]["priority"] == "model"

    frames = list(lerobot._frames(path, fps=30))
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
    assert lerobot.export(path, out, repo_id="me/ur10e", fps=30, task="hold") == 1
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


def test_a_camera_publishes_frames_it_already_encoded(
    host: rlmesh.Host, tmp_path: Path
) -> None:
    def jpeg(width: int, height: int) -> bytes:
        out = io.BytesIO()
        PIL.Image.new("RGB", (width, height), (200, 30, 30)).save(out, "JPEG")
        return out.getvalue()

    path = tmp_path / "jpeg.mcap"
    webcam = rlmesh.Robot("webcam", session=host)
    cam = webcam.add("cam", parts.Camera(hz=20, width=64, height=48, encoding="jpeg"))
    with webcam.connect(), SessionRecorder(path, session=host):
        frame = jpeg(64, 48)
        for _ in range(10):
            cam.publish_jpeg(frame)
            time.sleep(0.06)
        with pytest.raises(ValueError, match="32x24"):
            cam.publish_jpeg(jpeg(32, 24))
        with pytest.raises(ValueError, match="not a JPEG"):
            cam.publish_jpeg(b"not a jpeg")
    raw = rlmesh.Robot("raw", session=host)
    raw_cam = raw.add("cam", parts.Camera(hz=20, width=64, height=48))
    with raw.connect(), pytest.raises(TypeError, match="encoding='jpeg'"):
        raw_cam.publish_jpeg(frame)
    topics = read_recording(path)["topics"]
    assert topics["/webcam/cam"]["messages"] >= 1
    assert topics["/webcam/cam"]["undecodable"] == 0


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


def test_eyes_with_no_state_export_and_an_idle_eye_keeps_its_last_action(
    host: rlmesh.Host, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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

    driven = {"eye-1": 0, "eye-2": 0}

    def loop() -> None:
        rate = rlmesh.Rate(200)
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        tick = 0
        while not stop.is_set():
            for name, added in zip(driven, (a for _, a in joined), strict=True):
                driven[name] += added["eyes"].due() is not None
            if tick % 10 == 0:
                pi["cam"].publish(frame)
            tick += 1
            rate.sleep()

    try:
        eyes[0].arm()
        with SessionRecorder(path, session=host):
            ticker = threading.Thread(target=loop, daemon=True)
            ticker.start()
            one, two = (robot.address for robot in eyes)
            with driving(one, [0.25] * 2, GAZE):
                with driving(two, [0.5] * 2, GAZE):
                    wait_until(
                        "both eyes driven",
                        lambda: min(driven.values()) > 5,
                    )
                time.sleep(1.5)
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
    assert one_last - two_last > 500_000_000
    first = max(min(times) for times in dispatched.values())
    assert len(rows) >= 0.9 * (one_last - first) * 30 / 1e9, len(rows)
    np.testing.assert_allclose(rows[-1]["action"], [0.25, 0.25, 0.5, 0.5])


def test_a_leader_arm_stays_out_of_the_followers_state_unless_asked_for(
    host: rlmesh.Host, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    joints = {"kind": "joints", "count": 2, "fields": ["pos"], "hz": 100}
    follower_map = {
        "arm": {**joints, "command": "position", "safe": "stop", "hold_max_ms": 500}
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
        with SessionRecorder(path, session=host):
            ticker = threading.Thread(target=loop, daemon=True)
            ticker.start()
            action = Actuator(ACTION_JOINT_POS, dim=2, unit=1)
            with driving(follower.address, [0.1, 0.2], action):
                wait_until(
                    "the follower driven",
                    lambda: following["arm"].edge_stats()["accepted"] > 5,
                )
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


@pytest.mark.parametrize(
    ("count", "said"), [(1, "1 episode written to"), (0, "0 episodes written to")]
)
def test_the_lerobot_exporter_says_one_episode_in_the_singular(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    count: int,
    said: str,
) -> None:
    monkeypatch.setattr(lerobot, "export", lambda *_, **__: count)
    lerobot.main(["recording.mcap", "dataset", "--repo-id", "me/arm"])
    assert capsys.readouterr().out.startswith(said)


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
        assert ur.robot.clear_estop() is True
        wait_until("the clear", lambda: ur.robot.mode_reason == "estop_cleared")
        assert ur.robot.mode == "estop", "leaving ESTOP still needs disarm and arm"
        ur.robot.disarm()
        ur.robot.arm()
        assert ur.robot.mode == "armed"


def test_publish_checks_fields_dtypes_and_sizes(host: rlmesh.Host) -> None:
    robot, added = connect("ur10e", ur10e(), session=host)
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
        wait_until("eye-2 held", lambda: bool(first.held))
        [entry] = first.held
        check(first.held, list[types.Held], "Robot.held")
        assert (entry["robot"], entry["reason"]) == ("eye-2", "unspecified")
        assert entry["detail"] == "declared commandable parts while armed"
        assert entry["at_ns"] > 0
        assert 'robot.rearm("eye-2")' in entry["message"]
        first.arm()
        assert first.held, "arming an armed session clears no hold"
        first.rearm("eye-2")
        wait_until("the hold is gone", lambda: not first.held)
    finally:
        first.close()
        if late is not None:
            late.close()


_STALLED_ROBOT = """
import threading
import time

import numpy as np
import rlmesh
import rlmesh.numpy
from rlmesh.adapters import ACTION_JOINT_POS, Action, Actuator, ModelSpec
from rlmesh.parts import Command, Joints, Safe

ARM = Joints(
    names=["a", "b"], hz=200, command=Command.POSITION, safe=Safe.STOP,
    hold_max_ms=1000, max_action_age_ms=1000,
)
SPEC = ModelSpec({}, Action(Actuator(ACTION_JOINT_POS, dim=2, labels=["a", "b"], unit=1)))

with rlmesh.Host(lease_grace_ms=1000) as host:
    robot = rlmesh.numpy.Robot("arm", session=host)
    arm = robot.add("arm", ARM)
    robot.connect()
    robot.arm()
    stop = threading.Event()
    driven = threading.Event()
    after = []

    def loop():
        q = np.zeros(2)
        rate = rlmesh.Rate(200)
        stalled, last = False, time.monotonic()
        while not stop.is_set():
            now = time.monotonic()
            stalled, last = stalled or now - last > 1, now
            arm.publish(pos=q)
            if isinstance(arm.due(), np.ndarray):
                driven.set()
                if stalled:
                    after.append(now)
            rate.sleep()

    thread = threading.Thread(target=loop)
    thread.start()

    class Still(rlmesh.numpy.Model):
        spec = SPEC
        native_chunk = 10
        said = False

        def predict_chunk(self, observation, horizon):
            if driven.is_set() and not self.said:
                self.said = True
                print("DRIVING", flush=True)
            return np.zeros((10, 2), np.float32)

    clock = rlmesh.Clock.wall(tick_hz=100, replan_every=5)
    Still().run(robot.address, clock=clock, duration=6)
    stop.set()
    thread.join()
    modes = arm.edge_stats()["modes"]
    robot.close()
print("SAFE", modes["safe"][1], "AFTER", len(after), flush=True)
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
            raise AssertionError(f"the robot was never driven: {err}")
        os.kill(child.pid, signal.SIGSTOP)
        # Longer than the lease and hold_max_ms, which is how long the robot then listens.
        time.sleep(1.5)
        os.kill(child.pid, signal.SIGCONT)
        out, err = child.communicate(timeout=60)
        assert child.returncode == 0, err
        report = out.split()
        assert report[:2] == ["SAFE", "0"], f"{out!r}: {err}"
        assert int(report[3]) > 0, "it was not driven after the stall"
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


WHEEL = {
    "wheel": {
        "kind": "joints",
        "names": ["axle"],
        "fields": ["pos"],
        "hz": 100,
        "command": "velocity",
        "safe": "brake",
    }
}


def spin(robot: rlmesh.numpy.Robot, wheel: parts.Part[Any]) -> None:
    """Leave the wheel at a tick that gave it a velocity, with nobody ticking it after."""
    robot.arm()
    with driving(robot.address, [3.0], SPIN):
        wait_until("the wheel driven", lambda: wheel.due() is not None)


def braked(wheel: parts.Part[Any]) -> bool:
    return (
        wheel.due() is None
        and wheel.safe
        and wheel.tick is not None
        and (wheel.tick.mode, wheel.tick.safe) == ("safe", "brake")
    )


def test_a_robot_that_rejoined_a_restarted_host_brakes_before_anything_else(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keys = [base64.b32encode(os.urandom(32)).decode() for _ in range(3)]
    identity = ".".join(key.rstrip("=").lower() for key in keys)
    monkeypatch.setenv("RLMESH_HOST_IDENTITY", identity)
    first = rlmesh.Host()
    robot, added = connect("cart", WHEEL, session=first)
    wheel = added["wheel"]
    try:
        spin(robot, wheel)
        assert wheel.edge_stats()["modes"]["driving"][1] > 0
        first.close()
        with rlmesh.Host(first.address.partition("#")[0]):
            wait_until(
                "the robot joined again, its loop blocked",
                lambda: wheel.edge_stats()["modes"]["driving"][1] == 0,
            )
            assert braked(wheel), wheel.tick
            assert wheel.due() is None
            assert not wheel.safe
            robot.close()
    finally:
        robot.close()


def test_a_robot_closed_while_driven_brakes_once_and_is_then_closed(
    host: rlmesh.Host,
) -> None:
    robot, added = connect("cart", WHEEL, session=host)
    wheel = added["wheel"]
    try:
        spin(robot, wheel)
    finally:
        robot.close()
    assert braked(wheel), wheel.tick
    with pytest.raises(rlmesh.SessionException, match="closed"):
        wheel.due()


def test_a_moving_group_member_with_no_handover_callback_is_warned_of_once(
    host: rlmesh.Host,
) -> None:
    joint = {**WHEEL["wheel"], "group": "arm"}
    arm = {"arm": {**joint, "command": "position"}, "arm/speed": joint}
    with pytest.warns(UserWarning, match=r"arm/speed keeps .* on_handover=") as warned:
        connect("one", arm, session=host)[0].close()
    assert len(warned) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        connect("two", arm, session=host, on_handover=lambda *_: None)[0].close()
        connect("three", {"arm": joint}, session=host)[0].close()


def test_clearing_an_e_stop_with_no_host_says_the_host_did_not_answer() -> None:
    host = rlmesh.Host()
    robot, _ = connect("cart", WHEEL, session=host)
    try:
        robot.estop("button")
        wait_until("the stop at the host", lambda: robot.mode == "estop")
        host.close()
        assert robot.clear_estop(timeout=0.2) is False
    finally:
        with contextlib.suppress(rlmesh.SessionException):
            robot.close()


def test_a_part_handle_says_what_it_is_and_its_calls_return_typed_results() -> None:
    with rlmesh.Host() as host:
        robot, added = connect("gimbal", {**EYE, "task": parts.Text()}, session=host)
        eyes, task = added["eyes"], added["task"]
        stop = threading.Event()

        def loop() -> None:
            rate = rlmesh.Rate(200)
            while not stop.is_set():
                eyes.publish(pos=np.zeros(2))
                eyes.due()
                rate.sleep()

        with robot:
            assert (eyes.path, eyes.kind, eyes.commanded) == ("eyes", "joints", True)
            assert repr(eyes) == "Part(gimbal:eyes, joints)"
            with pytest.raises(TypeError, match="task takes no commands: due"):
                task.due()
            assert eyes.due() is None and eyes.tick is None
            robot.arm()
            ticker = threading.Thread(target=loop, daemon=True)
            ticker.start()
            try:
                with driving(robot.address, [0.3, 0.3], GAZE):

                    def reported() -> bool:
                        links = robot.health(wait=True)["links"]
                        return any(link["run"] is not None for link in links.values())

                    wait_until("the model's run in the host's health", reported)
                    check(robot.health(), types.Health, "Robot.health()")
                    wait_until(
                        "the robot's chunks in the host's health",
                        lambda: any(r["chunks_accepted"] > 0 for r in host.health()),
                    )
                    check(host.health(), list[types.HostLink], "Host.health()")
                    check(eyes.edge_stats(), types.EdgeStats, "Part.edge_stats()")
                    now = robot.health()["host_ns"]
                    assert robot.health(wait=True)["host_ns"] > now
                    with pytest.raises(TimeoutError, match="health"):
                        robot.health(wait=True, timeout=0.001)
            finally:
                stop.set()
                ticker.join(WAIT)
