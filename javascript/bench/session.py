"""The Python binding's costs on loopback, the twin of bench/session.mjs (same scenario, same output).

The robot's loops run on threads, as test_v2_session.py's FakeUR10e does; the
controller runs on the main thread.
"""

from __future__ import annotations

import json
import os
import resource
import threading
import time
from pathlib import Path

import numpy as np
from rlmesh.numpy import realtime

SECONDS = float(os.environ.get("BENCH_SECONDS", "10"))
SPEC = Path(__file__).resolve().parents[2] / "crates" / "rlmesh-protocol" / "tests" / "fixtures"
UR10E = json.loads((SPEC / "robots" / "ur10e.json").read_text())
JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]
HOLD = {
    "hz": 50,
    "inputs": {
        "q": {"kind": "joints", "at": "arm", "fields": ["pos"], "names": JOINTS},
        "ft": {"kind": "wrench", "at": "wrist/ft", "frame": "tool0"},
        "wrist": {"kind": "camera", "at": "wrist/cam", "size": (96, 96)},
        "prompt": {"kind": "text", "at": "/task"},
    },
    "actions": {
        "arm": {
            "kind": "joints",
            "at": "arm",
            "command": "position",
            "names": JOINTS,
            "hz": 100,
            "chunk": 10,
        }
    },
    "allow": ["resize", "crop"],
}
HOME = np.array([0.0, -1.57, 1.57, -1.57, -1.57, 0.0], dtype=np.float32)


def quantiles(xs: list[float]) -> dict[str, float]:
    s = sorted(xs)

    def at(q: float) -> float:
        return round(s[min(len(s) - 1, int(q * len(s)))], 1)

    return {"p50": at(0.5), "p99": at(0.99), "max": at(1.0)}


def main() -> None:
    cpu0 = resource.getrusage(resource.RUSAGE_SELF)
    with realtime.Host() as host, realtime.Robot("ur10e", session=host) as robot:
        parts = {path: robot.add(path, part) for path, part in UR10E.items()}
        robot.connect()
        robot.arm()
        stop = threading.Event()
        work: list[float] = []
        late: list[float] = []
        missed: list[int] = []

        def control() -> None:
            rate = realtime.Rate(1000)
            q = HOME
            zeros = np.zeros(6, dtype=np.float32)
            force = np.array([0, 0, 9.8], dtype=np.float32)
            torque = np.zeros(3, dtype=np.float32)
            gripper = np.ones(1, dtype=np.float32)
            arm = parts["arm"]
            while not stop.is_set():
                t0 = time.perf_counter_ns()
                arm.publish(pos=q, vel=zeros, effort=zeros)
                parts["wrist/ft"].publish(force=force, torque=torque)
                parts["gripper"].publish(gripper)
                target = arm.due()
                if isinstance(target, np.ndarray):
                    q = target
                parts["gripper"].due()
                work.append((time.perf_counter_ns() - t0) / 1e3)
                late.append(rate.sleep() / 1e3)
            missed.append(rate.missed)

        def cameras() -> None:
            wrist = np.zeros((480, 640, 3), dtype=np.uint8)
            scene = np.zeros((720, 1280, 3), dtype=np.uint8)
            rate = realtime.Rate(30)
            while not stop.is_set():
                parts["wrist/cam"].publish(wrist)
                parts["scene/cam"].publish(scene)
                parts["task"].publish("hold the arm")
                rate.sleep()

        threads = [threading.Thread(target=f, daemon=True) for f in (control, cameras)]
        for t in threads:
            t.start()
        with realtime.Controller(HOLD, session=host, name="bench") as controller:
            controller.bind("ur10e")
            hold = np.zeros((10, 6), dtype=np.float32)

            def predict(obs: realtime.Observation) -> dict[str, np.ndarray]:
                hold[:] = obs["q"]
                return {"arm": hold}

            stats = controller.run(predict, duration=SECONDS)
            stop.set()
            for t in threads:
                t.join()

            controller.release()
            n = 100_000
            zeros = np.zeros(6, dtype=np.float32)
            t0 = time.perf_counter_ns()
            for _ in range(n):
                parts["arm"].publish(pos=HOME, vel=zeros, effort=zeros)
            publish_us = (time.perf_counter_ns() - t0) / 1e3 / n

    cpu = resource.getrusage(resource.RUSAGE_SELF)
    print(
        json.dumps(
            {
                "binding": "python",
                "seconds": SECONDS,
                "loop_ticks": len(work),
                "loop_work_us": quantiles(work),
                "loop_late_us": {**quantiles(late), "missed": missed[0]},
                "predict_ms": {
                    "completions": stats["completions"],
                    "p50": stats["latency_p50_ms"],
                    "p99": stats["latency_p99_ms"],
                    "max": stats["latency_max_ms"],
                },
                "skipped": stats["skipped"],
                "publish_us": round(publish_us, 2),
                "cpu_s": round(
                    cpu.ru_utime + cpu.ru_stime - cpu0.ru_utime - cpu0.ru_stime, 2
                ),
            }
        )
    )


if __name__ == "__main__":
    main()
