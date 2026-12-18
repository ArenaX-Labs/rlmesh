"""A Python robot and a Python controller in one real-time session (protocol v2).

The robot is a UR10e arm without physics (commanded joints become measured
ones). It publishes its joints at 500 Hz and asks its edge, on every control
tick, which command is due. The controller binds to it by kind and path, then
replans a small sine around the measured pose at 20 Hz: chunks of ten
10 ms actions that the edge plays between replans.

    uv run python examples/python/realtime/loopback.py --seconds 3
"""

from __future__ import annotations

import argparse
import threading
from typing import Any

import numpy as np
from rlmesh.numpy import realtime
from rlmesh.numpy.realtime import Command, Safe, actions, inputs, parts

UR_JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]


def robot_loop(
    arm: realtime.Part,
    ft: realtime.Part,
    stop: threading.Event,
    applied: list[float],
) -> None:
    q = np.array([0.0, -1.57, 1.57, -1.57, -1.57, 0.0])
    rate = realtime.Rate(500)
    while not stop.is_set():
        arm.publish(pos=q, vel=np.zeros(6))
        ft.publish(force=[0.0, 0.0, 9.8], torque=[0.0, 0.0, 0.0])
        target = arm.due()
        if isinstance(target, np.ndarray):
            q = target.astype(np.float64)
            applied.append(float(q[0]))
        rate.sleep()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=3.0)
    args = parser.parse_args()

    with realtime.Host() as host:
        robot = realtime.Robot("ur10e", session=host)
        arm = robot.add(
            "arm",
            parts.Joints(
                names=UR_JOINTS,
                hz=500,
                command=Command.POSITION,
                safe=Safe.STOP,
                fields=["pos", "vel"],
                hold_max_ms=100,
                max_action_age_ms=1000,
            ),
        )
        ft = robot.add("wrist/ft", parts.Wrench(hz=500, frame="tool0"))
        task = robot.add("task", parts.Text())
        robot.connect()
        robot.arm()
        task.publish("wave the first joint")
        stop, applied = threading.Event(), list[float]()
        loop = threading.Thread(target=robot_loop, args=(arm, ft, stop, applied))
        loop.start()

        def predict(obs: realtime.Observation) -> dict[str, Any]:
            t = obs.meta.time_ns / 1e9 + np.arange(10) * 0.01
            arm = np.repeat(obs["q"][None], 10, axis=0)
            arm[:, 0] = 0.2 * np.sin(2 * np.pi * 0.5 * t)
            return {"arm": arm}

        with realtime.Controller(
            hz=20,
            inputs={
                "q": inputs.joints("arm", fields=["pos"], names=UR_JOINTS),
                "prompt": inputs.text(),
            },
            actions={
                "arm": actions.joints(
                    "arm", command=Command.POSITION, names=UR_JOINTS, hz=100, chunk=10
                )
            },
            session=host,
            name="sine",
        ) as controller:
            print(controller.bind("ur10e").binding)
            stats = controller.run(predict, duration=args.seconds)
        stop.set()
        loop.join()
        edge = arm.edge_stats()
        robot.close()

    assert stats["clock"] == "wall"
    print(
        f"controller: {stats['completions']} replans, {stats['chunks_sent']} chunks, skipped {stats['skipped']}"
    )
    print(f"robot: {len(applied)} commands applied, edge modes {edge['modes']}")
    print(f"first joint swept {min(applied):+.3f} .. {max(applied):+.3f} rad")


if __name__ == "__main__":
    main()
