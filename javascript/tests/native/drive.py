"""Drives a Node robot's arm and gripper from Python, then prints what the robot published back."""

import json
import sys

import numpy as np
import rlmesh
import rlmesh.numpy

WANTED = [0.5, 0.25, 0.75]
FOREVER = len(sys.argv) > 2

read: list[float] = []


class Drive(rlmesh.numpy.Model):
    spec = rlmesh.NO_ADAPTER
    native_chunk = 10

    def predict_chunk(self, observation, horizon):
        arm, gripper = observation["arm"]["pos"], observation["gripper"]
        read[:] = [*arm.tolist(), *gripper.tolist()]
        return np.tile(np.float32(WANTED), (10, 1))


class UntilRead(rlmesh.RunHooks):
    def on_step(self, event):
        if read == WANTED and not FOREVER:
            raise rlmesh.StopRun


Drive().run(
    f"{sys.argv[1]}/arm7",
    clock=rlmesh.Clock.wall(tick_hz=50, replan_every=5),
    duration=30,
    hooks=UntilRead(),
)
print(json.dumps(read))
