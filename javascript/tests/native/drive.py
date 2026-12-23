"""Drives a Node robot's arm and gripper from Python, then prints what the robot published back."""

import json
import sys

import numpy as np
from rlmesh.numpy import realtime

SPEC = {
    "hz": 10,
    "inputs": {
        "pos": {"kind": "joints", "at": "arm", "fields": ["pos"]},
        "opening": {"kind": "gripper", "at": "gripper"},
    },
    "actions": {
        "arm": {
            "kind": "joints",
            "at": "arm",
            "command": "position",
            "hz": 50,
            "chunk": 10,
        },
        "gripper": {
            "kind": "gripper",
            "at": "gripper",
            "command": "position",
            "hz": 50,
            "chunk": 10,
        },
    },
}
WANTED = [0.5, 0.25, 0.75]

read: list[float] = []


def predict(obs, controller):
    read[:] = [float(x) for x in [*obs["pos"].ravel(), *obs["opening"].ravel()]]
    if read == WANTED and len(sys.argv) == 2:
        controller.stop()
    return {
        "arm": np.tile(np.float32(WANTED[:2]), (10, 1)),
        "gripper": np.full((10, 1), WANTED[2], np.float32),
    }


with realtime.Controller(SPEC, session=sys.argv[1], name="driver") as driver:
    driver.bind("arm7")
    driver.run(predict, duration=30)
print(json.dumps(read))
