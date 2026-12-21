"""Turns a Node robot's wheel until it is killed."""

import sys

import numpy as np
from rlmesh.numpy import realtime

WHEEL = {
    "kind": "joints",
    "at": "wheel",
    "command": "velocity",
    "names": ["axle"],
    "hz": 100,
    "chunk": 20,
}

with realtime.Controller(
    {"hz": 20, "actions": {"wheel": WHEEL}}, session=sys.argv[1]
) as driver:
    driver.bind("cart")
    driver.run(lambda _: {"wheel": np.full((20, 1), 3.0, np.float32)}, duration=60)
