"""Turns a Node robot's wheel until it is killed."""

import sys

import numpy as np
import rlmesh
import rlmesh.numpy


class Spin(rlmesh.numpy.Model):
    spec = rlmesh.NO_ADAPTER
    native_chunk = 20

    def predict_chunk(self, observation, horizon):
        return np.full((20, 1), 3.0, np.float32)


Spin().run(
    f"{sys.argv[1]}/cart",
    clock=rlmesh.Clock.wall(tick_hz=100, replan_every=5),
    duration=60,
)
