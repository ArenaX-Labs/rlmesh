"""Serves your Gymnasium env in a container, at ``RLMESH_ADDRESS`` as ``RLMESH_NAME``.

The ENTRYPOINT ``python -m rlmesh.serve --env my_pkg:MyEnv`` does the same without ``main``.
"""

from __future__ import annotations

import os

import gymnasium as gym
from rlmesh import EnvFactory


class MyEnv(EnvFactory):
    def prepare(self) -> None:
        # Optional: runs once before make(), to download assets or start a sim.
        pass

    def make(self, **kwargs: object) -> gym.Env:
        # Your env goes here.
        return gym.make("CartPole-v1")


def main() -> None:
    address = os.environ.get("RLMESH_ADDRESS", "0.0.0.0:7447")
    name = os.environ.get("RLMESH_NAME", "env")
    MyEnv().serve(f"{address}/{name}")


if __name__ == "__main__":
    main()
