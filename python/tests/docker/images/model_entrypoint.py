"""Serves your policy in a container, at ``RLMESH_ADDRESS`` as ``RLMESH_NAME``.

The ENTRYPOINT ``python -m rlmesh.serve my_pkg:MyPolicy`` does the same without ``main``.
"""

from __future__ import annotations

import os

from rlmesh.numpy import Model
from rlmesh.serve import serve_model


class MyPolicy(Model):
    def load(self) -> None:
        # Load your weights into self, with the heavy imports in here, not at the top.
        self.bias = 0

    def predict(self, observation: object) -> int:
        return self.bias


def main() -> None:
    address = os.environ.get("RLMESH_ADDRESS", "0.0.0.0:7447")
    name = os.environ.get("RLMESH_NAME", "model")
    serve_model(MyPolicy, address, name=name)


if __name__ == "__main__":
    main()
