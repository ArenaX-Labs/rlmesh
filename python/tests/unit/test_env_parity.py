from __future__ import annotations

from typing import Any, cast

import pytest
import rlmesh


class _Spaceless:
    def reset(self, *, seed=None, options=None):
        return 0, {}

    def step(self, action):
        return 0, 0.0, False, False, {}

    def close(self):
        pass


def test_an_env_without_spaces_is_a_type_error():
    with pytest.raises(TypeError, match="env must have 'observation_space'"):
        rlmesh.EnvServer(cast("Any", _Spaceless()), ":0/env")
