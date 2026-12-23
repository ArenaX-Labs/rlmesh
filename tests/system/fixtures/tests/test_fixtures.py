from __future__ import annotations

from rlmesh_system_fixtures.trace import canonical_info


def test_canonical_info_drops_volatile_keys_and_zero_runtime_counts() -> None:
    info = {"action": 0, "episode_ids": ["e1"], "completed_episodes": 0}
    assert canonical_info(info) == {"action": 0}
    assert canonical_info({**info, "completed_episodes": 1}) == {
        "action": 0,
        "completed_episodes": 1,
    }
