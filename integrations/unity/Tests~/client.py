"""Drive the plain .NET host through the Python API."""

import sys

import rlmesh.numpy


def main() -> None:
    """Assert observations, rewards and episode boundaries over the wire."""
    with rlmesh.numpy.RemoteEnv(
        sys.argv[1], connect_timeout_seconds=10, request_timeout_seconds=10
    ) as env:
        for episode in range(3):
            observation, _ = env.reset(seed=episode)
            assert observation == 0, observation
            for step in range(1, 4):
                observation, reward, terminated, truncated, _ = env.step(1)
                assert observation == step and reward == -step, (observation, reward)
                assert terminated == (step == 3) and not truncated
        assert (env.env_contract.id, env.render_mode) == ("Fake-v0", "rgb_array")
        assert env.metadata["scene"] == "test", env.metadata
        assert env.render().shape == (1, 1, 3)


if __name__ == "__main__":
    main()
