import os
import subprocess
import sys
import textwrap
from pathlib import Path

SCRIPT = textwrap.dedent(
    """
    import json
    import os
    import sys
    import threading
    import time

    import numpy as np
    import rlmesh
    from rlmesh import adapters as adapt
    from rlmesh import spaces
    from rlmesh.numpy import Model

    # Any audit hook: `filelock`, which `transformers` imports, installs one.
    sys.addaudithook(lambda *args: None)

    out = adapt.Action(adapt.Actuator(adapt.ACTION_JOINT_POS, dim=2))
    tags = adapt.EnvTags(
        observation={"joint_pos": adapt.StateTag(adapt.JOINT_POS)}, action=out
    )


    class Env:
        observation_space = spaces.Dict(
            {"joint_pos": spaces.Box(-10.0, 10.0, (2,), np.float32)}
        )
        action_space = spaces.Box(-1000.0, 1000.0, (2,), np.float32)

        def reset(self, *, seed=None, options=None):
            self.steps = 0
            return {"joint_pos": np.zeros(2, np.float32)}, {}

        def step(self, action):
            self.steps += 1
            return {"joint_pos": np.zeros(2, np.float32)}, 1.0, self.steps >= 6, False, {}

        def close(self):
            pass


    class ShortChunk(Model):
        spec = adapt.ModelSpec(adapt.State(adapt.JOINT_POS, dim=2), out)

        def predict_chunk(self, observation, horizon):
            return np.zeros((2, 2), np.float32)


    served = ShortChunk()
    threading.Thread(
        target=served.serve, args=(":0",), kwargs={"name": "policy"}, daemon=True
    ).start()
    ready = os.environ["RLMESH_READY_FILE"]
    deadline = time.monotonic() + 60
    while not os.path.exists(ready) and time.monotonic() < deadline:
        time.sleep(0.05)
    with open(ready, encoding="utf-8") as file:
        port = json.load(file)["port"]
    result = Model(f"127.0.0.1:{port}/policy").run(
        adapt.tag(Env(), tags), episodes=1, clock=rlmesh.Clock.stepped(replan_every=3)
    )
    print("OK", result.total_steps, flush=True)
    """
)


def test_short_chunk_warning_from_a_served_model_survives_an_audit_hook(
    tmp_path: Path,
):
    done = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", SCRIPT],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env={**os.environ, "RLMESH_READY_FILE": str(tmp_path / "ready.json")},
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert "OK 6" in done.stdout
