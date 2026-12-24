# Run a model on a robot

`shadow_first.py` runs a model on a two-joint arm that has no physics. The first run is in shadow: the model reads the robot and answers, and nothing is sent.

```bash
uv run python examples/python/robots/shadow_first.py
uv run python examples/python/robots/shadow_first.py --drive
```

`model.run(robot.address, clock=rlmesh.Clock.wall())` drives a robot that keeps its own time. It is Experimental.

The robot's own loop, `robot.control()`, runs in the main thread, and `model.run` in another. Python gives Ctrl-C and every other signal to the main thread only, so a loop anywhere else cannot stop its motors at the first one. On a real robot the two are separate programs, and each has its own main thread.

Before you run a model on a real robot, read [Drive a robot](../../../docs/guides/drive-a-robot.md). It says what to write into the spec, what the run prints, what stops a robot, what RLMesh cannot do for you, and which steps to take the first time.
