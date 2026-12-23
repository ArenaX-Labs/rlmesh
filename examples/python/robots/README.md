# Run a model on a robot

`shadow_first.py` runs a model on a two-joint arm that has no physics. The first run is in shadow: the model reads the robot and answers, and nothing is sent.

```bash
uv run python examples/python/robots/shadow_first.py
uv run python examples/python/robots/shadow_first.py --drive
```

`model.run(robot.address, clock=rlmesh.Clock.wall())` drives a robot that keeps its own time. It is Experimental.

The robot's own loop, `robot.control()`, runs in the main thread, and `model.run` in another. Python gives Ctrl-C and every other signal to the main thread only, so a loop anywhere else cannot stop its motors at the first one. On a real robot the two are separate programs, and each has its own main thread.

## What the numbers mean

A spec's `unit` is on the robot's side of its own `scale` and `offset`. A policy that was trained with `target = 0.25 * action + stand`, in radians, is written as it was trained:

```python
Actuator(ACTION_JOINT_POS, labels=JOINTS, scale=0.25, offset=STAND, unit=1.0)
State(JOINT_VEL, labels=JOINTS, scale=0.05, unit=1.0)
```

Before it takes the robot, the run says what the model's own numbers come to: `1.0 from the model is 0.25 rad (14.3 degrees)`. Read that line and check it.

Nothing can see that a model answers in degrees when its spec says `unit=1.0`. In the first shadow run, look at the numbers beside the measured pose. A joint at 0.5 rad whose model says 28.6 is a model in degrees.

## Two arms

Two arms under one model are one `Robot`, so one program runs both.

```python
left = robot.add("left_arm", parts.Joints(...))
right = robot.add("right_arm", parts.Joints(...))
```

The model's spec tells them apart by `part=LEFT_ARM` and `part=RIGHT_ARM`, from `rlmesh.adapters`. One model cannot drive two robot programs.

## What RLMesh does not do for you

- Use it only where you can stop the robot by other means. It must never be the only thing between a robot and a person.
- It checks what you state, not whether it is true. A line you paste from a refusal without reading it passes.
- It limits each command, not speed or force. Set those in the robot's own controller.
- A base that keeps its last velocity needs a watchdog in its motor controller, one that stops the wheels when commands stop. RLMesh sends a stop however your program ends, but not when the computer loses power or hangs.
- While a run is up, the robot moves again at once when you arm it or when an operator's run ends.
- On Linux, a robot whose computer slept stays stopped until you call `robot.rearm(name)`. Elsewhere it may go on by itself, so keep the computer awake.
- It has not been tried on motors, over a real network, or on a computer that was really suspended.

## The first time on hardware

1. Test the hardware e-stop with a run up. Stay outside the robot's reach with one hand on the stop, and keep everyone else away.
2. Set the lowest speed and force and a small workspace in the robot's own controller. Give every commanded part `limits`.
3. Write the model's spec from how the model was trained, not from the refusal.
4. State the model's rate once, in the spec's `Timing(tick_hz=...)`. Read it back from `result.clock`. A model that starts a chunk less often than the robot's parts can wait is refused, with the numbers to change.
5. If the model commands deltas, check that each action is one step and not an offset from the start of its chunk.
6. Run with `mode="shadow"` for a minute. Print each action beside the measured pose, and check its unit, sign, order and size by eye.
7. Read every caution in `result.advisories` and do what it says. The first ones say what 1.0 from the model comes to.
8. Arm the robot. Command the pose it already has, then one small move for each joint or axis, and measure it with a ruler or a protractor.
9. Open and close the gripper on nothing, then on foam.
10. Run the model for 5 seconds at low speed, then for longer. Compare how far the robot went with how far the model said.
11. Stop it in every way at low speed: Ctrl-C, the network cable, killing the model, killing an operator's program. Time each stop.
12. Raise the speed one step at a time.
