# Drive a robot

This guide takes you from a trained model to a robot that moves. Read it before you run a model on real hardware.

`Model.run` drives a robot when you give it a wall clock. The robot keeps its own time and does not wait for the model.

```python
import numpy as np
import rlmesh
import rlmesh.numpy
from rlmesh.adapters import (
    ACTION_JOINT_POS,
    JOINT_POS,
    Action,
    Actuator,
    ModelSpec,
    State,
    Timing,
)

JOINTS = ["shoulder", "elbow"]


class Reach(rlmesh.numpy.Model):
    spec = ModelSpec(
        input={"q": State(JOINT_POS, dim=2, labels=JOINTS, unit=1)},
        output=Action(Actuator(ACTION_JOINT_POS, dim=2, labels=JOINTS, unit=1)),
        timing=Timing(tick_hz=10),
    )

    def predict(self, observation):
        return (0.9 * observation["q"]).astype(np.float32)


def shadow(address):
    result = Reach().run(address, clock=rlmesh.Clock.wall(), mode="shadow", duration=10)
    for advisory in result.advisories:
        print(advisory.severity, advisory.message)
```

`address` is what the robot's own program prints as `robot.address`. With `mode="shadow"` the model reads the robot and answers, and nothing is sent.

Driving a robot is Experimental. [`shadow_first.py`](../../examples/python/robots/shadow_first.py) is a complete program with a robot that has no physics.

## What RLMesh cannot do for you

- Use it only where you can stop the robot by other means. It must never be the only thing between a robot and a person.
- It checks what you state. It cannot check whether what you state is true.
- It limits each command. It does not limit speed or force. Set those in the robot's own controller.
- Its e-stop is software, and does not replace one that cuts the motors' power. A robot whose network is down hears neither an e-stop nor a disarm from another computer. It drives on until its lease runs out, up to 250 ms by default, and then does its safe behaviour.
- In the robot's own program, use the commands of `robot.control()` only within their own tick, and write them in the loop. A program that keeps them, copies them or gives them to another thread can leave a motor on after an e-stop.
- It cannot stop a motor when the computer hangs, crashes or loses power. A motor that keeps its last velocity or torque needs a hardware watchdog. That is a timer in the motor controller that stops the motor when commands stop.
- It has not been tried on motors, over a real network, or on a computer that was really suspended.

## Describe what the model was trained on

The run binds the model's `ModelSpec` to the robot's parts by role. It commands only the parts that the spec's outputs name, so two runs can drive two parts of one robot. A model with `spec=NO_ADAPTER` commands every part that takes commands, with the values it answers.

The spec and the robot must say the same about each value. The run refuses a value that only one of them describes. The refusal comes before the run takes the robot, and prints the lines to add to the spec.

| What both must say          | In the spec          | When they differ                                          |
| --------------------------- | -------------------- | --------------------------------------------------------- |
| The unit of a value         | `unit`               | Refused. Converted when the spec allows `"convert_units"` |
| Which way a gripper opens   | `polarity`           | Refused. Reversed when the spec allows `"flip_gripper"`   |
| A gripper's closed and open | `range`              | Converted                                                 |
| The order of joints         | `labels`             | Put in the robot's order. An unknown name is refused      |
| Where a pose is measured    | `frame`, `reference` | Refused. The robot's driver has to convert it             |

The printed lines hold the robot's values, not the model's. A wrong line that you paste passes the check and moves the robot wrongly. Write the spec from how the model was trained.

### Units and scale

A spec's `unit` is on the robot's side of its own `scale` and `offset`. A policy that was trained with `target = 0.25 * action + STAND` in radians is written the way it was trained:

```python
Actuator(ACTION_JOINT_POS, dim=2, labels=JOINTS, scale=0.25, offset=STAND, unit=1.0)
State(JOINT_VEL, dim=2, labels=JOINTS, scale=0.05, unit=1.0)
```

- A value with a `unit` is converted by that unit alone. Its `range` is not mapped onto the robot's limits.
- A spec whose `unit`, `scale`, `range` and `threshold` contradict each other is refused, with the line that says it once.
- A position or a step of more than one turn or 10 m for 1.0 from the model is refused.
- Nothing can see that a model answers in degrees when its spec says `unit=1.0`. Look for it in shadow. A joint at 0.5 rad whose model says 28.6 is a model in degrees.

### The model's rate

State how many actions a second the model gives. Put it in the spec's `Timing(tick_hz=10)` or on the clock with `Clock.wall(tick_hz=10)`.

A run with neither is refused. A run where the two differ is refused too, unless the spec allows `"change_rate"`. At twice the rate the robot goes through its actions twice as fast.

A run that starts its chunks too far apart is refused, because the robot would stop between them. The message says which `replan_every` works.

### Two arms

Two arms under one model are one robot, so one program runs both.

```python
left = robot.add("left_arm", parts.Joints(...))
right = robot.add("right_arm", parts.Joints(...))
```

The spec tells them apart with `part=LEFT_ARM` and `part=RIGHT_ARM` from `rlmesh.adapters`. One model cannot drive two robot programs at once.

## Read what the run says first

Before it takes the robot, the run writes to the log what it cannot check. The same lines are in `result.advisories`. Read every one with the severity `caution`.

```text
arm:arm (joints, position): 1.0 from the model is 0.35 rad (20.1 degrees), and 0 from it is 0.1 rad (5.7 degrees).
arm:gripper (gripper, position): the gripper opens above 0 from the model, and closes otherwise.
```

These two lines say what the model's own numbers come to. Nothing else catches a scale that is wrong and looks right. A spec without a scale or an offset gets no such line, because its numbers are the robot's.

| The run also says                                     | What you do                                                                           |
| ----------------------------------------------------- | ------------------------------------------------------------------------------------- |
| Which part each role was read from or commands        | Check that they are the parts you mean                                                |
| A first target goes out at once, however far away     | Start the robot near where the model starts                                           |
| Nothing checks where a joint's zero is                | Move each joint to a known pose and compare it with the training robot                |
| Nothing checks which way a joint turns                | Command one small move for each joint                                                 |
| Nothing checks which point of the arm a pose moves    | Measure from the training robot's point to this one                                   |
| Each action of a delta chunk is one step              | Check that the model's actions are steps, and not offsets from the start of the chunk |
| A part declares no limits                             | Give the part `limits`. The robot then holds every command to them                    |
| The order in which a base, a wrench or a pose is read | Compare it with the order the model was trained on                                    |

## Run in shadow, then drive

A run with `mode="shadow"` predicts and checks its actions. It never takes the robot and never sends a command, whether the robot is armed or not.

A run drives when you leave `mode` out and the robot is armed. The robot's own program arms it with `robot.arm()`.

`duration` takes seconds or a text such as `"90s"`. Without it the run goes on until a hook raises `rlmesh.StopRun` or you interrupt it.

## What stops a robot, and what moves it again

The robot moves again by itself in the rows marked with **moves again**. Keep clear of it while a run is up.

| What happens                                          | The robot                                               | The run                                                                  |
| ----------------------------------------------------- | ------------------------------------------------------- | ------------------------------------------------------------------------ |
| `duration` ends, or a hook raises `StopRun`           | Each part does its safe behaviour                       | Returns its result                                                       |
| Ctrl-C in the run's program                           | Given back at once, even while `predict` hangs          | Every run in the program ends and raises `rlmesh.Interrupted`            |
| SIGTERM or SIGHUP in the run's program                | Given back at once, even while `predict` hangs          | Every run ends, and then the program does                                |
| `predict` or a hook raises                            | Each part does its safe behaviour                       | Raises the same exception                                                |
| The robot is not armed, or somebody disarms it        | Each part does its safe behaviour                       | Waits and warns. After `robot.arm()` it **moves again**                  |
| Somebody uses the e-stop                              | Each part does its safe behaviour                       | Waits and warns. After the clear, a disarm and an arm it **moves again** |
| The robot stops on its own, or its computer slept     | Held                                                    | Waits and warns. After `robot.rearm(name)` it **moves again**            |
| The robot's program closes the robot                  | Stopped by its own program                              | Waits. Once the robot joins again and is re-armed, it **moves again**    |
| The robot's heartbeats stop, or the host goes away    | Each part does its safe behaviour once its commands end | Raises `ConnectionError`                                                 |
| The run's own program or network stands still for 1 s | Each part does its safe behaviour once its commands end | Raises `ConnectionError`                                                 |
| The robot takes none of the run's actions             | Stands still                                            | Raises `RuntimeError` with the reason                                    |
| An action holds NaN, an infinity or no real rotation  | Gets nothing from that chunk, on any part               | Goes on. The chunk is counted in `result.wall.dropped`                   |

A part's safe behaviour is what the robot declares as `safe`. A part that is sent positions first keeps its last target, for up to its `hold_max_ms`.

**Press Ctrl-C once, and wait.** A second signal ends the program at once, also while it is stopping the motors, and can leave one on.

While a run waits, it says what for:

```text
the session is DISARMED: this controller commands nothing until it is armed (robot.arm())
```

A robot that declares its parts, restarts or faults while its session is armed is held. Only `robot.rearm(name)` lets it be driven again.

### A computer that slept

On Linux, a robot whose computer slept makes its parts safe as soon as it wakes. It takes no command until somebody calls `robot.rearm(name)`. Look at what stands in front of the robot before you call it.

RLMesh cannot see this on other systems. The robot may go on by itself there, so keep the computer awake.

A program that only stopped for a moment goes on by itself.

### End the robot's program with a signal handler of your own

A signal handler of your own replaces what `robot.control()` does with that signal. The loop then drives on until your program ends it. Python waits for the loop's thread, so a handler that only calls `sys.exit` does not stop the robot.

Let one flag end the loop and the main thread:

```python
import signal
import threading

stop = threading.Event()
signal.signal(signal.SIGTERM, lambda *_: stop.set())


def drive(robot, bus):
    with robot.control({"arm": bus.hold}) as ticks:
        for commands in ticks:
            if stop.is_set():
                break
            if "arm" in commands:
                bus.write_arm(commands["arm"])


def main(robot, bus):
    loop = threading.Thread(target=drive, args=(robot, bus))
    loop.start()
    while loop.is_alive() and not stop.wait(0.1):
        pass
    loop.join()
```

The arm is made safe when the loop leaves its block. To drive it home before the program ends, do that after `loop.join()`, in a `finally`. RLMesh ends a loop that an `atexit` hook starts at once.

End the loop before `os._exit` or `os.execv` too. Both replace or end the program without stopping a motor.

### End your runs after a Ctrl-C that you catch

A program that catches a Ctrl-C and goes on has to end its runs on a robot itself. The runs can miss that Ctrl-C if one is just beginning, or if you change the handler while a run gives its robot back.

In one shape this is the rule: a program that calls `asyncio.run` a second time, while another thread makes one run on a robot after the other. There the runs went on after the Ctrl-C in 59 of 60 programs, until they were told to end.

Set a flag where you catch the Ctrl-C, and look at it between two runs:

```python
stop = threading.Event()


def runs(model, robot):
    while not stop.is_set():
        model.run(robot.address, clock=rlmesh.Clock.wall(), duration=10)


threading.Thread(target=runs, args=(model, robot)).start()
try:
    asyncio.run(main())
except KeyboardInterrupt:
    stop.set()
```

The run that is under way ends after its `duration` at the latest.

### When a program does not end

The motors are safe in each of these cases.

| What you see                                                     | Why                                                                            | What to do                                |
| ---------------------------------------------------------------- | ------------------------------------------------------------------------------ | ----------------------------------------- |
| The program goes on after a Ctrl-C, and its control loop is over | The Ctrl-C came in the 3 ms in which a loop in another thread ended by itself  | Press Ctrl-C again                        |
| No Ctrl-C is heard once the runs on a robot are over             | Two native libraries took over Ctrl-C, one of them during a run                | Send SIGTERM                              |
| The program waits at its end                                     | A log handler of your own is blocked, such as one that writes into a full pipe | Use a handler that does not block         |
| A SIGTERM ends the program with the status -2                    | The main thread was in one long `time.sleep`                                   | Wait in short steps if the status matters |

## Take over and hand back

`priority` decides who may take a part from whom. The classes are `"scripted"`, `"model"` and `"operator"`, from the lowest to the highest. The default is `"model"`.

A person at the controls is a model too. Its `predict` reads the person's device, and its run has `priority="operator"`.

| What happens                                      | The model's run                                                              |
| ------------------------------------------------- | ---------------------------------------------------------------------------- |
| An operator's run takes one of its parts          | Stops commanding all of its parts and waits                                  |
| The operator's run ends, also by Ctrl-C           | Gets the parts back and **moves the robot again at once**                    |
| The operator's run fails, or stands still for 1 s | Stays stopped. With `resume="auto"` it takes the robot again once it is free |
| Somebody else took one of its parts meanwhile     | Ends with `ConnectionError`                                                  |

A model that stays stopped says who took its part, and whether they have left. Start its run again to let it drive.

A run is refused when somebody of its own class or a higher one holds a part it needs. It never waits for its turn. The message names who holds the part.

After a Ctrl-C the log says who may move the robot now. Read it before you go near the robot.

## Read the result

`print(result)` gives the short form. `result.wall` holds the counters.

| Field                | What it tells you                                                        |
| -------------------- | ------------------------------------------------------------------------ |
| `chunks_sent`        | Chunks sent to the robot                                                 |
| `skipped`, `dropped` | Predictions that never went out, by reason                               |
| `refused`            | Chunks that the robot did not take, by reason                            |
| `clamped`            | Gripper values outside 0 to 1, which were sent as 0 or 1                 |
| `lost_steps`         | Steps of a delta that the robot never made. Each one is distance missing |
| `parked`             | How long somebody of a higher class had a part                           |
| `waited_for`         | What the run waited for, when it never predicted or had stopped          |

## The first time on hardware

1. Test the hardware e-stop with a run up. Stay outside the robot's reach with one hand on the stop, and keep everyone else away.
2. Set the lowest speed and force and a small workspace in the robot's own controller. Give every commanded part `limits`.
3. Write the model's spec from how the model was trained, not from a refusal.
4. State the model's rate once, in the spec's `Timing(tick_hz=...)`. Read it back from `result.clock`.
5. If the model commands deltas, check that each action is one step.
6. Run in shadow for a minute. Print each action beside the measured pose. Check its unit, sign, order and size by eye.
7. Read every caution in `result.advisories` and do what it says.
8. Arm the robot. Command the pose it already has, then one small move for each joint or axis. Measure it with a ruler or a protractor.
9. Open and close the gripper on nothing, then on foam.
10. Run the model for 5 seconds at low speed, then for longer. Compare how far the robot went with how far the model said.
11. Stop it in every way at low speed: Ctrl-C, the network cable, killing the model, killing an operator's program. Time each stop.
12. Raise the speed one step at a time.

## Next

- [Write the robot's own program](https://rlmesh.dev/docs/robots/realtime/)
- [Run the example](../../examples/python/robots/README.md)
