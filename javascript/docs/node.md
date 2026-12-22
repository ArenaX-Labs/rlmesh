# Robots in Node

Experimental: the API may change. [Build it from source](../README.md#build-from-source).

In Node 22 and later, and in Electron's main process, `rlmesh` puts a robot on a session. The robot
publishes its sensors and plays the commands that reach it. A model drives it from Python. A person
drives it from [a page](browser.md).

The [README](../README.md#connect-a-robot) has a complete program. This page has the options.

## Describe the parts

`defineRobot` takes a name and an object of parts. Every part has a `kind`. All but `text`, `reward` and
`success` have a rate in `hz`. TypeScript checks the description, and every later call against it.

| `kind`           | Also needs                                                                         | `read` gives                                                    | `command` can be                 | `command` handler gets        |
| ---------------- | ---------------------------------------------------------------------------------- | --------------------------------------------------------------- | -------------------------------- | ----------------------------- |
| `joints`, `hand` | `count` or `names`. `fields`, from `pos`, `vel`, `effort`: default `pos` and `vel` | an object by field, or an array when there is one field         | `position`, `velocity`, `torque` | `Float32Array`, one per joint |
| `gripper`        |                                                                                    | a number, 0 closed to 1 open                                    | `position`                       | a number                      |
| `pose`           | `frame`, `child`                                                                   | `{ pos, rot }`                                                  | `absolute`, `delta`              | `{ pos, rot }`                |
| `velocity`       | `frame`                                                                            | `{ linear, angular }`                                           | `velocity`                       | `{ linear, angular }`         |
| `wrench`         | `frame`                                                                            | `{ force, torque }`                                             | `wrench`                         | `{ force, torque }`           |
| `imu`            | `frame`, `fields`                                                                  | an object by field                                              |                                  |                               |
| `camera`         | `width`, `height`                                                                  | a `Uint8Array` of RGB, or `publishJpeg` with `encoding: 'jpeg'` |                                  |                               |
| `switch`         |                                                                                    | a boolean                                                       | `set`                            | a boolean                     |
| `value`          |                                                                                    | a number                                                        | `set`                            | a number                      |
| `text`           |                                                                                    | a string                                                        |                                  |                               |
| `yours/name`     | `fields: { name: [dtype, shape] }`                                                 | an object by field                                              | your own word                    | by field                      |

A driven wheel is a `joints` part with `command: "velocity"`. `velocity` is a whole body, such as a base.
In a kind of your own, a `dtype` is `bool`, `float32`, `float64`, or an integer type such as `uint8`.

A part with a `command` also needs `safe`, which names what it does when nobody
commands it: `stop`, `hold`, or a behaviour of your own firmware. It can also have:

| Option           | Meaning                                            |
| ---------------- | -------------------------------------------------- |
| `limits`         | Bounds by field. A command outside them is clamped |
| `controlHz`      | The rate it takes commands at. Default: `hz`       |
| `holdMaxMs`      | How long the last command holds before `safe`      |
| `maxActionAgeMs` | The oldest command it takes                        |
| `group`          | Parts of one group are commanded one at a time     |

## Read and command

`robot.control(handlers, { signal })` takes the functions of each part.

| Function          | When it is called                                                                                                                   |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `read()`          | At the part's `hz`. What it returns is published                                                                                    |
| `command(value)`  | For a command that is due, once the last call has returned. The value is within the part's limits and yours to keep                 |
| `safe(behaviour)` | Once each time commands stop, and before `control` ends if the part was still being commanded. `behaviour` is the name you declared |

A part with a `command` needs `command` and `safe`. Every other function is optional, and any may be
`async`. For `hold` on a motor that keeps its position, `safe` has nothing to do. A part nobody commanded is
never told to be safe, so keep startup and shutdown code out of it.

Each part runs by itself. A slow `read` holds up no other part and no command. So a `read` can still be
waiting when a `command` arrives. If both use one wire, let your driver take them one at a time.

`control` ends in one of these ways, and every part that was moving is safe first:

| Cause                                  | `control`                          |
| -------------------------------------- | ---------------------------------- |
| `signal` aborts, or `robot.close()`    | resolves                           |
| Ctrl-C                                 | resolves, and the process ends     |
| One of your functions throws           | rejects with that error            |
| Another process takes the robot's name | rejects with the code `NAME_TAKEN` |

`safe` does not wait for a `command` that is still out. When that command returns later, `safe` is called again,
since the command may have moved the part.

When a `safe` throws, it is called again before the end. If it keeps throwing, or a `command` or a `safe` has not
returned after 5 seconds, `control` rejects with the code `UNSAFE`: a part may still be moving. The session then
lets nobody take a part of this robot until `rearm()`.

After a network gap the robot joins its session again by itself. A part that was moving is told to be
safe before it takes a new command.

**A blocked thread cannot stop a motor.** `control` shares the JavaScript thread with the rest of your
program. A long calculation, a function that never returns, or a killed process leaves a motor on its
last command. Run heavy work in a `Worker`, and give a motor driven by velocity or torque a hardware
watchdog.

## Publish what arrives by itself

Some sensors call you. `robot.publish(part, value)` copies the value and never waits. Pass the capture
time as `{ captureNs }`, from `process.hrtime.bigint()`, when it is not now. `robot.publishJpeg` sends
an image that is already a JPEG. Raw images of a camera with `encoding: "jpeg"` are encoded on another
thread. If they arrive faster than it encodes, some are dropped.

A number that an integer field cannot hold is a `RangeError`. It is never rounded or wrapped.

## Arm and stop

A session starts disarmed, and no command reaches any robot in it until somebody
arms it. The program above arms itself because it moves nothing real. With a real
robot, leave that to the person watching it. A robot that joins a session already armed is held until `rearm()`.

| Call                 | Effect                                                                                               |
| -------------------- | ---------------------------------------------------------------------------------------------------- |
| `arm()`, `disarm()`  | Let the session's robots be commanded, or not                                                        |
| `estop(reason)`      | Stop this robot at once, with no network, in any session until `clearEstop()`. Then disarm and arm   |
| `clearEstop()`       | Clear this robot's stop at once, and the session's when the host agrees                              |
| `reportSafe(reason)` | Say that the robot stopped on its own, such as from a watchdog. It takes no commands until `rearm()` |
| `rearm(robot)`       | Let a robot that stopped on its own be commanded again. Default: this one                            |
| `keep(label)`        | Keep the host's recording of the last minutes                                                        |
| `edgeStats(path)`    | How a part's commands arrived, and in `modes.estop` how often its loop has seen an e-stop            |

`robot.mode` and `robot.modeReason` are the session's.

`clearEstop()` resolves when the host has cleared the stop. It rejects with
`TIMEOUT` when the host does not answer, and with `FORBIDDEN` when the host
refuses. The message then names who holds the stop.

## Sessions

With no `session`, a robot joins the local session on port 7447, which `RLMESH_PORT` changes. When nothing
hosts it, this process does, until the robot closes. Pass a session of your own, or an address, to join
another:

```ts
await using session = await hostSession(); // on a free port
await using robot = await connectRobot(deskArm, { session });
```

A Python model drives the robot at `robot.address`, 10 actions a second here:

```python
model.run(address, clock=rlmesh.Clock.wall(tick_hz=10))
```

`session.address` and `robot.address` hold the session's key. Whoever has it can join, so treat it as a
password.

What you open stays open until you close it, or until Ctrl-C, whether or not your program still refers to
it. Your program goes on as long.

`recordSession` writes a whole session to an MCAP file, which any MCAP reader opens:

```ts
const recording = await recordSession("session.mcap", { session });
const { messages } = await recording.close();
```

## Errors

What a session refuses or loses is an `RLMeshError`. Its `code` says which.

| Code                       | Meaning                                                                      |
| -------------------------- | ---------------------------------------------------------------------------- |
| `LEASE_BUSY`, `GROUP_BUSY` | An equal or higher class commands the part, or another part of its group     |
| `NOT_READY`                | The robot cannot be commanded yet, or stopped on its own and needs `rearm()` |
| `ESTOP_LATCHED`            | The session is in an emergency stop                                          |
| `FORBIDDEN`                | This robot may not do that, such as clear another robot's e-stop             |
| `NAME_TAKEN`               | Another process joined under this robot's name. Close this one               |
| `TIMEOUT`                  | Nothing answered in time                                                     |
| `UNSAFE`                   | A `safe` kept throwing, or a function never returned: a part may still move  |
| `CLOSED`                   | The robot is closed                                                          |
| `ADDON`                    | There is no native addon for this machine, or it is another version's        |
| `INTERRUPTED`              | You pressed Ctrl-C                                                           |
| `FAILED`                   | Anything else                                                                |

The type `ErrorCode` lists them all, with those of [evaluation](../README.md#when-something-goes-wrong) and of a page. A wrong argument is a `RangeError` or a
`TypeError`.
