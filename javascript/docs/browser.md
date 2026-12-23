# Robots in a page

Experimental: the API may change. Build the package and `rlmesh-gateway` from
[source](../README.md#build-from-source).

A page watches a robot, and takes it over from the model that drives it. The
[README](../README.md#show-it-in-a-page) has two complete pages. This page has the options.

`mise run demo:web` starts [the demo](../../examples/javascript/web/README.md), and prints a link to each of its
pages. The page's token is in the link, and `connect()` finds it. From another origin, or in Node, pass both:
`connect({ url, token })`.

## Find the parts

`session.robot(deskArm)` gives the parts of a robot by the names in its description. It waits for the
robot to join, for as long as `connect`'s `timeoutMs`. It rejects when the robot in the session is not as
described, and says where they differ.

A page that does not know its robot reads `session.parts`, a `Map` from path, such as `desk-arm/joints`, to
the same parts. Each has its `info`: `kind`, `hz`, `names`, `fields`, and how it is commanded.

A part lasts as long as the session. When its robot leaves, `present` is false. When the robot comes back,
everything that watches it goes on.

## Read a part

| Call                       | Gives                                                                                         |
| -------------------------- | --------------------------------------------------------------------------------------------- |
| `camera.show(canvas)`      | The newest image on a canvas, at the camera's size. Returns how to stop                       |
| `part.watch(show)`         | The newest value, at most once for each frame that the screen shows. Returns how to stop      |
| `part.samples({ signal })` | Every sample in order, for `for await`. Each has its `value`, `seq`, `capturedAt` and `ageMs` |

A joint set's value is an object by field, such as `{ pos }`. A gripper's is a number, and a camera's has a
`bitmap`, ready to draw, and the image's `bytes`. The bitmap is yours until the next image.

`{ played: true }` reads the commands that the robot plays, in place of what it senses. The sample's `mode`
then says what it does with them.

A loop over `samples()` that falls behind loses the oldest, counted in `dropped`. It keeps 1 camera image,
or 1024 other samples, and `maxQueue` changes that. The loop ends when you leave it, or `signal` aborts. It
throws when the session fails or ends, also when it had before you asked.

## Take a part

| On a part              | Meaning                                                                          |
| ---------------------- | -------------------------------------------------------------------------------- |
| `take()`               | Take command of it. Rejects when somebody of the same or a higher class has it   |
| `yours`, `holder`      | Whether you have it, and the name of who does                                    |
| `drive(value, { hz })` | Repeat this command until the next one, 10 to 1000 times a second. Default: 100  |
| `release()`            | Give it back                                                                     |
| `lost`                 | Why it is no longer yours, when you did not release it: a `cause` and a `reason` |

The robot makes the part safe when commands stop. To stop, call `release()`, which gives the part
back. To stand still and keep a part that is driven by velocity, drive zeros.

**A frozen page drives nothing.** A Worker repeats the command, and asks the page's thread every 50 ms whether it is
there. After 250 ms without an answer, as in a long calculation or while an `alert()` is open, the Worker gives the part
back, and the robot makes it safe. The page finds it `lost`, and nothing moves until somebody takes it again. A program
in Node is treated the same.

| `lost.cause`        | You no longer have the part because                            |
| ------------------- | -------------------------------------------------------------- |
| `taken`             | Somebody of a higher class took it                             |
| `disarmed`, `estop` | The session was disarmed, or is in an emergency stop           |
| `safe`              | The robot stopped by itself                                    |
| `left`              | The robot left, or its program died                            |
| `lapsed`            | This page was silent, or frozen                                |
| `disconnected`      | The connection dropped                                         |
| `closed`, `ended`   | The session is over, or its host ended this for another reason |

`lost.reason` says it for a person, with a name: `web-2 disarmed the session`.

A connection takes parts at its `priority`: `model` by default. `operator` takes a part from a model, and
needs a gateway started with `--max-priority operator`. `observer` takes nothing.

`session.arm()`, `disarm()`, `rearm(robot)` and `estop(reason)` do what they do for
[a robot](node.md#arm-and-stop), for the whole session. `estop` stops them at once, and resolves once every robot has
stopped its motors. If one has not said so after 2 seconds, or is out of reach, it rejects with `UNSAFE` and names it: a
person has to stop that one. After any other error, such as `TIMEOUT`, nobody knows whether they stopped. An e-stop from a page is cleared by a robot on the machine that hosts the session.

## Render what changes

`session.onChange(render)` calls `render` at once, and again whenever something changes that a page can
read: `mode`, `connected`, `ended`, the parts, who holds them, and which are yours. It returns how to stop. What
`render` throws is an uncaught error of the page, and the other listeners still hear of the change.

In React, [`use-session.ts`](../../examples/javascript/web/react/use-session.ts) is one hook that covers it.

| Event                         | What happens                                                                                                                       |
| ----------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| The connection drops          | `connected` is false, and the client connects again by itself. Readers go on. Your parts are `lost`, and the robot makes them safe |
| Another robot joins or leaves | You keep your parts and go on driving them. A part driven by velocity or torque is told to be safe until the next command arrives  |
| A robot leaves, or dies       | Its parts are not `present`, and those of yours are `lost`. Loops wait for it to come back                                         |
| The session ends              | `ended` says why, with the code `ENDED`, and open loops throw it                                                                   |
| A background Worker crashes   | `ended` has the code `WORKER`, and open loops throw it. Load the page again                                                        |

Refusals and failures are an [`RLMeshError`](node.md#errors) with a `code`. In a page they can also be
`DISCONNECTED`, `ENDED`, `TOKEN`, `WORKER`, and `NOT_YOURS`, for driving a part you do not have.

## How it connects

A page has no raw TCP or UDP, so it reaches a session through `rlmesh-gateway`. It
opens three WebSockets, each in a Worker of its own: `/control` for leases,
commands and heartbeats, `/state` for most parts, and `/bulk` for cameras. A camera
can then delay only itself.

- **The gateway is not an authority.** Each page is a participant of its own. The
  session's host grants its leases, and the robot checks its commands.
- **The page sends its own heartbeats**, every 50 ms. When they stop, the host ends the
  page's leases after 250 ms by default.
- **A command is timed.** Each one carries its values twice, one period apart, on
  the session's clock, and is void after both. One late message does not stop the
  robot.
- **The session's rules run in wasm.** `javascript/wasm` compiles
  `rlmesh-protocol`: the wire, the clock, the lease rules and the rules for dropping
  stale samples.

## Who can reach the robot

The gateway listens on `127.0.0.1` alone, asks every connection for a token, and takes pages from its own address
alone. A page may take parts up to the class that `--max-priority` names, which is `model` unless you say
otherwise. [The gateway](gateway.md) explains the rules, and how to pair a browser on another machine.
