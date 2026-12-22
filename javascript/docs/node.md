# Robots in Node

Status: Experimental. The API may change. The `rlmesh` npm package is not published, so
[build it from source](../README.md#build-from-source). CI does not build it.

In Node 22 and later, and in Electron's main process, `rlmesh` puts a robot on a session. The robot
publishes its sensors and plays the commands that reach it. A model drives it from Python. A person
drives it from [a page](browser.md).

Describe the robot once, in a file that its page can read too:

```ts
// What the arm is: read by the robot's own program and by the pages that show it.
import { defineRobot } from "rlmesh";

export const deskArm = defineRobot({
  name: "desk-arm",
  parts: {
    camera: { kind: "camera", width: 480, height: 360, hz: 20, encoding: "jpeg" },
    joints: {
      kind: "joints",
      names: ["base", "shoulder", "elbow", "wrist"],
      fields: ["pos"],
      hz: 100,
      command: "position",
      safe: "hold",
      limits: { pos: [-1.5, 1.5] },
    },
    gripper: { kind: "gripper", hz: 100, command: "position", safe: "hold" },
  },
});
```

Then give each part its functions:

```ts
// The arm's own program: publishes what it senses and plays the commands that reach it, until Ctrl-C.
import { connectRobot } from "rlmesh";
import { deskArm } from "./desk-arm.ts";
import { SimulatedArm } from "./simulated-arm.ts";

const hardware = new SimulatedArm();

await using robot = await connectRobot(deskArm, { session: process.env.DESK_ARM_SESSION });
await robot.arm(); // Nothing real moves. With a real arm, leave this to the person who watches it.
console.log(`the arm is at ${robot.address}`);

await robot.control({
  camera: { read: () => hardware.photograph() },
  joints: {
    read: () => ({ pos: hardware.angles() }),
    command: (target) => hardware.moveTo(target),
    safe: () => hardware.hold(),
  },
  gripper: {
    read: () => hardware.opening,
    command: (opening) => hardware.setOpening(opening),
    safe: () => {}, // It keeps its opening.
  },
});
```

[`simulated-arm.ts`](../../examples/javascript/desk-arm/simulated-arm.ts) stands in for the hardware.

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
| `command(value)`  | For each command that is due. The value is within the part's limits and yours to keep                                               |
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

When a `safe` throws, it is called again before the end. If it keeps throwing, or a `command` has not
returned after 5 seconds, `control` rejects with the code `UNSAFE`: a part may still be moving.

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
| `estop(reason)`      | Stop this robot at once, with no network. Then `clearEstop()`, `disarm()` and `arm()`                |
| `clearEstop()`       | Clear this robot's stop at once, and the session's when the host agrees                              |
| `reportSafe(reason)` | Say that the robot stopped on its own, such as from a watchdog. It takes no commands until `rearm()` |
| `rearm(robot)`       | Let a robot that stopped on its own be commanded again. Default: this one                            |
| `keep(label)`        | Keep the host's recording of the last minutes                                                        |
| `edgeStats(path)`    | How a part's commands arrived: accepted, refused by reason, clamped, lost, and the latest            |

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

`session.address` and `robot.address` hold the session's key. Whoever has it can join, so treat it as a
password.

What you open stays open until you close it, or until Ctrl-C, whether or not your program still refers to
it.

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
| `UNSAFE`                   | A `safe` kept throwing, or a `command` never returned: a part may still move |
| `CLOSED`                   | The robot is closed                                                          |
| `ADDON`                    | There is no native addon for this machine, or it is another version's        |
| `INTERRUPTED`              | You pressed Ctrl-C                                                           |
| `FAILED`                   | Anything else                                                                |

The type `ErrorCode` lists them all. A wrong argument is a `RangeError` or a
`TypeError`.

## Managed platform

`rlmesh/managed` is the managed platform's public HTTP API as an SDK, in Node
and in browsers alike: plain `fetch`, no wasm and no native addon, so
importing it loads neither. Its functions, types and fetch client are
generated by [Hey API](https://heyapi.dev) from the platform's OpenAPI
contract (`src/managed/gen`), one function per operation, named by its
`operationId`, taking `{ client, path, query, body }`:

```js
import {
  createClient,
  createEvaluation,
  getEvaluation,
  getEvaluationScores,
  listEvaluations,
} from "rlmesh/managed";

const client = createClient({ apiKey }); // or { getAccessToken }; in Node, optional
const { data, error, response } = await createEvaluation({ client, body: request });
if (error) throw error; // a ManagedError: status, code, message, requestId
const evaluation = (await getEvaluation({ client, path: { id: data.id } })).data;
const scores = await getEvaluationScores({
  client,
  path: { id: data.id },
  query: { groupBy: "task" },
});
const page = await listEvaluations({ client, query: { tag: ["team:vla"], limit: 50 } });
```

Without `client`, a function uses the package's default client. Each call
resolves to `{ data, error, response }`; pass `throwOnError: true` to have it
throw instead. Either way a non-2xx answer is a `ManagedError` with the HTTP
`status`, the platform's `code` and `message`, `error` (the body's
`{ code, message, details }`) and `requestId`. `streamEvaluationEvents`
returns `{ stream }`, an async iterator of parsed frames
(`EvaluationStreamFrame`, the first an `EvaluationStreamSnapshot`) that
reconnects with backoff. Anything else Hey API's client offers
(interceptors, `client.setConfig`, `client.get` for a raw request) works as
[its docs](https://heyapi.dev/openapi-ts/clients/fetch) describe.

Credentials: `apiKey`, else `getAccessToken` (a browser session). In Node an
unset key falls back to `RLMESH_API_KEY`, then to the signed-in CLI
(`rlmesh token --json`, after `rlmesh login`; `profile` picks a CLI profile),
whose token is refetched once on a 401, and an unset `baseUrl` to
`RLMESH_PLATFORM_URL`, then to that profile's platform. The default client
does the same, so in Node a call with no `client` works once you are signed
in. Browsers get none of these fallbacks: pass a `client`, or set the default
one's token with `client.setConfig({ auth })`.

`mise run generate:javascript` regenerates `src/managed/gen` from
`https://api.rlmesh.dev/openapi.yaml` (or a contract file given as its
argument), keeping only the public paths and fields and the first sentence of
each description. It fails, changing nothing, when wording about how the
platform runs evaluations would reach the generated code.
