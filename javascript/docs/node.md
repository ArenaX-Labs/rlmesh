# Robots in Node

Status: Experimental. The API may change. The `rlmesh` npm package is not
published, so [build it from source](#build-and-test). CI does not build it.

In Node 22 and later, and in Electron's main process, `rlmesh` puts a robot on a
session. The robot publishes its sensors and plays the commands that reach it. A
model drives it from Python. A person drives it from [a page](browser.md).

```ts
// A robot arm on the local session: publish its joints and play the commands that reach it.
import { Robot } from "rlmesh";

const stop = new AbortController();
process.once("SIGINT", () => stop.abort());

// Stands in for the hardware: joints that go where they are told.
let joints = new Float32Array(6);
let opening = 1;

await using robot = await Robot.connect("arm7", {
  arm: {
    kind: "joints",
    count: 6,
    fields: ["pos", "vel"],
    hz: 200,
    command: "position",
    safe: "hold",
  },
  gripper: { kind: "gripper", hz: 200, command: "position", safe: "hold" },
});
await robot.arm();
console.log("arm7 is up");

await robot.control(
  {
    arm: {
      command: (target) => {
        joints = target;
      },
      safe: () => console.log("the arm holds"),
    },
    gripper: {
      command: (target) => {
        opening = target;
      },
      safe: () => console.log("the gripper holds"),
    },
  },
  {
    tick: () => {
      robot.publish("arm", { pos: joints, vel: new Float32Array(6) });
      robot.publish("gripper", opening);
    },
    signal: stop.signal,
  },
);
```

Run it with Node 24, which reads TypeScript and `await using`. On Node 22, compile
it and call `await robot.close()` in a `finally`.

## Describe the parts

A robot is an object from part path to part. Every part has a `kind`. All but
`text`, `reward` and `success` have a rate in `hz`. TypeScript checks the
description, and every later call against it.

| `kind`           | Also needs                                                                         | `publish` takes                                                 | `command` can be                 | `command` handler gets        |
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

## Play commands

`robot.control(handlers, options)` takes two functions for each commanded part.

| Handler           | When it is called                                                                                                                  |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `command(value)`  | In every tick that has a command. The value is within the part's limits and yours to keep                                          |
| `safe(behaviour)` | Once each time commands stop, and before the loop ends if the part was still being commanded. `behaviour` is the name you declared |

For `hold` on a motor that keeps its position, `safe` has nothing to do. A part
nobody commanded is never told to be safe, so keep startup and shutdown code out
of it.

| Option   | Meaning                                                                             |
| -------- | ----------------------------------------------------------------------------------- |
| `tick`   | Called first in every tick, commanded or not. Read the hardware and publish it here |
| `hz`     | Ticks per second. Default: the highest rate of a commanded part                     |
| `signal` | An `AbortSignal` that ends the loop                                                 |

`tick`, `command` and `safe` may return a promise. The loop waits for it.

`control` ends in one of these ways, and every part that was moving is safe
first:

| Cause                                  | `control`                          |
| -------------------------------------- | ---------------------------------- |
| `signal` aborts, or `robot.close()`    | resolves                           |
| `tick` or a handler throws             | rejects with that error            |
| Another process takes the robot's name | rejects with the code `NAME_TAKEN` |

When a `safe` handler throws, it is called again before the loop ends. If it keeps
throwing, `control` rejects with the code `UNSAFE`, which names the parts that may
still be moving. `robot.close()` waits for the loop to end, unless your own handler
calls it.

After a network gap the robot joins its session again by itself. A part that was
moving is told to be safe before it takes a new command.

**A blocked loop cannot stop a motor.** The loop shares the JavaScript thread
with the rest of your program. A long calculation, a handler that never returns,
or a killed process leaves a motor on its last command. Run heavy work in a
`Worker`, and give a motor driven by velocity or torque a hardware watchdog.

## Publish

`robot.publish(path, sample)` copies the sample and never waits. Pass the capture
time as `{ captureNs }`, from `process.hrtime.bigint()`, when it is not now.
Raw frames of a camera with `encoding: 'jpeg'` are encoded on another thread. If
frames arrive faster than it encodes, some are dropped. `robot.publishJpeg` sends a
frame that is already a JPEG.

A number an integer field cannot hold is a `RangeError`. It is never rounded or
wrapped.

## Arm and stop

A session starts disarmed, and no command reaches any robot in it until somebody
arms it. The program above arms itself because it moves nothing real. With a real
robot, leave that to the person watching it.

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

With no `session`, a robot joins the local session on port 7447, which
`RLMESH_PORT` changes. When nothing hosts it, this process does, until the robot
closes. Pass a `Host`, or an address, to join another:

```ts
await using host = await Host.open(); // on a free port
await using robot = await Robot.connect("arm7", parts, { session: host });
```

`host.address` and `robot.address` hold the session's key. Whoever has it can
join, so treat it as a password. `host.address` is what `rlmesh-gateway` takes in
`--address-file`.

Open objects stay open until you close them, whether or not your program still
refers to them.

`SessionRecorder` writes a whole session to an MCAP file, which any MCAP reader
opens:

```ts
const recorder = await SessionRecorder.start("session.mcap", { session: host });
const { messages } = await recorder.close();
```

## Errors

What a session refuses or loses is a `SessionError`. Its `code` says which.

| Code                       | Meaning                                                                      |
| -------------------------- | ---------------------------------------------------------------------------- |
| `LEASE_BUSY`, `GROUP_BUSY` | An equal or higher class commands the part, or another part of its group     |
| `NOT_READY`                | The robot cannot be commanded yet, or stopped on its own and needs `rearm()` |
| `ESTOP_LATCHED`            | The session is in an emergency stop                                          |
| `FORBIDDEN`                | This robot may not do that, such as clear another robot's e-stop             |
| `NAME_TAKEN`               | Another process joined under this robot's name. Close this one               |
| `TIMEOUT`                  | Nothing answered in time                                                     |
| `UNSAFE`                   | A `safe` handler kept throwing, so a part may still be moving                |
| `CLOSED`                   | The robot is closed                                                          |
| `ADDON`                    | There is no native addon for this machine, or it is another version's        |
| `SESSION`                  | Anything else                                                                |

The type `SessionErrorCode` lists them all. A wrong argument is a `RangeError` or a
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

## Build and test

```sh
mise run build:javascript:native   # the addon, into javascript/dist
mise run build:javascript          # the package, with the wasm the browser client needs
mise run test:javascript           # wasm, size, type and unit checks
mise run test:javascript:native    # Node robots on real sessions, one driven from Python (needs `mise run setup:python`)
mise run test:javascript:e2e       # the browser client under Node, against a real gateway
```

The package loads the addon in `RLMESH_NATIVE` if that is set, else
`dist/rlmesh.{platform}-{arch}.node`, else the package `@rlmesh/{platform}-{arch}`. It
refuses an addon of another version.
