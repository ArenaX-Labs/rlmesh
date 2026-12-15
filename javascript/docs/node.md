# The Node binding

This binding is not built in CI and lags the Python API.

Status: Experimental (protocol v2). The `rlmesh` npm package
(`javascript`) is not published to npm, so [build it from
source](#building-and-testing). The API may change.

In Node 22+ and Electron's main process, `rlmesh` runs real-time sessions
in-process: a session host, robots with their edges, and bound controllers, on
the session's own transport (Zenoh, one session per traffic class). It runs
over a Node-API addon (`javascript/native`, napi-rs) that binds
`rlmesh-session` (its edge included) and `rlmesh::realtime` directly, as
Python's binding does, so every rule (normalisation, binding, conversions,
leases, the edge, the run loop) runs in the same Rust. It has the hosts,
robots, controllers, recorders and run loop of Python's `rlmesh.realtime`, on
both clocks; [Not yet in Node](#not-yet-in-node) lists what it lacks.

A page cannot do this: it has no raw TCP or UDP. Browsers join through
`rlmesh-gateway` instead ([the browser binding](browser.md)); in Node the
same package exports both, `connect` for a gateway and the classes below for
the session itself.

`examples/javascript/node/hold.mjs` runs it end to end (`node examples/javascript/node/hold.mjs`
after `mise run build:javascript:native` and `node javascript/build.mjs
--node-only`): the conformance UR10e, faked, and a controller that holds the arm.
Its core:

```js
import { Host, Controller, Rate, Robot } from "rlmesh";

const host = await Host.open();
const robot = await Robot.connect("ur10e", UR10E, { session: host });
const controller = new Controller(HOLD, { session: host, name: "hold" });
try {
  await robot.arm();
  // The robot's control loop: publish its sensors, play what its edge says is due.
  (async () => {
    const rate = new Rate(500);
    for (;;) {
      robot.publish("arm", { pos: q, vel: dq, effort });
      const due = robot.due("arm"); // { mode, value: { dtype, shape, data }, ... } or null
      if (due?.value) q = due.value.data;
      await rate.sleep();
    }
  })();
  await controller.bind("ur10e");
  console.log(String(controller.binding)); // the binding table
  await controller.run(
    async (obs) => {
      const arm = new Float32Array(60); // [chunk 10, 6 joints]
      for (let k = 0; k < 10; k++) arm.set(obs.inputs.q.data, k * 6);
      return { arm: { data: arm, shape: [10, 6] } };
    },
    { duration: 5 },
  );
} finally {
  await controller.close();
  await robot.close();
  await host.close();
}
```

On Node 24 and later, `await using host = await Host.open()` (and the same
for `Robot`, `Controller` and `SessionRecorder`) closes each one at the end of the
block instead of the `finally`.

`Robot`, `Controller` and `SessionRecorder` place their session by the hosting
rule, as in Python. A `Host` or its address is joined. An empty session (`''`,
a robot's default) joins the local host on `RLMESH_PORT` (7447 by default),
and a loopback `:port` joins whatever listens there. When nothing listens, the
participant hosts the session in this process until it closes. So a script
ported from Python with no session, or with `session=""`, runs the same.
`robot.address` is the robot's participant address on that host, its key
included.

## How it maps to Python

| Python (`rlmesh.realtime`)                                   | Node (`rlmesh`)                                                       |
| ------------------------------------------------------------ | --------------------------------------------------------------------- |
| `with Host() as host`                                        | `const host = await Host.open()` … `await host.close()`               |
| `Robot(name, session=host)`, `add` each part, `connect()`    | `await Robot.connect(name, parts, { session: host })`                 |
| `Robot(name)` (the local session)                            | `await Robot.connect(name, parts)`                                    |
| `arm = robot.add("arm", part)`, `arm.publish(pos=q, vel=dq)` | `robot.publish('arm', { pos: q, vel: dq })`                           |
| `arm.due()` (NumPy array), `arm.tick`                        | `robot.due('arm')` (`value`: `{ dtype, shape, data }`)                |
| `arm.edge_stats()`                                           | `robot.edgeStats('arm')`                                              |
| `robot.arm()`, `estop(reason)`, `clear_estop()`              | `await robot.arm()`, `estop(reason)`, `clearEstop()`                  |
| `robot.now_ns()` (`time.monotonic_ns()`)                     | `robot.nowNs()` (`process.hrtime.bigint()`)                           |
| `Controller(spec, session=host).bind(robot, **kw)`           | `await new Controller(spec, { session: host }).bind(robot, opts)`     |
| `controller.bind("sim").run(predict, episodes=20)`           | `await (await controller.bind('sim')).run(predict, { episodes: 20 })` |
| `controller.binding` (the table bound)                       | `controller.binding`                                                  |
| `obs["q"]`, `obs.meta.time_ns`                               | `obs.inputs.q`, `obs.meta.timeNs`                                     |
| `predict` returns `{"arm": array}`                           | `predict` returns (or resolves to) `{ arm: { data, shape } }`         |
| `controller.run(predict, duration=5)`                        | `await controller.run(predict, { duration: 5 })`                      |
| `controller.run(predict, mode=RunMode.SHADOW)`               | `await controller.run(predict, { mode: 'shadow' })`                   |
| `controller.run(predict, resume=Resume.AUTO)`                | `await controller.run(predict, { resume: 'auto' })`                   |
| `controller.clock` (`Clock.LOCKSTEP`)                        | `controller.clock` (`'lockstep'`)                                     |
| `controller.run(predict, episodes=20, seed=7)`               | `await controller.run(predict, { episodes: 20, seed: 7 })`            |
| `stats["episodes"][0]["return"]`                             | `stats.episodes[0].return`                                            |
| `controller.resume()` → `["ur10e:arm"]`                      | `controller.resume()` → `['ur10e:arm']`                               |
| `controller.health(wait=True)["links"]["ur10e"]`             | `(await controller.health({ wait: true })).links['ur10e']`            |
| `on_step=f` (`step.shadow`, `step.actions`)                  | `onStep: f` (`step.shadow`, `step.actions`)                           |
| `controller.acquire()` → `{"ur10e:arm": token}`              | `await controller.acquire()` → `{ 'ur10e:arm': token }` (`bigint`)    |
| `Rate(500).sleep()`                                          | `await new Rate(500).sleep()`                                         |
| `with SessionRecorder(path, session=host)`                   | `const rec = await SessionRecorder.start(path, { session: host })`    |
| `read_recording(path)`                                       | `await readRecording(path)`                                           |
| `SessionRefused`, `BindingRefused`, `StartSkipped`           | the same classes; `ValueError` is `RangeError`                        |

### Not yet in Node

These parts of `rlmesh.realtime` have no Node counterpart yet:

- **Serving a lockstep robot.** A Node `Robot` runs on the wall clock;
  `Robot(..., clock=Clock.LOCKSTEP)` with `serve` is Python's. A Node
  controller runs a lockstep robot served elsewhere (below).
- **Builders and part handles.** Python's `inputs` and `actions` return the
  plain dicts Node takes as written. Its `parts` classes (`parts.Joints(...)`,
  with `Command` and `Safe`) build the robot map, which Node takes whole, in
  the host's JSON form, at `Robot.connect`; and its `robot.add` returns a
  `Part` (`publish`, `due`, `tick`, `safe`, `edge_stats`), where a Node robot
  takes each call by path.
- **The keyword spec and in-process environments.** Python's
  `Controller(hz=..., inputs=..., actions=...)`, a leaf space (`spaces.Box`,
  ...) as an entry, and `bind(env)` serving a Gym environment in this
  process. Node takes the spec as one object and binds robots and envs served
  elsewhere.
- **Host options.** Python's `Host(insecure=True)` and `board_data=`;
  `Host.open` takes `address` and `leaseGraceMs`.
- **Holds and hand-backs.** `robot.rearm(name)`, `robot.held`,
  `controller.held` and `controller.release(to="model")`. A held robot is
  re-armed from Python.
- **A timeout per bind.** Python's `controller.bind(..., timeout=)`; in Node,
  `bind` waits for the `Controller`'s own `timeout`.
- **A two-argument `predict`.** Python's `predict(obs, controller)`; in Node,
  `predict` takes the observation only. Close over the controller instead.

## Lockstep robots

A controller follows its robot's clock, as in Python ([one controller on both
clocks](https://rlmesh.dev/docs/robots/clocks/)): `bind` learns it from what the
robot declared on joining (`controller.clock`, `'wall'` or `'lockstep'`), and
`run` follows it. A lockstep robot (a Gym env served with Python's
`rlmesh.EnvServer`, or a Python `Robot(..., clock=Clock.LOCKSTEP)`) runs by
episodes, each from a reset seeded from `seed` as a model run seeds it, and
an env that declared the `trial_index` reset option gets each episode's
ordinal in it:

```js
const controller = new Controller(BALANCE, { session: "127.0.0.1:5555", name: "balance" });
await controller.bind("cartpole");
const stats = await controller.run(lean, { episodes: 10, seed: 7 }); // stats.clock === 'lockstep'
for (const episode of stats.episodes) console.log(episode.return, episode.steps);
```

`duration`, `mode: 'shadow'` and `resume` throw a `RangeError` on a lockstep
robot, as `episodes` and `seed` do on the wall clock; `run` and `stats`
resolve to `LockstepStats` or `ControllerStats`, told apart by `clock`. A Node
`Robot` runs on the wall clock: serving a lockstep robot from Node is future
work.

## Threads

Nothing blocks the JS thread on the network. Calls that wait (`Host.open`,
`Robot.connect`, `bind`, `arm`, `acquire`, `close`) run on the addon's
session runtime and return a `Promise`. `publish`, `due`, `observe` and
`send` never wait. `Rate.sleep` waits on a native thread (a coarse sleep,
then a short spin) and resolves on the JS thread. A JPEG part's frames
are encoded on a thread of the robot's own (encoding a 1280x720 frame takes
about 6 ms, which on the JS thread would cost a 1 kHz loop one tick in four),
so `publish` returns `null` for them at once.

`controller.run` runs the run loop on a native thread of its own. At each
start it hands the observation to `predict` on the JS thread and waits for
the answer; `predict` may be `async` (a model on another thread, a GPU
call), and one inference is in flight at a time. If it throws or rejects, the
controller stops sending, releases its leases, and `run` rejects with that error.

A robot's control loop and a controller in the same process share the JS
thread: a long synchronous `predict` delays the robot's ticks. Run the model
off the thread (a `worker_threads` Worker, an async runtime), or the robot
and the controller in separate processes, as on real hardware.

## Arrays

A tensor is `{ dtype, shape, data }`, its elements flat and row-major in a
typed array of the dtype (`Float32Array` for `float32`, `BigInt64Array` for
`int64`; `float16` is a `Float16Array` where the runtime has one, else the
raw bits in a `Uint16Array`). `publish` takes typed arrays, number arrays or
a number, casts them to the declared dtype as NumPy's `same_kind` does (a
float never becomes an int), checks the element count, and copies them
before it returns. Observation arrays and `due` values are the caller's.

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

## Building and testing

The addon is built per platform with cargo (no `@napi-rs/cli`). On first use
the package loads the path in `RLMESH_NATIVE` if set, else
`dist/rlmesh.{platform}-{arch}.node` (a local build), else the
`@rlmesh/{platform}-{arch}` package npm installs as an optional dependency.
It refuses an addon whose version is not the package's, such as a stale local
build. `connect` works without it.

```sh
mise run build:javascript:native   # the addon, profile node (LTO, stripped)
mise run test:javascript:native    # the twin of test_v2_session.py, in Node (the lockstep test runs a Python env through uv)
mise run bench:javascript:native   # the same 1 kHz robot and 50 Hz controller, in Node and in Python
```

`test:javascript:native` bundles `dist/node.js` alone (`build.mjs --node-only`), so it
needs no wasm toolchain.

The addon has no npm dependencies. On linux-x64 it is 15.0 MB stripped (6.8
MB gzipped). `mise run release:javascript:native` builds one per platform (linux-x64
and linux-arm64 against glibc 2.28, win32-x64, and darwin-x64 and darwin-arm64
on macOS), and `mise run release:javascript:package` packs each as
`@rlmesh/{platform}-{arch}`, with `rlmesh` naming them all as optional
dependencies at its own version. The release workflow runs neither.
