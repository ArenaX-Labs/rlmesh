# RLMesh for JavaScript

RLMesh runs any model against any environment, across processes, languages and machines. In
JavaScript you can:

- **In Node 22 and later:** serve an environment, run a model against one, and put a robot on a
  session.
- **In a page:** show a robot, and let a person drive it.

> Experimental. The API may change in any 0.x release, and the `rlmesh` npm package is not published.
> [Build it from source](#build-from-source).

The other side can be in any language. A model in Python runs on the environment below, and the
model below runs on an environment in Python.

## Serve an environment

You describe an environment once. `make` returns one copy of it, and its state is ordinary variables.

```ts
// A cart on a track that has to stop at a flag. A camera watches it.
import { defineEnv, spaces } from "rlmesh";
import { drawTrack } from "./draw.ts";

const TICK = 1 / 20; // seconds

export const cart = defineEnv({
  observationSpace: {
    camera: spaces.box(0, 255, [64, 128, 3], { dtype: "uint8", role: "image/primary" }),
    position: spaces.box(-3, 3, [1], { role: "proprio/joint_pos" }),
    velocity: spaces.box(-9, 9, [1], { role: "proprio/joint_vel" }),
    flag: spaces.box(-3, 3, [1], { role: "x/target_pos" }),
  },
  actionSpace: spaces.box(-1, 1, [1], { role: "action/joint_vel" }),
  tickHz: 20,

  make() {
    let position = 0;
    let velocity = 0;
    let flag = 0;
    let steps = 0;

    const observe = () => ({
      camera: drawTrack({ position, flag }),
      position: [position],
      velocity: [velocity],
      flag: [flag],
    });

    return {
      reset({ random }) {
        [position, velocity, flag, steps] = [0, 0, random() * 4 - 2, 0];
        return { observation: observe() };
      },

      step(action) {
        velocity += (3 * action[0] - velocity) * 0.5;
        position = Math.max(-3, Math.min(3, position + velocity * TICK));
        steps += 1;

        const distance = Math.abs(flag - position);
        const success = distance < 0.05 && Math.abs(velocity) < 0.1;
        return {
          observation: observe(),
          reward: -distance,
          terminated: success,
          truncated: steps === 200,
          info: { success },
        };
      },
    };
  },
});
```

[`draw.ts`](../examples/javascript/cart/draw.ts) draws the picture. Serve the cart at an address:

```ts
// Serves the cart, to models in any language, until Ctrl-C.
import { serve } from "rlmesh";
import { cart } from "./cart.ts";

const server = await serve(cart, "127.0.0.1:5555/cart");
console.log(`serving the cart at ${server.address}`);
```

The spaces decide the types. `action` is an array with one number, so `action[0]` is a number, and an
observation without its `flag` does not compile.

| Space                              | Value                                                                                      |
| ---------------------------------- | ------------------------------------------------------------------------------------------ |
| `spaces.box(low, high, shape)`     | You give an array of numbers, flat. You get a `Float32Array`, or the array of your `dtype` |
| `spaces.discrete(n)`               | A number from 0 to `n - 1`                                                                 |
| `spaces.text(maxLength)`           | A string                                                                                   |
| `{ camera: space, joints: space }` | An object with those names                                                                 |

| `step` returns            | Meaning                                                                      |
| ------------------------- | ---------------------------------------------------------------------------- |
| `observation`             | What the model sees next                                                     |
| `reward`                  | A number. Default: 0                                                         |
| `terminated`, `truncated` | The episode is over, or it took too long. Default: false                     |
| `info`                    | Anything else. Runs read `info.success` to count the episodes that went well |

`reset` returns an `observation`, and may return an `info`. It receives the episode's `seed`, and
`random()`, which gives the numbers that this seed decides. Every function may be `async`.

A `role` says what a value means, so that a model can find it. A space without one works too. To serve
several copies at one address, pass how many:

```ts
// Serves 8 carts at one address, until Ctrl-C.
import { serve } from "rlmesh";
import { cart } from "./cart.ts";

const server = await serve(cart, "127.0.0.1:5555/cart", { numEnvs: 8 });
console.log(`serving 8 carts at ${server.address}`);
```

The copies take turns on JavaScript's one thread. They make a run faster when `step` waits for
something, such as a simulator in another process.

## Run a model

A model is a function from an observation to an action. This one says which spaces it was written for:

```ts
// Runs a model on the cart for three seeded episodes, and prints how each one went.
import { defineModel, run, spaces } from "rlmesh";

const steer = defineModel({
  observationSpace: { position: spaces.box(-3, 3, [1]), flag: spaces.box(-3, 3, [1]) },
  actionSpace: spaces.box(-1, 1, [1]),

  predict({ position, flag }) {
    return [Math.max(-1, Math.min(1, flag[0] - position[0]))];
  },
});

const result = await run(steer, "127.0.0.1:5555/cart", { seeds: [1, 2, 3] });

console.table(result.episodes, ["seed", "steps", "reward", "success"]);
console.log(`${result.meanReward.toFixed(1)} reward an episode`);
```

It leaves out what it does not use, such as the camera. If the environment's spaces differ from the
ones it names, `run` rejects and says where.

A model with a `spec` names roles instead. It runs on any environment whose values have them, and
RLMesh converts images, rotations and ranges between the two:

```ts
// The same model for any environment that tags a joint and a target. It answers eight actions at a time.
import { defineModel } from "rlmesh";

export const steer = defineModel({
  spec: {
    input: {
      joint: { role: "proprio/joint_pos", dim: 1 },
      target: { role: "x/target_pos", dim: 1 },
    },
    output: { role: "action/joint_vel", dim: 1, range: [-1, 1] },
  },

  chunk: 8,
  predict({ joint, target }) {
    let distance = target[0] - joint[0];
    return Array.from({ length: 8 }, () => {
      const push = Math.max(-1, Math.min(1, distance));
      distance -= push * 0.15; // how far one step at full speed goes
      return [push];
    });
  },
});
```

```ts
// Runs the model four of its actions at a time, and prints how each episode went.
import { run } from "rlmesh";
import { steer } from "./steer.ts";

const result = await run(steer, "127.0.0.1:5555/cart", {
  seeds: [1, 2, 3],
  clock: { replanEvery: 4 },
});

console.table(result.episodes, ["seed", "steps", "reward", "success"]);
console.log(`${result.meanReward.toFixed(1)} reward an episode, on ${result.clock}`);
```

`chunk: 8` says that each answer is a list of 8 actions. `replanEvery: 4` plays 4 of them, and then
asks the model again.

`predict` may be `async`. With several copies of an environment, the observations that are waiting are
asked for at once, which pays when your model answers over HTTP.

In place of an address, `run` takes an environment of your own program: `run(steer, cart)`. And
`serve(steer, "127.0.0.1:5556/steer")` serves the model, so that a run elsewhere can use it.

## Watch a run

```ts
// Records the cart's path to a file, and gives up on an episode that takes too long.
import { createWriteStream } from "node:fs";
import { run } from "rlmesh";
import { steer } from "./steer.ts";

const path = createWriteStream("path.csv");
path.write("episode,step,position\n");

const result = await run(steer, "127.0.0.1:5555/cart", {
  episodes: 10,
  hooks: {
    onStep({ episode, step, read, endEpisode }) {
      const [position] = read("proprio/joint_pos");
      path.write(`${episode},${step},${position}\n`);
      if (step === 24) endEpisode("too slow");
    },
    onEpisodeEnd(episode) {
      console.log(`episode ${episode.index}: ${episode.endReason ?? "reached the flag"}`);
    },
  },
});

path.end();
console.log(`${result.totalSteps} positions in path.csv`);
```

`read` finds a value by its role. The [evaluation page](docs/evaluation.md) lists the roles, the
other hooks and all the options.

## Put a robot on a session

Describe the robot in a file of its own, because its page uses the same description:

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

Each part is read and published at its own `hz`. `command` gets what a model or a person sends, within
the limits. `safe` is called when commands stop. [Robots in Node](docs/node.md) has every kind of part.

## Show it in a page

```ts
// Shows a robot's camera and its joints.
import { connect } from "rlmesh";
import { deskArm } from "../../desk-arm/desk-arm.ts";
import { find } from "../find.ts";

const status = find("#status", HTMLOutputElement);
const gauges = document.querySelectorAll("meter");

const session = await connect({ priority: "observer" });
const { camera, joints } = await session.robot(deskArm);

camera.show(find("#camera", HTMLCanvasElement));

joints.watch(({ pos }) => {
  for (const [joint, angle] of pos.entries()) gauges.item(joint).value = angle;
});

session.onChange(() => {
  status.value = session.ended?.message ?? (session.connected ? session.mode : "Reconnecting");
});
```

```html
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width" />
    <title>Watch the desk arm</title>
    <link rel="stylesheet" href="../style.css" />
    <script type="module" src="main.js"></script>
  </head>
  <body>
    <header>
      <h1>Desk arm</h1>
      <output id="status">Connecting</output>
    </header>
    <canvas id="camera" width="480" height="360"></canvas>
    <section id="joints">
      <label>Base <meter min="-1.5" max="1.5"></meter></label>
      <label>Shoulder <meter min="-1.5" max="1.5"></meter></label>
      <label>Elbow <meter min="-1.5" max="1.5"></meter></label>
      <label>Wrist <meter min="-1.5" max="1.5"></meter></label>
    </section>
  </body>
</html>
```

[`find.ts`](../examples/javascript/web/find.ts) looks an element up and checks its type. A page reaches
a robot through `rlmesh-gateway`. It cannot reach an environment, because a browser has no raw TCP.

`mise run demo:web` starts the robot, the gateway and three pages: this one, one that
[drives the arm](../examples/javascript/web/teleop/main.ts), and the same
[in React](../examples/javascript/web/react/main.tsx). [Robots in a page](docs/browser.md) has the rest.

## When something goes wrong

What your own functions throw comes back from `run` as it was. A wrong value is a `TypeError` or a
`RangeError` that names it, such as `observation.flag has 2 numbers, not 1`. Everything else is an
`RLMeshError`, and its `code` says what happened:

| Code                   | Meaning                                                                |
| ---------------------- | ---------------------------------------------------------------------- |
| `UNREACHABLE`          | Nothing answers at that address                                        |
| `ENVIRONMENT`, `MODEL` | The code at the other address threw. The message has its error         |
| `ADAPTER`              | The environment has no value with a role that the model's `spec` needs |
| `INTERRUPTED`          | You pressed Ctrl-C                                                     |

Ctrl-C closes what is open, makes every moving part safe, and ends the process. A program that listens
for `SIGINT` keeps that for itself.

## Build from source

You need the tools in [`mise.toml`](../mise.toml), which `mise install` gets.

```sh
mise run build:javascript          # the package, into javascript/dist
mise run build:javascript:native   # the addon for this machine, beside it
cd examples/javascript
npm install                        # links the package as `rlmesh`
node cart/serve.ts                 # and in another terminal: node cart/run.ts
```

Node 24 runs TypeScript and `await using` as they are. On Node 22, compile first, and call `close()`
yourself.
