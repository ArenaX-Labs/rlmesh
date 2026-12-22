# Environments and models in Node

Serve an environment, run a model against one, and choose how the run goes. The
[README](../README.md) has the programs. This page has the options.

## Spaces

| Space                                   | Options                                               | Received as                             |
| --------------------------------------- | ----------------------------------------------------- | --------------------------------------- |
| `spaces.box(low, high, shape, options)` | `dtype`, and what it [means](#say-what-a-value-means) | A typed array, flat, in row-major order |
| `spaces.discrete(n, options)`           | `role`                                                | A number                                |
| `spaces.text(maxLength, options)`       | `role`                                                | A string                                |
| An object of spaces, or a list of them  |                                                       | An object, or an array                  |

A box takes an array of numbers or a typed array of its `dtype`. A number that an integer `dtype`
cannot hold is a `RangeError`. It is never rounded or wrapped. The README says what happens to
[a value outside its space](../README.md#serve-an-environment). `int64` and `uint64` take and give
`BigInt64Array` and `BigUint64Array`.

The compiler knows the length of a box with one axis, up to 16. It cannot know the length of an array
you return, so that is checked when it arrives.

## Say what a value means

A role lets a model find a value under any name. The rest depends on the kind of role:

| Role                                                          | Numbers           | More options                                                                                                                   |
| ------------------------------------------------------------- | ----------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| `image/primary`, `image/secondary`, `image/wrist`             | an image          | `layout`, `upsideDown`, `part`                                                                                                 |
| `text/instruction`                                            | a string          |                                                                                                                                |
| `proprio/joint_pos`, `proprio/joint_vel`, `proprio/gripper`   | any               | `range`, `frame`, `provenance`, `part`, `labels`, `polarity`                                                                   |
| `proprio/eef_pos`, `proprio/base_ang_vel`, `command/base_vel` | 3                 | the same                                                                                                                       |
| `proprio/eef_wrench`                                          | 6                 | the same                                                                                                                       |
| `proprio/eef_rot`, `proprio/base_rot`                         | by its `encoding` | the same, and `encoding`                                                                                                       |
| `action/joint_pos`, `action/joint_vel`, `action/gripper`      | any               | `range`, `frame`, `part`, `labels`, `polarity`, `reference`, `unit`, `binary`, `scale`, `offset`, `invert`, `clip`, `optional` |
| `action/eef_pos`, `action/delta_eef_pos`                      | 3                 | the same                                                                                                                       |
| `action/eef_rot`, `action/delta_eef_rot`                      | by its `encoding` | the same, and `encoding`                                                                                                       |
| `x/` and a name of yours                                      | any               | those of a state, an image or an action                                                                                        |

An `encoding` is `quat_xyzw`, `quat_wxyz`, `axis_angle`, `rot6d`, `rot6d_rowmajor`, `euler_xyz` or
`gravity_xyz`. `part` is a body part, such as `left_arm`, for a robot that has two of something. The
[tags reference](../../docs/specs/env_tags.v1.md) explains every option.

An `x/` role on a box with three axes is an image. On any other box it is a state.

An action with several parts is an object of boxes, each with its role. When an environment already has one array for
all of them, list its `parts` in order. A `dim` is needed only where the role does not fix it:

```ts
const actionSpace = spaces.box(-1, 1, [7], {
  parts: [
    { role: "action/delta_eef_pos", unit: 0.05 },
    { role: "action/delta_eef_rot", encoding: "axis_angle" },
    { role: "action/gripper", dim: 1, binary: true },
  ],
  clip: [-1, 1],
});
```

Either way, a model in another language sees one array with the parts in this order. An observation's box can have
`parts` too.

## What a model reads and writes

`spec.input` is one input, or an object of them. `predict` receives the same shape.

| Input                                                                | `predict` receives                           |
| -------------------------------------------------------------------- | -------------------------------------------- |
| `{ role: "image/primary", height: 224, width: 224 }`                 | A `Uint8Array`, or the array of its `dtype`  |
| `{ role: "proprio/joint_pos", dim: 7 }`                              | A `Float32Array`                             |
| `[{ role: "proprio/eef_pos" }, { role: "proprio/gripper", dim: 1 }]` | One `Float32Array` that joins them, in order |
| `{ role: "text/instruction" }`                                       | A string                                     |

An image can also have `normalize`, `fit`, `allowUpscale`, `resample` and `stack`. `spec.output` is one
action, an object of them, or `parts` that share an array. `predict` answers in the same shape.

An image or a text with an `x/` role needs its `type`, such as `{ type: "image", role: "x/goal" }`.

`predict(observation, episode)` gets the episode's `id` and `seed`, and how often it was `asked` in it
before. A model that remembers something for an episode keys it by `id`, and forgets it in `onEpisodeEnd`.

## Run

`run(model, environment, options)` resolves with the result. Each side is one of your program, or the
address of a served one.

| Option              | Meaning                                                                                       |
| ------------------- | --------------------------------------------------------------------------------------------- |
| `episodes`, `seeds` | How many episodes, and their seeds. Default: one episode, or one for each seed. Random seeds  |
| `maxEpisodeSteps`   | Ends an episode after this many steps                                                         |
| `clock.replanEvery` | How many actions of a `chunk` to play before asking again. Default: 1                         |
| `clock.latency`     | How late each answer is. The model decides from an older observation, as if it took that long |
| `instruction`       | What to tell a model that reads `text/instruction`, in place of the environment's words       |
| `hooks`             | Functions called as the run goes                                                              |
| `signal`            | An `AbortSignal` that ends the run, which then rejects with its reason                        |

`replanEvery` and `latency` count steps. They also take a time, such as `"100ms"`, when the
environment has a `tickHz`.

A late chunk starts with the action meant for the step it starts on, because the chunk before it
played the steps the model took. So a `chunk` needs `latency` more actions than `replanEvery`, and a
shorter one is refused. A model without a `chunk` has no later action, so its one action plays late.

| Hook                      | Gets                                                                                                                                           |
| ------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `onEpisodeStart(episode)` | `index`, `seed`, and the two functions below                                                                                                   |
| `onStep(step)`            | `episode`, `step`, `observation`, `action`, `reward`, `terminated`, `truncated`, `info`, `read(role)`, `endEpisode(reason)`, `stopRun(reason)` |
| `onEpisodeEnd(episode)`   | The episode's result                                                                                                                           |

The run waits for each hook. `endEpisode` and `stopRun` throw when you call them after their hook has returned. `observation`, `action` and `info` are copied when you read them, so a hook
that does not read an image costs nothing for it.

| In a result                         | Meaning                                                                                                    |
| ----------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `episodes`                          | For each one: `index`, `seed`, `steps`, `reward`, `success`, `terminated`, `truncated`, `endReason`, times |
| `meanReward`, `successRate`         | Over all episodes. `successRate` is missing when no episode reported a `success`                           |
| `totalSteps`, `stopReason`, `clock` | All steps, why a hook stopped the run, and the clock in words                                              |

A run goes on when a model and an environment fit badly, such as when a gripper would always be open. The result's
`advisories` say so, each with its `severity` (`info` or `caution`) and `message`. Each is also printed once, as a
Node warning of the type `RLMeshWarning`, when the model is fitted to the environment. A served model prints its own
where it is served. The library's other warnings, such as of a role that nobody knows, are printed the same way. `process.on("warning", …)` hears them, and `node --disable-warning=RLMeshWarning` hides them.

Episodes come in the order of their `index`, which is also the place of their seed. `onEpisodeEnd` hears of them as
they finish, and with several copies that can be in any order.

## Serve

`serve(what, address, { numEnvs, signal })` serves an environment or a model until `close()`, an abort or
Ctrl-C. Without an address it takes a free port of this machine, and `server.address` says which.

`server.address` is `host:port#key/name`. Whoever has the key can use the server, so treat the address as a
password. Programs of the same user on the same machine need no key: `127.0.0.1:5555/cart` is enough, as in the
examples. A program on another machine needs the whole address. `server.closed` settles when the server has stopped.

When your code throws, the other side gets the error's name and message. This side prints it with
its stack.

## When a copy closes

A copy's `close` is called once, when its run or its server ends for any reason, also when others could not be
made. It has 5 seconds. What it throws is printed, and the run still resolves with its result.

## What Node does not have

| In Python                                   | In Node                                                                       |
| ------------------------------------------- | ----------------------------------------------------------------------------- |
| `RemoteEnv`, to step an environment by hand | Use `run` with hooks. Train in Python                                         |
| `predict_batch`                             | Observations that wait together are asked for at once, each with its own call |
| `EnvFactory`, variants and parameters       | Publish environments from Python                                              |
| `render`, `Recorder` and `view`             | Observe an image, and write files in a hook                                   |
| Robots in real time from `Model.run`        | A model that drives a [robot](node.md) runs in Python                         |
