// Environments and models in JavaScript, over the real addon, alone and against Python's
// (`mise run test:javascript:native`).
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import { inspect } from "node:util";

const REPO = new URL("../../../", import.meta.url).pathname;
const DIST = new URL("../../dist/node.js", import.meta.url).href;
const dir = mkdtempSync(join(tmpdir(), "rlmesh-evaluation-"));
after(() => rmSync(dir, { recursive: true, force: true }));
process.env.RLMESH_STATE_DIR = dir;
const { defineEnv, defineModel, defineRobot, RLMeshError, run, serve, spaces } = await import(DIST);

const FREE = "127.0.0.1:0/it";
/** A program that does not end fails its test, and does not hang it. */
const LIMIT = { timeout: 60_000 };
const never = new Promise(() => {});
const POINT = {
  observationSpace: { at: spaces.box(-1e6, 1e6, [2], { role: "proprio/joint_pos" }) },
  actionSpace: spaces.box(-1, 1, [2], { role: "action/joint_vel" }),
};
const here = { observation: { at: [0, 0] } };
/** An environment that stands still, with a step of your own. */
const still = (step = () => here, more = {}) =>
  defineEnv({ ...POINT, make: () => ({ reset: () => here, step, ...more }) });
const model = (predict = () => [0, 0]) => defineModel({ ...POINT, predict });

/** `evaluate.py` with `args`: its process, and the first line it prints. */
function python(t, ...args) {
  const child = spawn(
    "uv",
    ["run", "--no-sync", "python", join(REPO, "javascript/tests/native/evaluate.py"), ...args],
    { cwd: REPO, stdio: ["ignore", "pipe", "inherit"] },
  );
  t.after(() => child.kill());
  let text = "";
  const line = new Promise((resolve) => {
    child.stdout.on("data", (data) => {
      text += data;
      if (text.includes("\n")) resolve(text.trim());
    });
    child.once("close", () => resolve(text.trim()));
  });
  return { child, line };
}
const outcome = ({ episodes }) => episodes.map((e) => [e.seed, e.steps, e.reward, e.success]);
const towards = (at) => at.map((x) => Math.max(-1, Math.min(1, -x / 2)));

test("Python steps an environment of every kind of space, and gets its error", async (t) => {
  t.mock.method(console, "error", () => {});
  const dtypes = [
    "uint8",
    "int8",
    "uint16",
    "int16",
    "uint32",
    "int32",
    "uint64",
    "int64",
    "float32",
    "float64",
  ];
  const numbers = (n) =>
    Object.fromEntries(
      dtypes.map((d) => [
        d,
        d === "int64"
          ? BigInt64Array.of(BigInt(n), 7n)
          : d === "uint64"
            ? BigUint64Array.of(BigInt(n), 7n)
            : [n, 7],
      ]),
    );
  const got = [];
  const env = defineEnv({
    observationSpace: {
      ...Object.fromEntries(dtypes.map((dtype) => [dtype, spaces.box(0, 100, [1, 2], { dtype })])),
      name: spaces.text(9),
      pick: spaces.discrete(4),
      level: spaces.box(0, 1, []),
      pair: [spaces.discrete(2), spaces.box(0, 9, [2, 2])],
    },
    actionSpace: spaces.box(-1, 1, [2, 1], { dtype: "float64" }),
    make: () => ({
      reset: ({ seed }) => ({
        observation: {
          ...numbers(seed),
          name: "élan",
          pick: 3,
          level: [0.5],
          pair: [1, [5, 6, 7, 8]],
        },
      }),
      async step(action) {
        got.push(action);
        if (action[0] < 0) throw new RangeError("no way back");
        return {
          observation: { ...numbers(5), name: "", pick: 0, level: [1], pair: [0, [6, 6, 6, 6]] },
          reward: 0.5,
          truncated: true,
          info: { success: false, note: "x", list: [1, 2.5] },
        };
      },
    }),
  });
  await using server = await serve(env, FREE);
  const [first, second, reward, terminated, truncated, info, failure] = JSON.parse(
    await python(t, "step", server.address).line,
  );
  for (const dtype of dtypes)
    assert.deepEqual(
      [first[dtype], second[dtype]],
      [
        [dtype, [1, 2], [[4, 7]]],
        [dtype, [1, 2], [[5, 7]]],
      ],
    );
  assert.deepEqual(
    [first.name, first.pick, first.level, first.pair],
    [
      "élan",
      3,
      ["float32", [], 0.5],
      [
        1,
        [
          "float32",
          [2, 2],
          [
            [5, 6],
            [7, 8],
          ],
        ],
      ],
    ],
  );
  assert.deepEqual(
    [reward, terminated, truncated, info],
    [0.5, false, true, { success: false, note: "x", list: [1, 2.5] }],
  );
  assert.deepEqual(got, [Float64Array.of(1, 1), Float64Array.of(-1, -1)]);
  assert.equal(failure[0], "ValueError");
  assert.match(failure[1], /no way back/);
});

test("a model in JavaScript does on a Python environment what the same one in Python does", async (t) => {
  const there = python(t, "serve", FREE);
  const address = await there.line;
  const spaced = defineModel({
    observationSpace: { at: spaces.box(-100, 100, [2]) },
    actionSpace: spaces.box(-1, 1, [2]),
    predict: ({ at }) => towards(at),
  });
  const meant = defineModel({
    spec: {
      input: { role: "proprio/joint_pos", dim: 2 },
      output: { role: "action/joint_vel", dim: 2 },
    },
    predict: async (at) => towards(at),
  });
  const seeds = [3, 5, 8];
  const theirs = JSON.parse(await python(t, "run", address).line);
  assert.equal(theirs.length, 3);
  const images = [];
  const onStep = ({ step, read }) => void images.push([step, read("image/primary")]);
  assert.deepEqual(outcome(await run(spaced, address, { seeds, hooks: { onStep } })), theirs);
  assert.deepEqual(outcome(await run(meant, address, { seeds })), theirs);
  for (const [step, image] of images)
    assert.deepEqual(image, {
      height: 2,
      width: 3,
      data: Uint8Array.from({ length: 18 }, (_, i) => i + step),
    });
  await using server = await serve(meant, FREE);
  assert.deepEqual(
    JSON.parse(await python(t, "ask", server.address).line),
    theirs,
    "and served to a run in Python",
  );
});

test("what your code throws comes back as it was, from a step, a predict or a hook", async () => {
  const slip = new (class Slip extends Error {})("the wheel slipped");
  const thrower = () => {
    throw slip;
  };
  for (const [mind, env, hooks] of [
    [model(), still(thrower)],
    [model(thrower), still()],
    [model(), still(), { onStep: thrower }],
  ])
    await assert.rejects(run(mind, env, { hooks }), (e) => e === slip);
});

test("an error across an address says whose it is", async (t) => {
  const shown = t.mock.method(console, "error", () => {});
  const slip = () => {
    throw new Error("the wheel slipped");
  };
  await using env = await serve(still(slip), FREE);
  await assert.rejects(
    run(model(), env.address),
    (e) =>
      e instanceof RLMeshError && e.code === "ENVIRONMENT" && /the wheel slipped/.test(e.message),
  );
  await using mind = await serve(model(slip), FREE);
  await assert.rejects(run(mind.address, still()), { code: "MODEL", message: /the wheel slipped/ });
  assert.equal(shown.mock.callCount(), 2, "and the side that threw shows where");
});

test("a value that does not fit is refused by name", async () => {
  const answers = {
    "observation.at has 1 numbers, not 2": { at: [1] },
    "observation.at is missing, and takes a list of numbers": {},
    "observation has up, which is 1, and takes only at": { at: [0, 0], up: 1 },
    "observation.at[1] is missing, and takes a number": { at: [0, undefined] },
    "observation.at[1] is NaN": { at: [0, NaN] },
  };
  for (const [message, observation] of Object.entries(answers))
    await assert.rejects(
      run(
        model(),
        still(() => ({ observation })),
      ),
      { message },
    );
  await assert.rejects(
    run(
      model(() => "left"),
      still(),
    ),
    { name: "TypeError", message: 'action is "left", and takes a list of numbers' },
  );
  const other = (space, name = "at") =>
    defineModel({
      observationSpace: { [name]: space },
      actionSpace: POINT.actionSpace,
      predict: () => [0, 0],
    });
  await assert.rejects(run(other(spaces.box(0, 1, [3])), still()), {
    name: "RangeError",
    message:
      /^observationSpace\.at is Box\(.*\(2,\).* in the environment, and Box\(.*\(3,\).* in the model$/,
  });
  await assert.rejects(run(other(spaces.box(0, 1, [2]), "up"), still()), {
    message: "observationSpace.up is not in the environment",
  });
  assert.throws(
    () => defineModel({ predict: () => 0 }),
    /a spec, or an observationSpace and an actionSpace/,
  );
  await assert.rejects(
    run(model(), still(), { seeds: [1], episodes: 2 }),
    /episodes is 2, and there are 1 seeds/,
  );
  await assert.rejects(
    run(model(), still(), { clock: { replanEvery: 2 } }),
    /replanEvery is 2, and the model answers 1 at a time/,
  );
  await assert.rejects(
    run(defineModel({ ...POINT, chunk: 3, predict: () => [[0, 0]] }), still()),
    /a list of 3 actions/,
  );
});

test("a number outside its bounds goes through with a warning, unless the policy is strict", async (t) => {
  const far = still(() => ({ observation: { at: [2e6, 0] } }));
  const infos = [];
  const hooks = { onStep: ({ info }) => void infos.push(info["rlmesh.conformance.warning"]) };
  await run(
    model(() => [5, 0]),
    far,
    { maxEpisodeSteps: 2, hooks },
  );
  assert.deepEqual(
    infos.map((warnings) => warnings?.map(({ kind, path }) => [kind, path])),
    [
      [
        ["action", "$"],
        ["observation", "$.at"],
      ],
      undefined,
    ],
  );
  process.env.RLMESH_VALIDATION_POLICY = "strict";
  t.after(() => delete process.env.RLMESH_VALIDATION_POLICY);
  await assert.rejects(
    run(
      model(() => [5, 0]),
      still(),
    ),
    { code: "ENVIRONMENT", message: /INVALID_ACTION.*out of bounds/ },
  );
  await assert.rejects(run(model(), far), {
    code: "ENVIRONMENT",
    message: /\$\.at: .*out of bounds/,
  });
});

test("an action of several named parts reaches a model by role, and comes back by name", async () => {
  const got = [];
  const actionSpace = {
    move: spaces.box(-1, 1, [2], { role: "action/joint_vel" }),
    hand: { grip: spaces.box(0, 1, [1], { role: "action/gripper" }) },
  };
  const env = defineEnv({
    observationSpace: POINT.observationSpace,
    actionSpace,
    make: () => ({
      reset: () => here,
      step: (action) => (got.push(action), { ...here, truncated: true }),
    }),
  });
  const byRole = defineModel({
    spec: {
      input: { role: "proprio/joint_pos", dim: 2 },
      output: {
        grip: { role: "action/gripper", dim: 1, range: [-1, 1] },
        move: { role: "action/joint_vel", dim: 2 },
      },
    },
    predict: () => ({ grip: [1], move: [0.5, -0.5] }),
  });
  const bySpaces = defineModel({
    observationSpace: POINT.observationSpace,
    actionSpace,
    predict: () => ({ move: [0.25, 0], hand: { grip: [0.5] } }),
  });
  const seen = [];
  const hooks = { onStep: ({ action }) => void seen.push(action) };
  await using server = await serve(env, FREE);
  for (const target of [env, server.address]) {
    await run(byRole, target);
    await run(bySpaces, target, { hooks });
  }
  const once = [
    { move: Float32Array.of(0.5, -0.5), hand: { grip: Float32Array.of(1) } },
    { move: Float32Array.of(0.25, 0), hand: { grip: Float32Array.of(0.5) } },
  ];
  assert.deepEqual(got, [...once, ...once]);
  assert.deepEqual(seen, [once[1], once[1]]);
  const half = { ...actionSpace, hand: { grip: spaces.box(0, 1, [1]) } };
  await assert.rejects(
    serve({ ...env, actionSpace: half }),
    /every part of it needs one, and has to be a box/,
  );
  await assert.rejects(
    serve({ ...env, actionSpace: spaces.discrete(2) }),
    /the action needs them too/,
  );
});

test("episodes come back in the order of their seeds, whichever copy was first", async () => {
  const space = { observationSpace: spaces.box(0, 100, [1]), actionSpace: spaces.discrete(2) };
  const env = defineEnv({
    ...space,
    make() {
      let left = 0;
      return {
        reset: ({ seed }) => ((left = seed), { observation: [0] }),
        step: () => ({ observation: [0], truncated: --left === 0 }),
      };
    },
  });
  await using server = await serve(env, FREE, { numEnvs: 4 });
  const seeds = [9, 3, 7, 1, 8, 2];
  const { episodes } = await run(defineModel({ ...space, predict: () => 0 }), server.address, {
    seeds,
  });
  assert.deepEqual(
    episodes.map((e) => [e.index, e.seed, e.steps]),
    seeds.map((seed, i) => [i, seed, seed]),
  );
});

test("an aborted run rejects with the reason, whatever it was waiting for", async () => {
  for (const [mind, env] of [
    [model(), still()],
    [model(() => never), still()],
    [model(), still(() => never)],
  ]) {
    const stop = new AbortController();
    const ran = run(mind, env, { signal: stop.signal });
    setImmediate(() => stop.abort("enough"));
    await assert.rejects(ran, (reason) => reason === "enough");
  }
  await assert.rejects(
    run(model(), still(), { signal: AbortSignal.abort("before") }),
    (reason) => reason === "before",
  );
});

test("a choice is one whatever integers the environment keeps it in", async (t) => {
  const address = await python(t, "choose", FREE).line;
  const repeat = defineModel({
    observationSpace: { which: spaces.discrete(5) },
    actionSpace: spaces.discrete(5),
    predict: ({ which }) => which,
  });
  const { episodes } = await run(repeat, address, { seeds: [3], maxEpisodeSteps: 7 });
  assert.deepEqual([episodes[0].steps, episodes[0].reward], [7, 7]);
});

test("an action that is a list keeps the shape of the box in it, alone and in a chunk", async () => {
  const space = {
    observationSpace: spaces.box(0, 1, [1]),
    actionSpace: [spaces.discrete(3), spaces.box(-9, 9, [2, 3])],
  };
  const got = [];
  const env = defineEnv({
    ...space,
    make: () => ({
      reset: () => ({ observation: [0] }),
      step([pick, arm]) {
        got.push([pick, ...arm]);
        return { observation: [0], truncated: got.length % 2 === 0 };
      },
    }),
  });
  const action = [2, [1, 2, 3, 4, 5, 6]];
  await run(defineModel({ ...space, predict: () => action }), env);
  await run(defineModel({ ...space, chunk: 2, predict: () => [action, action] }), env);
  assert.deepEqual(got, Array(4).fill([2, 1, 2, 3, 4, 5, 6]));
});

test("a server whose step never settles still closes, and closes its environment once", async () => {
  let closed = 0;
  let stepping;
  const reached = new Promise((resolve) => (stepping = resolve));
  const server = await serve(
    still(() => (stepping(), never), { close: () => void closed++ }),
    FREE,
  );
  const ran = assert.rejects(run(model(), server.address), { code: "DISCONNECTED" });
  await reached;
  await server.close();
  await ran;
  await server.closed;
  assert.equal(closed, 1);
});

test("a step that closes its server is its environment's last, also within a chunk", async () => {
  const calls = [];
  const step = () => (calls.push("step"), void server.close(), here);
  const server = await serve(still(step, { close: () => void calls.push("close") }), FREE);
  const mind = defineModel({ ...POINT, chunk: 4, predict: () => Array(4).fill([0, 0]) });
  await assert.rejects(run(mind, server.address, { maxEpisodeSteps: 8 }), {
    code: "DISCONNECTED",
  });
  await server.closed;
  assert.deepEqual(calls, ["step", "close"]);
});

test("an environment's own error stays its own, also when it speaks of a server that went away", async (t) => {
  t.mock.method(console, "error", () => {});
  const step = () => {
    throw new Error("the arm's env went away before it answered");
  };
  await using server = await serve(still(step), FREE);
  await assert.rejects(run(model(), server.address), { code: "ENVIRONMENT" });
});

test("a reset that closes its server is the last of every copy, and the run says so", async () => {
  let server;
  let resets = 0;
  const reset = () => (resets++, void server.close(), here);
  server = await serve(still(undefined, { reset }), FREE, { numEnvs: 3 });
  await assert.rejects(run(model(), server.address, { episodes: 3 }), { code: "DISCONNECTED" });
  await server.closed;
  assert.equal(resets, 1);
});

test("a served environment's key is in its address, never in what inspecting shows", async () => {
  await using server = await serve(still(), FREE);
  const key = server.address.split("#")[1].split("/")[0];
  assert.ok(key.length > 52 && !inspect(server).includes(key));
});

test("8 copies have their own state, and an async model is asked for several at once", async () => {
  const space = { observationSpace: spaces.box(0, 100, [1]), actionSpace: spaces.discrete(9) };
  let copies = 0;
  const env = defineEnv({
    ...space,
    make() {
      const copy = copies++;
      let steps = 0;
      return {
        reset: () => ((steps = 0), { observation: [copy] }),
        step: (action) => ({ observation: [copy], reward: action, truncated: ++steps === 5 }),
      };
    },
  });
  let [asked, most] = [0, 0];
  const ended = new Set();
  const mind = defineModel({
    ...space,
    onEpisodeEnd: ({ id }) => void ended.add(id),
    async predict([copy]) {
      most = Math.max(most, ++asked);
      await new Promise((resolve) => setImmediate(resolve));
      asked--;
      return copy;
    },
  });
  await using server = await serve(env, FREE, { numEnvs: 8 });
  const { episodes, totalSteps } = await run(mind, server.address, { episodes: 8 });
  assert.deepEqual(
    episodes.map((e) => e.reward).sort((a, b) => a - b),
    [0, 5, 10, 15, 20, 25, 30, 35],
  );
  assert.equal(totalSteps, 40);
  assert.equal(ended.size, 8);
  assert.ok(most > 1, `${most} at once`);
});

test("a chunk is played as far as the clock says, and hooks end an episode and a run", async () => {
  let asked = 0;
  const mind = defineModel({
    ...POINT,
    chunk: 4,
    predict: (_, episode) => (assert.equal(episode.asked, asked++), Array(4).fill([0, 0])),
  });
  const { clock } = await run(mind, still(), { maxEpisodeSteps: 8, clock: { replanEvery: 4 } });
  assert.equal(asked, 2);
  assert.match(clock, /replan every 4 ticks; model chunk 4/);
  const seen = [];
  const result = await run(model(), still(), {
    episodes: 9,
    maxEpisodeSteps: 3,
    hooks: {
      onEpisodeStart: ({ index, endEpisode }) => index === 1 && endEpisode("skipped"),
      onStep: ({ episode, step, stopRun }) => episode === 2 && step === 1 && stopRun(),
      onEpisodeEnd: (episode) => void seen.push(episode),
    },
  });
  assert.deepEqual(
    result.episodes.map((e) => [e.steps, e.truncated, e.endReason]),
    [
      [3, true, undefined],
      [0, true, "skipped"],
      [2, true, "stopped by a run hook"],
    ],
  );
  assert.deepEqual(seen, result.episodes);
  assert.equal(result.stopReason, "stopped by a run hook");
});

test("images cross 10,000 times without being kept", async () => {
  const space = {
    observationSpace: spaces.box(0, 255, [128, 128, 3], { dtype: "uint8" }),
    actionSpace: spaces.discrete(2),
  };
  const image = new Uint8Array(128 * 128 * 3);
  const env = defineEnv({
    ...space,
    make: () => ({ reset: () => ({ observation: image }), step: () => ({ observation: image }) }),
  });
  const mind = defineModel({ ...space, predict: (seen) => seen[0] });
  await run(mind, env, { maxEpisodeSteps: 2000 });
  const before = process.memoryUsage().rss;
  await run(mind, env, { maxEpisodeSteps: 10_000 });
  const grown = (process.memoryUsage().rss - before) / 1e6;
  assert.ok(
    grown < 100,
    `the process grew by ${grown.toFixed()} MB; the images were ${(10_000 * image.length) / 1e6} MB`,
  );
});

test("a wrong option, answer or space is refused by name, before the library sees it", async () => {
  const ran = (options) => () => run(model(), still(), options);
  const stepped = (more) => () =>
    run(
      model(),
      still(() => ({ ...here, ...more })),
      { episodes: 1 },
    );
  const cases = [
    [ran({ episodes: 1.5 }), "RangeError: episodes is 1.5, and takes a whole number from 0"],
    [ran({ episodes: "3" }), 'TypeError: episodes is "3", and takes a number'],
    [ran({ seeds: [4, NaN] }), "RangeError: seeds[1] is NaN, and takes a finite number"],
    [ran({ seeds: 12 }), "TypeError: seeds is 12, and takes a list"],
    [
      ran({ maxEpisodeSteps: 1.9 }),
      "RangeError: maxEpisodeSteps is 1.9, and takes a whole number from 1",
    ],
    [
      ran({ maxSteps: 1 }),
      /^TypeError: options has maxSteps, which is 1, and takes only episodes, /,
    ],
    [ran({ hooks: { onStep: 5 } }), "TypeError: onStep is 5, and takes a function"],
    [
      ran({ clock: { latency: "soon" } }),
      /^TypeError: latency is "soon", and takes steps, or a time/,
    ],
    [ran({ clock: { latency: "100ms" } }), /^RangeError: latency is a time, .* tickHz$/],
    [
      stepped({ done: true }),
      /^TypeError: the answer of step has done, which is true, and takes only observation, reward/,
    ],
    [stepped({ reward: "1" }), 'TypeError: reward is "1", and takes a number'],
    [stepped({ reward: NaN }), "RangeError: reward is NaN, and takes a finite number"],
    [stepped({ terminated: 1 }), "TypeError: terminated is 1, and takes a boolean"],
    [stepped({ info: { at: new Date(0) } }), /^TypeError: info\.at is a Date, and takes numbers/],
    [stepped({ info: "x" }), 'TypeError: info is "x", and takes an object'],
    [
      () => run(model(), {}),
      /^TypeError: the second argument is an object, and takes an environment/,
    ],
    [
      () => run(still(), model()),
      "TypeError: the model's predict is missing, and takes a function",
    ],
    [
      () => serve({}),
      "TypeError: the first argument is an object, and takes an environment or a model",
    ],
    [
      () => serve(still(), FREE, { numEnvs: -1 }),
      "RangeError: numEnvs is -1, and takes a whole number from 1",
    ],
    [
      () => defineEnv({ ...still(), tickHz: 0 }),
      "RangeError: tickHz is 0, and takes a number above 0",
    ],
    [
      () => defineEnv({ ...still(), actionSpace: undefined }),
      /^TypeError: actionSpace is missing, and takes a space/,
    ],
    [() => spaces.discrete(0), "RangeError: n is 0, and takes a whole number from 1"],
    [() => spaces.box(1, 0, [1]), "RangeError: low is 1, above high, which is 0"],
    [
      () => spaces.box(-1, 300, [1], { dtype: "uint8" }),
      "RangeError: the range[0] is -1, which does not fit uint8",
    ],
    [() => spaces.box(0, 1, [1.5]), "RangeError: shape[0] is 1.5, and takes a whole number from 1"],
    [
      () => defineRobot({ name: "a", parts: { w: { kind: "value", hz: 0 } } }),
      "RangeError: w.hz is 0, and takes a number above 0",
    ],
  ];
  for (const [attempt, message] of cases)
    await assert.rejects(
      async () => attempt(),
      (error) => {
        assert.match(String(error), message instanceof RegExp ? message : /^/);
        if (typeof message === "string") assert.equal(String(error), message);
        return true;
      },
    );
});

test("a run without seeds says which ones it used, and they give the same run again", async () => {
  const env = defineEnv({
    ...POINT,
    make: () => ({
      reset: ({ random }) => ({ observation: { at: [random(), 0] } }),
      step: () => ({ ...here, truncated: true }),
    }),
  });
  const starts = async (options) => {
    const seen = [];
    const onStep = ({ observation }) => void seen.push(observation.at[0]);
    const { episodes } = await run(model(), env, { ...options, hooks: { onStep } });
    return { seen, seeds: episodes.map((e) => e.seed) };
  };
  const first = await starts({ episodes: 3 });
  assert.equal(new Set(first.seeds).size, 3);
  assert.deepEqual(await starts({ seeds: first.seeds }), first);
});

test("an error in the last hook of a model is not lost", async () => {
  const slip = new Error("a slip");
  const forgetful = defineModel({
    ...POINT,
    predict: () => [0, 0],
    onEpisodeEnd() {
      throw slip;
    },
  });
  await assert.rejects(run(forgetful, still(), { maxEpisodeSteps: 2 }), (e) => e === slip);
});

test("a close that throws is shown, and takes no result with it", async (t) => {
  const shown = t.mock.method(console, "error", () => {});
  const slip = new Error("the simulator is gone already");
  const env = still(undefined, {
    close() {
      throw slip;
    },
  });
  assert.equal((await run(model(), env, { maxEpisodeSteps: 2 })).totalSteps, 2);
  assert.deepEqual(shown.mock.calls[0].arguments, [slip]);
});

test("endEpisode after its hook has returned says that it does nothing", async () => {
  let late;
  await run(model(), still(), {
    maxEpisodeSteps: 2,
    hooks: { onStep: ({ endEpisode }) => void (late = endEpisode) },
  });
  assert.throws(() => late("too late"), /endEpisode was called after its hook had returned/);
});

test(
  "a gripper that is always open is warned of once, in a run and where its model is served",
  LIMIT,
  async (t) => {
    const grippers = (
      threshold,
    ) => `import { defineEnv, defineModel, run, serve, spaces } from ${JSON.stringify(DIST)};
    const o = { observation: [0] };
    const env = defineEnv({
      observationSpace: spaces.box(0, 1, [1], { role: "proprio/gripper" }),
      actionSpace: spaces.box(0, 1, [1], { role: "action/gripper", range: [0, 1] }),
      make: () => ({ reset: () => o, step: () => ({ ...o, truncated: true }) }),
    });
    const model = defineModel({
      spec: {
        input: { role: "proprio/gripper", dim: 1 },
        output: { role: "action/gripper", dim: 1, range: [-1, 1], binary: true, threshold: ${threshold} },
      },
      predict: () => [1],
    });`;
    /** What a program prints on its two streams. */
    const printed = async (program, env = {}) => {
      const child = spawn(process.execPath, ["--input-type=module", "-e", program], {
        env: { ...process.env, ...env },
        stdio: ["pipe", "pipe", "pipe"],
      });
      t.after(() => child.kill("SIGKILL"));
      let [out, errors] = ["", ""];
      child.stdout.on("data", (text) => (out += text));
      child.stderr.on("data", (text) => (errors += text));
      await once(child, "close");
      return { out, errors, warnings: errors.match(/RLMeshWarning: .*/g) ?? [] };
    };
    const twice = `for (const seeds of [[1], [2]]) {
      const { advisories } = await run(TARGET, env, { seeds });
      console.log(JSON.stringify(advisories));
    }`;
    const stuck =
      /its binary split is at 0, at the edge of its range \(0, 1\), so the command is always open; set the model's threshold to 0.5/;

    const here = await printed(grippers(0) + twice.replace("TARGET", "model"));
    const advisories = here.out
      .trim()
      .split("\n")
      .map((line) => JSON.parse(line));
    assert.deepEqual(advisories[0], advisories[1]);
    assert.equal(advisories[0].length, 1);
    assert.equal(advisories[0][0].severity, "caution");
    assert.match(advisories[0][0].message, stuck);
    assert.deepEqual(here.warnings, [`RLMeshWarning: ${advisories[0][0].message}`]);

    // The server ends with its last run, so that what it printed is whole.
    const server = `${grippers(0)}
    const server = await serve(model, ${JSON.stringify(FREE)});
    console.log(server.address);
    process.stdin.once("data", () => server.close().then(() => process.exit()));`;
    const child = spawn(process.execPath, ["--input-type=module", "-e", server]);
    t.after(() => child.kill("SIGKILL"));
    let errors = "";
    child.stderr.on("data", (text) => (errors += text));
    const address = String((await once(child.stdout, "data"))[0]).trim();
    const there = await printed(grippers(0) + twice.replace("TARGET", "process.env.MODEL"), {
      MODEL: address,
    });
    child.stdin.write("\n");
    await once(child, "close");
    assert.deepEqual(
      [there.out, there.warnings],
      [here.out, here.warnings],
      "a run hears of a model served elsewhere",
    );
    assert.deepEqual(errors.match(/RLMeshWarning: .*/g), here.warnings, "and so does the server");

    const fine = await printed(grippers(0.5) + twice.replace("TARGET", "model"));
    assert.deepEqual([fine.out, fine.errors], ["[]\n[]\n", ""]);

    const typo = `{ ...env, observationSpace: spaces.box(0, 1, [1], { role: "proprio/jointpos" }) }`;
    const odd = await printed(`${grippers(0.5)} await (await serve(${typo})).close();`);
    assert.match(odd.warnings[0], /role "proprio\/jointpos" is not in the role registry/);
    assert.ok(odd.warnings.length === 1 && !odd.errors.includes("UserWarning"), odd.errors);
  },
);

test("reading a role that is not there has a code", async () => {
  const bare = { observationSpace: spaces.box(0, 1, [1]), actionSpace: spaces.box(0, 1, [1]) };
  const o = { observation: [0] };
  const env = defineEnv({ ...bare, make: () => ({ reset: () => o, step: () => o }) });
  const hooks = { onStep: ({ read }) => read("image/primary") };
  await assert.rejects(run(defineModel({ ...bare, predict: () => [0] }), env, { hooks }), {
    code: "ADAPTER",
    message: /^the env publishes no adapter tags/,
  });
});

test("an abort ends a run and a serve that are still being set up, and closes what they made", async () => {
  for (const start of [
    (env, signal) => run(model(), env, { signal }),
    (env, signal) => serve(env, FREE, { signal }),
  ]) {
    const stop = new AbortController();
    let made;
    let closed;
    const isClosed = new Promise((resolve) => (closed = resolve));
    const env = { ...still(), make: () => new Promise((resolve) => (made = resolve)) };
    const starting = assert.rejects(start(env, stop.signal), (reason) => reason === "enough");
    stop.abort("enough");
    await starting;
    made({ reset: () => here, step: () => here, close: closed });
    await isClosed;
  }
});

test("a server that cannot start closes the copies it made", async () => {
  let closed = 0;
  const env = still(undefined, { close: () => void closed++ });
  await assert.rejects(serve(env, "not an address/x/y/z", { numEnvs: 3 }));
  assert.equal(closed, 3);
});

test("a served model's address has the key that another machine needs", async () => {
  await using server = await serve(model(), FREE);
  assert.match(server.address, /^127\.0\.0\.1:\d+#[a-z2-7.]{52,}\/it$/);
  assert.equal((await run(server.address, still(), { maxEpisodeSteps: 2 })).totalSteps, 2);
});

/** A program that prints `up` and then waits, sent Ctrl-C: how it ended, and what it printed. */
async function interrupted(t, body) {
  const program = `import { defineEnv, defineModel, run, serve, spaces } from ${JSON.stringify(DIST)};
    const never = new Promise(() => {});
    const S = { observationSpace: spaces.box(-1, 1, [1]), actionSpace: spaces.box(-1, 1, [1]) };
    const o = { observation: [0] };
    let up = () => { console.log('up'); up = () => {}; };
    const env = (step) => defineEnv({ ...S, make: () => ({ reset: () => o, step: () => (up(), step()), close: () => console.log('env closed') }) });
    const model = (predict) => defineModel({ ...S, predict });
    ${body}`;
  const child = spawn(process.execPath, ["--input-type=module", "-e", program], {
    stdio: ["ignore", "pipe", "pipe"],
  });
  t.after(() => child.kill("SIGKILL"));
  let text = "";
  let errors = "";
  child.stderr.on("data", (data) => (errors += data));
  await new Promise((resolve) =>
    child.stdout.on("data", (data) => {
      text += data;
      if (text.includes("up")) resolve();
    }),
  );
  child.kill("SIGINT");
  const [code, signal] = await once(child, "close");
  return {
    ended: signal === "SIGINT" ? 130 : code,
    lines: text.trim().split("\n").slice(1),
    errors,
  };
}

test("Ctrl-C closes what is open and ends the program, wherever it was", LIMIT, async (t) => {
  const stopped = (lines) => ({ ended: 130, lines, errors: "" });
  assert.deepEqual(
    await interrupted(t, `await serve(env(() => o), '${FREE}'); up();`),
    stopped(["env closed"]),
  );
  assert.deepEqual(
    await interrupted(t, 'await run(model(() => [0]), env(() => o)); console.log("went on")'),
    stopped(["env closed"]),
  );
  assert.deepEqual(
    await interrupted(t, 'await run(model(() => [0]), env(() => never)); console.log("went on")'),
    stopped(["env closed"]),
  );
  assert.deepEqual(
    await interrupted(
      t,
      'await run(model(() => (up(), never)), env(() => o)); console.log("went on")',
    ),
    stopped(["env closed"]),
  );
  assert.deepEqual(
    await interrupted(t, "await run(model(() => [0]), { ...env(), make: () => (up(), never) });"),
    stopped([]),
  );
  assert.deepEqual(
    await interrupted(t, 'up(); await run(model(() => [0]), "127.0.0.1:1/nobody");'),
    stopped([]),
  );
  assert.deepEqual(
    await interrupted(
      t,
      'try { await run(model(() => [0]), env(() => o)); } finally { console.log("finally"); }',
    ),
    stopped(["env closed", "finally"]),
  );
});

test("a program with a Ctrl-C of its own keeps it", LIMIT, async (t) => {
  assert.deepEqual(
    await interrupted(
      t,
      `process.on('SIGINT', () => { console.log('mine'); process.exit(7); }); await serve(env(() => o), '${FREE}'); up();`,
    ),
    { ended: 7, lines: ["mine"], errors: "" },
  );
});

test("the addon leaves Ctrl-C to Node, also while a run waits", LIMIT, async (t) => {
  // The addon alone, without the package's listener. Were the library to take the signal, it would end
  // the run, and the program would go on.
  const file =
    process.env.RLMESH_NATIVE ??
    new URL(`../../dist/rlmesh.${process.platform}-${process.arch}.node`, import.meta.url).pathname;
  const program = `const { runModel, NativeStop } = require(${JSON.stringify(file)});
    const space = JSON.stringify({ kind: "box", shape: [1], dtype: "float32", details: { bounds_kind: "uniform", low: -1, high: 1 } });
    const spaces = { observationSpace: space, actionSpace: space };
    const answer = async () => ({ value: { observation: Float32Array.of(0), info: {} } });
    const env = { copies: 1, ...spaces, reset: answer, step: answer, close: async () => ({ value: undefined }) };
    const model = { ...spaces, predict: () => { console.log("up"); return new Promise(() => {}); } };
    runModel(model, env, { seeds: [0] }, undefined, new NativeStop()).catch(() => console.log("the library ended the run"));
    setInterval(() => {}, 1000);`;
  const child = spawn(process.execPath, ["-e", program], { stdio: ["ignore", "pipe", "inherit"] });
  t.after(() => child.kill("SIGKILL"));
  let output = "";
  await new Promise((resolve) => child.stdout.on("data", (text) => ((output += text), resolve())));
  child.kill("SIGINT");
  const [, signal] = await once(child, "close");
  assert.deepEqual([signal, output], ["SIGINT", "up\n"]);
});
