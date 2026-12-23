// `control` over a scripted addon: what the hardware is told, whatever ends it.
import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import { RLMeshError } from "../src/error.js";
import { defineRobot } from "../src/parts.js";
import { connectRobot as connect, type ConnectedRobot } from "../src/robot.js";

type Due =
  | {
      path: string;
      value?: { name: string; dtype: string; data: Uint8Array }[];
      safe?: string;
      handoverFrom?: string;
    }
  | Error
  | null;
/** What `due` answers next for each part, what happened, and what to do when a part has no more answers. */
interface Script {
  dues: Record<string, Due[]>;
  log: string[];
  /** What an e-stop still has to make safe, and what `control` said of each `safe`. */
  standing: string[];
  said: [path: string, worked: boolean][];
  done(path: string): void;
}
const script: Script = ((globalThis as any).script = {
  dues: {},
  log: [],
  standing: [],
  said: [],
  done: () => {},
});
// The scripted loop has no pace, so a test that never ends would spin for ever.
setTimeout(() => process.exit(1), 60_000).unref();
const dir = mkdtempSync(join(tmpdir(), "rlmesh-control-"));
after(() => rmSync(dir, { recursive: true, force: true }));
process.env.RLMESH_NATIVE = join(dir, "addon.cjs");
writeFileSync(
  process.env.RLMESH_NATIVE,
  `const { script } = globalThis;
const field = { name: 'pos', dtype: 'float32', elements: 1 };
module.exports = {
  version: () => 'test',
  onAdvice: () => {},
  NativeRate: class { sleep() { return new Promise((r) => setImmediate(r)); } },
  connectRobot: async (address, name, parts) => ({
    fields: Object.fromEntries(Object.keys(JSON.parse(parts)).map((path) => [path, [field]])),
    publish: (path, [bytes]) => script.log.push(path + ' reads ' + new Float32Array(bytes.slice().buffer)[0]),
    due: (path) => {
      const due = script.dues[path]?.shift();
      if (due === undefined) script.done(path);
      if (due instanceof Error) throw due;
      return due ?? null;
    },
    clearEstop: async () => { throw new Error('FORBIDDEN\\ncart-2 latched this e-stop'); },
    reportSafe: (reason) => script.log.push('refuses commands: ' + reason),
    handoverDone: () => script.log.push('handover done'),
    reportsSafe: () => {},
    owed: () => script.standing,
    standing: () => script.standing,
    madeSafe: (path, worked) => {
      script.said.push([path, worked]);
      if (worked) script.standing = script.standing.filter((p) => p !== path);
    },
    close: async () => script.log.push('left'),
  }),
};`,
);

const command = (path: string, x: number): Due => ({
  path,
  value: [{ name: "pos", dtype: "float32", data: new Uint8Array(Float32Array.of(x).buffer) }],
});
const wheel = {
  kind: "joints",
  count: 1,
  fields: ["pos"],
  hz: 100,
  command: "velocity",
  safe: "brake",
} as const;
const cart = defineRobot({ name: "cart", parts: { wheel } });
let robots = 0;
/**
 * A robot that is closed at the end, without which this program would go on. It has a name of its own,
 * since what an earlier one of its name could not make safe is made safe first.
 */
const connectRobot: typeof connect = async (robot) => {
  const joined = await connect({ ...robot, name: `${robot.name}-${++robots}` });
  after(() => joined.close());
  return joined;
};
const never = new Promise<never>(() => {});
const boom = () => {
  throw new Error("bus");
};

function play(dues: Record<string, Due[]>, done: (path: string) => void = () => {}) {
  Object.assign(script, { dues, done, standing: [], said: [] });
  script.log.length = 0;
}
/** Plays `dues` on a cart, and `then` once they are done. How `control` ended, and what happened. */
async function drive(
  dues: Due[],
  then: (stop: AbortController, robot: ConnectedRobot<any>) => void,
  more: { read?: () => any; command?: () => void; safe?: () => void } = {},
) {
  const stop = new AbortController();
  const robot = await connectRobot(cart);
  play({ wheel: dues }, () => then(stop, robot));
  const ended = await robot
    .control(
      {
        wheel: {
          ...(more.read && { read: more.read }),
          command: (v) => (script.log.push(`go ${v[0]}`), more.command?.()),
          safe: (behaviour) => (script.log.push(behaviour), more.safe?.()),
        },
      },
      { signal: stop.signal },
    )
    .then(
      () => "resolved",
      (e: Error) => e.message,
    );
  return { ended, log: [...script.log] };
}
const abort = (stop: AbortController) => stop.abort();

test("a moving part is braked once before control ends, whatever ends it", async () => {
  assert.deepEqual(await drive([command("wheel", 3)], abort), {
    ended: "resolved",
    log: ["go 3", "brake"],
  });
  assert.deepEqual(await drive([command("wheel", 3)], (_, robot) => void robot.close()), {
    ended: "resolved",
    log: ["go 3", "brake", "left"],
  });
  assert.deepEqual(await drive([command("wheel", 3)], abort, { command: boom }), {
    ended: "bus",
    log: ["go 3", "brake"],
  });
  const readsOnce = () => (script.log.includes("wheel reads 0") ? boom() : [0]);
  assert.deepEqual(await drive([command("wheel", 3)], () => {}, { read: readsOnce }), {
    ended: "bus",
    log: ["go 3", "wheel reads 0", "brake"],
  });
});

test("an e-stop, which names no part, brakes at once and control goes on", async () => {
  const seen = await drive(
    [
      command("wheel", 3),
      { path: "", safe: "brake" },
      { path: "", safe: "brake" },
      command("wheel", 1),
    ],
    abort,
  );
  assert.deepEqual(seen.log, ["go 3", "brake", "go 1", "brake"]);
});

test("an e-stop brakes a part that no command moved, once, and says when that worked", async () => {
  const stopped = { path: "", safe: "brake" };
  const dues = () => [null, stopped, stopped, stopped];
  const estop = (stop: AbortController) => {
    if (script.standing.length > 0 || script.said.length > 0) return stop.abort();
    script.standing = ["wheel"];
    script.dues.wheel = dues();
  };
  assert.deepEqual((await drive([], estop)).log, ["brake"]);
  assert.deepEqual(script.said, [["wheel", true]]);

  let failures = 1;
  const safe = () => (failures-- > 0 ? boom() : undefined);
  assert.deepEqual(await drive([], estop, { safe }), { ended: "bus", log: ["brake", "brake"] });
  assert.deepEqual(script.said, [
    ["wheel", false],
    ["wheel", true],
  ]);
});

test("what is due is asked for again only once the part is safe, which confirms an e-stop", async () => {
  const dues = [command("wheel", 3), { path: "wheel", safe: "brake" }];
  const more = { safe: slowBrake(() => script.log.push("still braking")) };
  const { log } = await drive(dues, (stop) => (script.log.push("asked"), stop.abort()), more);
  assert.deepEqual(log, ["go 3", "brake", "still braking", "asked"]);
});

test("a brake that fails is tried again, its error is reported, and one that keeps failing says the part may move", async () => {
  let failures = 1;
  const once = () => (failures-- > 0 ? boom() : undefined);
  assert.deepEqual(
    await drive([command("wheel", 3), { path: "wheel", safe: "brake" }], () => {}, { safe: once }),
    { ended: "bus", log: ["go 3", "brake", "brake"] },
  );
  failures = 1;
  assert.deepEqual(await drive([command("wheel", 3)], abort, { safe: once }), {
    ended: "bus",
    log: ["go 3", "brake", "brake"],
  });
  const why = "wheel may still be moving: safe failed (Error: bus)";
  assert.deepEqual(await drive([command("wheel", 3)], abort, { safe: boom }), {
    ended: why,
    log: ["go 3", "brake", "brake", "brake", `refuses commands: ${why}`],
  });
});

test("a robot whose name was taken brakes, and then control says so", async () => {
  const robot = await connectRobot(cart);
  play({
    wheel: [
      command("wheel", 3),
      { path: "wheel", safe: "brake" },
      new Error("NAME_TAKEN\nanother process joined as robot cart"),
    ],
  });
  const handler = {
    command: () => script.log.push("go"),
    safe: (behaviour: string) => script.log.push(behaviour),
  };
  await assert.rejects(
    robot.control({ wheel: handler }),
    (e) =>
      e instanceof RLMeshError &&
      e.code === "NAME_TAKEN" &&
      e.message === "another process joined as robot cart",
  );
  assert.deepEqual(script.log, ["go", "brake"]);
});

test("a refused clear says who holds the stop", async () => {
  const robot = await connectRobot(cart);
  await assert.rejects(robot.clearEstop(), {
    name: "RLMeshError",
    code: "FORBIDDEN",
    message: "cart-2 latched this e-stop",
  });
});

test("close brakes at once, waits for a command in flight, and brakes after it", async () => {
  const robot = await connectRobot(cart);
  play({ wheel: [command("wheel", 3)] });
  let written = () => {};
  const writing = new Promise<void>((started) => {
    void robot.control({
      wheel: {
        command: () => (
          started(),
          new Promise<void>((r) => (written = () => (script.log.push("written"), r())))
        ),
        safe: () => script.log.push("brake"),
      },
    });
  });
  await writing;
  await assert.rejects(
    robot.control({ wheel: { command: () => {}, safe: () => {} } }),
    /already has a control loop/,
  );
  const closed = robot.close().then(() => script.log.push("closed"));
  await new Promise((r) => setImmediate(r));
  written();
  await closed;
  assert.deepEqual(script.log, ["brake", "written", "brake", "left", "closed"]);
});

test("a slow part holds up no other, and one that never settles holds up no brake", async (t) => {
  const robot = await connectRobot(
    defineRobot({
      name: "two",
      parts: { cam: { kind: "value", hz: 10 }, arm: wheel, tool: wheel },
    }),
  );
  const stop = new AbortController();
  play(
    { arm: [], tool: [command("tool", 1), command("tool", 2), command("tool", 3)] },
    (path) => path === "tool" && stop.abort(),
  );
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const controlled = robot.control(
    {
      cam: { read: () => never },
      arm: { read: () => never, command: () => {}, safe: () => {} },
      tool: {
        command: (v) => script.log.push(`tool ${v[0]}`),
        safe: () => script.log.push("tool safe"),
      },
    },
    { signal: stop.signal },
  );
  await controlled;
  assert.deepEqual(script.log, ["tool 1", "tool 2", "tool 3", "tool safe"]);

  const stuck = new AbortController();
  play(
    { arm: [command("arm", 1)], tool: [command("tool", 1), null] },
    (path) => path === "tool" && stuck.abort(),
  );
  const ended = assert.rejects(
    robot.control(
      {
        arm: { command: () => never, safe: () => script.log.push("arm safe") },
        tool: { command: () => {}, safe: () => script.log.push("tool safe") },
      },
      { signal: stuck.signal },
    ),
    { code: "UNSAFE", message: /has not returned/ },
  );
  while (script.log.length < 2) await new Promise((r) => setImmediate(r));
  assert.deepEqual(
    script.log.sort(),
    ["arm safe", "tool safe"],
    "both at once, with a command still out",
  );
  t.mock.timers.tick(5000);
  await ended;
});

test("a brake waits for no command, and comes again after one that returns late", async () => {
  let written = () => {};
  const more = {
    command: (() => new Promise<void>((resolve) => (written = resolve))) as () => void,
    safe: () => void setImmediate(written),
  };
  // The robot goes on giving commands while one is out. They are not kept.
  const dues = [command("wheel", 3), command("wheel", 4), { path: "wheel", safe: "brake" }];
  const seen = await drive(dues, abort, more);
  assert.deepEqual(seen, { ended: "resolved", log: ["go 3", "brake", "brake"] });
});

/** A `safe` whose first call returns only after `then`, which it starts. */
function slowBrake(then: () => void) {
  let first = true;
  return (() => {
    if (!first) return;
    first = false;
    return new Promise<void>((resolve) =>
      setImmediate(() => (then(), setImmediate(() => resolve()))),
    );
  }) as () => void;
}

test("a command that returns while the brake is still out is braked after it", async () => {
  let written = () => {};
  const writing = new Promise<void>((resolve) => (written = resolve));
  const more = { command: (() => writing) as () => void, safe: slowBrake(() => written()) };
  const dues = [command("wheel", 3), { path: "wheel", safe: "brake" }];
  const seen = await drive(dues, abort, more);
  assert.deepEqual(seen, { ended: "resolved", log: ["go 3", "brake", "brake"] });
});

test("a command that fails during a brake is braked after it", async () => {
  let fail = () => {};
  const failing = new Promise<void>((_, reject) => (fail = () => reject(new Error("bus"))));
  const more = { command: (() => failing) as () => void, safe: slowBrake(() => fail()) };
  const dues = [command("wheel", 3), { path: "wheel", safe: "brake" }];
  const seen = await drive(dues, abort, more);
  assert.deepEqual(seen, { ended: "bus", log: ["go 3", "brake", "brake"] });
});

test("a safe that closes the robot is called once, and does not wait for itself", async () => {
  const robot = await connectRobot(cart);
  const stop = new AbortController();
  play({ wheel: [command("wheel", 3)] }, () => stop.abort());
  await robot.control(
    {
      wheel: {
        command: () => {},
        async safe(behaviour) {
          script.log.push(behaviour);
          await robot.close();
        },
      },
    },
    { signal: stop.signal },
  );
  assert.deepEqual(script.log, ["brake", "left"]);
});

test("a robot that ended unsafe is told to be safe once more when it closes", async () => {
  const robot = await connectRobot(cart);
  const stop = new AbortController();
  play({ wheel: [command("wheel", 3)] }, () => stop.abort());
  let broken = true;
  const handler = { command: () => {}, safe: () => (broken ? boom() : script.log.push("brake")) };
  const controlling = () => robot.control({ wheel: handler }, { signal: stop.signal });
  await assert.rejects(controlling(), { code: "UNSAFE" });
  await assert.rejects(controlling(), { code: "UNSAFE" });
  script.log.length = 0;
  broken = false;
  await robot.close();
  assert.deepEqual(script.log, ["brake", "left"]);
});

test("the next loop, of a new robot too, first makes safe what the last one could not", async () => {
  let calls = 0;
  const brake = {
    command: () => {},
    safe: () => void (script.log.push("brake"), ++calls < 5 && boom()),
  };
  const control = (robot: ConnectedRobot<any>, dues: Due[]) => {
    const stop = new AbortController();
    play({ wheel: dues }, () => (script.log.push("asked"), stop.abort()));
    return robot.control({ wheel: brake }, { signal: stop.signal });
  };
  const robot = await connect(cart);
  await assert.rejects(control(robot, [command("wheel", 3)]), { code: "UNSAFE" });
  assert.deepEqual(script.log.slice(0, 4), ["asked", "brake", "brake", "brake"]);
  await robot.close();
  assert.equal(calls, 4);

  const again = await connect(cart);
  after(() => again.close());
  await control(again, []);
  assert.deepEqual(script.log, ["brake", "asked"]);
  await control(again, []);
  assert.deepEqual(script.log, ["asked"]);
});

test("a part that a robot of the name does not have stays unsafe for the next that has it", async () => {
  const pair = defineRobot({ name: "pair", parts: { arm: wheel, tool: wheel } });
  const stop = () => {
    const stopped = new AbortController();
    return [stopped.signal, () => stopped.abort()] as const;
  };
  const handler = (safe: () => void) => ({ command: () => {}, safe });
  const brake = (path: string) => handler(() => void script.log.push(`${path} brake`));
  let [signal, done] = stop();
  play({ tool: [command("tool", 1)] }, (path) => path === "tool" && done());
  const first = await connect(pair);
  const broken = first.control({ arm: brake("arm"), tool: handler(boom) }, { signal });
  await assert.rejects(broken, { code: "UNSAFE" });
  await first.close();

  [signal, done] = stop();
  play({}, done);
  const without = await connect(defineRobot({ name: "pair", parts: { arm: wheel } }));
  await without.control({ arm: brake("arm") }, { signal });
  await without.close();

  [signal, done] = stop();
  play({}, done);
  const last = await connect(pair);
  after(() => last.close());
  await last.control({ arm: brake("arm"), tool: brake("tool") }, { signal });
  assert.deepEqual(script.log, ["tool brake"]);
});

test("a call that never returns ends control, and nobody can take the robot after it", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  for (const [call, calls] of [
    ["command", ["go 3", "brake"]],
    ["safe", ["go 3", "brake"]],
  ] as const) {
    const stopped = { path: "wheel", safe: "brake" };
    const controlled = drive([command("wheel", 3), stopped], abort, { [call]: () => never });
    while (script.log.at(-1) !== "brake") await new Promise((r) => setImmediate(r));
    t.mock.timers.tick(5000);
    const ended = `wheel may still be moving: its ${call} has not returned after 5 s`;
    assert.deepEqual(await controlled, {
      ended,
      log: [...calls, ...(call === "command" ? ["brake"] : []), `refuses commands: ${ended}`],
    });
    assert.deepEqual(script.said, [["wheel", false]], "a command that is still out may move it");
  }
});

test("a part named like a group is asked for itself", async () => {
  const asked = new Set<string>();
  const robot = await connectRobot(
    defineRobot({ name: "two", parts: { base: wheel, tool: { ...wheel, group: "base" } } }),
  );
  const stop = new AbortController();
  play({}, (path) => void (asked.add(path).size === 2 && stop.abort()));
  const handler = { command: () => {}, safe: () => {} };
  await robot.control({ base: handler, tool: handler }, { signal: stop.signal });
  assert.deepEqual([...asked], ["base", "tool"]);
});

test("a part nobody commanded is not told to be safe, and no command follows an abort", async () => {
  assert.deepEqual(await drive([{ path: "wheel", safe: "brake" }], abort), {
    ended: "resolved",
    log: [],
  });
  const seen = await drive(
    [null],
    (stop) => (script.dues.wheel!.push(command("wheel", 9)), stop.abort()),
  );
  assert.deepEqual(seen, { ended: "resolved", log: [] });
});

test("a group's old part is safe before the new one moves", async () => {
  const joint = { ...wheel, group: "g", safe: "hold" } as const;
  const robot = await connectRobot(
    defineRobot({ name: "two", parts: { arm: joint, tool: joint } }),
  );
  const stop = new AbortController();
  play(
    { arm: [command("arm", 1), { path: "tool", handoverFrom: "arm" }, command("tool", 2)] },
    () => stop.abort(),
  );
  const part = (name: string) => ({
    command: (v: Float32Array) => script.log.push(`${name} ${v[0]}`),
    safe: () => script.log.push(`${name} safe`),
  });
  await robot.control({ arm: part("arm"), tool: part("tool") }, { signal: stop.signal });
  assert.deepEqual(script.log, ["arm 1", "arm safe", "handover done", "tool 2", "tool safe"]);
});

test("a handler that is missing, or for no part, is refused before anything moves", async () => {
  const robot = await connectRobot(cart);
  await assert.rejects(
    robot.control({ wheel: { command: () => {} } } as any),
    /needs a command and a safe handler for wheel/,
  );
  await assert.rejects(
    robot.control({ wheel: { command: () => {}, safe: () => {} }, whel: { read: () => 1 } } as any),
    /cart-\d+ has no part 'whel'/,
  );
});
