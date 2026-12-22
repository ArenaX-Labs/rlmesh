// Every example that runs in Node, against the built package. Only the cart's port is changed, to a free one.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import {
  cpSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";

const EXAMPLES = new URL("../../../examples/javascript/", import.meta.url).pathname;
const dir = mkdtempSync(join(tmpdir(), "rlmesh-examples-"));
after(() => rmSync(dir, { recursive: true, force: true }));
for (const name of ["cart", "desk-arm"])
  cpSync(join(EXAMPLES, name), join(dir, name), { recursive: true });
const PORT = await new Promise((resolve) => {
  const probe = createServer().listen(0, "127.0.0.1", () => {
    const { port } = probe.address();
    probe.close(() => resolve(port));
  });
});
for (const name of readdirSync(join(dir, "cart"))) {
  const file = join(dir, "cart", name);
  writeFileSync(file, readFileSync(file, "utf8").replaceAll("127.0.0.1:5555", `127.0.0.1:${PORT}`));
}
symlinkSync(join(EXAMPLES, "node_modules"), join(dir, "node_modules"));

/** An example that never says what a test waits for fails, and does not hang. */
const LIMIT = { timeout: 60_000 };

/** Runs an example. `says` settles with its output once that has `text`, and `ended` with how it ended. */
function start(t, program, env = {}) {
  const child = spawn(process.execPath, [program], {
    cwd: dir,
    env: { ...process.env, RLMESH_STATE_DIR: join(dir, "state"), ...env },
    stdio: ["ignore", "pipe", "inherit"],
  });
  t.after(() => child.kill("SIGKILL"));
  let output = "";
  child.stdout.on("data", (text) => (output += text));
  const ended = new Promise((resolve) =>
    child.once("close", (status) => resolve({ status, output })),
  );
  const says = (text) =>
    new Promise((resolve, reject) => {
      const look = () => output.includes(text) && resolve(output);
      child.stdout.on("data", look);
      void ended.then(({ status }) =>
        reject(new Error(`${program} ended with ${status} and never said ${text}: ${output}`)),
      );
      look();
    });
  return { ended, says, interrupt: () => child.kill("SIGINT") };
}

for (const server of ["serve", "serve-many"]) {
  test(
    `the cart's programs run against cart/${server}.ts, which ends with Ctrl-C`,
    LIMIT,
    async (t) => {
      const serving = start(t, `cart/${server}.ts`);
      assert.match(
        await serving.says(`127.0.0.1:${PORT}`),
        server === "serve" ? /^serving the cart at/ : /^serving 8 carts at/,
      );
      const ran = await start(t, "cart/run.ts").ended;
      assert.equal(ran.status, 0);
      assert.match(ran.output, /seed.*steps.*reward.*success/);
      assert.equal(ran.output.match(/ true /g).length, 3, ran.output);
      const evaluated = await start(t, "cart/evaluate.ts").ended;
      assert.match(evaluated.output, /replan every 4 ticks.*model chunk 8/);
      const recorded = await start(t, "cart/record.ts").ended;
      assert.equal(
        recorded.output.match(/^episode \d: (reached the flag|too slow)$/gm).length,
        10,
        recorded.output,
      );
      const positions = readFileSync(join(dir, "path.csv"), "utf8").trim().split("\n").slice(1);
      assert.match(recorded.output, new RegExp(`^${positions.length} positions in path.csv$`, "m"));
      serving.interrupt();
      assert.equal((await serving.ended).status, 130);
    },
  );
}

test("the desk arm joins a session, and ends with Ctrl-C", LIMIT, async (t) => {
  const arm = start(t, "desk-arm/robot.ts", { DESK_ARM_SESSION: "127.0.0.1:0" });
  await arm.says("the arm is up");
  arm.interrupt();
  assert.equal((await arm.ended).status, 130);
});

test("every program in the docs is one of the examples", () => {
  const DOCS = new URL("../../", import.meta.url).pathname;
  const files = readdirSync(EXAMPLES, { recursive: true }).filter(
    (name) =>
      /\.(ts|html)$/.test(name) && !name.includes("node_modules") && !name.includes("dist/"),
  );
  const programs = new Set(files.map((name) => readFileSync(join(EXAMPLES, name), "utf8")));
  const blocks = [
    "README.md",
    ...readdirSync(join(DOCS, "docs")).map((name) => `docs/${name}`),
  ].flatMap((name) =>
    [...readFileSync(join(DOCS, name), "utf8").matchAll(/^```(?:ts|html)\n([^]*?)^```$/gm)].map(
      ([, code]) => ({ name, code }),
    ),
  );
  const whole = blocks.filter(({ code }) => /^(\/\/ |import |<!doctype)/.test(code));
  assert.ok(whole.length >= 11, `${whole.length} programs`);
  for (const { name, code } of whole)
    assert.ok(programs.has(code), `${name} has a program that no example is:\n${code}`);
});
