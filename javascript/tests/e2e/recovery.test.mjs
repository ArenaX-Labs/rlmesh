// The browser client under Node, against a real gateway and Node robots
// (`mise run test:javascript:e2e`).
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, before, test } from "node:test";
import { setTimeout as sleep } from "node:timers/promises";
import { connect, connectRobot, defineRobot, hostSession } from "../../dist/node.js";

const TARGET =
  process.env.RLMESH_E2E_TARGET ?? new URL("../../../target/release", import.meta.url).pathname;
const TOKEN = randomBytes(24).toString("hex");
const PORT = 20_000 + Math.floor(Math.random() * 20_000);
const dir = mkdtempSync(join(tmpdir(), "rlmesh-e2e-"));
const running = new Set();
const robots = new Set();
let gatewayLog = "";

/** A gateway on `port` for the session at `address`, once it is ready. */
function gatewayAt(port, address) {
  const file = join(dir, `address-${port}`);
  writeFileSync(file, address, { mode: 0o600 });
  const args = [
    "--address-file",
    file,
    "--port",
    String(port),
    "--max-priority",
    "operator",
    "--browsers",
    join(dir, "none"),
  ];
  const child = spawn(join(TARGET, "rlmesh-gateway"), args, {
    stdio: ["ignore", "ignore", "pipe"],
    env: { ...process.env, RLMESH_GATEWAY_TOKEN: TOKEN, RUST_LOG: "debug,zenoh=warn" },
  });
  running.add(child);
  return new Promise((resolve, reject) => {
    let log = "";
    child.stderr.on("data", (text) => {
      log += text;
      gatewayLog += text;
      if (log.includes("READY")) resolve(child);
    });
    child.once(
      "exit",
      (code) => (running.delete(child), reject(new Error(`the gateway exited ${code}: ${log}`))),
    );
  });
}
const page = (port, priority) => connect({ url: `ws://127.0.0.1:${port}`, token: TOKEN, priority });

async function until(what, done) {
  for (let i = 0; i < 500; i++) {
    if (done()) return;
    await sleep(10);
  }
  assert.fail(`timed out waiting for ${what}`);
}
async function first(samples, wanted) {
  for await (const sample of samples) if (wanted(sample)) return sample;
}
/** Takes `part`, once the lease that a dead connection had on it has lapsed. */
async function take(part) {
  for (;;) {
    try {
      return await part.take();
    } catch (error) {
      if (error.code !== "LEASE_BUSY") throw error;
      await sleep(20);
    }
  }
}

const joints = {
  kind: "joints",
  count: 1,
  fields: ["pos"],
  hz: 100,
  command: "position",
  safe: "hold",
};
/** An arm that goes where it is told, with a gripper and a camera. */
const arm7 = defineRobot({
  name: "arm7",
  parts: {
    arm: joints,
    gripper: { kind: "gripper", hz: 100, command: "position", safe: "hold" },
    "scene/cam": { kind: "camera", width: 16, height: 8, hz: 20, encoding: "jpeg" },
  },
});

/** `robot` in the session at `address`, armed, with the calls its commanded parts get. */
async function operate(robot, address) {
  const calls = Object.fromEntries(Object.keys(robot.parts).map((path) => [path, []]));
  const connected = await connectRobot(robot, { session: address });
  robots.add(connected);
  await connected.arm();
  // One that joins a session already armed is held until somebody lets it move.
  await connected.rearm();
  const handlers = Object.entries(robot.parts).map(([path, part]) => {
    if (part.kind === "camera")
      return [path, { read: () => new Uint8Array(part.width * part.height * 3) }];
    let at = 0;
    return [
      path,
      {
        read: () => at,
        command: (value) => calls[path].push((at = value[0] ?? value)),
        safe: (behaviour) => calls[path].push(behaviour),
      },
    ];
  });
  return { robot: connected, calls, ended: connected.control(Object.fromEntries(handlers)) };
}
let host, arm, gateway, session, parts;
before(async () => {
  host = await hostSession();
  arm = await operate(arm7, host.address);
  gateway = await gatewayAt(PORT, host.address);
  session = await page(PORT, "operator");
  parts = await session.robot(arm7);
});
after(async () => {
  session?.close();
  // Also those of a test that failed: an open robot keeps this program running.
  await Promise.allSettled([...robots].map((robot) => robot.close()));
  await host?.close();
  for (const child of running) child.kill("SIGKILL");
  rmSync(dir, { recursive: true, force: true });
});

test("a page reads joints and images, and takes the arm from a model that then has it again", async () => {
  assert.deepEqual([...session.parts.keys()].sort(), [
    "arm7/arm",
    "arm7/gripper",
    "arm7/scene/cam",
  ]);
  const image = await first(parts["scene/cam"].samples(), () => true);
  assert.deepEqual([...image.value.bytes.subarray(0, 2)], [0xff, 0xd8], "a JPEG");

  using model = await page(PORT, "model");
  const theirs = (await model.robot(arm7)).arm;
  await theirs.take();
  theirs.drive([0.1]);
  await until("the model to move the arm", () => arm.calls.arm.at(-1) === Math.fround(0.1));
  await until("the page to see who holds it", () => parts.arm.holder === model.id);

  await parts.arm.take();
  parts.arm.drive([0.4]);
  const moved = await first(parts.arm.samples(), (s) => Math.abs(s.value.pos[0] - 0.4) < 0.01);
  assert.ok(Math.abs(moved.ageMs) < 1000, `one clock: ${moved.ageMs} ms old`);
  await until("the model to hear of it", () => theirs.lost !== undefined);
  assert.deepEqual(
    [theirs.yours, theirs.lost],
    [false, { cause: "taken", reason: `${session.id} took it` }],
  );
  await assert.rejects(theirs.take(), { code: "LEASE_BUSY" });
  parts.arm.release();
  await take(theirs);
  await until("the model to have it again", () => parts.arm.holder === model.id);
});

test("an observer joins, reads, and may command nothing", async () => {
  using observer = await page(PORT, "observer");
  const seen = (await observer.robot(arm7)).arm;
  assert.ok(await first(seen.samples(), () => true));
  await assert.rejects(seen.take());
});

test("a killed gateway ends the lease and stops the part; the readers go on when it is back", async () => {
  const { gripper } = parts;
  await take(gripper);
  gripper.drive(0.8);
  const played = gripper.samples({ played: true });
  await first(gripper.samples({ played: true }), (s) => s.mode === "driving");
  gateway.kill("SIGKILL");
  await until("the drop", () => !session.connected);
  assert.equal(gripper.lost.cause, "disconnected");
  const before = session.id;
  gateway = await gatewayAt(PORT, host.address);
  await until("the reconnect", () => session.connected);
  assert.notEqual(session.id, before);
  await first(played, (s) => s.mode === "safe");
  await take(gripper);
  gripper.drive(0.2);
  await first(gripper.samples({ played: true }), (s) => s.mode === "driving");
  gripper.release();
});

test("a robot that leaves and comes back finds the page still watching, and can be taken again", async () => {
  const shown = [];
  const stop = parts.arm.watch(({ pos }) => shown.push(pos[0]));
  await take(parts.arm);
  await arm.robot.close();
  await arm.ended;
  await until("the page to miss it", () => !parts.arm.present);
  assert.equal(parts.arm.yours, false);
  arm = await operate(arm7, host.address);
  await until("the page to have it back", () => parts.arm.present);
  shown.length = 0;
  await until("its joints", () => shown.length > 0);
  await take(parts.arm);
  parts.arm.drive([0.7]);
  await until("it to move", () => arm.calls.arm.at(-1) === Math.fround(0.7));
  parts.arm.release();
  stop();
});

test("an e-stop from a page stops the motor while its loop runs", async () => {
  const turning = await operate(
    defineRobot({
      name: "cart",
      parts: { wheel: { ...joints, command: "velocity", safe: "brake" } },
    }),
    host.address,
  );
  const { wheel } = await session.robot({
    name: "cart",
    parts: { wheel: { ...joints, command: "velocity", safe: "brake" } },
  });
  await take(wheel);
  wheel.drive([3]);
  await until("the wheel to turn", () => turning.calls.wheel.at(-1) === 3);
  await session.estop("smoke");
  await until("the brake", () => turning.calls.wheel.at(-1) === "brake");
  assert.equal(wheel.lost.cause, "estop");
  assert.match(wheel.lost.reason, /^web-\w+ stopped the session: smoke$/);
  await turning.robot.close();
  await turning.ended;
  assert.equal(turning.calls.wheel.filter((c) => c === "brake").length, 1);
  await resume();
});

test("an e-stop names a robot that did not confirm it", async () => {
  const wheel = { ...joints, command: "velocity", safe: "brake" };
  const idle = await connectRobot(defineRobot({ name: "barrow", parts: { wheel } }), {
    session: host.address,
  });
  await assert.rejects(session.estop("smoke"), {
    code: "UNSAFE",
    message: /by barrow \(wheel; no control loop is running, or it hangs\)/,
  });
  await idle.close();
  await resume();
});

test("an e-stop is not confirmed for a part whose safe fails, whatever its program does next", async () => {
  const wheel = { ...joints, command: "velocity", safe: "brake" };
  const truck = defineRobot({ name: "truck", parts: { wheel } });
  const join = () => connectRobot(truck, { session: host.address });
  const calls = [];
  let broken = true;
  const handlers = {
    wheel: {
      command: () => calls.push("go"),
      safe: () => {
        calls.push("brake");
        if (broken) throw new Error("the bus is gone");
      },
    },
  };
  const refused = () =>
    assert.rejects(session.estop("smoke"), { code: "UNSAFE", message: /by truck \(wheel/ });
  const fails = (robot) => assert.rejects(robot.control(handlers), { code: "UNSAFE" });

  let robot = await join();
  await robot.arm();
  await robot.rearm();
  const ended = fails(robot);
  const remote = await session.robot({ name: "truck", parts: { wheel } });
  await take(remote.wheel);
  remote.wheel.drive([3]);
  await until("the wheel to turn", () => calls.includes("go"));
  await refused();
  await ended;
  await refused();
  await fails(robot);
  await refused();
  await robot.close();
  await refused();
  robot = await join();
  await fails(robot);
  await refused();

  broken = false;
  calls.length = 0;
  const looped = robot.control(handlers);
  await session.estop("smoke");
  assert.deepEqual([...new Set(calls)], ["brake"]);
  await robot.close();
  await looped;
  await resume();
});

async function resume() {
  await arm.robot.clearEstop();
  await arm.robot.disarm();
  await arm.robot.arm();
  await arm.robot.rearm();
  await until("the page to hear of it", () => session.mode === "armed");
}

/** A program of its own that joins the session as an operator, and does each line it is sent. */
function other(t, body) {
  const program = `import { readSync } from "node:fs";
    import { connect } from ${JSON.stringify(new URL("../../dist/node.js", import.meta.url).href)};
    const session = await connect(${JSON.stringify({ url: `ws://127.0.0.1:${PORT}`, token: TOKEN, priority: "operator" })});
    /** Blocks the thread until the next line, as a long calculation or an alert does. */
    const freeze = () => readSync(0, Buffer.alloc(1));
    ${body}`;
  const child = spawn(process.execPath, ["--input-type=module", "-e", program], {
    stdio: ["pipe", "pipe", "inherit"],
  });
  running.add(child);
  t.after(() => child.kill("SIGKILL"));
  let said = "";
  child.stdout.on("data", (text) => (said += text));
  return {
    kill: () => child.kill("SIGKILL"),
    wake: () => child.stdin.write("\n"),
    says: (text) => until(text, () => said.includes(text)),
  };
}

test("a frozen page loses the part that it drives, and has to take it again", async (t) => {
  const parts = { wheel: { ...joints, command: "velocity", safe: "brake" } };
  const turning = await operate(defineRobot({ name: "trolley", parts }), host.address);
  const { calls } = turning;
  const page = other(
    t,
    `const { wheel } = await session.robot({ name: "trolley", parts: ${JSON.stringify(parts)} });
    await wheel.take();
    wheel.drive([3]);
    await new Promise((resolve) => setTimeout(resolve, 100));
    freeze();
    wheel.drive([9]); // The page has not heard yet that it lost the wheel.
    await new Promise((resolve) => session.onChange(() => wheel.yours || resolve()));
    console.log("awake", wheel.lost.cause, wheel.lost.reason);
    freeze();
    await wheel.take();
    wheel.drive([2]);
    setInterval(() => {}, 1000);`,
  );
  const { wheel } = await session.robot({ name: "trolley", parts });
  await until("the wheel to turn", () => calls.wheel.at(-1) === 3);
  await until("somebody to hold the wheel", () => wheel.holder);
  // The robot brakes as soon as commands stay away, and the session waits longer.
  await until("the session to take the wheel back", () => !wheel.holder);
  await until("the brake", () => calls.wheel.at(-1) === "brake");
  page.wake();
  await page.says("awake lapsed this program was silent for 250 ms");
  assert.equal(calls.wheel.at(-1), "brake");
  page.wake();
  await until("the wheel to turn again", () => calls.wheel.at(-1) === 2);
  assert.ok(!calls.wheel.includes(9));
  page.kill();
  await until("the brake", () => calls.wheel.at(-1) === "brake");
  await turning.robot.close();
  await turning.ended;
});

test("a robot that was killed is no longer present, and the page says why it lost it", async (t) => {
  const parts = { wheel: { ...joints, command: "velocity", safe: "brake" } };
  const child = spawn(
    process.execPath,
    [
      "--input-type=module",
      "-e",
      `import { connectRobot } from ${JSON.stringify(new URL("../../dist/node.js", import.meta.url).href)};
      await connectRobot({ name: "dolly", parts: ${JSON.stringify(parts)} }, { session: process.env.HOST });`,
    ],
    { env: { ...process.env, HOST: host.address }, stdio: ["ignore", "ignore", "inherit"] },
  );
  t.after(() => child.kill("SIGKILL"));
  const { wheel } = await session.robot({ name: "dolly", parts });
  assert.equal(wheel.present, true);
  await arm.robot.rearm("dolly").catch(() => {});
  await take(wheel);
  child.kill("SIGKILL");
  await until("the page to miss it", () => !wheel.present);
  assert.deepEqual([wheel.yours, wheel.lost], [false, { cause: "left", reason: "dolly is gone" }]);
});

test("a page keeps its part, and goes on driving it, while another robot joins and leaves", async () => {
  await take(parts.arm);
  parts.arm.drive([1]);
  await until("the arm to move", () => arm.calls.arm.at(-1) === 1);
  arm.calls.arm.length = 0;
  let other;
  for (const [value, change] of [
    [
      2,
      async () =>
        (other = await connectRobot(
          { name: "other", parts: { arm: { ...joints, count: 2 } } },
          { session: host },
        )),
    ],
    [3, () => other.close()],
  ]) {
    await change();
    // A command after the change, so it travelled under the lease as it is now.
    await until("the page to see it", () => session.parts.has("other/arm") === (value === 2));
    parts.arm.drive([value]);
    await until(`the arm to follow at ${value}`, () => arm.calls.arm.at(-1) === value);
    assert.equal(parts.arm.holder, session.id);
  }
  assert.deepEqual([parts.arm.yours, arm.calls.arm.includes("hold")], [true, false]);
  const old = parts.arm.lease;
  parts.arm.release();

  // As a page posts it when it has not heard yet that the lease ended.
  await take(parts.arm);
  session.workers
    .get("control")
    .post({ op: "drive", id: old, path: "arm7/arm", values: Float64Array.of(9), hz: 100 });
  parts.arm.drive([5]);
  await until("the arm to move for the new lease", () => arm.calls.arm.at(-1) === 5);
  assert.ok(!arm.calls.arm.includes(9), "an ended lease drives nothing");
});

test("a robot that is not as described is refused", async () => {
  await assert.rejects(session.robot({ name: "arm7", parts: { arm: { ...joints, count: 6 } } }), {
    name: "RangeError",
    message: "arm7/arm has the number of joints 1, and 6 in its description",
  });
  await assert.rejects(
    session.robot({
      name: "arm7",
      parts: { "scene/cam": { ...arm7.parts["scene/cam"], width: 32 } },
    }),
    /arm7\/scene\/cam has the image size \[16,8\], and \[32,8\]/,
  );
});

test("a Worker that cannot start fails connect at once, saying so", async () => {
  const wasmUrl = `file://${join(dir, "empty.wasm")}`;
  writeFileSync(join(dir, "empty.wasm"), Uint8Array.of(0, 0x61, 0x73, 0x6d, 1, 0, 0, 0));
  await assert.rejects(connect({ url: `ws://127.0.0.1:${PORT}`, wasmUrl }), { code: "WORKER" });
});

test("the session's end is told to every loop, and the gateway exits", async () => {
  let heard = 0;
  const loop = first(parts.gripper.samples(), () => {
    heard += 1;
    return false;
  });
  await until("the loop to run", () => heard);
  const exited = new Promise((resolve) => gateway.once("exit", resolve));
  await arm.robot.close();
  await host.close();
  await assert.rejects(loop, { code: "ENDED" });
  assert.equal((await session.closed).code, "ENDED");
  assert.equal(await exited, 0);
});

test("the page's token never reaches the gateway's logs", () => {
  assert.match(gatewayLog, /browser attached/);
  assert.ok(!gatewayLog.includes(TOKEN));
});
