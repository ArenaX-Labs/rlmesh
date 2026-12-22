// What the native layer answers a loop whose robot goes away under a turning wheel. It is asked
// directly, since `control` stops asking once a robot is closed.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import { once } from "node:events";
import { mkdtempSync, rmSync } from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import { setTimeout as sleep } from "node:timers/promises";

const state = mkdtempSync(join(tmpdir(), "rlmesh-parting-"));
after(() => rmSync(state, { recursive: true, force: true }));
process.env.RLMESH_STATE_DIR = state;
const { connectRobot, hostSession } = await import("../../dist/node.js");
const REPO = new URL("../../../", import.meta.url).pathname;
const WHEEL = {
  wheel: {
    kind: "joints",
    names: ["axle"],
    fields: ["pos"],
    hz: 100,
    command: "velocity",
    safe: "brake",
  },
};

/** A cart whose last answer was a command, with nobody asking after it. */
async function turning(t, host) {
  const cart = await connectRobot({ name: "cart", parts: WHEEL }, { session: host });
  await cart.arm();
  const driver = spawn(
    "uv",
    ["run", "--no-sync", "python", join(REPO, "javascript/tests/native/spin.py"), host.address],
    { cwd: REPO, stdio: ["ignore", "ignore", "inherit"] },
  );
  t.after(() => driver.kill());
  for (;;) {
    cart.publish("wheel", 0);
    if (cart.native.due("wheel")?.value) break;
    await sleep(5);
  }
  driver.kill();
  return cart;
}
const braked = (due) => assert.deepEqual([due?.safe, due?.value], ["brake", undefined]);

test("a robot closed after a command answers its safe behaviour once, and is then closed", async (t) => {
  await using host = await hostSession();
  const cart = await turning(t, host);
  await cart.native.close();
  braked(cart.native.due("wheel"));
  assert.doesNotThrow(() => cart.native.handoverDone("wheel"));
  assert.throws(() => cart.native.due("wheel"), /cart is closed/);
  await cart.close();
});

test("a robot that joined a restarted host brakes before anything else", async (t) => {
  process.env.RLMESH_HOST_IDENTITY = identity();
  t.after(() => delete process.env.RLMESH_HOST_IDENTITY);
  const first = await hostSession();
  const cart = await turning(t, first);
  assert.ok(cart.edgeStats("wheel").accepted > 0);
  const address = first.address.split("#")[0];
  await first.close();
  await using _again = await hostSession(address);
  while (cart.edgeStats("wheel").accepted > 0) await sleep(10);
  braked(cart.native.due("wheel"));
  assert.equal(cart.native.due("wheel"), null);
  await cart.close();
});

test("a robot closed while it rejoins lets go of its name", async (t) => {
  process.env.RLMESH_HOST_IDENTITY = identity();
  t.after(() => delete process.env.RLMESH_HOST_IDENTITY);
  const first = await hostSession();
  const cart = await connectRobot({ name: "cart", parts: WHEEL }, { session: first });
  const address = first.address.split("#")[0];
  await first.close();
  // Something that never answers has the host's port, so the robot stays in the middle of joining.
  const sockets = [];
  const mute = createServer((socket) => sockets.push(socket));
  t.after(() => mute.close());
  await new Promise((joining) =>
    mute
      .on("connection", (s) => s.once("data", joining))
      .listen(Number(address.split(":")[1]), "127.0.0.1"),
  );
  await cart.close().catch(() => {});
  for (const socket of sockets) socket.destroy();
  mute.close();
  await once(mute, "close");
  await using again = await hostSession(address);
  await using next = await connectRobot({ name: "cart", parts: WHEEL }, { session: again });
  await next.arm();
  assert.equal(next.mode, "armed");
});

test(
  "Ctrl-C brakes a wheel that turns, and then ends the program",
  { timeout: 60_000 },
  async (t) => {
    await using host = await hostSession();
    const program = `import { connectRobot } from ${JSON.stringify(new URL("../../dist/node.js", import.meta.url).href)};
    const cart = await connectRobot({ name: "cart", parts: ${JSON.stringify(WHEEL)} }, { session: process.env.HOST });
    await cart.arm();
    let turned = 0;
    await cart.control({ wheel: {
      read: () => 0,
      command: () => { turned++; if (turned === 5) console.log("turning"); },
      safe: (behaviour) => console.log(behaviour, turned >= 5),
    } });
    console.log("control ended");`;
    const cart = spawn(process.execPath, ["--input-type=module", "-e", program], {
      env: { ...process.env, HOST: host.address },
      stdio: ["ignore", "pipe", "inherit"],
    });
    t.after(() => cart.kill("SIGKILL"));
    const driver = spawn(
      "uv",
      ["run", "--no-sync", "python", join(REPO, "javascript/tests/native/spin.py"), host.address],
      { cwd: REPO, stdio: ["ignore", "ignore", "ignore"] },
    );
    t.after(() => driver.kill());
    let output = "";
    await new Promise((resolve) =>
      cart.stdout.on("data", (text) => {
        output += text;
        if (output.includes("turning")) resolve();
      }),
    );
    cart.kill("SIGINT");
    const [status, signal] = await once(cart, "close");
    assert.deepEqual(
      [signal ?? status, output.split("turning\n")[1]],
      [130, "brake true\ncontrol ended\n"],
    );
  },
);

/** Three 32-byte keys in lowercase base32, as a host's identity is written. */
function identity() {
  const base32 = (bytes) => {
    let bits = "";
    for (const b of bytes) bits += b.toString(2).padStart(8, "0");
    return bits
      .match(/.{1,5}/g)
      .map((five) => "abcdefghijklmnopqrstuvwxyz234567"[parseInt(five.padEnd(5, "0"), 2)])
      .join("");
  };
  return [0, 1, 2].map(() => base32(randomBytes(32))).join(".");
}
