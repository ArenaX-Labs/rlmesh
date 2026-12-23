// The web demo as a person uses it: its three pages in Firefox, with the real gateway and the simulated arm
// (`mise run test:javascript:demo`).
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createServer } from "node:net";
import { after, before, test } from "node:test";
import { connect } from "../../dist/node.js";
import { needFirefox, openFirefox } from "./firefox.mjs";

needFirefox();
const LIMIT = { timeout: 60_000 };
const EXAMPLES = new URL("../../../examples/javascript/", import.meta.url).pathname;
const freePort = () =>
  new Promise((resolve) => {
    const probe = createServer().listen(0, "127.0.0.1", () => {
      const { port } = probe.address();
      probe.close(() => resolve(port));
    });
  });

let demo, demoEnded, links, page, watcher, joints;
before(async () => {
  const port = await freePort();
  demo = spawn(process.execPath, ["web/start.ts"], {
    cwd: EXAMPLES,
    env: { ...process.env, PORT: String(port) },
    stdio: ["ignore", "pipe", "pipe"],
  });
  demoEnded = new Promise((resolve) => demo.once("close", resolve));
  let said = "";
  await new Promise((resolve, reject) => {
    const look = (text) => {
      said += text;
      if (/React:/.test(said) && /READY/.test(said) && /the arm is up/.test(said)) resolve();
    };
    demo.stdout.on("data", look);
    demo.stderr.on("data", look);
    void demoEnded.then((status) => reject(new Error(`the demo ended with ${status}: ${said}`)));
  });
  links = Object.fromEntries(
    [...said.matchAll(/^(\w+): (http\S+)$/gm)].map(([, name, url]) => [name, url]),
  );
  // It sees what the arm plays, whatever the page does.
  const token = links.Watch.split("#t=")[1];
  watcher = await connect({ url: `ws://127.0.0.1:${port}`, token, priority: "operator" });
  joints = watcher.parts.get("desk-arm/joints");
  page = await openFirefox();
}, LIMIT);
after(async () => {
  watcher?.close();
  demo?.kill("SIGINT");
  await page?.close();
  await demoEnded;
}, LIMIT);

const TAKE = `document.querySelector("footer button")`;
const STATUS = `document.querySelector("output").textContent`;
const slider = (joint) => `document.querySelectorAll("input")[${joint}]`;
/** Whether some pixel of the camera's image is as blue as the arm. */
const ARM_IS_DRAWN = `(() => {
  const { width, height } = document.querySelector("canvas");
  const { data } = document.querySelector("canvas").getContext("2d").getImageData(0, 0, width, height);
  return data.some((blue, i) => i % 4 === 2 && blue - data[i - 2] > 80);
})()`;
/** Moves a slider as a hand does. React hears only of a value that it did not set itself. */
const slide = (joint, value) => `(() => {
  const { set } = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value");
  set.call(${slider(joint)}, ${value});
  ${slider(joint)}.dispatchEvent(new Event("input", { bubbles: true }));
})()`;

/** Settles once the arm's joints are in `mode`. */
async function arm(mode) {
  for await (const sample of joints.samples({ played: true })) if (sample.mode === mode) return;
}
async function take() {
  await page.run(`${TAKE}.click()`);
  await page.until(`${TAKE}.textContent === "Give it back"`);
}

test("the watching page shows the camera and the joints, and hides its token", LIMIT, async () => {
  await page.go(links.Watch);
  await page.until(ARM_IS_DRAWN);
  await page.until(`document.querySelectorAll("meter")[1].value > 0.5`);
  assert.equal(await page.run("location.hash"), "");
});

for (const name of ["Drive", "React"])
  test(`the page "${name}" takes the arm, moves it and gives it back`, LIMIT, async () => {
    await page.go(links[name]);
    await page.until(ARM_IS_DRAWN);
    await page.until(
      `${slider(1)}.valueAsNumber > 0.3 && document.querySelector("fieldset").disabled`,
    );
    await take();
    for (const [joint, angle] of [-0.4, 1, 0.2, -0.6].entries())
      await page.run(slide(joint, angle));
    for await (const { value } of joints.samples()) if (Math.abs(value.pos[0] + 0.4) < 0.01) break;
    await page.run(`${TAKE}.click()`);
    await page.until(`${TAKE}.textContent === "Take the arm"`);
    await page.until(`Math.abs(${slider(0)}.valueAsNumber + 0.4) < 0.02`);
  });

// These two do not guard the Worker's own check of a frozen page: they pass without it, since Firefox freezes a
// page's Workers too. The gateway suite's program in Node guards it.
test("a frozen page loses the arm, which is safe before the page is back", LIMIT, async (t) => {
  await page.go(links.Drive);
  await page.until(ARM_IS_DRAWN);
  const freezes = {
    async "a long calculation"() {
      let isBack = false;
      const busy = page.run(`{ const start = Date.now(); while (Date.now() - start < 5000); }`);
      void busy.then(() => (isBack = true));
      await arm("safe");
      assert.equal(isBack, false);
      await busy;
    },
    async "an open alert"() {
      const closeAlert = await page.alert();
      await arm("safe");
      await closeAlert();
    },
  };
  for (const [name, freeze] of Object.entries(freezes))
    await t.test(name, async () => {
      await take();
      await arm("driving");
      await freeze();
      await page.until(`${TAKE}.textContent === "Take the arm"`);
      assert.equal(joints.holder, undefined);
      // Firefox freezes the page's Workers too. The arm can take that silence for a fault of its own.
      await watcher.rearm("desk-arm").catch(() => {});
    });
  await take();
  await arm("driving");
});

test("the page stops the arm, and shows why it cannot be taken then", LIMIT, async () => {
  await page.run(`document.querySelectorAll("footer button")[1].click()`);
  await page.until(`${STATUS}.startsWith("estop")`);
  await page.run(`${TAKE}.click()`);
  await page.until(`document.querySelector("p").textContent.length > 0`);
});

test("Ctrl-C ends the demo, and the page says so", LIMIT, async () => {
  demo.kill("SIGINT");
  assert.equal(await demoEnded, 130);
  await page.until(`/Reconnecting|the session ended/.test(${STATUS})`);
});
