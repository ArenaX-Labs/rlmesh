// Firefox without a window, driven over its own WebDriver BiDi socket.
import { spawn, spawnSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";

const FIREFOX = process.env.FIREFOX ?? "firefox";

/** Refuses to go on without Firefox, so that nobody takes a run without it for a passed one. */
export function needFirefox() {
  const { error } = spawnSync(FIREFOX, ["--version"]);
  if (!error) return;
  console.error(
    `Firefox is missing (${FIREFOX}: ${error.code}), so NOTHING WAS TESTED. Install it, or set FIREFOX to its path.`,
  );
  process.exit(1);
}

/** Opens one tab. Close it with `close`. */
export async function openFirefox() {
  const profile = mkdtempSync(join(tmpdir(), "rlmesh-firefox-"));
  const args = ["--headless", "--no-remote", "--profile", profile, "--remote-debugging-port", "0"];
  const firefox = spawn(FIREFOX, args, { stdio: ["ignore", "ignore", "pipe"] });
  const ended = new Promise((resolve) => firefox.once("close", resolve));
  const address = await new Promise((resolve, reject) => {
    let said = "";
    firefox.stderr.on("data", (text) => {
      said += text;
      const found = /WebDriver BiDi listening on (ws:\S+)/.exec(said);
      if (found) resolve(found[1]);
    });
    void ended.then(() => reject(new Error(`Firefox ended before it was up: ${said}`)));
  });

  const socket = new WebSocket(`${address}/session`);
  await new Promise((resolve, reject) => {
    socket.onopen = resolve;
    socket.onerror = () => reject(new Error(`no connection to Firefox at ${address}`));
  });
  const answers = new Map();
  /** What the pages wrote to the console, for a test that fails. */
  const log = [];
  let onPrompt = () => {};
  socket.onmessage = ({ data }) => {
    const message = JSON.parse(data);
    if (message.method === "log.entryAdded") log.push(message.params.text);
    if (message.method === "browsingContext.userPromptOpened") onPrompt();
    answers.get(message.id)?.(message);
  };
  let commands = 0;
  const command = (method, params) =>
    new Promise((resolve, reject) => {
      answers.set(++commands, ({ type, message, result }) =>
        type === "error" ? reject(new Error(`${method}: ${message}`)) : resolve(result),
      );
      socket.send(JSON.stringify({ id: commands, method, params }));
    });

  // An alert stays open until the test closes it.
  const alwaysMatch = { unhandledPromptBehavior: { default: "ignore" } };
  await command("session.new", { capabilities: { alwaysMatch } });
  const events = ["log.entryAdded", "browsingContext.userPromptOpened"];
  await command("session.subscribe", { events });
  const { contexts } = await command("browsingContext.getTree", {});
  const { context } = contexts[0];

  /** Runs an expression in the page. */
  async function run(expression) {
    const target = { context };
    const params = { expression, target, awaitPromise: true };
    const { result, exceptionDetails } = await command("script.evaluate", params);
    if (exceptionDetails) throw new Error(exceptionDetails.text);
    return result.value;
  }
  return {
    run,
    go: (url) => command("browsingContext.navigate", { context, url, wait: "complete" }),
    /** Waits until an expression is true in the page. */
    async until(expression) {
      for (let i = 0; i < 100; i++) {
        // It throws while the page is still being built.
        if ((await run(expression).catch(() => false)) === true) return;
        await sleep(100);
      }
      const page = await run("document.body.innerText");
      throw new Error(
        `never true: ${expression}\nThe page: ${page}\nIts console: ${log.join("\n")}`,
      );
    },
    /** Opens an alert, and resolves once it is up with how to close it. */
    async alert() {
      const opened = new Promise((resolve) => (onPrompt = resolve));
      await run(`void setTimeout(() => alert("a frozen page"))`);
      await opened;
      return () => command("browsingContext.handleUserPrompt", { context, accept: true });
    },
    async close() {
      firefox.kill();
      await ended;
      rmSync(profile, { recursive: true, force: true });
    },
  };
}
