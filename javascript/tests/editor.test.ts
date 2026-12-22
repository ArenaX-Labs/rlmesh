// What an editor offers where a person starts to type, asked of TypeScript's own language server.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { after, test } from "node:test";
import { pathToFileURL } from "node:url";

// The unit tests run from the package's folder, so the program can import its sources.
const uri = pathToFileURL("tests/typed-in-an-editor.ts").href;
const server = spawn("node_modules/.bin/tsc", ["--lsp", "--stdio"], {
  stdio: ["pipe", "pipe", "inherit"],
});
after(() => server.kill());

const answers = new Map<number, (result: any) => void>();
let requests = 0;
let input = Buffer.alloc(0);
server.stdout.on("data", (data) => {
  input = Buffer.concat([input, data]);
  for (;;) {
    const head = input.indexOf("\r\n\r\n");
    const length = Number(/Content-Length: (\d+)/i.exec(input.toString("latin1", 0, head))?.[1]);
    if (head < 0 || input.length < head + 4 + length) return;
    const message = JSON.parse(input.toString("utf8", head + 4, head + 4 + length));
    input = input.subarray(head + 4 + length);
    // The server asks for settings, of which this client has none.
    if (message.method && message.id !== undefined)
      send({ id: message.id, result: message.params?.items?.map(() => null) ?? null });
    else answers.get(message.id)?.(message.result);
  }
});
function send(message: object) {
  const text = JSON.stringify({ jsonrpc: "2.0", ...message });
  server.stdin.write(`Content-Length: ${Buffer.byteLength(text)}\r\n\r\n${text}`);
}
const ask = (method: string, params: object) =>
  new Promise<any>((resolve) => {
    answers.set(++requests, resolve);
    send({ id: requests, method, params });
  });

/** What is offered at the `|` of each line of a program. */
async function offered(lines: string[]): Promise<string[][]> {
  await ask("initialize", {
    processId: process.pid,
    rootUri: pathToFileURL(".").href,
    capabilities: { textDocument: { completion: {} } },
  });
  send({ method: "initialized", params: {} });
  const program = [
    'import { defineModel, defineRobot, spaces } from "../src/node.js";',
    ...lines.map((line) => line.replace("|", "")),
  ];
  const textDocument = { uri, languageId: "typescript", version: 1, text: program.join("\n") };
  send({ method: "textDocument/didOpen", params: { textDocument } });
  const all = [];
  for (const [i, line] of lines.entries()) {
    const position = { line: i + 1, character: line.indexOf("|") };
    const found = await ask("textDocument/completion", { textDocument: { uri }, position });
    all.push((found?.items ?? found ?? []).map((item: { label: string }) => item.label));
  }
  return all;
}

test("kinds, roles, commands and safe behaviours complete", { timeout: 60_000 }, async () => {
  const cases: Record<string, string[]> = {
    'defineRobot({ name: "a", parts: { w: { kind: "|" } } });': [
      "joints",
      "camera",
      "gripper",
      "velocity",
    ],
    'defineRobot({ name: "a", parts: { w: { kind: "|", hz: 5 } } });': ["joints", "camera"],
    'defineRobot({ name: "a", parts: { w: { kind: "joints", count: 1, hz: 5, command: "|" } } });':
      ["position", "velocity"],
    'defineRobot({ name: "a", parts: { w: { kind: "joints", count: 1, hz: 5, command: "position", safe: "|" } } });':
      ["stop", "hold"],
    'defineModel({ spec: { input: { role: "|" }, output: { role: "action/gripper", dim: 1 } }, predict: () => [0] });':
      ["proprio/joint_pos", "image/primary", "text/instruction"],
    'defineModel({ spec: { input: { at: { role: "|", dim: 3 } }, output: { role: "action/gripper", dim: 1 } }, predict: () => [0] });':
      ["proprio/joint_pos"],
    'defineModel({ spec: { input: { role: "proprio/gripper", dim: 1 }, output: { role: "|" } }, predict: () => [0] });':
      ["action/joint_pos", "action/gripper"],
    'spaces.box(0, 1, [1], { role: "|" });': [
      "proprio/joint_pos",
      "image/primary",
      "action/gripper",
    ],
  };
  const found = await offered(Object.keys(cases));
  Object.entries(cases).forEach(([line, wanted], i) =>
    assert.deepEqual(
      wanted.filter((label) => !found[i]!.includes(label)),
      [],
      `${line} offers ${found[i]}`,
    ),
  );
});
