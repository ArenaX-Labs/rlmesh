// The script of each background worker: it starts the wasm, and then does the work of its channel.

import { initSync } from "../pkg/rlmesh.js";
import { controlWorker } from "./control-worker.js";
import type { FromWorker, ToWorker, WorkerPort } from "./messages.js";
import { streamWorker } from "./stream-worker.js";

const inBrowser = typeof (globalThis as any).WorkerGlobalScope !== "undefined";
const nodeParent = inBrowser ? null : (await import("node:worker_threads")).parentPort!;

const port: WorkerPort = {
  post(message: FromWorker, transfer: Transferable[] = []) {
    if (nodeParent) nodeParent.postMessage(message, transfer as any);
    else (globalThis as any).postMessage(message, transfer);
  },
  guard:
    (f) =>
    (...args) => {
      try {
        f(...args);
      } catch (error) {
        if (error instanceof WebAssembly.RuntimeError)
          port.post({ op: "fatal", reason: error.message });
        else console.warn("rlmesh:", (error as Error).message);
      }
    },
};

let handle: ((message: ToWorker) => void) | undefined;
const receive = port.guard((message: ToWorker) => {
  if (message.op !== "init") return handle?.(message);
  try {
    initSync({ module: message.module });
    handle =
      message.channel === "control"
        ? controlWorker(message, port)
        : streamWorker(message, port, inBrowser);
  } catch (error) {
    port.post({ op: "fatal", reason: String(error) });
  }
});
if (nodeParent) nodeParent.on("message", receive);
else (globalThis as any).onmessage = (event: MessageEvent) => receive(event.data);
