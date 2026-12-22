import { Session, type Platform } from "./session.js";
import type { ConnectOptions } from "./types.js";

export { RLMeshError, type ErrorCode } from "./error.js";
export { defineRobot, type Part, type Parts, type Robot } from "./parts.js";
export type { Subscription } from "./readers.js";
export type {
  Image,
  LostPart,
  PartValue,
  ReadOptions,
  RemotePart,
  Sample,
  SamplesOptions,
} from "./remote-part.js";
export type { Session } from "./session.js";
export type { ConnectOptions, Field, Mode, PartInfo, Priority } from "./types.js";

const platform = (options: ConnectOptions): Platform => ({
  worker(name, onMessage, onError) {
    const worker = new Worker(options.workerUrl ?? new URL("./worker.js", import.meta.url), {
      type: "module",
      name: `rlmesh-${name}`,
    });
    worker.onmessage = (event) => onMessage(event.data);
    worker.onerror = (event) => onError(event.message);
    return { post: (message) => worker.postMessage(message), terminate: () => worker.terminate() };
  },
  module: async () =>
    WebAssembly.compile(
      await (
        await fetch(options.wasmUrl ?? new URL("./rlmesh_bg.wasm", import.meta.url))
      ).arrayBuffer(),
    ),
});

/** The token of a page opened through the gateway's link, moved out of the address bar. */
function pageToken(): string | undefined {
  const token = new URLSearchParams(location.hash.slice(1)).get("t");
  if (token) {
    sessionStorage.setItem("rlmesh.token", token);
    history.replaceState(history.state, "", location.pathname + location.search);
  }
  return sessionStorage.getItem("rlmesh.token") ?? undefined;
}

/** Join the session of the gateway that served this page, or of the one at `url`. */
export function connect(options: ConnectOptions = {}): Promise<Session> {
  const { url, token = url === undefined ? pageToken() : undefined } = options;
  return Session.open(platform(options), url ?? location.origin.replace(/^http/, "ws"), {
    ...options,
    token,
  });
}
