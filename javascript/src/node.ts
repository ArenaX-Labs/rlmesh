// `rlmesh` in Node and Electron: environments, models, robots and sessions over the native addon,
// and the browser's `connect` through a gateway.

import { readFile } from "node:fs/promises";
import { Worker } from "node:worker_threads";
import { Session, type Platform } from "./session.js";
import type { ConnectOptions } from "./types.js";

export type { DType, Numbers, TypedArray } from "./arrays.js";
export type { MaybePromise } from "./callbacks.js";
export { defineEnv, type Env, type EnvInstance, type ResetContext } from "./env.js";
export { RLMeshError, type ErrorCode } from "./error.js";
export {
  hostSession,
  recordSession,
  type HostedSession,
  type Recording,
  type SessionAddress,
} from "./host.js";
export { defineModel, type Episode, type Model } from "./model.js";
export {
  defineRobot,
  type CommandOf,
  type Part,
  type Parts,
  type PartSample,
  type Robot,
} from "./parts.js";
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
export {
  connectRobot,
  type CommandHandler,
  type ConnectedRobot,
  type EdgeStats,
  type Handlers,
  type ReadHandler,
  type RobotOptions,
} from "./robot.js";
export type {
  ActionPart,
  ActionRole,
  BoxMeaning,
  ImageRole,
  Rotation,
  StatePart,
  StateRole,
  TextRole,
} from "./roles.js";
export {
  run,
  type Advisory,
  type EpisodeResult,
  type EpisodeStart,
  type RunHooks,
  type RunOptions,
  type RunResult,
  type Span,
  type Step,
} from "./run.js";
export { serve, type ServeOptions, type Server } from "./serve.js";
export type { Session } from "./session.js";
export {
  spaces,
  type Box,
  type Discrete,
  type Given,
  type Received,
  type Space,
  type Text,
} from "./spaces.js";
export type { Input, Output, Spec } from "./spec.js";
export type { ConnectOptions, Field, Mode, PartInfo, Priority } from "./types.js";

const platform = (options: ConnectOptions): Platform => ({
  worker(name, onMessage, onError) {
    const worker = new Worker(
      new URL(options.workerUrl ?? new URL("./worker.js", import.meta.url)),
      // Not the program's own flags, of which `--input-type` stops a Worker.
      { name: `rlmesh-${name}`, execArgv: [] },
    );
    worker.on("message", onMessage);
    worker.on("error", (event) => onError(String(event)));
    return {
      post: (message) => worker.postMessage(message),
      terminate: () => void worker.terminate(),
    };
  },
  module: async () =>
    WebAssembly.compile(
      await readFile(new URL(options.wasmUrl ?? new URL("./rlmesh_bg.wasm", import.meta.url))),
    ),
});

/** Join a session through the gateway at `url`. */
export function connect(options: ConnectOptions & { url: string }): Promise<Session> {
  return Session.open(platform(options), options.url, options);
}
