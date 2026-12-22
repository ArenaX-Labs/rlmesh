// `rlmesh` in Node and Electron: environments, models, robots and sessions over the native addon,
// and the browser's `connect` through a gateway.

import { readFile } from 'node:fs/promises';
import { Worker } from 'node:worker_threads';
import { Session, type Platform } from './session.js';
import type { ConnectOptions } from './types.js';

export { RLMeshError, type ErrorCode } from './error.js';
export type { DType, Numbers, TypedArray } from './arrays.js';
export type { Maybe } from './call.js';
export { defineEnv, type Copy, type Env, type Start } from './env.js';
export type { ActionPart, ActionRole, BoxMeaning, ImageRole, Input, Output, Rotation, Spec, StatePart, StateRole, TextRole } from './meaning.js';
export { defineModel, type Episode, type Model } from './model.js';
export { run, type EpisodeResult, type RunHooks, type RunOptions, type RunResult, type Span, type Step } from './run.js';
export { serve, type ServeOptions, type Server } from './serve.js';
export { spaces, type Box, type Discrete, type Given, type Received, type Space, type Text } from './spaces.js';
export { hostSession, recordSession, type HostedSession, type Recording, type SessionAddress } from './host.js';
export { defineRobot, type CommandOf, type Part, type Parts, type PartSample, type Robot } from './parts.js';
export { connectRobot, type ConnectedRobot, type EdgeStats, type Handler, type Handlers, type RobotOptions } from './robot.js';
export type { Subscription } from './queue.js';
export type { Image, Loss, RemotePart, Sample, Seen } from './remote-part.js';
export type { Session } from './session.js';
export type { ConnectOptions, Field, Mode, PartInfo, Priority } from './types.js';

const platform = (opts: ConnectOptions): Platform => ({
  worker(name, onMessage, onError) {
    const worker = new Worker(new URL(opts.workerUrl ?? new URL('./worker.js', import.meta.url)), { name: `rlmesh-${name}` });
    worker.on('message', onMessage);
    worker.on('error', (e) => onError(String(e)));
    return { post: (m, t = []) => worker.postMessage(m, t as any), terminate: () => void worker.terminate() };
  },
  module: async () => WebAssembly.compile(await readFile(new URL(opts.wasmUrl ?? new URL('./rlmesh_bg.wasm', import.meta.url)))),
});

/** Join a session through the gateway at `url`. */
export function connect(options: ConnectOptions & { url: string }): Promise<Session> {
  return Session.open(platform(options), options.url, options);
}
