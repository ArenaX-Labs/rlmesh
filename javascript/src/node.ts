// `rlmesh` in Node and Electron: hosts, robots and recorders in this process over the native
// addon, and the browser's `connect` through a gateway.

import { readFile } from 'node:fs/promises';
import { Worker } from 'node:worker_threads';
import { Session, type Platform } from './session.js';
import type { ConnectOptions } from './types.js';

export { SessionError } from './error.js';
export type { Numbers, TypedArray } from './arrays.js';
export { Host, SessionRecorder, type RecordStats } from './host.js';
export type { Part, Parts, PartSample } from './parts.js';
export { Robot, type ControlOptions, type EdgeStats, type Handler, type RobotOptions } from './robot.js';
export type { Subscription } from './queue.js';
export type { Lease, LeaseEnd, Session } from './session.js';
export type * from './types.js';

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
export function connect(url: string, opts: ConnectOptions = {}): Promise<Session> {
  return Session.open(platform(opts), url, opts);
}
