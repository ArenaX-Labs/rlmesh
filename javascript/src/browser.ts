import { Session, type Platform } from './session.js';
import type { ConnectOptions } from './types.js';

export { RLMeshError } from './error.js';
export type { Subscription } from './queue.js';
export { defineRobot, type Part, type Parts, type Robot } from './parts.js';
export type { Image, Loss, RemotePart, Sample, Seen } from './remote-part.js';
export type { Session } from './session.js';
export type { ConnectOptions, Field, Mode, PartInfo, Priority } from './types.js';

const platform = (opts: ConnectOptions): Platform => ({
  worker(name, onMessage, onError) {
    const worker = new Worker(opts.workerUrl ?? new URL('./worker.js', import.meta.url), { type: 'module', name: `rlmesh-${name}` });
    worker.onmessage = (e) => onMessage(e.data);
    worker.onerror = (e) => onError(e.message);
    return { post: (m, t = []) => worker.postMessage(m, t), terminate: () => worker.terminate() };
  },
  module: async () => WebAssembly.compile(await (await fetch(opts.wasmUrl ?? new URL('./rlmesh_bg.wasm', import.meta.url))).arrayBuffer()),
});

/** The token of a page opened through the gateway's link, moved out of the address bar. */
function pageToken(): string | undefined {
  const token = new URLSearchParams(location.hash.slice(1)).get('t');
  if (token) {
    sessionStorage.setItem('rlmesh.token', token);
    history.replaceState(history.state, '', location.pathname + location.search);
  }
  return sessionStorage.getItem('rlmesh.token') ?? undefined;
}

/** Join the session of the gateway that served this page, or of the one at `url`. */
export function connect(options: ConnectOptions = {}): Promise<Session> {
  const { url, token = url === undefined ? pageToken() : undefined } = options;
  return Session.open(platform(options), url ?? location.origin.replace(/^http/, 'ws'), { ...options, token });
}
