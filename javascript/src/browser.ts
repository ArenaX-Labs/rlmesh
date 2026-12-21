import { Session, type Platform } from './session.js';
import type { ConnectOptions } from './types.js';

export { SessionError } from './error.js';
export type { Subscription } from './queue.js';
export type { Lease, LeaseEnd, Session } from './session.js';
export type * from './types.js';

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

/** Join the session of the gateway at `url`, by default the one that served this page. */
export function connect(url?: string, opts: ConnectOptions = {}): Promise<Session> {
  const token = opts.token ?? (url === undefined ? pageToken() : undefined);
  return Session.open(platform(opts), url ?? location.origin.replace(/^http/, 'ws'), { ...opts, token });
}
