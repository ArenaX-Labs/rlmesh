// One Worker per traffic class, each with its own WebSocket and wasm instance, so a camera never
// holds up the joints or the commands.

import { ControlSession, initSync, Streams } from '../pkg/rlmesh.js';
import { protocols, ReconnectingSocket } from './socket.js';
import type { Mode, PartInfo, RawSample } from './types.js';

type Cause = 'released' | 'taken' | 'disconnected' | 'closed';
interface Init { op: 'init'; cls: string; module: WebAssembly.Module; url: string; token?: string; priority: string }
/** The host's snapshot and this connection's clock, which the control Worker passes to the others. */
interface Share { op: 'share'; state?: Uint8Array; offsetMs: number }
export type ToWorker =
  | Init | Share
  | { op: 'subscribe' | 'unsubscribe'; path: string }
  | { op: 'lease' | 'release'; id: number; path: string }
  | { op: 'verb'; id: number; verb: string; arg: string }
  | { op: 'drive'; id: number; path: string; values: Float64Array | null; hz: number };
export type FromWorker =
  | Share
  | { op: 'state'; mode: Mode; modeReason: string; parts: PartInfo[] }
  | { op: 'ready' }
  | { op: 'attached'; id: string }
  | { op: 'sample'; path: string; sample: RawSample }
  | { op: 'answer'; id: number; error?: string; code?: string }
  | { op: 'refused'; path: string; reason: string }
  | { op: 'warning'; reason: string }
  | { op: 'lease_ended'; id: number; cause: Cause; reason: string }
  | { op: 'closed'; code: number; reason: string; final: boolean }
  | { op: 'fatal'; reason: string };

const browser = typeof (globalThis as any).WorkerGlobalScope !== 'undefined';
const parent = browser ? null : (await import('node:worker_threads')).parentPort!;
const post = (m: FromWorker, transfer: Transferable[] = []) => (parent ? parent.postMessage(m, transfer as any) : (globalThis as any).postMessage(m, transfer));
const now = () => performance.timeOrigin + performance.now();

/** `f`, which drops what the wasm refuses. A wasm trap ends the session: the instance is unusable after one. */
const guard = <A extends unknown[]>(f: (...a: A) => void) => (...a: A) => {
  try {
    f(...a);
  } catch (e) {
    if (e instanceof WebAssembly.RuntimeError) post({ op: 'fatal', reason: e.message });
    else console.warn('rlmesh:', (e as Error).message);
  }
};

function data(init: Init) {
  const streams = new Streams();
  const paths: string[] = [];
  const wanted = new Set<string>();
  let ready = false;

  /** Subscribes, once the host's snapshot has the path: one that just joined arrives with the next. */
  const subscribe = guard((path: string) => {
    let id = paths.indexOf(path);
    if (id < 0) {
      streams.add_stream(path);
      id = paths.push(path) - 1;
    }
    socket.send(JSON.stringify({ type: 'subscribe', id, path }));
  });
  const unsubscribe = (path: string) => void socket.send(JSON.stringify({ type: 'unsubscribe', id: paths.indexOf(path) }));
  const socket = new ReconnectingSocket(init.url, protocols(init.token), {
    open: () => ready && wanted.forEach(subscribe),
    close: (code, reason, final) => post({ op: 'closed', code, reason, final }),
    message: guard((m) => {
      if (typeof m === 'string') {
        const refusal = JSON.parse(m) as { type: string; id?: number; message: string };
        if (refusal.type === 'error' && refusal.id !== undefined) post({ op: 'refused', path: paths[refusal.id]!, reason: refusal.message });
        return;
      }
      const s = streams.decode(new Uint8Array(m), now()) as (RawSample & { id: number; format: string; width: number; height: number }) | undefined;
      if (!s) return;
      const { id, format, width, height, ...sample } = s;
      const send = (image?: ImageBitmap) => post({ op: 'sample', path: paths[id]!, sample: image ? { ...sample, image } : sample }, [sample.data.buffer, ...(image ? [image] : [])] as Transferable[]);
      if (!browser || (format !== 'jpeg' && format !== 'rgb8')) return send();
      const bytes = sample.data as Uint8Array<ArrayBuffer>;
      createImageBitmap(format === 'jpeg' ? new Blob([bytes], { type: 'image/jpeg' }) : rgba(bytes, width, height)).then(send, () => send());
    }),
  });
  return (m: ToWorker) => {
    if (m.op === 'share') {
      streams.set_clock(m.offsetMs);
      if (!m.state) return;
      const again = streams.set_state(m.state);
      for (const path of again) unsubscribe(path);
      const first = !ready;
      ready = true;
      wanted.forEach((path) => (first || !paths.includes(path) || again.includes(path)) && subscribe(path));
    } else if (m.op === 'subscribe') {
      wanted.add(m.path);
      if (ready) subscribe(m.path);
    } else if (m.op === 'unsubscribe') {
      wanted.delete(m.path);
      unsubscribe(m.path);
    }
  };
}

function rgba(rgb: Uint8Array, width: number, height: number): ImageData {
  const out = new ImageData(width, height);
  for (let i = 0, j = 0; i < rgb.length; j++) out.data[j] = j % 4 === 3 ? 255 : rgb[i++]!;
  return out;
}

function control(init: Init) {
  const session = new ControlSession();
  const drives = new Map<string, ReturnType<typeof setInterval>>();
  /** The page's own number for the lease it has, or asks for, on each path. */
  const mine = new Map<string, number>();
  const asked = new Map<number, number>();
  let attached = false;
  let active = false;
  let bound = false;
  /** This connection's name, until the session has heard it. */
  let joined: string | undefined;
  let ready = false;
  let shared = 0;

  const stop = (path: string) => {
    clearInterval(drives.get(path));
    drives.delete(path);
  };
  const ended = (path: string, cause: Cause, reason: string) => {
    stop(path);
    const id = mine.get(path);
    mine.delete(path);
    if (id !== undefined) post({ op: 'lease_ended', id, cause, reason });
  };
  const release = (path: string) => {
    stop(path);
    mine.delete(path);
    const frame = session.release(path);
    if (frame) socket.send(frame);
  };
  const ask = (id: number, request: () => Uint8Array) => {
    try {
      const frame = request();
      asked.set(new DataView(frame.buffer, frame.byteOffset).getUint32(1, true), id);
      if (!attached || !socket.send(frame)) throw new Error('not connected');
    } catch (e) {
      if (e instanceof WebAssembly.RuntimeError) throw e;
      post({ op: 'answer', id, error: (e as Error).message });
    }
  };
  const socket = new ReconnectingSocket(init.url, protocols(init.token), {
    open: () => void socket.send(JSON.stringify({ type: 'hello', priority: init.priority })),
    close: guard((code, reason, final) => {
      attached = bound = false;
      asked.clear();
      for (const path of session.lease_paths()) {
        session.forget(path);
        ended(path, 'disconnected', 'the connection dropped');
      }
      post({ op: 'closed', code, reason, final });
    }),
    message: guard((m) => {
      if (typeof m === 'string') {
        const hello = JSON.parse(m) as { type: string; participant: string; message?: string };
        if (hello.type === 'error') post({ op: 'warning', reason: hello.message ?? 'the gateway failed' });
        if (hello.type !== 'hello') return;
        session.set_participant(hello.participant);
        attached = true;
        joined = hello.participant;
        beat(0);
        return;
      }
      const bytes = new Uint8Array(m);
      const e = session.on_frame(bytes, now()) as any;
      for (const lost of e.revoked ?? []) ended(lost.path, 'taken', lost.reason);
      if (e.changed) {
        active = e.mode === 'active';
        bound = e.bound || e.parts.length === 0 || init.priority === 'observer';
        post({ op: 'state', mode: e.mode, modeReason: e.modeReason, parts: e.parts });
      }
      // Connected is when a part can be taken, which is once the host knows what this connection may command.
      if (bound && joined !== undefined) {
        post({ op: 'attached', id: joined });
        joined = undefined;
      }
      if (e.revoked) for (const frame of session.orphans(now())) socket.send(frame);
      if (e.type === 'state' && (e.changed || now() - shared > 250)) {
        shared = now();
        const state = bytes.slice(1);
        post({ op: 'share', state, offsetMs: session.offset_ms(now()) }, [state.buffer]);
      }
      const offsetMs = session.offset_ms(now());
      if (!ready && bound && !Number.isNaN(offsetMs)) {
        ready = true;
        post({ op: 'share', offsetMs });
        post({ op: 'ready' });
      }
      const id = asked.get(e.request);
      if (id !== undefined) {
        asked.delete(e.request);
        if (e.again && mine.get(e.again) === id) return ask(id, () => session.request_lease(e.again, now()));
        // `LeaseBusy` as every binding names it: `LEASE_BUSY`.
        post({ op: 'answer', id, error: e.error, code: e.code?.replace(/\B[A-Z]/g, '_$&').toUpperCase() });
      }
    }),
  });

  // Heartbeats hold the leases and keep the clock: quick ones first, so the clock settles.
  let timer: ReturnType<typeof setTimeout>;
  const beat = guard((n: number) => {
    clearTimeout(timer);
    if (!attached) return;
    socket.send(session.heartbeat(now()));
    for (const path of session.expired(now())) {
      ended(path, 'taken', 'it lapsed: this connection was silent for too long');
      release(path);
    }
    timer = setTimeout(beat, n < 8 ? 10 : 50, n + 1);
  });

  return (m: ToWorker) => {
    switch (m.op) {
      case 'lease':
        mine.set(m.path, m.id);
        return ask(m.id, () => session.request_lease(m.path, now()));
      case 'verb':
        return ask(m.id, () => session.verb(m.verb, m.arg));
      case 'release':
        return mine.get(m.path) === m.id ? release(m.path) : undefined;
      case 'drive': {
        if (mine.get(m.path) !== m.id) return;
        stop(m.path);
        const { path, values, hz } = m;
        if (!values) return;
        const command = guard(() => {
          if (active && socket.isOpen && session.holds(path, now())) socket.send(session.command(path, values, 1000 / hz, now()));
        });
        command();
        drives.set(path, setInterval(command, 1000 / hz));
      }
    }
  };
}

let handle: ((m: ToWorker) => void) | undefined;
const receive = guard((m: ToWorker) => {
  if (m.op !== 'init') return handle?.(m);
  try {
    initSync({ module: m.module });
    handle = m.cls === 'control' ? control(m) : data(m);
  } catch (e) {
    post({ op: 'fatal', reason: String(e) });
  }
});
if (parent) parent.on('message', receive);
else (globalThis as any).onmessage = (e: MessageEvent) => receive(e.data);
