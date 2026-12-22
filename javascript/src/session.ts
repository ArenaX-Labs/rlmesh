import { SessionError, type SessionErrorCode } from './error.js';
import { Subscription } from './queue.js';
import type { ConnectOptions, Mode, Priority, RemotePart, Sample, SubscribeOptions } from './types.js';
import type { FromWorker, ToWorker } from './worker.js';

type Class = 'control' | 'state' | 'bulk';
const CLASSES: readonly Class[] = ['control', 'state', 'bulk'];

export interface Platform {
  worker(name: string, onMessage: (m: FromWorker) => void, onError: (reason: string) => void): { post(m: ToWorker, transfer?: Transferable[]): void; terminate(): void };
  module(): Promise<WebAssembly.Module>;
}

/** Why a lease ended. */
export interface LeaseEnd {
  cause: 'released' | 'taken' | 'disconnected' | 'closed';
  reason: string;
}

/** Command of one part. The robot runs the part's safe behaviour when commands stop. */
export class Lease implements Disposable {
  /** Settles when this lease ends, however it ends. */
  readonly ended: Promise<LeaseEnd>;
  private end!: (e: LeaseEnd) => void;
  private live = true;

  /** @internal */
  constructor(readonly path: string, readonly id: number, private readonly length: number, private readonly post: (m: ToWorker) => void, private readonly forget: () => void) {
    this.ended = new Promise((resolve) => (this.end = resolve));
  }

  get active() {
    return this.live;
  }

  /** Command `values`, the part's command fields one after another, `hz` times a second (10 or more, so that the robot does not stop between two) until the next `drive`. Null stops. */
  drive(values: ArrayLike<number> | null, opts: { hz?: number } = {}): void {
    const hz = opts.hz ?? 100;
    if (!(hz >= 10 && hz <= 1000)) throw new RangeError(`hz ${hz}: 10 to 1000`);
    if (values && values.length !== this.length) throw new RangeError(`${this.path} takes ${this.length} numbers, not ${values.length}`);
    if (!this.live) throw new SessionError('LEASE_ENDED', `the lease on ${this.path} has ended`);
    this.post({ op: 'drive', id: this.id, path: this.path, values: values && Float64Array.from(values), hz });
  }

  /** Give the part back. */
  release(): void {
    if (this.live) this.post({ op: 'release', id: this.id, path: this.path });
    this._end({ cause: 'released', reason: 'released' });
  }
  [Symbol.dispose]() {
    this.release();
  }

  /** @internal */
  _end(e: LeaseEnd) {
    if (!this.live) return;
    this.live = false;
    this.end(e);
    this.forget();
  }
}

/** A session, joined through its gateway. */
export class Session implements Disposable {
  /** This connection's name in the session. It changes when the connection does. */
  id = '';
  mode: Mode = 'disarmed';
  /** Why the session is in that mode. */
  modeReason = '';
  /** Every part of every robot in the session, by path. */
  parts: ReadonlyMap<string, RemotePart> = new Map();
  /** False while a lost connection is being made again. Leases do not survive it. */
  connected = false;
  /** Settles when the session is over: it ended, the token was refused, or `close()`. */
  readonly closed: Promise<SessionError | undefined>;

  private readonly workers = new Map<Class, ReturnType<Platform['worker']>>();
  private readonly listeners = new Set<() => void>();
  private readonly readers = new Map<string, Set<Subscription<Sample>>>();
  private readonly leases = new Map<string, Lease>();
  private readonly pending = new Map<number, { resolve(): void; reject(e: Error): void }>();
  private requests = 0;
  /** What the gateway last complained of. */
  private warning = '';
  private over = false;
  private settle!: (e?: SessionError) => void;
  private ready!: () => void;
  private readonly readyP = new Promise<void>((resolve) => (this.ready = resolve));

  private constructor() {
    this.closed = new Promise((resolve) => (this.settle = resolve));
  }

  /** @internal */
  static async open(platform: Platform, url: string, opts: ConnectOptions): Promise<Session> {
    const session = new Session();
    const module = await platform.module();
    for (const cls of CLASSES) {
      const worker = platform.worker(cls, (m) => session.on(cls, m), (reason) => session.finish(new SessionError('WORKER', `the ${cls} worker failed: ${reason}`)));
      session.workers.set(cls, worker);
      worker.post({ op: 'init', cls, module, url: `${url.replace(/\/$/, '')}/${cls}`, token: opts.token, priority: opts.priority ?? 'model' });
    }
    const ms = opts.timeoutMs ?? 5000;
    const timer = setTimeout(() => session.finish(new SessionError('TIMEOUT', `no session at ${url} within ${ms} ms${session.warning}`)), ms);
    const failed = await Promise.race([session.readyP, session.closed]);
    clearTimeout(timer);
    if (failed) throw failed;
    return session;
  }

  /** Call `listener` whenever the mode, the parts, who holds them or the connection changes. Returns how to stop. */
  onChange(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  /** A part's samples as they arrive. */
  subscribe(path: string, opts: SubscribeOptions = {}): Subscription<Sample> {
    const part = this.part(path);
    const cls = part.bulk && !opts.applied ? 'bulk' : 'state';
    if (opts.applied && !part.command) throw new RangeError(`${path} takes no commands`);
    const stream = opts.applied ? `${path}/_applied` : path;
    const readers = this.readers.get(stream) ?? new Set();
    this.readers.set(stream, readers);
    const sub = new Subscription<Sample>(
      opts.maxQueue ?? (cls === 'bulk' ? 1 : 1024),
      () => {
        opts.signal?.removeEventListener('abort', close);
        if (readers.delete(sub) && !readers.size) this.workers.get(cls)?.post({ op: 'unsubscribe', path: stream });
      },
      (dropped) => dropped.image?.close(),
    );
    const close = () => sub.close();
    opts.signal?.addEventListener('abort', close);
    readers.add(sub);
    if (readers.size === 1) this.workers.get(cls)!.post({ op: 'subscribe', path: stream });
    if (opts.signal?.aborted || this.over) close();
    return sub;
  }

  /** Take command of a part, from any lower class that holds it. */
  async lease(path: string): Promise<Lease> {
    const fields = this.part(path).command?.fields;
    if (!fields) throw new RangeError(`${path} takes no commands`);
    if (this.leases.has(path)) throw new SessionError('LEASE_HELD', `this connection holds ${path}, or is asking for it`);
    const id = ++this.requests;
    const length = fields.reduce((n, f) => n + f.length, 0);
    const lease = new Lease(path, id, length, (m) => this.workers.get('control')?.post(m), () => this.leases.delete(path));
    this.leases.set(path, lease);
    try {
      await this.ask({ op: 'lease', id, path });
    } catch (e) {
      lease.release();
      throw e;
    }
    return lease;
  }

  /** Let the session's robots be commanded. */
  arm(): Promise<void> {
    return this.verb('arm');
  }
  disarm(): Promise<void> {
    return this.verb('disarm');
  }
  /** Let a robot that stopped on its own be commanded again. */
  rearm(robot: string): Promise<void> {
    return this.verb('rearm', robot);
  }
  /** Stop every robot in the session. Only a robot itself can clear it. */
  estop(reason = 'estop'): Promise<void> {
    return this.verb('estop', reason);
  }

  close(): void {
    this.finish();
  }
  [Symbol.dispose]() {
    this.close();
  }

  private part(path: string): RemotePart {
    const part = this.parts.get(path);
    if (!part) throw new RangeError(`no part ${path}; the session has ${[...this.parts.keys()].join(', ') || 'none'}`);
    return part;
  }

  private verb(verb: string, arg = ''): Promise<void> {
    return this.ask({ op: 'verb', id: ++this.requests, verb, arg });
  }

  private ask(m: { op: 'lease'; id: number; path: string } | { op: 'verb'; id: number; verb: string; arg: string }): Promise<void> {
    const { id } = m;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new SessionError('TIMEOUT', 'the session host did not answer within 5 s'));
      }, 5000);
      const settle = <T extends unknown[]>(f: (...a: T) => void) => (...a: T) => (clearTimeout(timer), f(...a));
      this.pending.set(id, { resolve: settle(resolve), reject: settle(reject) });
      this.workers.get('control')?.post(m);
      if (this.over) this.pending.get(id)!.reject(new SessionError('CLOSED', 'the session is closed'));
    });
  }

  private changed() {
    for (const listener of this.listeners) listener();
  }

  private on(cls: Class, m: FromWorker) {
    if (this.over) return;
    switch (m.op) {
      case 'sample': {
        const readers = this.readers.get(m.path);
        if (!readers?.size) return m.sample.image?.close();
        let first = true;
        for (const reader of readers) {
          // An image belongs to one reader; every other reader has the bytes.
          reader.push(first ? m.sample : { ...m.sample, data: m.sample.data.slice(), image: undefined });
          first = false;
        }
        break;
      }
      case 'answer': {
        const pending = this.pending.get(m.id);
        this.pending.delete(m.id);
        if (m.error) pending?.reject(new SessionError((m.code as SessionErrorCode) ?? 'SESSION', m.error));
        else pending?.resolve();
        break;
      }
      case 'state':
        this.mode = m.mode;
        this.modeReason = m.modeReason;
        this.parts = new Map(m.parts.map((part) => [part.path, part]));
        this.dropGone();
        this.changed();
        break;
      case 'ready':
        this.ready();
        break;
      case 'share':
        for (const other of ['state', 'bulk'] as const) this.workers.get(other)?.post(m);
        break;
      case 'attached':
        this.id = m.id;
        this.connected = true;
        this.changed();
        break;
      case 'lease_ended':
        for (const lease of [...this.leases.values()]) if (lease.id === m.id) lease._end({ cause: m.cause, reason: m.reason });
        break;
      case 'refused':
        for (const reader of [...(this.readers.get(m.path) ?? [])]) reader.fail(new SessionError('SESSION', `${m.path}: ${m.reason}`));
        break;
      case 'warning':
        this.warning = `: ${m.reason}`;
        break;
      case 'closed':
        if (m.final) this.finish(new SessionError(m.code === 4401 ? 'TOKEN' : m.code === 4403 ? 'FORBIDDEN' : 'ENDED', m.reason || `closed with ${m.code}`));
        else if (cls === 'control') {
          this.connected = false;
          for (const p of this.pending.values()) p.reject(new SessionError('DISCONNECTED', 'the connection dropped'));
          this.pending.clear();
          this.changed();
        }
        break;
      case 'fatal':
        this.finish(new SessionError('WORKER', `the ${cls} worker failed: ${m.reason}`));
    }
  }

  /** A robot that left takes its parts with it: their readers and leases end. */
  private dropGone() {
    for (const [stream, readers] of this.readers) {
      if (!this.parts.has(stream.replace(/\/_applied$/, ''))) for (const reader of [...readers]) reader.close();
    }
    for (const path of [...this.leases.keys()]) if (!this.parts.has(path)) this.leases.get(path)!._end({ cause: 'taken', reason: `${path} left the session` });
  }

  private finish(error?: SessionError) {
    if (this.over) return;
    for (const lease of [...this.leases.values()]) error ? lease._end({ cause: 'closed', reason: error.message }) : lease.release();
    this.over = true;
    this.connected = false;
    for (const readers of this.readers.values()) for (const reader of [...readers]) error ? reader.fail(error) : reader.close();
    for (const p of this.pending.values()) p.reject(error ?? new SessionError('CLOSED', 'the session is closed'));
    for (const worker of this.workers.values()) worker.terminate();
    this.settle(error);
    this.changed();
  }
}
