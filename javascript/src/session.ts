import { RLMeshError, type ErrorCode } from './error.js';
import type { Parts, Robot } from './parts.js';
import { LivePart, mismatch, type Link, type RemotePart } from './remote-part.js';
import type { ConnectOptions, Mode } from './types.js';
import type { FromWorker, ToWorker } from './worker.js';

type Class = 'control' | 'state' | 'bulk';
const CLASSES: readonly Class[] = ['control', 'state', 'bulk'];
const ANSWER_MS = 5000;
/** How the gateway closes a socket that it will not have again. */
const FINAL: Record<number, ErrorCode> = { 4401: 'TOKEN', 4403: 'FORBIDDEN' };

/** Workers and wasm, as a page or Node has them. */
export interface Platform {
  worker(name: string, onMessage: (m: FromWorker) => void, onError: (reason: string) => void): { post(m: ToWorker, transfer?: Transferable[]): void; terminate(): void };
  module(): Promise<WebAssembly.Module>;
}

/** A session, joined through its gateway. `connect` gives one. */
export class Session implements Disposable {
  /** This connection's name in the session. It changes when the connection does. */
  id = '';
  mode: Mode = 'disarmed';
  /** Why the session is in that mode. */
  modeReason = '';
  /** False while a lost connection is being made again. No part is yours after that. */
  connected = false;
  /** Every part of every robot in the session, by `{robot}/{part}`, for a page that does not know its robot. */
  parts: ReadonlyMap<string, RemotePart> = new Map();
  /** How many times anything here has changed, for a framework that wants a value to compare. */
  changes = 0;
  /** Why the session is over, once it is: it ended, or the token was refused. */
  ended?: RLMeshError;
  /** Settles when the session is over, with `ended`, or with nothing after `close()`. */
  readonly closed: Promise<RLMeshError | undefined>;

  /** Every part that ever was in the session. A robot that comes back finds its own. */
  private readonly known = new Map<string, LivePart>();
  private readonly workers = new Map<Class, ReturnType<Platform['worker']>>();
  private readonly listeners = new Set<() => void>();
  private readonly pending = new Map<number, { resolve(): void; reject(e: Error): void }>();
  private requests = 0;
  /** What the gateway last complained of. */
  private warning = '';
  private over = false;
  private settle!: (e?: RLMeshError) => void;
  private ready!: () => void;
  private readonly readyP = new Promise<void>((resolve) => (this.ready = resolve));

  private constructor(private readonly timeoutMs: number) {
    this.closed = new Promise((resolve) => (this.settle = resolve));
  }

  /** @internal */
  static async open(platform: Platform, url: string, options: ConnectOptions): Promise<Session> {
    const { timeoutMs = 5000, token, priority = 'model' } = options;
    const session = new Session(timeoutMs);
    const module = await platform.module();
    for (const cls of CLASSES) {
      const worker = platform.worker(cls, (m) => session.on(cls, m), (reason) => session.finish(new RLMeshError('WORKER', `the ${cls} worker failed: ${reason}`)));
      session.workers.set(cls, worker);
      worker.post({ op: 'init', cls, module, url: `${url.replace(/\/$/, '')}/${cls}`, token, priority });
    }
    const timer = setTimeout(() => session.finish(new RLMeshError('TIMEOUT', `no session at ${url} within ${timeoutMs} ms${session.warning}`)), timeoutMs);
    const failed = await Promise.race([session.readyP, session.closed]);
    clearTimeout(timer);
    if (failed) throw failed;
    return session;
  }

  /** Calls `render` now, and again whenever anything you can read here or on a part has changed. Returns how to stop. */
  readonly onChange = (render: () => void): (() => void) => {
    this.listeners.add(render);
    render();
    return () => this.listeners.delete(render);
  };

  /**
   * The parts of `robot`, by the names its description gives them. Waits for the robot to join. Rejects
   * when the robot in the session is not as described, and says where they differ.
   */
  async robot<P extends Parts>(robot: Robot<P>): Promise<{ readonly [K in keyof P]: RemotePart<P[K]> }> {
    const paths = Object.keys(robot.parts).map((name) => [name, `${robot.name}/${name}`] as const);
    await this.until(() => paths.every(([, path]) => this.parts.has(path)), () => `${robot.name} is not in the session: ${paths.find(([, path]) => !this.parts.has(path))?.[1]} is missing`);
    for (const [name, path] of paths) {
      const differs = mismatch(this.known.get(path)!.info, robot.parts[name]!);
      if (differs) throw new RangeError(differs);
    }
    return Object.fromEntries(paths.map(([name, path]) => [name, this.known.get(path)])) as never;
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

  /** Waits for `done`, which is looked at again at each change. */
  private until(done: () => boolean, missing: () => string): Promise<void> {
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => finish(() => reject(new RLMeshError('TIMEOUT', missing()))), this.timeoutMs);
      const look = () => {
        if (done()) finish(resolve);
        else if (this.over) finish(() => reject(new RLMeshError('CLOSED', 'the session is closed')));
      };
      const finish = (settle: () => void) => (clearTimeout(timer), this.listeners.delete(look), settle());
      this.listeners.add(look);
      look();
    });
  }

  private async verb(verb: string, arg = ''): Promise<void> {
    await this.ask((id) => ({ op: 'verb', id, verb, arg }));
  }

  /** Sends a request with a number of its own, and resolves with that number once the host agreed. */
  private ask(message: (id: number) => ToWorker): Promise<number> {
    const id = ++this.requests;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new RLMeshError('TIMEOUT', `the session host did not answer within ${ANSWER_MS / 1000} s`));
      }, ANSWER_MS);
      this.pending.set(id, { resolve: () => (clearTimeout(timer), resolve(id)), reject: (e) => (clearTimeout(timer), reject(e)) });
      this.workers.get('control')?.post(message(id));
      if (this.over) this.pending.get(id)!.reject(new RLMeshError('CLOSED', 'the session is closed'));
    });
  }

  private readonly link: Link = {
    post: (to, message) => this.workers.get(to)?.post(message),
    ask: (message) => this.ask(message),
    changed: () => this.changed(),
  };

  private changed() {
    this.changes++;
    for (const listener of [...this.listeners]) listener();
  }

  private on(cls: Class, m: FromWorker) {
    if (this.over) return;
    switch (m.op) {
      case 'sample':
        return this.stream(m.path, (part, played) => part.receive(m.sample, played));
      case 'refused':
        return this.stream(m.path, (part) => part.fail(new RLMeshError('FAILED', `${m.path}: ${m.reason}`)));
      case 'answer': {
        const pending = this.pending.get(m.id);
        this.pending.delete(m.id);
        if (m.error) pending?.reject(new RLMeshError((m.code as ErrorCode) ?? 'FAILED', m.error));
        else pending?.resolve();
        return;
      }
      case 'state': {
        this.mode = m.mode;
        this.modeReason = m.modeReason;
        const now = new Map(m.parts.map((info) => [info.path, info]));
        for (const [path, info] of now) if (!this.known.has(path)) this.known.set(path, new LivePart(info, this.link));
        for (const [path, part] of this.known) part.update(now.get(path));
        this.parts = new Map([...now.keys()].map((path) => [path, this.known.get(path)! as RemotePart]));
        return this.changed();
      }
      case 'ready':
        return this.ready();
      case 'share':
        for (const other of ['state', 'bulk'] as const) this.workers.get(other)?.post(m);
        return;
      case 'attached':
        this.id = m.id;
        this.connected = true;
        return this.changed();
      case 'lease_ended':
        if (m.cause !== 'released') for (const part of this.known.values()) part.lose(m.id, { cause: m.cause, reason: m.reason });
        return;
      case 'warning':
        this.warning = `: ${m.reason}`;
        return;
      case 'closed':
        if (m.final) return this.finish(new RLMeshError(FINAL[m.code] ?? 'ENDED', m.reason || `closed with ${m.code}`));
        if (cls !== 'control') return;
        this.connected = false;
        this.refusePending(new RLMeshError('DISCONNECTED', 'the connection dropped'));
        return this.changed();
      case 'fatal':
        return this.finish(new RLMeshError('WORKER', `the ${cls} worker failed: ${m.reason}`));
    }
  }

  /** The part that `path` is a stream of: its own, or the commands it plays. */
  private stream(path: string, f: (part: LivePart, played: boolean) => void) {
    const own = path.replace(/\/_applied$/, '');
    const part = this.known.get(own);
    if (part) f(part, own !== path);
  }

  private refusePending(error: RLMeshError) {
    for (const p of this.pending.values()) p.reject(error);
    this.pending.clear();
  }

  private finish(error?: RLMeshError) {
    if (this.over) return;
    this.over = true;
    this.ended = error;
    this.connected = false;
    for (const part of this.known.values()) part.fail(error);
    this.refusePending(error ?? new RLMeshError('CLOSED', 'the session is closed'));
    for (const worker of this.workers.values()) worker.terminate();
    this.settle(error);
    this.changed();
  }
}
