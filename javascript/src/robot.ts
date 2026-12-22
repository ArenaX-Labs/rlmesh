import { AsyncLocalStorage } from 'node:async_hooks';
import { addon, call, wait, type NativeRobot } from './addon.js';
import { pack, view, type Numbers, type TypedArray } from './arrays.js';
import type { Maybe } from './call.js';
import { RLMeshError } from './error.js';
import { address, type SessionAddress } from './host.js';
import { open } from './open.js';
import { partsJson, type CommandedPath, type CommandOf, type Part, type Parts, type PartSample, type Robot } from './parts.js';
import type { Mode } from './types.js';

/** What a robot does for one of its parts. */
export type Handler<P extends Part = Part> =
  | (P extends { command: string } ? Commanded<P> : never)
  | (P extends { command: string } ? never : Sensed<P>);
interface Sensed<P extends Part> {
  /** Called `hz` times a second: what to publish. */
  read(): Maybe<PartSample<P>>;
}
interface Commanded<P extends Part> extends Partial<Sensed<P>> {
  /** Send this command to the hardware. It is within the part's limits, and yours to keep. A gripper's is 0 closed to 1 open. */
  command(value: CommandOf<P>): unknown;
  /**
   * Commands stopped: do what the part says under `safe` (its name is `behaviour`). It is called once
   * each time commands stop, and before `control` ends if the last call was a command.
   */
  safe(behaviour: string): unknown;
}
/** A handler for every part that takes commands, and for any other part that is read. */
export type Handlers<P extends Parts> = { [K in CommandedPath<P>]: Handler<P[K]> } & { [K in Exclude<keyof P, CommandedPath<P>>]?: Handler<P[K]> };

/** How a part's commands arrived. */
export interface EdgeStats {
  accepted: number;
  /** Refused commands, by reason. */
  rejected: Record<string, number>;
  /** Why commands are refused for a clock's error, while they are. */
  clockRefused?: string;
  clamped: number;
  lost: number;
  lateMaxMs: number;
}

export interface RobotOptions {
  /** The session to join: one hosted here, or an address. None: the local session, hosted here when nothing else hosts it. */
  session?: SessionAddress;
  timeoutMs?: number;
}

/** How long a function of yours may still take once `control` has to end. */
const LAST_CALL_MS = 5000;

/** A command in the form `read` gives: one number, one boolean, an array, or arrays by field. */
function plain(kind: string, values: [string, TypedArray][]): unknown {
  if (values.length > 1) return Object.fromEntries(values);
  const array = values[0]![1];
  return kind === 'switch' ? array[0] === 1 : kind === 'gripper' || kind === 'value' ? array[0] : array;
}

/** Whether `work` settled within `ms`. */
async function settles(work: Promise<unknown>, ms: number): Promise<boolean> {
  let timer: NodeJS.Timeout | undefined;
  const late = new Promise<boolean>((resolve) => (timer = setTimeout(resolve, ms, false)));
  return Promise.race([work.then(() => true, () => true), late]).finally(() => clearTimeout(timer));
}

/** Join a session as `robot`. */
export async function connectRobot<P extends Parts>(robot: Robot<P>, options: RobotOptions = {}): Promise<ConnectedRobot<P>> {
  const native = await wait(() => addon().connectRobot(address(options.session), robot.name, partsJson(robot.parts), (options.timeoutMs ?? 10_000) / 1000));
  return new ConnectedRobot(robot, native);
}

/** A robot in a session: it publishes its parts and plays the commands that reach them. `connectRobot` gives one. */
export class ConnectedRobot<P extends Parts = Parts> implements AsyncDisposable {
  readonly name: string;
  private readonly parts: P;
  private readonly fields: NativeRobot['fields'];
  private readonly safe = new Map<string, () => Promise<void>>();
  /** The parts whose last call was a command. */
  private readonly moving = new Set<string>();
  private playing?: Promise<void>;
  /** Ends `control`. */
  private end?: () => void;
  private closing = false;
  /** Set in code that `control` runs, which must not wait for `control`. */
  private readonly inside = new AsyncLocalStorage<true>();

  /** @internal */
  constructor(robot: Robot<P>, private readonly native: NativeRobot) {
    this.name = robot.name;
    this.parts = robot.parts;
    this.fields = native.fields;
    open.add(this);
  }

  /** Where a model or another program reaches this robot. It holds the session's key: treat it as a password. */
  get address(): string {
    return this.native.address;
  }

  /** The session's mode, and why. */
  get mode(): Mode {
    return call(() => this.native.mode[0]) as Mode;
  }
  get modeReason(): string {
    return call(() => this.native.mode[1]);
  }

  /**
   * Publish one sample of a part that arrives by itself, where nothing can `read` it. Copies the values,
   * and never waits. A closed robot publishes nothing. `captureNs` is on `process.hrtime.bigint()`'s clock.
   */
  publish<K extends keyof P & string>(path: K, sample: PartSample<P[K]>, options: { captureNs?: bigint } = {}): void {
    if (this.closing) return;
    const fields = this.fields[path];
    if (!fields) throw new RangeError(`${this.name} has no part '${path}' (its parts: ${Object.keys(this.fields).join(', ')})`);
    const given = sample as unknown;
    const named = typeof given === 'object' && given !== null && !ArrayBuffer.isView(given) && !Array.isArray(given);
    if (!named && fields.length > 1) throw new TypeError(`${path} has fields ${fields.map((f) => f.name).join(', ')}`);
    const packed = fields.map((f) => {
      const value = named ? (given as Record<string, unknown>)[f.name] : given;
      if (value === undefined || value === null) throw new TypeError(`${path} needs ${f.name}`);
      if ((typeof value === 'string') !== (f.dtype === 'utf8')) throw new TypeError(`${path}.${f.name} is ${f.dtype}`);
      return typeof value === 'string' ? value : pack(`${path}.${f.name}`, value as Numbers, f.dtype, f.elements);
    });
    call(() => this.native.publish(path, packed, options.captureNs));
  }

  /** Publish a camera image that is already a JPEG, for a part with `encoding: 'jpeg'`. */
  publishJpeg(path: keyof P & string, jpeg: Uint8Array, options: { captureNs?: bigint } = {}): void {
    if (!this.closing) call(() => this.native.publishJpeg(path, jpeg, options.captureNs));
  }

  /**
   * Read the parts and publish them, and play the commands that reach them, until `signal`, `close()` or
   * Ctrl-C, and then resolve. Each part goes at its own rate, and one that is slow holds up no other.
   *
   * A part is told to be `safe` each time its commands stop, and before `control` ends for any reason. An
   * error thrown by your code ends it too, and `control` rejects with it once every part is safe. A
   * `safe` that throws is called again. If it keeps throwing, `control` rejects with the code `UNSAFE`.
   *
   * A process that dies, or a function that blocks the thread, leaves a motor on its last command. Give a
   * motor driven by velocity or torque a hardware watchdog.
   */
  control(handlers: Handlers<P>, options: { signal?: AbortSignal } = {}): Promise<void> {
    if (this.playing) return Promise.reject(new TypeError(`${this.name} already has a control loop`));
    this.playing = this.inside.run(true, () => this.play(handlers as unknown as Record<string, Partial<Commanded<Part>>>, options.signal)).finally(() => (this.playing = undefined));
    return this.playing;
  }

  private async play(handlers: Record<string, Partial<Commanded<Part>>>, signal?: AbortSignal): Promise<void> {
    const unknown = Object.keys(handlers).find((path) => !(path in this.parts));
    if (unknown !== undefined) throw new TypeError(`${this.name} has no part '${unknown}'`);
    /** The parts that are commanded one at a time, and how often to ask what is due. */
    const groups = new Map<string, { members: string[]; hz: number }>();
    for (const [path, part] of Object.entries(this.parts)) {
      if (!('command' in part) || !part.command) continue;
      const { command, safe } = handlers[path] ?? {};
      if (typeof command !== 'function' || typeof safe !== 'function') throw new TypeError(`control needs a command and a safe handler for ${path}`);
      this.safe.set(path, this.once(async () => void (await handlers[path]!.safe!(part.safe))));
      const name = part.group ? `group ${part.group}` : `part ${path}`;
      const group = groups.get(name) ?? { members: [], hz: 0 };
      groups.set(name, { members: [...group.members, path], hz: Math.max(group.hz, part.controlHz ?? part.hz) });
    }

    let failed: { error: unknown } | undefined;
    const over = new Promise<void>((resolve) => (this.end = resolve));
    /** Repeats `work` until the end. What it throws ends everything, unless closing the robot is what made it throw. */
    const repeat = async (hz: number, work: () => Promise<void>) => {
      let ended = signal?.aborted || this.closing;
      void over.then(() => (ended = true));
      try {
        const rate = call(() => new (addon().NativeRate)(hz));
        while (!ended) {
          await work();
          if (!ended) await wait(() => rate.sleep());
        }
      } catch (error) {
        if (!(this.closing && error instanceof RLMeshError && error.code === 'CLOSED')) failed ??= { error };
      }
      this.end!();
    };
    signal?.addEventListener('abort', this.end!);

    // A read that never settles is left behind at the end. A command is waited for, since it may still move something.
    for (const [path, handler] of Object.entries(handlers)) {
      const part = this.parts[path]!;
      if (handler.read) void repeat('hz' in part ? part.hz : 1, async () => this.publish(path, (await handler.read!()) as never));
    }
    const commands = [...groups.values()].map(({ members, hz }) => repeat(hz, () => this.playDue(members, handlers)));

    await over;
    signal?.removeEventListener('abort', this.end!);
    await this.stop().catch((error: unknown) => (failed ??= { error }));
    const finished = await settles(Promise.all(commands), LAST_CALL_MS);
    for (let tries = 0; tries < 2 && this.moving.size; tries++) await this.stop().catch((error: unknown) => (failed ??= { error }));
    if (!finished) throw new RLMeshError('UNSAFE', `a command or a safe handler has not returned ${LAST_CALL_MS / 1000} s after the end`);
    if (this.moving.size) throw new RLMeshError('UNSAFE', `${[...this.moving].join(', ')} may still be moving: safe failed (${failed!.error})`);
    if (failed) throw failed.error;
  }

  /** Does what is due for one group: a command, or what comes before the next one. */
  private async playDue(members: string[], handlers: Record<string, Partial<Commanded<Part>>>): Promise<void> {
    const due = call(() => this.native.due(members[0]!));
    if (due?.handover) {
      await this.stop([due.handover[1]!]);
      call(() => this.native.handoverDone(members[0]!));
    }
    // An e-stop names no part: it is the whole group's.
    if (due?.safe) await this.stop(members);
    if (!due?.value) return;
    const values = due.value.map((v) => [v.name, view(v.dtype, v.data)] as [string, TypedArray]);
    this.moving.add(due.path);
    await handlers[due.path]!.command!(plain(this.parts[due.path]!.kind, values) as never);
    // The end may have stopped the part while the handler still ran.
    this.moving.add(due.path);
  }

  /** `f`, where a call that comes while another runs is that one. */
  private once(f: () => Promise<void>): () => Promise<void> {
    let running: Promise<void> | undefined;
    return () => (running ??= f().finally(() => (running = undefined)));
  }

  /** Tell the parts that are moving to be safe, all at once. One that fails is still moving; the others go on. */
  private async stop(paths: Iterable<string> = [...this.moving]): Promise<void> {
    const stopping = [...paths].filter((path) => this.moving.has(path)).map(async (path) => {
      await this.safe.get(path)!();
      this.moving.delete(path);
    });
    const failure = (await Promise.allSettled(stopping)).find((result) => result.status === 'rejected');
    if (failure) throw failure.reason;
  }

  /**
   * Let the session's robots be commanded. A session starts disarmed, and until something arms it no
   * command reaches a robot.
   */
  arm(): Promise<void> {
    return this.ask('arm');
  }
  disarm(): Promise<void> {
    return this.ask('disarm');
  }
  /** Let a robot that stopped on its own (this one by default) be commanded again, in a session that is armed. */
  rearm(robot: string = this.name): Promise<void> {
    return this.ask('rearm', robot);
  }
  /** Keep the host's recording of the last minutes as an incident. */
  keep(label = 'keep'): Promise<void> {
    return this.ask('keep', label);
  }
  private ask(verb: string, arg = ''): Promise<void> {
    return wait(() => this.native.ask(verb, arg));
  }

  /** Emergency stop, at once and with no network. It holds until `clearEstop()`, then `disarm()` and `arm()`. */
  estop(reason = 'estop'): void {
    call(() => this.native.estop(reason));
  }
  /**
   * Clear this robot's e-stop at once, and ask the host to clear the session's. Resolves when the host
   * has. Rejects with `TIMEOUT` when it does not answer, and with `FORBIDDEN` when it refuses, naming
   * who holds the stop.
   */
  async clearEstop(): Promise<void> {
    await wait(() => this.native.clearEstop());
  }
  /** Say that the robot stopped on its own, such as from a watchdog. It takes no commands until `rearm()`. */
  reportSafe(reason: string): void {
    call(() => this.native.reportSafe(reason));
  }

  edgeStats(path: CommandedPath<P>): EdgeStats {
    return call(() => this.native.edgeStats(path)) as EdgeStats;
  }

  /**
   * Tell every moving part to be safe, leave the session, and end `control`. Resolves once it has
   * ended, or at once when your own handler calls it.
   */
  async close(): Promise<void> {
    this.closing = true;
    this.end?.();
    try {
      await settles(this.stop(), LAST_CALL_MS);
    } finally {
      await wait(() => this.native.close());
      if (!this.inside.getStore()) await this.playing?.catch(() => {});
      open.delete(this);
    }
  }
  [Symbol.asyncDispose](): Promise<void> {
    return this.close();
  }
}
