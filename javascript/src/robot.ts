import { AsyncLocalStorage } from 'node:async_hooks';
import { addon, call, wait, type NativeRobot } from './addon.js';
import { RLMeshError } from './error.js';
import { pack, view, type Numbers, type TypedArray } from './arrays.js';
import { address, type Host } from './host.js';
import { open } from './open.js';
import type { CommandedPath, CommandOf, Known, Part, Parts, PartSample } from './parts.js';

export type Mode = 'disarmed' | 'armed' | 'active' | 'safe' | 'estop';

/** What your code does for one commanded part. */
export interface Handler<P extends Part = Part> {
  /** Send this command to the hardware. It is within the part's limits, and yours to keep. A gripper's is 0 closed to 1 open. */
  command(value: CommandOf<P>): unknown;
  /**
   * Commands stopped: do what the part declared as `safe` (its name is `behaviour`). It is called once
   * each time commands stop, and before `control` ends if the last call was a command.
   */
  safe(behaviour: string): unknown;
}

export interface ControlOptions {
  /** Ticks per second. Default: the highest rate a commanded part declares. */
  hz?: number;
  /** Called first in every tick: read the hardware and publish it. */
  tick?: () => unknown;
  /** Ends the loop. */
  signal?: AbortSignal;
}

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
  /** The session to join: a `Host`, or an address. None: the local session, hosted here when nothing else hosts it. */
  session?: Host | string;
  timeoutMs?: number;
}

/** Part options as the session reads them: `holdMaxMs` is `hold_max_ms`. Paths and field names stay as they are. */
const wire = (parts: Parts) =>
  JSON.stringify(
    Object.fromEntries(Object.entries(parts).map(([path, part]) => [path, Object.fromEntries(Object.entries(part).map(([k, v]) => [k.replace(/[A-Z]/g, (c) => `_${c.toLowerCase()}`), v]))])),
  );

/** A command in the form `publish` takes: one number, one boolean, an array, or arrays by field. */
function plain(kind: string, values: [string, TypedArray][]): unknown {
  if (values.length > 1) return Object.fromEntries(values);
  const array = values[0]![1];
  return kind === 'switch' ? array[0] === 1 : kind === 'gripper' || kind === 'value' ? array[0] : array;
}

/** A robot in a session: it publishes its parts and plays the commands that reach them. */
export class Robot<const P extends Parts = Parts> implements AsyncDisposable {
  private closing = false;
  private loop?: Promise<void>;
  /** Set in code the loop runs, which must not wait for the loop. */
  private readonly inside = new AsyncLocalStorage<true>();
  private readonly moving = new Set<string>();
  private readonly safe = new Map<string, () => unknown>();

  private constructor(
    readonly name: string,
    private readonly native: NativeRobot,
    private readonly fields: NativeRobot['fields'],
    private readonly parts: P,
  ) {
    open.add(this);
  }

  /** Join a session as `name`, declaring `parts`. */
  static async connect<const P extends Parts>(name: string, parts: P & Known<P>, opts: RobotOptions = {}): Promise<Robot<P>> {
    const native = await wait(() => addon().connectRobot(address(opts.session), name, wire(parts), (opts.timeoutMs ?? 10_000) / 1000));
    return new Robot<P>(name, native, native.fields, parts);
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

  /** Publish one sample of a part. Copies the values, and never waits. A closed robot publishes nothing. `captureNs` is on `process.hrtime.bigint()`'s clock. */
  publish<K extends keyof P & string>(path: K, sample: PartSample<P[K]>, opts: { captureNs?: bigint } = {}): void {
    if (this.closing) return;
    const fields = this.fields[path];
    if (!fields) throw new RangeError(`${this.name} has no part '${path}' (its parts: ${Object.keys(this.fields).join(', ')})`);
    const given = sample as unknown;
    const named = typeof given === 'object' && !ArrayBuffer.isView(given) && !Array.isArray(given);
    if (!named && fields.length > 1) throw new TypeError(`${path} has fields ${fields.map((f) => f.name).join(', ')}`);
    const packed = fields.map((f) => {
      const value = named ? (given as Record<string, unknown>)[f.name] : given;
      if (value === undefined) throw new TypeError(`${path} needs ${f.name}`);
      if ((typeof value === 'string') !== (f.dtype === 'utf8')) throw new TypeError(`${path}.${f.name} is ${f.dtype}`);
      return typeof value === 'string' ? value : pack(`${path}.${f.name}`, value as Numbers, f.dtype, f.elements);
    });
    call(() => this.native.publish(path, packed, opts.captureNs));
  }

  /** Publish a camera frame that is already a JPEG, for a part with `encoding: 'jpeg'`. */
  publishJpeg(path: keyof P & string, jpeg: Uint8Array, opts: { captureNs?: bigint } = {}): void {
    if (!this.closing) call(() => this.native.publishJpeg(path, jpeg, opts.captureNs));
  }

  /**
   * Play the commands that reach this robot, until `signal` or `close()`, and then resolve. A part is
   * told to be `safe` each time its commands stop, and before the loop ends for any reason. An error
   * thrown by your code ends the loop too, and `control` rejects with it once every part is safe. A
   * `safe` that throws is called again. If it keeps throwing, `control` rejects with the code `UNSAFE`.
   *
   * A process that dies, or a handler that never returns, leaves a motor on its last command. Give a
   * motor driven by velocity or torque a hardware watchdog.
   */
  control(handlers: { [K in CommandedPath<P>]: Handler<P[K]> }, opts: ControlOptions = {}): Promise<void> {
    if (this.loop) return Promise.reject(new TypeError(`${this.name} already has a control loop`));
    this.loop = this.inside.run(true, () => this.play(handlers as unknown as Record<string, Handler>, opts)).finally(() => (this.loop = undefined));
    return this.loop;
  }

  private async play(all: Record<string, Handler>, opts: ControlOptions): Promise<void> {
    const groups = new Map<string, string[]>();
    let hz = 0;
    for (const [path, part] of Object.entries(this.parts)) {
      if (!('command' in part) || !part.command) continue;
      if (typeof all[path]?.command !== 'function' || typeof all[path].safe !== 'function') throw new TypeError(`control needs a command and a safe handler for ${path}`);
      const group = part.group ? `group ${part.group}` : `part ${path}`;
      groups.set(group, [...(groups.get(group) ?? []), path]);
      hz = Math.max(hz, part.controlHz ?? part.hz);
      this.safe.set(path, () => all[path]!.safe(part.safe));
    }
    const rate = call(() => new (addon().NativeRate)(opts.hz ?? hz));
    const ended = () => this.closing || opts.signal?.aborted;
    let failed: { error: unknown } | undefined;
    try {
      while (!ended()) {
        await opts.tick?.();
        for (const members of groups.values()) {
          if (ended()) break;
          const due = call(() => this.native.due(members[0]!));
          if (due?.handover) {
            await this.stop([due.handover[1]!]);
            call(() => this.native.handoverDone(members[0]!));
          }
          // An e-stop names no part: it is the whole group's.
          if (due?.safe) await this.stop(members);
          if (!due?.value) continue;
          const values = due.value.map((v) => [v.name, view(v.dtype, v.data)] as [string, TypedArray]);
          this.moving.add(due.path);
          await all[due.path]!.command(plain(this.parts[due.path]!.kind, values) as never);
          // `close()` may have stopped the part while the handler still ran.
          this.moving.add(due.path);
        }
        if (!ended()) await wait(() => rate.sleep());
      }
    } catch (error) {
      // Closing the robot under your code is how the loop was asked to end.
      if (!(this.closing && error instanceof RLMeshError && error.code === 'CLOSED')) failed = { error };
    }
    for (let tries = 0; tries < 2 && this.moving.size; tries++) await this.stop().catch((error: unknown) => (failed ??= { error }));
    if (this.moving.size) throw new RLMeshError('UNSAFE', `${[...this.moving].join(', ')} may still be moving: safe failed (${failed!.error})`);
    if (failed) throw failed.error;
  }

  /** Tell the parts that are moving to be safe. One that fails is still moving; the others go on. */
  private async stop(paths: Iterable<string> = [...this.moving]): Promise<void> {
    const failed: unknown[] = [];
    for (const path of paths) {
      if (!this.moving.has(path)) continue;
      try {
        await this.safe.get(path)!();
        this.moving.delete(path);
      } catch (error) {
        failed.push(error);
      }
    }
    if (failed.length) throw failed[0];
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
   * Tell every moving part to be safe, leave the session, and end `control`. Resolves once the loop has
   * ended, or at once when your own handler calls it.
   */
  async close(): Promise<void> {
    this.closing = true;
    open.delete(this);
    try {
      await this.stop();
    } finally {
      await wait(() => this.native.close());
      if (!this.inside.getStore()) await this.loop?.catch(() => {});
    }
  }
  [Symbol.asyncDispose](): Promise<void> {
    return this.close();
  }
}
