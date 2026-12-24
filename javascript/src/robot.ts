import { AsyncLocalStorage } from "node:async_hooks";
import { addon, callNative, callNativeAsync, type NativeRobot } from "./addon.js";
import { type Numbers, toBytes } from "./arrays.js";
import type { MaybePromise } from "./callbacks.js";
import { type AnyHandlers, ControlLoop } from "./control-loop.js";
import { type SessionAddress, addressOf } from "./host.js";
import { openHandles } from "./open-handles.js";
import {
  type CommandedPath,
  type CommandOf,
  type Part,
  type Parts,
  type PartSample,
  type Robot,
  isByField,
  partsJson,
} from "./parts.js";
import type { Mode } from "./types.js";

/** What a robot does for a part that only senses. */
export interface ReadHandler<P extends Part = Part> {
  /** Called `hz` times a second: what to publish. */
  read(): MaybePromise<PartSample<P>>;
}
/** What a robot does for a part that takes commands. */
export interface CommandHandler<P extends Part = Part> extends Partial<ReadHandler<P>> {
  /** Send this command to the hardware. It is within the part's limits, and yours to keep. A gripper's is 0 closed to 1 open. */
  command(value: CommandOf<P>): unknown;
  /**
   * Commands stopped: do what the part says under `safe` (its name is `behaviour`). It is called once
   * each time commands stop, and before `control` ends if the last call was a command.
   */
  safe(behaviour: string): unknown;
}
/** A handler for every part that takes commands, and for any other part that is read. */
export type Handlers<P extends Parts> = { [K in CommandedPath<P>]: CommandHandler<P[K]> } & {
  [K in Exclude<keyof P, CommandedPath<P>>]?: ReadHandler<P[K]>;
};
/** How a part's commands arrived. */
export interface EdgeStats {
  accepted: number;
  /** Refused commands, by reason. */
  rejected: Record<string, number>;
  /** Why commands are refused for a clock's error, while they are. */
  clockRefused?: string;
  /** Commands that the part's limits changed. */
  clamped: number;
  lost: number;
  /** How late the latest one was. */
  lateMaxMs: number;
  /**
   * How often `control` asked for the part in each mode. After an `estop()`, `estop` goes up by one when the
   * part's `safe` is called, and again once that is done.
   */
  modes: Record<"idle" | "driving" | "hold" | "safe" | "estop", number>;
}

export interface RobotOptions {
  /** The session to join: one hosted here, or an address. None: the local session, hosted here when nothing else hosts it. */
  session?: SessionAddress;
  timeoutMs?: number;
}

/** Join a session as `robot`. */
export async function connectRobot<P extends Parts>(
  robot: Robot<P>,
  options: RobotOptions = {},
): Promise<ConnectedRobot<P>> {
  const { session, timeoutMs = 10_000 } = options;
  const native = await callNativeAsync(() =>
    addon().connectRobot(addressOf(session), robot.name, partsJson(robot.parts), timeoutMs / 1000),
  );
  return new ConnectedRobot(robot, native);
}

/** A robot in a session: it publishes its parts and plays the commands that reach them. `connectRobot` gives one. */
export class ConnectedRobot<P extends Parts = Parts> implements AsyncDisposable {
  readonly name: string;
  private readonly fields: NativeRobot["fields"];
  private closing = false;
  /** What `control` does, while it runs or after it ended unsafe, and what it returned. */
  private loop?: ControlLoop;
  private controlling?: Promise<void>;
  /** Leaves the session, once `close` was called and every part is at rest. */
  private leaving?: Promise<void>;
  /** Set in code that `control` runs, which must not wait for `control`. */
  private readonly insideControl = new AsyncLocalStorage<true>();

  /** @internal */
  constructor(
    private readonly robot: Robot<P>,
    private readonly native: NativeRobot,
  ) {
    this.name = robot.name;
    this.fields = native.fields;
    openHandles.add(this);
  }

  /** Where a model or another program reaches this robot. It holds the session's key: treat it as a password. */
  get address(): string {
    return this.native.address;
  }
  /** The session's mode. */
  get mode(): Mode {
    return callNative(() => this.native.mode[0]) as Mode;
  }
  /** Why the session is in that mode. */
  get modeReason(): string {
    return callNative(() => this.native.mode[1]);
  }

  /**
   * Publish one sample of a part that arrives by itself, where nothing can `read` it. Copies the values,
   * and never waits. A closed robot publishes nothing. `captureNs` is on `process.hrtime.bigint()`'s clock.
   */
  publish<K extends keyof P & string>(
    path: K,
    sample: PartSample<P[K]>,
    options: { captureNs?: bigint } = {},
  ): void {
    if (this.closing) return;
    const fields = this.fields[path];
    if (!fields)
      throw new RangeError(
        `${this.name} has no part '${path}' (its parts: ${Object.keys(this.fields).join(", ")})`,
      );
    const given: unknown = sample;
    if (!isByField(given) && fields.length > 1)
      throw new TypeError(`${path} has fields ${fields.map((f) => f.name).join(", ")}`);
    const packed = fields.map(({ name, dtype, elements }) => {
      const value = isByField(given) ? given[name] : given;
      if (value === undefined || value === null) throw new TypeError(`${path} needs ${name}`);
      if ((typeof value === "string") !== (dtype === "utf8"))
        throw new TypeError(`${path}.${name} is ${dtype}`);
      return typeof value === "string"
        ? value
        : toBytes(`${path}.${name}`, value as Numbers, dtype, elements);
    });
    callNative(() => this.native.publish(path, packed, options.captureNs));
  }

  /** Publish a camera image that is already a JPEG, for a part with `encoding: 'jpeg'`. */
  publishJpeg(
    path: keyof P & string,
    jpeg: Uint8Array,
    options: { captureNs?: bigint } = {},
  ): void {
    if (!this.closing) callNative(() => this.native.publishJpeg(path, jpeg, options.captureNs));
  }

  /**
   * Read the parts and publish them, and play the commands that reach them, until `signal`, `close()` or
   * Ctrl-C, and then resolve. Each part goes at its own rate, and one that is slow holds up no other.
   *
   * A part is told to be `safe` each time its commands stop, also while a `command` is still out, and
   * before `control` ends for any reason. An error thrown by your code ends it too, and `control` rejects
   * with it once every part is safe. A `safe` that throws is called again. When it keeps throwing, or a
   * function has not returned after 5 seconds, `control` rejects with the code `UNSAFE`, and nobody can
   * take a part of this robot until `rearm()`. Call `control` again to retry: it first calls that `safe`
   * again, and rejects again if it still throws. So it does for a part that an earlier program of the
   * robot's name, killed or lost, may have left moving.
   *
   * An e-stop calls the `safe` of every part, also of one that no command moved, and is confirmed for a part
   * once its `safe` has worked. So `safe` must be right to call on a part at rest, and more than once.
   *
   * A process that dies, or a function that blocks the thread, leaves a motor on its last command. Give a
   * motor driven by velocity or torque a hardware watchdog.
   */
  async control(handlers: Handlers<P>, options: { signal?: AbortSignal } = {}): Promise<void> {
    if (this.loop && !this.loop.unsafe)
      throw new TypeError(`${this.name} already has a control loop`);
    const publish = (path: string, sample: any) => this.publish(path, sample);
    const loop = new ControlLoop(this.robot, this.native, handlers as {} as AnyHandlers, publish);
    const { signal } = options;
    if (this.closing || signal?.aborted) {
      if (this.loop) throw this.loop.unsafe;
      return;
    }
    this.loop = loop;
    signal?.addEventListener("abort", loop.stop);
    this.controlling = this.insideControl.run(true, () => loop.run());
    try {
      await this.controlling;
    } finally {
      signal?.removeEventListener("abort", loop.stop);
      await this.leaving?.catch(() => {});
      // One that ended unsafe still knows which part moves, and `close` tells that to be safe once more.
      if (!loop.unsafe) this.loop = undefined;
    }
  }

  /**
   * Let the session's robots be commanded. A session starts disarmed, and until something arms it no
   * command reaches a robot.
   */
  arm(): Promise<void> {
    return this.askHost("arm");
  }
  /** Let no command reach any robot of the session. */
  disarm(): Promise<void> {
    return this.askHost("disarm");
  }
  /** Let a robot that stopped on its own (this one by default) be commanded again, in a session that is armed. */
  rearm(robot: string = this.name): Promise<void> {
    return this.askHost("rearm", robot);
  }
  /** Keep the host's recording of the last minutes as an incident. */
  keep(label = "keep"): Promise<void> {
    return this.askHost("keep", label);
  }
  private askHost(verb: string, arg = ""): Promise<void> {
    return callNativeAsync(() => this.native.ask(verb, arg));
  }

  /**
   * Emergency stop, at once and with no network. It holds until `clearEstop()`, then `disarm()` and `arm()`.
   * It returns before `control` has run the parts' `safe`, and `mode` only says that the session knows. The
   * `modes` of `edgeStats` say when a part is safe.
   */
  estop(reason = "estop"): void {
    callNative(() => this.native.estop(reason));
  }
  /**
   * Clear this robot's e-stop at once, and ask the host to clear the session's. Resolves when the host
   * has. Rejects with `TIMEOUT` when it does not answer, and with `FORBIDDEN` when it refuses, naming
   * who holds the stop.
   */
  async clearEstop(): Promise<void> {
    await callNativeAsync(() => this.native.clearEstop());
  }
  /** Say that the robot stopped on its own, such as from a watchdog. It takes no commands until `rearm()`. */
  reportSafe(reason: string): void {
    callNative(() => this.native.reportSafe(reason));
  }

  /** How the commands of a part arrived. */
  edgeStats(path: CommandedPath<P>): EdgeStats {
    return callNative(() => this.native.edgeStats(path)) as EdgeStats;
  }

  /**
   * Tell every moving part to be safe, end `control`, and leave the session. Resolves once it has
   * left, or at once when your own handler calls it.
   */
  async close(): Promise<void> {
    this.closing = true;
    this.loop?.stop();
    const safe = this.loop?.makeSafe();
    // Not before every part is at rest: the host hears then which of them may still move.
    this.leaving = Promise.allSettled([safe, this.controlling])
      .then(() => callNativeAsync(() => this.native.close()))
      .finally(() => openHandles.delete(this));
    // A handler that calls this is itself waited for.
    if (this.insideControl.getStore()) this.leaving.catch(() => {});
    else await this.leaving;
  }
  [Symbol.asyncDispose](): Promise<void> {
    return this.close();
  }
}
