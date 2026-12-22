import { AsyncLocalStorage } from "node:async_hooks";
import { addon, callNative, callNativeAsync, type NativeRobot } from "./addon.js";
import { type Numbers, type TypedArray, fromBytes, toBytes } from "./arrays.js";
import type { MaybePromise } from "./callbacks.js";
import { RLMeshError } from "./error.js";
import { type SessionAddress, addressOf } from "./host.js";
import { openHandles } from "./open-handles.js";
import {
  type CommandedPath,
  type CommandOf,
  type Part,
  type Parts,
  type PartSample,
  type Robot,
  commandValue,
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
/** Handlers by path, once their types have done their work. */
type AnyHandlers = Record<string, Partial<CommandHandler>>;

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
}

export interface RobotOptions {
  /** The session to join: one hosted here, or an address. None: the local session, hosted here when nothing else hosts it. */
  session?: SessionAddress;
  timeoutMs?: number;
}

/** How long a function of the program may still take once `control` has to end. */
const LAST_CALL_MS = 5000;

/** Parts that are commanded one at a time, and how often to ask what is due for them. */
interface CommandGroup {
  paths: string[];
  hz: number;
}

/** Whether `work` settles within `ms`. */
async function settlesWithin(ms: number, work: Promise<unknown>): Promise<boolean> {
  let timer: NodeJS.Timeout | undefined;
  const late = new Promise<boolean>((resolve) => {
    timer = setTimeout(resolve, ms, false);
  });
  const settled = work.then(
    () => true,
    () => true,
  );
  return Promise.race([settled, late]).finally(() => clearTimeout(timer));
}

/** Runs `f`. A call made while it runs returns the same promise. */
function shareRunning(f: () => Promise<void>): () => Promise<void> {
  let running: Promise<void> | undefined;
  return () => (running ??= f().finally(() => (running = undefined)));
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
  private readonly parts: P;
  private readonly fields: NativeRobot["fields"];
  private closing = false;
  /** `control`, while it runs, and what ends it. */
  private controlling?: Promise<void>;
  private endControl?: () => void;
  /** Set in code that `control` runs, which must not wait for `control`. */
  private readonly insideControl = new AsyncLocalStorage<true>();
  /** The parts whose last call was a command. */
  private readonly moving = new Set<string>();
  /** The `safe` of each commanded part. */
  private readonly makeSafe = new Map<string, () => Promise<void>>();

  /** @internal */
  constructor(
    robot: Robot<P>,
    private readonly native: NativeRobot,
  ) {
    this.name = robot.name;
    this.parts = robot.parts;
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
   * A part is told to be `safe` each time its commands stop, and before `control` ends for any reason. An
   * error thrown by your code ends it too, and `control` rejects with it once every part is safe. A
   * `safe` that throws is called again. If it keeps throwing, `control` rejects with the code `UNSAFE`.
   *
   * A process that dies, or a function that blocks the thread, leaves a motor on its last command. Give a
   * motor driven by velocity or torque a hardware watchdog.
   */
  control(handlers: Handlers<P>, options: { signal?: AbortSignal } = {}): Promise<void> {
    if (this.controlling)
      return Promise.reject(new TypeError(`${this.name} already has a control loop`));
    const control = this.insideControl.run(true, () =>
      this.runControl(handlers as unknown as AnyHandlers, options.signal),
    );
    this.controlling = control.finally(() => (this.controlling = undefined));
    return this.controlling;
  }

  private async runControl(handlers: AnyHandlers, signal?: AbortSignal): Promise<void> {
    this.checkHandlers(handlers);
    /** The first error, which `control` rejects with. */
    let failure: { error: unknown } | undefined;
    const fail = (error: unknown) => {
      failure ??= { error };
    };
    const end = new Promise<void>((resolve) => (this.endControl = resolve));
    const endControl = this.endControl!;
    let ended = this.closing || signal?.aborted === true;
    void end.then(() => (ended = true));

    /** Repeats `work` at `hz` until the end. What it throws ends everything. */
    const repeat = async (hz: number, work: () => Promise<void>) => {
      try {
        const rate = callNative(() => new (addon().NativeRate)(hz));
        while (!ended) {
          await work();
          if (!ended) await callNativeAsync(() => rate.sleep());
        }
      } catch (error) {
        // Closing the robot under its functions is how `control` was asked to end.
        if (!(this.closing && error instanceof RLMeshError && error.code === "CLOSED")) fail(error);
      }
      endControl();
    };

    signal?.addEventListener("abort", endControl);
    for (const [path, { read }] of Object.entries(handlers)) {
      if (read)
        void repeat(this.readRate(path), async () => this.publish(path, (await read()) as never));
    }
    const commands = this.commandGroups().map(({ paths, hz }) =>
      repeat(hz, () => this.playDue(paths, handlers)),
    );
    await end;
    signal?.removeEventListener("abort", endControl);

    // A read that never settles is left behind. A command is waited for, since it may still move something.
    await this.stop().catch(fail);
    const finished = await settlesWithin(LAST_CALL_MS, Promise.all(commands));
    for (let tries = 0; tries < 2 && this.moving.size > 0; tries++) await this.stop().catch(fail);
    if (!finished)
      throw new RLMeshError(
        "UNSAFE",
        `a command or a safe handler has not returned ${LAST_CALL_MS / 1000} s after the end`,
      );
    if (this.moving.size > 0)
      throw new RLMeshError(
        "UNSAFE",
        `${[...this.moving].join(", ")} may still be moving: safe failed (${failure?.error})`,
      );
    if (failure) throw failure.error;
  }

  private checkHandlers(handlers: AnyHandlers): void {
    const unknown = Object.keys(handlers).find((path) => !(path in this.parts));
    if (unknown !== undefined) throw new TypeError(`${this.name} has no part '${unknown}'`);
    for (const [path, part] of Object.entries(this.parts)) {
      if (!("command" in part) || !part.command) continue;
      const { command, safe } = handlers[path] ?? {};
      if (typeof command !== "function" || typeof safe !== "function")
        throw new TypeError(`control needs a command and a safe handler for ${path}`);
      this.makeSafe.set(
        path,
        shareRunning(async () => void (await handlers[path]!.safe!(part.safe))),
      );
    }
  }

  private readRate(path: string): number {
    const part = this.parts[path]!;
    return "hz" in part ? part.hz : 1;
  }

  private commandGroups(): CommandGroup[] {
    const groups = new Map<string, CommandGroup>();
    for (const [path, part] of Object.entries(this.parts)) {
      if (!("command" in part) || !part.command) continue;
      // A part may have the name of a group.
      const name = part.group ? `group ${part.group}` : `part ${path}`;
      const { paths, hz } = groups.get(name) ?? { paths: [], hz: 0 };
      groups.set(name, { paths: [...paths, path], hz: Math.max(hz, part.controlHz ?? part.hz) });
    }
    return [...groups.values()];
  }

  /** Does what is due for one group: a command, or what comes before the next one. */
  private async playDue(paths: string[], handlers: AnyHandlers): Promise<void> {
    const due = callNative(() => this.native.due(paths[0]!));
    if (due?.handoverFrom) {
      await this.stop([due.handoverFrom]);
      callNative(() => this.native.handoverDone(paths[0]!));
    }
    // An e-stop names no part: it is the whole group's.
    if (due?.safe) await this.stop(paths);
    if (!due?.value) return;
    const { path } = due;
    const fields = due.value.map(({ name, dtype, data }): [string, TypedArray] => [
      name,
      fromBytes(dtype, data),
    ]);
    this.moving.add(path);
    await handlers[path]!.command!(commandValue(this.parts[path]!.kind, fields) as never);
    // The end may have stopped the part while the handler still ran.
    this.moving.add(path);
  }

  /** Tells the parts that are moving to be safe, all at once. One that fails is still moving; the others go on. */
  private async stop(paths: Iterable<string> = [...this.moving]): Promise<void> {
    const stopping = [...paths]
      .filter((path) => this.moving.has(path))
      .map(async (path) => {
        await this.makeSafe.get(path)!();
        this.moving.delete(path);
      });
    const failed = (await Promise.allSettled(stopping)).find(
      (result) => result.status === "rejected",
    );
    if (failed) throw failed.reason;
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

  /** Emergency stop, at once and with no network. It holds until `clearEstop()`, then `disarm()` and `arm()`. */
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
   * Tell every moving part to be safe, leave the session, and end `control`. Resolves once it has
   * ended, or at once when your own handler calls it.
   */
  async close(): Promise<void> {
    this.closing = true;
    this.endControl?.();
    try {
      await settlesWithin(LAST_CALL_MS, this.stop());
    } finally {
      await callNativeAsync(() => this.native.close());
      if (!this.insideControl.getStore()) await this.controlling?.catch(() => {});
      openHandles.delete(this);
    }
  }
  [Symbol.asyncDispose](): Promise<void> {
    return this.close();
  }
}
