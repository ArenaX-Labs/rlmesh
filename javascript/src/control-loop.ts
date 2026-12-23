import { type NativeRobot, addon, callNative, callNativeAsync } from "./addon.js";
import { type TypedArray, fromBytes } from "./arrays.js";
import { RLMeshError } from "./error.js";
import { type CommandedPart, type Robot, commandValue, isCommanded } from "./parts.js";
import { within } from "./races.js";
import type { CommandHandler } from "./robot.js";

/** Handlers by path, once their types have done their work. */
export type AnyHandlers = Record<string, Partial<CommandHandler>>;

/** How long a `command` or a `safe` may take. */
const LAST_CALL_MS = 5000;

const unsafe = (why: string) => new RLMeshError("UNSAFE", why);

/** One commanded part. Its commands go one at a time, and its `safe` waits for none of them. */
class Motor {
  /** Whether the last call was a command, or one is still out. */
  moving = false;
  /** The call that never returned, after which nobody knows what the part does. */
  stuck?: { call: "command" | "safe"; error: RLMeshError };
  /** Whether a command is out. */
  private commanding = false;
  /** Settles once the command that is out has returned, and the part is safe if it was told to be meanwhile. */
  private playing?: Promise<void>;
  private stopping?: Promise<void>;
  /** How often it was told to be safe. */
  private stops = 0;
  /** Whether it was, since its last command. */
  private told = false;

  constructor(
    private readonly path: string,
    private readonly part: CommandedPart,
    private readonly handler: CommandHandler,
    private readonly onError: (error: unknown) => void,
    /** Told each time `safe` has returned: whether the part is safe. */
    private readonly onSafe: (path: string, worked: boolean) => void,
  ) {}

  /** Plays a command, unless a call is still out. The robot gives the next one a moment later. */
  play(fields: [string, TypedArray][]): void {
    if (this.playing || this.stopping) return;
    this.moving = this.commanding = true;
    this.told = false;
    this.playing = this.command(commandValue(this.part.kind, fields));
  }

  private async command(value: unknown): Promise<void> {
    const { stops } = this;
    const failed = await this.call("command", () => this.handler.command(value as never)).then(
      () => undefined,
      (error) => ({ error }),
    );
    this.commanding = false;
    const stopped = this.stops === stops ? undefined : this.stopAgain();
    if (failed) this.onError(failed.error);
    await stopped;
    this.playing = undefined;
  }

  /** Tells the part to be safe, now, if it moves. A call made while that runs returns the same promise. */
  stop(): Promise<void> {
    if (!this.moving) return Promise.resolve();
    if (this.stuck?.call === "safe") return Promise.reject(this.stuck.error);
    this.stops++;
    this.told = true;
    if (this.stopping) return this.stopping;
    // Set before the handler runs, which may close the robot and so come here again.
    let begin!: (stopping: Promise<void>) => void;
    this.stopping = new Promise<void>((resolve) => (begin = resolve)).finally(
      () => (this.stopping = undefined),
    );
    const { stopping } = this;
    const calling = this.call("safe", () => this.handler.safe(this.part.safe));
    begin(
      calling.then(
        () => {
          this.moving = this.commanding;
          if (!this.moving) this.onSafe(this.path, !this.stuck);
        },
        (error) => {
          this.onSafe(this.path, false);
          throw error;
        },
      ),
    );
    return stopping;
  }

  /** The `safe` after a command that was out when the last one began, and may have moved the part since. */
  private async stopAgain(): Promise<void> {
    await this.stopping?.catch(() => {});
    this.moving = true;
    await this.stop().catch(this.onError);
  }

  /** Tells the part to be safe, now, and settles when nothing is out that could move it again. */
  async rest(): Promise<void> {
    await this.stop();
    await this.playing;
  }
  get atRest(): boolean {
    return !this.moving && !this.playing;
  }
  /** Whether it was told to be safe, and is not yet. */
  get braking(): boolean {
    return this.told && !this.atRest;
  }

  private async call(call: "command" | "safe", f: () => unknown): Promise<void> {
    const answer = f();
    if (!(answer && typeof answer === "object" && "then" in answer)) return;
    const returned = Promise.resolve(answer);
    const late = unsafe(
      `${this.path} may still be moving: its ${call} has not returned after ${LAST_CALL_MS / 1000} s`,
    );
    await within(LAST_CALL_MS, returned, late).catch((error) => {
      if (error === late) {
        this.stuck = { call, error };
        // Should it return after all, it may have moved the part once more.
        if (call === "command") void returned.catch(() => {}).then(() => this.stopAgain());
      }
      throw error;
    });
  }
}

/** The parts of each robot, by its name, that its last loop could not make safe. */
const stillMoving = new Map<string, string[]>();

/** One run of `control`: reads and commands every part, until something ends it. */
export class ControlLoop {
  private readonly motors = new Map<string, Motor>();
  private ended = false;
  private wake!: () => void;
  private readonly end = new Promise<void>((resolve) => (this.wake = resolve));
  /** The first error, which `control` rejects with. */
  private failure?: { error: unknown };
  /** Set when it ended, and some part may still move. */
  unsafe?: RLMeshError;

  constructor(
    private readonly robot: Robot,
    private readonly native: NativeRobot,
    private readonly handlers: AnyHandlers,
    private readonly publish: (path: string, sample: any) => void,
  ) {
    const unknown = Object.keys(handlers).find((path) => !(path in robot.parts));
    if (unknown !== undefined) throw new TypeError(`${robot.name} has no part '${unknown}'`);
    for (const [path, part] of Object.entries(robot.parts)) {
      if (!isCommanded(part)) continue;
      const { command, safe } = handlers[path] ?? {};
      if (typeof command !== "function" || typeof safe !== "function")
        throw new TypeError(`control needs a command and a safe handler for ${path}`);
      const motor = new Motor(
        path,
        part,
        handlers[path] as CommandHandler,
        this.fail,
        (path, worked) => callNative(() => this.native.madeSafe(path, worked)),
      );
      motor.moving = stillMoving.get(robot.name)?.includes(path) ?? false;
      this.motors.set(path, motor);
    }
  }

  readonly stop = (): void => {
    this.ended = true;
    this.wake();
  };
  private readonly fail = (error: unknown): void => {
    this.failure ??= { error };
    this.stop();
  };

  /** Tells every moving part to be safe, now. */
  async makeSafe(): Promise<void> {
    await Promise.allSettled([...this.motors.values()].map((motor) => motor.stop()));
    this.remember();
  }

  /** The parts that may still move, which the next loop of this robot makes safe first. */
  private remember(): [path: string, motor: Motor][] {
    const { name } = this.robot;
    const moving = [...this.motors].filter(([, motor]) => motor.moving || motor.stuck);
    // Those of another robot of the name, or of this one with other parts, are not this loop's.
    const others = (stillMoving.get(name) ?? []).filter((path) => !this.motors.has(path));
    stillMoving.set(name, [...others, ...moving.map(([path]) => path)]);
    return moving;
  }

  async run(): Promise<void> {
    callNative(() => this.native.reportsSafe(true));
    this.take(callNative(() => this.native.owed()));
    // Before anything is asked for, which says that the parts are safe.
    const moving = [...this.motors.values()].filter((motor) => motor.moving);
    if (moving.length > 0) await Promise.all(moving.map((motor) => this.settle(motor)));
    if (!this.ended) this.start();
    await this.end;
    this.take(callNative(() => this.native.owed()));
    // A read that never settles is left behind. A command is waited for, since it may still move something.
    await Promise.all([...this.motors.values()].map((motor) => this.settle(motor)));
    callNative(() => this.native.reportsSafe(false));

    const unsafe = this.remember();
    if (unsafe.length > 0) this.refuseCommands(unsafe);
    if (this.failure) throw this.failure.error;
  }

  private start(): void {
    for (const [path, { read }] of Object.entries(this.handlers)) {
      const part = this.robot.parts[path]!;
      const hz = "hz" in part ? part.hz : 1;
      if (read) void this.repeat(hz, async () => this.publish(path, await read()));
    }
    for (const { paths, hz } of this.groups()) void this.repeat(hz, async () => this.play(paths));
  }

  /** Repeats `work` at `hz` until the end. What it throws ends everything. */
  private async repeat(hz: number, work: () => Promise<void>): Promise<void> {
    try {
      const rate = callNative(() => new (addon().NativeRate)(hz));
      while (!this.ended) {
        await work();
        if (!this.ended) await callNativeAsync(() => rate.sleep());
      }
    } catch (error) {
      // Closing the robot under its functions is one way to end this.
      if (!(this.ended && error instanceof RLMeshError && error.code === "CLOSED"))
        this.fail(error);
    }
  }

  /** Parts that are commanded one at a time, and how often to ask what is due for them. */
  private groups(): { paths: string[]; hz: number }[] {
    const groups = new Map<string, { paths: string[]; hz: number }>();
    for (const [path, part] of Object.entries(this.robot.parts)) {
      if (!isCommanded(part)) continue;
      // A part may have the name of a group.
      const name = part.group ? `group ${part.group}` : `part ${path}`;
      const { paths, hz } = groups.get(name) ?? { paths: [], hz: 0 };
      groups.set(name, { paths: [...paths, path], hz: Math.max(hz, part.controlHz ?? part.hz) });
    }
    return [...groups.values()];
  }

  /** Starts what is due for one group, and waits for none of it. */
  private play(paths: string[]): void {
    // Asking again says that the group is safe, which whoever pressed an e-stop waits for.
    if (paths.some((path) => this.motors.get(path)!.braking)) return;
    const due = callNative(() => this.native.due(paths[0]!));
    if (!due || this.ended) return;
    if (due.handoverFrom)
      this.motors
        .get(due.handoverFrom)!
        .rest()
        .then(() => callNative(() => this.native.handoverDone(paths[0]!)))
        .catch(this.fail);
    if (due.safe) {
      // An e-stop is for the whole group, also for a part that no command moved.
      this.take(callNative(() => this.native.standing()));
      for (const path of paths) this.motors.get(path)!.stop().catch(this.fail);
    }
    if (due.value)
      this.motors.get(due.path)!.play(due.value.map((f) => [f.name, fromBytes(f.dtype, f.data)]));
  }

  /** Takes over parts that the robot knows to be unsafe. */
  private take(paths: string[]): void {
    for (const path of paths) this.motors.get(path)!.moving = true;
  }

  /** Brings a part to rest. A `safe` that throws is called again. */
  private async settle(motor: Motor): Promise<void> {
    for (let tries = 0; tries < 3 && !motor.atRest; tries++) await motor.rest().catch(this.fail);
  }

  /** Lets nobody take the robot until a `rearm`, since some of it may still move, and throws that. */
  private refuseCommands(moving: [path: string, motor: Motor][]): never {
    const paths = moving.map(([path]) => path).join(", ");
    const [stuck] = moving.flatMap(([, motor]) => motor.stuck?.error ?? []);
    this.unsafe =
      stuck ?? unsafe(`${paths} may still be moving: safe failed (${this.failure?.error})`);
    try {
      this.native.reportSafe(this.unsafe.message);
    } catch {
      // It has left the session, where nobody finds it.
    }
    throw this.unsafe;
  }
}
