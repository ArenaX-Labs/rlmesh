import { RLMeshError, errorCode } from "./error.js";
import { differenceFrom } from "./description.js";
import { CHANNELS, type Channel, type FromWorker, type ToWorker } from "./messages.js";
import type { Parts, Robot } from "./parts.js";
import { type RemotePart, type SessionLink, SessionPart } from "./remote-part.js";
import { FINAL_CLOSES } from "./socket.js";
import type { ConnectOptions, Mode } from "./types.js";

/** How long the session's host may take to answer a request. */
const ANSWER_MS = 5000;

/** Workers and wasm, as a page or Node has them. @internal */
export interface Platform {
  /** Starts a worker. `onError` is told of a crash. */
  worker(
    name: Channel,
    onMessage: (message: FromWorker) => void,
    onError: (reason: string) => void,
  ): { post(message: ToWorker): void; terminate(): void };
  module(): Promise<WebAssembly.Module>;
}

/** A session, joined through its gateway. `connect` gives one. */
export class Session implements Disposable {
  /** This connection's name in the session. It changes when the connection does. */
  id = "";
  /** What the session lets its robots do. */
  mode: Mode = "disarmed";
  /** Why the session is in that mode. */
  modeReason = "";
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
  private readonly known = new Map<string, SessionPart>();
  private readonly workers = new Map<Channel, ReturnType<Platform["worker"]>>();
  private readonly listeners = new Set<() => void>();
  /** Settles each request that the host has not answered, by its number. */
  private readonly pending = new Map<number, (error?: RLMeshError) => void>();
  private requests = 0;
  /** What the gateway last complained of. */
  private warning = "";
  private over = false;
  private settleClosed!: (error?: RLMeshError) => void;
  private ready!: () => void;
  private readonly whenReady = new Promise<void>((resolve) => (this.ready = resolve));

  private constructor(private readonly timeoutMs: number) {
    this.closed = new Promise((resolve) => (this.settleClosed = resolve));
  }

  /** @internal */
  static async open(platform: Platform, url: string, options: ConnectOptions): Promise<Session> {
    const { timeoutMs = 5000, token, priority = "model" } = options;
    const session = new Session(timeoutMs);
    const module = await platform.module();
    for (const channel of CHANNELS) {
      const worker = platform.worker(
        channel,
        (message) => session.onMessage(channel, message),
        (reason) =>
          session.finish(new RLMeshError("WORKER", `the ${channel} worker failed: ${reason}`)),
      );
      session.workers.set(channel, worker);
      worker.post({
        op: "init",
        channel,
        module,
        url: `${url.replace(/\/$/, "")}/${channel}`,
        token,
        priority,
      });
    }
    const timer = setTimeout(
      () =>
        session.finish(
          new RLMeshError(
            "TIMEOUT",
            `no session at ${url} within ${timeoutMs} ms${session.warning}`,
          ),
        ),
      timeoutMs,
    );
    const failed = await Promise.race([session.whenReady, session.closed]);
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
  async robot<P extends Parts>(
    robot: Robot<P>,
  ): Promise<{ readonly [K in keyof P]: RemotePart<P[K]> }> {
    const paths = Object.keys(robot.parts).map((name) => [name, `${robot.name}/${name}`] as const);
    await this.until(
      () => paths.every(([, path]) => this.parts.has(path)),
      () =>
        `${robot.name} is not in the session: ${paths.find(([, path]) => !this.parts.has(path))?.[1]} is missing`,
    );
    for (const [name, path] of paths) {
      const differs = differenceFrom(robot.parts[name]!, this.known.get(path)!.info);
      if (differs) throw new RangeError(differs);
    }
    return Object.fromEntries(paths.map(([name, path]) => [name, this.known.get(path)])) as never;
  }

  /** Let the session's robots be commanded. */
  arm(): Promise<void> {
    return this.verb("arm");
  }
  disarm(): Promise<void> {
    return this.verb("disarm");
  }
  /** Let a robot that stopped on its own be commanded again. */
  rearm(robot: string): Promise<void> {
    return this.verb("rearm", robot);
  }
  /**
   * Stop every robot in the session, at once. Resolves once each one has confirmed it: with `control`, that
   * the `safe` of every part worked, and with a loop of its own or on a board, only that the loop was told
   * and came back. Rejects with `UNSAFE` when one has not after 2 seconds, and names it, also one that is
   * gone and may still move, or says that no robot is there. After any other error nobody knows whether
   * they stopped. A robot on the machine that hosts the session can clear the stop.
   */
  async estop(reason = "estop"): Promise<void> {
    try {
      await this.verb("estop", reason);
    } catch (error) {
      if (error instanceof RLMeshError && error.code === "FAILED")
        throw new RLMeshError("UNSAFE", error.message);
      throw error;
    }
  }

  close(): void {
    this.finish();
  }
  [Symbol.dispose]() {
    this.close();
  }

  /** Waits until `isDone`, looking again at each change. */
  private until(isDone: () => boolean, missing: () => string): Promise<void> {
    return new Promise((resolve, reject) => {
      const stopLooking = () => {
        clearTimeout(timer);
        this.listeners.delete(look);
      };
      const timer = setTimeout(() => {
        stopLooking();
        reject(new RLMeshError("TIMEOUT", missing()));
      }, this.timeoutMs);
      const look = () => {
        if (!isDone() && !this.over) return;
        stopLooking();
        if (isDone()) resolve();
        else reject(new RLMeshError("CLOSED", "the session is closed"));
      };
      this.listeners.add(look);
      look();
    });
  }

  private async verb(verb: string, arg = ""): Promise<void> {
    await this.ask((id) => ({ op: "verb", id, verb, arg }));
  }

  /** Sends a request with a number of its own, and resolves with that number once the host agreed. */
  private ask(message: (id: number) => ToWorker): Promise<number> {
    this.requests++;
    const id = this.requests;
    return new Promise((resolve, reject) => {
      const settle = (error?: RLMeshError) => {
        clearTimeout(timer);
        this.pending.delete(id);
        if (error) reject(error);
        else resolve(id);
      };
      const timer = setTimeout(
        () =>
          settle(
            new RLMeshError(
              "TIMEOUT",
              `the session host did not answer within ${ANSWER_MS / 1000} s`,
            ),
          ),
        ANSWER_MS,
      );
      this.pending.set(id, settle);
      this.workers.get("control")?.post(message(id));
      if (this.over) settle(new RLMeshError("CLOSED", "the session is closed"));
    });
  }

  private readonly link: SessionLink = {
    post: (channel, message) => this.workers.get(channel)?.post(message),
    ask: (message) => this.ask(message),
    changed: () => this.changed(),
  };

  private changed() {
    this.changes++;
    for (const listener of [...this.listeners])
      try {
        listener();
      } catch (error) {
        // As the error of an event's listener: the others hear of the change, and nobody misses the error.
        queueMicrotask(() => {
          throw error;
        });
      }
  }

  private onMessage(channel: Channel, message: FromWorker) {
    if (this.over) return;
    switch (message.op) {
      case "sample":
        return this.withStream(message.path, (part, played) =>
          part.receive(message.sample, played),
        );
      case "refused":
        return this.withStream(message.path, (part) =>
          part.refuseStream(new RLMeshError("FAILED", `${message.path}: ${message.reason}`)),
        );
      case "answer":
        return this.pending.get(message.id)?.(
          message.error ? new RLMeshError(errorCode(message.code), message.error) : undefined,
        );
      case "state":
        return this.onState(message);
      case "ready":
        return this.ready();
      case "are_you_there":
        return this.workers.get(channel)?.post({ op: "here" });
      case "share":
        for (const other of CHANNELS)
          if (other !== "control") this.workers.get(other)?.post(message);
        return;
      case "attached":
        this.id = message.id;
        this.connected = true;
        return this.changed();
      case "lease_ended": {
        const { id, cause, reason } = message;
        for (const part of this.known.values()) part.loseLease(id, { cause, reason });
        return;
      }
      case "warning":
        this.warning = `: ${message.reason}`;
        return;
      case "closed":
        return this.onClosed(channel, message);
      case "fatal":
        return this.finish(
          new RLMeshError("WORKER", `the ${channel} worker failed: ${message.reason}`),
        );
    }
  }

  private onState({ mode, modeReason, parts }: FromWorker & { op: "state" }) {
    this.mode = mode;
    this.modeReason = modeReason;
    const declared = new Map(parts.map((info) => [info.path, info]));
    for (const [path, info] of declared)
      if (!this.known.has(path)) this.known.set(path, new SessionPart(info, this.link));
    for (const [path, part] of this.known) part.update(declared.get(path));
    this.parts = new Map(
      [...declared.keys()].map((path) => [path, this.known.get(path)! as RemotePart]),
    );
    this.changed();
  }

  private onClosed(channel: Channel, { code, reason, final }: FromWorker & { op: "closed" }) {
    if (final)
      return this.finish(
        new RLMeshError(FINAL_CLOSES[code] ?? "ENDED", reason || `closed with ${code}`),
      );
    if (channel !== "control") return;
    this.connected = false;
    this.refusePending(new RLMeshError("DISCONNECTED", "the connection dropped"));
    this.changed();
  }

  /** The part that `path` is a stream of: its own, or the commands it plays. */
  private withStream(path: string, f: (part: SessionPart, played: boolean) => void) {
    const own = path.replace(/\/_applied$/, "");
    const part = this.known.get(own);
    if (part) f(part, own !== path);
  }

  private refusePending(error: RLMeshError) {
    for (const settle of [...this.pending.values()]) settle(error);
  }

  private finish(error?: RLMeshError) {
    if (this.over) return;
    this.over = true;
    this.ended = error;
    this.connected = false;
    for (const part of this.known.values()) part.endWith(error);
    this.refusePending(error ?? new RLMeshError("CLOSED", "the session is closed"));
    for (const worker of this.workers.values()) worker.terminate();
    this.settleClosed(error);
    this.changed();
  }
}
