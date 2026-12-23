import { type Sized, toArray } from "./arrays.js";
import { RLMeshError } from "./error.js";
import type { Channel, ToWorker } from "./messages.js";
import { type CommandOf, type Fields, type JointsOf, type Part, isByField } from "./parts.js";
import { type Reader, Subscription, Watcher } from "./readers.js";
import type { LeaseEnd, PartInfo, RawSample } from "./types.js";

/** The browser's `ImageBitmap`, where the program is compiled for one. */
type Bitmap = typeof globalThis extends { ImageBitmap: { prototype: infer B } }
  ? B
  : { readonly width: number; readonly height: number };
/** A canvas, without which a program for Node does not have to know one. */
interface Canvas {
  width: number;
  height: number;
  getContext(kind: "2d"): { drawImage(image: any, x: number, y: number): void } | null;
}

/** A camera's image. It is yours until the next one comes. */
export interface Image {
  /** The image, ready to draw. Only in a page. */
  readonly bitmap?: Bitmap;
  /** The image as the robot sent it: a JPEG, or RGB. */
  readonly bytes: Uint8Array;
}

/** The value of a part, as a page sees it. */
export type PartValue<P> = P extends { kind: "camera" }
  ? Image
  : P extends { kind: "joints" | "hand" }
    ? { readonly [F in Fields<P>]: Sized<Float64Array, JointsOf<P>> }
    : P extends { kind: "gripper" | "value" }
      ? number
      : P extends { kind: "switch" }
        ? boolean
        : P extends { kind: "text" }
          ? string
          : Readonly<Record<string, Float64Array>>;

/** A command as a page gives it: any list of numbers will do for an array. */
type Loose<V> =
  V extends ArrayLike<number>
    ? ArrayLike<number>
    : V extends object
      ? { readonly [K in keyof V]: ArrayLike<number> }
      : V;

/** One sample of a part. */
export interface Sample<V = any> {
  readonly value: V;
  readonly seq: number;
  /** When the robot took it, in ms since 1970 on this machine's clock. */
  readonly capturedAt: number;
  /** How old it was on arrival. */
  readonly ageMs: number;
  /** With `played`: what the robot does with its commands. */
  readonly mode?: "idle" | "driving" | "hold" | "safe" | "estop";
}

export interface ReadOptions {
  /** Read the commands that the robot plays, in place of what the part publishes. */
  played?: boolean;
}
export interface SamplesOptions extends ReadOptions {
  /** Samples kept for a slow loop. The oldest go first. Default 1 for a camera, else 1024. */
  maxQueue?: number;
  signal?: AbortSignal;
}

/** Why you lost a part that you did not release. */
export interface LostPart {
  readonly cause: LeaseEnd;
  /** The same for a person, with who did it. */
  readonly reason: string;
}

interface AnyPart<P> {
  /** `{robot}/{part}`. */
  readonly path: string;
  /** What the robot declares of it. */
  readonly info: PartInfo;
  /** Whether its robot is in the session. When the robot comes back, whatever watches this goes on. */
  readonly present: boolean;
  /** Calls `show` with the newest value, at most once for each frame that the screen shows. Returns how to stop. */
  readonly watch: (
    show: (value: PartValue<P>, sample: Sample<PartValue<P>>) => void,
    options?: ReadOptions,
  ) => () => void;
  /** Every sample, in order. The loop throws when the session fails or ends. */
  samples(options?: SamplesOptions): Subscription<Sample<PartValue<P>>>;
}
interface CameraPart {
  /** Keeps the newest image on `canvas`, at the camera's size. Returns how to stop. It fits React's `ref` as it is. */
  readonly show: (canvas: Canvas | null) => () => void;
}
interface CommandedPart<P> {
  /** The name of the connection that commands the part now. */
  readonly holder: string | undefined;
  /** Whether this connection commands the part. */
  readonly yours: boolean;
  /** Why this connection lost the part. None if it never had it, released it, or has it again. */
  readonly lost: LostPart | undefined;
  /** Take command of the part, from anyone of a lower class. It is yours until you release it, or lose it. */
  take(): Promise<void>;
  /** Give the part back. The robot makes it safe. */
  release(): void;
  /**
   * Repeat this command `hz` times a second (default 100, at least 10) until the next one. The
   * robot makes the part safe when commands stop. A part that you drive is `lost` when this thread is busy
   * for 250 ms.
   */
  drive(value: Loose<P extends Part ? CommandOf<P> : any>, options?: { hz?: number }): void;
}
/** A part of a robot in the session. */
export type RemotePart<P = unknown> = unknown extends P
  ? AnyPart<any> & CameraPart & CommandedPart<any>
  : AnyPart<P> &
      (P extends { kind: "camera" } ? CameraPart : {}) &
      (P extends { command: string } ? CommandedPart<P> : {});

/** What a part needs of its session. @internal */
export interface SessionLink {
  post(channel: Channel, message: ToWorker): void;
  /** Sends a request with a number of its own, and resolves with that number once the host agreed. */
  ask(message: (id: number) => ToWorker): Promise<number>;
  /** Something that a page can read has changed. */
  changed(): void;
}

/** One image for all its readers, closed once every one has let go of it. @internal */
class SharedImage implements Image {
  private readers = 0;
  constructor(
    readonly bytes: Uint8Array,
    readonly bitmap?: ImageBitmap,
  ) {}

  addReaders(count: number): void {
    this.readers += count;
  }
  letGo(): void {
    this.readers--;
    if (this.readers === 0) this.bitmap?.close();
  }
}
const letGo = ({ value }: Sample): void => {
  if (value instanceof SharedImage) value.letGo();
};

const endReader = (reader: Reader<Sample>, error?: Error): void =>
  error ? reader.fail(error) : reader.close();

/** The one object for a part, for as long as the session lasts. A page sees it as a `RemotePart`. @internal */
export class SessionPart implements AnyPart<any>, CameraPart, CommandedPart<any> {
  present = true;
  yours = false;
  lost: LostPart | undefined;
  /** This page's number for the lease it has, or asks for. */
  private lease?: number;
  /** Set once the session is over, with the error that ended it. */
  private over?: { error?: Error };
  /** `take`, while it waits for the host. */
  private taking?: Promise<void>;
  private readonly readers = { own: new Set<Reader<Sample>>(), played: new Set<Reader<Sample>>() };

  constructor(
    public info: PartInfo,
    private readonly session: SessionLink,
  ) {}

  get path() {
    return this.info.path;
  }
  get holder() {
    return this.info.holder;
  }

  // Reading ---------------------------------------------------------------------------------------

  // `watch` and `show` are properties, so that they can be passed on as they are.
  readonly watch = (
    show: (value: any, sample: Sample) => void,
    options: ReadOptions = {},
  ): (() => void) =>
    this.addReader(new Watcher<Sample>((sample) => show(sample.value, sample), letGo), options);

  readonly show = (canvas: Canvas | null): (() => void) => {
    if (!canvas) throw new TypeError(`there is no canvas to show ${this.path} on`);
    return this.watch(({ bitmap }: Image) => {
      if (!bitmap) return;
      // Setting a canvas's size clears it.
      if (canvas.width !== bitmap.width) canvas.width = bitmap.width;
      if (canvas.height !== bitmap.height) canvas.height = bitmap.height;
      canvas.getContext("2d")?.drawImage(bitmap, 0, 0);
    });
  };

  samples(options: SamplesOptions = {}): Subscription<Sample> {
    const { signal, played, maxQueue = this.info.bulk && !played ? 1 : 1024 } = options;
    const onClose = () => {
      signal?.removeEventListener("abort", close);
      removeReader();
    };
    const samples = new Subscription<Sample>(maxQueue, onClose, letGo);
    const close = () => samples.close();
    const removeReader = this.addReader(samples, options);
    signal?.addEventListener("abort", close);
    if (signal?.aborted) close();
    return samples;
  }

  /** Adds a reader, and returns how to remove it. The part's stream comes only while it has one. */
  private addReader(reader: Reader<Sample>, { played = false }: ReadOptions): () => void {
    if (played && !this.info.command) throw new RangeError(`${this.path} takes no commands`);
    if (this.over) {
      queueMicrotask(() => endReader(reader, this.over?.error));
      return () => reader.close();
    }
    const readers = played ? this.readers.played : this.readers.own;
    const path = played ? `${this.path}/_applied` : this.path;
    const channel = this.info.bulk && !played ? "bulk" : "state";
    readers.add(reader);
    if (readers.size === 1) this.session.post(channel, { op: "subscribe", path });
    return () => {
      reader.close();
      if (readers.delete(reader) && readers.size === 0)
        this.session.post(channel, { op: "unsubscribe", path });
    };
  }

  // Commanding --------------------------------------------------------------------------------------

  take(): Promise<void> {
    if (!this.info.command) return Promise.reject(new RangeError(`${this.path} takes no commands`));
    if (this.yours) return Promise.resolve();
    this.taking ??= this.askForLease().finally(() => (this.taking = undefined));
    return this.taking;
  }

  private async askForLease(): Promise<void> {
    let granted: number;
    try {
      granted = await this.session.ask((id) => {
        this.lease = id;
        return { op: "lease", id, path: this.path };
      });
    } catch (error) {
      this.release();
      throw error;
    }
    if (this.lease !== granted)
      throw new RLMeshError("NOT_YOURS", `${this.path} was released while it was asked for`);
    this.yours = true;
    this.lost = undefined;
    this.session.changed();
  }

  release(): void {
    if (this.lease === undefined) return;
    this.session.post("control", { op: "release", id: this.lease, path: this.path });
    this.endLease();
  }

  private endLease(): void {
    this.yours = false;
    this.lease = undefined;
    this.session.changed();
  }

  drive(value: unknown, options: { hz?: number } = {}): void {
    const { hz = 100 } = options;
    if (!(hz >= 10 && hz <= 1000)) throw new RangeError(`hz is ${hz}: 10 to 1000`);
    const values = this.commandNumbers(value);
    if (!this.yours)
      throw new RLMeshError(
        "NOT_YOURS",
        `${this.path} is not yours: ${this.lost?.reason ?? "take it first"}`,
      );
    this.session.post("control", { op: "drive", id: this.lease!, path: this.path, values, hz });
  }

  /** The numbers of a command, field after field. */
  private commandNumbers(value: unknown): Float64Array {
    const { mode = "", fields = [] } = this.info.command ?? {};
    if (value === null) {
      const orStay = ["velocity", "delta"].includes(mode)
        ? ", or drive zeros to stand still and keep it"
        : "";
      throw new TypeError(
        `${this.path} takes no null: call release() to give the part back${orStay}`,
      );
    }
    const length = fields.reduce((sum, field) => sum + field.length, 0);
    const lists: [what: string, given: unknown, length: number][] = isByField(value)
      ? fields.map(({ name, length }) => [`${this.path}.${name}`, value[name], length])
      : [[this.path, value, length]];
    const numbers = lists.flatMap(([what, given, length]) => {
      if (typeof given === "boolean") return [Number(given)];
      const list = typeof given === "number" ? [given] : given;
      return [...(toArray(what, list, "float64", length) as Float64Array)];
    });
    const bad = numbers.find((n) => !Number.isFinite(n));
    if (bad !== undefined) throw new RangeError(`the command for ${this.path} has ${bad} in it`);
    return Float64Array.from(numbers);
  }

  // What the session tells it -----------------------------------------------------------------------

  /** A sample came in. */
  receive(raw: RawSample, played: boolean): void {
    const readers = played ? this.readers.played : this.readers.own;
    if (readers.size === 0) return raw.image?.close();
    const { seq, capturedAt, ageMs, mode } = raw;
    const value = this.valueOf(raw);
    if (value instanceof SharedImage) value.addReaders(readers.size);
    for (const reader of [...readers]) reader.push({ value, seq, capturedAt, ageMs, mode });
  }

  /** What a sample means, by the kind of the part. */
  private valueOf({ text, data, image }: RawSample): unknown {
    if (text !== undefined) return text;
    const { kind, fields, bulk } = this.info;
    if (bulk && data instanceof Uint8Array) return new SharedImage(data, image);
    if (kind === "switch") return data[0] === 1;
    if (kind === "gripper" || kind === "value") return data[0];
    let start = 0;
    return Object.fromEntries(
      fields.map((field) => [field.name, data.slice(start, (start += field.length))]),
    );
  }

  /** The session has it as `info`, or no longer. */
  update(info: PartInfo | undefined): void {
    this.present = info !== undefined;
    if (info) this.info = info;
    else
      this.loseLease(this.lease, { cause: "left", reason: `${this.info.robot} left the session` });
  }

  /** The lease `id` ended without being released. An older one than the part has now is no news. */
  loseLease(id: number | undefined, lost: LostPart): void {
    if (id === undefined || this.lease !== id) return;
    this.lost = lost;
    this.endLease();
  }

  /** The gateway refused to send the part's stream. */
  refuseStream(error: Error): void {
    this.endReaders((reader) => reader.fail(error));
  }

  /** The session is over, because of `error` or because the page closed it. */
  endWith(error: Error | undefined): void {
    this.over = { error };
    this.endReaders((reader) => endReader(reader, error));
    this.loseLease(this.lease, {
      cause: "closed",
      reason: error?.message ?? "the session is closed",
    });
  }

  private endReaders(end: (reader: Reader<Sample>) => void): void {
    for (const readers of Object.values(this.readers)) {
      [...readers].forEach(end);
      readers.clear();
    }
  }
}
