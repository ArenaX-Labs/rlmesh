import { RLMeshError } from './error.js';
import type { Sized } from './arrays.js';
import type { CommandOf, Fields, JointsOf, Part } from './parts.js';
import { Subscription, type Reader } from './queue.js';
import type { PartInfo, RawSample } from './types.js';
import type { ToWorker } from './worker.js';

/** A camera's image. In a page `bitmap` is ready to draw. It is yours until the next one comes. */
export interface Image {
  readonly bitmap?: ImageBitmap;
  /** The image as the robot sent it: a JPEG, or RGB. */
  readonly bytes: Uint8Array;
}
/** A part's value, as a page sees it. */
export type Seen<P> =
  P extends { kind: 'camera' } ? Image
  : P extends { kind: 'joints' | 'hand' } ? { readonly [F in Fields<P>]: Sized<Float64Array, JointsOf<P>> }
  : P extends { kind: 'gripper' | 'value' } ? number
  : P extends { kind: 'switch' } ? boolean
  : P extends { kind: 'text' } ? string
  : Readonly<Record<string, Float64Array>>;
type Loose<V> = V extends ArrayLike<number> ? ArrayLike<number> : V extends object ? { readonly [K in keyof V]: ArrayLike<number> } : V;

export interface Sample<V = any> {
  readonly value: V;
  readonly seq: number;
  /** When the robot took it, and how old it was on arrival, in ms on this machine's clock. */
  readonly capturedAt: number;
  readonly ageMs: number;
  /** With `played`: what the robot does with its commands. */
  readonly mode?: 'idle' | 'driving' | 'hold' | 'safe' | 'estop';
}
export interface ReadOptions {
  /** Read the commands that the robot plays, in place of what the part publishes. */
  played?: boolean;
}
export interface SamplesOptions extends ReadOptions {
  /** Samples kept for a slow reader. The oldest go first. Default 1 for a camera, else 1024. */
  maxQueue?: number;
  signal?: AbortSignal;
}

/** Why a part is no longer yours, when you did not release it. */
export interface Loss {
  readonly cause: 'taken' | 'disconnected' | 'closed';
  readonly reason: string;
}

/** What a page can do with every part. */
interface Watchable<P> {
  /** `{robot}/{part}`. */
  readonly path: string;
  readonly info: PartInfo;
  /** Whether its robot is in the session. When the robot comes back, everything here goes on. */
  readonly present: boolean;
  /** Calls `show` with the newest value, at most once for each frame that the screen shows. Returns how to stop. */
  readonly watch: (show: (value: Seen<P>, sample: Sample<Seen<P>>) => void, options?: ReadOptions) => () => void;
  /** Every sample, in order. The loop throws when the session fails or ends. */
  samples(options?: SamplesOptions): Subscription<Sample<Seen<P>>>;
}
interface Camera {
  /** Keeps the newest image on `canvas`, at the camera's size. Returns how to stop. */
  readonly show: (canvas: HTMLCanvasElement) => () => void;
}
interface Drivable<P> {
  /** Who commands it now. */
  readonly holder: string | undefined;
  /** Whether you do. */
  readonly yours: boolean;
  /** Why it is not, when it was. */
  readonly lost: Loss | undefined;
  /** Take command of it, from anyone of a lower class. It is yours until you release it, or lose it. */
  take(): Promise<void>;
  release(): void;
  /** Repeat this command `hz` times a second (default 100, at least 10), until the next one. Null stops. The robot makes the part safe when commands stop. */
  drive(value: Loose<P extends Part ? CommandOf<P> : any> | null, options?: { hz?: number }): void;
}
/** A part of a robot in the session. */
export type RemotePart<P = unknown> =
  unknown extends P ? Watchable<any> & Camera & Drivable<any>
  : Watchable<P> & (P extends { kind: 'camera' } ? Camera : {}) & (P extends { command: string } ? Drivable<P> : {});

/** What a part needs of its session. */
export interface Link {
  post(to: 'control' | 'state' | 'bulk', message: ToWorker): void;
  ask(message: (id: number) => ToWorker): Promise<number>;
  changed(): void;
}

const nextFrame = (f: () => void): void => void (globalThis.requestAnimationFrame?.(f) ?? setTimeout(f, 16));

/** One image, closed once every reader is done with it. */
class SharedImage implements Image {
  private readers = 0;
  constructor(readonly bytes: Uint8Array, readonly bitmap?: ImageBitmap) {}
  keep() {
    this.readers++;
  }
  drop() {
    if (--this.readers === 0) this.bitmap?.close();
  }
}

/** Hands `show` the newest sample once a frame. */
class Watcher implements Reader<Sample> {
  private newest?: Sample;
  private over = false;
  constructor(private readonly show: (sample: Sample) => void, private readonly drop: (sample: Sample) => void) {}

  push(sample: Sample) {
    if (this.newest) this.drop(this.newest);
    else nextFrame(() => this.flush());
    this.newest = sample;
  }
  private flush() {
    const sample = this.newest!;
    this.newest = undefined;
    try {
      if (!this.over) this.show(sample);
    } finally {
      this.drop(sample);
    }
  }
  close() {
    this.over = true;
  }
  fail(error: Error) {
    // The session says why it ended. Only a refusal of this one stream would go unseen.
    if (!this.over && (error as RLMeshError).code === 'FAILED') console.error(error);
    this.over = true;
  }
}

const keep = ({ value }: Sample) => value instanceof SharedImage && value.keep();
const drop = ({ value }: Sample) => value instanceof SharedImage && value.drop();

/** One part, for as long as the session lasts. @internal */
export class LivePart implements Watchable<any>, Camera, Drivable<any> {
  present = true;
  yours = false;
  lost: Loss | undefined;
  /** This page's number for the lease it has, or asks for. */
  private lease?: number;
  private taking?: Promise<void>;
  private readonly readers = { own: new Set<Reader<Sample>>(), played: new Set<Reader<Sample>>() };

  constructor(public info: PartInfo, private readonly link: Link) {}

  get path() {
    return this.info.path;
  }
  get holder() {
    return this.info.holder;
  }

  readonly watch = (show: (value: any, sample: Sample) => void, options: ReadOptions = {}): (() => void) => {
    return this.read(new Watcher((sample) => show(sample.value, sample), drop), options);
  };

  readonly show = (canvas: HTMLCanvasElement): (() => void) =>
    this.watch(({ bitmap }: Image) => {
      if (!bitmap) return;
      if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) Object.assign(canvas, { width: bitmap.width, height: bitmap.height });
      canvas.getContext('2d')?.drawImage(bitmap, 0, 0);
    });

  samples(options: SamplesOptions = {}): Subscription<Sample> {
    const { signal } = options;
    const samples: Subscription<Sample> = new Subscription(options.maxQueue ?? (this.info.bulk && !options.played ? 1 : 1024), () => {
      signal?.removeEventListener('abort', close);
      stop();
    }, drop);
    const close = () => samples.close();
    const stop = this.read(samples, options);
    signal?.addEventListener('abort', close);
    if (signal?.aborted) close();
    return samples;
  }

  /** Adds a reader, and gives how to remove it. The worker is asked for the stream while there is one. */
  private read(reader: Reader<Sample>, { played = false }: ReadOptions): () => void {
    if (played && !this.info.command) throw new RangeError(`${this.path} takes no commands`);
    const readers = played ? this.readers.played : this.readers.own;
    const path = played ? `${this.path}/_applied` : this.path;
    const to = this.info.bulk && !played ? 'bulk' : 'state';
    readers.add(reader);
    if (readers.size === 1) this.link.post(to, { op: 'subscribe', path });
    return () => {
      reader.close();
      if (readers.delete(reader) && !readers.size) this.link.post(to, { op: 'unsubscribe', path });
    };
  }

  take(): Promise<void> {
    if (!this.info.command) return Promise.reject(new RangeError(`${this.path} takes no commands`));
    if (this.yours) return Promise.resolve();
    return (this.taking ??= this.link
      .ask((id) => ({ op: 'lease', id: (this.lease = id), path: this.path }))
      .then((id) => {
        if (this.lease !== id) throw new RLMeshError('NOT_YOURS', `${this.path} was released while it was asked for`);
        [this.yours, this.lost] = [true, undefined];
        this.link.changed();
      }, (error) => {
        this.release();
        throw error;
      })
      .finally(() => (this.taking = undefined)));
  }

  release(): void {
    if (this.lease === undefined) return;
    this.link.post('control', { op: 'release', id: this.lease, path: this.path });
    this.end();
  }
  private end() {
    [this.yours, this.lease] = [false, undefined];
    this.link.changed();
  }

  drive(value: unknown, options: { hz?: number } = {}): void {
    const { hz = 100 } = options;
    if (!(hz >= 10 && hz <= 1000)) throw new RangeError(`hz ${hz}: 10 to 1000`);
    const values = value === null ? null : this.flat(value);
    if (!this.yours) throw new RLMeshError('NOT_YOURS', `${this.path} is not yours: ${this.lost?.reason ?? 'take it first'}`);
    this.link.post('control', { op: 'drive', id: this.lease!, path: this.path, values, hz });
  }

  /** A command's numbers, field after field. */
  private flat(value: unknown): Float64Array {
    const fields = this.info.command?.fields ?? [];
    const named = typeof value === 'object' && !ArrayBuffer.isView(value) && !Array.isArray(value);
    const lists = named ? fields.map((f) => (value as Record<string, ArrayLike<number>>)[f.name]) : [typeof value === 'object' ? (value as ArrayLike<number>) : [Number(value)]];
    const missing = lists.indexOf(undefined);
    if (missing >= 0) throw new TypeError(`${this.path} needs ${fields[missing]!.name}`);
    const numbers = lists.flatMap((list) => Array.from(list!));
    const length = fields.reduce((sum, field) => sum + field.length, 0);
    if (numbers.length !== length) throw new RangeError(`${this.path} takes ${length} numbers, not ${numbers.length}`);
    return Float64Array.from(numbers);
  }

  /** The value of a sample, as its kind has it. */
  private seen(raw: RawSample): any {
    if (raw.text !== undefined) return raw.text;
    if (this.info.bulk && raw.data instanceof Uint8Array) return new SharedImage(raw.data, raw.image);
    const { kind, fields } = this.info;
    if (kind === 'switch') return raw.data[0] === 1;
    if (kind === 'gripper' || kind === 'value') return raw.data[0];
    return Object.fromEntries(fields.map((f) => [f.name, raw.data.slice(f.offset, f.offset + f.length)]));
  }

  // What the session tells it ---------------------------------------------------------------------

  /** A sample came in. */
  receive(raw: RawSample, played: boolean) {
    const readers = played ? this.readers.played : this.readers.own;
    if (!readers.size) return raw.image?.close();
    const { seq, capturedAt, ageMs, mode } = raw;
    const sample: Sample = { value: this.seen(raw), seq, capturedAt, ageMs, mode };
    for (let i = 0; i < readers.size; i++) keep(sample);
    for (const reader of [...readers]) reader.push(sample);
  }

  /** The session has it as `info`, or no longer. */
  update(info?: PartInfo) {
    this.present = info !== undefined;
    if (info) this.info = info;
    else if (this.lease !== undefined) this.lose(this.lease, { cause: 'taken', reason: `${this.path} left the session` });
  }

  /** The lease `id` ended without being released. */
  lose(id: number, loss: Loss) {
    if (this.lease !== id) return;
    this.lost = loss;
    this.end();
  }

  /** The gateway refused the subscription, or the session is over. */
  fail(error?: Error) {
    for (const readers of [this.readers.own, this.readers.played]) {
      for (const reader of [...readers]) error ? reader.fail(error) : reader.close();
      readers.clear();
    }
    if (this.lease !== undefined) this.lose(this.lease, { cause: 'closed', reason: error?.message ?? 'the session is closed' });
  }
}

/** How `info` differs from its description, as one sentence. */
export function mismatch(info: PartInfo, part: Part): string | undefined {
  const compare = (what: string, found: unknown, described: unknown) =>
    described === undefined || JSON.stringify(found) === JSON.stringify(described) ? undefined : `${info.path} has the ${what} ${JSON.stringify(found)}, and ${JSON.stringify(described)} in its description`;
  const [height, width] = info.fields[0]?.shape ?? [];
  const joints = part.kind === 'joints' || part.kind === 'hand';
  const fields = 'fields' in part && part.fields ? (Array.isArray(part.fields) ? [...part.fields] : Object.keys(part.fields)) : joints ? ['pos', 'vel'] : undefined;
  return (
    compare('kind', info.kind, part.kind) ??
    compare('fields', info.fields.map((f) => f.name), fields) ??
    ('names' in part ? compare('joints', info.names, part.names) : undefined) ??
    ('count' in part ? compare('number of joints', info.fields[0]?.length, part.count) : undefined) ??
    ('width' in part ? compare('image size', [width, height], [part.width, part.height]) : undefined) ??
    ('hz' in part ? compare('rate', info.hz, part.hz) : undefined) ??
    ('command' in part || info.command ? compare('command', info.command?.mode ?? null, ('command' in part && part.command) || null) : undefined)
  );
}
