/** A class of command. A higher one takes a part from a lower one. */
export type Priority = 'scripted' | 'model' | 'operator' | 'safety';
export type Mode = 'disarmed' | 'armed' | 'active' | 'safe' | 'estop';

/** One field of a part. Its values are `data.subarray(offset, offset + length)`. */
export interface Field {
  name: string;
  dtype: string;
  shape: number[];
  unit: string;
  offset: number;
  length: number;
}

/** What a robot declares of a part. */
export interface PartInfo {
  /** `{robot}/{part}`. */
  path: string;
  robot: string;
  kind: string;
  hz: number;
  /** What its numbers are called, such as the joints. */
  names: string[];
  fields: Field[];
  /** How the part is commanded; none when it takes no commands. */
  command?: { mode: string; hz: number; group?: string; fields: Field[] };
  /** It has a connection of its own, as cameras do, so that it delays nothing else. */
  bulk: boolean;
  /** Who commands it now. */
  holder?: string;
}

/** A sample as the worker decodes it. @internal */
export interface RawSample {
  seq: number;
  capturedAt: number;
  ageMs: number;
  /** The numbers of every field, one after another; an image's bytes. */
  data: Float64Array | Uint8Array;
  text?: string;
  image?: ImageBitmap;
  mode?: 'idle' | 'driving' | 'hold' | 'safe' | 'estop';
}

export interface ConnectOptions {
  /** The gateway's address. Default: the one that served this page. */
  url?: string;
  /** The gateway's token. A page opened through the gateway's link has it already. */
  token?: string;
  /** The class at which this connection takes parts. `observer` takes none. Default `model`. */
  priority?: Priority | 'observer';
  /** How long to wait for the session, and for a robot in it. Default 5000. */
  timeoutMs?: number;
  /** Where the Worker script and the wasm are, when they are not beside this module. */
  workerUrl?: string | URL;
  wasmUrl?: string | URL;
}
