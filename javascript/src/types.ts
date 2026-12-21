/** A lease class. A higher one takes a part from a lower one. */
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

/** A part of a robot in the session. */
export interface RemotePart {
  /** `{robot}/{part}`. */
  path: string;
  robot: string;
  kind: string;
  hz: number;
  fields: Field[];
  /** How the part is commanded; none when it takes no commands. */
  command?: { mode: string; hz: number; group?: string; fields: Field[] };
  /** It has a connection of its own, as cameras do, so that it delays nothing else. */
  bulk: boolean;
  /** Who commands it now. */
  holder?: string;
}

/** One sample of a part. Everything in it is yours to keep. */
export interface Sample {
  seq: number;
  /** When the robot took it, and how old it was on arrival, in ms on this machine's clock. */
  capturedAt: number;
  ageMs: number;
  /** The numbers of every field, one after another; an image's bytes. */
  data: Float64Array | Uint8Array;
  text?: string;
  /** A camera's image, decoded, in browsers. Call `close()` on it when you have drawn it. */
  image?: ImageBitmap;
  /** For `applied` samples: what the robot does with its commands. */
  mode?: 'idle' | 'driving' | 'hold' | 'safe' | 'estop';
}

export interface SubscribeOptions {
  /** The commands the robot plays, in place of the part's own samples. */
  applied?: boolean;
  /** Samples kept for a slow reader; the oldest go first. Default 1 for a camera, else 1024. */
  maxQueue?: number;
  signal?: AbortSignal;
}

export interface ConnectOptions {
  /** The gateway's token. A page opened through the gateway's link has it already. */
  token?: string;
  /** The class this connection takes parts at. `observer` takes none. Default `model`. */
  priority?: Priority | 'observer';
  timeoutMs?: number;
  /** Where the Worker script and the wasm are, when they are not beside this module. */
  workerUrl?: string | URL;
  wasmUrl?: string | URL;
}
