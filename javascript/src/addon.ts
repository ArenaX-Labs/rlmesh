import { existsSync } from "node:fs";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { advise } from "./advice.js";
import type { CallbackResult } from "./callbacks.js";
import { RLMeshError, errorCode } from "./error.js";

export interface NativeField {
  name: string;
  dtype: string;
  elements: number;
}
/** What a control loop has to do next for a part: play a value, be safe, or hand over to another part. */
export interface NativeDue {
  path: string;
  value?: { name: string; dtype: string; data: Uint8Array }[];
  safe?: string;
  /** The part that has to stop before the next one moves. */
  handoverFrom?: string;
}
export interface NativeRobot {
  readonly address: string;
  readonly fields: Record<string, NativeField[]>;
  readonly mode: [mode: string, reason: string];
  publish(path: string, fields: (string | Uint8Array)[], captureNs?: bigint): void;
  publishJpeg(path: string, jpeg: Uint8Array, captureNs?: bigint): void;
  due(path: string): NativeDue | null;
  standing(): string[];
  reportsSafe(reports: boolean): void;
  owed(): string[];
  madeSafe(path: string, worked: boolean): void;
  handoverDone(path: string): void;
  ask(verb: string, arg: string): Promise<void>;
  estop(reason: string): void;
  clearEstop(): Promise<void>;
  reportSafe(reason: string): void;
  edgeStats(path: string): unknown;
  close(): Promise<void>;
}

/** What `reset` or `step` answered. */
interface NativeTransition {
  observation: unknown;
  info: Record<string, unknown>;
  reward?: number;
  terminated?: boolean;
  truncated?: boolean;
}
/** An environment as the addon calls it. Its spaces and tags are JSON. */
export interface NativeEnv {
  copies: number;
  observationSpace: string;
  actionSpace: string;
  tags?: string;
  tickHz?: number;
  reset(call: {
    copy: number;
    seed?: number;
    options: Record<string, unknown>;
  }): Promise<CallbackResult<NativeTransition>>;
  step(call: { copy: number; action: any }): Promise<CallbackResult<NativeTransition>>;
  close(copy: number): Promise<CallbackResult<void>>;
}

export interface NativeObservation {
  observation: any;
  episode: string;
  seed?: number;
  /** How many times the model answered in this episode before. */
  asked: number;
}
/** A model as the addon calls it, once for all the copies that wait for an answer. */
export interface NativeModel {
  spec?: string;
  observationSpace?: string;
  actionSpace?: string;
  chunk?: number;
  predict(observations: NativeObservation[]): Promise<CallbackResult<unknown[]>>;
  episodeEnd?: (episode: string) => Promise<CallbackResult<void>>;
}

export interface NativeStep {
  readonly episode: number;
  readonly seed: number;
  readonly step: number;
  readonly reward: number;
  readonly terminated: boolean;
  readonly truncated: boolean;
  readonly observation: any;
  readonly action: any;
  readonly info: Record<string, unknown>;
  read(role: string): { value: any; shape: number[] };
}
interface NativeEnding {
  end?: "episode" | "run";
  reason?: string;
}
export interface NativeHooks {
  episodeStart?: (started: {
    index: number;
    seed: number;
  }) => Promise<CallbackResult<NativeEnding>>;
  step?: (step: NativeStep) => Promise<CallbackResult<NativeEnding>>;
  episodeEnd?: (episode: any) => Promise<CallbackResult<void>>;
}
export interface NativeRunOptions {
  /** One for each episode. */
  seeds: number[];
  maxEpisodeSteps?: number;
  instruction?: string;
  /** Ticks, or a time with its unit. */
  replanEvery?: string;
  latency?: string;
}

export interface NativeServer {
  readonly address: string;
  wait(): Promise<void>;
  close(): Promise<void>;
}
interface NativeStop {
  stop(): void;
}

/** Everything the addon gives. `javascript/native` is the other side of each. */
export interface Addon {
  version(): string;
  /** Has `listener` called with each advisory and each warning, as it happens. */
  onAdvice(listener: (advice: string) => void): void;
  serveEnv(env: NativeEnv, address?: string): Promise<NativeServer>;
  serveModel(model: NativeModel, address: string): Promise<NativeServer>;
  runModel(
    model: NativeModel | string,
    env: NativeEnv | string,
    options: NativeRunOptions,
    hooks: NativeHooks | undefined,
    stop: NativeStop,
  ): Promise<any>;
  NativeStop: new () => NativeStop;
  connectRobot(
    address: string,
    name: string,
    parts: string,
    timeoutS: number,
  ): Promise<NativeRobot>;
  NativeRate: new (hz: number) => { sleep(): Promise<void> };
  openHost(address: string): Promise<{ readonly address: string; close(): Promise<void> }>;
  startRecorder(
    address: string,
    path: string,
    name: string,
    timeoutS: number,
  ): Promise<{ close(): Promise<{ messages: number; bytes: number }> }>;
}

declare const RLMESH_VERSION: string;
let loaded: Addon | undefined;

/** The addon, loaded on first use: `RLMESH_NATIVE`, else a local build, else `@rlmesh/{platform}-{arch}`. */
export function addon(): Addon {
  if (loaded) return loaded;
  const target = `${process.platform}-${process.arch}`;
  const local = fileURLToPath(new URL(`./rlmesh.${target}.node`, import.meta.url));
  const file = process.env.RLMESH_NATIVE ?? (existsSync(local) ? local : `@rlmesh/${target}`);
  let found: Addon;
  try {
    found = createRequire(import.meta.url)(file) as Addon;
  } catch (e) {
    throw new RLMeshError(
      "ADDON",
      `rlmesh has no native addon for ${target} (${file}): ${(e as Error).message}`,
    );
  }
  if (found.version() !== RLMESH_VERSION) {
    throw new RLMeshError(
      "ADDON",
      `the native addon (${file}) is version ${found.version()}, but this rlmesh is ${RLMESH_VERSION}: rebuild or reinstall it`,
    );
  }
  found.onAdvice(advise);
  return (loaded = found);
}

/** Throws a native error as this package's. The first line of its message is the code. */
function rethrow(error: unknown): never {
  const [, code, message] = /^([A-Z_]+)\n([^]*)$/.exec((error as Error).message) ?? [];
  if (!code) throw error;
  if (code === "RANGE") throw new RangeError(message);
  if (code === "TYPE") throw new TypeError(message);
  throw new RLMeshError(errorCode(code), message!);
}

/** Runs `f`, which calls the addon, and throws its errors as this package's. */
export function callNative<T>(f: () => T): T {
  try {
    return f();
  } catch (error) {
    return rethrow(error);
  }
}

/** `callNative`, for a call whose answer is a promise. */
export const callNativeAsync = <T>(f: () => Promise<T>): Promise<T> => callNative(f).catch(rethrow);
