import { existsSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import type { Reply } from './call.js';
import { RLMeshError, type ErrorCode } from './error.js';

export interface NativeField { name: string; dtype: string; elements: number }
export interface NativeRobot {
  readonly address: string;
  readonly fields: Record<string, NativeField[]>;
  readonly mode: [string, string];
  publish(path: string, fields: (string | Uint8Array)[], captureNs?: bigint): void;
  publishJpeg(path: string, jpeg: Uint8Array, captureNs?: bigint): void;
  due(path: string): { path: string; value?: { name: string; dtype: string; data: Uint8Array }[]; safe?: string; handover?: string[] } | null;
  handoverDone(path: string): void;
  ask(verb: string, arg: string): Promise<void>;
  estop(reason: string): void;
  clearEstop(): Promise<void>;
  reportSafe(reason: string): void;
  edgeStats(path: string): unknown;
  close(): Promise<void>;
}
type Told<R> = Promise<Reply<R>>;
interface NativeTransition { observation: unknown; info: Record<string, unknown>; reward?: number; terminated?: boolean; truncated?: boolean }
/** An environment as the addon calls it. Spaces and tags are JSON. */
export interface NativeEnv {
  copies: number;
  observationSpace: string;
  actionSpace: string;
  tags?: string;
  tickHz?: number;
  reset(call: { copy: number; seed?: number; options: Record<string, unknown> }): Told<NativeTransition>;
  step(call: { copy: number; action: any }): Told<NativeTransition>;
  close(copy: number): Told<void>;
}
/** A model as the addon calls it, once for all the copies that wait for an answer. */
export interface NativeModel {
  spec?: string;
  observationSpace?: string;
  actionSpace?: string;
  chunk?: number;
  predict(rows: { observation: any; episode: string; seed?: number; asked: number }[]): Told<unknown[]>;
  episodeEnd?: (episode: string) => Told<void>;
}
export interface NativeStep {
  readonly episode: number;
  readonly seed?: number;
  readonly step: number;
  readonly reward: number;
  readonly terminated: boolean;
  readonly truncated: boolean;
  readonly observation: any;
  readonly action: any;
  readonly info: Record<string, unknown>;
  read(role: string): { value: any; shape: number[] };
}
export interface NativeHooks {
  episodeStart?: (started: { index: number; seed?: number }) => Told<object>;
  step?: (step: NativeStep) => Told<object>;
  episodeEnd?: (episode: any) => Told<void>;
}
interface NativeServer { readonly address: string; wait(): Promise<void>; close(): Promise<void> }
interface NativeStop { stop(): void }

export interface Addon {
  serveEnv(env: NativeEnv, address?: string): Promise<NativeServer>;
  serveModel(model: NativeModel, address: string): Promise<NativeServer>;
  runModel(model: NativeModel | string, env: NativeEnv | string, options: object, hooks: NativeHooks | undefined, stop: NativeStop): Promise<any>;
  NativeStop: new () => NativeStop;
  version(): string;
  float16Bytes(values: Float64Array): Uint8Array;
  openHost(address: string): Promise<{ readonly address: string; close(): Promise<void> }>;
  connectRobot(address: string, name: string, parts: string, timeout: number): Promise<NativeRobot>;
  startRecorder(address: string, path: string, name: string, timeout: number): Promise<{ close(): Promise<{ messages: number; bytes: number }> }>;
  NativeRate: new (hz: number) => { sleep(): Promise<number> };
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
    throw new RLMeshError('ADDON', `rlmesh has no native addon for ${target} (${file}): ${(e as Error).message}`);
  }
  if (found.version() !== RLMESH_VERSION) {
    throw new RLMeshError('ADDON', `the native addon (${file}) is version ${found.version()}, but this rlmesh is ${RLMESH_VERSION}: rebuild or reinstall it`);
  }
  return (loaded = found);
}

/** A native error as this package's: its first line is the code. */
function rethrow(e: unknown): never {
  const [, code, message] = /^([A-Za-z_]+)\n([^]*)$/.exec((e as Error).message) ?? [];
  if (!code) throw e;
  if (code === 'RANGE') throw new RangeError(message);
  if (code === 'TYPE') throw new TypeError(message);
  throw new RLMeshError(code as ErrorCode, message!);
}

export function call<T>(f: () => T): T {
  try {
    return f();
  } catch (e) {
    return rethrow(e);
  }
}

export const wait = <T>(f: () => Promise<T>): Promise<T> => call(f).catch(rethrow);
