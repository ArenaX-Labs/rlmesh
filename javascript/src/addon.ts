import { existsSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { SessionError, type SessionErrorCode } from './error.js';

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
export interface Addon {
  version(): string;
  float16Bytes(values: Float64Array): Uint8Array;
  openHost(address: string): Promise<{ readonly address: string; close(): Promise<void> }>;
  connectRobot(address: string, name: string, parts: string, timeout: number): Promise<NativeRobot>;
  startRecorder(address: string, path: string, name: string, timeout: number): Promise<{ close(): Promise<unknown> }>;
  NativeRate: new (hz: number) => { sleep(): Promise<number> };
}

declare const RLMESH_VERSION: string;
let loaded: Addon | undefined;

/**
 * What is open in this process. A native object that JavaScript collects closes itself, and a session
 * must not end because a program stopped mentioning its host.
 */
export const open = new Set<object>();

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
    throw new SessionError('ADDON', `rlmesh has no native addon for ${target} (${file}): ${(e as Error).message}`);
  }
  if (found.version() !== RLMESH_VERSION) {
    throw new SessionError('ADDON', `the native addon (${file}) is version ${found.version()}, but this rlmesh is ${RLMESH_VERSION}: rebuild or reinstall it`);
  }
  return (loaded = found);
}

/** A native error as this package's: its first line is the code. */
function rethrow(e: unknown): never {
  const [, code, message] = /^([A-Za-z_]+)\n([^]*)$/.exec((e as Error).message) ?? [];
  if (!code) throw e;
  if (code === 'RANGE') throw new RangeError(message);
  throw new SessionError(code as SessionErrorCode, message!);
}

export function call<T>(f: () => T): T {
  try {
    return f();
  } catch (e) {
    return rethrow(e);
  }
}

export const wait = <T>(f: () => Promise<T>): Promise<T> => call(f).catch(rethrow);
