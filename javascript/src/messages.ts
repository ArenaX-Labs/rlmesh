import type { LeaseEnd, Mode, PartInfo, RawSample } from "./types.js";

// What a page and its three workers tell each other. Each worker has one connection to the gateway, for
// one kind of traffic, so that a camera never holds up the joints or the commands.

/** The connections: commands and leases, most parts, and cameras. */
export type Channel = "control" | "state" | "bulk";
export const CHANNELS: readonly Channel[] = ["control", "state", "bulk"];

export interface InitMessage {
  op: "init";
  channel: Channel;
  module: WebAssembly.Module;
  url: string;
  token?: string;
  priority: string;
}
/** The host's snapshot and this connection's clock, which the control worker passes to the others. */
export interface ShareMessage {
  op: "share";
  state?: Uint8Array;
  offsetMs: number;
}
export type ToWorker =
  | InitMessage
  | ShareMessage
  | { op: "subscribe" | "unsubscribe"; path: string }
  | { op: "lease" | "release"; id: number; path: string }
  | { op: "verb"; id: number; verb: string; arg: string }
  | { op: "drive"; id: number; path: string; values: Float64Array | null; hz: number }
  /** The answer to `are_you_there`. */
  | { op: "here" };
export type FromWorker =
  | ShareMessage
  | { op: "state"; mode: Mode; modeReason: string; parts: PartInfo[] }
  /** The first state and the clock are known. */
  | { op: "ready" }
  /** The connection can command, under this name. */
  | { op: "attached"; id: string }
  /** Asked while the worker drives a part, which it does only for a program that answers. */
  | { op: "are_you_there" }
  | { op: "sample"; path: string; sample: RawSample }
  | { op: "answer"; id: number; error?: string; code?: string }
  /** The gateway refused a subscription. */
  | { op: "refused"; path: string; reason: string }
  | { op: "warning"; reason: string }
  | { op: "lease_ended"; id: number; cause: LeaseEnd; reason: string }
  /** `final`: it will not connect again. */
  | { op: "closed"; code: number; reason: string; final: boolean }
  /** The wasm trapped, and the worker is of no more use. */
  | { op: "fatal"; reason: string };

/** What a worker's half of the work needs of the worker. */
export interface WorkerPort {
  post(message: FromWorker, transfer?: Transferable[]): void;
  /** Runs `f`, and drops a message that the wasm refuses. A trap ends the worker. */
  guard<A extends unknown[]>(f: (...args: A) => void): (...args: A) => void;
}

/** The time in ms since 1970, finer than `Date.now()`. */
export const nowMs = () => performance.timeOrigin + performance.now();
