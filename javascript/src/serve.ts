import { type NativeServer, addon, callNativeAsync } from "./addon.js";
import { checkNames, checkType, checkWhole, refusal } from "./check.js";
import { type Env, openEnv } from "./env.js";
import { type Model, nativeModel } from "./model.js";
import { interruptible, openHandles } from "./open-handles.js";

export interface ServeOptions {
  /** How many copies of the environment to serve at this address. A run then plays that many episodes at a time. */
  numEnvs?: number;
  /** Stops the server. */
  signal?: AbortSignal;
}

/** An environment or a model at an address. It serves until you close it, or until Ctrl-C. */
export interface Server extends AsyncDisposable {
  /** Where to reach it. It may hold a key: treat that as a password. */
  readonly address: string;
  /** Settles once it has stopped, and rejects if it failed. */
  readonly closed: Promise<void>;
  /** Stop, and close the environment. */
  close(): Promise<void>;
}

/** Serve an environment or a model at `address`: `host:port/name`, or by default a free port of this machine. */
export async function serve(
  what: Env<any, any> | Model,
  address?: string,
  options: ServeOptions = {},
): Promise<Server> {
  checkNames("options", options, ["numEnvs", "signal"]);
  const { numEnvs = 1, signal } = options;
  checkWhole("numEnvs", numEnvs, 1);
  if (address !== undefined) checkType("address", address, "string");
  let closing = false;
  const { native, closeEnv } = await interruptible(signal, async (stop) => {
    const opened = await open(what, address, numEnvs, stop, () => closing);
    if (stop.aborted) await opened.native.close().finally(opened.closeEnv);
    stop.throwIfAborted();
    return opened;
  });

  const server: Server = {
    // A getter, so that printing the server does not print its key.
    get address() {
      return native.address;
    },
    closed: callNativeAsync(() => native.wait()).finally(async () => {
      // The library closes one copy after another, and gives up after 5 seconds.
      await closeEnv?.();
      openHandles.delete(server);
      signal?.removeEventListener("abort", onAbort);
    }),
    close: () => {
      closing = true;
      return callNativeAsync(() => native.close()).then(() => server.closed);
    },
    [Symbol.asyncDispose]: () => server.close(),
  };
  // Why it fails to close is what `closed` rejects with.
  const onAbort = () => void server.close().catch(() => {});
  openHandles.add(server);
  signal?.addEventListener("abort", onAbort);
  if (signal?.aborted) onAbort();
  return server;
}

async function open(
  what: Env<any, any> | Model,
  address: string | undefined,
  numEnvs: number,
  stop: AbortSignal,
  closing: () => boolean,
): Promise<{ native: NativeServer; closeEnv?: () => Promise<unknown> }> {
  // The other side hears of an error. This side shows where it was thrown.
  const onError = console.error;
  if (what && "predict" in what) {
    const model = nativeModel(what, onError);
    const serving = () => addon().serveModel(model, address ?? "127.0.0.1:0/model");
    return { native: await callNativeAsync(serving) };
  }
  if (typeof what?.make !== "function")
    throw refusal("the first argument", what, "an environment or a model");
  const env = await openEnv(what, numEnvs, stop, onError, closing);
  try {
    const native = await callNativeAsync(() => addon().serveEnv(env.native, address));
    return { native, closeEnv: env.close };
  } catch (error) {
    await env.close();
    throw error;
  }
}
