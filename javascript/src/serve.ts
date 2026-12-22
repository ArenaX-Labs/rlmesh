import { addon, callNativeAsync } from "./addon.js";
import { type Env, nativeEnv } from "./env.js";
import { type Model, nativeModel } from "./model.js";
import { openHandles } from "./open-handles.js";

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
  const { numEnvs = 1, signal } = options;
  signal?.throwIfAborted();
  // The other side hears of an error. This side shows where it was thrown.
  const native =
    "make" in what
      ? await nativeEnv(what, numEnvs, console.error).then((env) =>
          callNativeAsync(() => addon().serveEnv(env, address)),
        )
      : await callNativeAsync(() =>
          addon().serveModel(nativeModel(what, console.error), address ?? "127.0.0.1:0/model"),
        );

  const server: Server = {
    // A getter, so that printing the server does not print its key.
    get address() {
      return native.address;
    },
    closed: callNativeAsync(() => native.wait()).finally(() => {
      openHandles.delete(server);
      signal?.removeEventListener("abort", server.close);
    }),
    close: () => callNativeAsync(() => native.close()).then(() => server.closed),
    [Symbol.asyncDispose]: () => server.close(),
  };
  openHandles.add(server);
  signal?.addEventListener("abort", server.close);
  return server;
}
