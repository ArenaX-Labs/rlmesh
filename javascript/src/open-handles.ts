import { RLMeshError } from "./error.js";

/** Something that is open in this process. */
interface Closable {
  close(): Promise<unknown>;
}

/** The exit status of a program that each signal ended. */
const SIGNAL_STATUS = { SIGINT: 130, SIGTERM: 143 };
type Signal = keyof typeof SIGNAL_STATUS;
const SIGNALS = Object.keys(SIGNAL_STATUS) as Signal[];
/** Node's own status when the program still waits for something that nothing will settle. */
const UNSETTLED_AWAIT = 13;
/** How long the program has to end by itself after Ctrl-C, once everything is closed. */
const EXIT_GRACE_MS = 1000;

const handles = new Set<Closable>();
let interrupted = false;
/** A timer that does nothing, but without which Node ends a program that waits for nothing else. */
let keepAlive: NodeJS.Timeout;

/**
 * What is open in this process. While anything is, the program goes on, and Ctrl-C closes it all and ends
 * the process, unless the program listens for that signal itself. Holding an object here also keeps it:
 * a native object that JavaScript collects closes itself.
 */
export const openHandles = {
  add(handle: Closable): void {
    if (interrupted) throw interruptedError();
    if (handles.size === 0) {
      for (const signal of SIGNALS) process.on(signal, onSignal);
      keepAlive = setInterval(() => {}, 2 ** 30);
    }
    handles.add(handle);
  },
  delete(handle: Closable): void {
    if (!handles.delete(handle) || handles.size > 0 || interrupted) return;
    for (const signal of SIGNALS) process.off(signal, onSignal);
    clearInterval(keepAlive);
  },
};

/**
 * Does `work`, which Ctrl-C and `signal` stop: its own signal aborts at the first of the two, and what it
 * then rejects with is that one's reason.
 */
export async function interruptible<T>(
  signal: AbortSignal | undefined,
  work: (stop: AbortSignal) => Promise<T>,
): Promise<T> {
  const interruption = new AbortController();
  const stop = AbortSignal.any([interruption.signal, ...(signal ? [signal] : [])]);
  stop.throwIfAborted();
  let working: Promise<T>;
  const handle = {
    close() {
      interruption.abort(interruptedError());
      return working;
    },
  };
  openHandles.add(handle);
  try {
    working = work(stop);
    return await working;
  } catch (error) {
    throw stop.aborted ? stop.reason : error;
  } finally {
    openHandles.delete(handle);
  }
}

const interruptedError = () => new RLMeshError("INTERRUPTED", "the program was asked to stop");

async function onSignal(signal: NodeJS.Signals): Promise<void> {
  const status = SIGNAL_STATUS[signal as Signal];
  if (process.listenerCount(signal) > 1) return;
  if (interrupted) process.exit(status);
  interrupted = true;

  const closed = Promise.allSettled([...handles].map((handle) => handle.close()));
  // What the program was waiting for now fails. Not catching that is no error of the program.
  process.on("uncaughtException", (error) => {
    if (!(error instanceof RLMeshError && error.code === "INTERRUPTED")) console.error(error);
    void closed.then(() => process.exit(status));
  });
  process.once("exit", (code) => {
    if (code === 0 || code === UNSETTLED_AWAIT) process.exitCode = status;
  });
  await closed;
  clearInterval(keepAlive);
  setTimeout(() => process.exit(status), EXIT_GRACE_MS).unref();
}
