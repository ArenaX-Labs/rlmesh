import { RLMeshError } from './error.js';

/** Something that is open in this process. */
interface Closable { close(): Promise<unknown> }

/** How long the program has to end by itself after Ctrl-C, once everything is closed. */
const LAST_WORDS_MS = 1000;
/** Node's status when the program still waits for something that nothing will settle. */
const UNSETTLED = 13;
/** The signals to act on, and the exit status that says a program ended by one. */
const STATUS = { SIGINT: 130, SIGTERM: 143 };
const SIGNALS = Object.keys(STATUS) as (keyof typeof STATUS)[];

let interrupted = false;
/**
 * What is open in this process. It keeps each object alive, since a native object that JavaScript
 * collects closes itself. While it holds any, Ctrl-C closes them and ends the process, unless the program
 * listens for that signal itself.
 */
const everything = new Set<Closable>();

export const open = {
  add(one: Closable) {
    if (interrupted) throw interruption();
    if (!everything.size) for (const signal of SIGNALS) process.on(signal, onSignal);
    everything.add(one);
  },
  delete(one: Closable) {
    if (everything.delete(one) && !everything.size && !interrupted) for (const signal of SIGNALS) process.off(signal, onSignal);
  },
};

export const interruption = () => new RLMeshError('INTERRUPTED', 'the program was asked to stop');

async function onSignal(signal: NodeJS.Signals) {
  if (process.listenerCount(signal) > 1) return;
  if (interrupted) die(signal);
  interrupted = true;
  // What the program was waiting for now fails. That it does not catch this is no error.
  process.once('uncaughtException', (error) => {
    if (!(error instanceof RLMeshError && error.code === 'INTERRUPTED')) console.error(error);
    void closed.then(() => die(signal));
  });
  process.once('exit', (code) => { if (!code || code === UNSETTLED) process.exitCode = STATUS[signal as keyof typeof STATUS]; });
  const closed = Promise.allSettled([...everything].map((one) => one.close()));
  await closed;
  setTimeout(() => die(signal), LAST_WORDS_MS).unref();
}

/** Ends the process as a signal does, but lets the program's `exit` listeners run. */
function die(signal: NodeJS.Signals): never {
  process.exit(STATUS[signal as keyof typeof STATUS]);
}
