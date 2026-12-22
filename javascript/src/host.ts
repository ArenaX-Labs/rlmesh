import { addon, wait } from './addon.js';
import { open } from './open.js';

/** A session: its address, or the one that `hostSession` gave. */
export type SessionAddress = string | { readonly address: string };

/** What the addon calls it. None is the local session. */
export const address = (session: SessionAddress = ''): string => (typeof session === 'string' ? session : session.address);

/** A session hosted in this process, until it is closed. */
export interface HostedSession extends AsyncDisposable {
  /** What others connect to. It holds the session's key: treat it as a password. */
  readonly address: string;
  close(): Promise<void>;
}

/** Host a session, on a port that the system picks unless `address` names one. */
export async function hostSession(address = ':0'): Promise<HostedSession> {
  const native = await wait(() => addon().openHost(address));
  const session: HostedSession = {
    // A getter, so that printing the session does not print its key.
    get address() { return native.address; },
    close: () => wait(() => native.close()).finally(() => open.delete(session)),
    [Symbol.asyncDispose]: () => session.close(),
  };
  open.add(session);
  return session;
}

/** A recording of a whole session, until it is closed. */
export interface Recording extends AsyncDisposable {
  /** Finish the file, and say what it holds. */
  close(): Promise<{ messages: number; bytes: number }>;
}

/** Record a whole session to `path`, as an MCAP file that any MCAP reader opens. */
export async function recordSession(path: string, options: { session?: SessionAddress; name?: string; timeoutMs?: number } = {}): Promise<Recording> {
  const { session, name = 'recorder', timeoutMs = 10_000 } = options;
  const native = await wait(() => addon().startRecorder(address(session), path, name, timeoutMs / 1000));
  let closed: ReturnType<Recording['close']> | undefined;
  const recording: Recording = {
    close: () => (closed ??= wait(() => native.close()).finally(() => open.delete(recording))),
    [Symbol.asyncDispose]: async () => void (await recording.close()),
  };
  open.add(recording);
  return recording;
}
