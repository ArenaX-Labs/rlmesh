import { addon, wait } from './addon.js';
import { open } from './open.js';

/** The address of a session; none is the local one. */
export const address = (session: Host | string = ''): string => (typeof session === 'string' ? session : session.address);

/** A session host in this process. */
export class Host implements AsyncDisposable {
  private constructor(private readonly native: { readonly address: string; close(): Promise<void> }) {
    open.add(this);
  }

  /** Host a session, on a port the system picks unless `address` names one. */
  static async open(opts: { address?: string } = {}): Promise<Host> {
    return new Host(await wait(() => addon().openHost(opts.address ?? ':0')));
  }

  /** What others connect to. It holds the session's key: treat it as a password. */
  get address(): string {
    return this.native.address;
  }

  close(): Promise<void> {
    open.delete(this);
    return wait(() => this.native.close());
  }
  [Symbol.asyncDispose](): Promise<void> {
    return this.close();
  }
}

export interface RecordStats {
  messages: number;
  bytes: number;
}

/** A recording of a whole session, as an MCAP file any MCAP reader opens. */
export class SessionRecorder implements AsyncDisposable {
  private stats?: Promise<RecordStats>;
  private constructor(private readonly native: { close(): Promise<unknown> }) {
    open.add(this);
  }

  static async start(path: string, opts: { session?: Host | string; name?: string; timeoutMs?: number } = {}): Promise<SessionRecorder> {
    return new SessionRecorder(await wait(() => addon().startRecorder(address(opts.session), path, opts.name ?? 'recorder', (opts.timeoutMs ?? 10_000) / 1000)));
  }

  /** Finish the file. */
  close(): Promise<RecordStats> {
    open.delete(this);
    return (this.stats ??= wait(() => this.native.close()) as Promise<RecordStats>);
  }
  async [Symbol.asyncDispose](): Promise<void> {
    await this.close();
  }
}
