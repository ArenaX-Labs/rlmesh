export const protocols = (token?: string) => (token ? ['rlmesh.v2', `rlmesh.token.${token}`] : ['rlmesh.v2']);

/** Codes the gateway ends a connection with for good: a refused token, a refused page, the session's end. */
const FINAL = new Set([4401, 4403, 4410]);

export interface SocketHandlers {
  open(): void;
  message(data: ArrayBuffer | string): void;
  /** `final`: it will not reconnect. */
  close(code: number, reason: string, final: boolean): void;
}

/** A WebSocket that reconnects, waiting longer after each failure. */
export class ReconnectingSocket {
  private ws?: WebSocket;
  private failures = 0;
  private timer?: ReturnType<typeof setTimeout>;
  private stopped = false;

  constructor(private readonly url: string, private readonly protocols: string[], private readonly on: SocketHandlers) {
    this.connect();
  }

  get isOpen() {
    return this.ws?.readyState === 1;
  }

  send(data: Uint8Array | string): boolean {
    if (!this.isOpen) return false;
    this.ws!.send(data as Uint8Array<ArrayBuffer>);
    return true;
  }

  close() {
    this.stopped = true;
    clearTimeout(this.timer);
    this.ws?.close(1000);
  }

  private connect() {
    const ws = (this.ws = new WebSocket(this.url, this.protocols));
    ws.binaryType = 'arraybuffer';
    let since = Infinity;
    ws.onopen = () => {
      since = performance.now();
      this.on.open();
    };
    ws.onmessage = (e) => this.on.message(e.data);
    ws.onclose = (e) => {
      if (this.stopped) return;
      // A connection dropped right after it opened is a failure too.
      if (performance.now() - since > 2000) this.failures = 0;
      this.stopped = FINAL.has(e.code);
      if (!this.stopped) this.timer = setTimeout(() => this.connect(), Math.min(5000, 100 * 2 ** this.failures++) * (0.5 + Math.random() / 2));
      this.on.close(e.code, e.reason, this.stopped);
    };
  }
}
