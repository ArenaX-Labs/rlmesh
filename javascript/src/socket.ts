import type { ErrorCode } from "./error.js";

export const protocols = (token?: string) =>
  token ? ["rlmesh.v2", `rlmesh.token.${token}`] : ["rlmesh.v2"];

/** The codes with which the gateway closes a connection for good, and what each means. */
export const FINAL_CLOSES: Record<number, ErrorCode> = {
  4401: "TOKEN",
  4403: "FORBIDDEN",
  4410: "ENDED",
};
/** A connection that lasted this long was a good one, so the next retry is quick again. */
const GOOD_CONNECTION_MS = 2000;
const LONGEST_WAIT_MS = 5000;

export interface SocketHandlers {
  open(): void;
  message(data: ArrayBuffer | string): void;
  /** `final`: it will not reconnect. */
  close(code: number, reason: string, final: boolean): void;
}

/** A WebSocket that reconnects, waiting longer after each failure. */
export class ReconnectingSocket {
  private socket?: WebSocket;
  private failures = 0;

  constructor(
    private readonly url: string,
    private readonly protocols: string[],
    private readonly handlers: SocketHandlers,
  ) {
    this.connect();
  }

  get isOpen() {
    return this.socket?.readyState === WebSocket.OPEN;
  }

  send(data: Uint8Array | string): boolean {
    if (!this.isOpen) return false;
    this.socket!.send(data as Uint8Array<ArrayBuffer>);
    return true;
  }

  private connect() {
    const socket = new WebSocket(this.url, this.protocols);
    this.socket = socket;
    socket.binaryType = "arraybuffer";
    let openedAt = Infinity;
    socket.onopen = () => {
      openedAt = performance.now();
      this.handlers.open();
    };
    socket.onmessage = (event) => this.handlers.message(event.data);
    socket.onclose = ({ code, reason }) => {
      if (performance.now() - openedAt > GOOD_CONNECTION_MS) this.failures = 0;
      const final = code in FINAL_CLOSES;
      if (!final) setTimeout(() => this.connect(), this.nextWaitMs());
      this.handlers.close(code, reason, final);
    };
  }

  /** Twice as long after each failure, and never the same for two pages. */
  private nextWaitMs(): number {
    const wait = Math.min(LONGEST_WAIT_MS, 100 * 2 ** this.failures);
    this.failures++;
    return wait * (0.5 + Math.random() / 2);
  }
}
