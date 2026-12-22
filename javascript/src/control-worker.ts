import { ControlSession } from "../pkg/rlmesh.js";
import { type InitMessage, type ToWorker, type WorkerPort, nowMs } from "./messages.js";
import { ReconnectingSocket, protocols } from "./socket.js";
import { explainLoss } from "./lease-loss.js";
import type { LeaseEnd, Mode, PartInfo } from "./types.js";

/** What a frame from the host said, as the wasm reads it. */
interface HostEvent {
  type: string;
  /** Leases that this connection had and that are gone. */
  revoked?: { path: string; reason: string }[];
  /** Whether the session's state is another than before, and then the state. */
  changed?: boolean;
  mode: Mode;
  modeReason: string;
  parts: PartInfo[];
  /** Whether the host knows what this connection may command. */
  bound: boolean;
  /** The answer to a request of this connection. */
  request: number;
  error?: string;
  code?: string;
  /** The part to ask for again, since its lease changed hands while the request was on its way. */
  again?: string;
}

/** How long the host may take to learn what this connection may command: after a freeze, or for a new robot. */
const LEARNING_MS = 1000;
/** The first heartbeats are quick, so that the clock settles. */
const QUICK_BEATS = 8;
const QUICK_BEAT_MS = 10;
const BEAT_MS = 50;
const SHARE_CLOCK_MS = 250;
/** How long the program may be silent before this gives back the parts that it drives. */
const LONGEST_SILENCE_MS = 250;

/** Holds this connection's leases, sends its commands and requests, and tells the page the session's state. */
export function controlWorker(
  init: InitMessage,
  { post, guard }: WorkerPort,
): (message: ToWorker) => void {
  const session = new ControlSession();
  /** The page's own number for the lease it has, or asks for, on each path. */
  const leases = new Map<string, number>();
  /** The page's number for each request that the host has not answered, by the number it was sent with. */
  const requests = new Map<number, number>();
  /** The repeated command of each part. */
  const drives = new Map<string, ReturnType<typeof setInterval>>();
  /** When the program last said something. */
  let heardAt = nowMs();
  /** Whether the gateway has let this connection in. */
  let attached = false;
  /** Whether the host knows what this connection may command. */
  let bound = false;
  /** This connection's name, until the page has heard it. */
  let newName: string | undefined;
  /** Whether the session lets commands through. */
  let active = false;
  /** Whether the page has its first state and clock. */
  let ready = false;
  let sharedAt = 0;
  let nextBeat: ReturnType<typeof setTimeout>;

  const socket = new ReconnectingSocket(init.url, protocols(init.token), {
    open: () => void socket.send(JSON.stringify({ type: "hello", priority: init.priority })),
    close: guard((code, reason, final) => {
      attached = false;
      bound = false;
      requests.clear();
      for (const path of session.lease_paths()) {
        session.forget(path);
        leaseEnded(path, "disconnected", "the connection dropped");
      }
      post({ op: "closed", code, reason, final });
    }),
    message: guard((message) => {
      if (typeof message === "string") return onGatewayMessage(JSON.parse(message));
      const frame = new Uint8Array(message);
      const event = session.on_frame(frame, nowMs()) as HostEvent;
      onRevoked(event);
      if (event.changed) onState(event);
      if (event.type === "state") shareState(frame, event);
      becomeReady();
      onAnswer(event);
    }),
  });

  // What the gateway and the host say ---------------------------------------------------------------

  function onGatewayMessage({
    type,
    participant,
    message,
  }: {
    type: string;
    participant: string;
    message?: string;
  }) {
    if (type === "error") post({ op: "warning", reason: message ?? "the gateway failed" });
    if (type !== "hello") return;
    session.set_participant(participant);
    attached = true;
    newName = participant;
    beat(0);
  }

  function onRevoked({ revoked }: HostEvent) {
    if (!revoked) return;
    for (const { path, reason: said } of revoked) {
      const { cause, reason } = explainLoss(said);
      leaseEnded(path, cause, reason);
    }
    for (const frame of session.orphans(nowMs())) socket.send(frame);
  }

  function onState({ mode, modeReason, parts, bound: isBound }: HostEvent) {
    active = mode === "active";
    bound = isBound || init.priority === "observer";
    post({ op: "state", mode, modeReason, parts });
    if (!bound || newName === undefined) return;
    // The page may take a part from now on.
    post({ op: "attached", id: newName });
    newName = undefined;
  }

  /** Passes the state on to the other workers when it changed, and the clock now and then. */
  function shareState(frame: Uint8Array, { changed }: HostEvent) {
    if (!changed && nowMs() - sharedAt <= SHARE_CLOCK_MS) return;
    sharedAt = nowMs();
    // The first byte is the kind of frame.
    const state = frame.slice(1);
    post({ op: "share", state, offsetMs: session.offset_ms(nowMs()) }, [state.buffer]);
  }

  function becomeReady() {
    const offsetMs = session.offset_ms(nowMs());
    if (ready || !bound || Number.isNaN(offsetMs)) return;
    ready = true;
    post({ op: "share", offsetMs });
    post({ op: "ready" });
  }

  function onAnswer({ request, again, error, code }: HostEvent) {
    const id = requests.get(request);
    if (id === undefined) return;
    requests.delete(request);
    if (again && leases.get(again) === id)
      return ask(id, () => session.request_lease(again, nowMs()));
    // `LeaseBusy` as every binding names it: `LEASE_BUSY`.
    post({ op: "answer", id, error, code: code?.replace(/\B[A-Z]/g, "_$&").toUpperCase() });
  }

  // What this connection holds and sends ------------------------------------------------------------

  /** Sends a request to the host. The page's request `id` is answered with what the host says. */
  function ask(id: number, makeRequest: () => Uint8Array) {
    try {
      const frame = makeRequest();
      const request = new DataView(frame.buffer, frame.byteOffset).getUint32(1, true);
      requests.set(request, id);
      if (!attached || !socket.send(frame)) throw new Error("not connected");
    } catch (error) {
      refuse(id, error);
    }
  }
  function refuse(id: number, error: unknown) {
    if (error instanceof WebAssembly.RuntimeError) throw error;
    post({ op: "answer", id, error: (error as Error).message });
  }

  /** Asks for a part, again and again until `giveUpAt` while the host does not let this connection command it. */
  const askForLease = guard((id: number, path: string, giveUpAt: number) => {
    if (leases.get(path) !== id) return refuse(id, new Error(`${path} was released`));
    let frame: Uint8Array;
    try {
      frame = session.request_lease(path, nowMs());
    } catch (error) {
      const mayComeYet = init.priority !== "observer" && nowMs() < giveUpAt;
      if (error instanceof WebAssembly.RuntimeError || !mayComeYet) return refuse(id, error);
      setTimeout(askForLease, BEAT_MS, id, path, giveUpAt);
      return;
    }
    ask(id, () => frame);
  });

  /** Heartbeats hold the leases and keep the clock. */
  const beat = guard((count: number) => {
    clearTimeout(nextBeat);
    if (!attached) return;
    socket.send(session.heartbeat(nowMs()));
    if (drives.size > 0) post({ op: "are_you_there" });
    for (const path of session.expired(nowMs())) {
      leaseEnded(path, "lapsed", "this connection was silent for too long");
      release(path);
    }
    nextBeat = setTimeout(beat, count < QUICK_BEATS ? QUICK_BEAT_MS : BEAT_MS, count + 1);
  });

  function leaseEnded(path: string, cause: LeaseEnd, reason: string) {
    stopDriving(path);
    const id = leases.get(path);
    leases.delete(path);
    if (id !== undefined) post({ op: "lease_ended", id, cause, reason });
  }

  function release(path: string) {
    stopDriving(path);
    leases.delete(path);
    const frame = session.release(path);
    if (frame) socket.send(frame);
  }

  function drive(path: string, values: Float64Array | null, hz: number) {
    stopDriving(path);
    if (!values) return;
    const periodMs = 1000 / hz;
    const command = guard(() => {
      if (isSilent()) return giveUp();
      if (active && socket.isOpen && session.holds(path, nowMs()))
        socket.send(session.command(path, values, periodMs, nowMs()));
    });
    command();
    drives.set(path, setInterval(command, periodMs));
  }

  function stopDriving(path: string) {
    clearInterval(drives.get(path));
    drives.delete(path);
  }

  /** Gives back what it drives. A frozen program would not hear that somebody let go of a key. */
  function giveUp() {
    for (const path of [...drives.keys()]) {
      leaseEnded(path, "lapsed", `this program was silent for ${LONGEST_SILENCE_MS} ms`);
      release(path);
    }
  }

  const isSilent = () => nowMs() - heardAt > LONGEST_SILENCE_MS;

  return (message) => {
    if (isSilent()) giveUp();
    heardAt = nowMs();
    switch (message.op) {
      case "lease":
        leases.set(message.path, message.id);
        return askForLease(message.id, message.path, nowMs() + LEARNING_MS);
      case "verb":
        return ask(message.id, () => session.verb(message.verb, message.arg));
      // The page may not have heard yet that its lease ended.
      case "release":
        if (leases.get(message.path) === message.id) release(message.path);
        return;
      case "drive":
        if (leases.get(message.path) === message.id)
          drive(message.path, message.values, message.hz);
    }
  };
}
