import { Streams } from "../pkg/rlmesh.js";
import {
  type InitMessage,
  type ShareMessage,
  type ToWorker,
  type WorkerPort,
  nowMs,
} from "./messages.js";
import { ReconnectingSocket, protocols } from "./socket.js";
import type { RawSample } from "./types.js";

type DecodedSample = RawSample & {
  id: number;
  format: "numbers" | "jpeg" | "rgb8" | "text";
  width: number;
  height: number;
};

/** Reads the parts that the page subscribes to, and decodes their samples. */
export function streamWorker(
  init: InitMessage,
  { post, guard }: WorkerPort,
  decodesImages: boolean,
): (message: ToWorker) => void {
  const streams = new Streams();
  /** Every path ever subscribed to. Its place here is its number in the protocol. */
  const paths: string[] = [];
  const wanted = new Set<string>();
  /** Whether the host's first snapshot has come. */
  let ready = false;

  /** Subscribes, once the host's snapshot has the path: one that just joined arrives with the next. */
  const subscribe = guard((path: string) => {
    let id = paths.indexOf(path);
    if (id < 0) {
      streams.add_stream(path);
      id = paths.push(path) - 1;
    }
    socket.send(JSON.stringify({ type: "subscribe", id, path }));
  });
  const unsubscribe = (path: string) =>
    void socket.send(JSON.stringify({ type: "unsubscribe", id: paths.indexOf(path) }));

  const socket = new ReconnectingSocket(init.url, protocols(init.token), {
    open: () => ready && wanted.forEach(subscribe),
    close: (code, reason, final) => post({ op: "closed", code, reason, final }),
    message: guard((message) => {
      if (typeof message === "string") return onRefusal(JSON.parse(message));
      const sample = streams.decode(new Uint8Array(message), nowMs()) as DecodedSample | undefined;
      if (sample) onSample(sample);
    }),
  });

  function onRefusal({ type, id, message }: { type: string; id?: number; message: string }) {
    if (type === "error" && id !== undefined)
      post({ op: "refused", path: paths[id]!, reason: message });
  }

  function onSample({ id, format, width, height, ...sample }: DecodedSample) {
    const send = (image?: ImageBitmap) => {
      const transfer = image ? [sample.data.buffer, image] : [sample.data.buffer];
      post(
        { op: "sample", path: paths[id]!, sample: { ...sample, image } },
        transfer as Transferable[],
      );
    };
    if (!decodesImages || (format !== "jpeg" && format !== "rgb8")) return send();
    const bytes = sample.data as Uint8Array<ArrayBuffer>;
    const source =
      format === "jpeg"
        ? new Blob([bytes], { type: "image/jpeg" })
        : withAlpha(bytes, width, height);
    // An image that does not decode still arrives, as bytes.
    createImageBitmap(source).then(send, () => send());
  }

  function onShare({ state, offsetMs }: ShareMessage) {
    streams.set_clock(offsetMs);
    if (!state) return;
    const declaredAgain = streams.set_state(state);
    for (const path of declaredAgain) unsubscribe(path);
    const first = !ready;
    ready = true;
    for (const path of wanted)
      if (first || !paths.includes(path) || declaredAgain.includes(path)) subscribe(path);
  }

  return (message) => {
    if (message.op === "share") onShare(message);
    else if (message.op === "subscribe") {
      wanted.add(message.path);
      if (ready) subscribe(message.path);
    } else if (message.op === "unsubscribe") {
      wanted.delete(message.path);
      unsubscribe(message.path);
    }
  };
}

function withAlpha(rgb: Uint8Array, width: number, height: number): ImageData {
  const image = new ImageData(width, height);
  for (let pixel = 0; pixel < width * height; pixel++) {
    image.data.set(rgb.subarray(pixel * 3, pixel * 3 + 3), pixel * 4);
    image.data[pixel * 4 + 3] = 255;
  }
  return image;
}
