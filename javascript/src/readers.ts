import type { RLMeshError } from "./error.js";

/** Something that samples are handed to. @internal */
export interface Reader<T> {
  push(sample: T): void;
  close(): void;
  /** No more samples come, because something failed. */
  fail(error: Error): void;
}

/**
 * Samples as an async iterator. A loop that falls behind loses the oldest, counted in `dropped`. It ends
 * when you close it, and throws when the session fails or ends.
 */
export class Subscription<T> implements AsyncIterableIterator<T>, AsyncDisposable {
  /** How many samples the loop was too slow for. */
  dropped = 0;
  private queue: T[] = [];
  /** The sample that the loop has. It is let go when the loop asks for the next. */
  private current?: T;
  private waiting?: { resolve(result: IteratorResult<T>): void; reject(error: Error): void };
  private done = false;
  private error?: Error;

  /** @internal */
  constructor(
    private readonly maxQueue: number,
    private readonly onClose: () => void,
    private readonly letGo: (sample: T) => void,
  ) {}

  /** @internal */
  push(sample: T): void {
    if (this.done) return;
    if (this.waiting) {
      this.settle({ value: sample, done: false });
      this.current = sample;
      return;
    }
    this.queue.push(sample);
    if (this.queue.length <= this.maxQueue) return;
    this.letGo(this.queue.shift()!);
    this.dropped++;
  }

  next(): Promise<IteratorResult<T>> {
    this.letGoCurrent();
    const sample = this.queue.shift();
    if (sample !== undefined) {
      this.current = sample;
      return Promise.resolve({ value: sample, done: false });
    }
    if (this.error) {
      const { error } = this;
      this.error = undefined;
      return Promise.reject(error);
    }
    if (this.done) return Promise.resolve({ value: undefined, done: true });
    return new Promise((resolve, reject) => {
      this.waiting = { resolve, reject };
    });
  }

  close(): void {
    this.letGoCurrent();
    if (this.done) return;
    this.done = true;
    this.queue.splice(0).forEach(this.letGo);
    this.onClose();
    this.settle({ value: undefined, done: true });
  }

  /** @internal The loop throws once it has read what it had. */
  fail(error: Error): void {
    if (this.done) return;
    this.done = true;
    this.onClose();
    if (!this.waiting) this.error = error;
    this.waiting?.reject(error);
    this.waiting = undefined;
  }

  private settle(result: IteratorResult<T>): void {
    this.waiting?.resolve(result);
    this.waiting = undefined;
  }

  private letGoCurrent(): void {
    if (this.current !== undefined) this.letGo(this.current);
    this.current = undefined;
  }

  async return(): Promise<IteratorResult<T>> {
    this.close();
    return { value: undefined, done: true };
  }
  async [Symbol.asyncDispose](): Promise<void> {
    this.close();
  }
  [Symbol.asyncIterator]() {
    return this;
  }
}

/** Calls `f` before the screen shows its next frame. Node has no screen, and goes at a like rate. */
function onNextFrame(f: () => void): void {
  if ("requestAnimationFrame" in globalThis) requestAnimationFrame(f);
  else setTimeout(f, 16);
}

/** Hands the newest sample to `show`, once for each frame of the screen. @internal */
export class Watcher<T> implements Reader<T> {
  private newest?: T;
  private done = false;

  constructor(
    private readonly show: (sample: T) => void,
    private readonly letGo: (sample: T) => void,
  ) {}

  push(sample: T): void {
    if (this.newest !== undefined) this.letGo(this.newest);
    else onNextFrame(() => this.showNewest());
    this.newest = sample;
  }

  private showNewest(): void {
    const sample = this.newest!;
    this.newest = undefined;
    try {
      if (!this.done) this.show(sample);
    } finally {
      this.letGo(sample);
    }
  }

  close(): void {
    this.done = true;
  }

  fail(error: Error): void {
    // The session says why it ended. Only the refusal of this one stream would go unseen.
    if (!this.done && (error as RLMeshError).code === "FAILED") console.error(error);
    this.done = true;
  }
}
