/** What samples are handed to. */
export interface Reader<T> {
  push(item: T): void;
  close(): void;
  /** The samples stop because something failed. */
  fail(error: Error): void;
}

/**
 * Samples as an async iterator. A reader that falls behind loses the oldest, counted in `dropped`. The
 * loop ends when you close it. It throws when the session fails or ends.
 */
export class Subscription<T> implements Reader<T>, AsyncIterableIterator<T>, AsyncDisposable {
  dropped = 0;
  private items: T[] = [];
  private waiting?: (r: IteratorResult<T>) => void;
  private reject?: (e: Error) => void;
  private done = false;
  private error?: Error;
  /** What the loop has now. It is dropped when the loop asks for the next. */
  private current?: T;

  /** @internal */
  constructor(private readonly maxQueue: number, private readonly onClose: () => void, private readonly onDrop: (item: T) => void = () => {}) {}

  /** @internal */
  push(value: T) {
    if (this.done) return;
    if (this.waiting) {
      const waiting = this.waiting;
      this.waiting = undefined;
      return waiting({ value: (this.current = value), done: false });
    }
    if (this.items.push(value) > this.maxQueue) {
      this.onDrop(this.items.shift()!);
      this.dropped++;
    }
  }

  next(): Promise<IteratorResult<T>> {
    this.dropCurrent();
    if (this.items.length) return Promise.resolve({ value: (this.current = this.items.shift()!), done: false });
    if (this.error) {
      const error = this.error;
      this.error = undefined;
      return Promise.reject(error);
    }
    if (this.done) return Promise.resolve({ value: undefined, done: true });
    return new Promise((resolve, reject) => {
      this.waiting = resolve;
      this.reject = reject;
    });
  }

  private dropCurrent() {
    if (this.current !== undefined) this.onDrop(this.current);
    this.current = undefined;
  }

  close() {
    this.dropCurrent();
    if (this.done) return;
    this.done = true;
    this.items.splice(0).forEach(this.onDrop);
    this.onClose();
    this.waiting?.({ value: undefined, done: true });
  }

  /** @internal The session failed: the reader's loop throws once it has read what it had. */
  fail(error: Error) {
    if (this.done) return;
    this.done = true;
    this.onClose();
    if (this.waiting) this.reject!(error);
    else this.error = error;
  }

  async return(): Promise<IteratorResult<T>> {
    this.close();
    return { value: undefined, done: true };
  }
  async [Symbol.asyncDispose]() {
    this.close();
  }
  [Symbol.asyncIterator]() {
    return this;
  }
}
