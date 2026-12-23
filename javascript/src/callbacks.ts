/** What your functions may return: a value, or a promise of one. */
export type MaybePromise<T> = T | Promise<T>;

/** What a function of the program gives back to the addon: its result, or what it threw. */
export type CallbackResult<R> = { value: R } | { error: { name: string; message: string } };

/** Wraps `f` for the addon, which cannot catch what JavaScript throws. `onError` gets the error itself. */
export function toNativeCallback<A, R>(
  onError: (error: unknown) => void,
  f: (argument: A) => MaybePromise<R>,
): (argument: A) => Promise<CallbackResult<R>> {
  return async (argument) => {
    try {
      return { value: await f(argument) };
    } catch (error) {
      onError(error);
      const { name, message } = error instanceof Error ? error : new Error(String(error));
      return { error: { name, message } };
    }
  };
}
