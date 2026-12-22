/** What your functions may return: the value, or a promise of it. */
export type Maybe<T> = T | Promise<T>;

/** What a function of the program answers the addon. It never throws there. */
export type Reply<R> = { value: R } | { error: { name: string; message: string } };

/** The first error a program's own code threw, to throw again as it was. */
export interface Failure {
  thrown?: { error: unknown };
}

/** `f` as the addon calls it. */
export function answering<A, R>(failure: Failure, f: (argument: A) => Maybe<R>): (argument: A) => Promise<Reply<R>> {
  return async (argument) => {
    try {
      return { value: await f(argument) };
    } catch (error) {
      failure.thrown ??= { error };
      return { error: error instanceof Error ? { name: error.name, message: error.message } : { name: 'Error', message: String(error) } };
    }
  };
}
