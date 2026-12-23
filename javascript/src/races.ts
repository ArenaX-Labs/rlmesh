/** `work`, or what `arm` rejects with before it is done. `arm` returns how to disarm it. */
function race<T>(work: Promise<T>, arm: (reject: (error: unknown) => void) => () => void) {
  let disarm = () => {};
  const failed = new Promise<never>((_, reject) => (disarm = arm(reject)));
  return Promise.race([work, failed]).finally(disarm);
}

/** `work`, or a rejection with `late` once `ms` have passed. */
export const within = <T>(ms: number, work: Promise<T>, late: Error): Promise<T> =>
  race(work, (reject) => {
    const timer = setTimeout(reject, ms, late);
    return () => clearTimeout(timer);
  });

/** `work`, or a rejection as soon as `stop` aborts. */
export const unless = <T>(stop: AbortSignal, work: Promise<T>): Promise<T> =>
  race(work, (reject) => {
    const abort = () => reject(stop.reason);
    if (stop.aborted) abort();
    stop.addEventListener("abort", abort);
    return () => stop.removeEventListener("abort", abort);
  });
