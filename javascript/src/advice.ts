/** What this process was warned of. */
const known = new Set<string>();

/** Warns of `advice` once, as Node warns: on stderr, unless the program or Node's own flags say otherwise. */
export function advise(advice: string): void {
  if (known.has(advice)) return;
  known.add(advice);
  process.emitWarning(advice, "RLMeshWarning");
}
