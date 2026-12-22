import type { RemotePart } from 'rlmesh';

/** A camera's newest image. */
export function Camera({ part }: { part: RemotePart<{ kind: 'camera' }> }) {
  return <canvas ref={(canvas) => (canvas ? part.show(canvas) : undefined)} />;
}
